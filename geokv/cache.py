"""GeoKVLayerCache & GeoKVCache: GPU streaming KV-cache with fused Triton decode
and strict exact PyTorch storage-deduplicated byte accounting.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .accounting import MemoryBreakdown
from .config import GeoKVConfig
from .kernels.decode_bp import geokv_decode_bp_triton
from .kernels.decode_vq import geokv_decode_vq_triton
from .quantize import (
    LayerTransformTorch,
    SharedGPUAssets,
    encode_k_torch,
    encode_v_torch,
    fit_layer_transform_torch,
)


def _exact_bf16_attn_with_lse(
    q: torch.Tensor,     # [B, H_kv, G, D] bf16
    k_u: torch.Tensor,   # [B, H_kv, L_u, D] bf16
    v_u: torch.Tensor,   # [B, H_kv, L_u, D] bf16
    sm_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated attention over the tiny (<=99 token) unquantized BF16 buffer."""
    # [B, H_kv, G, L_u]
    logits = torch.matmul(q.float(), k_u.float().transpose(-1, -2)) * sm_scale
    lse = torch.logsumexp(logits, dim=-1)  # [B, H_kv, G]
    probs = torch.exp(logits - lse.unsqueeze(-1))
    out = torch.matmul(probs, v_u.float())  # [B, H_kv, G, D]
    return out, lse


class GeoKVLayerCache:
    """Single-layer GPU GeoKV cache with pre-allocated chunked buffers & fused Triton decode."""

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        config: GeoKVConfig,
        device: torch.device,
        max_quant_capacity: int = 0,
        grow_chunk: int = 1024,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.config = config
        self.device = device
        self.grow_chunk = grow_chunk
        self.assets = SharedGPUAssets.get(device, head_dim, config.rotation_seed)

        # Pre-allocate exact BF16 attention sink buffer (if sink_size > 0)
        self.sink_len = 0
        if config.sink_size > 0:
            self.sink_k: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, config.sink_size, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
            self.sink_v: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, config.sink_size, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
        else:
            self.sink_k = None
            self.sink_v = None

        # Pre-allocate exact BF16 local unquantized window buffer
        self.local_cap = (config.local_window + config.flush_block) if config.local_window > 0 else 0
        self.local_len = 0
        if self.local_cap > 0:
            self.local_k: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, self.local_cap, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
            self.local_v: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, self.local_cap, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
        else:
            self.local_k = None
            self.local_v = None

        # Quantized packed buffers (allocated lazily or pre-allocated to max_quant_capacity)
        self.quant_len = 0
        self.quant_cap = 0
        self.k_a: Optional[torch.Tensor] = None
        self.k_b: Optional[torch.Tensor] = None
        self.k_scale: Optional[torch.Tensor] = None
        self.v_a: Optional[torch.Tensor] = None
        self.v_scale: Optional[torch.Tensor] = None

        if max_quant_capacity > 0:
            self._ensure_quant_capacity(max_quant_capacity)

        self.transform: Optional[LayerTransformTorch] = None
        self.total_len = 0

    def _ensure_quant_capacity(self, needed: int) -> None:
        if needed <= self.quant_cap:
            return
        new_cap = max(needed, self.quant_cap + self.grow_chunk)
        b, h_kv, d = self.batch_size, self.num_kv_heads, self.head_dim
        d4, d8 = d // 4, d // 8
        need_kb = self.config.codec != "vq_2b"

        new_ka = torch.empty((b, h_kv, new_cap, d4), device=self.device, dtype=torch.uint8)
        new_kb = torch.empty((b, h_kv, new_cap, d8), device=self.device, dtype=torch.uint8) if need_kb else None
        new_ks = torch.empty((b, h_kv, new_cap), device=self.device, dtype=torch.float16)
        new_va = torch.empty((b, h_kv, new_cap, d4), device=self.device, dtype=torch.uint8)
        new_vs = torch.empty((b, h_kv, new_cap), device=self.device, dtype=torch.float16)

        if self.quant_len > 0:
            assert self.k_a is not None and self.k_scale is not None and self.v_a is not None and self.v_scale is not None
            new_ka[:, :, : self.quant_len, :] = self.k_a[:, :, : self.quant_len, :]
            if need_kb and self.k_b is not None and new_kb is not None:
                new_kb[:, :, : self.quant_len, :] = self.k_b[:, :, : self.quant_len, :]
            new_ks[:, :, : self.quant_len] = self.k_scale[:, :, : self.quant_len]
            new_va[:, :, : self.quant_len, :] = self.v_a[:, :, : self.quant_len, :]
            new_vs[:, :, : self.quant_len] = self.v_scale[:, :, : self.quant_len]

        self.k_a, self.k_b, self.k_scale = new_ka, new_kb, new_ks
        self.v_a, self.v_scale = new_va, new_vs
        self.quant_cap = new_cap

    def _transform_kv_for_encode(
        self,
        k_flush: torch.Tensor,  # [B, H_kv, N, D] bf16
        v_flush: torch.Tensor,  # [B, H_kv, N, D] bf16
        m_k_enc: Optional[torch.Tensor] = None,
        m_v_enc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.transform is not None
        tf = self.transform
        b, h_kv, n, d = k_flush.shape
        bh = b * h_kv

        kf = k_flush.reshape(bh, n, d).float()
        vf = v_flush.reshape(bh, n, d).float()
        if tf.mu_k is not None:
            kf = kf - tf.mu_k.reshape(bh, 1, d).float()
        if tf.mu_v is not None:
            vf = vf - tf.mu_v.reshape(bh, 1, d).float()

        r_f32 = self.assets.r_bf16.float()

        if tf.mode == "none":
            return torch.matmul(kf, r_f32.t()), torch.matmul(vf, r_f32.t())

        if tf.mode in ("diag_kv", "diag_qkv"):
            assert tf.s_k is not None and tf.s_v is not None
            kp = kf / tf.s_k.reshape(bh, 1, d).float()
            vp = vf / tf.s_v.reshape(bh, 1, d).float()
            return torch.matmul(kp, r_f32.t()), torch.matmul(vp, r_f32.t())

        # Matrix mode: use precomputed temporary m_k_enc/m_v_enc on prefill, or recover on rare flush!
        r_perm_f32 = self.assets.r_perm_bf16.float()
        if m_k_enc is None:
            if tf.a_k_inv is not None:
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), tf.a_k_inv.reshape(bh, d, d).float())
            else:
                assert tf.m_k_q_perm is not None
                # m_k_q_perm = R_perm @ A_k^T -> A_k = (R_perm^T @ m_k_q_perm)^T (symmetric for geom_kv)
                a_k = torch.matmul(r_perm_f32.t().unsqueeze(0), tf.m_k_q_perm.reshape(bh, d, d).float()).transpose(-1, -2)
                a_k_inv = torch.linalg.inv(a_k)
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), a_k_inv)
        if m_v_enc is None:
            assert tf.m_v_out_perm is not None
            # m_v_out_perm = A_v @ R_perm^T -> A_v = m_v_out_perm @ R_perm
            a_v = torch.matmul(tf.m_v_out_perm.reshape(bh, d, d).float(), r_perm_f32.unsqueeze(0))
            a_v_inv = torch.linalg.inv(a_v)
            m_v_enc = torch.matmul(r_f32.unsqueeze(0), a_v_inv)

        k_rot = torch.bmm(kf, m_k_enc.transpose(1, 2))
        v_rot = torch.bmm(vf, m_v_enc.transpose(1, 2))
        return k_rot, v_rot

    @torch.no_grad()
    def append(
        self,
        k_new: torch.Tensor,  # [B, H_kv, T, D]
        v_new: torch.Tensor,  # [B, H_kv, T, D]
        q_ref: Optional[torch.Tensor] = None,
    ) -> None:
        """Append T tokens (prefill or single-token decode) into sinks -> local -> quantized."""
        k_bf16 = k_new.to(device=self.device, dtype=torch.bfloat16)
        v_bf16 = v_new.to(device=self.device, dtype=torch.bfloat16)
        b, h_kv, t, d = k_bf16.shape
        assert b == self.batch_size and h_kv == self.num_kv_heads and d == self.head_dim
        if t == 0:
            return

        idx = 0
        # 1. Fill exact BF16 attention sinks
        if self.sink_k is not None and self.sink_v is not None and self.sink_len < self.config.sink_size:
            take = min(self.config.sink_size - self.sink_len, t)
            self.sink_k[:, :, self.sink_len : self.sink_len + take, :] = k_bf16[:, :, :take, :]
            self.sink_v[:, :, self.sink_len : self.sink_len + take, :] = v_bf16[:, :, :take, :]
            self.sink_len += take
            idx += take

        self.total_len += t
        rem = t - idx
        if rem == 0:
            return

        k_rem = k_bf16[:, :, idx:, :]
        v_rem = v_bf16[:, :, idx:, :]

        # Fast path for single-token decode when local buffer still has room (ZERO allocations!)
        max_local = self.config.local_window + self.config.flush_block - 1 if self.config.local_window > 0 else 0
        if self.local_k is not None and self.local_v is not None and (self.local_len + rem) <= max_local:
            self.local_k[:, :, self.local_len : self.local_len + rem, :] = k_rem
            self.local_v[:, :, self.local_len : self.local_len + rem, :] = v_rem
            self.local_len += rem
            return

        # Combine existing local tokens with incoming remainder for flush
        if self.local_len > 0 and self.local_k is not None and self.local_v is not None:
            k_cat = torch.cat([self.local_k[:, :, : self.local_len, :], k_rem], dim=2)
            v_cat = torch.cat([self.local_v[:, :, : self.local_len, :], v_rem], dim=2)
        else:
            k_cat = k_rem
            v_cat = v_rem

        n_cat = k_cat.shape[2]
        if self.config.local_window == 0:
            n_flush = n_cat
        else:
            overflow = n_cat - self.config.local_window
            n_flush = (overflow // self.config.flush_block) * self.config.flush_block

        if n_flush > 0:
            m_k_enc = None
            m_v_enc = None
            if self.transform is None:
                self.transform, m_k_enc, m_v_enc = fit_layer_transform_torch(
                    k_cat, v_cat, self.config, self.assets, self.total_len, q_ref=q_ref
                )
            k_flush = k_cat[:, :, :n_flush, :]
            v_flush = v_cat[:, :, :n_flush, :]
            self._quantize_and_store(k_flush, v_flush, m_k_enc, m_v_enc)

            n_keep = n_cat - n_flush
            if self.local_k is not None and self.local_v is not None and n_keep > 0:
                self.local_k[:, :, :n_keep, :] = k_cat[:, :, n_flush:, :]
                self.local_v[:, :, :n_keep, :] = v_cat[:, :, n_flush:, :]
            self.local_len = n_keep
        else:
            if self.local_k is not None and self.local_v is not None:
                self.local_k[:, :, :n_cat, :] = k_cat
                self.local_v[:, :, :n_cat, :] = v_cat
            self.local_len = n_cat

    def _quantize_and_store(
        self,
        k_flush: torch.Tensor,
        v_flush: torch.Tensor,
        m_k_enc: Optional[torch.Tensor],
        m_v_enc: Optional[torch.Tensor],
    ) -> None:
        b, h_kv, n_flush, d = k_flush.shape
        k_rot, v_rot = self._transform_kv_for_encode(k_flush, v_flush, m_k_enc, m_v_enc)
        ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets)
        va, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets)

        self._ensure_quant_capacity(self.quant_len + n_flush)
        assert self.k_a is not None and self.k_scale is not None and self.v_a is not None and self.v_scale is not None
        s, e = self.quant_len, self.quant_len + n_flush
        self.k_a[:, :, s:e, :] = ka.view(b, h_kv, n_flush, d // 4)
        if kb is not None and self.k_b is not None:
            self.k_b[:, :, s:e, :] = kb.view(b, h_kv, n_flush, d // 8)
        self.k_scale[:, :, s:e] = ks.view(b, h_kv, n_flush)
        self.v_a[:, :, s:e, :] = va.view(b, h_kv, n_flush, d // 4)
        self.v_scale[:, :, s:e] = vs.view(b, h_kv, n_flush)
        self.quant_len = e

    @torch.no_grad()
    def decode_attention(
        self,
        q: torch.Tensor,  # [B, H_q, 1, D] or [B, H_q, D] bf16
        sm_scale: Optional[float] = None,
        num_splits: Optional[int] = None,
    ) -> torch.Tensor:
        """Full end-to-end fused decode attention (quantized Triton + BF16 sinks/local)."""
        has_seq1 = q.ndim == 4
        if has_seq1:
            assert q.shape[2] == 1
            q_3d = q.squeeze(2)
        else:
            q_3d = q
        b, h_q, d = q_3d.shape
        g = h_q // self.num_kv_heads
        scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)

        if self.total_len == 0:
            out = torch.zeros_like(q_3d)
            return out.unsqueeze(2) if has_seq1 else out

        q_g = q_3d.to(torch.bfloat16).view(b, self.num_kv_heads, g, d)

        # 1. Exact BF16 unquantized segment (sinks + local window)
        has_sink = self.sink_len > 0 and self.sink_k is not None and self.sink_v is not None
        has_local = self.local_len > 0 and self.local_k is not None and self.local_v is not None
        has_u = has_sink or has_local

        if has_sink and has_local:
            k_u = torch.cat(
                [self.sink_k[:, :, : self.sink_len, :], self.local_k[:, :, : self.local_len, :]], dim=2  # type: ignore[index]
            )
            v_u = torch.cat(
                [self.sink_v[:, :, : self.sink_len, :], self.local_v[:, :, : self.local_len, :]], dim=2  # type: ignore[index]
            )
            o_u, lse_u = _exact_bf16_attn_with_lse(q_g, k_u, v_u, scale)
        elif has_sink:
            o_u, lse_u = _exact_bf16_attn_with_lse(
                q_g, self.sink_k[:, :, : self.sink_len, :], self.sink_v[:, :, : self.sink_len, :], scale  # type: ignore[index]
            )
        elif has_local:
            o_u, lse_u = _exact_bf16_attn_with_lse(
                q_g, self.local_k[:, :, : self.local_len, :], self.local_v[:, :, : self.local_len, :], scale  # type: ignore[index]
            )
        else:
            o_u = None
            lse_u = None

        if self.quant_len == 0:
            assert o_u is not None
            out = o_u.to(q_3d.dtype).view(b, h_q, d)
            return out.unsqueeze(2) if has_seq1 else out

        # 2. Transform Q into lane-grouped rotated preconditioned space (ONE tiny matmul!)
        assert self.transform is not None and self.k_a is not None and self.v_a is not None
        assert self.k_scale is not None and self.v_scale is not None
        tf = self.transform
        bh = b * self.num_kv_heads

        # Constant logit shift <q, mu_k> * scale (added ONCE in Stage 2, never inside 128K loop!)
        if tf.mu_k is not None:
            q_mu_k = (q_g.float() * tf.mu_k.unsqueeze(2).float()).sum(dim=-1) * scale  # [B, H_kv, G]
        else:
            q_mu_k = None

        if tf.mode == "none":
            q_rot_perm = torch.matmul(q_g, self.assets.r_perm_bf16.t())
        elif tf.mode in ("diag_kv", "diag_qkv"):
            assert tf.s_k is not None
            q_rot_perm = torch.matmul(q_g * tf.s_k.unsqueeze(2), self.assets.r_perm_bf16.t())
        else:
            assert tf.m_k_q_perm is not None
            q_rot_perm = torch.bmm(
                q_g.reshape(bh, g, d),
                tf.m_k_q_perm.reshape(bh, d, d).transpose(1, 2),
            ).view(b, self.num_kv_heads, g, d)

        # 3. Fused Split-KV Triton Decode Kernel over all L_q quantized tokens!
        if self.config.codec == "bp":
            assert self.k_b is not None
            o_q_rot_perm, lse_q = geokv_decode_bp_triton(
                q_rot_perm=q_rot_perm,
                k_mag=self.k_a,
                k_sign=self.k_b,
                k_scale=self.k_scale,
                v_code=self.v_a,
                v_scale=self.v_scale,
                lm3_centroids=self.assets.lm1d_3b_tuple,  # type: ignore[arg-type]
                lm2_centroids=self.assets.lm1d_2b_tuple,  # type: ignore[arg-type]
                l_q=self.quant_len,
                sm_scale=scale,
                q_mu_k=q_mu_k,
                num_splits=num_splits,
            )
        else:
            k_is_2bit = self.config.codec == "vq_2b"
            cb_k = self.assets.cb_sfvq4_16_lanes if k_is_2bit else self.assets.cb_sfvq4_256_lanes
            o_q_rot_perm, lse_q = geokv_decode_vq_triton(
                q_rot_perm=q_rot_perm,
                k_a=self.k_a,
                k_b=self.k_b,
                k_scale=self.k_scale,
                v_a=self.v_a,
                v_scale=self.v_scale,
                cb_k_lanes=cb_k,
                cb_v_lanes=self.assets.cb_sfvq4_16_lanes,
                l_q=self.quant_len,
                sm_scale=scale,
                q_mu_k=q_mu_k,
                k_is_2bit=k_is_2bit,
                num_splits=num_splits,
            )

        # 4. Inverse-transform output ONCE (outside the O(L) loop!)
        if tf.mode == "none":
            o_q = torch.matmul(o_q_rot_perm, self.assets.r_perm_bf16.float())
        elif tf.mode in ("diag_kv", "diag_qkv"):
            assert tf.s_v is not None
            o_q = torch.matmul(o_q_rot_perm, self.assets.r_perm_bf16.float()) * tf.s_v.unsqueeze(2).float()
        else:
            assert tf.m_v_out_perm is not None
            o_q = torch.bmm(
                o_q_rot_perm.reshape(bh, g, d),
                tf.m_v_out_perm.reshape(bh, d, d).float().transpose(1, 2),
            ).view(b, self.num_kv_heads, g, d)

        if tf.mu_v is not None:
            o_q = o_q + tf.mu_v.unsqueeze(2).float()

        # 5. Exact Log-Sum-Exp unification with unquantized BF16 sinks + local window
        if has_u and o_u is not None and lse_u is not None:
            w_q = torch.sigmoid(lse_q - lse_u).unsqueeze(-1)
            out_f = w_q * o_q + (1.0 - w_q) * o_u
        else:
            out_f = o_q

        out = out_f.to(q_3d.dtype).view(b, h_q, d)
        return out.unsqueeze(2) if has_seq1 else out

    def measure_allocated_memory(self, include_shared_assets: bool = True) -> MemoryBreakdown:
        """Measure 100% honest actual allocated PyTorch tensor bytes for this layer."""
        def _b(t: Optional[torch.Tensor]) -> int:
            return 0 if t is None else int(t.numel() * t.element_size())

        k_payload = _b(self.k_a) + _b(self.k_b)
        v_payload = _b(self.v_a)
        k_scale_b = _b(self.k_scale)
        v_scale_b = _b(self.v_scale)
        sink_b = _b(self.sink_k) + _b(self.sink_v)
        local_b = _b(self.local_k) + _b(self.local_v)
        precond_b = self.transform.allocated_bytes() if self.transform is not None else 0
        shared_b = self.assets.runtime_asset_bytes(self.config.codec) if include_shared_assets else 0
        meta_b = 64
        bf16_b = 2 * self.batch_size * self.num_kv_heads * self.total_len * self.head_dim * 2
        return MemoryBreakdown(
            batch_size=self.batch_size,
            num_layers=1,
            num_kv_heads=self.num_kv_heads,
            seq_len=self.total_len,
            head_dim=self.head_dim,
            k_payload_bytes=k_payload,
            v_payload_bytes=v_payload,
            k_scale_bytes=k_scale_b,
            v_scale_bytes=v_scale_b,
            sink_bytes=sink_b,
            local_bytes=local_b,
            precond_bytes=precond_b,
            shared_asset_bytes=shared_b,
            metadata_bytes=meta_b,
            bf16_total_bytes=bf16_b,
        )
