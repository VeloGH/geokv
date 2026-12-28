"""GeoKVLayerCache: Low-VRAM chunked GPU streaming KV-cache with unified contiguous
[sinks|local] buffer, 2-kernel fused Triton decode, batched masking, and strict
zero-omission byte accounting.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from .accounting import MemoryBreakdown, measure_torch_tensor_bytes
from .config import GeoKVConfig
from .kernels import decode_fused as _df
from .kernels.decode_fused import (
    DeviceScratchPool,
    ScratchWorkspace,
    _choose_num_splits_cached,
    _current_stream_id,
    _is_stream_capturing,
    geokv_fused_decode_e2e,
    run_fast_decode_plan,
    try_build_fast_decode_plan,
)
from .quantize import (
    LayerTransformTorch,
    SharedGPUAssets,
    encode_k_torch,
    encode_v_torch,
    fit_layer_transform_torch,
)


def parse_attention_mask_bounds(
    attention_mask: torch.Tensor,
    total_len: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract per-batch (pad_lens, valid_lens) from a 2D [B, L] or 4D [B, H, Q, L] attention mask.

    Supports both left-padded (HF batched generation) and right-padded sequences, provided
    every batch row's active positions form a single contiguous span `[pad_len, valid_len)`.
    Raises `ValueError` on non-contiguous interior-masked rows (e.g. `[1, 1, 0, 0, 1]`) or
    per-head varying 4D masks. Returns `(None, None)` if all tokens are unmasked so the fast
    unmasked kernel runs.
    """
    if attention_mask.ndim == 4:
        m_all = attention_mask[:, :, -1, :total_len]
        mask_all = m_all if m_all.dtype == torch.bool else (m_all >= -1e4)
        if mask_all.shape[1] > 1 and not bool((mask_all == mask_all[:, :1, :]).all()):
            raise ValueError(
                "Per-head varying 4D attention_mask is unsupported by fused GeoKV bounds."
            )
        mask_2d = mask_all[:, 0, :]
    elif attention_mask.ndim == 2:
        m = attention_mask[:, :total_len]
        mask_2d = m if m.dtype == torch.bool else (m != 0)
    else:
        raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}; expected 2 or 4")

    if bool(mask_2d.all()):
        return None, None

    b, l_m = mask_2d.shape
    idx = torch.arange(l_m, device=mask_2d.device, dtype=torch.int32).unsqueeze(0).expand(b, l_m)
    has_any = mask_2d.any(dim=1)
    first_valid = torch.where(mask_2d, idx, torch.full_like(idx, l_m)).amin(dim=1)
    last_valid_plus1 = torch.where(mask_2d, idx + 1, torch.zeros_like(idx)).amax(dim=1)
    pad_lens = torch.where(has_any, first_valid, torch.zeros_like(first_valid)).to(torch.int32)
    valid_lens = torch.where(has_any, last_valid_plus1, torch.zeros_like(last_valid_plus1)).to(torch.int32)

    active_counts = mask_2d.to(torch.int32).sum(dim=1)
    expected_counts = valid_lens - pad_lens
    if not bool((active_counts == expected_counts).all()):
        raise ValueError(
            "Non-contiguous attention_mask is unsupported by fused GeoKV bounds "
            "(found masked interior positions inside [pad_len, valid_len))."
        )
    return pad_lens, valid_lens


class GeoKVLayerCache:
    """Single-layer GPU GeoKV cache with unified contiguous BF16 [sinks|local] buffer
    and 2-kernel fused Split-KV Triton decode (1 kernel when `quant_len == 0`).
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        config: GeoKVConfig,
        device: torch.device,
        max_quant_capacity: int = 0,
        grow_chunk: int = 128,
        expected_total_len: Optional[int] = None,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.config = config
        self.device = device
        self.grow_chunk = max(config.flush_block, grow_chunk)
        self.expected_total_len = expected_total_len
        self.assets = SharedGPUAssets.get(device, head_dim, config.rotation_seed)

        # Single contiguous BF16 buffer storing [sinks (0..S-1) | local (S..S+local_cap-1)]
        # Exact match to accounting.py: local_cap = local_window + flush_block - 1 when local_window > 0.
        self.sink_cap = config.sink_size
        self.local_cap = (config.local_window + config.flush_block - 1) if config.local_window > 0 else 0
        self.unquant_cap = self.sink_cap + self.local_cap
        self.sink_len = 0
        self.local_len = 0

        if self.unquant_cap > 0:
            self.unquant_k: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, self.unquant_cap, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
            self.unquant_v: Optional[torch.Tensor] = torch.empty(
                (batch_size, num_kv_heads, self.unquant_cap, head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
        else:
            self.unquant_k = None
            self.unquant_v = None

        # Quantized packed buffers (allocated lazily or pre-allocated to max_quant_capacity)
        self.quant_len = 0
        self.quant_cap = 0
        self.k_a: Optional[torch.Tensor] = None
        self.k_b: Optional[torch.Tensor] = None
        self.k_scale: Optional[torch.Tensor] = None
        self.v_a: Optional[torch.Tensor] = None
        self.v_b: Optional[torch.Tensor] = None
        self.v_scale: Optional[torch.Tensor] = None

        self.transform: Optional[LayerTransformTorch] = None
        self._sink_offsets: Optional[torch.Tensor] = None  # [B] int32 for left-padded batches
        self._pad_lens: Optional[torch.Tensor] = None      # [B] int32 initial left-pad lengths
        self.total_len = 0
        self._dev_idx: int = (
            (torch.cuda.current_device() if device.index is None else int(device.index))
            if device.type == "cuda"
            else 0
        )
        self._sm_count: int = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if device.type == "cuda"
            else 1
        )
        self._scratch_pool: DeviceScratchPool = DeviceScratchPool.get(device)
        self._buf_version: int = 0
        self._fast_plan: Optional[Tuple] = None
        self.last_scratch_ptrs: Optional[Tuple[int, int]] = None

        if max_quant_capacity > 0:
            self._ensure_quant_capacity(max_quant_capacity)

    def invalidate_decode_plan(self) -> None:
        self._buf_version += 1
        self._fast_plan = None

    @torch.no_grad()
    def reorder_batch(self, indices: torch.Tensor) -> None:
        """Remap ALL per-batch state (packed buffers, unquant tail/sinks, transform,
        sink offsets, pad lengths, and batch_size) according to `indices`."""
        idx_d = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        new_b = int(idx_d.numel())
        if new_b == 0:
            raise ValueError("Cannot reorder GeoKVLayerCache to an empty batch (0 indices).")
        if int(idx_d.min().item()) < 0 or int(idx_d.max().item()) >= self.batch_size:
            raise IndexError(
                f"Batch reorder index out of range [0, {self.batch_size})"
            )
        if self.unquant_k is not None and self.unquant_v is not None:
            self.unquant_k = self.unquant_k.index_select(0, idx_d).contiguous()
            self.unquant_v = self.unquant_v.index_select(0, idx_d).contiguous()
        if self.k_a is not None:
            self.k_a = self.k_a.index_select(0, idx_d).contiguous()
        if self.k_b is not None:
            self.k_b = self.k_b.index_select(0, idx_d).contiguous()
        if self.k_scale is not None:
            self.k_scale = self.k_scale.index_select(0, idx_d).contiguous()
        if self.v_a is not None:
            self.v_a = self.v_a.index_select(0, idx_d).contiguous()
        if self.v_b is not None:
            self.v_b = self.v_b.index_select(0, idx_d).contiguous()
        if self.v_scale is not None:
            self.v_scale = self.v_scale.index_select(0, idx_d).contiguous()
        if self._sink_offsets is not None:
            self._sink_offsets = self._sink_offsets.index_select(0, idx_d).contiguous()
        if self._pad_lens is not None:
            self._pad_lens = self._pad_lens.index_select(0, idx_d).contiguous()
        if self.transform is not None:
            tf = self.transform
            for attr in ("mu_k", "mu_v", "s_k", "s_v", "m_k_q_perm", "m_v_out_perm", "a_k_inv"):
                val = getattr(tf, attr)
                if val is not None:
                    setattr(tf, attr, val.index_select(0, idx_d).contiguous())
        self.batch_size = new_b
        self.invalidate_decode_plan()

    @torch.no_grad()
    def exact_unquant_kv_with_incoming(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Concatenate still-exact `[sinks | local | incoming]` K/V before the first flush.

        Requires `self.quant_len == 0` (all prior tokens still reside unquantized in
        `unquant_k`/`unquant_v`). Used by chunked prefill so a continuation chunk that
        triggers the first transform fit attends over exact K/V rather than suffix-fitted
        quantized reconstructions.
        """
        assert self.quant_len == 0, "exact_unquant_kv_with_incoming requires quant_len == 0"
        assert self._sink_offsets is None or bool((self._sink_offsets == 0).all())
        parts_k = []
        parts_v = []
        if self.sink_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            parts_k.append(self.unquant_k[:, :, : self.sink_len, :].to(device=k_new.device, dtype=k_new.dtype))
            parts_v.append(self.unquant_v[:, :, : self.sink_len, :].to(device=v_new.device, dtype=v_new.dtype))
        if self.local_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            loc_s = self.sink_cap
            parts_k.append(
                self.unquant_k[:, :, loc_s : loc_s + self.local_len, :].to(device=k_new.device, dtype=k_new.dtype)
            )
            parts_v.append(
                self.unquant_v[:, :, loc_s : loc_s + self.local_len, :].to(device=v_new.device, dtype=v_new.dtype)
            )
        parts_k.append(k_new)
        parts_v.append(v_new)
        if len(parts_k) == 1:
            return k_new, v_new
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)

    @property
    def sink_k(self) -> Optional[torch.Tensor]:
        if self.unquant_k is None or self.sink_cap == 0:
            return None
        return self.unquant_k[:, :, : self.sink_cap, :]

    @property
    def sink_v(self) -> Optional[torch.Tensor]:
        if self.unquant_v is None or self.sink_cap == 0:
            return None
        return self.unquant_v[:, :, : self.sink_cap, :]

    @property
    def local_k(self) -> Optional[torch.Tensor]:
        if self.unquant_k is None or self.local_cap == 0:
            return None
        return self.unquant_k[:, :, self.sink_cap : self.sink_cap + self.local_cap, :]

    @property
    def local_v(self) -> Optional[torch.Tensor]:
        if self.unquant_v is None or self.local_cap == 0:
            return None
        return self.unquant_v[:, :, self.sink_cap : self.sink_cap + self.local_cap, :]

    def _ensure_quant_capacity(self, needed: int) -> None:
        if needed <= self.quant_cap:
            return
        if self.quant_cap == 0:
            # Exact-fit on initial prefill (zero slack!)
            new_cap = needed
        else:
            # Bounded adaptive slack: keeps live autoregressive decode strictly < 3.0 b/e even at 4K!
            fb = self.config.flush_block
            prop_slack = max(fb, ((needed // 32) // fb) * fb)
            extra = min(self.grow_chunk, prop_slack)
            new_cap = max(needed, self.quant_cap + extra)

        b, h_kv, d = self.batch_size, self.num_kv_heads, self.head_dim
        d4, d8 = d // 4, d // 8
        need_kb = self.config.codec != "vq_2b"
        is_vq8 = self.config.codec == "vq8"
        va_cols = d8 if is_vq8 else d4

        new_ka = torch.empty((b, h_kv, new_cap, d4), device=self.device, dtype=torch.uint8)
        new_kb = torch.empty((b, h_kv, new_cap, d8), device=self.device, dtype=torch.uint8) if need_kb else None
        new_ks = torch.empty((b, h_kv, new_cap), device=self.device, dtype=torch.float16)
        new_va = torch.empty((b, h_kv, new_cap, va_cols), device=self.device, dtype=torch.uint8)
        new_vb = torch.empty((b, h_kv, new_cap, d8), device=self.device, dtype=torch.uint8) if is_vq8 else None
        new_vs = torch.empty((b, h_kv, new_cap), device=self.device, dtype=torch.float16)

        if self.quant_len > 0:
            assert self.k_a is not None and self.k_scale is not None and self.v_a is not None and self.v_scale is not None
            new_ka[:, :, : self.quant_len, :] = self.k_a[:, :, : self.quant_len, :]
            if need_kb and self.k_b is not None and new_kb is not None:
                new_kb[:, :, : self.quant_len, :] = self.k_b[:, :, : self.quant_len, :]
            new_ks[:, :, : self.quant_len] = self.k_scale[:, :, : self.quant_len]
            new_va[:, :, : self.quant_len, :] = self.v_a[:, :, : self.quant_len, :]
            if is_vq8 and self.v_b is not None and new_vb is not None:
                new_vb[:, :, : self.quant_len, :] = self.v_b[:, :, : self.quant_len, :]
            new_vs[:, :, : self.quant_len] = self.v_scale[:, :, : self.quant_len]

        self.k_a, self.k_b, self.k_scale = new_ka, new_kb, new_ks
        self.v_a, self.v_b, self.v_scale = new_va, new_vb, new_vs
        self.quant_cap = new_cap
        self._buf_version += 1
        self._fast_plan = None

    def _compute_encode_matrices(
        self,
        m_k_enc: Optional[torch.Tensor],
        m_v_enc: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Prepare canonical FP32 rotation/encode matrices once per flush (tiny [BH, D, D])."""
        assert self.transform is not None
        tf = self.transform
        r_f32 = self.assets.get_r_canonical_f32()
        if tf.mode in ("none", "diag_kv", "diag_qkv"):
            return None, None, r_f32

        bh = self.batch_size * self.num_kv_heads
        d = self.head_dim
        r_perm_f32 = self.assets.r_perm_bf16.float()
        if m_k_enc is None:
            if tf.a_k_inv is not None:
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), tf.a_k_inv.reshape(bh, d, d).float())
            else:
                assert tf.m_k_q_perm is not None
                a_k = torch.matmul(r_perm_f32.t().unsqueeze(0), tf.m_k_q_perm.reshape(bh, d, d).float()).transpose(-1, -2)
                a_k_inv = torch.linalg.inv(a_k)
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), a_k_inv)
        if m_v_enc is None:
            assert tf.m_v_out_perm is not None
            a_v = torch.matmul(tf.m_v_out_perm.reshape(bh, d, d).float(), r_perm_f32.unsqueeze(0))
            a_v_inv = torch.linalg.inv(a_v)
            m_v_enc = torch.matmul(r_f32.unsqueeze(0), a_v_inv)
        return m_k_enc, m_v_enc, r_f32

    @torch.no_grad()
    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        q_ref: Optional[torch.Tensor] = None,
        expected_total_len: Optional[int] = None,
        pad_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """Append T tokens (prefill, chunked prefill, or single-token decode) with bounded VRAM.

        When `pad_lens` ([B] int32 left-pad counts) is supplied on initial prefill, each batch
        item preserves its true first `sink_size` non-pad tokens in exact BF16 and fits
        centering/preconditioning statistics strictly over valid non-pad tokens.
        """
        k_bf16 = k_new.to(device=self.device, dtype=torch.bfloat16)
        v_bf16 = v_new.to(device=self.device, dtype=torch.bfloat16)
        b, h_kv, t, d = k_bf16.shape
        assert b == self.batch_size and h_kv == self.num_kv_heads and d == self.head_dim
        if t == 0:
            return

        if expected_total_len is not None:
            self.expected_total_len = max(expected_total_len, self.expected_total_len or 0)

        # Detect left-padded initial prefill so per-batch true attention sinks & clean stats are preserved
        was_empty = self.total_len == 0
        use_per_batch_sinks = (
            was_empty
            and pad_lens is not None
            and self.sink_cap > 0
            and t >= self.sink_cap
            and self.unquant_k is not None
            and self.unquant_v is not None
        )
        pad_t: Optional[torch.Tensor] = None
        if pad_lens is not None:
            pad_t = pad_lens.to(device=self.device, dtype=torch.int32).contiguous()
            if was_empty:
                self._pad_lens = pad_t

        idx = 0
        # 1. Fill exact BF16 attention sinks (slots 0..sink_cap-1)
        if self.unquant_k is not None and self.unquant_v is not None and self.sink_len < self.sink_cap:
            take = min(self.sink_cap - self.sink_len, t)
            if use_per_batch_sinks and pad_t is not None and take == self.sink_cap:
                rem_est = t - take
                if self.config.local_window == 0:
                    n_flush_est = rem_est
                elif rem_est <= self.local_cap:
                    n_flush_est = 0
                else:
                    n_flush_est = ((rem_est - self.config.local_window) // self.config.flush_block) * self.config.flush_block
                sink_offs = torch.where(pad_t <= n_flush_est, pad_t, torch.zeros_like(pad_t))
                for bi in range(b):
                    s0 = int(sink_offs[bi].item())
                    self.unquant_k[bi, :, :take, :] = k_bf16[bi, :, s0 : s0 + take, :]
                    self.unquant_v[bi, :, :take, :] = v_bf16[bi, :, s0 : s0 + take, :]
                self._sink_offsets = sink_offs
            else:
                self.unquant_k[:, :, self.sink_len : self.sink_len + take, :] = k_bf16[:, :, :take, :]
                self.unquant_v[:, :, self.sink_len : self.sink_len + take, :] = v_bf16[:, :, :take, :]
            self.sink_len += take
            idx += take

        self.total_len += t
        rem = t - idx
        if rem == 0:
            return

        k_rem = k_bf16[:, :, idx:, :]
        v_rem = v_bf16[:, :, idx:, :]

        # Fast path for single-token decode when local window still has room (ZERO allocations!)
        max_local = self.local_cap
        if (
            self.unquant_k is not None
            and self.unquant_v is not None
            and self.local_cap > 0
            and (self.local_len + rem) <= max_local
        ):
            pos = self.sink_cap + self.local_len
            self.unquant_k[:, :, pos : pos + rem, :] = k_rem
            self.unquant_v[:, :, pos : pos + rem, :] = v_rem
            self.local_len += rem
            return

        # Combine existing local tokens with incoming remainder for flush
        if self.local_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            loc_s = self.sink_cap
            loc_e = self.sink_cap + self.local_len
            k_cat = torch.cat([self.unquant_k[:, :, loc_s:loc_e, :], k_rem], dim=2)
            v_cat = torch.cat([self.unquant_v[:, :, loc_s:loc_e, :], v_rem], dim=2)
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
                eff_len = max(self.total_len, self.expected_total_len or 0)
                eff_pad = self._pad_lens if self._pad_lens is not None else pad_t
                if eff_pad is not None:
                    if self._sink_offsets is not None:
                        q_first_glob = torch.maximum(eff_pad, self._sink_offsets + self.sink_len)
                    else:
                        q_first_glob = eff_pad
                    fit_offsets: Optional[torch.Tensor] = torch.clamp(q_first_glob - self.sink_len, min=0)
                else:
                    fit_offsets = None
                self.transform, m_k_enc, m_v_enc = fit_layer_transform_torch(
                    k_cat, v_cat, self.config, self.assets, eff_len, q_ref=q_ref,
                    token_start_offsets=fit_offsets,
                )
                self._buf_version += 1
                self._fast_plan = None
            k_flush = k_cat[:, :, :n_flush, :]
            v_flush = v_cat[:, :, :n_flush, :]
            self._quantize_and_store_chunked(k_flush, v_flush, m_k_enc, m_v_enc)

            n_keep = n_cat - n_flush
            if self.unquant_k is not None and self.unquant_v is not None and self.local_cap > 0 and n_keep > 0:
                self.unquant_k[:, :, self.sink_cap : self.sink_cap + n_keep, :] = k_cat[:, :, n_flush:, :]
                self.unquant_v[:, :, self.sink_cap : self.sink_cap + n_keep, :] = v_cat[:, :, n_flush:, :]
            self.local_len = n_keep
        else:
            if self.unquant_k is not None and self.unquant_v is not None and self.local_cap > 0:
                self.unquant_k[:, :, self.sink_cap : self.sink_cap + n_cat, :] = k_cat
                self.unquant_v[:, :, self.sink_cap : self.sink_cap + n_cat, :] = v_cat
            self.local_len = n_cat

    def _quantize_and_store_chunked(
        self,
        k_flush: torch.Tensor,
        v_flush: torch.Tensor,
        m_k_enc: Optional[torch.Tensor],
        m_v_enc: Optional[torch.Tensor],
        chunk_tokens: int = 2048,
    ) -> None:
        """Chunked transform + bit-packed encode: bounds peak temp VRAM to < ~20 MB even at 128K!"""
        assert self.transform is not None
        tf = self.transform
        b, h_kv, n_flush, d = k_flush.shape
        bh = b * h_kv
        d4, d8 = d // 4, d // 8
        is_vq8 = self.config.codec == "vq8"
        va_cols = d8 if is_vq8 else d4

        self._ensure_quant_capacity(self.quant_len + n_flush)
        assert self.k_a is not None and self.k_scale is not None and self.v_a is not None and self.v_scale is not None

        m_k_enc, m_v_enc, r_f32 = self._compute_encode_matrices(m_k_enc, m_v_enc)
        r_t = r_f32.t().contiguous()
        mu_k_f = tf.mu_k.reshape(bh, 1, d).float() if tf.mu_k is not None else None
        mu_v_f = tf.mu_v.reshape(bh, 1, d).float() if tf.mu_v is not None else None
        inv_sk_f = (1.0 / tf.s_k.reshape(bh, 1, d).float()) if tf.s_k is not None else None
        inv_sv_f = (1.0 / tf.s_v.reshape(bh, 1, d).float()) if tf.s_v is not None else None
        mk_t = m_k_enc.transpose(1, 2).contiguous() if m_k_enc is not None else None
        mv_t = m_v_enc.transpose(1, 2).contiguous() if m_v_enc is not None else None

        k_flat = k_flush.reshape(bh, n_flush, d)
        v_flat = v_flush.reshape(bh, n_flush, d)
        eff_chunk = max(1, min(chunk_tokens, 32768 // max(bh, 1)))
        base_pos = self.quant_len

        for c0 in range(0, n_flush, eff_chunk):
            c1 = min(c0 + eff_chunk, n_flush)
            cn = c1 - c0
            kc = k_flat[:, c0:c1, :].float()
            vc = v_flat[:, c0:c1, :].float()
            if mu_k_f is not None:
                kc = kc - mu_k_f
            if mu_v_f is not None:
                vc = vc - mu_v_f

            if tf.mode == "none":
                k_rot = torch.matmul(kc, r_t)
                v_rot = torch.matmul(vc, r_t)
            elif tf.mode in ("diag_kv", "diag_qkv"):
                assert inv_sk_f is not None and inv_sv_f is not None
                k_rot = torch.matmul(kc * inv_sk_f, r_t)
                v_rot = torch.matmul(vc * inv_sv_f, r_t)
            else:
                assert mk_t is not None and mv_t is not None
                k_rot = torch.bmm(kc, mk_t)
                v_rot = torch.bmm(vc, mv_t)

            ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=cn)
            va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=cn)

            dst_s = base_pos + c0
            dst_e = base_pos + c1
            self.k_a[:, :, dst_s:dst_e, :] = ka.view(b, h_kv, cn, d4)
            if kb is not None and self.k_b is not None:
                self.k_b[:, :, dst_s:dst_e, :] = kb.view(b, h_kv, cn, d8)
            self.k_scale[:, :, dst_s:dst_e] = ks.view(b, h_kv, cn)
            self.v_a[:, :, dst_s:dst_e, :] = va.view(b, h_kv, cn, va_cols)
            if vb is not None and self.v_b is not None:
                self.v_b[:, :, dst_s:dst_e, :] = vb.view(b, h_kv, cn, d8)
            self.v_scale[:, :, dst_s:dst_e] = vs.view(b, h_kv, cn)

        self.quant_len = base_pos + n_flush

    @torch.no_grad()
    def decode_attention(
        self,
        q: torch.Tensor,  # [B, H_q, 1, D] or [B, H_q, D] bf16
        sm_scale: Optional[float] = None,
        num_splits: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pad_lens: Optional[torch.Tensor] = None,
        valid_lens: Optional[torch.Tensor] = None,
        workspace: Optional[ScratchWorkspace] = None,
    ) -> torch.Tensor:
        """Full end-to-end 2-kernel fused decode attention (1 kernel when quant_len == 0)."""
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

        if attention_mask is not None and pad_lens is None and valid_lens is None:
            pad_lens, valid_lens = parse_attention_mask_bounds(attention_mask, self.total_len)

        is_capturing = _is_stream_capturing(self.device)
        stream_id = _current_stream_id(self.device)

        # Ultra-low-overhead unmasked decode fast path (~20us Python vs ~90us full dispatch)
        # Never reuse eager stream plans during CUDA Graph capture (capture uses graph-private buffers).
        qlen = self.quant_len
        if (
            qlen > 0
            and not is_capturing
            and pad_lens is None
            and valid_lens is None
            and q_3d.dtype is torch.bfloat16
            and q_3d.is_contiguous()
            and (q_3d.data_ptr() & 15) == 0
            and _df._DIRECT_DISPATCH_SUPPORTED
            and not _df._triton_hooks_active()
        ):
            if num_splits is None:
                if qlen <= 512:
                    splits = 1
                else:
                    max_by_len = min(64, qlen >> 9)
                    splits = _choose_num_splits_cached(
                        b * self.num_kv_heads, max_by_len, qlen >= 16384, self._sm_count
                    )
            else:
                splits = int(num_splits)
            l_bucket = 0 if qlen < 4096 else (1 if qlen < 24576 else 2)
            l_u = self.sink_len + self.local_len
            has_unquant = l_u > 0 and self.unquant_k is not None and self.unquant_v is not None
            pool = self._scratch_pool
            ws = pool.get_workspace(stream_id=stream_id, workspace=workspace)
            plan = self._fast_plan
            plan_key = (
                _df._DIRECT_CACHE_GEN,
                self._buf_version,
                stream_id,
                ws.workspace_id,
                g,
                splits,
                l_bucket,
                has_unquant,
            )
            if (
                plan is not None
                and plan[0] == plan_key
                and plan[1] is ws._part_o
                and plan[2] is ws._part_lse
            ):
                ws._wait_if_cross_stream()
                out_fast = run_fast_decode_plan(
                    plan, q_3d, qlen, self.sink_len, l_u, scale, self.device
                )
                if out_fast is not None:
                    ws.record_usage()
                    if ws._part_o is not None and ws._part_lse is not None:
                        self.last_scratch_ptrs = (int(ws._part_o.data_ptr()), int(ws._part_lse.data_ptr()))
                    out = out_fast.view(b, h_q, d)
                    return out.unsqueeze(2) if has_seq1 else out

        q_g = q_3d.to(torch.bfloat16).view(b, self.num_kv_heads, g, d)
        ptrs_out: List[Tuple[int, int]] = []

        out_g = geokv_fused_decode_e2e(
            q_g=q_g,
            codec=self.config.codec,
            assets=self.assets,
            transform=self.transform,
            k_a=self.k_a,
            k_b=self.k_b,
            k_scale=self.k_scale,
            v_a=self.v_a,
            v_b=self.v_b,
            v_scale=self.v_scale,
            unquant_k=self.unquant_k,
            unquant_v=self.unquant_v,
            sink_len=self.sink_len,
            quant_len=self.quant_len,
            local_len=self.local_len,
            sm_scale=scale,
            num_splits=num_splits,
            pad_lens=pad_lens,
            valid_lens=valid_lens,
            sink_offsets=self._sink_offsets,
            workspace=workspace,
            scratch_ptrs_out=ptrs_out,
        )
        if ptrs_out:
            self.last_scratch_ptrs = ptrs_out[-1]

        # Populate per-layer fast-path plan once kernels are compiled & cached (eager mode only!)
        if (
            qlen > 0
            and not is_capturing
            and pad_lens is None
            and valid_lens is None
            and q_3d.dtype is torch.bfloat16
        ):
            if num_splits is None:
                if qlen <= 512:
                    splits = 1
                else:
                    max_by_len = min(64, qlen >> 9)
                    splits = _choose_num_splits_cached(
                        b * self.num_kv_heads, max_by_len, qlen >= 16384, self._sm_count
                    )
            else:
                splits = int(num_splits)
            l_bucket = 0 if qlen < 4096 else (1 if qlen < 24576 else 2)
            has_unquant = (self.sink_len + self.local_len) > 0 and self.unquant_k is not None and self.unquant_v is not None
            self._fast_plan = try_build_fast_decode_plan(
                self, g, splits, l_bucket, has_unquant, workspace=workspace
            )

        out = out_g.to(q_3d.dtype).view(b, h_q, d)
        return out.unsqueeze(2) if has_seq1 else out

    @torch.no_grad()
    def dequantize_all_bf16(self, chunk_tokens: int = 2048) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full [B, H_kv, total_len, D] BF16 (K, V) transiently (ONLY for chunked prefill q_len > 1!).

        Never called during decode (`q_len == 1`), which always executes the fused Triton kernel directly.
        """
        b, h_kv, d = self.batch_size, self.num_kv_heads, self.head_dim
        k_out = torch.empty((b, h_kv, self.total_len, d), device=self.device, dtype=torch.bfloat16)
        v_out = torch.empty((b, h_kv, self.total_len, d), device=self.device, dtype=torch.bfloat16)
        pos = 0
        if self.sink_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            k_out[:, :, : self.sink_len, :] = self.unquant_k[:, :, : self.sink_len, :]
            v_out[:, :, : self.sink_len, :] = self.unquant_v[:, :, : self.sink_len, :]
            pos += self.sink_len

        if self.quant_len > 0:
            assert self.transform is not None and self.k_a is not None and self.v_a is not None
            assert self.k_scale is not None and self.v_scale is not None
            tf = self.transform
            bh = b * h_kv
            r_f32 = self.assets.get_r_canonical_f32()
            r_perm_f32 = self.assets.r_perm_bf16.float()
            enc = self.assets.get_encode_tables(self.config.codec)
            mu_k_f = tf.mu_k.reshape(bh, 1, d).float() if tf.mu_k is not None else None
            mu_v_f = tf.mu_v.reshape(bh, 1, d).float() if tf.mu_v is not None else None
            sk_f = tf.s_k.reshape(bh, 1, d).float() if tf.s_k is not None else None
            sv_f = tf.s_v.reshape(bh, 1, d).float() if tf.s_v is not None else None
            if tf.mode in ("geom_kv", "geom_qkv"):
                assert tf.m_k_q_perm is not None and tf.m_v_out_perm is not None
                a_k = torch.matmul(r_perm_f32.t().unsqueeze(0), tf.m_k_q_perm.reshape(bh, d, d).float()).transpose(-1, -2)
                a_v = torch.matmul(tf.m_v_out_perm.reshape(bh, d, d).float(), r_perm_f32.unsqueeze(0))
                rk_inv = torch.matmul(r_f32.unsqueeze(0), a_k.transpose(-1, -2))
                rv_inv = torch.matmul(r_f32.unsqueeze(0), a_v.transpose(-1, -2))
            else:
                rk_inv = None
                rv_inv = None

            shifts2 = torch.tensor([0, 2, 4, 6], device=self.device, dtype=torch.uint8)
            shifts8 = torch.arange(8, device=self.device, dtype=torch.uint8)
            shifts4 = torch.tensor([4, 5, 6, 7], device=self.device, dtype=torch.uint8)
            codec = self.config.codec
            for c0 in range(0, self.quant_len, chunk_tokens):
                c1 = min(c0 + chunk_tokens, self.quant_len)
                cn = c1 - c0
                ka_c = self.k_a[:, :, c0:c1, :].reshape(bh, cn, -1)
                ks_c = self.k_scale[:, :, c0:c1].reshape(bh, cn, 1).float()
                if codec == "bm":
                    assert self.k_b is not None
                    kb_c = self.k_b[:, :, c0:c1, :].reshape(bh, cn, -1)
                    lo2 = ((ka_c.unsqueeze(-1) >> shifts2) & 3).reshape(bh, cn, d)
                    hi1 = ((kb_c.unsqueeze(-1) >> shifts8) & 1).reshape(bh, cn, d)
                    ku = ((lo2 | (hi1 << 2)).float() - 3.5) * ks_c
                elif codec == "bp":
                    assert self.k_b is not None
                    kb_c = self.k_b[:, :, c0:c1, :].reshape(bh, cn, -1)
                    mag_i = ((ka_c.unsqueeze(-1) >> shifts2) & 3).reshape(bh, cn, d).long()
                    sbits = ((kb_c.unsqueeze(-1) >> shifts8) & 1).reshape(bh, cn, d)
                    ku = torch.where(sbits != 0, -enc["lm1d_3b"][mag_i], enc["lm1d_3b"][mag_i]) * ks_c
                elif codec in ("vq", "vq8"):
                    assert self.k_b is not None
                    kb_c = self.k_b[:, :, c0:c1, :].reshape(bh, cn, -1)
                    mags = enc["cb256"][ka_c.long()].reshape(bh, cn, d)
                    sbits = ((kb_c.unsqueeze(-1) >> shifts8) & 1).reshape(bh, cn, d)
                    ku = torch.where(sbits != 0, -mags, mags) * ks_c
                else:  # vq_2b
                    mags = enc["cb16"][(ka_c & 0x0F).long()]
                    sbits = (ka_c.unsqueeze(-1) >> shifts4) & 1
                    ku = torch.where(sbits != 0, -mags, mags).reshape(bh, cn, d) * ks_c

                va_c = self.v_a[:, :, c0:c1, :].reshape(bh, cn, -1)
                vs_c = self.v_scale[:, :, c0:c1].reshape(bh, cn, 1).float()
                if codec in ("bm", "bp"):
                    code2 = ((va_c.unsqueeze(-1) >> shifts2) & 3).reshape(bh, cn, d)
                    mags = enc["lm1d_2b"][(code2 & 1).long()]
                    vu = torch.where((code2 & 2) != 0, -mags, mags) * vs_c
                elif codec in ("vq", "vq_2b"):
                    mags = enc["cb16"][(va_c & 0x0F).long()]
                    sbits = (va_c.unsqueeze(-1) >> shifts4) & 1
                    vu = torch.where(sbits != 0, -mags, mags).reshape(bh, cn, d) * vs_c
                else:  # vq8
                    assert self.v_b is not None
                    vb_c = self.v_b[:, :, c0:c1, :].reshape(bh, cn, -1)
                    mags = enc["cb8"][va_c.long()].reshape(bh, cn, d)
                    sbits = ((vb_c.unsqueeze(-1) >> shifts8) & 1).reshape(bh, cn, d)
                    vu = torch.where(sbits != 0, -mags, mags) * vs_c

                if tf.mode in ("none", "diag_kv", "diag_qkv"):
                    kr = torch.matmul(ku, r_f32)
                    vr = torch.matmul(vu, r_f32)
                    if sk_f is not None:
                        kr = kr * sk_f
                    if sv_f is not None:
                        vr = vr * sv_f
                else:
                    assert rk_inv is not None and rv_inv is not None
                    kr = torch.bmm(ku, rk_inv)
                    vr = torch.bmm(vu, rv_inv)
                if mu_k_f is not None:
                    kr = kr + mu_k_f
                if mu_v_f is not None:
                    vr = vr + mu_v_f

                k_out[:, :, pos + c0 : pos + c1, :] = kr.to(torch.bfloat16).view(b, h_kv, cn, d)
                v_out[:, :, pos + c0 : pos + c1, :] = vr.to(torch.bfloat16).view(b, h_kv, cn, d)
            pos += self.quant_len

        if self.local_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            loc_s = self.sink_cap
            k_out[:, :, pos : pos + self.local_len, :] = self.unquant_k[:, :, loc_s : loc_s + self.local_len, :]
            v_out[:, :, pos : pos + self.local_len, :] = self.unquant_v[:, :, loc_s : loc_s + self.local_len, :]

        if self._sink_offsets is not None and self.sink_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            for bi in range(b):
                s0 = int(self._sink_offsets[bi].item())
                if s0 > 0 and s0 + self.sink_len <= self.total_len:
                    k_out[bi, :, s0 : s0 + self.sink_len, :] = self.unquant_k[bi, :, : self.sink_len, :]
                    v_out[bi, :, s0 : s0 + self.sink_len, :] = self.unquant_v[bi, :, : self.sink_len, :]
        return k_out, v_out

    def layer_storage_tensors(self, prefix: str = "") -> Dict[str, Optional[torch.Tensor]]:
        """Return every tensor owned by this layer (including `_sink_offsets` and `_pad_lens`)."""
        p = f"{prefix}_" if prefix else ""
        t_map: Dict[str, Optional[torch.Tensor]] = {
            f"{p}k_a": self.k_a,
            f"{p}k_b": self.k_b,
            f"{p}k_scale": self.k_scale,
            f"{p}v_a": self.v_a,
            f"{p}v_b": self.v_b,
            f"{p}v_scale": self.v_scale,
            f"{p}unquant_k": self.unquant_k,
            f"{p}unquant_v": self.unquant_v,
            f"{p}sink_offsets": self._sink_offsets,
            f"{p}pad_lens": self._pad_lens,
        }
        if self.transform is not None:
            t_map.update(self.transform.tensors(prefix=f"{p}tf"))
        return t_map

    def measure_allocated_memory(
        self,
        include_shared_assets: bool = True,
        include_scratch: bool = True,
    ) -> MemoryBreakdown:
        """Measure 100% honest deduplicated PyTorch storage bytes for this layer.

        Includes `_sink_offsets` and `_pad_lens`, deduplicates shared allocations across
        all counted tensors (layer storage, transform, shared assets, and all simultaneously
        live scratch workspaces), and separates estimated scalar metadata, measured tensor
        storage, and peak device allocation.
        """
        t_map = self.layer_storage_tensors()
        asset_keys: List[str] = []
        scratch_keys: List[str] = []
        if include_shared_assets:
            for k_a, v_a in self.assets.runtime_asset_tensors(self.config.codec).items():
                key = f"shared_asset_{k_a}"
                t_map[key] = v_a
                asset_keys.append(key)
        if include_shared_assets and include_scratch:
            for k_s, v_s in DeviceScratchPool.get(self.device).live_tensors().items():
                key = f"shared_scratch_{k_s}"
                t_map[key] = v_s
                scratch_keys.append(key)

        tb = measure_torch_tensor_bytes(t_map)
        k_payload = tb["k_a"] + tb["k_b"]
        v_payload = tb["v_a"] + tb["v_b"]
        k_scale_b = tb["k_scale"]
        v_scale_b = tb["v_scale"]

        u_total = tb["unquant_k"] + tb["unquant_v"]
        if self.unquant_cap > 0:
            sink_b = (u_total * self.sink_cap) // self.unquant_cap
            local_b = u_total - sink_b
        else:
            sink_b = 0
            local_b = 0

        precond_b = sum(val for key, val in tb.items() if key.startswith("tf_"))
        shared_b = sum(tb[k] for k in asset_keys) + sum(tb[k] for k in scratch_keys)
        tensor_meta_b = tb["sink_offsets"] + tb["pad_lens"]
        est_meta_b = 64
        meta_b = tensor_meta_b + est_meta_b
        measured_tensor_b = sum(tb.values())
        peak_dev_b = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else None
        )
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
            estimated_metadata_bytes=est_meta_b,
            measured_tensor_bytes=measured_tensor_b,
            peak_device_allocated_bytes=peak_dev_b,
        )
