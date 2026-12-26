"""GPU PyTorch Packed-Storage HuggingFace `Cache` Implementations of SOTA KV-Cache Baselines.

Provides apples-to-apples, real-model (`Qwen2.5-1.5B/3B/7B`, `Llama-3.1-8B`) baseline evaluation
with REAL packed GPU `uint8`/`float16`/`bfloat16` storage, honest zero-omission allocated GPU byte
accounting (`measure_torch_tensor_bytes`), and bounded-VRAM chunked decode attention up to 64K+:

  - `kivi_4bit`       : Per-channel K + per-token V 4-bit asymmetric (G=64, R=128)
  - `kivi_2bit`       : Per-channel K + per-token V 2-bit asymmetric (G=64, R=128)
  - `turboquant_mse`  : Haar rotation + 3-bit K / 2-bit V 1D Lloyd-Max (MSE scale)
  - `turboquant_prod` : Haar rotation + 2-bit K + 1-bit QJL asymmetric estimator, 2-bit V
  - `polarquant`      : Han et al. (2025) Haar rotation + recursive 2D polar quantization
                        (default matched 2.625 b/e: K b1=4/b_hi=2, V b1=2/b_hi=2, L=7)
  - `polarquant_4b`   : Han et al. (2025) paper 4.2x preset (K & V b1=4/b_hi=2, L=4, 3.875 b/e)

All methods optionally accept `sink_size` and `local_window` so benchmarks can report BOTH
paper-default AND sink/local-matched comparisons against GeoKV.
"""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import torch
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .accounting import MemoryBreakdown, measure_torch_tensor_bytes
from .baselines import polarquant_level_centroids
from .codebooks import load_codebooks
from .hf_cache import _prefill_sdpa_memory_safe
from .quantize import canonical_device_key
from .transforms import haar_orthogonal_matrix

BaselineMethod = Literal[
    "kivi_4bit",
    "kivi_2bit",
    "turboquant_mse",
    "turboquant_prod",
    "polarquant",
    "polarquant_4b",
]


@dataclass(frozen=True)
class BaselineConfig:
    method: BaselineMethod
    group_size: int = 64          # KIVI group size
    residual_len: int = 128       # KIVI BF16 residual length
    sink_size: int = 0            # Optional exact BF16 attention sinks (0 = paper default, 4 = GeoKV-matched)
    local_window: int = 0         # Optional exact BF16 recent window for rotation methods (0 = paper default)
    flush_block: int = 16         # Flush granularity for rotation methods when local_window > 0
    center: bool = False          # Optional GeoKV-style per-head centering (mu_k, mu_v) ablation
    rotation_seed: int = 2026
    decode_chunk_tokens: int = 4096


# ---------------------------------------------------------------------------
# Shared Per-Device Baseline GPU Assets (counted ONCE across all layers!)
# ---------------------------------------------------------------------------


class SharedBaselineAssets:
    _cache: Dict[Tuple[str, int, int], "SharedBaselineAssets"] = {}

    def __init__(self, device: torch.device, head_dim: int, seed: int) -> None:
        self.device = device
        self.head_dim = head_dim
        self.seed = seed

        r_np = haar_orthogonal_matrix(head_dim, seed=seed).astype(np.float32)
        self.r_fp16 = torch.from_numpy(r_np).to(device=device, dtype=torch.float16).contiguous()

        rng = np.random.default_rng(seed + 999)
        s_np = rng.standard_normal((head_dim, head_dim)).astype(np.float32)
        self.s_qjl_fp16 = torch.from_numpy(s_np).to(device=device, dtype=torch.float16).contiguous()

        cb = load_codebooks()
        self.lm1d_2b = torch.from_numpy(cb.lm1d_2b.astype(np.float32)).to(device=device, dtype=torch.float16).contiguous()
        self.lm1d_3b = torch.from_numpy(cb.lm1d_3b.astype(np.float32)).to(device=device, dtype=torch.float16).contiguous()

        self.polar_cbs: Dict[Tuple[int, int], torch.Tensor] = {}
        max_lvl = int(round(math.log2(head_dim)))
        for lvl in range(1, max_lvl + 1):
            for bits in (2, 4):
                c_np = polarquant_level_centroids(lvl, bits).astype(np.float32)
                self.polar_cbs[(lvl, bits)] = torch.from_numpy(c_np).to(device=device, dtype=torch.float16).contiguous()

        self.shifts2 = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.uint8)
        self.shifts4 = torch.tensor([0, 4], device=device, dtype=torch.uint8)
        self.shifts8 = torch.arange(8, device=device, dtype=torch.uint8)

    @classmethod
    def get(cls, device: torch.device, head_dim: int, seed: int) -> "SharedBaselineAssets":
        key = (canonical_device_key(device), head_dim, seed)
        if key not in cls._cache:
            cls._cache[key] = cls(device, head_dim, seed)
        return cls._cache[key]

    def runtime_asset_bytes(self, method: BaselineMethod) -> int:
        if method in ("kivi_4bit", "kivi_2bit"):
            return 0
        if method == "turboquant_mse":
            return int(self.r_fp16.nbytes + self.lm1d_2b.nbytes + self.lm1d_3b.nbytes)
        if method == "turboquant_prod":
            return int(self.r_fp16.nbytes + self.s_qjl_fp16.nbytes + self.lm1d_2b.nbytes)
        if method in ("polarquant", "polarquant_4b"):
            max_lvl = int(round(math.log2(self.head_dim)))
            n_lvls = max_lvl if method == "polarquant" else min(4, max_lvl)
            cb_b = int(self.polar_cbs[(1, 4)].nbytes)
            if method == "polarquant":
                cb_b += int(self.polar_cbs[(1, 2)].nbytes)
            for lvl in range(2, n_lvls + 1):
                cb_b += int(self.polar_cbs[(lvl, 2)].nbytes)
            return int(self.r_fp16.nbytes) + cb_b
        raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Packed Bit-Manipulation Helpers (Exact GPU `uint8` Storage)
# ---------------------------------------------------------------------------


def _pack_2bit(x_u8: torch.Tensor) -> torch.Tensor:
    """Pack [..., N] values in {0..3} into [..., N//4] uint8."""
    g = x_u8.reshape(*x_u8.shape[:-1], -1, 4)
    return (g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)).contiguous()


def _unpack_2bit(p: torch.Tensor, shifts2: torch.Tensor) -> torch.Tensor:
    """Unpack [..., N//4] uint8 into [..., N] uint8 in {0..3}."""
    return ((p.unsqueeze(-1) >> shifts2) & 3).reshape(*p.shape[:-1], -1)


def _pack_4bit(x_u8: torch.Tensor) -> torch.Tensor:
    """Pack [..., N] values in {0..15} into [..., N//2] uint8."""
    g = x_u8.reshape(*x_u8.shape[:-1], -1, 2)
    return (g[..., 0] | (g[..., 1] << 4)).contiguous()


def _unpack_4bit(p: torch.Tensor, shifts4: torch.Tensor) -> torch.Tensor:
    """Unpack [..., N//2] uint8 into [..., N] uint8 in {0..15}."""
    return ((p.unsqueeze(-1) >> shifts4) & 15).reshape(*p.shape[:-1], -1)


def _pack_1bit(bits_u8: torch.Tensor) -> torch.Tensor:
    """Pack [..., N] values in {0,1} into [..., N//8] uint8."""
    g = bits_u8.reshape(*bits_u8.shape[:-1], -1, 8)
    out = g[..., 0].clone()
    for i in range(1, 8):
        out |= g[..., i] << i
    return out.contiguous()


def _unpack_1bit(p: torch.Tensor, shifts8: torch.Tensor) -> torch.Tensor:
    """Unpack [..., N//8] uint8 into [..., N] uint8 in {0,1}."""
    return ((p.unsqueeze(-1) >> shifts8) & 1).reshape(*p.shape[:-1], -1)


# ---------------------------------------------------------------------------
# Online Softmax Chunk Accumulator (Exact FP32 LSE Merge)
# ---------------------------------------------------------------------------


def _online_lse_update(
    acc_o: Optional[torch.Tensor],   # [B, H_kv, G, D] fp32
    acc_lse: Optional[torch.Tensor], # [B, H_kv, G, 1] fp32
    scores: torch.Tensor,            # [B, H_kv, G, C] fp32
    v_chunk: torch.Tensor,           # [B, H_kv, C, D] bf16/fp16/fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    blk_max = scores.amax(dim=-1, keepdim=True)
    exp_s = torch.exp(scores - blk_max)
    blk_sum = exp_s.sum(dim=-1, keepdim=True)
    blk_lse = blk_max + torch.log(blk_sum.clamp(min=1e-30))
    w_p = exp_s / blk_sum.clamp(min=1e-30)
    blk_o = torch.matmul(w_p, v_chunk.float() if v_chunk.dtype != torch.float32 else v_chunk)

    if acc_o is None or acc_lse is None:
        return blk_o, blk_lse

    new_max = torch.maximum(acc_lse, blk_lse)
    w_old = torch.exp(acc_lse - new_max)
    w_new = torch.exp(blk_lse - new_max)
    denom = w_old + w_new
    new_o = (acc_o * w_old + blk_o * w_new) / denom
    new_lse = new_max + torch.log(denom)
    return new_o, new_lse


# ---------------------------------------------------------------------------
# Single-Layer Packed GPU Baseline Cache
# ---------------------------------------------------------------------------


class BaselineLayerCache:
    """Single-layer packed GPU KV cache for any SOTA baseline method."""

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        config: BaselineConfig,
        device: torch.device,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.config = config
        self.device = device
        self.assets = SharedBaselineAssets.get(device, head_dim, config.rotation_seed)

        self.total_len = 0
        self.sink_len = 0
        self.quant_len = 0
        self.local_len = 0

        self.sink_cap = config.sink_size
        if config.method in ("kivi_4bit", "kivi_2bit"):
            self.local_cap = config.residual_len + config.group_size - 1
            self._flush_block = config.group_size
            self._keep_local = config.residual_len
        else:
            self.local_cap = (config.local_window + config.flush_block - 1) if config.local_window > 0 else 0
            self._flush_block = config.flush_block if config.local_window > 0 else 1
            self._keep_local = config.local_window

        self.sink_k: Optional[torch.Tensor] = (
            torch.empty((batch_size, num_kv_heads, self.sink_cap, head_dim), device=device, dtype=torch.bfloat16)
            if self.sink_cap > 0
            else None
        )
        self.sink_v: Optional[torch.Tensor] = (
            torch.empty((batch_size, num_kv_heads, self.sink_cap, head_dim), device=device, dtype=torch.bfloat16)
            if self.sink_cap > 0
            else None
        )
        self.local_k: Optional[torch.Tensor] = (
            torch.empty((batch_size, num_kv_heads, self.local_cap, head_dim), device=device, dtype=torch.bfloat16)
            if self.local_cap > 0
            else None
        )
        self.local_v: Optional[torch.Tensor] = (
            torch.empty((batch_size, num_kv_heads, self.local_cap, head_dim), device=device, dtype=torch.bfloat16)
            if self.local_cap > 0
            else None
        )

        # Quantized packed buffers (appended in exact blocks -> minimal slack!)
        self.k_parts: List[Dict[str, torch.Tensor]] = []
        self.v_parts: List[Dict[str, torch.Tensor]] = []

        # Consolidated contiguous quantized buffers (built lazily when appending or kept as compact tensors)
        self._k_bufs: Dict[str, torch.Tensor] = {}
        self._v_bufs: Dict[str, torch.Tensor] = {}
        self.mu_k: Optional[torch.Tensor] = None
        self.mu_v: Optional[torch.Tensor] = None

        if config.method == "polarquant":
            max_lvl = int(round(math.log2(head_dim)))
            self._polar_levels = max_lvl
            self._polar_k_b1 = 4
            self._polar_v_b1 = 2
            self._polar_b_hi = 2
        elif config.method == "polarquant_4b":
            max_lvl = int(round(math.log2(head_dim)))
            self._polar_levels = min(4, max_lvl)
            self._polar_k_b1 = 4
            self._polar_v_b1 = 4
            self._polar_b_hi = 2
        else:
            self._polar_levels = 0
            self._polar_k_b1 = 0
            self._polar_v_b1 = 0
            self._polar_b_hi = 0

    def _append_dict_bufs(self, store: Dict[str, torch.Tensor], new_tensors: Dict[str, torch.Tensor], cat_dim: int = 2) -> None:
        if not store:
            for k, v in new_tensors.items():
                store[k] = v.contiguous()
        else:
            for k, v in new_tensors.items():
                store[k] = torch.cat([store[k], v], dim=cat_dim).contiguous()

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        k_bf16 = k_new.to(device=self.device, dtype=torch.bfloat16)
        v_bf16 = v_new.to(device=self.device, dtype=torch.bfloat16)
        b, h_kv, t, d = k_bf16.shape
        if t == 0:
            return

        idx = 0
        if self.sink_cap > 0 and self.sink_len < self.sink_cap:
            assert self.sink_k is not None and self.sink_v is not None
            take = min(self.sink_cap - self.sink_len, t)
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

        if self.local_cap > 0 and (self.local_len + rem) <= self.local_cap:
            assert self.local_k is not None and self.local_v is not None
            self.local_k[:, :, self.local_len : self.local_len + rem, :] = k_rem
            self.local_v[:, :, self.local_len : self.local_len + rem, :] = v_rem
            self.local_len += rem
            return

        if self.local_len > 0 and self.local_k is not None and self.local_v is not None:
            k_cat = torch.cat([self.local_k[:, :, : self.local_len, :], k_rem], dim=2)
            v_cat = torch.cat([self.local_v[:, :, : self.local_len, :], v_rem], dim=2)
        else:
            k_cat = k_rem
            v_cat = v_rem

        n_cat = k_cat.shape[2]
        if self._keep_local == 0:
            n_flush = n_cat
        else:
            overflow = n_cat - self._keep_local
            n_flush = (overflow // self._flush_block) * self._flush_block

        if n_flush > 0:
            self._quantize_and_append(k_cat[:, :, :n_flush, :], v_cat[:, :, :n_flush, :])
            n_keep = n_cat - n_flush
            if self.local_cap > 0 and self.local_k is not None and self.local_v is not None and n_keep > 0:
                self.local_k[:, :, :n_keep, :] = k_cat[:, :, n_flush:, :]
                self.local_v[:, :, :n_keep, :] = v_cat[:, :, n_flush:, :]
            self.local_len = n_keep
        else:
            if self.local_cap > 0 and self.local_k is not None and self.local_v is not None:
                self.local_k[:, :, :n_cat, :] = k_cat
                self.local_v[:, :, :n_cat, :] = v_cat
            self.local_len = n_cat

    def _quantize_and_append(self, k_flush: torch.Tensor, v_flush: torch.Tensor) -> None:
        method = self.config.method
        b, h_kv, n_flush, d = k_flush.shape
        if self.config.center and self.mu_k is None:
            # Fit per-(batch, head) centering mean once on first flush (exact shift-invariant centering)
            self.mu_k = k_flush.float().mean(dim=2, keepdim=True).to(torch.bfloat16).contiguous()
            self.mu_v = v_flush.float().mean(dim=2, keepdim=True).to(torch.bfloat16).contiguous()
        mu_k_f = self.mu_k.float() if self.mu_k is not None else None
        mu_v_f = self.mu_v.float() if self.mu_v is not None else None

        chunk = 2048
        if method in ("kivi_4bit", "kivi_2bit"):
            gs = self.config.group_size
            chunk = max(gs, (chunk // gs) * gs)

        for c0 in range(0, n_flush, chunk):
            c1 = min(c0 + chunk, n_flush)
            kc = k_flush[:, :, c0:c1, :].float()
            vc = v_flush[:, :, c0:c1, :].float()
            if mu_k_f is not None and mu_v_f is not None:
                kc = kc - mu_k_f
                vc = vc - mu_v_f
            if method in ("kivi_4bit", "kivi_2bit"):
                bits = 4 if method == "kivi_4bit" else 2
                self._encode_kivi(kc, vc, bits)
            elif method == "turboquant_mse":
                self._encode_tq_mse(kc, vc)
            elif method == "turboquant_prod":
                self._encode_tq_prod(kc, vc)
            elif method in ("polarquant", "polarquant_4b"):
                self._encode_polar(kc, vc)
            else:
                raise ValueError(f"Unsupported method: {method}")
        self.quant_len += n_flush

    def _encode_kivi(self, kc: torch.Tensor, vc: torch.Tensor, bits: int) -> None:
        b, h_kv, n, d = kc.shape
        gs = self.config.group_size
        qmax = float((1 << bits) - 1)
        assert n % gs == 0, f"KIVI flush length {n} must be a multiple of group_size={gs}"
        n_g = n // gs

        # K: per-channel along sequence dim in groups of `gs`
        kg = kc.view(b, h_kv, n_g, gs, d)
        k_mn = kg.amin(dim=3, keepdim=True).to(torch.float16)
        k_mx = kg.amax(dim=3, keepdim=True).to(torch.float16)
        k_sc = ((k_mx.float() - k_mn.float()) / qmax).clamp(min=1e-8).to(torch.float16)
        kq = ((kg - k_mn.float()) / k_sc.float()).round().clamp(0.0, qmax).to(torch.uint8)
        # Pack along group dim (dim=3 -> move to last dim, pack, move back)
        kq_t = kq.transpose(3, 4).contiguous()  # [B, H_kv, n_g, D, gs]
        k_packed = _pack_4bit(kq_t) if bits == 4 else _pack_2bit(kq_t)  # [B, H_kv, n_g, D, gs//(8/bits)]
        self._append_dict_bufs(
            self._k_bufs,
            {"codes": k_packed, "scale": k_sc.squeeze(3), "mn": k_mn.squeeze(3)},
            cat_dim=2,
        )

        # V: per-token along head dim in groups of `gs_v = min(gs, d)`
        gs_v = min(gs, d)
        assert d % gs_v == 0
        vg = vc.view(b, h_kv, n, d // gs_v, gs_v)
        v_mn = vg.amin(dim=-1, keepdim=True).to(torch.float16)
        v_mx = vg.amax(dim=-1, keepdim=True).to(torch.float16)
        v_sc = ((v_mx.float() - v_mn.float()) / qmax).clamp(min=1e-8).to(torch.float16)
        vq = ((vg - v_mn.float()) / v_sc.float()).round().clamp(0.0, qmax).to(torch.uint8).view(b, h_kv, n, d)
        v_packed = _pack_4bit(vq) if bits == 4 else _pack_2bit(vq)
        self._append_dict_bufs(
            self._v_bufs,
            {"codes": v_packed, "scale": v_sc.squeeze(-1), "mn": v_mn.squeeze(-1)},
            cat_dim=2,
        )

    def _quant_lloyd_1d_torch(
        self, x_rot: torch.Tensor, cb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize rotated vectors to 1D signed Lloyd-Max with FP16 MSE scale.
        Returns (mag_idx u8, sign_bit u8, scale fp16, x_hat fp32).
        """
        d = x_rot.shape[-1]
        norms = torch.linalg.norm(x_rot, dim=-1, keepdim=True)
        safe = torch.where(norms > 1e-12, norms, torch.ones_like(norms))
        u = torch.where(norms > 1e-12, (x_rot / safe) * math.sqrt(float(d)), torch.zeros_like(x_rot))
        a = u.abs()
        cb_f = cb.float()
        idx = torch.argmin((a.unsqueeze(-1) - cb_f).abs(), dim=-1)
        sbit = (u < 0.0).to(torch.uint8)
        mags = cb_f[idx]
        u_hat = torch.where(sbit != 0, -mags, mags)
        num = (x_rot * u_hat).sum(dim=-1)
        den = (u_hat * u_hat).sum(dim=-1).clamp(min=1e-12)
        beta = (num / den).to(torch.float16)
        x_hat = u_hat * beta.float().unsqueeze(-1)
        return idx.to(torch.uint8), sbit, beta, x_hat

    def _encode_tq_mse(self, kc: torch.Tensor, vc: torch.Tensor) -> None:
        r_t = self.assets.r_fp16.float().t().contiguous()
        k_rot = torch.matmul(kc, r_t)
        v_rot = torch.matmul(vc, r_t)

        k_mag, k_sgn, k_sc, _ = self._quant_lloyd_1d_torch(k_rot, self.assets.lm1d_3b)
        v_mag, v_sgn, v_sc, _ = self._quant_lloyd_1d_torch(v_rot, self.assets.lm1d_2b)

        self._append_dict_bufs(
            self._k_bufs,
            {"a": _pack_2bit(k_mag), "b": _pack_1bit(k_sgn), "scale": k_sc},
            cat_dim=2,
        )
        v_code2 = v_mag | (v_sgn << 1)
        self._append_dict_bufs(
            self._v_bufs,
            {"a": _pack_2bit(v_code2), "scale": v_sc},
            cat_dim=2,
        )

    def _encode_tq_prod(self, kc: torch.Tensor, vc: torch.Tensor) -> None:
        r_t = self.assets.r_fp16.float().t().contiguous()
        s_t = self.assets.s_qjl_fp16.float().t().contiguous()
        k_rot = torch.matmul(kc, r_t)
        v_rot = torch.matmul(vc, r_t)

        k_mag, k_sgn, k_sc, k_base = self._quant_lloyd_1d_torch(k_rot, self.assets.lm1d_2b)
        res = k_rot - k_base
        z_bit = (torch.matmul(res, s_t) >= 0.0).to(torch.uint8)
        rnorm = torch.linalg.norm(res, dim=-1).to(torch.float16)

        v_mag, v_sgn, v_sc, _ = self._quant_lloyd_1d_torch(v_rot, self.assets.lm1d_2b)

        k_code2 = k_mag | (k_sgn << 1)
        v_code2 = v_mag | (v_sgn << 1)
        self._append_dict_bufs(
            self._k_bufs,
            {"a": _pack_2bit(k_code2), "z": _pack_1bit(z_bit), "scale": k_sc, "rnorm": rnorm},
            cat_dim=2,
        )
        self._append_dict_bufs(
            self._v_bufs,
            {"a": _pack_2bit(v_code2), "scale": v_sc},
            cat_dim=2,
        )

    def _polar_encode_one(self, x_rot: torch.Tensor, b1: int) -> Dict[str, torch.Tensor]:
        n_lvls = self._polar_levels
        cur = x_rot
        hi_indices: List[torch.Tensor] = []
        lvl1_packed: Optional[torch.Tensor] = None

        for lvl in range(1, n_lvls + 1):
            pairs = cur.reshape(*cur.shape[:-1], -1, 2)
            a = pairs[..., 0]
            b_v = pairs[..., 1]
            r = torch.hypot(a, b_v)
            ang = torch.atan2(b_v, a)
            if lvl == 1:
                m = 1 << b1
                step = (2.0 * math.pi) / float(m)
                idx = (torch.floor((ang + math.pi) / step).long() % m).to(torch.uint8)
                lvl1_packed = _pack_4bit(idx) if b1 == 4 else _pack_2bit(idx)
            else:
                cb = self.assets.polar_cbs[(lvl, self._polar_b_hi)].float()
                idx = torch.argmin((ang.unsqueeze(-1) - cb).abs(), dim=-1).to(torch.uint8)
                hi_indices.append(idx)
            cur = r

        radii = cur.to(torch.float16)
        assert lvl1_packed is not None
        if hi_indices:
            hi_cat = torch.cat(hi_indices, dim=-1)
            pad_rem = (4 - (hi_cat.shape[-1] % 4)) % 4
            if pad_rem > 0:
                hi_cat = torch.nn.functional.pad(hi_cat, (0, pad_rem), value=0)
            hi_packed = _pack_2bit(hi_cat)
        else:
            hi_packed = torch.empty((*x_rot.shape[:-1], 0), device=x_rot.device, dtype=torch.uint8)
        return {"lvl1": lvl1_packed, "hi": hi_packed, "radii": radii}

    def _polar_decode_one(self, bufs: Dict[str, torch.Tensor], c0: int, c1: int, b1: int) -> torch.Tensor:
        n_lvls = self._polar_levels
        d = self.head_dim
        radii = bufs["radii"][:, :, c0:c1, :].to(torch.bfloat16)
        lvl1_p = bufs["lvl1"][:, :, c0:c1, :]
        hi_p = bufs["hi"][:, :, c0:c1, :]

        idx1 = (_unpack_4bit(lvl1_p, self.assets.shifts4) if b1 == 4 else _unpack_2bit(lvl1_p, self.assets.shifts2)).long()
        cb1 = self.assets.polar_cbs[(1, b1)].float()
        cs_list: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (torch.cos(cb1).to(torch.bfloat16)[idx1], torch.sin(cb1).to(torch.bfloat16)[idx1])
        ]

        if n_lvls >= 2:
            hi_all = _unpack_2bit(hi_p, self.assets.shifts2).long()
            off = 0
            for lvl in range(2, n_lvls + 1):
                cnt = d // (1 << lvl)
                idx_l = hi_all[..., off : off + cnt]
                off += cnt
                cb_l = self.assets.polar_cbs[(lvl, self._polar_b_hi)].float()
                cs_list.append(
                    (torch.cos(cb_l).to(torch.bfloat16)[idx_l], torch.sin(cb_l).to(torch.bfloat16)[idx_l])
                )

        cur = radii
        for cos_a, sin_a in reversed(cs_list):
            c = cur * cos_a
            s = cur * sin_a
            cur = torch.stack([c, s], dim=-1).reshape(*cur.shape[:-1], -1)
        return cur

    def _encode_polar(self, kc: torch.Tensor, vc: torch.Tensor) -> None:
        r_t = self.assets.r_fp16.float().t().contiguous()
        k_rot = torch.matmul(kc, r_t)
        v_rot = torch.matmul(vc, r_t)
        self._append_dict_bufs(self._k_bufs, self._polar_encode_one(k_rot, self._polar_k_b1), cat_dim=2)
        self._append_dict_bufs(self._v_bufs, self._polar_encode_one(v_rot, self._polar_v_b1), cat_dim=2)

    # -----------------------------------------------------------------------
    # Chunked Unpacking & Exact Decode Attention (Bounded VRAM up to 64K+!)
    # -----------------------------------------------------------------------

    def _unpack_chunk(self, c0: int, c1: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Unpack quantized chunk [c0:c1] in working space (raw for KIVI; rotated for TQ/Polar).
        Returns (k_chunk, v_chunk, z_qjl_or_None, rnorm_or_None) in bfloat16 (TensorCore speed + FP32 dynamic range,
        preventing FP16 >65504 overflow on Qwen2.5/Llama attention outliers).
        """
        method = self.config.method
        if method in ("kivi_4bit", "kivi_2bit"):
            bits = 4 if method == "kivi_4bit" else 2
            gs = self.config.group_size
            g0, g1 = c0 // gs, c1 // gs
            kp = self._k_bufs["codes"][:, :, g0:g1, :, :]
            ku = (_unpack_4bit(kp, self.assets.shifts4) if bits == 4 else _unpack_2bit(kp, self.assets.shifts2)).to(torch.bfloat16).transpose(3, 4)
            k_sc = self._k_bufs["scale"][:, :, g0:g1, :].to(torch.bfloat16).unsqueeze(3)
            k_mn = self._k_bufs["mn"][:, :, g0:g1, :].to(torch.bfloat16).unsqueeze(3)
            k_hat = (k_mn + ku * k_sc).reshape(self.batch_size, self.num_kv_heads, c1 - c0, self.head_dim)

            vp = self._v_bufs["codes"][:, :, c0:c1, :]
            vu = (_unpack_4bit(vp, self.assets.shifts4) if bits == 4 else _unpack_2bit(vp, self.assets.shifts2)).to(torch.bfloat16)
            gs_v = min(gs, self.head_dim)
            v_sc = self._v_bufs["scale"][:, :, c0:c1, :].to(torch.bfloat16).unsqueeze(-1)
            v_mn = self._v_bufs["mn"][:, :, c0:c1, :].to(torch.bfloat16).unsqueeze(-1)
            v_hat = (v_mn + vu.view(self.batch_size, self.num_kv_heads, c1 - c0, self.head_dim // gs_v, gs_v) * v_sc).view(
                self.batch_size, self.num_kv_heads, c1 - c0, self.head_dim
            )
            return k_hat, v_hat, None, None

        if method == "turboquant_mse":
            km = _unpack_2bit(self._k_bufs["a"][:, :, c0:c1, :], self.assets.shifts2).long()
            ks = _unpack_1bit(self._k_bufs["b"][:, :, c0:c1, :], self.assets.shifts8)
            k_mags = self.assets.lm1d_3b.to(torch.bfloat16)[km]
            k_u = torch.where(ks != 0, -k_mags, k_mags)
            k_hat = k_u * self._k_bufs["scale"][:, :, c0:c1].to(torch.bfloat16).unsqueeze(-1)

            vc2 = _unpack_2bit(self._v_bufs["a"][:, :, c0:c1, :], self.assets.shifts2)
            v_mags = self.assets.lm1d_2b.to(torch.bfloat16)[(vc2 & 1).long()]
            v_u = torch.where((vc2 & 2) != 0, -v_mags, v_mags)
            v_hat = v_u * self._v_bufs["scale"][:, :, c0:c1].to(torch.bfloat16).unsqueeze(-1)
            return k_hat, v_hat, None, None

        if method == "turboquant_prod":
            kc2 = _unpack_2bit(self._k_bufs["a"][:, :, c0:c1, :], self.assets.shifts2)
            k_mags = self.assets.lm1d_2b.to(torch.bfloat16)[(kc2 & 1).long()]
            k_u = torch.where((kc2 & 2) != 0, -k_mags, k_mags)
            k_base = k_u * self._k_bufs["scale"][:, :, c0:c1].to(torch.bfloat16).unsqueeze(-1)
            zb = _unpack_1bit(self._k_bufs["z"][:, :, c0:c1, :], self.assets.shifts8)
            z_sgn = (zb.to(torch.bfloat16) * 2.0) - 1.0
            rnorm = self._k_bufs["rnorm"][:, :, c0:c1].float()

            vc2 = _unpack_2bit(self._v_bufs["a"][:, :, c0:c1, :], self.assets.shifts2)
            v_mags = self.assets.lm1d_2b.to(torch.bfloat16)[(vc2 & 1).long()]
            v_u = torch.where((vc2 & 2) != 0, -v_mags, v_mags)
            v_hat = v_u * self._v_bufs["scale"][:, :, c0:c1].to(torch.bfloat16).unsqueeze(-1)
            return k_base, v_hat, z_sgn, rnorm

        if method in ("polarquant", "polarquant_4b"):
            k_rot = self._polar_decode_one(self._k_bufs, c0, c1, self._polar_k_b1)
            v_rot = self._polar_decode_one(self._v_bufs, c0, c1, self._polar_v_b1)
            return k_rot, v_rot, None, None

        raise ValueError(f"Unsupported method: {method}")

    @torch.no_grad()
    def decode_attention(self, q: torch.Tensor, sm_scale: Optional[float] = None) -> torch.Tensor:
        """Exact chunked decode attention [B, H_q, 1, D] -> [B, H_q, 1, D] with bounded VRAM."""
        b, h_q, _, d = q.shape
        h_kv = self.num_kv_heads
        g = h_q // h_kv
        scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)

        if self.total_len == 0:
            return torch.zeros_like(q)

        q_g = q.squeeze(2).float().view(b, h_kv, g, d)
        in_rot_space = self.config.method in ("turboquant_mse", "turboquant_prod", "polarquant", "polarquant_4b")
        r_f = self.assets.r_fp16.float() if in_rot_space else None
        q_work_f = torch.matmul(q_g, r_f.t()) if r_f is not None else q_g
        q_work_scaled = q_work_f * scale
        qjl_coef = math.sqrt(math.pi / 2.0) / float(d)
        q_proj_scaled = (
            torch.matmul(q_work_f, self.assets.s_qjl_fp16.float().t()) * (qjl_coef * scale)
            if self.config.method == "turboquant_prod"
            else None
        )

        # 1. Accumulate quantized tokens in working space (FP32 score accumulation: zero FP16 overflow & zero BF16 logit rounding!)
        acc_q_o: Optional[torch.Tensor] = None
        acc_q_lse: Optional[torch.Tensor] = None
        if self.quant_len > 0:
            chunk = self.config.decode_chunk_tokens
            if self.config.method in ("kivi_4bit", "kivi_2bit"):
                gs = self.config.group_size
                chunk = max(gs, (chunk // gs) * gs)
            for c0 in range(0, self.quant_len, chunk):
                c1 = min(c0 + chunk, self.quant_len)
                kc, vc, z_sgn, rnorm = self._unpack_chunk(c0, c1)
                scores = torch.matmul(q_work_scaled, kc.float().transpose(-1, -2))
                if z_sgn is not None and rnorm is not None and q_proj_scaled is not None:
                    scores = scores + torch.matmul(q_proj_scaled, z_sgn.float().transpose(-1, -2)) * rnorm.unsqueeze(2)
                acc_q_o, acc_q_lse = _online_lse_update(acc_q_o, acc_q_lse, scores, vc)

            if acc_q_o is not None and r_f is not None:
                # Inverse orthogonal rotation back to raw V space
                acc_q_o = torch.matmul(acc_q_o, r_f)
            if acc_q_o is not None and acc_q_lse is not None and self.mu_k is not None and self.mu_v is not None:
                q_mu_k = (q_g * self.mu_k.float()).sum(dim=-1, keepdim=True) * scale
                acc_q_lse = acc_q_lse + q_mu_k
                acc_q_o = acc_q_o + self.mu_v.float()

        # 2. Exact BF16 sinks + local/residual buffer (in raw space, FP32 score accumulation)
        acc_o, acc_lse = acc_q_o, acc_q_lse
        q_scaled = q_g * scale
        if self.sink_len > 0 and self.sink_k is not None and self.sink_v is not None:
            ks = self.sink_k[:, :, : self.sink_len, :].float()
            vs = self.sink_v[:, :, : self.sink_len, :].float()
            sc = torch.matmul(q_scaled, ks.transpose(-1, -2))
            acc_o, acc_lse = _online_lse_update(acc_o, acc_lse, sc, vs)

        if self.local_len > 0 and self.local_k is not None and self.local_v is not None:
            kl = self.local_k[:, :, : self.local_len, :].float()
            vl = self.local_v[:, :, : self.local_len, :].float()
            sc = torch.matmul(q_scaled, kl.transpose(-1, -2))
            acc_o, acc_lse = _online_lse_update(acc_o, acc_lse, sc, vl)

        assert acc_o is not None
        return acc_o.to(q.dtype).view(b, h_q, 1, d)

    @torch.no_grad()
    def dequantize_all_bf16(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transiently reconstruct full [B, H_kv, total_len, D] BF16 (K, V) (for chunked prefill)."""
        b, h_kv, d = self.batch_size, self.num_kv_heads, self.head_dim
        k_out = torch.empty((b, h_kv, self.total_len, d), device=self.device, dtype=torch.bfloat16)
        v_out = torch.empty((b, h_kv, self.total_len, d), device=self.device, dtype=torch.bfloat16)
        pos = 0
        if self.sink_len > 0 and self.sink_k is not None and self.sink_v is not None:
            k_out[:, :, : self.sink_len, :] = self.sink_k[:, :, : self.sink_len, :]
            v_out[:, :, : self.sink_len, :] = self.sink_v[:, :, : self.sink_len, :]
            pos += self.sink_len

        if self.quant_len > 0:
            in_rot = self.config.method in ("turboquant_mse", "turboquant_prod", "polarquant", "polarquant_4b")
            r_f = self.assets.r_fp16.float() if in_rot else None
            s_f = self.assets.s_qjl_fp16.float() if self.config.method == "turboquant_prod" else None
            qjl_coef = math.sqrt(math.pi / 2.0) / float(d)
            chunk = self.config.decode_chunk_tokens
            if self.config.method in ("kivi_4bit", "kivi_2bit"):
                gs = self.config.group_size
                chunk = max(gs, (chunk // gs) * gs)
            for c0 in range(0, self.quant_len, chunk):
                c1 = min(c0 + chunk, self.quant_len)
                kc, vc, z_sgn, rnorm = self._unpack_chunk(c0, c1)
                kc_f = kc.float()
                vc_f = vc.float()
                if z_sgn is not None and rnorm is not None and s_f is not None:
                    kc_f = kc_f + qjl_coef * torch.matmul(z_sgn.float(), s_f) * rnorm.unsqueeze(-1)
                if r_f is not None:
                    kc_f = torch.matmul(kc_f, r_f)
                    vc_f = torch.matmul(vc_f, r_f)
                if self.mu_k is not None and self.mu_v is not None:
                    kc_f = kc_f + self.mu_k.float()
                    vc_f = vc_f + self.mu_v.float()
                k_out[:, :, pos + c0 : pos + c1, :] = kc_f.to(torch.bfloat16)
                v_out[:, :, pos + c0 : pos + c1, :] = vc_f.to(torch.bfloat16)
            pos += self.quant_len

        if self.local_len > 0 and self.local_k is not None and self.local_v is not None:
            k_out[:, :, pos : pos + self.local_len, :] = self.local_k[:, :, : self.local_len, :]
            v_out[:, :, pos : pos + self.local_len, :] = self.local_v[:, :, : self.local_len, :]
        return k_out, v_out

    def measure_allocated_memory(self, include_shared_assets: bool = True) -> MemoryBreakdown:
        """Exact zero-omission allocated GPU bytes for this baseline layer."""
        k_pay_t: Dict[str, Any] = {}
        k_sc_t: Dict[str, Any] = {}
        for name, t in self._k_bufs.items():
            if name in ("scale", "mn", "rnorm", "radii"):
                k_sc_t[f"k_{name}"] = t
            else:
                k_pay_t[f"k_{name}"] = t

        v_pay_t: Dict[str, Any] = {}
        v_sc_t: Dict[str, Any] = {}
        for name, t in self._v_bufs.items():
            if name in ("scale", "mn", "radii"):
                v_sc_t[f"v_{name}"] = t
            else:
                v_pay_t[f"v_{name}"] = t

        all_t: Dict[str, Any] = {
            **k_pay_t,
            **k_sc_t,
            **v_pay_t,
            **v_sc_t,
            "sink_k": self.sink_k,
            "sink_v": self.sink_v,
            "local_k": self.local_k,
            "local_v": self.local_v,
            "mu_k": self.mu_k,
            "mu_v": self.mu_v,
        }
        tb = measure_torch_tensor_bytes(all_t)
        k_pay = sum(tb[k] for k in k_pay_t)
        k_sc = sum(tb[k] for k in k_sc_t)
        v_pay = sum(tb[k] for k in v_pay_t)
        v_sc = sum(tb[k] for k in v_sc_t)
        sink_b = tb["sink_k"] + tb["sink_v"]
        loc_b = tb["local_k"] + tb["local_v"]
        pre_b = tb["mu_k"] + tb["mu_v"]
        shared_b = self.assets.runtime_asset_bytes(self.config.method) if include_shared_assets else 0
        bf16_b = 2 * self.batch_size * self.num_kv_heads * self.total_len * self.head_dim * 2
        return MemoryBreakdown(
            batch_size=self.batch_size,
            num_layers=1,
            num_kv_heads=self.num_kv_heads,
            seq_len=self.total_len,
            head_dim=self.head_dim,
            k_payload_bytes=k_pay,
            v_payload_bytes=v_pay,
            k_scale_bytes=k_sc,
            v_scale_bytes=v_sc,
            sink_bytes=sink_b,
            local_bytes=loc_b,
            precond_bytes=pre_b,
            shared_asset_bytes=shared_b,
            metadata_bytes=64,
            bf16_total_bytes=bf16_b,
        )


# ---------------------------------------------------------------------------
# HuggingFace `Cache` & Attention Patch for Real-Model Baseline Evaluation
# ---------------------------------------------------------------------------


_BASE_TLS = threading.local()


def _get_active_baseline_cache() -> Optional["BaselineHFCache"]:
    return getattr(_BASE_TLS, "cache", None)


def _set_active_baseline_cache(cache: Optional["BaselineHFCache"]) -> None:
    _BASE_TLS.cache = cache


class BaselineHFCache(Cache):
    """Drop-in HuggingFace `Cache` backed by packed GPU `BaselineLayerCache` instances."""

    def __init__(self, config: BaselineConfig, num_layers: Optional[int] = None) -> None:
        self.layers: List[Any] = []
        self.baseline_config = config
        self.num_layers = num_layers
        self.layer_caches: Dict[int, BaselineLayerCache] = {}
        self.decode_calls: int = 0
        self._seen_tokens: int = 0

    def __len__(self) -> int:
        return self.num_layers if self.num_layers is not None else len(self.layer_caches)

    @property
    def is_initialized(self) -> bool:
        return len(self.layer_caches) > 0

    @property
    def has_previous_state(self) -> bool:
        return self.get_seq_length(0) > 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_croppable(self) -> bool:
        return False

    @property
    def batch_size(self) -> int:
        if not self.layer_caches:
            return -1
        return next(iter(self.layer_caches.values())).batch_size

    @property
    def is_linear(self) -> List[bool]:
        """Required by transformers 5.24+ (`not all(cache.is_linear)` must be True when `layers == []`)."""
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_dummy(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_sliding(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    def get_seq_length(self, layer_idx: int = 0) -> int:
        lc = self.layer_caches.get(layer_idx)
        return 0 if lc is None else lc.total_len

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> Tuple[int, int]:
        q_len = int(query_length.shape[0]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h_kv, t, d = key_states.shape
        lc = self.layer_caches.get(layer_idx)
        prev_len = 0 if lc is None else lc.total_len
        if lc is None:
            lc = BaselineLayerCache(b, h_kv, d, self.baseline_config, key_states.device)
            self.layer_caches[layer_idx] = lc
        lc.append(key_states, value_states)
        if layer_idx == 0:
            self._seen_tokens = lc.total_len
        if t == 1 or prev_len == 0:
            return key_states, value_states
        return lc.dequantize_all_bf16()

    def measure_allocated_memory(self) -> MemoryBreakdown:
        if not self.layer_caches:
            return MemoryBreakdown(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        sample = next(iter(self.layer_caches.values()))
        k_pay = v_pay = k_sc = v_sc = sink_b = loc_b = pre_b = meta_b = bf16_b = 0
        for lc in self.layer_caches.values():
            mb = lc.measure_allocated_memory(include_shared_assets=False)
            k_pay += mb.k_payload_bytes
            v_pay += mb.v_payload_bytes
            k_sc += mb.k_scale_bytes
            v_sc += mb.v_scale_bytes
            sink_b += mb.sink_bytes
            loc_b += mb.local_bytes
            pre_b += mb.precond_bytes
            meta_b += mb.metadata_bytes
            bf16_b += mb.bf16_total_bytes
        shared_b = sample.assets.runtime_asset_bytes(self.baseline_config.method)
        return MemoryBreakdown(
            batch_size=sample.batch_size,
            num_layers=len(self.layer_caches),
            num_kv_heads=sample.num_kv_heads,
            seq_len=sample.total_len,
            head_dim=sample.head_dim,
            k_payload_bytes=k_pay,
            v_payload_bytes=v_pay,
            k_scale_bytes=k_sc,
            v_scale_bytes=v_sc,
            sink_bytes=sink_b,
            local_bytes=loc_b,
            precond_bytes=pre_b,
            shared_asset_bytes=shared_b,
            metadata_bytes=meta_b,
            bf16_total_bytes=bf16_b,
        )


def baseline_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    scale = (1.0 / math.sqrt(float(query.shape[-1]))) if scaling is None else float(scaling)
    cache = _get_active_baseline_cache()
    if cache is not None and query.shape[2] == 1:
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is not None and layer_idx in cache.layer_caches:
            out = cache.layer_caches[layer_idx].decode_attention(query, sm_scale=scale)
            cache.decode_calls += 1
            return out.transpose(1, 2).contiguous(), None

    causal_flag = (query.shape[2] > 1) if is_causal is None else bool(is_causal)
    attn_out = _prefill_sdpa_memory_safe(
        query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag
    )
    return attn_out.transpose(1, 2).contiguous(), None


def register_baseline_attention() -> None:
    ALL_ATTENTION_FUNCTIONS["geokv_baseline"] = baseline_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "geokv_baseline" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["geokv_baseline"] = sdpa_mask_fn
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "geokv_baseline" not in gm:
                gm["geokv_baseline"] = sdpa_mask_fn
    except ImportError:
        pass


@contextlib.contextmanager
def baseline_patched(model: torch.nn.Module) -> Iterator[None]:
    """Context manager patching a HuggingFace model to dispatch decode to `BaselineHFCache`."""
    register_baseline_attention()
    orig_impl = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "geokv_baseline"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "geokv_baseline"

    def _pre_hook(mod: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        c = kwargs.get("past_key_values", None) or kwargs.get("cache", None)
        if not isinstance(c, BaselineHFCache):
            c = next((a for a in args if isinstance(a, BaselineHFCache)), None)
        _set_active_baseline_cache(c)

    def _post_hook(mod: torch.nn.Module, args: tuple, output: Any) -> None:
        _set_active_baseline_cache(None)

    h_pre = base.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = base.register_forward_hook(_post_hook)
    try:
        yield
    finally:
        h_pre.remove()
        h_post.remove()
        _set_active_baseline_cache(None)
        model.config._attn_implementation = orig_impl
        if hasattr(base, "config"):
            base.config._attn_implementation = orig_impl
