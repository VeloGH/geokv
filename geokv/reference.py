"""Independent NumPy fp64 reference oracle for GeoKV.

This module serves as the mathematical ground truth against which all PyTorch
and Triton GPU kernels are verified. It implements:
  1. Exact bit-level packing and unpacking for all codecs (`vq`, `vq8`, `bp`, `vq_2b`).
  2. Exact secant / MSE / norm per-token scaling.
  3. Full streaming cache state (`GeoKVOracleCacheNP`) with BF16 sinks + local window.
  4. Two independent attention evaluators:
       - `attend_concat_fp64`: dequantizes all quantized tokens to raw K/V space,
         concatenates [sinks, quantized, local], and evaluates exact fp64 softmax.
       - `attend_split_lse_fp64`: evaluates quantized tokens purely in rotated
         preconditioned space (with zero per-token inverse rotation!) and combines
         with raw BF16 sinks + local window via exact log-sum-exp weighting.
     Both MUST agree to ~1e-12 in fp64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .accounting import MemoryBreakdown, precond_bytes_per_head
from .codebooks import UniversalCodebooks, load_codebooks
from .config import GeoKVConfig, ScaleMode
from .transforms import HeadTransformNP, fit_head_transform_np, haar_orthogonal_matrix


# ---------------------------------------------------------------------------
# Bit-packing primitives (exact byte layout matching Triton kernels)
# ---------------------------------------------------------------------------

def pack_signs_1bit(x: np.ndarray) -> np.ndarray:
    """Pack sign bits (1 iff x < 0.0, else 0) into uint8 bytes along the last dim.

    Bit (j % 8) of byte (j // 8) stores sign(x[..., j]).
    Shape (..., D) -> (..., D // 8), dtype uint8.
    """
    x = np.asarray(x)
    d = x.shape[-1]
    if d % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {d}")
    neg = (x < 0.0).astype(np.uint8).reshape(*x.shape[:-1], d // 8, 8)
    shifts = np.arange(8, dtype=np.uint8)
    packed = np.sum(neg << shifts, axis=-1, dtype=np.uint8)
    return np.ascontiguousarray(packed)


def unpack_signs_1bit(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 sign bytes -> float64 multipliers in {+1.0, -1.0}.

    Shape (..., D // 8) -> (..., D), dtype float64.
    """
    p = np.asarray(packed, dtype=np.uint8)
    shifts = np.arange(8, dtype=np.uint8)
    bits = ((p[..., None] >> shifts) & np.uint8(1)).reshape(*p.shape[:-1], p.shape[-1] * 8)
    return np.where(bits != 0, -1.0, 1.0)


def pack_2bit_indices(indices: np.ndarray) -> np.ndarray:
    """Pack 2-bit unsigned integers (0..3) 4-per-byte along the last dim.

    Element (4*g + r) occupies bits [2*r : 2*r + 2] of byte g.
    Shape (..., D) -> (..., D // 4), dtype uint8.
    """
    idx = np.asarray(indices, dtype=np.uint8)
    d = idx.shape[-1]
    if d % 4 != 0:
        raise ValueError(f"Last dim must be divisible by 4, got {d}")
    if np.any(idx > 3):
        raise ValueError("2-bit indices must be in [0, 3]")
    grp = idx.reshape(*idx.shape[:-1], d // 4, 4)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    return np.ascontiguousarray(np.sum(grp << shifts, axis=-1, dtype=np.uint8))


def unpack_2bit_indices(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 -> 2-bit indices in {0, 1, 2, 3}. Shape (..., D // 4) -> (..., D)."""
    p = np.asarray(packed, dtype=np.uint8)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    out = ((p[..., None] >> shifts) & np.uint8(3)).reshape(*p.shape[:-1], p.shape[-1] * 4)
    return np.ascontiguousarray(out)


def pack_sfvq4_16(shape_idx: np.ndarray, neg_bits_4: np.ndarray) -> np.ndarray:
    """Pack 4D SF-VQ4-16 codes into 1 byte per 4 dims: low4=shape(0..15), high4=4 signs.

    Args:
        shape_idx: (..., D // 4) uint8 in [0, 15]
        neg_bits_4: (..., D // 4, 4) uint8 in {0, 1}
    Returns:
        (..., D // 4) uint8
    """
    s = np.asarray(shape_idx, dtype=np.uint8)
    nb = np.asarray(neg_bits_4, dtype=np.uint8)
    if np.any(s > 15):
        raise ValueError("SF-VQ4-16 shape_idx must be in [0, 15]")
    sign_nibble = (
        (nb[..., 0] << np.uint8(4))
        | (nb[..., 1] << np.uint8(5))
        | (nb[..., 2] << np.uint8(6))
        | (nb[..., 3] << np.uint8(7))
    )
    return np.ascontiguousarray((s & np.uint8(0x0F)) | sign_nibble)


def unpack_sfvq4_16(packed: np.ndarray, codebook_4d: np.ndarray) -> np.ndarray:
    """Decode packed SF-VQ4-16 uint8 (..., D // 4) -> (..., D) float64 unit-scale vector."""
    p = np.asarray(packed, dtype=np.uint8)
    shapes = p & np.uint8(0x0F)
    mags = codebook_4d[shapes]  # (..., D // 4, 4)
    shifts = np.array([4, 5, 6, 7], dtype=np.uint8)
    sbits = (p[..., None] >> shifts) & np.uint8(1)
    signs = np.where(sbits != 0, -1.0, 1.0)
    return np.ascontiguousarray((mags * signs).reshape(*p.shape[:-1], p.shape[-1] * 4))


# ---------------------------------------------------------------------------
# Per-token scaling
# ---------------------------------------------------------------------------

def compute_token_scale(
    x_rot: np.ndarray,
    u_hat: np.ndarray,
    scale_mode: ScaleMode,
    quantize_fp16: bool = False,
) -> np.ndarray:
    """Compute per-token scalar scale beta for rotated vectors x_rot (N, D) and unit-scale u_hat (N, D).

    - 'secant': beta = ||x||^2 / <x, u_hat>  (exact parallel inner-product preservation!)
    - 'mse'   : beta = <x, u_hat> / ||u_hat||^2 (strict minimum L2 MSE)
    - 'norm'  : beta = ||x|| / ||u_hat|| (exact L2 norm preservation)
    """
    x_f = np.asarray(x_rot, dtype=np.float64)
    u_f = np.asarray(u_hat, dtype=np.float64)
    x2 = np.sum(x_f * x_f, axis=-1)
    u2 = np.sum(u_f * u_f, axis=-1)
    dots = np.sum(x_f * u_f, axis=-1)
    eps = 1e-12

    if scale_mode == "secant":
        # Guard degenerate/near-orthogonal edge cases safely by falling back to norm
        valid = (x2 > eps) & (dots > 1e-6 * np.sqrt(x2 * np.maximum(u2, eps)))
        beta = np.where(valid, x2 / np.where(valid, dots, 1.0), 0.0)
    elif scale_mode == "mse":
        valid = (x2 > eps) & (u2 > eps)
        beta = np.where(valid, dots / np.where(valid, u2, 1.0), 0.0)
    elif scale_mode == "norm":
        valid = (x2 > eps) & (u2 > eps)
        beta = np.where(valid, np.sqrt(x2) / np.sqrt(np.where(valid, u2, 1.0)), 0.0)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    if quantize_fp16:
        beta = beta.astype(np.float16).astype(np.float64)
    return beta


# ---------------------------------------------------------------------------
# Vector encode / decode per codec (exact bit-packed representation)
# ---------------------------------------------------------------------------

def _normalize_to_sphere(x_rot: np.ndarray) -> np.ndarray:
    """Scale each token vector to radius sqrt(D) for universal codebook matching."""
    d = x_rot.shape[-1]
    norms = np.linalg.norm(x_rot, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    u = np.where(norms > 1e-12, (x_rot / safe_norms) * np.sqrt(float(d)), 0.0)
    return u


# Optimal 3-bit symmetric uniform step for N(0, 1) (Lloyd-Max uniform grid {-3.5..+3.5} * delta)
BM_K3_DELTA = 0.5860


def pack_bits_1bit(bits: np.ndarray) -> np.ndarray:
    """Pack binary {0, 1} values into uint8 bytes along last dim: (..., D) -> (..., D // 8)."""
    b = (np.asarray(bits) != 0).astype(np.uint8)
    d = b.shape[-1]
    if d % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {d}")
    grp = b.reshape(*b.shape[:-1], d // 8, 8)
    shifts = np.arange(8, dtype=np.uint8)
    return np.ascontiguousarray(np.sum(grp << shifts, axis=-1, dtype=np.uint8))


def unpack_bits_1bit(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 bytes -> binary {0, 1} uint8 array: (..., D // 8) -> (..., D)."""
    p = np.asarray(packed, dtype=np.uint8)
    shifts = np.arange(8, dtype=np.uint8)
    return np.ascontiguousarray(((p[..., None] >> shifts) & np.uint8(1)).reshape(*p.shape[:-1], p.shape[-1] * 8))


def encode_k_np(
    k_rot: np.ndarray,
    codec: str,
    scale_mode: ScaleMode,
    cb: Optional[UniversalCodebooks] = None,
    quantize_scale_fp16: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Encode rotated keys (N, D) -> (payload_a, payload_b_or_None, scales_fp16_as_f64)."""
    cb = load_codebooks() if cb is None else cb
    x = np.asarray(k_rot, dtype=np.float64)
    n, d = x.shape
    u = _normalize_to_sphere(x)

    if codec == "bm":
        # K = 3-bit BitMagic symmetric uniform: q_int in {0..7}, u_hat = q_int - 3.5
        q_int = np.clip(np.floor(u / BM_K3_DELTA) + 4.0, 0.0, 7.0).astype(np.uint8)
        k_lo2 = pack_2bit_indices(q_int & np.uint8(3))
        k_hi1 = pack_bits_1bit((q_int >> np.uint8(2)) & np.uint8(1))
        u_hat = decode_k_unit_np(k_lo2, k_hi1, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return k_lo2, k_hi1, beta

    if codec in ("vq", "vq8"):
        # K = SF-VQ4-256: shape uint8 (N, D//4) + sign uint8 (N, D//8)
        C = cb.sfvq4_256  # (256, 4)
        c_half = 0.5 * np.sum(C * C, axis=1)
        a = np.abs(u).reshape(n * (d // 4), 4)
        idx = np.argmax(a @ C.T - c_half[None, :], axis=1).astype(np.uint8)
        k_shape = idx.reshape(n, d // 4)
        k_sign = pack_signs_1bit(u)
        u_hat = decode_k_unit_np(k_shape, k_sign, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return k_shape, k_sign, beta

    if codec == "bp":
        # K = 3-bit Split Bit-Plane Lloyd-Max: k_mag uint8 (N, D//4) + k_sign uint8 (N, D//8)
        c3 = cb.lm1d_3b  # (4,) sorted positive centroids
        # Midpoint decision boundaries between consecutive positive centroids
        t0, t1, t2 = 0.5 * (c3[0] + c3[1]), 0.5 * (c3[1] + c3[2]), 0.5 * (c3[2] + c3[3])
        a = np.abs(u)
        mag_idx = (a >= t0).astype(np.uint8) + (a >= t1).astype(np.uint8) + (a >= t2).astype(np.uint8)
        k_mag = pack_2bit_indices(mag_idx)
        k_sign = pack_signs_1bit(u)
        u_hat = decode_k_unit_np(k_mag, k_sign, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return k_mag, k_sign, beta

    if codec == "vq_2b":
        # K = SF-VQ4-16: single uint8 (N, D//4)
        C = cb.sfvq4_16
        c_half = 0.5 * np.sum(C * C, axis=1)
        a = np.abs(u).reshape(n * (d // 4), 4)
        idx = np.argmax(a @ C.T - c_half[None, :], axis=1).astype(np.uint8).reshape(n, d // 4)
        neg4 = (u.reshape(n, d // 4, 4) < 0.0).astype(np.uint8)
        k_code = pack_sfvq4_16(idx, neg4)
        u_hat = decode_k_unit_np(k_code, None, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return k_code, None, beta

    raise ValueError(f"Unsupported codec: {codec}")


def decode_k_unit_np(
    payload_a: np.ndarray,
    payload_b: Optional[np.ndarray],
    codec: str,
    cb: Optional[UniversalCodebooks] = None,
) -> np.ndarray:
    """Unpack K payload -> unit-scale rotated vectors (N, D) in float64."""
    cb = load_codebooks() if cb is None else cb
    if codec == "bm":
        assert payload_b is not None
        lo2 = unpack_2bit_indices(payload_a)
        hi1 = unpack_bits_1bit(payload_b)
        q_int = (lo2 | (hi1 << np.uint8(2))).astype(np.float64)
        return q_int - 3.5
    if codec in ("vq", "vq8"):
        assert payload_b is not None
        mags = cb.sfvq4_256[payload_a].reshape(payload_a.shape[0], -1)
        signs = unpack_signs_1bit(payload_b)
        return mags * signs
    if codec == "bp":
        assert payload_b is not None
        mag_idx = unpack_2bit_indices(payload_a)
        mags = cb.lm1d_3b[mag_idx]
        signs = unpack_signs_1bit(payload_b)
        return mags * signs
    if codec == "vq_2b":
        return unpack_sfvq4_16(payload_a, cb.sfvq4_16)
    raise ValueError(f"Unsupported codec: {codec}")


def encode_v_np(
    v_rot: np.ndarray,
    codec: str,
    scale_mode: ScaleMode,
    cb: Optional[UniversalCodebooks] = None,
    quantize_scale_fp16: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Encode rotated values (N, D) -> (payload_a, payload_b_or_None, scales_fp16_as_f64)."""
    cb = load_codebooks() if cb is None else cb
    x = np.asarray(v_rot, dtype=np.float64)
    n, d = x.shape
    u = _normalize_to_sphere(x)

    if codec in ("vq", "vq_2b"):
        # V = SF-VQ4-16: single uint8 (N, D//4)
        C = cb.sfvq4_16
        c_half = 0.5 * np.sum(C * C, axis=1)
        a = np.abs(u).reshape(n * (d // 4), 4)
        idx = np.argmax(a @ C.T - c_half[None, :], axis=1).astype(np.uint8).reshape(n, d // 4)
        neg4 = (u.reshape(n, d // 4, 4) < 0.0).astype(np.uint8)
        v_code = pack_sfvq4_16(idx, neg4)
        u_hat = decode_v_unit_np(v_code, None, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return v_code, None, beta

    if codec == "vq8":
        # V = SF-VQ8-256: v_shape uint8 (N, D//8) + v_sign uint8 (N, D//8)
        C = cb.sfvq8_256
        c_half = 0.5 * np.sum(C * C, axis=1)
        a = np.abs(u).reshape(n * (d // 8), 8)
        v_shape = np.argmax(a @ C.T - c_half[None, :], axis=1).astype(np.uint8).reshape(n, d // 8)
        v_sign = pack_signs_1bit(u)
        u_hat = decode_v_unit_np(v_shape, v_sign, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return v_shape, v_sign, beta

    if codec in ("bp", "bm"):
        # V = 2-bit exact Gaussian Lloyd-Max: 4 values per byte, each 2-bit slot = (sign << 1) | mag_bit
        c2 = cb.lm1d_2b  # (2,)
        t0 = 0.5 * (c2[0] + c2[1])
        mag_bit = (np.abs(u) >= t0).astype(np.uint8)
        sign_bit = (u < 0.0).astype(np.uint8)
        code2 = (sign_bit << np.uint8(1)) | mag_bit
        v_code = pack_2bit_indices(code2)
        u_hat = decode_v_unit_np(v_code, None, codec, cb)
        beta = compute_token_scale(x, u_hat, scale_mode, quantize_fp16=quantize_scale_fp16)
        return v_code, None, beta

    raise ValueError(f"Unsupported codec: {codec}")


def decode_v_unit_np(
    payload_a: np.ndarray,
    payload_b: Optional[np.ndarray],
    codec: str,
    cb: Optional[UniversalCodebooks] = None,
) -> np.ndarray:
    """Unpack V payload -> unit-scale rotated vectors (N, D) in float64."""
    cb = load_codebooks() if cb is None else cb
    if codec in ("vq", "vq_2b"):
        return unpack_sfvq4_16(payload_a, cb.sfvq4_16)
    if codec == "vq8":
        assert payload_b is not None
        mags = cb.sfvq8_256[payload_a].reshape(payload_a.shape[0], -1)
        signs = unpack_signs_1bit(payload_b)
        return mags * signs
    if codec in ("bp", "bm"):
        code2 = unpack_2bit_indices(payload_a)
        mag_bit = code2 & np.uint8(1)
        sign_bit = (code2 >> np.uint8(1)) & np.uint8(1)
        mags = cb.lm1d_2b[mag_bit]
        signs = np.where(sign_bit != 0, -1.0, 1.0)
        return mags * signs
    raise ValueError(f"Unsupported codec: {codec}")


# ---------------------------------------------------------------------------
# Full streaming single-head / multi-head fp64 Oracle Cache
# ---------------------------------------------------------------------------

def _stable_softmax_lse(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (probs, logsumexp) along last axis in float64."""
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    exp_s = np.exp(shifted)
    sum_e = np.sum(exp_s, axis=-1, keepdims=True)
    probs = exp_s / sum_e
    lse = m[..., 0] + np.log(sum_e[..., 0])
    return probs, lse


class GeoKVOracleHeadNP:
    """Exact fp64 streaming reference oracle for a single KV-head (serving G query heads)."""

    def __init__(self, head_dim: int, config: GeoKVConfig, quantize_scale_fp16: bool = True) -> None:
        self.d = head_dim
        self.config = config
        self.quantize_scale_fp16 = quantize_scale_fp16
        self.cb = load_codebooks()
        self.r_mat = haar_orthogonal_matrix(head_dim, seed=config.rotation_seed)

        # Unquantized sinks & local buffer (stored in float64 for exact oracle math)
        self.sink_k = np.empty((0, head_dim), dtype=np.float64)
        self.sink_v = np.empty((0, head_dim), dtype=np.float64)
        self.local_k = np.empty((0, head_dim), dtype=np.float64)
        self.local_v = np.empty((0, head_dim), dtype=np.float64)

        # Quantized packed buffers
        self.k_a: Optional[np.ndarray] = None
        self.k_b: Optional[np.ndarray] = None
        self.k_scale = np.empty((0,), dtype=np.float64)
        self.v_a: Optional[np.ndarray] = None
        self.v_b: Optional[np.ndarray] = None
        self.v_scale = np.empty((0,), dtype=np.float64)

        self.transform: Optional[HeadTransformNP] = None
        self.total_len: int = 0

    @property
    def n_quantized(self) -> int:
        return int(self.k_scale.shape[0])

    def append(
        self,
        k_new: np.ndarray,
        v_new: np.ndarray,
        q_ref: Optional[np.ndarray] = None,
    ) -> None:
        """Append (T, D) keys and values, flushing blocks to quantized storage when local overflows."""
        kf = np.asarray(k_new, dtype=np.float64)
        vf = np.asarray(v_new, dtype=np.float64)
        if kf.ndim != 2 or vf.ndim != 2 or kf.shape != vf.shape or kf.shape[1] != self.d:
            raise ValueError(f"Expected (T, {self.d}), got {kf.shape} and {vf.shape}")
        t = kf.shape[0]
        if t == 0:
            return

        idx = 0
        # 1. Fill attention sinks first
        sinks_needed = self.config.sink_size - self.sink_k.shape[0]
        if sinks_needed > 0:
            take = min(sinks_needed, t)
            self.sink_k = np.concatenate([self.sink_k, kf[:take]], axis=0)
            self.sink_v = np.concatenate([self.sink_v, vf[:take]], axis=0)
            idx += take

        # 2. Append remainder to local buffer
        if idx < t:
            self.local_k = np.concatenate([self.local_k, kf[idx:]], axis=0)
            self.local_v = np.concatenate([self.local_v, vf[idx:]], axis=0)

        self.total_len += t

        # 3. Flush multiples of flush_block whenever local exceeds local_window + flush_block - 1
        max_local = self.config.local_window + self.config.flush_block - 1 if self.config.local_window > 0 else 0
        if self.local_k.shape[0] > max_local:
            if self.config.local_window == 0:
                n_flush = self.local_k.shape[0]
            else:
                overflow = self.local_k.shape[0] - self.config.local_window
                n_flush = (overflow // self.config.flush_block) * self.config.flush_block
            if n_flush > 0:
                if self.transform is None:
                    # Fit transform on all available non-sink tokens (excluding anomalous sinks!)
                    self.transform = fit_head_transform_np(
                        self.local_k,
                        self.local_v,
                        self.config,
                        q_ref=q_ref,
                        mode_override=self.config.effective_precond_mode(self.total_len),
                    )
                k_flush = self.local_k[:n_flush]
                v_flush = self.local_v[:n_flush]
                self.local_k = self.local_k[n_flush:]
                self.local_v = self.local_v[n_flush:]
                self._quantize_and_store(k_flush, v_flush)

    def _quantize_and_store(self, k_flush: np.ndarray, v_flush: np.ndarray) -> None:
        assert self.transform is not None
        k_rot = self.transform.encode_k(k_flush, self.r_mat)
        v_rot = self.transform.encode_v(v_flush, self.r_mat)
        ka, kb, ks = encode_k_np(
            k_rot, self.config.codec, self.config.k_scale_mode, self.cb, self.quantize_scale_fp16
        )
        va, vb, vs = encode_v_np(
            v_rot, self.config.codec, self.config.v_scale_mode, self.cb, self.quantize_scale_fp16
        )
        if self.k_a is None:
            self.k_a, self.k_b, self.k_scale = ka, kb, ks
            self.v_a, self.v_b, self.v_scale = va, vb, vs
        else:
            self.k_a = np.concatenate([self.k_a, ka], axis=0)
            if self.k_b is not None and kb is not None:
                self.k_b = np.concatenate([self.k_b, kb], axis=0)
            self.k_scale = np.concatenate([self.k_scale, ks], axis=0)
            self.v_a = np.concatenate([self.v_a, va], axis=0)
            if self.v_b is not None and vb is not None:
                self.v_b = np.concatenate([self.v_b, vb], axis=0)
            self.v_scale = np.concatenate([self.v_scale, vs], axis=0)

    def dequantize_quantized_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        """Dequantize the quantized segment back into raw (N_q, D) K and V space."""
        if self.n_quantized == 0:
            return np.empty((0, self.d), dtype=np.float64), np.empty((0, self.d), dtype=np.float64)
        assert self.transform is not None and self.k_a is not None and self.v_a is not None
        k_rot_hat = decode_k_unit_np(self.k_a, self.k_b, self.config.codec, self.cb) * self.k_scale[:, None]
        v_rot_hat = decode_v_unit_np(self.v_a, self.v_b, self.config.codec, self.cb) * self.v_scale[:, None]
        # Inverse transform K: k_hat = mu_k + (k_rot_hat @ R) @ A_k^T (or * s_k)
        k_pre = k_rot_hat @ self.r_mat
        if self.transform.mode in ("none", "diag_kv", "diag_qkv"):
            assert self.transform.s_k is not None
            k_raw = k_pre * self.transform.s_k + self.transform.mu_k
        else:
            assert self.transform.a_k is not None
            k_raw = k_pre @ self.transform.a_k.T + self.transform.mu_k
        v_raw = self.transform.decode_v_output(v_rot_hat, self.r_mat)
        return k_raw, v_raw

    def attend_concat_fp64(self, q: np.ndarray, sm_scale: Optional[float] = None) -> np.ndarray:
        """Method 1: Explicit dequantization to raw space + concatenated exact fp64 attention."""
        qf = np.asarray(q, dtype=np.float64)
        single = qf.ndim == 1
        if single:
            qf = qf[None, :]
        if self.total_len == 0:
            out = np.zeros_like(qf)
            return out[0] if single else out

        scale = (1.0 / np.sqrt(float(self.d))) if sm_scale is None else float(sm_scale)
        k_q, v_q = self.dequantize_quantized_raw()
        k_all = np.concatenate([self.sink_k, k_q, self.local_k], axis=0)
        v_all = np.concatenate([self.sink_v, v_q, self.local_v], axis=0)
        logits = (qf @ k_all.T) * scale
        probs, _ = _stable_softmax_lse(logits)
        out = probs @ v_all
        return out[0] if single else out

    def attend_split_lse_fp64(self, q: np.ndarray, sm_scale: Optional[float] = None) -> np.ndarray:
        """Method 2: Exact rotated-domain quantized attention + Split-LSE combine with BF16 sinks/local.

        This matches the EXACT mathematical factorization executed by the fused Triton decode kernel
        (zero inverse rotation inside the O(L) loop!).
        """
        qf = np.asarray(q, dtype=np.float64)
        single = qf.ndim == 1
        if single:
            qf = qf[None, :]
        if self.total_len == 0:
            out = np.zeros_like(qf)
            return out[0] if single else out

        scale = (1.0 / np.sqrt(float(self.d))) if sm_scale is None else float(sm_scale)

        # Unquantized portion (sinks + local window)
        k_u = np.concatenate([self.sink_k, self.local_k], axis=0)
        v_u = np.concatenate([self.sink_v, self.local_v], axis=0)
        has_u = k_u.shape[0] > 0
        has_q = self.n_quantized > 0

        if has_u:
            logits_u = (qf @ k_u.T) * scale
            p_u, lse_u = _stable_softmax_lse(logits_u)
            o_u = p_u @ v_u
        else:
            o_u = np.zeros_like(qf)
            lse_u = np.full((qf.shape[0],), -np.inf, dtype=np.float64)

        if not has_q:
            return o_u[0] if single else o_u

        assert self.transform is not None and self.k_a is not None and self.v_a is not None
        q_rot = self.transform.transform_q(qf, self.r_mat)
        # Constant shift <q, mu_k> * scale puts quantized logits in the exact same frame as unquantized!
        c_k = (qf @ self.transform.mu_k) * scale  # (G,)

        k_unit = decode_k_unit_np(self.k_a, self.k_b, self.config.codec, self.cb)
        v_unit = decode_v_unit_np(self.v_a, self.v_b, self.config.codec, self.cb)
        logits_q = ((q_rot @ k_unit.T) * self.k_scale[None, :]) * scale + c_k[:, None]
        p_q, lse_q = _stable_softmax_lse(logits_q)
        o_q_rot = (p_q * self.v_scale[None, :]) @ v_unit
        o_q = self.transform.decode_v_output(o_q_rot, self.r_mat)

        if not has_u:
            return o_q[0] if single else o_q

        # Exact log-sum-exp unification: w_q = sigmoid(lse_q - lse_u)
        diff = lse_q - lse_u
        # Numerically stable sigmoid for arbitrary large +/- diff
        w_q = np.where(diff >= 0.0, 1.0 / (1.0 + np.exp(-np.minimum(diff, 700.0))), np.exp(np.maximum(diff, -700.0)) / (1.0 + np.exp(np.maximum(diff, -700.0))))
        w_u = 1.0 - w_q
        out = w_q[:, None] * o_q + w_u[:, None] * o_u
        return out[0] if single else out

    def measure_runtime_memory(self) -> MemoryBreakdown:
        """Exact byte breakdown of this single-head oracle converted to FP16/BF16 runtime dtypes."""
        k_payload = (self.k_a.nbytes if self.k_a is not None else 0) + (
            self.k_b.nbytes if self.k_b is not None else 0
        )
        v_payload = (self.v_a.nbytes if self.v_a is not None else 0) + (
            self.v_b.nbytes if self.v_b is not None else 0
        )
        k_scale_b = self.n_quantized * 2
        v_scale_b = self.n_quantized * 2
        dtype_b = self.config.unquantized_dtype_bytes
        sink_b = (self.sink_k.size + self.sink_v.size) * dtype_b
        local_b = (self.local_k.size + self.local_v.size) * dtype_b
        p_b = (
            precond_bytes_per_head(
                self.transform.mode, self.d, self.config.center_k, self.config.center_v
            )
            if self.transform is not None
            else 0
        )
        shared_b = (self.d * self.d * 2) + self.cb.total_runtime_bytes_fp16(self.config.codec)
        meta_b = 64
        bf16_b = 2 * self.total_len * self.d * 2
        return MemoryBreakdown(
            batch_size=1,
            num_layers=1,
            num_kv_heads=1,
            seq_len=self.total_len,
            head_dim=self.d,
            k_payload_bytes=k_payload,
            v_payload_bytes=v_payload,
            k_scale_bytes=k_scale_b,
            v_scale_bytes=v_scale_b,
            sink_bytes=sink_b,
            local_bytes=local_b,
            precond_bytes=p_b,
            shared_asset_bytes=shared_b,
            metadata_bytes=meta_b,
            bf16_total_bytes=bf16_b,
        )
