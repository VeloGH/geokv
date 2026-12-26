"""Fair reference implementations of competing sub-3-bit and 4-bit KV-cache baselines
for apples-to-apples accuracy and strict zero-omission byte-accounting comparisons:

  1. TurboQuant-MSE  (Haar rotation + per-token 1D Lloyd-Max, K=3b / V=2b or 2b/2b)
  2. TurboQuant-prod (Haar rotation + 2-bit Lloyd-Max + 1-bit QJL asymmetric estimator on K, 2-bit on V)
  3. KIVI-2bit       (per-channel K 2-bit asymmetric + per-token V 2-bit asymmetric, G=64, R=128)
  4. KIVI-4bit/INT4  (per-channel K 4-bit asymmetric + per-token V 4-bit asymmetric, G=64, R=128)
  5. PolarQuant      (Han et al. 2025: Haar rotation + recursive 2D polar transformation with
                      exact analytical sin^{2^{l-1}-1}(2*theta) Lloyd-Max angle codebooks)
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .codebooks import load_codebooks
from .reference import _stable_softmax_lse, compute_token_scale
from .transforms import haar_orthogonal_matrix


@dataclass(frozen=True)
class BaselineEvalResult:
    name: str
    true_bits_per_elem: float
    logit_rmse: float
    kl_div: float
    out_rel_l2: float
    needle_top1_acc: float


# ---------------------------------------------------------------------------
# Exact Analytical PolarQuant Codebooks & Recursive Polar Transform
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def polarquant_level_centroids(level: int, bits: int) -> np.ndarray:
    """Exact analytical data-independent Lloyd-Max angle centroids for PolarQuant level `level` (>= 1).

    - Level 1: angle phi in [-pi, pi) is uniform -> 2^bits uniform centers.
    - Level l >= 2: angle theta in [0, pi/2] has exact isotropic Gaussian density
      p_l(theta) proportional to sin(2*theta)^(2^(l-1) - 1) -> deterministic 4096-point
      quadrature Lloyd-Max centroids (zero data-dependent training).
    """
    m = 1 << bits
    if level == 1:
        step = (2.0 * math.pi) / float(m)
        return (-math.pi + (np.arange(m, dtype=np.float64) + 0.5) * step).astype(np.float64)

    power = (1 << (level - 1)) - 1
    n_grid = 4096
    edges = np.linspace(0.0, 0.5 * math.pi, n_grid + 1, dtype=np.float64)
    grid = 0.5 * (edges[:-1] + edges[1:])
    # Compute log-density stabilized at peak theta = pi/4 where sin(2*theta) = 1.0
    s2 = np.clip(np.sin(2.0 * grid), 1e-300, 1.0)
    weights = np.exp(float(power) * np.log(s2))
    weights /= np.sum(weights)

    # Quantile initialization for fast deterministic convergence
    cdf = np.cumsum(weights)
    q_targets = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
    centroids = np.interp(q_targets, cdf, grid)

    for _ in range(120):
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        idx = np.searchsorted(mids, grid)
        new_c = centroids.copy()
        for k in range(m):
            mask = idx == k
            w_sum = float(np.sum(weights[mask]))
            if w_sum > 1e-30:
                new_c[k] = float(np.sum(grid[mask] * weights[mask]) / w_sum)
        if np.max(np.abs(new_c - centroids)) < 1e-13:
            centroids = new_c
            break
        centroids = new_c
    return centroids


def polar_forward_np(x_rot: np.ndarray, n_levels: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Recursive 2D polar transform of rotated vectors x_rot [..., D] for `n_levels` levels."""
    d = x_rot.shape[-1]
    if d % (1 << n_levels) != 0:
        raise ValueError(f"head_dim={d} must be divisible by 2^{n_levels}")
    angles: List[np.ndarray] = []
    cur = x_rot.astype(np.float64)
    for lvl in range(1, n_levels + 1):
        pairs = cur.reshape(*cur.shape[:-1], -1, 2)
        a = pairs[..., 0]
        b = pairs[..., 1]
        r = np.hypot(a, b)
        ang = np.arctan2(b, a)
        angles.append(ang)
        cur = r
    return cur, angles


def polar_inverse_np(radii: np.ndarray, angles: List[np.ndarray]) -> np.ndarray:
    """Exact inverse recursive 2D polar transform reconstructing [..., D]."""
    cur = radii.astype(np.float64)
    for ang in reversed(angles):
        c = cur * np.cos(ang)
        s = cur * np.sin(ang)
        cur = np.stack([c, s], axis=-1).reshape(*cur.shape[:-1], -1)
    return cur


def _quant_polar_np(x_rot: np.ndarray, n_levels: int, b1: int, b_hi: int) -> np.ndarray:
    radii, angles = polar_forward_np(x_rot, n_levels)
    radii_q = radii.astype(np.float16).astype(np.float64)
    q_angles: List[np.ndarray] = []
    for lvl_idx, ang in enumerate(angles):
        lvl = lvl_idx + 1
        bits = b1 if lvl == 1 else b_hi
        cb = polarquant_level_centroids(lvl, bits)
        if lvl == 1:
            # Periodic nearest-bin index on [-pi, pi)
            m = 1 << bits
            step = (2.0 * math.pi) / float(m)
            idx = np.floor((ang + math.pi) / step).astype(np.int64) % m
            q_angles.append(cb[idx])
        else:
            idx = np.argmin(np.abs(ang[..., None] - cb[None, None, :]), axis=-1)
            q_angles.append(cb[idx])
    return polar_inverse_np(radii_q, q_angles)


def polarquant_bytes_per_token(d: int, n_levels: int, b1: int, b_hi: int) -> int:
    """Exact packed runtime bytes/token for one PolarQuant vector (angles packed + FP16 root radii)."""
    lvl1_bits = (d // 2) * b1
    hi_angles = sum(d // (1 << lvl) for lvl in range(2, n_levels + 1))
    hi_bits = hi_angles * b_hi
    n_radii = d // (1 << n_levels)
    return ((lvl1_bits + 7) // 8) + ((hi_bits + 7) // 8) + (n_radii * 2)


# ---------------------------------------------------------------------------
# 1D Lloyd-Max & Asymmetric Group Helpers
# ---------------------------------------------------------------------------


def _quant_1d_lloyd(x_rot: np.ndarray, centroids: np.ndarray, scale_mode: str = "mse") -> np.ndarray:
    d = x_rot.shape[-1]
    norms = np.linalg.norm(x_rot, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    u = np.where(norms > 1e-12, (x_rot / safe) * np.sqrt(float(d)), 0.0)
    a = np.abs(u)
    idx = np.argmin(np.abs(a[..., None] - centroids[None, None, :]), axis=-1)
    u_hat = np.where(u < 0.0, -1.0, 1.0) * centroids[idx]
    beta = compute_token_scale(x_rot, u_hat, scale_mode, quantize_fp16=True)  # type: ignore[arg-type]
    return u_hat * beta[:, None]


def _asym_nbit_group(x: np.ndarray, bits: int, group_size: int) -> np.ndarray:
    """N-bit asymmetric uniform quantization along the last dimension in groups of group_size."""
    qmax = float((1 << bits) - 1)
    orig_shape = x.shape
    n_last = orig_shape[-1]
    pad = (group_size - (n_last % group_size)) % group_size
    if pad:
        xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)], mode="edge")
    else:
        xp = x
    g = xp.reshape(*orig_shape[:-1], -1, group_size)
    mn = np.min(g, axis=-1, keepdims=True).astype(np.float16).astype(np.float64)
    mx = np.max(g, axis=-1, keepdims=True).astype(np.float16).astype(np.float64)
    scale = np.maximum((mx - mn) / qmax, 1e-8).astype(np.float16).astype(np.float64)
    q = np.clip(np.round((g - mn) / scale), 0.0, qmax)
    deq = (mn + q * scale).reshape(*orig_shape[:-1], -1)
    return deq[..., :n_last]


def _asym_2bit_group(x: np.ndarray, group_size: int) -> np.ndarray:
    return _asym_nbit_group(x, bits=2, group_size=group_size)


def _split_sink_body_local(n: int, sink_size: int, local_window: int) -> Tuple[int, int, int]:
    n_sink = min(n, max(0, sink_size))
    rem = n - n_sink
    n_local = min(rem, max(0, local_window))
    n_q = rem - n_local
    return n_sink, n_q, n_local


# ---------------------------------------------------------------------------
# Public Single-Head Reference Evaluators (NumPy fp64)
# ---------------------------------------------------------------------------


def eval_turboquant_mse_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    k_bits: int = 3,
    v_bits: int = 2,
    seed: int = 2026,
    sink_size: int = 0,
    local_window: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """TurboQuant-MSE baseline (Haar rotation + 1D Lloyd-Max, MSE scaling)."""
    n, d = k.shape
    cb = load_codebooks()
    r = haar_orthogonal_matrix(d, seed=seed)
    c_k = cb.lm1d_3b if k_bits == 3 else cb.lm1d_2b
    c_v = cb.lm1d_3b if v_bits == 3 else cb.lm1d_2b

    n_sink, n_q, n_local = _split_sink_body_local(n, sink_size, local_window)
    k_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    if n_sink > 0:
        k_parts.append(k[:n_sink])
        v_parts.append(v[:n_sink])
    if n_q > 0:
        kb = k[n_sink : n_sink + n_q]
        vb = v[n_sink : n_sink + n_q]
        k_parts.append(_quant_1d_lloyd(kb @ r.T, c_k, "mse") @ r)
        v_parts.append(_quant_1d_lloyd(vb @ r.T, c_v, "mse") @ r)
    if n_local > 0:
        k_parts.append(k[n_sink + n_q :])
        v_parts.append(v[n_sink + n_q :])

    k_hat = np.concatenate(k_parts, axis=0)
    v_hat = np.concatenate(v_parts, axis=0)
    logits = (q @ k_hat.T) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)
    out = probs @ v_hat

    # True bytes: quantized payload + 2 FP16 scales/tok + exact BF16 sinks/local + shared R
    total_bytes = n_q * ((d * (k_bits + v_bits)) // 8 + 4) + (n_sink + n_local) * 2 * d * 2 + d * d * 2
    true_bits = (total_bytes * 8.0) / float(2 * n * d)
    return logits, out, true_bits


def eval_turboquant_prod_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    seed: int = 2026,
    sink_size: int = 0,
    local_window: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """TurboQuant-prod / QJL baseline: K = 2-bit Lloyd-Max + 1-bit QJL asymmetric estimator, V = 2-bit."""
    n, d = k.shape
    cb = load_codebooks()
    r = haar_orthogonal_matrix(d, seed=seed)
    rng = np.random.default_rng(seed + 999)
    s_qjl = rng.standard_normal((d, d), dtype=np.float64)

    n_sink, n_q, n_local = _split_sink_body_local(n, sink_size, local_window)
    logit_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    inv_sqrt_d = 1.0 / np.sqrt(float(d))

    if n_sink > 0:
        logit_parts.append((q @ k[:n_sink].T) * inv_sqrt_d)
        v_parts.append(v[:n_sink])
    if n_q > 0:
        k_rot = k[n_sink : n_sink + n_q] @ r.T
        v_rot = v[n_sink : n_sink + n_q] @ r.T
        q_rot = q @ r.T
        k_base = _quant_1d_lloyd(k_rot, cb.lm1d_2b, "mse")
        res = k_rot - k_base
        z = np.where((res @ s_qjl.T) >= 0.0, 1.0, -1.0)
        rnorm = np.linalg.norm(res, axis=1).astype(np.float16).astype(np.float64)
        q_proj = q_rot @ s_qjl.T
        qjl_corr = (np.sqrt(np.pi / 2.0) / float(d)) * (q_proj @ z.T) * rnorm[None, :]
        logit_parts.append(((q_rot @ k_base.T) + qjl_corr) * inv_sqrt_d)
        v_parts.append(_quant_1d_lloyd(v_rot, cb.lm1d_2b, "mse") @ r)
    if n_local > 0:
        logit_parts.append((q @ k[n_sink + n_q :].T) * inv_sqrt_d)
        v_parts.append(v[n_sink + n_q :])

    logits = np.concatenate(logit_parts, axis=-1)
    v_hat = np.concatenate(v_parts, axis=0)
    probs, _ = _stable_softmax_lse(logits)
    out = probs @ v_hat

    # True bytes: K=3b payload + 2 FP16 scales (base + residual), V=2b + 1 FP16 scale + BF16 unq + R + S
    total_bytes = (
        n_q * ((d * 5) // 8 + 6)
        + (n_sink + n_local) * 2 * d * 2
        + 2 * d * d * 2
    )
    true_bits = (total_bytes * 8.0) / float(2 * n * d)
    return logits, out, true_bits


def _eval_kivi_nbit_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    bits: int,
    group_size: int = 64,
    residual_len: int = 128,
    sink_size: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    n, d = k.shape
    n_sink, n_q, n_res = _split_sink_body_local(n, sink_size, residual_len)

    k_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    if n_sink > 0:
        k_parts.append(k[:n_sink])
        v_parts.append(v[:n_sink])
    if n_q > 0:
        kb = k[n_sink : n_sink + n_q]
        vb = v[n_sink : n_sink + n_q]
        k_parts.append(_asym_nbit_group(kb.T, bits=bits, group_size=group_size).T)
        v_parts.append(_asym_nbit_group(vb, bits=bits, group_size=group_size))
    if n_res > 0:
        k_parts.append(k[n_sink + n_q :])
        v_parts.append(v[n_sink + n_q :])

    k_hat = np.concatenate(k_parts, axis=0)
    v_hat = np.concatenate(v_parts, axis=0)
    logits = (q @ k_hat.T) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)
    out = probs @ v_hat

    n_groups_k = ((n_q + group_size - 1) // group_size) * d if n_q > 0 else 0
    n_groups_v = n_q * ((d + group_size - 1) // group_size) if n_q > 0 else 0
    quant_payload_bytes = (n_q * d * bits * 2) // 8
    meta_bytes = (n_groups_k + n_groups_v) * 4  # scale FP16 + zp FP16
    unq_bytes = (n_sink + n_res) * d * 2 * 2
    true_bits = ((quant_payload_bytes + meta_bytes + unq_bytes) * 8.0) / float(2 * n * d)
    return logits, out, true_bits


def eval_kivi_2bit_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    group_size: int = 64,
    residual_len: int = 128,
    sink_size: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """KIVI-2bit baseline: per-channel K (along seq dim) + per-token V (along head dim) + FP16 residual."""
    return _eval_kivi_nbit_np(
        q, k, v, bits=2, group_size=group_size, residual_len=residual_len, sink_size=sink_size
    )


def eval_kivi_4bit_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    group_size: int = 64,
    residual_len: int = 128,
    sink_size: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """KIVI-4bit / INT4-asym baseline: per-channel K + per-token V 4-bit asymmetric + FP16 residual."""
    return _eval_kivi_nbit_np(
        q, k, v, bits=4, group_size=group_size, residual_len=residual_len, sink_size=sink_size
    )


def eval_polarquant_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    k_b1: int = 4,
    v_b1: int = 2,
    b_hi: int = 2,
    n_levels: int = 7,
    seed: int = 2026,
    sink_size: int = 0,
    local_window: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """PolarQuant baseline (Han et al. 2025): Haar rotation + recursive 2D polar quantization.

    Default (`k_b1=4, v_b1=2, b_hi=2, n_levels=7` for D=128):
      K = 50 B/tok (3.125 b/e), V = 34 B/tok (2.125 b/e) -> 2.625 b/e asymptotic (exact match to GeoKV).
    Paper 4.2x preset (`k_b1=4, v_b1=4, b_hi=2, n_levels=4`):
      K = 62 B/tok (3.875 b/e), V = 62 B/tok (3.875 b/e) -> 3.875 b/e asymptotic (~4.13x vs BF16).
    """
    n, d = k.shape
    max_levels = int(round(math.log2(d)))
    eff_levels = min(n_levels, max_levels)
    while d % (1 << eff_levels) != 0 and eff_levels > 1:
        eff_levels -= 1

    r = haar_orthogonal_matrix(d, seed=seed)
    n_sink, n_q, n_local = _split_sink_body_local(n, sink_size, local_window)
    k_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    if n_sink > 0:
        k_parts.append(k[:n_sink])
        v_parts.append(v[:n_sink])
    if n_q > 0:
        kb = k[n_sink : n_sink + n_q]
        vb = v[n_sink : n_sink + n_q]
        k_parts.append(_quant_polar_np(kb @ r.T, eff_levels, k_b1, b_hi) @ r)
        v_parts.append(_quant_polar_np(vb @ r.T, eff_levels, v_b1, b_hi) @ r)
    if n_local > 0:
        k_parts.append(k[n_sink + n_q :])
        v_parts.append(v[n_sink + n_q :])

    k_hat = np.concatenate(k_parts, axis=0)
    v_hat = np.concatenate(v_parts, axis=0)
    logits = (q @ k_hat.T) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)
    out = probs @ v_hat

    k_bpt = polarquant_bytes_per_token(d, eff_levels, k_b1, b_hi)
    v_bpt = polarquant_bytes_per_token(d, eff_levels, v_b1, b_hi)
    cb_bytes = ((1 << k_b1) + (1 << v_b1) + max(0, eff_levels - 1) * (1 << b_hi)) * 2
    total_bytes = n_q * (k_bpt + v_bpt) + (n_sink + n_local) * 2 * d * 2 + d * d * 2 + cb_bytes
    true_bits = (total_bytes * 8.0) / float(2 * n * d)
    return logits, out, true_bits
