"""Fair reference implementations of competing sub-3-bit KV-cache baselines
for apples-to-apples accuracy and true-byte-accounting comparisons:

  1. TurboQuant-MSE  (Haar rotation + per-token 1D Lloyd-Max, K=3b / V=2b or 2b/2b)
  2. TurboQuant-prod (Haar rotation + 2-bit Lloyd-Max + 1-bit QJL on K, 2-bit on V)
  3. KIVI-2bit       (per-channel K 2-bit asymmetric + per-token V 2-bit asymmetric,
                      group size G=64, residual buffer R=128)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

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


def eval_turboquant_mse_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    k_bits: int = 3,
    v_bits: int = 2,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """TurboQuant-MSE baseline (rotation + 1D Lloyd-Max, no centering, no precond, no VQ)."""
    n, d = k.shape
    cb = load_codebooks()
    r = haar_orthogonal_matrix(d, seed=seed)
    k_rot = k @ r.T
    v_rot = v @ r.T
    q_rot = q @ r.T
    c_k = cb.lm1d_3b if k_bits == 3 else cb.lm1d_2b
    c_v = cb.lm1d_3b if v_bits == 3 else cb.lm1d_2b
    k_hat = _quant_1d_lloyd(k_rot, c_k, "mse")
    v_hat = _quant_1d_lloyd(v_rot, c_v, "mse")
    logits = (q_rot @ k_hat.T) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)
    out = (probs @ v_hat) @ r
    # True bits: k_bits + v_bits + 2 * (16 / d) + shared R
    total_bytes = n * ((d * (k_bits + v_bits)) // 8 + 4) + d * d * 2
    true_bits = (total_bytes * 8.0) / float(2 * n * d)
    return logits, out, true_bits


def eval_turboquant_prod_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """TurboQuant-prod baseline: K = 2-bit Lloyd-Max + 1-bit QJL (3b payload + 2 FP16 scales), V = 2-bit."""
    n, d = k.shape
    cb = load_codebooks()
    r = haar_orthogonal_matrix(d, seed=seed)
    rng = np.random.default_rng(seed + 999)
    s_qjl = rng.standard_normal((d, d), dtype=np.float64)

    k_rot = k @ r.T
    v_rot = v @ r.T
    q_rot = q @ r.T

    k_base = _quant_1d_lloyd(k_rot, cb.lm1d_2b, "mse")
    res = k_rot - k_base
    z = np.where((res @ s_qjl.T) >= 0.0, 1.0, -1.0)
    rnorm = np.linalg.norm(res, axis=1).astype(np.float16).astype(np.float64)
    q_proj = q_rot @ s_qjl.T
    qjl_corr = (np.sqrt(np.pi / 2.0) / float(d)) * (q_proj @ z.T) * rnorm[None, :]
    logits = ((q_rot @ k_base.T) + qjl_corr) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)

    v_hat = _quant_1d_lloyd(v_rot, cb.lm1d_2b, "mse")
    out = (probs @ v_hat) @ r

    # True bits: K=3b payload + 2 FP16 scales (base + residual), V=2b payload + 1 FP16 scale + R + S
    total_bytes = n * ((d * 5) // 8 + 6) + 2 * d * d * 2
    true_bits = (total_bytes * 8.0) / float(2 * n * d)
    return logits, out, true_bits


def _asym_2bit_group(x: np.ndarray, group_size: int) -> np.ndarray:
    """2-bit asymmetric uniform quantization along the last dimension in groups of group_size."""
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
    scale = np.maximum((mx - mn) / 3.0, 1e-8).astype(np.float16).astype(np.float64)
    q = np.clip(np.round((g - mn) / scale), 0.0, 3.0)
    deq = (mn + q * scale).reshape(*orig_shape[:-1], -1)
    return deq[..., :n_last]


def eval_kivi_2bit_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    group_size: int = 64,
    residual_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """KIVI-2bit baseline: per-channel K (along seq dim) + per-token V (along head dim) + FP16 residual."""
    n, d = k.shape
    n_res = min(n, residual_len)
    n_q = n - n_res
    if n_q > 0:
        # K quantized per-channel across groups of `group_size` tokens
        k_q = _asym_2bit_group(k[:n_q].T, group_size).T
        # V quantized per-token across groups of `group_size` channels
        v_q = _asym_2bit_group(v[:n_q], group_size)
        k_hat = np.concatenate([k_q, k[n_q:]], axis=0)
        v_hat = np.concatenate([v_q, v[n_q:]], axis=0)
    else:
        k_hat, v_hat = k.copy(), v.copy()

    logits = (q @ k_hat.T) / np.sqrt(float(d))
    probs, _ = _stable_softmax_lse(logits)
    out = probs @ v_hat

    # Exact KIVI-2bit byte count:
    # Quantized K+V payload: 2 bits/elem each
    # Per-group FP16 scale + zero-point = 4 bytes per group of `group_size` elements -> 32/group_size bits/elem
    n_groups_k = ((n_q + group_size - 1) // group_size) * d if n_q > 0 else 0
    n_groups_v = n_q * ((d + group_size - 1) // group_size) if n_q > 0 else 0
    quant_payload_bytes = (n_q * d * 2 * 2) // 8
    meta_bytes = (n_groups_k + n_groups_v) * 4  # scale FP16 + zp FP16
    res_bytes = n_res * d * 2 * 2
    true_bits = ((quant_payload_bytes + meta_bytes + res_bytes) * 8.0) / float(2 * n * d)
    return logits, out, true_bits
