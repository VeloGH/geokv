"""Geometric transforms: Mezzadri Haar orthogonal rotations, exact centering,
and Cauchy-Schwarz / Matrix Geometric Mean preconditioners.

Mathematical guarantees (verified in tests/test_math_properties.py):
1. Orthogonal invariance: R^T R = I_d to machine precision.
2. Exact shift invariance: writing k_t = mu_K + (k_t - mu_K),
     <q, k_t> = <q, mu_K> + <q, k_t - mu_K>.
   The constant <q, mu_K> cancels inside softmax over quantized keys, and is
   added once when unifying quantized logits with uncentered BF16 sink/local logits.
3. Exact bilinear invariance: for any invertible A_K in GL(d),
     q_bar = R A_K^T q,   k_bar = R A_K^{-1} (k - mu_K)
     => <q_bar, k_bar> = <q, k - mu_K> identically.
   Minimizing isotropic quantization logit MSE
     (gamma_b / d) * tr(A_K^T Sigma_Q A_K) * tr(A_K^{-1} Sigma_K A_K^{-T})
   yields:
     - Diagonal optimal (Cauchy-Schwarz):  s_j = sqrt(sigma_{K,j} / tau_{Q,j})
     - Matrix optimal (Geometric Mean):    A_K^* = Sigma_Q^{-1/2} (Sigma_Q^{1/2} Sigma_K Sigma_Q^{1/2})^{1/4}
     - Query-free minimax (Sigma_Q = I):   A_K^* = Sigma_K^{1/4}
   And for Values (Euclidean MSE):         A_V^* = Sigma_V^{1/4},  s_{V,j} = sqrt(sigma_{V,j}).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import GeoKVConfig, PrecondMode


@functools.lru_cache(maxsize=32)
def haar_orthogonal_matrix(d: int, seed: int = 2026) -> np.ndarray:
    """Generate a deterministic Haar-uniform orthogonal matrix R in O(d) (float64).

    Uses Mezzadri (2007) QR with positive-diagonal normalization so that R is
    strictly distributed according to the Haar measure on O(d).
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((d, d), dtype=np.float64)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    return np.ascontiguousarray(q, dtype=np.float64)


def _sym_matrix_power(mat: np.ndarray, power: float, eps: float = 1e-12) -> np.ndarray:
    """Symmetric matrix power M^p via eigendecomposition in float64."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.maximum(evals, eps)
    return (evecs * (evals ** power)) @ evecs.T


@dataclass
class HeadTransformNP:
    """Exact per-KV-head centering and preconditioning state (float64 reference)."""

    mode: PrecondMode
    d: int
    mu_k: np.ndarray          # (d,)
    mu_v: np.ndarray          # (d,)
    # Diagonal factors (used when mode in none, diag_kv, diag_qkv)
    s_k: Optional[np.ndarray] # (d,) where q_bar = R (s_k * q), k_bar = R (k_c / s_k)
    s_v: Optional[np.ndarray] # (d,) where v_bar = R (v_c / s_v), v_hat = mu_v + s_v * (R^T v_bar_hat)
    # Full-matrix factors (used when mode in geom_kv, geom_qkv)
    # Stored compactly in factored/orthogonalized form:
    #   For geom_kv: symmetric A_K = U_k diag(lam_k) U_k^T (only 1 dxd matrix U_k + d vector lam_k!)
    #   For geom_qkv: A_k and A_k_inv explicitly (with A_k @ A_k_inv = I)
    a_k: Optional[np.ndarray]     # (d, d)
    a_k_inv: Optional[np.ndarray] # (d, d)
    a_v: Optional[np.ndarray]     # (d, d)
    a_v_inv: Optional[np.ndarray] # (d, d)
    # Symmetric eigenfactor representation for exact compact storage accounting in geom_kv
    u_k: Optional[np.ndarray] = None  # (d, d) orthogonal
    l_k: Optional[np.ndarray] = None  # (d,) positive eigenvalues of A_k
    u_v: Optional[np.ndarray] = None  # (d, d) orthogonal
    l_v: Optional[np.ndarray] = None  # (d,) positive eigenvalues of A_v

    def encode_k(self, k: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
        """Transform raw keys (..., d) -> rotated preconditioned centered keys (..., d)."""
        kc = np.asarray(k, dtype=np.float64) - self.mu_k
        if self.mode in ("none", "diag_kv", "diag_qkv"):
            assert self.s_k is not None
            kp = kc / self.s_k
        else:
            assert self.a_k_inv is not None
            kp = kc @ self.a_k_inv.T
        return kp @ r_mat.T

    def transform_q(self, q: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
        """Transform raw queries (..., d) -> rotated preconditioned queries (..., d)."""
        qf = np.asarray(q, dtype=np.float64)
        if self.mode in ("none", "diag_kv", "diag_qkv"):
            assert self.s_k is not None
            qp = qf * self.s_k
        else:
            assert self.a_k is not None
            qp = qf @ self.a_k
        return qp @ r_mat.T

    def encode_v(self, v: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
        """Transform raw values (..., d) -> rotated preconditioned centered values (..., d)."""
        vc = np.asarray(v, dtype=np.float64) - self.mu_v
        if self.mode in ("none", "diag_kv", "diag_qkv"):
            assert self.s_v is not None
            vp = vc / self.s_v
        else:
            assert self.a_v_inv is not None
            vp = vc @ self.a_v_inv.T
        return vp @ r_mat.T

    def decode_v_output(self, o_rot: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
        """Inverse-transform accumulated rotated value output (..., d) -> raw V space."""
        o_pre = np.asarray(o_rot, dtype=np.float64) @ r_mat
        if self.mode in ("none", "diag_kv", "diag_qkv"):
            assert self.s_v is not None
            o_raw = o_pre * self.s_v
        else:
            assert self.a_v is not None
            o_raw = o_pre @ self.a_v.T
        return o_raw + self.mu_v


def fit_head_transform_np(
    k_ref: np.ndarray,
    v_ref: np.ndarray,
    config: GeoKVConfig,
    q_ref: Optional[np.ndarray] = None,
    mode_override: Optional[PrecondMode] = None,
) -> HeadTransformNP:
    """Fit per-KV-head centering and preconditioning in float64 from reference K, V (and optional Q).

    Args:
        k_ref: (N, d) keys for one KV head.
        v_ref: (N, d) values for one KV head.
        config: GeoKVConfig.
        q_ref: optional (M, d) queries from the GQA group sharing this KV head.
        mode_override: explicit PrecondMode overriding config.effective_precond_mode.
    """
    k_f = np.asarray(k_ref, dtype=np.float64)
    v_f = np.asarray(v_ref, dtype=np.float64)
    if k_f.ndim != 2 or v_f.ndim != 2 or k_f.shape != v_f.shape:
        raise ValueError(f"Expected matching 2D (N, d) arrays, got {k_f.shape} and {v_f.shape}")
    n, d = k_f.shape

    mode: PrecondMode = mode_override if mode_override is not None else config.effective_precond_mode(n)
    if n == 0:
        return HeadTransformNP(
            mode="none",
            d=d,
            mu_k=np.zeros(d, dtype=np.float64),
            mu_v=np.zeros(d, dtype=np.float64),
            s_k=np.ones(d, dtype=np.float64),
            s_v=np.ones(d, dtype=np.float64),
            a_k=None,
            a_k_inv=None,
            a_v=None,
            a_v_inv=None,
        )

    mu_k = np.mean(k_f, axis=0) if config.center_k else np.zeros(d, dtype=np.float64)
    mu_v = np.mean(v_f, axis=0) if config.center_v else np.zeros(d, dtype=np.float64)
    kc = k_f - mu_k
    vc = v_f - mu_v

    reg = config.precond_reg
    clip = config.precond_clip
    eps = 1e-8

    if mode == "none":
        return HeadTransformNP(
            mode="none",
            d=d,
            mu_k=mu_k,
            mu_v=mu_v,
            s_k=np.ones(d, dtype=np.float64),
            s_v=np.ones(d, dtype=np.float64),
            a_k=None,
            a_k_inv=None,
            a_v=None,
            a_v_inv=None,
        )

    if mode in ("diag_kv", "diag_qkv"):
        var_k = np.mean(kc * kc, axis=0)
        mean_vk = float(np.mean(var_k))
        if mean_vk <= eps:
            s_k = np.ones(d, dtype=np.float64)
        else:
            var_k_reg = (1.0 - reg) * var_k + reg * mean_vk
            sig_k = np.sqrt(np.maximum(var_k_reg, eps))
            if mode == "diag_qkv" and q_ref is not None and len(q_ref) > 0:
                qf = np.asarray(q_ref, dtype=np.float64)
                var_q = np.mean(qf * qf, axis=0)
                mean_vq = float(np.mean(var_q))
                if mean_vq > eps:
                    var_q_reg = (1.0 - reg) * var_q + reg * mean_vq
                    tau_q = np.sqrt(np.maximum(var_q_reg, eps))
                    raw_sk = np.sqrt(sig_k / tau_q)
                else:
                    raw_sk = np.sqrt(sig_k)
            else:
                raw_sk = np.sqrt(sig_k)
            # Normalize geometric mean to 1.0 before clipping so scaling stays well-conditioned
            gmean_k = np.exp(np.mean(np.log(np.maximum(raw_sk, eps))))
            s_k = np.clip(raw_sk / gmean_k, 1.0 / clip, clip)

        var_v = np.mean(vc * vc, axis=0)
        mean_vv = float(np.mean(var_v))
        if mean_vv <= eps:
            s_v = np.ones(d, dtype=np.float64)
        else:
            var_v_reg = (1.0 - reg) * var_v + reg * mean_vv
            raw_sv = np.sqrt(np.sqrt(np.maximum(var_v_reg, eps)))
            gmean_v = np.exp(np.mean(np.log(np.maximum(raw_sv, eps))))
            s_v = np.clip(raw_sv / gmean_v, 1.0 / clip, clip)

        return HeadTransformNP(
            mode=mode,
            d=d,
            mu_k=mu_k,
            mu_v=mu_v,
            s_k=s_k,
            s_v=s_v,
            a_k=None,
            a_k_inv=None,
            a_v=None,
            a_v_inv=None,
        )

    # Full-covariance matrix preconditioner: geom_kv or geom_qkv
    # Fit V: symmetric spectral square-root companding A_V = Sigma_V^{1/4}
    sig_v_mat = (vc.T @ vc) / float(n)
    tr_v = float(np.trace(sig_v_mat)) / d
    if tr_v <= eps:
        u_v = np.eye(d, dtype=np.float64)
        l_v = np.ones(d, dtype=np.float64)
    else:
        sig_v_reg = (1.0 - reg) * sig_v_mat + reg * tr_v * np.eye(d, dtype=np.float64)
        evals_v, u_v = np.linalg.eigh(0.5 * (sig_v_reg + sig_v_reg.T))
        evals_v = np.maximum(evals_v, eps * tr_v)
        raw_lv = evals_v ** 0.25
        gmean_v = np.exp(np.mean(np.log(raw_lv)))
        l_v = np.clip(raw_lv / gmean_v, 1.0 / clip, clip)
    a_v = (u_v * l_v[None, :]) @ u_v.T
    a_v_inv = (u_v * (1.0 / l_v)[None, :]) @ u_v.T

    # Fit K: either query-free A_K = Sigma_K^{1/4} (geom_kv) or full Matrix Geometric Mean (geom_qkv)
    sig_k_mat = (kc.T @ kc) / float(n)
    tr_k = float(np.trace(sig_k_mat)) / d
    if tr_k <= eps:
        u_k = np.eye(d, dtype=np.float64)
        l_k = np.ones(d, dtype=np.float64)
        a_k = np.eye(d, dtype=np.float64)
        a_k_inv = np.eye(d, dtype=np.float64)
    elif mode == "geom_kv" or q_ref is None or len(q_ref) == 0:
        sig_k_reg = (1.0 - reg) * sig_k_mat + reg * tr_k * np.eye(d, dtype=np.float64)
        evals_k, u_k = np.linalg.eigh(0.5 * (sig_k_reg + sig_k_reg.T))
        evals_k = np.maximum(evals_k, eps * tr_k)
        raw_lk = evals_k ** 0.25
        gmean_k = np.exp(np.mean(np.log(raw_lk)))
        l_k = np.clip(raw_lk / gmean_k, 1.0 / clip, clip)
        a_k = (u_k * l_k[None, :]) @ u_k.T
        a_k_inv = (u_k * (1.0 / l_k)[None, :]) @ u_k.T
    else:
        qf = np.asarray(q_ref, dtype=np.float64)
        sig_q_mat = (qf.T @ qf) / float(len(qf))
        tr_q = float(np.trace(sig_q_mat)) / d
        sig_k_reg = (1.0 - reg) * sig_k_mat + reg * tr_k * np.eye(d, dtype=np.float64)
        if tr_q <= eps:
            evals_k, u_k = np.linalg.eigh(0.5 * (sig_k_reg + sig_k_reg.T))
            evals_k = np.maximum(evals_k, eps * tr_k)
            raw_lk = evals_k ** 0.25
            gmean_k = np.exp(np.mean(np.log(raw_lk)))
            l_k = np.clip(raw_lk / gmean_k, 1.0 / clip, clip)
            a_k = (u_k * l_k[None, :]) @ u_k.T
            a_k_inv = (u_k * (1.0 / l_k)[None, :]) @ u_k.T
        else:
            sig_q_reg = (1.0 - reg) * sig_q_mat + reg * tr_q * np.eye(d, dtype=np.float64)
            # Normalize traces to 1 for scale-invariant matrix geometric mean
            sk_n = sig_k_reg / tr_k
            sq_n = sig_q_reg / tr_q
            sq_half = _sym_matrix_power(sq_n, 0.5)
            sq_mhalf = _sym_matrix_power(sq_n, -0.5)
            m_mat = sq_half @ sk_n @ sq_half
            m_qtr = _sym_matrix_power(m_mat, 0.25)
            a_raw = sq_mhalf @ m_qtr
            # Bound singular values of A_raw to [1/clip, clip] for guaranteed OOD stability
            u_s, sv_s, vt_s = np.linalg.svd(a_raw, full_matrices=False)
            gmean_s = np.exp(np.mean(np.log(np.maximum(sv_s, eps))))
            sv_clipped = np.clip(sv_s / gmean_s, 1.0 / clip, clip)
            a_k = (u_s * sv_clipped[None, :]) @ vt_s
            a_k_inv = (vt_s.T * (1.0 / sv_clipped)[None, :]) @ u_s.T
            u_k = None
            l_k = None

    return HeadTransformNP(
        mode=mode,
        d=d,
        mu_k=mu_k,
        mu_v=mu_v,
        s_k=None,
        s_v=None,
        a_k=a_k,
        a_k_inv=a_k_inv,
        a_v=a_v,
        a_v_inv=a_v_inv,
        u_k=u_k,
        l_k=l_k,
        u_v=u_v,
        l_v=l_v,
    )
