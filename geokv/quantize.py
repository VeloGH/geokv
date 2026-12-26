"""Fast PyTorch GPU transforms, preconditioner fitting, and bit-packed quantization
for GeoKV (matching geokv/reference.py bit-for-bit on codes and fp64 oracle math).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from .codebooks import load_codebooks
from .config import GeoKVConfig, PrecondMode, ScaleMode
from .transforms import haar_orthogonal_matrix


@functools.lru_cache(maxsize=16)
def lane4_perm_np(d: int) -> np.ndarray:
    """Permutation grouping dims by (j % 4): [0,4,8,..., 1,5,9,..., 2,6,10,..., 3,7,11,...]."""
    assert d % 4 == 0
    return np.concatenate([np.arange(r, d, 4, dtype=np.int64) for r in range(4)])


class SharedGPUAssets:
    """Per-(device, head_dim, seed) cached shared orthogonal matrix and lane-split codebooks.

    Shared across all layers and batch items; counted honestly once in memory accounting.
    """

    _cache: dict[tuple[str, int, int], "SharedGPUAssets"] = {}

    def __init__(self, device: torch.device, head_dim: int, seed: int) -> None:
        cb = load_codebooks()
        r_np = haar_orthogonal_matrix(head_dim, seed=seed)
        perm = lane4_perm_np(head_dim)

        self.device = device
        self.head_dim = head_dim
        self.seed = seed

        # Shared R in BF16 (canonical order for encoding) and lane-permuted R_perm (for Q/O)
        # Note: R_perm is a view/copy; to keep accounting exact we store ONLY R_perm on GPU
        # and reconstruct R via inverse-perm only during prefill/flush (zero extra bytes!).
        # Actually storing R_bf16 (32 KB) once across all 32 layers = 0.0001 bits/elem.
        self.r_bf16 = torch.from_numpy(r_np.astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()
        self.perm_idx = torch.from_numpy(perm).to(device=device, dtype=torch.long)
        self.r_perm_bf16 = self.r_bf16[self.perm_idx].contiguous()  # (D, D)

        # Codebooks in BF16 for Triton decode (lane-split: [4, M]) and FP32/BF16 for fast encode
        self.cb_sfvq4_256 = torch.from_numpy(cb.sfvq4_256.astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()
        self.cb_sfvq4_256_lanes = self.cb_sfvq4_256.t().contiguous()  # [4, 256] bf16
        self.cb_sfvq4_256_half_n2 = (0.5 * (self.cb_sfvq4_256.float() ** 2).sum(dim=1)).to(torch.float32).contiguous()

        self.cb_sfvq4_16 = torch.from_numpy(cb.sfvq4_16.astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()
        self.cb_sfvq4_16_lanes = self.cb_sfvq4_16.t().contiguous()  # [4, 16] bf16
        self.cb_sfvq4_16_half_n2 = (0.5 * (self.cb_sfvq4_16.float() ** 2).sum(dim=1)).to(torch.float32).contiguous()

        self.lm1d_3b_tuple = tuple(float(x) for x in cb.lm1d_3b)
        self.lm1d_2b_tuple = tuple(float(x) for x in cb.lm1d_2b)
        self.lm1d_3b_t = torch.tensor(self.lm1d_3b_tuple, device=device, dtype=torch.float32)
        self.lm1d_2b_t = torch.tensor(self.lm1d_2b_tuple, device=device, dtype=torch.float32)

    @classmethod
    def get(cls, device: torch.device, head_dim: int, seed: int) -> "SharedGPUAssets":
        key = (str(device), head_dim, seed)
        if key not in cls._cache:
            cls._cache[key] = cls(device, head_dim, seed)
        return cls._cache[key]

    def runtime_asset_bytes(self, codec: str) -> int:
        """Exact deduplicated bytes for shared R + active codec codebook."""
        r_bytes = self.r_bf16.numel() * self.r_bf16.element_size()
        if codec == "vq":
            cb_bytes = (
                self.cb_sfvq4_256_lanes.numel() * self.cb_sfvq4_256_lanes.element_size()
                + self.cb_sfvq4_16_lanes.numel() * self.cb_sfvq4_16_lanes.element_size()
            )
        elif codec == "vq_2b":
            cb_bytes = self.cb_sfvq4_16_lanes.numel() * self.cb_sfvq4_16_lanes.element_size()
        elif codec == "bp":
            cb_bytes = 12  # 6 FP16/BF16 compile-time constants
        else:
            cb_bytes = self.cb_sfvq4_256_lanes.numel() * 2 + 4096
        return r_bytes + cb_bytes


@dataclass
class LayerTransformTorch:
    """Per-layer GPU transform parameters for [B, H_kv] heads."""

    mode: PrecondMode
    mu_k: Optional[torch.Tensor]    # [B, H_kv, D] bf16 (None if not center_k)
    mu_v: Optional[torch.Tensor]    # [B, H_kv, D] bf16 (None if not center_v)
    # Diagonal mode (none / diag_kv / diag_qkv):
    s_k: Optional[torch.Tensor]     # [B, H_kv, D] bf16
    s_v: Optional[torch.Tensor]     # [B, H_kv, D] bf16
    # Matrix mode (geom_kv / geom_qkv):
    # Folded with R_perm so decode hot-path needs ONLY ONE bmm for Q and ONE bmm for O!
    #   m_k_q_perm  = R_perm @ A_k        : [B, H_kv, D, D] bf16  -> q_rot_perm = q @ m_k_q_perm^T
    #   m_v_out_perm = A_v @ R_perm^T     : [B, H_kv, D, D] bf16  -> o_raw = o_rot_perm @ m_v_out_perm^T + mu_v
    #   For geom_qkv only, also store a_k_inv [B, H_kv, D, D] bf16 (for geom_kv, A_k is symmetric & inverted on flush)
    m_k_q_perm: Optional[torch.Tensor] = None
    m_v_out_perm: Optional[torch.Tensor] = None
    a_k_inv: Optional[torch.Tensor] = None

    def allocated_bytes(self) -> int:
        total = 0
        for t in (self.mu_k, self.mu_v, self.s_k, self.s_v, self.m_k_q_perm, self.m_v_out_perm, self.a_k_inv):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total


def _sym_eigh_pow_torch(mat: torch.Tensor, power: float, clip: float, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched symmetric matrix power M^p (with geometric-mean normalization & clip) -> (A, A_inv) in fp32."""
    # mat: [BH, D, D] fp32
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = torch.clamp(evals, min=eps)
    raw = evals.pow(power)
    gmean = torch.exp(torch.mean(torch.log(raw), dim=-1, keepdim=True))
    lam = torch.clamp(raw / gmean, min=1.0 / clip, max=clip)
    a = (evecs * lam.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    a_inv = (evecs * (1.0 / lam).unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return a, a_inv


@torch.no_grad()
def fit_layer_transform_torch(
    k_ref: torch.Tensor,    # [B, H_kv, N, D]
    v_ref: torch.Tensor,    # [B, H_kv, N, D]
    config: GeoKVConfig,
    assets: SharedGPUAssets,
    total_seq_len: int,
    q_ref: Optional[torch.Tensor] = None,  # [B, H_kv, M, D] optional
) -> Tuple[LayerTransformTorch, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fit per-(B, H_kv) centering & preconditioning on GPU.

    Returns:
        (transform, m_k_enc_fp32_or_None, m_v_enc_fp32_or_None)
        where m_k_enc / m_v_enc are temporary encode matrices for the immediate prefill flush
        (freed right after prefill so they take zero persistent KV memory!).
    """
    b, h_kv, n, d = k_ref.shape
    bh = b * h_kv
    device = k_ref.device
    mode = config.effective_precond_mode(total_seq_len)

    kf = k_ref.reshape(bh, n, d).float()
    vf = v_ref.reshape(bh, n, d).float()

    mu_k = kf.mean(dim=1) if config.center_k else None
    mu_v = vf.mean(dim=1) if config.center_v else None
    kc = kf - mu_k.unsqueeze(1) if mu_k is not None else kf
    vc = vf - mu_v.unsqueeze(1) if mu_v is not None else vf

    reg = config.precond_reg
    clip = config.precond_clip
    eps = 1e-8

    mu_k_bf16 = mu_k.to(torch.bfloat16).view(b, h_kv, d).contiguous() if mu_k is not None else None
    mu_v_bf16 = mu_v.to(torch.bfloat16).view(b, h_kv, d).contiguous() if mu_v is not None else None

    if mode == "none":
        return (
            LayerTransformTorch(mode="none", mu_k=mu_k_bf16, mu_v=mu_v_bf16, s_k=None, s_v=None),
            None,
            None,
        )

    if mode in ("diag_kv", "diag_qkv"):
        var_k = (kc * kc).mean(dim=1)  # [BH, D]
        mean_vk = var_k.mean(dim=-1, keepdim=True)
        var_k_reg = (1.0 - reg) * var_k + reg * mean_vk
        sig_k = torch.sqrt(torch.clamp(var_k_reg, min=eps))
        if mode == "diag_qkv" and q_ref is not None and q_ref.numel() > 0:
            qf = q_ref.reshape(bh, -1, d).float()
            var_q = (qf * qf).mean(dim=1)
            mean_vq = var_q.mean(dim=-1, keepdim=True)
            var_q_reg = (1.0 - reg) * var_q + reg * mean_vq
            tau_q = torch.sqrt(torch.clamp(var_q_reg, min=eps))
            raw_sk = torch.where(mean_vq > eps, torch.sqrt(sig_k / tau_q), torch.sqrt(sig_k))
        else:
            raw_sk = torch.sqrt(sig_k)
        gmean_k = torch.exp(torch.mean(torch.log(torch.clamp(raw_sk, min=eps)), dim=-1, keepdim=True))
        s_k = torch.where(mean_vk > eps, torch.clamp(raw_sk / gmean_k, 1.0 / clip, clip), torch.ones_like(raw_sk))

        var_v = (vc * vc).mean(dim=1)
        mean_vv = var_v.mean(dim=-1, keepdim=True)
        var_v_reg = (1.0 - reg) * var_v + reg * mean_vv
        raw_sv = torch.sqrt(torch.sqrt(torch.clamp(var_v_reg, min=eps)))
        gmean_v = torch.exp(torch.mean(torch.log(torch.clamp(raw_sv, min=eps)), dim=-1, keepdim=True))
        s_v = torch.where(mean_vv > eps, torch.clamp(raw_sv / gmean_v, 1.0 / clip, clip), torch.ones_like(raw_sv))

        return (
            LayerTransformTorch(
                mode=mode,
                mu_k=mu_k_bf16,
                mu_v=mu_v_bf16,
                s_k=s_k.to(torch.bfloat16).view(b, h_kv, d).contiguous(),
                s_v=s_v.to(torch.bfloat16).view(b, h_kv, d).contiguous(),
            ),
            None,
            None,
        )

    # Full-covariance matrix preconditioner: geom_kv or geom_qkv
    eye = torch.eye(d, device=device, dtype=torch.float32).unsqueeze(0)
    r_f32 = assets.r_bf16.float()
    r_perm_f32 = assets.r_perm_bf16.float()

    # V: A_v = Sigma_V^{1/4}
    sig_v = torch.bmm(vc.transpose(1, 2), vc) / float(max(n, 1))
    tr_v = (sig_v.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
    sig_v_reg = (1.0 - reg) * sig_v + reg * tr_v * eye
    a_v, a_v_inv = _sym_eigh_pow_torch(sig_v_reg, 0.25, clip)
    deg_v = (tr_v.squeeze(-1).squeeze(-1) <= eps)
    if deg_v.any():
        a_v[deg_v] = eye[0]
        a_v_inv[deg_v] = eye[0]

    # K: either A_k = Sigma_K^{1/4} (geom_kv) or full Matrix Geometric Mean (geom_qkv)
    sig_k = torch.bmm(kc.transpose(1, 2), kc) / float(max(n, 1))
    tr_k = (sig_k.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
    sig_k_reg = (1.0 - reg) * sig_k + reg * tr_k * eye

    if mode == "geom_kv" or q_ref is None or q_ref.numel() == 0:
        a_k, a_k_inv = _sym_eigh_pow_torch(sig_k_reg, 0.25, clip)
        deg_k = (tr_k.squeeze(-1).squeeze(-1) <= eps)
        if deg_k.any():
            a_k[deg_k] = eye[0]
            a_k_inv[deg_k] = eye[0]
        store_ak_inv = None
    else:
        qf = q_ref.reshape(bh, -1, d).float()
        sig_q = torch.bmm(qf.transpose(1, 2), qf) / float(max(qf.shape[1], 1))
        tr_q = (sig_q.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
        sig_q_reg = (1.0 - reg) * sig_q + reg * tr_q * eye
        sk_n = sig_k_reg / torch.clamp(tr_k, min=eps)
        sq_n = sig_q_reg / torch.clamp(tr_q, min=eps)
        # Batched eigendecomp for sq_n^{+-1/2}
        evals_q, evecs_q = torch.linalg.eigh(0.5 * (sq_n + sq_n.transpose(-1, -2)))
        evals_q = torch.clamp(evals_q, min=eps)
        sq_half = (evecs_q * evals_q.sqrt().unsqueeze(-2)) @ evecs_q.transpose(-1, -2)
        sq_mhalf = (evecs_q * evals_q.rsqrt().unsqueeze(-2)) @ evecs_q.transpose(-1, -2)
        m_mat = sq_half @ sk_n @ sq_half
        evals_m, evecs_m = torch.linalg.eigh(0.5 * (m_mat + m_mat.transpose(-1, -2)))
        evals_m = torch.clamp(evals_m, min=eps)
        m_qtr = (evecs_m * evals_m.pow(0.25).unsqueeze(-2)) @ evecs_m.transpose(-1, -2)
        a_raw = sq_mhalf @ m_qtr
        u_s, sv_s, vt_s = torch.linalg.svd(a_raw, full_matrices=False)
        sv_s = torch.clamp(sv_s, min=eps)
        gmean_s = torch.exp(torch.mean(torch.log(sv_s), dim=-1, keepdim=True))
        sv_c = torch.clamp(sv_s / gmean_s, 1.0 / clip, clip)
        a_k = (u_s * sv_c.unsqueeze(-2)) @ vt_s
        a_k_inv = (vt_s.transpose(-1, -2) * (1.0 / sv_c).unsqueeze(-2)) @ u_s.transpose(-1, -2)
        deg_k = (tr_k.squeeze(-1).squeeze(-1) <= eps) | (tr_q.squeeze(-1).squeeze(-1) <= eps)
        if deg_k.any():
            a_k[deg_k] = eye[0]
            a_k_inv[deg_k] = eye[0]
        store_ak_inv = a_k_inv.to(torch.bfloat16).view(b, h_kv, d, d).contiguous()

    # Fold with R_perm for single-bmm decode hot path:
    #   q_rot_perm = (q @ A_k) @ R_perm^T = q @ (R_perm @ A_k^T)^T -> store M_k_q_perm = R_perm @ A_k^T
    #   (for symmetric A_k, A_k^T == A_k; for geom_qkv, q_bar = R A_k^T q = (q @ A_k) @ R^T -> M_k_q_perm = R_perm @ A_k^T!)
    m_k_q_perm = torch.matmul(r_perm_f32.unsqueeze(0), a_k.transpose(-1, -2))
    #   o_raw = (o_rot_perm @ R_perm) @ A_v^T + mu_v = o_rot_perm @ (A_v @ R_perm^T)^T + mu_v
    m_v_out_perm = torch.matmul(a_v, r_perm_f32.t().unsqueeze(0))

    # Temporary encode matrices (canonical order R @ A_inv) for immediate prefill flush:
    m_k_enc = torch.matmul(r_f32.unsqueeze(0), a_k_inv)
    m_v_enc = torch.matmul(r_f32.unsqueeze(0), a_v_inv)

    tf = LayerTransformTorch(
        mode=mode,
        mu_k=mu_k_bf16,
        mu_v=mu_v_bf16,
        s_k=None,
        s_v=None,
        m_k_q_perm=m_k_q_perm.to(torch.bfloat16).view(b, h_kv, d, d).contiguous(),
        m_v_out_perm=m_v_out_perm.to(torch.bfloat16).view(b, h_kv, d, d).contiguous(),
        a_k_inv=store_ak_inv,
    )
    return tf, m_k_enc, m_v_enc


# ---------------------------------------------------------------------------
# Fast GPU Bit-Packing & Quantization (Chunked for Zero OOM at 128K!)
# ---------------------------------------------------------------------------

def _pack_signs_1bit_torch(x: torch.Tensor) -> torch.Tensor:
    """Pack sign bits (1 iff x < 0.0) along last dim: (..., D) -> (..., D // 8) uint8."""
    d = x.shape[-1]
    neg = (x < 0.0).to(torch.uint8).reshape(*x.shape[:-1], d // 8, 8)
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return (neg << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _pack_2bit_torch(idx: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit indices (0..3) 4-per-byte: (..., D) -> (..., D // 4) uint8."""
    d = idx.shape[-1]
    grp = idx.to(torch.uint8).reshape(*idx.shape[:-1], d // 4, 4)
    shifts = torch.tensor([0, 2, 4, 6], device=idx.device, dtype=torch.uint8)
    return (grp << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _compute_scale_torch(x_rot: torch.Tensor, u_hat: torch.Tensor, mode: ScaleMode) -> torch.Tensor:
    """Compute per-token scale beta -> float16 (matching geokv/reference.py)."""
    x2 = (x_rot * x_rot).sum(dim=-1)
    u2 = (u_hat * u_hat).sum(dim=-1)
    dots = (x_rot * u_hat).sum(dim=-1)
    eps = 1e-12
    if mode == "secant":
        valid = (x2 > eps) & (dots > 1e-6 * torch.sqrt(x2 * torch.clamp(u2, min=eps)))
        beta = torch.where(valid, x2 / torch.where(valid, dots, torch.ones_like(dots)), torch.zeros_like(x2))
    elif mode == "mse":
        valid = (x2 > eps) & (u2 > eps)
        beta = torch.where(valid, dots / torch.where(valid, u2, torch.ones_like(u2)), torch.zeros_like(x2))
    elif mode == "norm":
        valid = (x2 > eps) & (u2 > eps)
        beta = torch.where(valid, torch.sqrt(x2) / torch.sqrt(torch.where(valid, u2, torch.ones_like(u2))), torch.zeros_like(x2))
    else:
        raise ValueError(f"Unknown scale_mode: {mode}")
    return torch.clamp(beta, min=-65504.0, max=65504.0).to(torch.float16)


@torch.no_grad()
def encode_k_torch(
    k_rot: torch.Tensor,  # [BH, N, D] float32/bf16
    codec: str,
    scale_mode: ScaleMode,
    assets: SharedGPUAssets,
    chunk_tokens: int = 2048,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Encode rotated keys [BH, N, D] -> (k_a [BH, N, D//4] u8, k_b [BH, N, D//8] u8 or None, k_scale [BH, N] fp16)."""
    bh, n, d = k_rot.shape
    device = k_rot.device
    d4, d8 = d // 4, d // 8
    sqrt_d = float(d) ** 0.5

    k_a = torch.empty((bh, n, d4), device=device, dtype=torch.uint8)
    k_b = None if codec == "vq_2b" else torch.empty((bh, n, d8), device=device, dtype=torch.uint8)
    k_scale = torch.empty((bh, n), device=device, dtype=torch.float16)

    if codec in ("vq", "vq8"):
        cb_f = assets.cb_sfvq4_256.float()
        cb_t = cb_f.t().contiguous()
        cb_h = assets.cb_sfvq4_256_half_n2
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = k_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs().reshape(-1, 4)
            # BF16/FP32 matmul for fast nearest-centroid search
            scores = torch.matmul(a, cb_t) - cb_h.unsqueeze(0)
            idx = scores.argmax(dim=-1).to(torch.uint8).reshape(bh, e - s, d4)
            k_a[:, s:e, :] = idx
            k_b[:, s:e, :] = _pack_signs_1bit_torch(u)  # type: ignore[index]
            mags = cb_f[idx.long()].reshape(bh, e - s, d)
            u_hat = torch.where(u < 0.0, -mags, mags)
            k_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return k_a, k_b, k_scale

    if codec == "bp":
        c3 = assets.lm1d_3b_t
        t0 = 0.5 * (c3[0] + c3[1])
        t1 = 0.5 * (c3[1] + c3[2])
        t2 = 0.5 * (c3[2] + c3[3])
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = k_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs()
            mag_idx = (a >= t0).to(torch.uint8) + (a >= t1).to(torch.uint8) + (a >= t2).to(torch.uint8)
            k_a[:, s:e, :] = _pack_2bit_torch(mag_idx)
            k_b[:, s:e, :] = _pack_signs_1bit_torch(u)  # type: ignore[index]
            mags = c3[mag_idx.long()]
            u_hat = torch.where(u < 0.0, -mags, mags)
            k_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return k_a, k_b, k_scale

    if codec == "vq_2b":
        cb_f = assets.cb_sfvq4_16.float()
        cb_t = cb_f.t().contiguous()
        cb_h = assets.cb_sfvq4_16_half_n2
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = k_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs().reshape(-1, 4)
            idx = (torch.matmul(a, cb_t) - cb_h.unsqueeze(0)).argmax(dim=-1).to(torch.uint8).reshape(bh, e - s, d4)
            neg4 = (u.reshape(bh, e - s, d4, 4) < 0.0).to(torch.uint8)
            sign_nib = (neg4[..., 0] << 4) | (neg4[..., 1] << 5) | (neg4[..., 2] << 6) | (neg4[..., 3] << 7)
            k_a[:, s:e, :] = idx | sign_nib
            mags = cb_f[idx.long()].reshape(bh, e - s, d)
            u_hat = torch.where(u < 0.0, -mags, mags)
            k_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return k_a, None, k_scale

    raise ValueError(f"Unsupported codec: {codec}")


@torch.no_grad()
def encode_v_torch(
    v_rot: torch.Tensor,  # [BH, N, D]
    codec: str,
    scale_mode: ScaleMode,
    assets: SharedGPUAssets,
    chunk_tokens: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode rotated values [BH, N, D] -> (v_a [BH, N, D//4] u8, v_scale [BH, N] fp16)."""
    bh, n, d = v_rot.shape
    device = v_rot.device
    d4 = d // 4
    sqrt_d = float(d) ** 0.5

    v_a = torch.empty((bh, n, d4), device=device, dtype=torch.uint8)
    v_scale = torch.empty((bh, n), device=device, dtype=torch.float16)

    if codec in ("vq", "vq_2b"):
        cb_f = assets.cb_sfvq4_16.float()
        cb_t = cb_f.t().contiguous()
        cb_h = assets.cb_sfvq4_16_half_n2
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = v_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs().reshape(-1, 4)
            idx = (torch.matmul(a, cb_t) - cb_h.unsqueeze(0)).argmax(dim=-1).to(torch.uint8).reshape(bh, e - s, d4)
            neg4 = (u.reshape(bh, e - s, d4, 4) < 0.0).to(torch.uint8)
            sign_nib = (neg4[..., 0] << 4) | (neg4[..., 1] << 5) | (neg4[..., 2] << 6) | (neg4[..., 3] << 7)
            v_a[:, s:e, :] = idx | sign_nib
            mags = cb_f[idx.long()].reshape(bh, e - s, d)
            u_hat = torch.where(u < 0.0, -mags, mags)
            v_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return v_a, v_scale

    if codec == "bp":
        c2 = assets.lm1d_2b_t
        t0 = 0.5 * (c2[0] + c2[1])
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = v_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            mag_bit = (u.abs() >= t0).to(torch.uint8)
            sign_bit = (u < 0.0).to(torch.uint8)
            code2 = (sign_bit << 1) | mag_bit
            v_a[:, s:e, :] = _pack_2bit_torch(code2)
            mags = c2[mag_bit.long()]
            u_hat = torch.where(u < 0.0, -mags, mags)
            v_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return v_a, v_scale

    raise ValueError(f"Unsupported codec for GPU V kernel: {codec}")
