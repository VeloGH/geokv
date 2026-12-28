"""Chunked low-VRAM GPU transforms, preconditioner fitting, and bit-packed quantization
for GeoKV (matching geokv/reference.py bit-for-bit across all 5 codecs: bm, bp, vq, vq8, vq_2b).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .accounting import measure_torch_tensor_bytes
from .codebooks import load_codebooks
from .config import GeoKVConfig, PrecondMode, ScaleMode
from .reference import BM_K3_DELTA
from .transforms import haar_orthogonal_matrix


@functools.lru_cache(maxsize=16)
def lane4_perm_np(d: int) -> np.ndarray:
    """Permutation grouping dims by (j % 4): [0,4,8,..., 1,5,9,..., 2,6,10,..., 3,7,11,...]."""
    assert d % 4 == 0
    return np.concatenate([np.arange(r, d, 4, dtype=np.int64) for r in range(4)])


def _bf16_u16(val: float) -> int:
    return int(torch.tensor([val], dtype=torch.bfloat16).view(torch.uint16).item())


def canonical_device_key(device: torch.device) -> str:
    """Normalize `cuda` and `cuda:0` to identical cache keys so assets/scratch are never duplicated."""
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else device.index
        return f"cuda:{idx}"
    return str(device)


class SharedGPUAssets:
    """Per-(device, head_dim, seed) cached shared orthogonal matrix and lazy codec tables.

    Only allocates GPU tables actually required by the codecs used, and reports exact
    deduplicated storage bytes via `measure_torch_tensor_bytes()`.
    """

    _cache: dict[tuple[str, int, int], "SharedGPUAssets"] = {}

    def __init__(self, device: torch.device, head_dim: int, seed: int) -> None:
        cb = load_codebooks()
        r_np = haar_orthogonal_matrix(head_dim, seed=seed)
        perm = lane4_perm_np(head_dim)
        inv_perm = np.argsort(perm)

        self.device = device
        self.head_dim = head_dim
        self.seed = seed
        self._cb = cb

        # Single persistent rotation matrix in lane4-permuted order (D*D*2 B = 32 KB for D=128).
        # `r_perm_t_view` is a 0-byte transpose view; canonical R for prefill encode is
        # reconstructed on-the-fly via `self.get_r_canonical_f32()` (0 persistent extra bytes!).
        r_perm_np = np.ascontiguousarray(r_np[perm].astype(np.float32))
        self.r_perm_bf16 = torch.from_numpy(r_perm_np).to(device=device, dtype=torch.bfloat16).contiguous()
        self.r_perm_bf16_t = self.r_perm_bf16.t()  # 0-byte transpose view cached for zero-overhead decode dispatch
        self._inv_perm_np = inv_perm

        # Register-only compile-time BF16 bit constants (0 GPU memory bytes!)
        self.lm1d_3b_tuple = tuple(float(x) for x in cb.lm1d_3b)
        self.lm1d_2b_tuple = tuple(float(x) for x in cb.lm1d_2b)
        self.bp_kc_lo_u32 = _bf16_u16(cb.lm1d_3b[0]) | (_bf16_u16(cb.lm1d_3b[1]) << 16)
        self.bp_kc_hi_u32 = _bf16_u16(cb.lm1d_3b[2]) | (_bf16_u16(cb.lm1d_3b[3]) << 16)
        v_c0 = _bf16_u16(cb.lm1d_2b[0])
        v_c1 = _bf16_u16(cb.lm1d_2b[1])
        self.lm2_c0_u16 = v_c0
        self.lm2_c1_u16 = v_c1
        self.lm2_diff_u16 = (v_c1 - v_c0) & 0xFFFF

        # Lazily populated codec-specific GPU tensors
        self._decode_tables: Dict[str, Dict[str, torch.Tensor]] = {}
        self._encode_tables: Dict[str, Dict[str, torch.Tensor]] = {}

    @property
    def r_bf16(self) -> torch.Tensor:
        """Canonical unpermuted R in BF16 (computed transiently for compatibility/tests)."""
        inv = torch.from_numpy(self._inv_perm_np).to(device=self.device, dtype=torch.long)
        return self.r_perm_bf16[inv].contiguous()

    def get_r_canonical_f32(self) -> torch.Tensor:
        """Canonical unpermuted R in FP32 for chunked prefill encoding (temporary, freed after call)."""
        inv = torch.from_numpy(self._inv_perm_np).to(device=self.device, dtype=torch.long)
        return self.r_perm_bf16[inv].float()

    @staticmethod
    def _pack_u32_pairs(table_m4_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pack [M, 4] bfloat16 -> (u01 [M] uint32, u23 [M] uint32)."""
        u16 = table_m4_bf16.contiguous().view(torch.uint16).to(torch.int64)
        u01 = (u16[:, 0] | (u16[:, 1] << 16)).to(torch.uint32).contiguous()
        u23 = (u16[:, 2] | (u16[:, 3] << 16)).to(torch.uint32).contiguous()
        return u01, u23

    @staticmethod
    def _build_sfvq4_16_full256(cb16_np: np.ndarray, device: torch.device) -> torch.Tensor:
        codes = np.arange(256, dtype=np.uint8)
        shapes = codes & 0x0F
        mags = cb16_np[shapes].copy()
        for r in range(4):
            neg = ((codes >> (4 + r)) & 1) != 0
            mags[neg, r] *= -1.0
        return torch.from_numpy(mags.astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()

    def get_decode_tables(self, codec: str) -> Dict[str, torch.Tensor]:
        """Lazily build and cache ONLY the GPU decode LUT tensors needed by `codec`."""
        if codec in self._decode_tables:
            return self._decode_tables[codec]

        tables: Dict[str, torch.Tensor] = {}
        if codec in ("bm", "bp"):
            # Zero-LUT register-only codecs need ZERO GPU codebook memory!
            pass
        elif codec == "vq":
            cb_k = torch.from_numpy(self._cb.sfvq4_256.astype(np.float32)).to(self.device, torch.bfloat16)
            k01, k23 = self._pack_u32_pairs(cb_k)
            vq16_all = self._build_sfvq4_16_full256(self._cb.sfvq4_16, self.device)
            v01, v23 = self._pack_u32_pairs(vq16_all)
            tables = {"k01": k01, "k23": k23, "v01": v01, "v23": v23}
        elif codec == "vq_2b":
            vq16_all = self._build_sfvq4_16_full256(self._cb.sfvq4_16, self.device)
            v01, v23 = self._pack_u32_pairs(vq16_all)
            tables = {"k01": v01, "k23": v23, "v01": v01, "v23": v23}
        elif codec == "vq8":
            cb_k = torch.from_numpy(self._cb.sfvq4_256.astype(np.float32)).to(self.device, torch.bfloat16)
            k01, k23 = self._pack_u32_pairs(cb_k)
            cb_v8 = torch.from_numpy(self._cb.sfvq8_256.astype(np.float32)).to(self.device, torch.bfloat16)
            v01, v23 = self._pack_u32_pairs(cb_v8[:, 0:4])
            v45, v67 = self._pack_u32_pairs(cb_v8[:, 4:8])
            tables = {"k01": k01, "k23": k23, "v01": v01, "v23": v23, "v45": v45, "v67": v67}
        else:
            raise ValueError(f"Unsupported codec: {codec}")

        self._decode_tables[codec] = tables
        return tables

    def get_encode_tables(self, codec: str) -> Dict[str, torch.Tensor]:
        """Lazily build small FP32 codebook tables used during prefill/flush quantization."""
        if codec in self._encode_tables:
            return self._encode_tables[codec]

        t: Dict[str, torch.Tensor] = {}
        if codec in ("bm", "bp"):
            t["lm1d_2b"] = torch.tensor(self.lm1d_2b_tuple, device=self.device, dtype=torch.float32)
            if codec == "bp":
                t["lm1d_3b"] = torch.tensor(self.lm1d_3b_tuple, device=self.device, dtype=torch.float32)
        elif codec in ("vq", "vq_2b", "vq8"):
            if codec in ("vq", "vq8"):
                cb256 = torch.from_numpy(self._cb.sfvq4_256.astype(np.float32)).to(self.device)
                t["cb256"] = cb256
                t["cb256_h"] = (0.5 * (cb256 ** 2).sum(dim=1)).contiguous()
            if codec in ("vq", "vq_2b"):
                cb16 = torch.from_numpy(self._cb.sfvq4_16.astype(np.float32)).to(self.device)
                t["cb16"] = cb16
                t["cb16_h"] = (0.5 * (cb16 ** 2).sum(dim=1)).contiguous()
            if codec == "vq8":
                cb8 = torch.from_numpy(self._cb.sfvq8_256.astype(np.float32)).to(self.device)
                t["cb8"] = cb8
                t["cb8_h"] = (0.5 * (cb8 ** 2).sum(dim=1)).contiguous()
        else:
            raise ValueError(f"Unsupported codec: {codec}")

        self._encode_tables[codec] = t
        return t

    @classmethod
    def get(cls, device: torch.device, head_dim: int, seed: int) -> "SharedGPUAssets":
        key = (canonical_device_key(device), head_dim, seed)
        if key not in cls._cache:
            cls._cache[key] = cls(device, head_dim, seed)
        return cls._cache[key]

    def runtime_asset_tensors(self, codec: str) -> Dict[str, torch.Tensor]:
        """Return dict of shared GPU tensors for R + active codec decode & encode tables."""
        tensors: Dict[str, torch.Tensor] = {"r_perm_bf16": self.r_perm_bf16}
        for k, v in self.get_decode_tables(codec).items():
            tensors[f"dec_{k}"] = v
        for k, v in self._encode_tables.get(codec, {}).items():
            tensors[f"enc_{k}"] = v
        return tensors

    def runtime_asset_bytes(self, codec: str) -> int:
        """Exact deduplicated GPU storage bytes for shared R + active codec decode & encode tables."""
        return sum(measure_torch_tensor_bytes(self.runtime_asset_tensors(codec)).values())


@dataclass
class LayerTransformTorch:
    """Per-layer GPU transform parameters for [B, H_kv] heads."""

    mode: PrecondMode
    mu_k: Optional[torch.Tensor]    # [B, H_kv, D] bf16 (None if not center_k)
    mu_v: Optional[torch.Tensor]    # [B, H_kv, D] bf16 (None if not center_v)
    s_k: Optional[torch.Tensor]     # [B, H_kv, D] bf16
    s_v: Optional[torch.Tensor]     # [B, H_kv, D] bf16
    # Matrix mode folded with R_perm:
    #   m_k_q_perm   = R_perm @ A_k^T   : [B, H_kv, D, D] bf16  -> q_rot_perm = q @ m_k_q_perm^T
    #   m_v_out_perm = A_v @ R_perm^T   : [B, H_kv, D, D] bf16  -> o_raw = o_rot_perm @ m_v_out_perm^T + mu_v
    m_k_q_perm: Optional[torch.Tensor] = None
    m_v_out_perm: Optional[torch.Tensor] = None
    a_k_inv: Optional[torch.Tensor] = None

    def tensors(self, prefix: str = "") -> Dict[str, Optional[torch.Tensor]]:
        p = f"{prefix}_" if prefix else ""
        return {
            f"{p}mu_k": self.mu_k,
            f"{p}mu_v": self.mu_v,
            f"{p}s_k": self.s_k,
            f"{p}s_v": self.s_v,
            f"{p}m_k_q_perm": self.m_k_q_perm,
            f"{p}m_v_out_perm": self.m_v_out_perm,
            f"{p}a_k_inv": self.a_k_inv,
        }

    def allocated_bytes(self) -> int:
        return sum(measure_torch_tensor_bytes(self.tensors()).values())


def _sym_eigh_pow_torch(mat: torch.Tensor, power: float, clip: float, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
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
    k_ref: torch.Tensor,    # [B, H_kv, N, D] bf16/fp16/fp32
    v_ref: torch.Tensor,    # [B, H_kv, N, D]
    config: GeoKVConfig,
    assets: SharedGPUAssets,
    total_seq_len: int,
    q_ref: Optional[torch.Tensor] = None,
    chunk_tokens: int = 2048,
    token_start_offsets: Optional[torch.Tensor] = None,  # [B] int32: ignore tokens < offset[b] (left-pad!)
) -> Tuple[LayerTransformTorch, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Chunked low-VRAM fit of per-(B, H_kv) centering & preconditioning on GPU.

    Never materializes full-sequence FP32 copies of k_ref or v_ref (bounds peak temp
    VRAM to < ~16 MB even at L=131072 or B=16, L=32768!).
    When `token_start_offsets` is provided (left-padded batch), masked pad tokens are
    excluded from mean/variance/covariance estimation so statistics stay clean.
    """
    b, h_kv, n, d = k_ref.shape
    bh = b * h_kv
    device = k_ref.device
    mode = config.effective_precond_mode(total_seq_len)

    k_flat = k_ref.reshape(bh, n, d)
    v_flat = v_ref.reshape(bh, n, d)
    eff_chunk = max(1, min(chunk_tokens, 65536 // max(bh, 1)))

    if token_start_offsets is not None:
        starts_bh = token_start_offsets.to(device=device, dtype=torch.int64).clamp(0, n).repeat_interleave(h_kv)  # [BH]
        counts_bh = torch.clamp(n - starts_bh, min=1).float().unsqueeze(1)  # [BH, 1]
    else:
        starts_bh = None
        counts_bh = None

    # Pass 1: chunked mean accumulation in FP32
    mu_k = torch.zeros((bh, d), device=device, dtype=torch.float32) if config.center_k else None
    mu_v = torch.zeros((bh, d), device=device, dtype=torch.float32) if config.center_v else None
    if mu_k is not None or mu_v is not None:
        for s in range(0, n, eff_chunk):
            e = min(s + eff_chunk, n)
            if starts_bh is not None:
                pos = torch.arange(s, e, device=device, dtype=torch.int64).unsqueeze(0)  # [1, cn]
                w_m = (pos >= starts_bh.unsqueeze(1)).unsqueeze(-1).float()  # [BH, cn, 1]
                if mu_k is not None:
                    mu_k += (k_flat[:, s:e, :].float() * w_m).sum(dim=1)
                if mu_v is not None:
                    mu_v += (v_flat[:, s:e, :].float() * w_m).sum(dim=1)
            else:
                if mu_k is not None:
                    mu_k += k_flat[:, s:e, :].float().sum(dim=1)
                if mu_v is not None:
                    mu_v += v_flat[:, s:e, :].float().sum(dim=1)
        if counts_bh is not None:
            if mu_k is not None:
                mu_k /= counts_bh
            if mu_v is not None:
                mu_v /= counts_bh
        else:
            inv_n = 1.0 / float(max(n, 1))
            if mu_k is not None:
                mu_k *= inv_n
            if mu_v is not None:
                mu_v *= inv_n

    mu_k_bf16 = mu_k.to(torch.bfloat16).view(b, h_kv, d).contiguous() if mu_k is not None else None
    mu_v_bf16 = mu_v.to(torch.bfloat16).view(b, h_kv, d).contiguous() if mu_v is not None else None

    if mode == "none":
        return (
            LayerTransformTorch(mode="none", mu_k=mu_k_bf16, mu_v=mu_v_bf16, s_k=None, s_v=None),
            None,
            None,
        )

    reg = config.precond_reg
    clip = config.precond_clip
    eps = 1e-8

    if mode in ("diag_kv", "diag_qkv"):
        # Pass 2: chunked variance accumulation in FP32
        var_k = torch.zeros((bh, d), device=device, dtype=torch.float32)
        var_v = torch.zeros((bh, d), device=device, dtype=torch.float32)
        for s in range(0, n, eff_chunk):
            e = min(s + eff_chunk, n)
            kc = k_flat[:, s:e, :].float()
            vc = v_flat[:, s:e, :].float()
            if mu_k is not None:
                kc = kc - mu_k.unsqueeze(1)
            if mu_v is not None:
                vc = vc - mu_v.unsqueeze(1)
            if starts_bh is not None:
                pos = torch.arange(s, e, device=device, dtype=torch.int64).unsqueeze(0)
                w_m = (pos >= starts_bh.unsqueeze(1)).unsqueeze(-1).float()
                kc = kc * w_m
                vc = vc * w_m
            var_k += (kc * kc).sum(dim=1)
            var_v += (vc * vc).sum(dim=1)
        if counts_bh is not None:
            var_k /= counts_bh
            var_v /= counts_bh
        else:
            inv_n = 1.0 / float(max(n, 1))
            var_k *= inv_n
            var_v *= inv_n

        mean_vk = var_k.mean(dim=-1, keepdim=True)
        var_k_reg = (1.0 - reg) * var_k + reg * mean_vk
        sig_k = torch.sqrt(torch.clamp(var_k_reg, min=eps))
        if mode == "diag_qkv" and q_ref is not None and q_ref.numel() > 0:
            qf_flat = q_ref.reshape(bh, -1, d)
            nq = qf_flat.shape[1]
            var_q = torch.zeros((bh, d), device=device, dtype=torch.float32)
            for s in range(0, nq, eff_chunk):
                e = min(s + eff_chunk, nq)
                qc = qf_flat[:, s:e, :].float()
                var_q += (qc * qc).sum(dim=1)
            var_q /= float(max(nq, 1))
            mean_vq = var_q.mean(dim=-1, keepdim=True)
            var_q_reg = (1.0 - reg) * var_q + reg * mean_vq
            tau_q = torch.sqrt(torch.clamp(var_q_reg, min=eps))
            raw_sk = torch.where(mean_vq > eps, torch.sqrt(sig_k / tau_q), torch.sqrt(sig_k))
        else:
            raw_sk = torch.sqrt(sig_k)
        gmean_k = torch.exp(torch.mean(torch.log(torch.clamp(raw_sk, min=eps)), dim=-1, keepdim=True))
        s_k = torch.where(mean_vk > eps, torch.clamp(raw_sk / gmean_k, 1.0 / clip, clip), torch.ones_like(raw_sk))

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

    # Full-covariance matrix preconditioner (geom_kv / geom_qkv): chunked covariance accumulation!
    eye = torch.eye(d, device=device, dtype=torch.float32).unsqueeze(0)
    r_f32 = assets.get_r_canonical_f32()
    r_perm_f32 = assets.r_perm_bf16.float()

    sig_k = torch.zeros((bh, d, d), device=device, dtype=torch.float32)
    sig_v = torch.zeros((bh, d, d), device=device, dtype=torch.float32)
    for s in range(0, n, eff_chunk):
        e = min(s + eff_chunk, n)
        kc = k_flat[:, s:e, :].float()
        vc = v_flat[:, s:e, :].float()
        if mu_k is not None:
            kc = kc - mu_k.unsqueeze(1)
        if mu_v is not None:
            vc = vc - mu_v.unsqueeze(1)
        if starts_bh is not None:
            pos = torch.arange(s, e, device=device, dtype=torch.int64).unsqueeze(0)
            w_m = (pos >= starts_bh.unsqueeze(1)).unsqueeze(-1).float()
            kc = kc * w_m
            vc = vc * w_m
        sig_k += torch.bmm(kc.transpose(1, 2), kc)
        sig_v += torch.bmm(vc.transpose(1, 2), vc)
    if counts_bh is not None:
        sig_k /= counts_bh.unsqueeze(-1)
        sig_v /= counts_bh.unsqueeze(-1)
    else:
        inv_n = 1.0 / float(max(n, 1))
        sig_k *= inv_n
        sig_v *= inv_n

    tr_v = (sig_v.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
    sig_v_reg = (1.0 - reg) * sig_v + reg * tr_v * eye
    a_v, a_v_inv = _sym_eigh_pow_torch(sig_v_reg, 0.25, clip)
    deg_v = tr_v.squeeze(-1).squeeze(-1) <= eps
    if deg_v.any():
        a_v[deg_v] = eye[0]
        a_v_inv[deg_v] = eye[0]

    tr_k = (sig_k.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
    sig_k_reg = (1.0 - reg) * sig_k + reg * tr_k * eye

    if mode == "geom_kv" or q_ref is None or q_ref.numel() == 0:
        a_k, a_k_inv = _sym_eigh_pow_torch(sig_k_reg, 0.25, clip)
        deg_k = tr_k.squeeze(-1).squeeze(-1) <= eps
        if deg_k.any():
            a_k[deg_k] = eye[0]
            a_k_inv[deg_k] = eye[0]
        store_ak_inv = None
    else:
        qf_flat = q_ref.reshape(bh, -1, d)
        nq = qf_flat.shape[1]
        sig_q = torch.zeros((bh, d, d), device=device, dtype=torch.float32)
        for s in range(0, nq, eff_chunk):
            e = min(s + eff_chunk, nq)
            qc = qf_flat[:, s:e, :].float()
            sig_q += torch.bmm(qc.transpose(1, 2), qc)
        sig_q /= float(max(nq, 1))
        tr_q = (sig_q.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(d)).view(bh, 1, 1)
        sig_q_reg = (1.0 - reg) * sig_q + reg * tr_q * eye
        sk_n = sig_k_reg / torch.clamp(tr_k, min=eps)
        sq_n = sig_q_reg / torch.clamp(tr_q, min=eps)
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

    m_k_q_perm = torch.matmul(r_perm_f32.unsqueeze(0), a_k.transpose(-1, -2))
    m_v_out_perm = torch.matmul(a_v, r_perm_f32.t().unsqueeze(0))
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

_PACK_SHIFTS_1B: Dict[str, torch.Tensor] = {}
_PACK_SHIFTS_2B: Dict[str, torch.Tensor] = {}


def _pack_bits_1bit_torch(bits_bool: torch.Tensor) -> torch.Tensor:
    """Pack boolean/binary {0,1} tensor along last dim: (..., D) -> (..., D // 8) uint8."""
    d = bits_bool.shape[-1]
    b = bits_bool.to(torch.uint8).reshape(*bits_bool.shape[:-1], d // 8, 8)
    key = canonical_device_key(bits_bool.device)
    shifts = _PACK_SHIFTS_1B.get(key)
    if shifts is None:
        shifts = torch.arange(8, device=bits_bool.device, dtype=torch.uint8)
        _PACK_SHIFTS_1B[key] = shifts
    return (b << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _pack_signs_1bit_torch(x: torch.Tensor) -> torch.Tensor:
    return _pack_bits_1bit_torch(x < 0.0)


def _pack_2bit_torch(idx: torch.Tensor) -> torch.Tensor:
    d = idx.shape[-1]
    grp = idx.to(torch.uint8).reshape(*idx.shape[:-1], d // 4, 4)
    key = canonical_device_key(idx.device)
    shifts = _PACK_SHIFTS_2B.get(key)
    if shifts is None:
        shifts = torch.tensor([0, 2, 4, 6], device=idx.device, dtype=torch.uint8)
        _PACK_SHIFTS_2B[key] = shifts
    return (grp << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _compute_scale_torch(x_rot: torch.Tensor, u_hat: torch.Tensor, mode: ScaleMode) -> torch.Tensor:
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
    """Encode rotated keys [BH, N, D] -> (k_a, k_b_or_None, k_scale fp16)."""
    bh, n, d = k_rot.shape
    device = k_rot.device
    d4, d8 = d // 4, d // 8
    sqrt_d = float(d) ** 0.5

    k_a = torch.empty((bh, n, d4), device=device, dtype=torch.uint8)
    k_b = None if codec == "vq_2b" else torch.empty((bh, n, d8), device=device, dtype=torch.uint8)
    k_scale = torch.empty((bh, n), device=device, dtype=torch.float16)

    eff_chunk = max(1, min(chunk_tokens, 65536 // max(bh * d4, 1)))

    if codec == "bm":
        for s in range(0, n, chunk_tokens):
            e = min(s + chunk_tokens, n)
            x = k_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            q_int = torch.clamp(torch.floor(u / BM_K3_DELTA) + 4.0, 0.0, 7.0).to(torch.uint8)
            k_a[:, s:e, :] = _pack_2bit_torch(q_int & 3)
            k_b[:, s:e, :] = _pack_bits_1bit_torch((q_int >> 2) & 1)  # type: ignore[index]
            u_hat = q_int.float() - 3.5
            k_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return k_a, k_b, k_scale

    enc = assets.get_encode_tables(codec)

    if codec in ("vq", "vq8"):
        cb_f = enc["cb256"]
        cb_t = cb_f.t().contiguous()
        cb_h = enc["cb256_h"]
        for s in range(0, n, eff_chunk):
            e = min(s + eff_chunk, n)
            x = k_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs().reshape(-1, 4)
            idx = (torch.matmul(a, cb_t) - cb_h.unsqueeze(0)).argmax(dim=-1).to(torch.uint8).reshape(bh, e - s, d4)
            k_a[:, s:e, :] = idx
            k_b[:, s:e, :] = _pack_signs_1bit_torch(u)  # type: ignore[index]
            mags = cb_f[idx.long()].reshape(bh, e - s, d)
            u_hat = torch.where(u < 0.0, -mags, mags)
            k_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return k_a, k_b, k_scale

    if codec == "bp":
        c3 = enc["lm1d_3b"]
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
        cb_f = enc["cb16"]
        cb_t = cb_f.t().contiguous()
        cb_h = enc["cb16_h"]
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
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Encode rotated values [BH, N, D] -> (v_a, v_b_or_None, v_scale fp16)."""
    bh, n, d = v_rot.shape
    device = v_rot.device
    d4, d8 = d // 4, d // 8
    sqrt_d = float(d) ** 0.5
    enc = assets.get_encode_tables(codec)

    v_scale = torch.empty((bh, n), device=device, dtype=torch.float16)

    if codec in ("bm", "bp"):
        v_a = torch.empty((bh, n, d4), device=device, dtype=torch.uint8)
        c2 = enc["lm1d_2b"]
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
        return v_a, None, v_scale

    if codec in ("vq", "vq_2b"):
        v_a = torch.empty((bh, n, d4), device=device, dtype=torch.uint8)
        cb_f = enc["cb16"]
        cb_t = cb_f.t().contiguous()
        cb_h = enc["cb16_h"]
        eff_chunk = max(1, min(chunk_tokens, 262144 // max(bh * d4, 1)))
        for s in range(0, n, eff_chunk):
            e = min(s + eff_chunk, n)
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
        return v_a, None, v_scale

    if codec == "vq8":
        v_a = torch.empty((bh, n, d8), device=device, dtype=torch.uint8)
        v_b = torch.empty((bh, n, d8), device=device, dtype=torch.uint8)
        cb_f = enc["cb8"]
        cb_t = cb_f.t().contiguous()
        cb_h = enc["cb8_h"]
        eff_chunk = max(1, min(chunk_tokens, 65536 // max(bh * d8, 1)))
        for s in range(0, n, eff_chunk):
            e = min(s + eff_chunk, n)
            x = v_rot[:, s:e, :].float()
            norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            u = torch.where(norms > 1e-12, (x / torch.clamp(norms, min=1e-12)) * sqrt_d, torch.zeros_like(x))
            a = u.abs().reshape(-1, 8)
            idx = (torch.matmul(a, cb_t) - cb_h.unsqueeze(0)).argmax(dim=-1).to(torch.uint8).reshape(bh, e - s, d8)
            v_a[:, s:e, :] = idx
            v_b[:, s:e, :] = _pack_signs_1bit_torch(u)
            mags = cb_f[idx.long()].reshape(bh, e - s, d)
            u_hat = torch.where(u < 0.0, -mags, mags)
            v_scale[:, s:e] = _compute_scale_torch(x, u_hat, scale_mode)
        return v_a, v_b, v_scale

    raise ValueError(f"Unsupported codec for GPU V kernel: {codec}")
