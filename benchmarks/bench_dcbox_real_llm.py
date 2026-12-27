"""Empirical Proof Benchmark: DC-Box Indexing Spaces on REAL Pretrained LLM Tensors.

Extracts real post-RoPE (Q, K, V) tensors at long context (16K-32K) from both:
  1. High-DC QKV-bias model (Qwen2.5-3B-Instruct / Qwen2.5-1.5B-Instruct)
  2. Non-bias Llama-3 model (unsloth/Llama-3.2-3B-Instruct, D=128, H_kv=8, 128K native RoPE)

Head-to-head comparison of DC-Box indexing spaces, bit-widths, block sizes,
Dual-Channel (UB vs UB U Midpoint), early-mu_K vs oracle-mu_K, and GQA group aggregation:
  - raw_uncentered_i8       (260 B/blk, HKV baseline)
  - centered_raw_i8         (260 B/blk, k - mu_K)
  - centered_raw_i4         (132 B/blk, k - mu_K, single scale)
  - centered_raw_g32_i4     (138 B/blk, k - mu_K, 4x32-dim group scales)
  - centered_haar_i8        (260 B/blk, R(k - mu_K))
  - centered_haar_i4        (132 B/blk, R(k - mu_K))
  - geokv_bm_haar_i8        (260 B/blk, GeoKV-BM quantized keys in Haar space)
  - geokv_bm_haar_i4        (132 B/blk, GeoKV-BM quantized keys in Haar space)
  - geokv_bp_haar_i4        (132 B/blk, GeoKV-BP quantized keys in Haar space)

Measures with zero omission:
  - Upper-bound underestimation violations (must be strictly 0 / N = 0.000%)
  - Slack std across blocks & corr(UB, exact_block_max)
  - Top-1 / Top-8 / Top-32 block recall at fixed token budgets (512, 768, 1024)
  - Captured exact softmax attention mass (the direct predictor of LLM quality)
  - Needle block hit rate on real planted-needle queries
  - B=16 vs B=32 vs B=64 page-size tradeoff at fixed retrieved token budget
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from geokv.config import GeoKVConfig
from geokv.quantize import SharedGPUAssets, encode_k_torch
from geokv.transforms import haar_orthogonal_matrix


# ---------------------------------------------------------------------------
# Strict Zero-Underestimation Scale Ceil & Quantized DC-Box Constructors
# ---------------------------------------------------------------------------

def fp16_scale_ceil_torch(amax: torch.Tensor, max_q: float) -> torch.Tensor:
    """Compute smallest positive FP16 scale s such that (s.float() * max_q) >= amax strictly."""
    raw = (amax.float() / float(max_q)).clamp(min=1e-7)
    s = raw.to(torch.float16)
    # Bump by 1 ULP in fp16 wherever fp16 rounded down below raw (or strictly s*max_q < amax)
    for _ in range(3):
        under = (s.float() * float(max_q)) < amax.float()
        if not bool(under.any()):
            break
        s_u16 = s.view(torch.uint16).to(torch.int32)
        s = torch.where(under, (s_u16 + 1).to(torch.uint16).view(torch.float16), s)
    return s


def build_dcbox_sym(
    k_blks: torch.Tensor,  # [H_kv, N_blk, B, D] float32
    bits: int,             # 4 or 8
    group_size: Optional[int] = None,  # None => 1 scale per D; e.g. 32 => D//32 scales
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build exact-UB symmetric signed int4 ([-7,7]) or int8 ([-127,127]) DC-Box.

    Returns:
      bmin_q: int8 [H_kv, N_blk, D]
      bmax_q: int8 [H_kv, N_blk, D]
      bscale: fp16 [H_kv, N_blk, n_groups]
      bytes_per_block: exact packed wire size in bytes
    """
    h_kv, n_blk, _b, d = k_blks.shape
    k_min = k_blks.amin(dim=2)  # [H_kv, N_blk, D]
    k_max = k_blks.amax(dim=2)  # [H_kv, N_blk, D]

    qmax = 127 if bits == 8 else 7
    # Use conservative divisor (qmax - 0.5 for int4, qmax for int8? Wait: floor/ceil on
    # [-qmax, qmax] is exact as long as |x| / s <= qmax, because floor(-qmax) = -qmax and
    # ceil(qmax) = qmax! Using qmax - 0.001 or exact ceil guarantees |x|/s <= qmax strictly!)
    # Check: if amax == 0, s = tiny, min/max = 0. If |x| <= s * qmax strictly, then
    # floor(k_min / s) >= -qmax AND ceil(k_max / s) <= qmax -> ZERO clamping violations!
    if group_size is None:
        amax = torch.maximum(k_min.abs(), k_max.abs()).amax(dim=-1, keepdim=True)  # [H, N, 1]
        # Safe divisor: qmax - 1e-4 ensures float32 division never exceeds qmax by rounding
        bscale = fp16_scale_ceil_torch(amax, float(qmax) - 1e-3)
        s_exp = bscale.float()  # [H, N, 1]
        n_groups = 1
    else:
        assert d % group_size == 0
        n_groups = d // group_size
        k_min_g = k_min.view(h_kv, n_blk, n_groups, group_size)
        k_max_g = k_max.view(h_kv, n_blk, n_groups, group_size)
        amax_g = torch.maximum(k_min_g.abs(), k_max_g.abs()).amax(dim=-1)  # [H, N, G]
        bscale = fp16_scale_ceil_torch(amax_g, float(qmax) - 1e-3)  # [H, N, G]
        s_exp = bscale.float().repeat_interleave(group_size, dim=-1)  # [H, N, D]

    # Exact conservative integer bounds:
    #   bmin_q * s <= k_min  and  bmax_q * s >= k_max
    # Check edge case where fp32 rounding of (k_max / s) could be slightly < exact:
    bmin_q = torch.floor(k_min / s_exp).clamp(-qmax, qmax).to(torch.int8)
    bmax_q = torch.ceil(k_max / s_exp).clamp(-qmax, qmax).to(torch.int8)

    # Guarantee strict inequality even under IEEE-754 fp32 rounding!
    lo_rec = bmin_q.float() * s_exp
    hi_rec = bmax_q.float() * s_exp
    bmin_q = torch.where(lo_rec > k_min, (bmin_q.to(torch.int16) - 1).clamp(-qmax, qmax).to(torch.int8), bmin_q)
    bmax_q = torch.where(hi_rec < k_max, (bmax_q.to(torch.int16) + 1).clamp(-qmax, qmax).to(torch.int8), bmax_q)

    # Packed wire bytes per block:
    # int8: 2*D bytes + 2*n_groups (+2 pad to 4B if n_groups==1 -> 260 B)
    # int4: D bytes (2 dims/byte for min + max) + 2*n_groups (+2 pad to 4B if n_groups==1 -> 132 B)
    payload_bytes = (2 * d) if bits == 8 else d
    scale_bytes = 2 * n_groups
    raw_bytes = payload_bytes + scale_bytes
    wire_bytes = ((raw_bytes + 3) // 4) * 4  # 4-byte aligned
    return bmin_q, bmax_q, bscale, wire_bytes


def score_dcbox(
    q: torch.Tensor,         # [H_kv, G, M, D] float32
    bmin_q: torch.Tensor,    # [H_kv, N_blk, D] int8
    bmax_q: torch.Tensor,    # [H_kv, N_blk, D] int8
    bscale: torch.Tensor,    # [H_kv, N_blk, n_groups] fp16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact DC-Box Upper Bound and Midpoint scores: [H_kv, G, M, N_blk]."""
    h_kv, n_blk, d = bmin_q.shape
    n_groups = bscale.shape[-1]
    group_size = d // n_groups
    s_exp = bscale.float().repeat_interleave(group_size, dim=-1)  # [H, N, D]

    lo = bmin_q.float() * s_exp  # [H, N, D]
    hi = bmax_q.float() * s_exp  # [H, N, D]
    mid = 0.5 * (lo + hi)        # [H, N, D]

    q_pos = torch.clamp(q, min=0.0)
    q_neg = torch.clamp(q, max=0.0)

    # Batched matmul per KV head: [H, G*M, D] @ [H, D, N] -> [H, G, M, N]
    g, m = q.shape[1], q.shape[2]
    qp_flat = q_pos.reshape(h_kv, g * m, d)
    qn_flat = q_neg.reshape(h_kv, g * m, d)
    q_flat = q.reshape(h_kv, g * m, d)

    ub = torch.bmm(qp_flat, hi.transpose(1, 2)) + torch.bmm(qn_flat, lo.transpose(1, 2))
    mp = torch.bmm(q_flat, mid.transpose(1, 2))
    return ub.view(h_kv, g, m, n_blk), mp.view(h_kv, g, m, n_blk)


def fit_dual_diag_scales(
    k_c_early: torch.Tensor,  # [H_kv, N_fit, D] float32 (already centered)
    block_size: int = 16,
    clip: float = 16.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit per-(H_kv, D) diagonal equalization vectors from early prefix (zero future leakage!).

    Returns:
      s_k: [H_kv, D] per-channel RMS of centered keys
      s_c: [H_kv, D] per-channel RMS of block midpoints
      s_r: [H_kv, D] per-channel RMS of block half-widths (radii)
    """
    h_kv, n_fit, d = k_c_early.shape
    n_b = n_fit // block_size
    kb = k_c_early[:, : n_b * block_size, :].view(h_kv, n_b, block_size, d)
    k_min = kb.amin(dim=2)
    k_max = kb.amax(dim=2)
    mid = 0.5 * (k_min + k_max)
    rad = 0.5 * (k_max - k_min)

    def _norm_rms(x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((x * x).mean(dim=1).clamp(min=1e-10))  # [H_kv, D]
        gmean = torch.exp(torch.log(rms.clamp(min=1e-8)).mean(dim=-1, keepdim=True))
        return torch.clamp(rms / gmean, min=1.0 / clip, max=clip)

    return _norm_rms(k_c_early), _norm_rms(mid), _norm_rms(rad)


def build_crbox(
    k_blks: torch.Tensor,   # [H_kv, N_blk, B, D] float32 (centered raw keys)
    c_bits: int,            # 4 or 8 (signed center)
    r_bits: int,            # 4 or 8 (unsigned radius)
    s_c_ch: Optional[torch.Tensor] = None,  # [H_kv, D] diagonal center scale
    s_r_ch: Optional[torch.Tensor] = None,  # [H_kv, D] diagonal radius scale
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build exact-UB Dual-Diagonal Center+Radius Box (CR-Box).

    Guarantee: for EVERY token t in block b and EVERY dim j,
      |k_{t,j} - c_hat_{b,j}| <= r_hat_{b,j}
    hence for EVERY query q,
      max_{t in b} <q, k_t> <= <q, c_hat_b> + <|q|, r_hat_b> = Mid(q, b) + Margin(q, b) = UB(q, b)
    with strictly 0.000% underestimation violations!
    """
    h_kv, n_blk, _b, d = k_blks.shape
    k_min = k_blks.amin(dim=2)  # [H, N, D]
    k_max = k_blks.amax(dim=2)  # [H, N, D]
    mid = 0.5 * (k_min + k_max)  # [H, N, D]

    # 1. Quantize center in s_c_ch-normalized coordinates (round to nearest integer)
    if s_c_ch is not None:
        sc_exp = s_c_ch.view(h_kv, 1, d)
        mid_n = mid / sc_exp
    else:
        sc_exp = None
        mid_n = mid

    c_qmax = 127 if c_bits == 8 else 7
    c_amax = mid_n.abs().amax(dim=-1, keepdim=True)  # [H, N, 1]
    s_c = fp16_scale_ceil_torch(c_amax, float(c_qmax))  # [H, N, 1] fp16
    c_q = torch.round(mid_n / s_c.float()).clamp(-c_qmax, c_qmax).to(torch.int8)
    c_hat = c_q.float() * s_c.float()
    if sc_exp is not None:
        c_hat = c_hat * sc_exp  # reconstructed center in raw centered space!

    # 2. Exact residual radius covering BOTH exact block width AND center quantization error!
    rad_raw = torch.maximum(k_max - c_hat, c_hat - k_min).clamp(min=0.0)  # [H, N, D]
    if s_r_ch is not None:
        sr_exp = s_r_ch.view(h_kv, 1, d)
        rad_n = rad_raw / sr_exp
    else:
        sr_exp = None
        rad_n = rad_raw

    r_qmax = 255 if r_bits == 8 else 15
    r_amax = rad_n.amax(dim=-1, keepdim=True)  # [H, N, 1]
    s_r = fp16_scale_ceil_torch(r_amax, float(r_qmax) - 1e-3)  # [H, N, 1] fp16
    r_q = torch.ceil(rad_n / s_r.float()).clamp(0, r_qmax).to(torch.uint8)

    # Strict inequality guard against IEEE-754 fp32 rounding: r_hat >= rad_raw strictly!
    r_hat = r_q.float() * s_r.float()
    if sr_exp is not None:
        r_hat = r_hat * sr_exp
    # Check both sides: c_hat + r_hat >= k_max AND c_hat - r_hat <= k_min
    under = ((c_hat + r_hat) < k_max) | ((c_hat - r_hat) > k_min)
    if bool(under.any()):
        # Bump r_q by 1 where possible; if already at r_qmax, bump s_r by 1 ULP!
        can_bump = under & (r_q < r_qmax)
        r_q = torch.where(can_bump, (r_q.to(torch.int16) + 1).to(torch.uint8), r_q)
        still_under = under & (~can_bump)
        if bool(still_under.any()):
            blk_under = still_under.any(dim=-1, keepdim=True)
            sr_u16 = s_r.view(torch.uint16).to(torch.int32)
            s_r = torch.where(blk_under, (sr_u16 + 1).to(torch.uint16).view(torch.float16), s_r)

    c_bytes = d if c_bits == 8 else (d // 2)
    r_bytes = d if r_bits == 8 else (d // 2)
    wire_bytes = ((c_bytes + r_bytes + 4 + 3) // 4) * 4  # +4 for s_c (2B) + s_r (2B)
    return c_q, r_q, s_c, s_r, wire_bytes


def score_crbox(
    q: torch.Tensor,          # [H_kv, G, M, D] float32 (raw queries)
    c_q: torch.Tensor,        # [H_kv, N_blk, D] int8
    r_q: torch.Tensor,        # [H_kv, N_blk, D] uint8
    s_c: torch.Tensor,        # [H_kv, N_blk, 1] fp16
    s_r: torch.Tensor,        # [H_kv, N_blk, 1] fp16
    s_c_ch: Optional[torch.Tensor] = None,  # [H_kv, D]
    s_r_ch: Optional[torch.Tensor] = None,  # [H_kv, D]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Mid and UB in ONLY 2 dot products per block!"""
    h_kv, g, m, d = q.shape
    n_blk = c_q.shape[1]
    qc = (q * s_c_ch.view(h_kv, 1, 1, d)) if s_c_ch is not None else q
    qr = (q.abs() * s_r_ch.view(h_kv, 1, 1, d)) if s_r_ch is not None else q.abs()

    c_f = c_q.float() * s_c.float()  # [H, N, D]
    r_f = r_q.float() * s_r.float()  # [H, N, D]

    mp = torch.bmm(qc.reshape(h_kv, g * m, d), c_f.transpose(1, 2)).view(h_kv, g, m, n_blk)
    margin = torch.bmm(qr.reshape(h_kv, g * m, d), r_f.transpose(1, 2)).view(h_kv, g, m, n_blk)
    ub = mp + margin
    return ub, mp


def fp16_ceil_torch(x: torch.Tensor) -> torch.Tensor:
    """Smallest FP16 >= x (strictly non-underestimating upper bound for positive radii)."""
    xf = x.float().clamp(min=0.0)
    y = xf.to(torch.float16)
    for _ in range(3):
        under = y.float() < xf
        if not bool(under.any()):
            break
        u16 = y.view(torch.uint16).to(torch.int32)
        y = torch.where(under, (u16 + 1).to(torch.uint16).view(torch.float16), y)
    return y


def build_and_score_geobox(
    q: torch.Tensor,          # [H_kv, G, M, D] fp32
    k_blks: torch.Tensor,     # [H_kv, N_blk, B, D] fp32 (centered raw keys)
    c_bits: int,              # 4 or 8
    r_bits: int,              # 0 (ball-only!), 4, or 8
    group_size: Optional[int],# None => 1 group; 16/32 => D//group_size bands
    use_ball: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build & score GeoBox = Exact (Centered Box) intersect (Cauchy-Schwarz L2 Ball / Band-Balls).

    Theorem (0.000% underestimation violations):
      For every token t in block b, let e_t = k_t - c_hat_b.
      1) Global L2 ball: <q, e_t> <= ||q||_2 * max_{t in b} ||e_t||_2 = ||q||_2 * R2_global
      2) Per-band L2 ball: <q^(g), e_t^(g)> <= ||q^(g)||_2 * max_{t in b} ||e_t^(g)||_2
      3) Axis-aligned box (if r_bits > 0): <q^(g), e_t^(g)> <= <|q^(g)|, r_hat_b^(g)>
      Hence UB(q, b) = <q, c_hat_b> + min( ||q||_2 * R2_global, sum_g min(box_margin_g, ball_margin_g) )
      satisfies UB(q, b) >= max_{t in b} <q, k_t> IDENTICALLY for ALL queries q!
    """
    h_kv, n_blk, b_sz, d = k_blks.shape
    g_q, m = q.shape[1], q.shape[2]
    k_min = k_blks.amin(dim=2)
    k_max = k_blks.amax(dim=2)
    mid = 0.5 * (k_min + k_max)

    # 1. Quantize center (signed int4 or int8; grouped if group_size is set and r_bits > 0 else 1 scale)
    c_qmax = 127 if c_bits == 8 else 7
    if group_size is not None and c_bits == 4:
        nc_grp = d // group_size
        mid_g = mid.view(h_kv, n_blk, nc_grp, group_size)
        c_amax = mid_g.abs().amax(dim=-1)  # [H, N, Gc]
        s_c = fp16_scale_ceil_torch(c_amax, float(c_qmax))
        s_c_exp = s_c.float().repeat_interleave(group_size, dim=-1)
        c_q = torch.round(mid / s_c_exp).clamp(-c_qmax, c_qmax).to(torch.int8)
        c_hat = c_q.float() * s_c_exp
        sc_bytes = 2 * nc_grp
    else:
        c_amax = mid.abs().amax(dim=-1, keepdim=True)
        s_c = fp16_scale_ceil_torch(c_amax, float(c_qmax))
        c_q = torch.round(mid / s_c.float()).clamp(-c_qmax, c_qmax).to(torch.int8)
        c_hat = c_q.float() * s_c.float()
        sc_bytes = 2

    # Midpoint score: [H, G, M, N_blk]
    mp = torch.bmm(q.reshape(h_kv, g_q * m, d), c_hat.transpose(1, 2)).view(h_kv, g_q, m, n_blk)

    # Exact residual vectors e_t = k_t - c_hat: [H, N_blk, B, D]
    res_vec = k_blks - c_hat.unsqueeze(2)

    # Global L2 ball margin
    ball_bytes = 0
    if use_ball:
        # Add tiny 1e-4 relative safety margin before fp16 ceil for FP32 dot rounding safety
        r2_glob_exact = torch.linalg.vector_norm(res_vec, dim=-1).amax(dim=-1)  # [H, N_blk]
        r2_glob_f16 = fp16_ceil_torch(r2_glob_exact * (1.0 + 1e-4) + 1e-6)
        q_norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)  # [H, G, M, 1]
        margin_glob = q_norm * r2_glob_f16.float().view(h_kv, 1, 1, n_blk)
        ball_bytes += 2
    else:
        margin_glob = None

    # Optional axis-aligned box margin (per-band or global)
    box_bytes = 0
    sr_bytes = 0
    if r_bits > 0:
        rad_raw = torch.maximum(k_max - c_hat, c_hat - k_min).clamp(min=0.0)
        r_qmax = 255 if r_bits == 8 else 15
        if group_size is not None:
            nr_grp = d // group_size
            rad_g = rad_raw.view(h_kv, n_blk, nr_grp, group_size)
            r_amax = rad_g.amax(dim=-1)  # [H, N, Gr]
            s_r = fp16_scale_ceil_torch(r_amax, float(r_qmax) - 1e-3)
            s_r_exp = s_r.float().repeat_interleave(group_size, dim=-1)
            r_q = torch.ceil(rad_raw / s_r_exp).clamp(0, r_qmax).to(torch.uint8)
            r_hat = r_q.float() * s_r_exp
            under = ((c_hat + r_hat) < k_max) | ((c_hat - r_hat) > k_min)
            if bool(under.any()):
                r_q = torch.where(under & (r_q < r_qmax), (r_q.to(torch.int16) + 1).to(torch.uint8), r_q)
                r_hat = r_q.float() * s_r_exp
            sr_bytes = 2 * nr_grp
        else:
            r_amax = rad_raw.amax(dim=-1, keepdim=True)
            s_r = fp16_scale_ceil_torch(r_amax, float(r_qmax) - 1e-3)
            r_q = torch.ceil(rad_raw / s_r.float()).clamp(0, r_qmax).to(torch.uint8)
            r_hat = r_q.float() * s_r.float()
            under = ((c_hat + r_hat) < k_max) | ((c_hat - r_hat) > k_min)
            if bool(under.any()):
                r_q = torch.where(under & (r_q < r_qmax), (r_q.to(torch.int16) + 1).to(torch.uint8), r_q)
                r_hat = r_q.float() * s_r.float()
            sr_bytes = 2
        box_bytes = d if r_bits == 8 else (d // 2)
    else:
        r_hat = None

    # Per-band intersection if group_size is set
    if group_size is not None:
        n_grp = d // group_size
        q_abs_g = q.abs().view(h_kv, g_q, m, n_grp, group_size)
        q_norm_g = torch.linalg.vector_norm(q.view(h_kv, g_q, m, n_grp, group_size), dim=-1)  # [H, G, M, Gr]
        if use_ball:
            res_g = res_vec.view(h_kv, n_blk, b_sz, n_grp, group_size)
            r2_band = torch.linalg.vector_norm(res_g, dim=-1).amax(dim=2)  # [H, N_blk, Gr]
            r2_band_f16 = fp16_ceil_torch(r2_band * (1.0 + 1e-4) + 1e-6)
            ball_bytes += 2 * n_grp
        margin_sum = torch.zeros((h_kv, g_q, m, n_blk), device=q.device, dtype=torch.float32)
        for gi in range(n_grp):
            if use_ball:
                m_ball_g = q_norm_g[..., gi : gi + 1] * r2_band_f16[:, :, gi].float().view(h_kv, 1, 1, n_blk)
            else:
                m_ball_g = None
            if r_hat is not None:
                rg = r_hat[:, :, gi * group_size : (gi + 1) * group_size]
                qg = q_abs_g[:, :, :, gi, :].reshape(h_kv, g_q * m, group_size)
                m_box_g = torch.bmm(qg, rg.transpose(1, 2)).view(h_kv, g_q, m, n_blk)
            else:
                m_box_g = None
            if m_ball_g is not None and m_box_g is not None:
                margin_sum += torch.minimum(m_ball_g, m_box_g)
            elif m_ball_g is not None:
                margin_sum += m_ball_g
            else:
                assert m_box_g is not None
                margin_sum += m_box_g
        margin = torch.minimum(margin_sum, margin_glob) if margin_glob is not None else margin_sum
    else:
        if r_hat is not None:
            m_box = torch.bmm(q.abs().reshape(h_kv, g_q * m, d), r_hat.transpose(1, 2)).view(h_kv, g_q, m, n_blk)
            margin = torch.minimum(m_box, margin_glob) if margin_glob is not None else m_box
        else:
            assert margin_glob is not None
            margin = margin_glob

    c_bytes = d if c_bits == 8 else (d // 2)
    raw_bytes = c_bytes + sc_bytes + box_bytes + sr_bytes + ball_bytes
    wire_bytes = ((raw_bytes + 3) // 4) * 4
    return mp + margin, mp, wire_bytes


# ---------------------------------------------------------------------------
# Real Post-RoPE (Q, K) Extraction from Pretrained LLMs
# ---------------------------------------------------------------------------

def build_long_context_with_needles(
    tok: Any,
    seq_len: int,
    n_needles: int = 8,
    offline: bool = False,
) -> Tuple[torch.Tensor, List[Tuple[str, str, int]], int]:
    """Build real WikiText-2 prose prompt of length `seq_len` with planted passkey needles
    and appended real retrieval queries + prose continuation tokens.

    Returns:
      input_ids: [1, total_len]
      needle_info: list of (key_name, code, approx_token_pos)
      context_len: length of haystack context before query suffix
    """
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        download_mode="reuse_cache_if_exists",
    )
    prose = "\n".join(x for x in ds["text"] if len(x.strip()) > 30)
    base_ids = tok.encode(prose, add_special_tokens=False)
    # Repeat prose if needed to exceed seq_len
    reps = (seq_len // max(len(base_ids), 1)) + 3
    hay_ids = (base_ids * reps)[:seq_len]

    needles = [
        ("AURORA-7", "482913"),
        ("COBALT-3", "917405"),
        ("ZEPHYR-9", "635128"),
        ("ORION-4", "204871"),
        ("QUARTZ-2", "759340"),
        ("TITAN-8", "163952"),
        ("VEGA-5", "840219"),
        ("LYRA-6", "528764"),
    ][:n_needles]

    depths = np.linspace(0.08, 0.90, n_needles)
    needle_info: List[Tuple[str, str, int]] = []
    out_ids = list(hay_ids)
    for (kname, code), frac in zip(needles, depths):
        pos = int(seq_len * float(frac))
        pos = max(128, min(pos, seq_len - 128))
        sentence = f"\n[ARCHIVE RECORD] The secret authorization passkey for project {kname} is {code}. Remember {kname}={code}.\n"
        n_toks = tok.encode(sentence, add_special_tokens=False)
        out_ids[pos : pos + len(n_toks)] = n_toks
        needle_info.append((kname, code, pos))

    # Build query suffix: 32 tokens of needle retrieval queries + 32 tokens of prose continuation
    q_text = "\n\nQuestion: Look back at the archive records above. What is the secret authorization passkey for project "
    # We'll append queries for several needles so their query tokens attend sharply to different depths!
    q_parts = []
    for kname, _code, _pos in needle_info[:4]:
        q_parts.append(f"What is the secret passkey for project {kname}? Answer: The passkey for {kname} is ")
    query_suffix = tok.encode("\n".join(q_parts), add_special_tokens=False)
    prose_suffix = base_ids[1000 : 1000 + 64]
    suffix = query_suffix + prose_suffix

    full_ids = torch.tensor([out_ids + suffix], dtype=torch.long)
    return full_ids, needle_info, len(out_ids)


@torch.no_grad()
def extract_real_post_rope_qk(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    context_len: int,
    capture_layers: List[int],
    chunk_size: int = 2048,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Run exact chunked BF16 prefill on `model` and capture real post-RoPE K [H_kv, context_len, D]
    and real post-RoPE Q [H_q, M_queries, D] (from the suffix queries) for `capture_layers`.

    Uses standard BF16 DynamicCache only during capture; for 16K-32K on 3B models this fits
    comfortably in 12 GB VRAM when `capture_layers` tensors are moved to CPU immediately.
    """
    device = next(model.parameters()).device
    capture_set = set(capture_layers)
    captured_k: Dict[int, List[torch.Tensor]] = {l: [] for l in capture_layers}
    captured_q: Dict[int, List[torch.Tensor]] = {l: [] for l in capture_layers}
    state = {"cur_pos": 0}

    orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _capture_attn(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout: float = 0.0,
        scaling: Optional[float] = None,
        is_causal: Optional[bool] = None,
        **kwargs: Any,
    ):
        l_idx = getattr(module, "layer_idx", -1)
        if l_idx in capture_set:
            q_len = query.shape[2]
            k_len = key.shape[2]
            start_pos = k_len - q_len
            # Capture K tokens belonging to [0, context_len)
            if start_pos < context_len:
                take_k = min(q_len, context_len - start_pos)
                # Newly appended K is at key[:, :, start_pos : start_pos + take_k, :]
                k_chunk = key[0, :, start_pos : start_pos + take_k, :].detach().to("cpu", dtype=torch.bfloat16)
                captured_k[l_idx].append(k_chunk)
            # Capture Q tokens belonging to [context_len, total_len)
            if start_pos + q_len > context_len:
                q_off = max(0, context_len - start_pos)
                q_chunk = query[0, :, q_off:, :].detach().to("cpu", dtype=torch.bfloat16)
                captured_q[l_idx].append(q_chunk)
        return orig_sdpa(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )

    ALL_ATTENTION_FUNCTIONS["_dcbox_capture"] = _capture_attn
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        sdpa_m = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_m is not None:
            ALL_MASK_ATTENTION_FUNCTIONS["_dcbox_capture"] = sdpa_m
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict):
                gm["_dcbox_capture"] = sdpa_m
    except ImportError:
        pass

    orig_impl = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "_dcbox_capture"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "_dcbox_capture"

    try:
        from transformers.cache_utils import DynamicCache
        pkv = DynamicCache()
        total_len = input_ids.shape[1]
        for s in range(0, total_len, chunk_size):
            e = min(s + chunk_size, total_len)
            state["cur_pos"] = s
            chunk = input_ids[:, s:e].to(device)
            try:
                out = model(chunk, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = model(chunk, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            del out, chunk
        del pkv
        torch.cuda.empty_cache()
    finally:
        model.config._attn_implementation = orig_impl
        if hasattr(base, "config"):
            base.config._attn_implementation = orig_impl
        ALL_ATTENTION_FUNCTIONS.pop("_dcbox_capture", None)

    result: Dict[int, Dict[str, torch.Tensor]] = {}
    for l_idx in capture_layers:
        k_all = torch.cat(captured_k[l_idx], dim=1)  # [H_kv, context_len, D] bf16
        q_all = torch.cat(captured_q[l_idx], dim=1)  # [H_q, M_q, D] bf16
        result[l_idx] = {"k": k_all, "q": q_all}
    return result


# ---------------------------------------------------------------------------
# GeoKV Quantized-Key Reconstruction in Rotated Centered Space
# ---------------------------------------------------------------------------

def geokv_quantized_k_rot(
    k_rot: torch.Tensor,  # [H_kv, N, D] float32 on CUDA
    codec: str,           # "bm" or "bp"
    assets: SharedGPUAssets,
) -> torch.Tensor:
    """Encode & decode rotated centered keys through exact GeoKV codec -> k_hat_rot [H_kv, N, D] fp32."""
    h_kv, n, d = k_rot.shape
    ka, kb, ks = encode_k_torch(k_rot, codec, "secant", assets, chunk_tokens=2048)
    assert kb is not None
    device = k_rot.device
    shifts2 = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.uint8)
    shifts8 = torch.arange(8, device=device, dtype=torch.uint8)
    lo2 = ((ka.unsqueeze(-1) >> shifts2) & 3).reshape(h_kv, n, d)
    hi1 = ((kb.unsqueeze(-1) >> shifts8) & 1).reshape(h_kv, n, d)
    if codec == "bm":
        u_hat = (lo2 | (hi1 << 2)).float() - 3.5
    elif codec == "bp":
        enc = assets.get_encode_tables("bp")
        mags = enc["lm1d_3b"][lo2.long()]
        u_hat = torch.where(hi1 != 0, -mags, mags)
    else:
        raise ValueError(codec)
    return u_hat * ks.float().unsqueeze(-1)


# ---------------------------------------------------------------------------
# Evaluation Core: UB Violations, Slack Correlation, Recall, Attention Mass, Needle Recall
# ---------------------------------------------------------------------------

def evaluate_scores_on_layer(
    name: str,
    ub: torch.Tensor,                      # [H_kv, G, M, N_blk] fp32
    mp: torch.Tensor,                      # [H_kv, G, M, N_blk] fp32
    wire_bytes: int,
    exact_token_logits: torch.Tensor,      # [H_kv, G, M, N_tok] fp32
    exact_softmax_mass_blk: torch.Tensor,  # [H_kv, G, M, N_blk] fp32
    target_blk_max_in_space: torch.Tensor, # [H_kv, G, M, N_blk] fp32
    needle_blocks: List[int],
    block_size: int,
    bits: int,
    group_size: Optional[int],
    budgets_tokens: List[int],
    sm_scale: float,
    use_dual_channel: bool = True,
) -> Dict[str, Any]:
    h_kv, g, m, n_blk = ub.shape

    # 1. Exact Zero-Underestimation Check (vs target_blk_max_in_space)
    diff = ub - target_blk_max_in_space
    strict_viol = int((diff < -1e-4).sum().item())
    exact_zero_viol = int((diff < 0.0).sum().item())
    min_margin = float(diff.min().item())
    total_pairs = int(diff.numel())

    # 2. Slack statistics (block-wise std & correlation with true exact block max!)
    exact_blk_max = exact_token_logits[:, :, :, : n_blk * block_size].view(h_kv, g, m, n_blk, block_size).amax(dim=-1)
    ub_c = ub - ub.mean(dim=-1, keepdim=True)
    ex_c = exact_blk_max - exact_blk_max.mean(dim=-1, keepdim=True)
    slack = ub_c - ex_c
    slack_std = float(slack.std(dim=-1).mean().item())
    cov = (ub_c * ex_c).mean(dim=-1)
    denom = (ub_c.std(dim=-1) * ex_c.std(dim=-1)).clamp(min=1e-12)
    corr_ub_exact = float((cov / denom).mean().item())

    mp_c = mp - mp.mean(dim=-1, keepdim=True)
    corr_mp_exact = float(((mp_c * ex_c).mean(dim=-1) / (mp_c.std(dim=-1) * ex_c.std(dim=-1)).clamp(min=1e-12)).mean().item())

    top32_exact = exact_blk_max.topk(min(32, n_blk), dim=-1).indices  # [H, G, M, 32]
    top8_exact = top32_exact[..., :8]
    top1_exact = top32_exact[..., :1]

    budget_metrics: Dict[str, Any] = {}
    for tok_budget in budgets_tokens:
        k_blks_sel = max(1, min(n_blk, tok_budget // block_size))

        for mode_label, dual in (("ub_only", False), ("dual_ub_mp", True)):
            if dual and not use_dual_channel:
                continue
            if not dual:
                sel_idx = ub.topk(k_blks_sel, dim=-1).indices
            else:
                k_ub = (k_blks_sel * 3) // 4
                k_mp = k_blks_sel - k_ub
                idx_ub = ub.topk(k_ub, dim=-1).indices
                mp_masked = mp.clone()
                mp_masked.scatter_(-1, idx_ub, -1e30)
                idx_mp = mp_masked.topk(k_mp, dim=-1).indices
                sel_idx = torch.cat([idx_ub, idx_mp], dim=-1)

            sel_mask = torch.zeros((h_kv, g, m, n_blk), device=ub.device, dtype=torch.bool)
            sel_mask.scatter_(-1, sel_idx, True)

            rec_top1 = float(sel_mask.gather(-1, top1_exact).float().mean().item())
            rec_top8 = float(sel_mask.gather(-1, top8_exact).float().mean().item())
            rec_top32 = float(sel_mask.gather(-1, top32_exact).float().mean().item())
            mass_captured = float((exact_softmax_mass_blk * sel_mask.float()).sum(dim=-1).mean().item())

            if needle_blocks:
                nb_t = torch.tensor(needle_blocks, device=ub.device, dtype=torch.long)
                nb_t = nb_t[nb_t < n_blk]
                if nb_t.numel() > 0:
                    nb_mask_exact = exact_softmax_mass_blk[..., nb_t]
                    best_nb_local = nb_mask_exact.argmax(dim=-1, keepdim=True)
                    best_nb_mass = nb_mask_exact.gather(-1, best_nb_local).squeeze(-1)
                    active_needle_q = best_nb_mass > 0.01
                    best_nb_id = nb_t[best_nb_local.squeeze(-1)]
                    hit_nb = sel_mask.gather(-1, best_nb_id.unsqueeze(-1)).squeeze(-1)
                    n_active = int(active_needle_q.sum().item())
                    needle_rec = float(hit_nb[active_needle_q].float().mean().item()) if n_active > 0 else float("nan")
                else:
                    n_active = 0
                    needle_rec = float("nan")
            else:
                n_active = 0
                needle_rec = float("nan")

            ub_rel = (ub - mp.amax(dim=-1, keepdim=True)) * sm_scale
            gqa_ub = ub_rel.amax(dim=1)
            if not dual:
                gqa_idx = gqa_ub.topk(k_blks_sel, dim=-1).indices
            else:
                k_ub = (k_blks_sel * 3) // 4
                k_mp = k_blks_sel - k_ub
                gqa_idx_ub = gqa_ub.topk(k_ub, dim=-1).indices
                mp_rel = (mp - mp.amax(dim=-1, keepdim=True)) * sm_scale
                gqa_mp = mp_rel.amax(dim=1).clone()
                gqa_mp.scatter_(-1, gqa_idx_ub, -1e30)
                gqa_idx_mp = gqa_mp.topk(k_mp, dim=-1).indices
                gqa_idx = torch.cat([gqa_idx_ub, gqa_idx_mp], dim=-1)

            gqa_mask = torch.zeros((h_kv, m, n_blk), device=ub.device, dtype=torch.bool)
            gqa_mask.scatter_(-1, gqa_idx, True)
            gqa_mask_exp = gqa_mask.unsqueeze(1).expand(h_kv, g, m, n_blk)
            gqa_rec_top1 = float(gqa_mask_exp.gather(-1, top1_exact).float().mean().item())
            gqa_rec_top32 = float(gqa_mask_exp.gather(-1, top32_exact).float().mean().item())
            gqa_mass = float((exact_softmax_mass_blk * gqa_mask_exp.float()).sum(dim=-1).mean().item())

            key = f"tok{tok_budget}_{mode_label}"
            budget_metrics[key] = {
                "k_blocks": k_blks_sel,
                "prune_pct": round(100.0 * (1.0 - k_blks_sel / float(n_blk)), 2),
                "rec_top1": round(rec_top1, 5),
                "rec_top8": round(rec_top8, 5),
                "rec_top32": round(rec_top32, 5),
                "attn_mass": round(mass_captured, 5),
                "needle_rec": None if math.isnan(needle_rec) else round(needle_rec, 5),
                "needle_active_q": n_active,
                "gqa_rec_top1": round(gqa_rec_top1, 5),
                "gqa_rec_top32": round(gqa_rec_top32, 5),
                "gqa_attn_mass": round(gqa_mass, 5),
            }

    return {
        "method": name,
        "block_size": block_size,
        "bits": bits,
        "group_size": group_size,
        "wire_bytes_per_block": wire_bytes,
        "index_bytes_per_token": round(wire_bytes / float(block_size), 3),
        "ub_violations_strict_1e4": strict_viol,
        "ub_violations_exact_zero": exact_zero_viol,
        "ub_total_pairs": total_pairs,
        "ub_min_margin": round(min_margin, 6),
        "slack_std": round(slack_std, 5),
        "corr_ub_exact": round(corr_ub_exact, 5),
        "corr_mp_exact": round(corr_mp_exact, 5),
        "budgets": budget_metrics,
    }


def evaluate_method_on_layer(
    name: str,
    q_space: torch.Tensor,
    k_space: torch.Tensor,
    exact_token_logits: torch.Tensor,
    exact_softmax_mass_blk: torch.Tensor,
    target_blk_max_in_space: torch.Tensor,
    needle_blocks: List[int],
    block_size: int,
    bits: int,
    group_size: Optional[int],
    budgets_tokens: List[int],
    sm_scale: float,
    use_dual_channel: bool = True,
) -> Dict[str, Any]:
    h_kv, _g, _m, d = q_space.shape
    n_tok = k_space.shape[1]
    n_blk = n_tok // block_size
    k_blks = k_space[:, : n_blk * block_size, :].view(h_kv, n_blk, block_size, d)

    bmin_q, bmax_q, bscale, wire_bytes = build_dcbox_sym(k_blks, bits=bits, group_size=group_size)
    ub, mp = score_dcbox(q_space, bmin_q, bmax_q, bscale)
    return evaluate_scores_on_layer(
        name, ub, mp, wire_bytes, exact_token_logits, exact_softmax_mass_blk,
        target_blk_max_in_space, needle_blocks, block_size, bits, group_size,
        budgets_tokens, sm_scale, use_dual_channel=use_dual_channel,
    )


def run_model_benchmark(
    model_id: str,
    context_len: int,
    budgets_tokens: List[int],
    offline: bool = False,
) -> Dict[str, Any]:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    print(f"\n{'='*80}\nLoading {model_id} (context_len={context_len})...\n{'='*80}", flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=offline,
            use_kernels=False,
        ).eval()
    except TypeError:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=offline,
        ).eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(cfg.num_key_value_heads)
    g = h_q // h_kv
    d = int(getattr(cfg, "head_dim", cfg.hidden_size // h_q))
    sm_scale = 1.0 / math.sqrt(float(d))

    # Pick 6 representative layers spanning early (high DC!), middle (retrieval heads!), and late
    capture_layers = sorted(set([0, 1, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]))
    print(f"Model: L={n_layers}, H_q={h_q}, H_kv={h_kv}, G={g}, D={d} | Capturing layers: {capture_layers}", flush=True)

    full_ids, needle_info, ctx_len = build_long_context_with_needles(tok, context_len, n_needles=8, offline=offline)
    t0 = time.perf_counter()
    captured = extract_real_post_rope_qk(model, full_ids, ctx_len, capture_layers, chunk_size=1024)
    print(f"Extracted post-RoPE (Q, K) in {time.perf_counter() - t0:.1f}s (K len={ctx_len}, Q len={full_ids.shape[1] - ctx_len})", flush=True)

    # Free model weights before GPU analysis to keep plenty of VRAM!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    device = torch.device("cuda")
    assets = SharedGPUAssets.get(device, d, seed=2026)
    r_f32 = assets.get_r_canonical_f32()  # [D, D] orthogonal
    r_t = r_f32.t().contiguous()

    # Skip first 4 sink tokens (matching GeoKV sink_size=4) and last 32 local tokens
    sink_size = 4
    local_win = 32
    usable_len = ((ctx_len - sink_size - local_win) // 64) * 64  # divisible by 16, 32, 64!

    # Map needle token positions into usable quantized region [sink_size .. sink_size + usable_len)
    needle_pos_rel = [pos - sink_size for _, _, pos in needle_info if sink_size <= pos < sink_size + usable_len]

    per_layer_results: Dict[str, Any] = {}
    layer_dc_stats: Dict[str, Any] = {}

    for l_idx in capture_layers:
        k_cpu = captured[l_idx]["k"][:, sink_size : sink_size + usable_len, :]  # [H_kv, U, D]
        q_cpu = captured[l_idx]["q"]  # [H_q, M, D]
        # Subsample to at most 64 diverse queries (first 32 retrieval + last 32 prose)
        m_tot = q_cpu.shape[1]
        if m_tot > 64:
            q_cpu = torch.cat([q_cpu[:, :32, :], q_cpu[:, -32:, :]], dim=1)
        m = q_cpu.shape[1]

        k_raw = k_cpu.to(device=device, dtype=torch.float32)  # [H_kv, U, D]
        q_raw = q_cpu.to(device=device, dtype=torch.float32).view(h_kv, g, m, d)

        # Measure DC offset ratio on this layer!
        mu_k_oracle = k_raw.mean(dim=1, keepdim=True)        # [H_kv, 1, D]
        mu_k_early = k_raw[:, :1024, :].mean(dim=1, keepdim=True)  # realistic streaming mu_K!
        dc_norm = float(mu_k_oracle.norm(dim=-1).mean().item())
        ac_norm = float((k_raw - mu_k_oracle).norm(dim=-1).mean().item())
        dc_ratio = dc_norm / max(ac_norm, 1e-8)
        early_drift = float((mu_k_early - mu_k_oracle).norm(dim=-1).mean().item()) / max(ac_norm, 1e-8)
        layer_dc_stats[str(l_idx)] = {
            "dc_norm": round(dc_norm, 3),
            "ac_norm": round(ac_norm, 3),
            "dc_to_ac_ratio": round(dc_ratio, 3),
            "early1024_mu_drift_vs_ac": round(early_drift, 4),
        }

        # Exact unscaled token logits: [H_kv, G, M, U]
        q_flat = q_raw.reshape(h_kv, g * m, d)
        exact_logits_raw = torch.bmm(q_flat, k_raw.transpose(1, 2)).view(h_kv, g, m, usable_len)
        exact_probs = F.softmax(exact_logits_raw * sm_scale, dim=-1)  # [H_kv, G, M, U]

        # Centered keys (using realistic early-1024 mu_K!) and oracle mu_K
        k_c_early = k_raw - mu_k_early
        k_c_oracle = k_raw - mu_k_oracle
        # Exact centered logits (shift-invariant: differs from exact_logits_raw by constant <q, mu_K>!)
        c_early = torch.bmm(q_flat, mu_k_early.transpose(1, 2)).view(h_kv, g, m, 1)
        exact_logits_c_early = exact_logits_raw - c_early
        c_oracle = torch.bmm(q_flat, mu_k_oracle.transpose(1, 2)).view(h_kv, g, m, 1)
        exact_logits_c_oracle = exact_logits_raw - c_oracle

        # Rotated centered keys & queries
        k_haar_early = torch.matmul(k_c_early, r_t)  # [H_kv, U, D]
        q_haar = torch.matmul(q_raw, r_t)            # [H_kv, G, M, D]

        # GeoKV quantized keys in Haar space (exact BM and BP codecs!)
        k_bm_rot = geokv_quantized_k_rot(k_haar_early, "bm", assets)
        k_bp_rot = geokv_quantized_k_rot(k_haar_early, "bp", assets)
        bm_logits = torch.bmm(q_haar.reshape(h_kv, g * m, d), k_bm_rot.transpose(1, 2)).view(h_kv, g, m, usable_len)
        bp_logits = torch.bmm(q_haar.reshape(h_kv, g * m, d), k_bp_rot.transpose(1, 2)).view(h_kv, g, m, usable_len)

        layer_methods: List[Dict[str, Any]] = []

        # --- Primary comparison at B = 16 ---
        B = 16
        n_blk = usable_len // B
        mass_blk_16 = exact_probs.view(h_kv, g, m, n_blk, B).sum(dim=-1)
        nb_16 = sorted(set(p // B for p in needle_pos_rel))
        tgt_raw_16 = exact_logits_raw.view(h_kv, g, m, n_blk, B).amax(dim=-1)
        tgt_ce_16 = exact_logits_c_early.view(h_kv, g, m, n_blk, B).amax(dim=-1)
        tgt_co_16 = exact_logits_c_oracle.view(h_kv, g, m, n_blk, B).amax(dim=-1)
        tgt_bm_16 = bm_logits.view(h_kv, g, m, n_blk, B).amax(dim=-1)
        tgt_bp_16 = bp_logits.view(h_kv, g, m, n_blk, B).amax(dim=-1)

        configs_16 = [
            ("hkv_raw_uncentered_i8", q_raw, k_raw, exact_logits_raw, tgt_raw_16, 8, None),
            ("centered_raw_i8", q_raw, k_c_early, exact_logits_c_early, tgt_ce_16, 8, None),
            ("centered_raw_oracle_mu_i8", q_raw, k_c_oracle, exact_logits_c_oracle, tgt_co_16, 8, None),
            ("centered_raw_i4", q_raw, k_c_early, exact_logits_c_early, tgt_ce_16, 4, None),
            ("centered_raw_g32_i4", q_raw, k_c_early, exact_logits_c_early, tgt_ce_16, 4, 32),
            ("centered_raw_g16_i4", q_raw, k_c_early, exact_logits_c_early, tgt_ce_16, 4, 16),
            ("centered_haar_i8", q_haar, k_haar_early, exact_logits_c_early, tgt_ce_16, 8, None),
            ("centered_haar_i4", q_haar, k_haar_early, exact_logits_c_early, tgt_ce_16, 4, None),
            ("geokv_bm_haar_i8", q_haar, k_bm_rot, exact_logits_c_early, tgt_bm_16, 8, None),
            ("geokv_bm_haar_i4", q_haar, k_bm_rot, exact_logits_c_early, tgt_bm_16, 4, None),
            ("geokv_bp_haar_i4", q_haar, k_bp_rot, exact_logits_c_early, tgt_bp_16, 4, None),
            ("geokv_bm_raw_i8", q_raw, torch.matmul(k_bm_rot, r_f32), exact_logits_c_early, tgt_bm_16, 8, None),
            ("geokv_bm_raw_g32_i4", q_raw, torch.matmul(k_bm_rot, r_f32), exact_logits_c_early, tgt_bm_16, 4, 32),
        ]

        # Diagonal-equalized raw centered DC-Box (fits s_k, s_c, s_r strictly on early-1024 prefix!)
        s_k_ch, s_c_ch, s_r_ch = fit_dual_diag_scales(k_c_early[:, :1024, :], block_size=B)
        k_diag = k_c_early / s_k_ch.view(h_kv, 1, d)
        q_diag = q_raw * s_k_ch.view(h_kv, 1, 1, d)
        configs_16.extend([
            ("diag_centered_raw_i8", q_diag, k_diag, exact_logits_c_early, tgt_ce_16, 8, None),
            ("diag_centered_raw_i4", q_diag, k_diag, exact_logits_c_early, tgt_ce_16, 4, None),
            ("diag_centered_raw_g32_i4", q_diag, k_diag, exact_logits_c_early, tgt_ce_16, 4, 32),
        ])

        for mname, qs, ks, ex_l, tgt_m, bits, gs in configs_16:
            res = evaluate_method_on_layer(
                mname, qs, ks, ex_l, mass_blk_16, tgt_m, nb_16, B, bits, gs, budgets_tokens, sm_scale
            )
            layer_methods.append(res)

        # --- GeoBox (Exact Ball intersect Box) & Ball-Only & CR-Box variants ---
        k_blks_16 = k_c_early[:, : n_blk * B, :].view(h_kv, n_blk, B, d)
        # Exact FP32 axis-aligned box ceiling (for reference!)
        k_min_fp32 = k_blks_16.amin(dim=2)
        k_max_fp32 = k_blks_16.amax(dim=2)
        k_mid_fp32 = 0.5 * (k_min_fp32 + k_max_fp32)
        ub_fp32 = (
            torch.bmm(q_raw.clamp(min=0.0).reshape(h_kv, g * m, d), k_max_fp32.transpose(1, 2))
            + torch.bmm(q_raw.clamp(max=0.0).reshape(h_kv, g * m, d), k_min_fp32.transpose(1, 2))
        ).view(h_kv, g, m, n_blk)
        mp_fp32 = torch.bmm(q_raw.reshape(h_kv, g * m, d), k_mid_fp32.transpose(1, 2)).view(h_kv, g, m, n_blk)
        layer_methods.append(evaluate_scores_on_layer(
            "ceiling_raw_box_fp32", ub_fp32, mp_fp32, 2 * d * 4, exact_logits_c_early, mass_blk_16,
            tgt_ce_16, nb_16, B, 32, None, budgets_tokens, sm_scale,
        ))

        for gb_name, cb, rb, gs, use_ball in [
            ("geobox_ball_only_i8", 8, 0, None, True),      # 132 B! (1 int8 dot + ||q||*R2!)
            ("geobox_ball_g32_i8", 8, 0, 32, True),         # 140 B! (1 int8 dot + 4 band balls!)
            ("geobox_ball_g16_i8", 8, 0, 16, True),         # 148 B! (1 int8 dot + 8 band balls!)
            ("geobox_ball_g8_i8", 8, 0, 8, True),           # 164 B! (1 int8 dot + 16 band balls!)
            ("geobox_cr_i4_ball", 4, 4, None, True),        # 136 B!
            ("geobox_cr_g16_i4_ball", 4, 4, 16, True),      # 180 B!
            ("geobox_cr_i8_u4_noball", 8, 4, None, False),  # 196 B!
            ("geobox_cr_i8_u4_ball", 8, 4, None, True),     # 200 B!
            ("geobox_cr_i8_u4_g16ball", 8, 4, 16, True),    # 228 B!
            ("geobox_cr_i8_ball", 8, 8, None, True),        # 264 B!
            ("geobox_cr_i8_g16ball", 8, 8, 16, True),       # 280 B!
        ]:
            ub_gb, mp_gb, w_b = build_and_score_geobox(
                q_raw, k_blks_16, c_bits=cb, r_bits=rb, group_size=gs, use_ball=use_ball
            )
            layer_methods.append(evaluate_scores_on_layer(
                gb_name, ub_gb, mp_gb, w_b, exact_logits_c_early, mass_blk_16,
                tgt_ce_16, nb_16, B, cb, gs, budgets_tokens, sm_scale,
            ))

        # --- Block size ablation: B = 32 and B = 64 ---
        for B_ab in (32, 64):
            n_blk_ab = usable_len // B_ab
            mass_blk_ab = exact_probs.view(h_kv, g, m, n_blk_ab, B_ab).sum(dim=-1)
            nb_ab = sorted(set(p // B_ab for p in needle_pos_rel))
            tgt_ce_ab = exact_logits_c_early.view(h_kv, g, m, n_blk_ab, B_ab).amax(dim=-1)
            tgt_bm_ab = bm_logits.view(h_kv, g, m, n_blk_ab, B_ab).amax(dim=-1)
            for mname, qs, ks, ex_l, tgt_m, bits, gs in [
                (f"centered_raw_i8_B{B_ab}", q_raw, k_c_early, exact_logits_c_early, tgt_ce_ab, 8, None),
                (f"centered_raw_g32_i4_B{B_ab}", q_raw, k_c_early, exact_logits_c_early, tgt_ce_ab, 4, 32),
                (f"geokv_bm_haar_i4_B{B_ab}", q_haar, k_bm_rot, exact_logits_c_early, tgt_bm_ab, 4, None),
            ]:
                res = evaluate_method_on_layer(
                    mname, qs, ks, ex_l, mass_blk_ab, tgt_m, nb_ab, B_ab, bits, gs, budgets_tokens, sm_scale
                )
                layer_methods.append(res)

        per_layer_results[str(l_idx)] = layer_methods
        del k_raw, q_raw, exact_logits_raw, exact_probs, k_c_early, k_c_oracle, k_haar_early, q_haar, k_bm_rot, k_bp_rot
        torch.cuda.empty_cache()

    # Aggregate mean metrics across captured layers for each method
    method_names = [m["method"] for m in per_layer_results[str(capture_layers[0])]]
    summary: List[Dict[str, Any]] = []
    for mname in method_names:
        rows = [
            next(r for r in per_layer_results[str(l)] if r["method"] == mname)
            for l in capture_layers
        ]
        tot_viol_1e4 = sum(r["ub_violations_strict_1e4"] for r in rows)
        tot_viol_0 = sum(r["ub_violations_exact_zero"] for r in rows)
        tot_pairs = sum(r["ub_total_pairs"] for r in rows)
        min_margin = min(r["ub_min_margin"] for r in rows)
        avg_slack = sum(r["slack_std"] for r in rows) / len(rows)
        avg_corr_ub = sum(r["corr_ub_exact"] for r in rows) / len(rows)
        avg_corr_mp = sum(r["corr_mp_exact"] for r in rows) / len(rows)

        b_agg: Dict[str, Any] = {}
        for bkey in rows[0]["budgets"].keys():
            nr_vals = [r["budgets"][bkey]["needle_rec"] for r in rows if r["budgets"][bkey]["needle_rec"] is not None]
            b_agg[bkey] = {
                "prune_pct": rows[0]["budgets"][bkey]["prune_pct"],
                "rec_top1": round(sum(r["budgets"][bkey]["rec_top1"] for r in rows) / len(rows), 4),
                "rec_top8": round(sum(r["budgets"][bkey]["rec_top8"] for r in rows) / len(rows), 4),
                "rec_top32": round(sum(r["budgets"][bkey]["rec_top32"] for r in rows) / len(rows), 4),
                "attn_mass": round(sum(r["budgets"][bkey]["attn_mass"] for r in rows) / len(rows), 4),
                "needle_rec": round(sum(nr_vals) / len(nr_vals), 4) if nr_vals else None,
                "gqa_rec_top1": round(sum(r["budgets"][bkey]["gqa_rec_top1"] for r in rows) / len(rows), 4),
                "gqa_rec_top32": round(sum(r["budgets"][bkey]["gqa_rec_top32"] for r in rows) / len(rows), 4),
                "gqa_attn_mass": round(sum(r["budgets"][bkey]["gqa_attn_mass"] for r in rows) / len(rows), 4),
            }

        summary.append({
            "method": mname,
            "block_size": rows[0]["block_size"],
            "bits": rows[0]["bits"],
            "group_size": rows[0]["group_size"],
            "wire_bytes_per_block": rows[0]["wire_bytes_per_block"],
            "index_bytes_per_token": rows[0]["index_bytes_per_token"],
            "ub_violations_1e4": tot_viol_1e4,
            "ub_violations_zero": tot_viol_0,
            "ub_total_pairs": tot_pairs,
            "ub_min_margin": round(min_margin, 6),
            "avg_slack_std": round(avg_slack, 4),
            "avg_corr_ub": round(avg_corr_ub, 4),
            "avg_corr_mp": round(avg_corr_mp, 4),
            "budgets": b_agg,
        })

    # Print crisp summary table for tok1024_dual_ub_mp and tok1024_ub_only
    print(f"\n--- SUMMARY ({model_id}, U={usable_len}, {len(capture_layers)} layers) ---")
    print("Layer DC ratios:", {k: v["dc_to_ac_ratio"] for k, v in layer_dc_stats.items()})
    hdr = f"{'Method':28s} | {'B':>2s} | {'B/blk':>5s} | {'Viol':>6s} | {'corrUB':>6s} | {'UB Mass@1K':>10s} | {'Dual Mass@1K':>12s} | {'GQA Mass@1K':>11s} | {'Top32@1K':>8s} | {'Needle@1K':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        u1 = s["budgets"].get("tok1024_ub_only", {})
        d1 = s["budgets"].get("tok1024_dual_ub_mp", {})
        nr = d1.get("needle_rec")
        nr_s = f"{nr*100:8.2f}%" if nr is not None else "      N/A"
        print(
            f"{s['method']:28s} | {s['block_size']:2d} | {s['wire_bytes_per_block']:5d} | "
            f"{s['ub_violations_1e4']:6d} | {s['avg_corr_ub']:6.3f} | "
            f"{u1.get('attn_mass', 0)*100:9.2f}% | {d1.get('attn_mass', 0)*100:11.2f}% | "
            f"{d1.get('gqa_attn_mass', 0)*100:10.2f}% | {d1.get('rec_top32', 0)*100:7.2f}% | {nr_s}"
        )

    return {
        "model_id": model_id,
        "num_layers": n_layers,
        "h_q": h_q,
        "h_kv": h_kv,
        "gqa_ratio": g,
        "head_dim": d,
        "usable_context_len": usable_len,
        "capture_layers": capture_layers,
        "layer_dc_stats": layer_dc_stats,
        "summary": summary,
        "per_layer": per_layer_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,unsloth/Llama-3.2-3B-Instruct")
    parser.add_argument("--context-len", type=int, default=16384)
    parser.add_argument("--budgets", type=str, default="512,768,1024")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=str, default="benchmarks/results/dcbox_real_llm_proof.json")
    args = parser.parse_args()

    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    report["meta"] = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "context_len": args.context_len,
        "budgets_tokens": budgets,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report.setdefault("models", {})

    for m in models:
        res = run_model_benchmark(m, args.context_len, budgets, offline=args.offline)
        report["models"][m] = res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved incremental receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
