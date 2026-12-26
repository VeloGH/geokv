"""Fused Zero-LUT Register-Only Split-KV Triton Decode Kernel for GeoKV-BP.

Bit-plane 1D Lloyd-Max codec (3-bit K / 2-bit V = 2.625 bits/elem with FP16 scales):
  - ZERO codebook memory loads (pure in-register `tl.where` select trees!).
  - Exact same 4-Lane Register-Streaming Tensor-Core MMA architecture as decode_vq.py,
    giving a direct hardware-controlled ablation of VQ L1-LUT vs zero-LUT ALU unpack.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from .decode_vq import choose_num_splits, geokv_reduce_stage2_triton


_BP_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 32}, num_warps=2, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=3),
]


@triton.jit
def _decode_lm3_lane(mag2, sign_bit, c0: tl.constexpr, c1: tl.constexpr, c2: tl.constexpr, c3: tl.constexpr):
    """Register-only 3-bit symmetric Lloyd-Max decode (zero memory LUT!)."""
    lo = tl.where((mag2 & 1) != 0, c1, c0)
    hi = tl.where((mag2 & 1) != 0, c3, c2)
    val = tl.where((mag2 & 2) != 0, hi, lo)
    val = tl.where(sign_bit != 0, -val, val)
    return val.to(tl.bfloat16)


@triton.jit
def _decode_lm2_lane(code2, v0: tl.constexpr, v1: tl.constexpr):
    """Register-only 2-bit symmetric Lloyd-Max decode (bit0=mag, bit1=sign)."""
    val = tl.where((code2 & 1) != 0, v1, v0)
    val = tl.where((code2 & 2) != 0, -val, val)
    return val.to(tl.bfloat16)


@triton.autotune(configs=_BP_STAGE1_CONFIGS, key=["D4", "G_PAD"])
@triton.jit
def _geokv_bp_stage1_kernel(
    Q_ptr,
    K_mag_ptr,    # [B*H_kv, L_cap, D4] uint8 (4 x 2-bit mag indices per byte)
    K_sign_ptr,   # [B*H_kv, L_cap, D8] uint8 (8 x 1-bit sign bits per byte)
    K_scale_ptr,  # [B*H_kv, L_cap] fp16
    V_code_ptr,   # [B*H_kv, L_cap, D4] uint8 (4 x 2-bit codes per byte)
    V_scale_ptr,  # [B*H_kv, L_cap] fp16
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh,
    stride_q_g,
    stride_km_bh,
    stride_km_n,
    stride_ksg_bh,
    stride_ksg_n,
    stride_ks_bh,
    stride_vc_bh,
    stride_vc_n,
    stride_vs_bh,
    stride_po_bh,
    stride_po_s,
    stride_po_g,
    stride_plse_bh,
    stride_plse_s,
    L_q,
    sm_scale_log2,
    # Exact d=128 Lloyd-Max compile-time register constants
    KC0: tl.constexpr,
    KC1: tl.constexpr,
    KC2: tl.constexpr,
    KC3: tl.constexpr,
    VC0: tl.constexpr,
    VC1: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D8: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    tokens_per_split = tl.cdiv(L_q, NUM_SPLITS)
    tokens_per_split = tl.cdiv(tokens_per_split, BLOCK_N) * BLOCK_N
    split_start = pid_s * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, L_q)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4)

    if split_start >= split_end:
        plse_ptrs = Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g
        tl.store(plse_ptrs, tl.full([G_PAD], -float("inf"), dtype=tl.float32), mask=mask_g)
        po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
        z = tl.zeros([G_PAD, D4], dtype=tl.float32)
        tl.store(po_base + (0 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (1 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (2 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (3 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        return

    q_base = Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4], dtype=tl.float32)

    km_base = K_mag_ptr + pid_bh * stride_km_bh
    ksg_base = K_sign_ptr + pid_bh * stride_ksg_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    vc_base = V_code_ptr + pid_bh * stride_vc_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    offs_d8 = tl.arange(0, D8)

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        km = tl.load(km_base + offs_n[:, None] * stride_km_n + offs_d4[None, :], mask=mask_n[:, None], other=0)
        ksg_raw = tl.load(ksg_base + offs_n[:, None] * stride_ksg_n + offs_d8[None, :], mask=mask_n[:, None], other=0)
        k_sgn4 = tl.interleave(ksg_raw & 0x0F, ksg_raw >> 4)
        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        k0 = _decode_lm3_lane(km & 3, k_sgn4 & 1, KC0, KC1, KC2, KC3)
        qk = tl.dot(q0, tl.trans(k0))

        k1 = _decode_lm3_lane((km >> 2) & 3, k_sgn4 & 2, KC0, KC1, KC2, KC3)
        qk += tl.dot(q1, tl.trans(k1))

        k2 = _decode_lm3_lane((km >> 4) & 3, k_sgn4 & 4, KC0, KC1, KC2, KC3)
        qk += tl.dot(q2, tl.trans(k2))

        k3 = _decode_lm3_lane((km >> 6) & 3, k_sgn4 & 8, KC0, KC1, KC2, KC3)
        qk += tl.dot(q3, tl.trans(k3))

        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + offs_n[:, None] * stride_vc_n + offs_d4[None, :], mask=mask_n[:, None], other=0)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        v0 = _decode_lm2_lane(vc & 3, VC0, VC1)
        acc0 += tl.dot(p_v, v0)

        v1 = _decode_lm2_lane((vc >> 2) & 3, VC0, VC1)
        acc1 += tl.dot(p_v, v1)

        v2 = _decode_lm2_lane((vc >> 4) & 3, VC0, VC1)
        acc2 += tl.dot(p_v, v2)

        v3 = _decode_lm2_lane((vc >> 6) & 3, VC0, VC1)
        acc3 += tl.dot(p_v, v3)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))

    plse_ptrs = Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g
    tl.store(plse_ptrs, lse_nat, mask=mask_g)

    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=mask_g[:, None])
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=mask_g[:, None])
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=mask_g[:, None])
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=mask_g[:, None])


def geokv_decode_bp_triton(
    q_rot_perm: torch.Tensor,   # [B, H_kv, G, D] fp16/bf16
    k_mag: torch.Tensor,        # [B, H_kv, L_cap, D//4] uint8
    k_sign: torch.Tensor,       # [B, H_kv, L_cap, D//8] uint8
    k_scale: torch.Tensor,      # [B, H_kv, L_cap] fp16
    v_code: torch.Tensor,       # [B, H_kv, L_cap, D//4] uint8
    v_scale: torch.Tensor,      # [B, H_kv, L_cap] fp16
    lm3_centroids: tuple[float, float, float, float],
    lm2_centroids: tuple[float, float],
    l_q: int,
    sm_scale: float,
    q_mu_k: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-LUT Split-KV Triton decode over quantized segment -> (o_rot_perm fp32, lse fp32)."""
    b, h_kv, g, d = q_rot_perm.shape
    bh = b * h_kv
    d4 = d // 4
    d8 = d // 8
    g_pad = max(16, 1 << (g - 1).bit_length())
    splits = choose_num_splits(b, h_kv, l_q, q_rot_perm.device) if num_splits is None else num_splits

    q_f = q_rot_perm.contiguous().view(bh, g, d)
    km_f = k_mag.view(bh, k_mag.shape[2], d4)
    ksg_f = k_sign.view(bh, k_sign.shape[2], d8)
    ks_f = k_scale.view(bh, k_scale.shape[2])
    vc_f = v_code.view(bh, v_code.shape[2], d4)
    vs_f = v_scale.view(bh, v_scale.shape[2])

    part_o = torch.empty((bh, splits, g, d), device=q_rot_perm.device, dtype=torch.float32)
    part_lse = torch.empty((bh, splits, g), device=q_rot_perm.device, dtype=torch.float32)

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    _geokv_bp_stage1_kernel[(bh, splits)](
        q_f,
        km_f,
        ksg_f,
        ks_f,
        vc_f,
        vs_f,
        part_o,
        part_lse,
        q_f.stride(0),
        q_f.stride(1),
        km_f.stride(0),
        km_f.stride(1),
        ksg_f.stride(0),
        ksg_f.stride(1),
        ks_f.stride(0),
        vc_f.stride(0),
        vc_f.stride(1),
        vs_f.stride(0),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        L_q=l_q,
        sm_scale_log2=sm_scale_log2,
        KC0=float(lm3_centroids[0]),
        KC1=float(lm3_centroids[1]),
        KC2=float(lm3_centroids[2]),
        KC3=float(lm3_centroids[3]),
        VC0=float(lm2_centroids[0]),
        VC1=float(lm2_centroids[1]),
        NUM_SPLITS=splits,
        G=g,
        G_PAD=g_pad,
        D4=d4,
        D8=d8,
    )

    if splits == 1:
        out = part_o[:, 0].view(b, h_kv, g, d)
        lse = part_lse[:, 0].view(b, h_kv, g)
        if q_mu_k is not None:
            lse = torch.where(lse > -1e30, lse + q_mu_k, lse)
        return out, lse

    return geokv_reduce_stage2_triton(
        part_o.view(b, h_kv, splits, g, d),
        part_lse.view(b, h_kv, splits, g),
        q_mu_k=q_mu_k,
    )
