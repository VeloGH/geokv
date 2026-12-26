"""Fused 4-Lane Register-Streaming Split-KV Triton Decode Kernel for GeoKV-VQ.

Architecture highlights:
  - GQA-shared CTAs: all G = H_q // H_kv query heads share one thread block and
    read the packed sub-3-bit KV cache from HBM ONLY ONCE.
  - 4-Lane Register-Streaming Tensor-Core MMA:
      * Packed K shapes `[BLOCK_N, D//4]` (uint8) and K signs `[BLOCK_N, D//8]` (uint8)
        are loaded via 100% coalesced contiguous vector loads.
      * Each of the 4 lanes (0..3) is unpacked from tiny L1-resident codebooks
        (2 KB for K SF-VQ4-256, 128 B for V SF-VQ4-16) one `[BLOCK_N, D//4]` slice
        at a time and fed directly into `tl.dot` Tensor Cores, cutting live register
        pressure by 4x compared to materializing `[BLOCK_N, D]`.
  - Zero per-token inverse rotation inside the O(L) loop!
  - `@triton.autotune` across BLOCK_N, num_warps, and num_stages for portable peak
    bandwidth across L4 (sm_89), A100 (sm_80), and G4.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl


_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 32}, num_warps=2, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=3),
]


@triton.autotune(configs=_STAGE1_CONFIGS, key=["D4", "G_PAD", "K_IS_2BIT"])
@triton.jit
def _geokv_vq_stage1_kernel(
    # Queries in lane-grouped rotated-preconditioned space: [B, H_kv, G, D] (FP16/BF16)
    Q_ptr,
    # Packed K:
    #   3-bit (K_IS_2BIT=False): K_a = k_shape [B, H_kv, L_cap, D4] u8, K_b = k_sign [B, H_kv, L_cap, D8] u8
    #   2-bit (K_IS_2BIT=True) : K_a = k_code  [B, H_kv, L_cap, D4] u8, K_b unused
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,  # [B, H_kv, L_cap] fp16
    # Packed V (SF-VQ4-16): V_a = v_code [B, H_kv, L_cap, D4] u8
    V_a_ptr,
    V_scale_ptr,  # [B, H_kv, L_cap] fp16
    # Lane-split FP16 codebooks: [4, M_k] and [4, 16]
    CB_K_ptr,
    CB_V_ptr,
    # Partial outputs: [B, H_kv, NUM_SPLITS, G, D] fp32, [B, H_kv, NUM_SPLITS, G] fp32
    Part_O_ptr,
    Part_LSE_ptr,
    # Strides
    stride_q_bh,
    stride_q_g,
    stride_ka_bh,
    stride_ka_n,
    stride_kb_bh,
    stride_kb_n,
    stride_ks_bh,
    stride_va_bh,
    stride_va_n,
    stride_vs_bh,
    stride_po_bh,
    stride_po_s,
    stride_po_g,
    stride_plse_bh,
    stride_plse_s,
    # Sizes & constants
    L_q,
    sm_scale_log2,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D8: tl.constexpr,
    CB_K_STRIDE: tl.constexpr,
    K_IS_2BIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    # Split range [split_start, split_end) aligned to BLOCK_N where possible
    tokens_per_split = tl.cdiv(L_q, NUM_SPLITS)
    # Align split boundaries to BLOCK_N for uniform coalescing across CTAs
    tokens_per_split = tl.cdiv(tokens_per_split, BLOCK_N) * BLOCK_N
    split_start = pid_s * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, L_q)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4)

    if split_start >= split_end:
        # Empty split: write -inf LSE and 0 partial output
        plse_ptrs = Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g
        tl.store(plse_ptrs, tl.full([G_PAD], -float("inf"), dtype=tl.float32), mask=mask_g)
        po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
        z = tl.zeros([G_PAD, D4], dtype=tl.float32)
        tl.store(po_base + (0 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (1 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (2 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        tl.store(po_base + (3 * D4 + offs_d4)[None, :], z, mask=mask_g[:, None])
        return

    # Load all 4 lanes of Q_rot_perm ONCE into registers ([G_PAD, D4] bf16)
    q_base = Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=mask_g[:, None], other=0.0).to(tl.bfloat16)

    # Online softmax state (in base-2 log space for hardware EX2)
    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4], dtype=tl.float32)

    ka_base = K_a_ptr + pid_bh * stride_ka_bh
    kb_base = K_b_ptr + pid_bh * stride_kb_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    va_base = V_a_ptr + pid_bh * stride_va_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    offs_d8 = tl.arange(0, D8)
    cb_k0_ptr = CB_K_ptr + 0 * CB_K_STRIDE
    cb_k1_ptr = CB_K_ptr + 1 * CB_K_STRIDE
    cb_k2_ptr = CB_K_ptr + 2 * CB_K_STRIDE
    cb_k3_ptr = CB_K_ptr + 3 * CB_K_STRIDE

    cb_v0_ptr = CB_V_ptr + 0 * 16
    cb_v1_ptr = CB_V_ptr + 1 * 16
    cb_v2_ptr = CB_V_ptr + 2 * 16
    cb_v3_ptr = CB_V_ptr + 3 * 16

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        # 1. Coalesced packed K load
        ka = tl.load(ka_base + offs_n[:, None] * stride_ka_n + offs_d4[None, :], mask=mask_n[:, None], other=0)
        if K_IS_2BIT:
            k_shape = (ka & 0x0F).to(tl.int32)
            k_sgn4 = ka >> 4
        else:
            k_shape = ka.to(tl.int32)
            kb = tl.load(kb_base + offs_n[:, None] * stride_kb_n + offs_d8[None, :], mask=mask_n[:, None], other=0)
            k_sgn4 = tl.interleave(kb & 0x0F, kb >> 4)

        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        # 2. 4-Lane Register-Streaming Tensor-Core QK^T
        km0 = tl.load(cb_k0_ptr + k_shape)
        km0 = tl.where((k_sgn4 & 1) != 0, -km0, km0)
        qk = tl.dot(q0, tl.trans(km0))

        km1 = tl.load(cb_k1_ptr + k_shape)
        km1 = tl.where((k_sgn4 & 2) != 0, -km1, km1)
        qk += tl.dot(q1, tl.trans(km1))

        km2 = tl.load(cb_k2_ptr + k_shape)
        km2 = tl.where((k_sgn4 & 4) != 0, -km2, km2)
        qk += tl.dot(q2, tl.trans(km2))

        km3 = tl.load(cb_k3_ptr + k_shape)
        km3 = tl.where((k_sgn4 & 8) != 0, -km3, km3)
        qk += tl.dot(q3, tl.trans(km3))

        # Apply per-token K scale & log2 softmax scale
        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        # 3. Online softmax update (base-2)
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

        # 4. Coalesced packed V load (SF-VQ4-16: 1 byte per 4 dims)
        va = tl.load(va_base + offs_n[:, None] * stride_va_n + offs_d4[None, :], mask=mask_n[:, None], other=0)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        v_shape = (va & 0x0F).to(tl.int32)
        v_sgn4 = va >> 4

        # Fold per-token v_scale into p once before the 4 lane matmuls (bf16 avoids underflow/overflow!)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        vm0 = tl.load(cb_v0_ptr + v_shape)
        vm0 = tl.where((v_sgn4 & 1) != 0, -vm0, vm0)
        acc0 += tl.dot(p_v, vm0)

        vm1 = tl.load(cb_v1_ptr + v_shape)
        vm1 = tl.where((v_sgn4 & 2) != 0, -vm1, vm1)
        acc1 += tl.dot(p_v, vm1)

        vm2 = tl.load(cb_v2_ptr + v_shape)
        vm2 = tl.where((v_sgn4 & 4) != 0, -vm2, vm2)
        acc2 += tl.dot(p_v, vm2)

        vm3 = tl.load(cb_v3_ptr + v_shape)
        vm3 = tl.where((v_sgn4 & 8) != 0, -vm3, vm3)
        acc3 += tl.dot(p_v, vm3)

    # Normalize partial accumulators and convert LSE back to natural log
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


@triton.jit
def _geokv_reduce_stage2_kernel(
    Part_O_ptr,      # [B * H_kv, NUM_SPLITS, G, D] fp32
    Part_LSE_ptr,    # [B * H_kv, NUM_SPLITS, G] fp32
    Q_mu_k_ptr,      # [B * H_kv, G] fp32 (constant <q, mu_k> * sm_scale)
    Out_ptr,         # [B * H_kv, G, D] fp32
    LSE_ptr,         # [B * H_kv, G] fp32
    stride_po_bh,
    stride_po_s,
    stride_po_g,
    stride_plse_bh,
    stride_plse_s,
    stride_out_bh,
    stride_out_g,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    HAS_MU_K: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // G
    g = pid % G

    offs_d = tl.arange(0, D)

    # First pass over splits: find max LSE
    m_max = -float("inf")
    for s in range(NUM_SPLITS):
        lse_s = tl.load(Part_LSE_ptr + bh * stride_plse_bh + s * stride_plse_s + g)
        m_max = tl.maximum(m_max, lse_s)

    # Second pass: stable weighted sum
    acc = tl.zeros([D], dtype=tl.float32)
    denom = 0.0
    for s in range(NUM_SPLITS):
        lse_s = tl.load(Part_LSE_ptr + bh * stride_plse_bh + s * stride_plse_s + g)
        valid = lse_s > -1e30
        w = tl.where(valid, tl.exp(lse_s - m_max), 0.0)
        o_s = tl.load(Part_O_ptr + bh * stride_po_bh + s * stride_po_s + g * stride_po_g + offs_d)
        acc += w * o_s
        denom += w

    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out = acc * inv_denom
    lse_total = tl.where(denom > 0.0, m_max + tl.log(denom), -float("inf"))
    if HAS_MU_K:
        c_k = tl.load(Q_mu_k_ptr + bh * G + g)
        lse_total = tl.where(denom > 0.0, lse_total + c_k, -float("inf"))

    tl.store(Out_ptr + bh * stride_out_bh + g * stride_out_g + offs_d, out)
    tl.store(LSE_ptr + bh * G + g, lse_total)


def choose_num_splits(batch_size: int, num_kv_heads: int, l_q: int, device: torch.device) -> int:
    """Adaptively pick Split-KV count to saturate SMs without launch/reduction overhead."""
    if l_q <= 256:
        return 1
    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    # Target ~2-3 CTAs per SM for latency hiding, capped by min 256 tokens/split and <= 64 splits
    bh = batch_size * num_kv_heads
    target_splits = max(1, (sm_count * 3 + bh - 1) // bh)
    max_by_len = max(1, l_q // 256)
    splits = min(target_splits, max_by_len, 64)
    # Round to clean power-of-2 or small multiple for autotune/compile cache efficiency
    for cand in (1, 2, 4, 8, 16, 32, 64):
        if splits <= cand:
            return cand
    return 64


def geokv_reduce_stage2_triton(
    part_o: torch.Tensor,
    part_lse: torch.Tensor,
    q_mu_k: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Stage 2 Split-KV reduction -> (o_rot_perm [B, H_kv, G, D] fp32, lse [B, H_kv, G] fp32)."""
    b, h_kv, num_splits, g, d = part_o.shape
    bh = b * h_kv
    part_o_f = part_o.view(bh, num_splits, g, d)
    part_lse_f = part_lse.view(bh, num_splits, g)
    out = torch.empty((bh, g, d), device=part_o.device, dtype=torch.float32)
    lse = torch.empty((bh, g), device=part_o.device, dtype=torch.float32)

    has_mu_k = q_mu_k is not None
    q_mu_k_flat = q_mu_k.contiguous().view(bh, g) if has_mu_k else lse  # dummy ptr if unused

    _geokv_reduce_stage2_kernel[(bh * g,)](
        part_o_f,
        part_lse_f,
        q_mu_k_flat,
        out,
        lse,
        part_o_f.stride(0),
        part_o_f.stride(1),
        part_o_f.stride(2),
        part_lse_f.stride(0),
        part_lse_f.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        G=g,
        D=d,
        HAS_MU_K=has_mu_k,
        num_warps=4,
    )
    return out.view(b, h_kv, g, d), lse.view(b, h_kv, g)


def geokv_decode_vq_triton(
    q_rot_perm: torch.Tensor,   # [B, H_kv, G, D] fp16/bf16
    k_a: torch.Tensor,          # [B, H_kv, L_cap, D//4] uint8
    k_b: torch.Tensor | None,   # [B, H_kv, L_cap, D//8] uint8 (None for vq_2b)
    k_scale: torch.Tensor,      # [B, H_kv, L_cap] fp16
    v_a: torch.Tensor,          # [B, H_kv, L_cap, D//4] uint8
    v_scale: torch.Tensor,      # [B, H_kv, L_cap] fp16
    cb_k_lanes: torch.Tensor,   # [4, 256] or [4, 16] fp16
    cb_v_lanes: torch.Tensor,   # [4, 16] fp16
    l_q: int,
    sm_scale: float,
    q_mu_k: torch.Tensor | None = None,
    k_is_2bit: bool = False,
    num_splits: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Split-KV Triton decode over quantized segment -> (o_rot_perm fp32, lse fp32)."""
    b, h_kv, g, d = q_rot_perm.shape
    bh = b * h_kv
    d4 = d // 4
    d8 = d // 8
    g_pad = max(16, 1 << (g - 1).bit_length())
    splits = choose_num_splits(b, h_kv, l_q, q_rot_perm.device) if num_splits is None else num_splits

    q_f = q_rot_perm.contiguous().view(bh, g, d)
    ka_f = k_a.view(bh, k_a.shape[2], d4)
    kb_f = ka_f if (k_is_2bit or k_b is None) else k_b.view(bh, k_b.shape[2], d8)
    ks_f = k_scale.view(bh, k_scale.shape[2])
    va_f = v_a.view(bh, v_a.shape[2], d4)
    vs_f = v_scale.view(bh, v_scale.shape[2])

    part_o = torch.empty((bh, splits, g, d), device=q_rot_perm.device, dtype=torch.float32)
    part_lse = torch.empty((bh, splits, g), device=q_rot_perm.device, dtype=torch.float32)

    sm_scale_log2 = float(sm_scale) * 1.4426950408889634

    _geokv_vq_stage1_kernel[(bh, splits)](
        q_f,
        ka_f,
        kb_f,
        ks_f,
        va_f,
        vs_f,
        cb_k_lanes,
        cb_v_lanes,
        part_o,
        part_lse,
        q_f.stride(0),
        q_f.stride(1),
        ka_f.stride(0),
        ka_f.stride(1),
        kb_f.stride(0),
        kb_f.stride(1),
        ks_f.stride(0),
        va_f.stride(0),
        va_f.stride(1),
        vs_f.stride(0),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        L_q=l_q,
        sm_scale_log2=sm_scale_log2,
        NUM_SPLITS=splits,
        G=g,
        G_PAD=g_pad,
        D4=d4,
        D8=d8,
        CB_K_STRIDE=int(cb_k_lanes.shape[1]),
        K_IS_2BIT=k_is_2bit,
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
