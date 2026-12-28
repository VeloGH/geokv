"""Paged GeoKV Stage-1 Fused Split-KV Triton Kernels for GeoKV-L4.

Extends GeoKV's 2-kernel fused Triton decode engine to O(1) circular Hot Rings,
NVMe Cold Pools, and mixed-tier/left-padded batched (`B > 1`) decoding with ZERO
edits to GeoKV v1 (`geokv/kernels/decode_fused.py`):

  - Supports ALL 5 GeoKV codecs: `bm`, `bp`, `vq`, `vq8`, `vq_2b`.
  - `@triton.autotune` across `BLOCK_N in {16, 32, 64, 128}` with compile-time
    scalar block-table specialization when `BLOCK_N == 16` (100% contiguous load!).
  - Direct CompiledKernel dispatch cache + per-layer `run_paged_fast_decode_plan`
    eliminating ~200us Triton Python dispatcher overhead on the decode hot path.
  - Exact `HAS_MASK` per-token global-index masking (`block_glob_starts`,
    `q_first_glob`, `valid_lens`) enforcing strict mathematical disjointness
    between `[BF16 sinks | NVMe cold | GPU hot ring | BF16 local]` even under
    arbitrary unaligned left-padding, right-padding, and mixed-tier batches!
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from ..kernels.decode_fused import (
    DeviceScratchPool,
    ScratchWorkspace,
    _DIRECT_STAGE2_CACHE,
    _EMPTY_DICT,
    _cache_compiled_entry,
    _current_stream_id,
    _dec_lm2_selp,
    _dec_lm3_shift,
    _geokv_stage2_fused_epilogue_kernel,
    _get_raw_stream,
    _is_stream_capturing,
    _load_q_rot_4lanes,
    _stride_tag,
    _triton_hooks_active,
    choose_num_splits,
)

# ---------------------------------------------------------------------------
# Direct CompiledKernel Fast-Path Cache for Paged Stage 1
# ---------------------------------------------------------------------------

_DIRECT_PAGED_STAGE1_CACHE: Dict[Tuple[Any, ...], Tuple[Any, Any, Any]] = {}
_PAGED_DIRECT_SUPPORTED: bool = True
_PAGED_CACHE_GEN: int = 0


def clear_paged_kernel_cache() -> None:
    global _PAGED_CACHE_GEN
    _DIRECT_PAGED_STAGE1_CACHE.clear()
    _PAGED_CACHE_GEN += 1


_PAGED_BM_CONFIGS = [
    triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
]

_PAGED_VQ_CONFIGS = [
    triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=1),
]


# ---------------------------------------------------------------------------
# KERNEL 1A: Paged BitMagic Stage 1 (`bm`)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_PAGED_BM_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("max_active_toks", "sm_scale_log2"))
def _geokv_paged_bm_stage1_kernel(
    Q_ptr,            # [BH, G, D] bf16
    S_k_ptr,          # [BH, D] bf16 (if HAS_S_K)
    Mat_ptr,          # [D, D] or [BH, D, D] bf16
    K_lo2_ptr,        # [BH, POOL_TOKS, D4] u8
    K_hi1_ptr,        # [BH, POOL_TOKS, D8] u8
    K_scale_ptr,      # [BH, POOL_TOKS] fp16
    V_code_ptr,       # [BH, POOL_TOKS, D4] u8
    V_scale_ptr,      # [BH, POOL_TOKS] fp16
    Block_table_ptr,  # [BH, MAX_BLKS] int32
    Block_glob_ptr,   # [BH, MAX_BLKS] int32 (if HAS_MASK: global token idx of slot 0 of block)
    Active_toks_ptr,  # [BH] int32
    Q_first_glob_ptr, # [B] int32 (if HAS_MASK: first valid quantized global token idx)
    Valid_ends_ptr,   # [B] int32 (if HAS_MASK: exclusive global valid end)
    Part_O_ptr,       # [BH, NUM_SPLITS, G, D] fp32
    Part_LSE_ptr,     # [BH, NUM_SPLITS, G] fp32
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_km_bh, stride_km_n,
    stride_kh_bh, stride_kh_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_bt_bh,
    stride_bg_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    max_active_toks,
    sm_scale_log2,
    V_C0: tl.constexpr,
    V_C1: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    head_end = tl.load(Active_toks_ptr + pid_bh)
    tps = tl.cdiv(tl.cdiv(max_active_toks, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = pid_s * tps
    split_end = tl.minimum((pid_s + 1) * tps, head_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        q_first_glob = tl.load(Q_first_glob_ptr + b_idx)
        valid_end_b = tl.load(Valid_ends_ptr + b_idx)
    else:
        q_first_glob = 0
        valid_end_b = 2147483647

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )
    q_sum = (
        tl.sum(q0.to(tl.float32), axis=1)
        + tl.sum(q1.to(tl.float32), axis=1)
        + tl.sum(q2.to(tl.float32), axis=1)
        + tl.sum(q3.to(tl.float32), axis=1)
    ) * 11.5

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    km_base = K_lo2_ptr + pid_bh * stride_km_bh
    kh_base = K_hi1_ptr + pid_bh * stride_kh_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    vc_base = V_code_ptr + pid_bh * stride_vc_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh
    bt_base = Block_table_ptr + pid_bh * stride_bt_bh
    bg_base = Block_glob_ptr + pid_bh * stride_bg_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        if BLOCK_N == 16:
            log_blk = start_n >> 4
            phys_blk = tl.load(bt_base + log_blk)
            phys_tok = (phys_blk << 4) + tl.arange(0, 16)
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk) + tl.arange(0, 16)
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)
        else:
            log_blk = offs_n >> 4
            in_blk = offs_n & 15
            phys_blk = tl.load(bt_base + log_blk, mask=mask_n, other=0)
            phys_tok = (phys_blk << 4) + in_blk
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk, mask=mask_n, other=0) + in_blk
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)

        km = tl.load(km_base + phys_tok[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        ksg = tl.load(kh_base + phys_tok[:, None] * stride_kh_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)

        k0 = (0x4100 | ((km & 3) << 4) | ((s4 & 1) << 6)).to(tl.bfloat16, bitcast=True)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = (0x4100 | ((km & 12) << 2) | ((s4 & 2) << 5)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = (0x4100 | (km & 48) | ((s4 & 4) << 4)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = (0x4100 | ((km & 192) >> 2) | ((s4 & 8) << 3)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q3, tl.trans(k3))

        qk = (qk - q_sum[:, None]) * (ks[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        if HAS_MASK:
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        else:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + phys_tok[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_selp(vc & 3, V_C0, V_C1))
        acc1 += tl.dot(p_v, _dec_lm2_selp((vc >> 2) & 3, V_C0, V_C1))
        acc2 += tl.dot(p_v, _dec_lm2_selp((vc >> 4) & 3, V_C0, V_C1))
        acc3 += tl.dot(p_v, _dec_lm2_selp((vc >> 6) & 3, V_C0, V_C1))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1B: Paged Shift-LM Stage 1 (`bp`)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_PAGED_BM_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("max_active_toks", "sm_scale_log2"))
def _geokv_paged_bp_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_mag_ptr,
    K_sgn_ptr,
    K_scale_ptr,
    V_code_ptr,
    V_scale_ptr,
    Block_table_ptr,
    Block_glob_ptr,
    Active_toks_ptr,
    Q_first_glob_ptr,
    Valid_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_km_bh, stride_km_n,
    stride_ksg_bh, stride_ksg_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_bt_bh,
    stride_bg_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    max_active_toks,
    sm_scale_log2,
    KC_LO: tl.constexpr,
    KC_HI: tl.constexpr,
    V_C0: tl.constexpr,
    V_C1: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    head_end = tl.load(Active_toks_ptr + pid_bh)
    tps = tl.cdiv(tl.cdiv(max_active_toks, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = pid_s * tps
    split_end = tl.minimum((pid_s + 1) * tps, head_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        q_first_glob = tl.load(Q_first_glob_ptr + b_idx)
        valid_end_b = tl.load(Valid_ends_ptr + b_idx)
    else:
        q_first_glob = 0
        valid_end_b = 2147483647

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    km_base = K_mag_ptr + pid_bh * stride_km_bh
    ksg_base = K_sgn_ptr + pid_bh * stride_ksg_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    vc_base = V_code_ptr + pid_bh * stride_vc_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh
    bt_base = Block_table_ptr + pid_bh * stride_bt_bh
    bg_base = Block_glob_ptr + pid_bh * stride_bg_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        if BLOCK_N == 16:
            log_blk = start_n >> 4
            phys_blk = tl.load(bt_base + log_blk)
            phys_tok = (phys_blk << 4) + tl.arange(0, 16)
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk) + tl.arange(0, 16)
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)
        else:
            log_blk = offs_n >> 4
            in_blk = offs_n & 15
            phys_blk = tl.load(bt_base + log_blk, mask=mask_n, other=0)
            phys_tok = (phys_blk << 4) + in_blk
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk, mask=mask_n, other=0) + in_blk
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)

        km = tl.load(km_base + phys_tok[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint32)
        ksg = tl.load(ksg_base + phys_tok[:, None] * stride_ksg_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)

        k0 = _dec_lm3_shift(km & 3, (s4 & 1) << 15, KC_LO, KC_HI)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = _dec_lm3_shift((km >> 2) & 3, (s4 & 2) << 14, KC_LO, KC_HI)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = _dec_lm3_shift((km >> 4) & 3, (s4 & 4) << 13, KC_LO, KC_HI)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = _dec_lm3_shift((km >> 6) & 3, (s4 & 8) << 12, KC_LO, KC_HI)
        qk += tl.dot(q3, tl.trans(k3))

        qk = qk * (ks[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        if HAS_MASK:
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        else:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + phys_tok[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_selp(vc & 3, V_C0, V_C1))
        acc1 += tl.dot(p_v, _dec_lm2_selp((vc >> 2) & 3, V_C0, V_C1))
        acc2 += tl.dot(p_v, _dec_lm2_selp((vc >> 4) & 3, V_C0, V_C1))
        acc3 += tl.dot(p_v, _dec_lm2_selp((vc >> 6) & 3, V_C0, V_C1))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1C: Paged Dual-Lane VQ Stage 1 (`vq` and `vq_2b`)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_PAGED_VQ_CONFIGS, key=["D4_PAD", "G_PAD", "K_IS_2BIT", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("max_active_toks", "sm_scale_log2"))
def _geokv_paged_vq_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    Block_table_ptr,
    Block_glob_ptr,
    Active_toks_ptr,
    Q_first_glob_ptr,
    Valid_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vs_bh,
    stride_bt_bh,
    stride_bg_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    max_active_toks,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    K_IS_2BIT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    head_end = tl.load(Active_toks_ptr + pid_bh)
    tps = tl.cdiv(tl.cdiv(max_active_toks, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = pid_s * tps
    split_end = tl.minimum((pid_s + 1) * tps, head_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        q_first_glob = tl.load(Q_first_glob_ptr + b_idx)
        valid_end_b = tl.load(Valid_ends_ptr + b_idx)
    else:
        q_first_glob = 0
        valid_end_b = 2147483647

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    ka_base = K_a_ptr + pid_bh * stride_ka_bh
    kb_base = K_b_ptr + pid_bh * stride_kb_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    va_base = V_a_ptr + pid_bh * stride_va_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh
    bt_base = Block_table_ptr + pid_bh * stride_bt_bh
    bg_base = Block_glob_ptr + pid_bh * stride_bg_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        if BLOCK_N == 16:
            log_blk = start_n >> 4
            phys_blk = tl.load(bt_base + log_blk)
            phys_tok = (phys_blk << 4) + tl.arange(0, 16)
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk) + tl.arange(0, 16)
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)
        else:
            log_blk = offs_n >> 4
            in_blk = offs_n & 15
            phys_blk = tl.load(bt_base + log_blk, mask=mask_n, other=0)
            phys_tok = (phys_blk << 4) + in_blk
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk, mask=mask_n, other=0) + in_blk
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)

        k_idx = tl.load(ka_base + phys_tok[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        k_scale = tl.load(ks_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)

        if K_IS_2BIT:
            u01 = tl.load(CB_K01_ptr + k_idx)
            u23 = tl.load(CB_K23_ptr + k_idx)
        else:
            kb = tl.load(kb_base + phys_tok[:, None] * stride_kb_n + offs_d8[None, :],
                         mask=mask_n[:, None] & mask_d8[None, :], other=0)
            sgn4 = tl.interleave(kb & 0x0F, kb >> 4).to(tl.uint32)
            u01 = tl.load(CB_K01_ptr + k_idx) ^ (((sgn4 & 1) << 15) | ((sgn4 & 2) << 30))
            u23 = tl.load(CB_K23_ptr + k_idx) ^ (((sgn4 & 4) << 13) | ((sgn4 & 8) << 28))

        km0 = (u01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        km1 = (u01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        qk = tl.dot(q0, tl.trans(km0))
        qk += tl.dot(q1, tl.trans(km1))

        km2 = (u23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        km3 = (u23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q2, tl.trans(km2))
        qk += tl.dot(q3, tl.trans(km3))

        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        if HAS_MASK:
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        else:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + phys_tok[:, None] * stride_va_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        v_scale = tl.load(vs_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        v01 = tl.load(CB_V01_ptr + v_idx)
        acc0 += tl.dot(p_v, (v01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        acc1 += tl.dot(p_v, (v01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        v23 = tl.load(CB_V23_ptr + v_idx)
        acc2 += tl.dot(p_v, (v23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        acc3 += tl.dot(p_v, (v23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1D: Paged SF-VQ8 Stage 1 (`vq8`)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_PAGED_VQ_CONFIGS, key=["D4_PAD", "D8_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("max_active_toks", "sm_scale_log2"))
def _geokv_paged_vq8_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,
    V_b_ptr,
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    CB_V45_ptr,
    CB_V67_ptr,
    Block_table_ptr,
    Block_glob_ptr,
    Active_toks_ptr,
    Q_first_glob_ptr,
    Valid_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vb_bh, stride_vb_n,
    stride_vs_bh,
    stride_bt_bh,
    stride_bg_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    max_active_toks,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    D8_DOT_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    head_end = tl.load(Active_toks_ptr + pid_bh)
    tps = tl.cdiv(tl.cdiv(max_active_toks, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = pid_s * tps
    split_end = tl.minimum((pid_s + 1) * tps, head_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    offs_d8d = tl.arange(0, D8_DOT_PAD)
    mask_d8d = offs_d8d < D8

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        q_first_glob = tl.load(Q_first_glob_ptr + b_idx)
        valid_end_b = tl.load(Valid_ends_ptr + b_idx)
    else:
        q_first_glob = 0
        valid_end_b = 2147483647

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    a0e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a1e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a2e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a3e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a0o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a1o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a2o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a3o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)

    ka_base = K_a_ptr + pid_bh * stride_ka_bh
    kb_base = K_b_ptr + pid_bh * stride_kb_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    va_base = V_a_ptr + pid_bh * stride_va_bh
    vb_base = V_b_ptr + pid_bh * stride_vb_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh
    bt_base = Block_table_ptr + pid_bh * stride_bt_bh
    bg_base = Block_glob_ptr + pid_bh * stride_bg_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        if BLOCK_N == 16:
            log_blk = start_n >> 4
            phys_blk = tl.load(bt_base + log_blk)
            phys_tok = (phys_blk << 4) + tl.arange(0, 16)
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk) + tl.arange(0, 16)
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)
        else:
            log_blk = offs_n >> 4
            in_blk = offs_n & 15
            phys_blk = tl.load(bt_base + log_blk, mask=mask_n, other=0)
            phys_tok = (phys_blk << 4) + in_blk
            if HAS_MASK:
                glob_t = tl.load(bg_base + log_blk, mask=mask_n, other=0) + in_blk
                mask_n = mask_n & (glob_t >= q_first_glob) & (glob_t < valid_end_b)

        k_idx = tl.load(ka_base + phys_tok[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        kb = tl.load(kb_base + phys_tok[:, None] * stride_kb_n + offs_d8[None, :],
                     mask=mask_n[:, None] & mask_d8[None, :], other=0)
        k_scale = tl.load(ks_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)
        sgn4 = tl.interleave(kb & 0x0F, kb >> 4).to(tl.uint32)

        u01 = tl.load(CB_K01_ptr + k_idx) ^ (((sgn4 & 1) << 15) | ((sgn4 & 2) << 30))
        u23 = tl.load(CB_K23_ptr + k_idx) ^ (((sgn4 & 4) << 13) | ((sgn4 & 8) << 28))
        qk = tl.dot(q0, tl.trans((u01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q1, tl.trans((u01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q2, tl.trans((u23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q3, tl.trans((u23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)))

        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        if HAS_MASK:
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        else:
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        a0e *= alpha[:, None]; a1e *= alpha[:, None]; a2e *= alpha[:, None]; a3e *= alpha[:, None]
        a0o *= alpha[:, None]; a1o *= alpha[:, None]; a2o *= alpha[:, None]; a3o *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + phys_tok[:, None] * stride_va_n + offs_d8d[None, :],
                        mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.int32)
        vb = tl.load(vb_base + phys_tok[:, None] * stride_vb_n + offs_d8d[None, :],
                     mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.uint32)
        v_scale = tl.load(vs_base + phys_tok, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        v01 = tl.load(CB_V01_ptr + v_idx) ^ (((vb & 1) << 15) | ((vb & 2) << 30))
        v23 = tl.load(CB_V23_ptr + v_idx) ^ (((vb & 4) << 13) | ((vb & 8) << 28))
        v45 = tl.load(CB_V45_ptr + v_idx) ^ (((vb & 16) << 11) | ((vb & 32) << 26))
        v67 = tl.load(CB_V67_ptr + v_idx) ^ (((vb & 64) << 9) | ((vb & 128) << 24))

        a0e += tl.dot(p_v, (v01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a1e += tl.dot(p_v, (v01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a2e += tl.dot(p_v, (v23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a3e += tl.dot(p_v, (v23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a0o += tl.dot(p_v, (v45 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a1o += tl.dot(p_v, (v45 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a2o += tl.dot(p_v, (v67 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a3o += tl.dot(p_v, (v67 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)

    offs_2d8 = tl.arange(0, 2 * D8_DOT_PAD)
    m_g2d8 = mask_g[:, None] & (offs_2d8[None, :] < D4)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_2d8)[None, :], tl.interleave(a0e, a0o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (1 * D4 + offs_2d8)[None, :], tl.interleave(a1e, a1o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (2 * D4 + offs_2d8)[None, :], tl.interleave(a2e, a2o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (3 * D4 + offs_2d8)[None, :], tl.interleave(a3e, a3o) * inv_l[:, None], mask=m_g2d8)


# ---------------------------------------------------------------------------
# Unified Direct-Dispatched Paged Stage 1 + GeoKV v1 Stage 2 Epilogue
# ---------------------------------------------------------------------------

@torch.no_grad()
def geokv_paged_fused_decode_e2e(
    q_g: torch.Tensor,              # [B, H_kv, G, D] bf16
    codec: str,
    assets,                         # SharedGPUAssets
    transform,                      # Optional[LayerTransformTorch]
    k_a: torch.Tensor,              # [BH, POOL_TOKS, D4] u8
    k_b: Optional[torch.Tensor],    # [BH, POOL_TOKS, D8] u8 or None
    k_scale: torch.Tensor,          # [BH, POOL_TOKS] fp16
    v_a: torch.Tensor,              # [BH, POOL_TOKS, D4 or D8] u8
    v_scale: torch.Tensor,          # [BH, POOL_TOKS] fp16
    block_table: torch.Tensor,      # [BH, MAX_ACTIVE_BLKS] int32
    active_toks: torch.Tensor,      # [BH] int32
    max_active_toks: int,
    unquant_k: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    unquant_v: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    sink_len: int,
    logical_quant_len: int,
    local_len: int,
    sm_scale: float,
    num_splits: Optional[int] = None,
    pad_lens: Optional[torch.Tensor] = None,
    valid_lens: Optional[torch.Tensor] = None,
    sink_offsets: Optional[torch.Tensor] = None,
    block_glob_starts: Optional[torch.Tensor] = None,  # [BH, MAX_ACTIVE_BLKS] int32 (required if masked)
    v_b: Optional[torch.Tensor] = None,                # [BH, POOL_TOKS, D8] u8 (vq8 only)
    workspace: Optional[ScratchWorkspace] = None,      # optional explicit isolated scratch workspace
    scratch_ptrs_out: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """2-kernel Paged Stage-1 + GeoKV Stage-2 fused epilogue -> [B, H_kv, G, D] bf16."""
    global _PAGED_DIRECT_SUPPORTED

    b, h_kv, g, d = q_g.shape
    bh = b * h_kv
    device = q_g.device
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    d4 = d >> 2
    d8 = d >> 3
    d_pad = 1 << (d - 1).bit_length()
    d4_pad = max(16, 1 << (d4 - 1).bit_length())
    d8_pad = d4_pad >> 1
    g_pad = max(16, 1 << (g - 1).bit_length())

    q_f = (q_g if (q_g.dtype == torch.bfloat16 and q_g.is_contiguous()) else q_g.to(torch.bfloat16).contiguous()).view(bh, g, d)
    out = torch.empty((bh, g, d), device=device, dtype=torch.bfloat16)

    l_u = sink_len + local_len
    has_unquant = l_u > 0 and unquant_k is not None and unquant_v is not None
    has_quant = max_active_toks > 0 and transform is not None
    has_mask = pad_lens is not None or valid_lens is not None
    has_sink_offs = has_mask and (sink_offsets is not None)

    sm_scale_f = float(sm_scale)
    sm_log2 = sm_scale_f * 1.4426950408889634
    use_direct = _PAGED_DIRECT_SUPPORTED and (not _triton_hooks_active())
    stream = _get_raw_stream(device, dev_idx) if use_direct else 0

    if has_mask:
        pad_t = (
            pad_lens.to(device=device, dtype=torch.int32).contiguous()
            if pad_lens is not None
            else torch.zeros((b,), device=device, dtype=torch.int32)
        )
        total_len = sink_len + logical_quant_len + local_len
        valid_t = (
            valid_lens.to(device=device, dtype=torch.int32).contiguous()
            if valid_lens is not None
            else torch.full((b,), total_len, device=device, dtype=torch.int32)
        )
        sink_off_t = (
            sink_offsets.to(device=device, dtype=torch.int32).contiguous()
            if sink_offsets is not None
            else pad_t
        )
        if has_sink_offs:
            q_first_glob = torch.maximum(pad_t, sink_off_t + sink_len).contiguous()
        else:
            q_first_glob = torch.maximum(pad_t, torch.full_like(pad_t, sink_len)).contiguous()
    else:
        pad_t = q_f
        valid_t = q_f
        sink_off_t = q_f
        q_first_glob = q_f

    ku_f = unquant_k.view(bh, unquant_k.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]
    vu_f = unquant_v.view(bh, unquant_v.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]

    if not has_quant:
        qs0, qs1 = q_f.stride(0), q_f.stride(1)
        kus0 = ku_f.stride(0) if has_unquant else 0
        kus1 = ku_f.stride(1) if has_unquant else 0
        os0, os1 = out.stride(0), out.stride(1)
        _geokv_stage2_fused_epilogue_kernel[(bh,)](
            q_f, q_f, q_f, q_f, q_f, q_f, q_f,
            ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
            qs0, qs1, 0, 0, 0, 0, 0, 0, 0, 0, kus0, kus1, os0, os1,
            l_u, sink_len, 0, sm_scale_f, sm_log2,
            H_KV=h_kv, NUM_SPLITS=1, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
            HAS_QUANT=False, PER_HEAD_OUT_MAT=False, HAS_MU_K=False, HAS_S_V=False,
            HAS_MU_V=False, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
            HAS_SINK_OFFSETS=has_sink_offs,
            num_warps=4,
        )
        return out.view(b, h_kv, g, d)

    splits = choose_num_splits(b, h_kv, max_active_toks, device) if num_splits is None else int(num_splits)
    pool = DeviceScratchPool.get(device)
    part_o, part_lse = pool.get_buffers(bh, splits, g, d, workspace=workspace)
    if scratch_ptrs_out is not None:
        scratch_ptrs_out.append((int(part_o.data_ptr()), int(part_lse.data_ptr())))

    is_matrix = transform.mode in ("geom_kv", "geom_qkv")
    if is_matrix:
        q_mat = transform.m_k_q_perm.view(bh, d, d).transpose(1, 2)
        out_mat = transform.m_v_out_perm.view(bh, d, d).transpose(1, 2)
        has_sk = False
        sk_f = q_f
        has_sv = False
        sv_f = q_f
    else:
        q_mat = assets.r_perm_bf16_t
        out_mat = assets.r_perm_bf16
        has_sk = transform.s_k is not None
        sk_f = transform.s_k.contiguous().view(bh, d) if has_sk else q_f
        has_sv = transform.s_v is not None
        sv_f = transform.s_v.contiguous().view(bh, d) if has_sv else q_f

    qm_s0 = q_mat.stride(0) if is_matrix else 0
    qm_s1 = q_mat.stride(1) if is_matrix else q_mat.stride(0)
    qm_s2 = q_mat.stride(2) if is_matrix else q_mat.stride(1)

    bt = block_table if block_table.is_contiguous() else block_table.contiguous()
    if has_mask:
        assert block_glob_starts is not None, "block_glob_starts required when pad_lens or valid_lens is set"
        bg = block_glob_starts if block_glob_starts.is_contiguous() else block_glob_starts.contiguous()
        bgs0 = bg.stride(0)
    else:
        bg = bt
        bgs0 = bt.stride(0)
    at = active_toks if (active_toks.dtype == torch.int32 and active_toks.is_contiguous()) else active_toks.to(device=device, dtype=torch.int32).contiguous()

    l_bucket = 0 if max_active_toks < 2048 else (1 if max_active_toks < 8192 else 2)
    qs0, qs1 = q_f.stride(0), q_f.stride(1)
    kas0, kas1 = k_a.stride(0), k_a.stride(1)
    kss0 = k_scale.stride(0)
    vss0 = v_scale.stride(0)
    bts0 = bt.stride(0)
    pos0, pos1, pos2 = part_o.stride(0), part_o.stride(1), part_o.stride(2)
    plses0, plses1 = part_lse.stride(0), part_lse.stride(1)

    # 1. Paged Stage 1 (with Direct CompiledKernel fast path!)
    if codec == "bm" or codec == "bp":
        assert k_b is not None
        kbs0, kbs1 = k_b.stride(0), k_b.stride(1)
        vas0, vas1 = v_a.stride(0), v_a.stride(1)
        ptrs1_ok = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | k_a.data_ptr() | k_b.data_ptr()
              | k_scale.data_ptr() | v_a.data_ptr() | v_scale.data_ptr() | bt.data_ptr() | bg.data_ptr()
              | at.data_ptr() | q_first_glob.data_ptr() | valid_t.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, has_mask, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bgs0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key) if ptrs1_ok else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, _EMPTY_DICT, None, None,
                    q_f, sk_f, q_mat, k_a, k_b, k_scale, v_a, v_scale,
                    bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                    max_active_toks, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _PAGED_DIRECT_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            if codec == "bm":
                c1 = _geokv_paged_bm_stage1_kernel[(bh, splits)](
                    q_f, sk_f, q_mat, k_a, k_b, k_scale, v_a, v_scale,
                    bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                    max_active_toks, sm_log2,
                    V_C0=assets.lm2_c0_u16, V_C1=assets.lm2_c1_u16,
                    H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                    D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                    HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
                )
            else:
                c1 = _geokv_paged_bp_stage1_kernel[(bh, splits)](
                    q_f, sk_f, q_mat, k_a, k_b, k_scale, v_a, v_scale,
                    bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                    max_active_toks, sm_log2,
                    KC_LO=assets.bp_kc_lo_u32, KC_HI=assets.bp_kc_hi_u32,
                    V_C0=assets.lm2_c0_u16, V_C1=assets.lm2_c1_u16,
                    H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                    D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                    HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
                )
            if ptrs1_ok:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_PAGED_STAGE1_CACHE[s1_key] = entry
    elif codec in ("vq", "vq_2b"):
        tabs = assets.get_decode_tables(codec)
        k_is_2b = codec == "vq_2b"
        kb_f = k_a if (k_is_2b or k_b is None) else k_b
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = v_a.stride(0), v_a.stride(1)
        cb_k01, cb_k23, cb_v01, cb_v23 = tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"]
        ptrs1_ok = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | k_a.data_ptr() | kb_f.data_ptr()
              | k_scale.data_ptr() | v_a.data_ptr() | v_scale.data_ptr()
              | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr() | cb_v23.data_ptr()
              | bt.data_ptr() | bg.data_ptr() | at.data_ptr() | q_first_glob.data_ptr() | valid_t.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, k_is_2b, has_mask, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bgs0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key) if ptrs1_ok else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, _EMPTY_DICT, None, None,
                    q_f, sk_f, q_mat, k_a, kb_f, k_scale, v_a, v_scale,
                    cb_k01, cb_k23, cb_v01, cb_v23,
                    bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                    max_active_toks, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _PAGED_DIRECT_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            c1 = _geokv_paged_vq_stage1_kernel[(bh, splits)](
                q_f, sk_f, q_mat, k_a, kb_f, k_scale, v_a, v_scale,
                cb_k01, cb_k23, cb_v01, cb_v23,
                bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                vas0, vas1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                max_active_toks, sm_log2,
                H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, K_IS_2BIT=k_is_2b,
                HAS_MASK=has_mask, L_BUCKET=l_bucket,
            )
            if ptrs1_ok:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_PAGED_STAGE1_CACHE[s1_key] = entry
    elif codec == "vq8":
        assert k_b is not None and v_b is not None
        tabs = assets.get_decode_tables("vq8")
        d8_dot_pad = max(16, d8_pad)
        kbs0, kbs1 = k_b.stride(0), k_b.stride(1)
        vas0, vas1 = v_a.stride(0), v_a.stride(1)
        vbs0, vbs1 = v_b.stride(0), v_b.stride(1)
        cb_k01, cb_k23 = tabs["k01"], tabs["k23"]
        cb_v01, cb_v23, cb_v45, cb_v67 = tabs["v01"], tabs["v23"], tabs["v45"], tabs["v67"]
        ptrs1_ok = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | k_a.data_ptr() | k_b.data_ptr()
              | k_scale.data_ptr() | v_a.data_ptr() | v_b.data_ptr() | v_scale.data_ptr()
              | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr() | cb_v23.data_ptr()
              | cb_v45.data_ptr() | cb_v67.data_ptr()
              | bt.data_ptr() | bg.data_ptr() | at.data_ptr() | q_first_glob.data_ptr() | valid_t.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad, d8_dot_pad,
            has_sk, is_matrix, has_mask, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vbs0), _stride_tag(vbs1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bgs0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key) if ptrs1_ok else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, _EMPTY_DICT, None, None,
                    q_f, sk_f, q_mat, k_a, k_b, k_scale, v_a, v_b, v_scale,
                    cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67,
                    bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vbs0, vbs1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                    max_active_toks, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _PAGED_DIRECT_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            c1 = _geokv_paged_vq8_stage1_kernel[(bh, splits)](
                q_f, sk_f, q_mat, k_a, k_b, k_scale, v_a, v_b, v_scale,
                cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67,
                bt, bg, at, q_first_glob, valid_t, part_o, part_lse,
                qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                vas0, vas1, vbs0, vbs1, vss0, bts0, bgs0, pos0, pos1, pos2, plses0, plses1,
                max_active_toks, sm_log2,
                H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad, D8_DOT_PAD=d8_dot_pad,
                HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
            )
            if ptrs1_ok:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_PAGED_STAGE1_CACHE[s1_key] = entry
    else:
        raise ValueError(f"Unsupported codec for Paged Stage 1: {codec}")

    # 2. Exact GeoKV v1 Stage 2 Fused Epilogue (also Direct CompiledKernel fast-pathed!)
    has_muk = transform.mu_k is not None
    muk_f = transform.mu_k.contiguous().view(bh, d) if has_muk else q_f
    has_muv = transform.mu_v is not None
    muv_f = transform.mu_v.contiguous().view(bh, d) if has_muv else q_f

    oms0 = out_mat.stride(0) if is_matrix else 0
    oms1 = out_mat.stride(1) if is_matrix else out_mat.stride(0)
    oms2 = out_mat.stride(2) if is_matrix else out_mat.stride(1)
    kus0 = ku_f.stride(0) if has_unquant else 0
    kus1 = ku_f.stride(1) if has_unquant else 0
    os0, os1 = out.stride(0), out.stride(1)

    ptrs2_ok = use_direct and (
        ((q_f.data_ptr() | part_o.data_ptr() | part_lse.data_ptr() | out_mat.data_ptr()
          | muk_f.data_ptr() | sv_f.data_ptr() | muv_f.data_ptr() | ku_f.data_ptr() | vu_f.data_ptr()
          | pad_t.data_ptr() | valid_t.data_ptr() | sink_off_t.data_ptr() | out.data_ptr()) & 15) == 0
    )
    s2_key = (
        dev_idx, q_f.dtype, h_kv, splits, g, g_pad, d, d_pad,
        True, is_matrix, has_muk, has_sv, has_muv, has_unquant, has_mask, has_sink_offs,
        _stride_tag(qs0), _stride_tag(qs1), _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2),
        _stride_tag(plses0), _stride_tag(plses1), _stride_tag(oms0), _stride_tag(oms1), _stride_tag(oms2),
        _stride_tag(kus0), _stride_tag(kus1), _stride_tag(os0), _stride_tag(os1),
    )
    cached2 = _DIRECT_STAGE2_CACHE.get(s2_key) if ptrs2_ok else None
    dispatched2 = False
    if cached2 is not None:
        try:
            k_run, k_fn, k_meta = cached2
            k_run(
                bh, 1, 1, stream, k_fn, k_meta, _EMPTY_DICT, None, None,
                q_f, part_o, part_lse, out_mat, muk_f, sv_f, muv_f,
                ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
                qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2,
                kus0, kus1, os0, os1,
                l_u, sink_len, logical_quant_len, sm_scale_f, sm_log2,
            )
            dispatched2 = True
        except TypeError:
            _PAGED_DIRECT_SUPPORTED = False
    if not dispatched2:
        c2 = _geokv_stage2_fused_epilogue_kernel[(bh,)](
            q_f, part_o, part_lse, out_mat, muk_f, sv_f, muv_f,
            ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
            qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2,
            kus0, kus1, os0, os1,
            l_u, sink_len, logical_quant_len, sm_scale_f, sm_log2,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
            HAS_QUANT=True, PER_HEAD_OUT_MAT=is_matrix, HAS_MU_K=has_muk, HAS_S_V=has_sv,
            HAS_MU_V=has_muv, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
            HAS_SINK_OFFSETS=has_sink_offs,
            num_warps=4,
        )
        if ptrs2_ok:
            entry = _cache_compiled_entry(c2)
            if entry is not None:
                _DIRECT_STAGE2_CACHE[s2_key] = entry

    if workspace is not None:
        workspace.record_usage()

    return out.view(b, h_kv, g, d)


# ---------------------------------------------------------------------------
# Zero-Overhead Per-Layer Cached Launch Plan for Unmasked Tier-2 Hot Path
# ---------------------------------------------------------------------------

def try_build_paged_fast_decode_plan(
    lc: Any,
    g: int,
    splits: int,
    l_bucket: int,
    has_unquant: bool,
    workspace: Optional[ScratchWorkspace] = None,
) -> Optional[Tuple[Any, ...]]:
    """Build a zero-churn per-layer launch plan for Tier-2 unmasked decode (~20us Python overhead).

    Plans are bound to `(stream_id, workspace_id)` and are NEVER built during CUDA Graph
    capture (capture uses graph-private pool buffers via direct dispatch).
    """
    if not _PAGED_DIRECT_SUPPORTED or _triton_hooks_active():
        return None
    if _is_stream_capturing(lc.device):
        return None
    if lc.transform is None or lc.pool_ka is None or lc.pool_va is None:
        return None
    if lc.pool_ks is None or lc.pool_vs is None or lc.block_table is None or lc.active_toks is None:
        return None

    b = lc.batch_size
    h_kv = lc.num_kv_heads
    d = lc.head_dim
    bh = b * h_kv
    d4 = d >> 2
    d8 = d >> 3
    d_pad = 1 << (d - 1).bit_length()
    d4_pad = max(16, 1 << (d4 - 1).bit_length())
    d8_pad = d4_pad >> 1
    g_pad = max(16, 1 << (g - 1).bit_length())
    dev_idx = lc._dev_idx
    pool = DeviceScratchPool.get(lc.device)
    stream_id = _current_stream_id(lc.device)
    ws = pool.get_workspace(stream_id=stream_id, workspace=workspace)
    part_o, part_lse = ws.get_buffers(bh, splits, g, d)
    raw_po = ws._part_o
    raw_plse = ws._part_lse

    tf = lc.transform
    assets = lc.assets
    codec = lc.config.codec
    is_matrix = tf.mode in ("geom_kv", "geom_qkv")
    if is_matrix:
        if tf.m_k_q_perm is None or tf.m_v_out_perm is None:
            return None
        q_mat = tf.m_k_q_perm.view(bh, d, d).transpose(1, 2)
        out_mat = tf.m_v_out_perm.view(bh, d, d).transpose(1, 2)
        has_sk = False
        sk_f = None
        has_sv = False
        sv_f = None
    else:
        q_mat = assets.r_perm_bf16_t
        out_mat = assets.r_perm_bf16
        has_sk = tf.s_k is not None
        sk_f = tf.s_k.contiguous().view(bh, d) if has_sk else None
        has_sv = tf.s_v is not None
        sv_f = tf.s_v.contiguous().view(bh, d) if has_sv else None

    has_muk = tf.mu_k is not None
    muk_f = tf.mu_k.contiguous().view(bh, d) if has_muk else None
    has_muv = tf.mu_v is not None
    muv_f = tf.mu_v.contiguous().view(bh, d) if has_muv else None

    ku_f = lc.unquant_k.view(bh, lc.unquant_k.shape[2], d) if (has_unquant and lc.unquant_k is not None) else None
    vu_f = lc.unquant_v.view(bh, lc.unquant_v.shape[2], d) if (has_unquant and lc.unquant_v is not None) else None

    pool_toks = lc.pool_blocks * lc.l4_config.block_size
    ka_f = lc.pool_ka.view(bh, pool_toks, d4)
    ks_f = lc.pool_ks.view(bh, pool_toks)
    vs_f = lc.pool_vs.view(bh, pool_toks)
    bt = lc.block_table
    at = lc.active_toks

    qs0, qs1 = g * d, d
    os0, os1 = g * d, d
    qm_s0 = q_mat.stride(0) if is_matrix else 0
    qm_s1 = q_mat.stride(1) if is_matrix else q_mat.stride(0)
    qm_s2 = q_mat.stride(2) if is_matrix else q_mat.stride(1)
    oms0 = out_mat.stride(0) if is_matrix else 0
    oms1 = out_mat.stride(1) if is_matrix else out_mat.stride(0)
    oms2 = out_mat.stride(2) if is_matrix else out_mat.stride(1)
    kus0 = ku_f.stride(0) if ku_f is not None else 0
    kus1 = ku_f.stride(1) if ku_f is not None else 0
    kas0, kas1 = ka_f.stride(0), ka_f.stride(1)
    kss0 = ks_f.stride(0)
    vss0 = vs_f.stride(0)
    bts0 = bt.stride(0)
    pos0, pos1, pos2 = part_o.stride(0), part_o.stride(1), part_o.stride(2)
    plses0, plses1 = part_lse.stride(0), part_lse.stride(1)

    ptr_or = (
        q_mat.data_ptr() | out_mat.data_ptr() | ka_f.data_ptr() | ks_f.data_ptr()
        | vs_f.data_ptr() | bt.data_ptr() | at.data_ptr() | part_o.data_ptr() | part_lse.data_ptr()
    )
    for t_opt in (sk_f, sv_f, muk_f, muv_f, ku_f, vu_f):
        if t_opt is not None:
            ptr_or |= t_opt.data_ptr()

    if codec in ("bm", "bp"):
        if lc.pool_kb is None:
            return None
        kb_f = lc.pool_kb.view(bh, pool_toks, d8)
        va_f = lc.pool_va.view(bh, pool_toks, d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        ptr_or |= kb_f.data_ptr() | va_f.data_ptr()
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, False, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bts0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 0
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vs_f, bt, at, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0, bts0, bts0, pos0, pos1, pos2, plses0, plses1)
    elif codec in ("vq", "vq_2b"):
        tabs = assets.get_decode_tables(codec)
        k_is_2b = codec == "vq_2b"
        kb_f = ka_f if (k_is_2b or lc.pool_kb is None) else lc.pool_kb.view(bh, pool_toks, d8)
        va_f = lc.pool_va.view(bh, pool_toks, d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        cb_k01, cb_k23, cb_v01, cb_v23 = tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"]
        ptr_or |= kb_f.data_ptr() | va_f.data_ptr() | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr() | cb_v23.data_ptr()
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, k_is_2b, False, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bts0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 1
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, bt, at, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0, bts0, bts0, pos0, pos1, pos2, plses0, plses1)
    elif codec == "vq8":
        if lc.pool_kb is None or lc.pool_vb is None:
            return None
        tabs = assets.get_decode_tables("vq8")
        kb_f = lc.pool_kb.view(bh, pool_toks, d8)
        va_f = lc.pool_va.view(bh, pool_toks, d8)
        vb_f = lc.pool_vb.view(bh, pool_toks, d8)
        d8_dot_pad = max(16, d8_pad)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        vbs0, vbs1 = vb_f.stride(0), vb_f.stride(1)
        cb_k01, cb_k23 = tabs["k01"], tabs["k23"]
        cb_v01, cb_v23, cb_v45, cb_v67 = tabs["v01"], tabs["v23"], tabs["v45"], tabs["v67"]
        ptr_or |= (
            kb_f.data_ptr() | va_f.data_ptr() | vb_f.data_ptr()
            | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr()
            | cb_v23.data_ptr() | cb_v45.data_ptr() | cb_v67.data_ptr()
        )
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad, d8_dot_pad,
            has_sk, is_matrix, False, l_bucket,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vbs0), _stride_tag(vbs1), _stride_tag(vss0),
            _stride_tag(bts0), _stride_tag(bts0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_PAGED_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 2
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, bt, at, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vbs0, vbs1, vss0, bts0, bts0, pos0, pos1, pos2, plses0, plses1)
    else:
        return None

    s2_key = (
        dev_idx, torch.bfloat16, h_kv, splits, g, g_pad, d, d_pad,
        True, is_matrix, has_muk, has_sv, has_muv, has_unquant, False, False,
        _stride_tag(qs0), _stride_tag(qs1), _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2),
        _stride_tag(plses0), _stride_tag(plses1), _stride_tag(oms0), _stride_tag(oms1), _stride_tag(oms2),
        _stride_tag(kus0), _stride_tag(kus1), _stride_tag(os0), _stride_tag(os1),
    )
    c2 = _DIRECT_STAGE2_CACHE.get(s2_key)
    if c2 is None:
        return None

    plan_key = (_PAGED_CACHE_GEN, lc._buf_version, stream_id, ws.workspace_id, g, splits, l_bucket, has_unquant)
    s2_strides = (qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2, kus0, kus1, os0, os1)
    return (
        plan_key, raw_po, raw_plse, bh, splits, g, d, dev_idx,
        s1_kind, c1, s1_tensors, s1_strides, sk_f,
        c2, part_o, part_lse, out_mat, muk_f, sv_f, muv_f, ku_f, vu_f, s2_strides,
    )


def run_paged_fast_decode_plan(
    plan: Tuple[Any, ...],
    q_3d: torch.Tensor,
    max_active_toks: int,
    logical_quant_len: int,
    sink_len: int,
    l_u: int,
    sm_scale_f: float,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Execute pre-resolved Paged Stage-1 + Stage-2 Triton decode with ~20us Python overhead."""
    global _PAGED_DIRECT_SUPPORTED
    (
        _plan_key, _raw_po, _raw_plse, bh, splits, g, d, dev_idx,
        s1_kind, c1, s1_tensors, s1_strides, sk_f,
        c2, part_o, part_lse, out_mat, muk_f, sv_f, muv_f, ku_f, vu_f, s2_strides,
    ) = plan
    out = torch.empty((bh, g, d), device=device, dtype=torch.bfloat16)
    if (out.data_ptr() & 15) != 0:
        return None
    q_f = q_3d.view(bh, g, d)
    sm_log2 = sm_scale_f * 1.4426950408889634
    stream = _get_raw_stream(device, dev_idx)
    sk_arg = q_f if sk_f is None else sk_f
    k1_run, k1_fn, k1_meta = c1
    k2_run, k2_fn, k2_meta = c2

    try:
        if s1_kind == 0:
            q_mat, ka_f, kb_f, ks_f, va_f, vs_f, bt, at, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vs_f,
                bt, bt, at, q_f, q_f, po, plse,
                *s1_strides, max_active_toks, sm_log2,
            )
        elif s1_kind == 1:
            q_mat, ka_f, kb_f, ks_f, va_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, bt, at, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23, bt, bt, at, q_f, q_f, po, plse,
                *s1_strides, max_active_toks, sm_log2,
            )
        else:
            q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, bt, at, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, bt, bt, at, q_f, q_f, po, plse,
                *s1_strides, max_active_toks, sm_log2,
            )
        k2_run(
            bh, 1, 1, stream, k2_fn, k2_meta, _EMPTY_DICT, None, None,
            q_f, part_o, part_lse, out_mat,
            q_f if muk_f is None else muk_f,
            q_f if sv_f is None else sv_f,
            q_f if muv_f is None else muv_f,
            q_f if ku_f is None else ku_f,
            q_f if vu_f is None else vu_f,
            q_f, q_f, q_f, out,
            *s2_strides,
            l_u, sink_len, logical_quant_len, sm_scale_f, sm_log2,
        )
    except TypeError:
        _PAGED_DIRECT_SUPPORTED = False
        return None
    return out
