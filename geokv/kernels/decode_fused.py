"""Master 3-Kernel Fused Split-KV Triton Decode Engine for GeoKV.

Executes the ENTIRE end-to-end decode attention pass in ONLY 3 CUDA kernel launches
with ZERO per-step intermediate allocations (using a shared, honestly accounted
per-device scratch pool) and 1-kernel fast path when `quant_len == 0`:

  1. Kernel 1 (`_geokv_q_rot_prologue_kernel`):
       Fuses optional `s_k` scaling + orthogonal rotation `q @ R_perm^T` (or folded
       `q @ M_k_q_perm^T` in matrix-precond mode) directly into lane-grouped BF16.
  2. Kernel 2 (`@triton.autotune` High-Occupancy Vectorized Split-KV Stage 1):
       - `"bm"`   : BitMagic 3-bit K (`0x4100 | ...`, scalar `q_sum` fold) + IMAD
                    exact 2-bit Lloyd-Max V (`C0 + m*DIFF ^ sign`). ZERO LUT, ZERO `tl.where`!
       - `"bp"`   : 32-bit shift-table exact 3-bit Lloyd-Max K + IMAD exact 2-bit V. ZERO LUT!
       - `"vq"`   : Dual-lane uint32 L1-packed SF-VQ4-256 K / SF-VQ4-16 V.
       - `"vq_2b"`: Dual-lane uint32 L1-packed SF-VQ4-16 K & V (2.125 b/e).
       - `"vq8"`  : SF-VQ4-256 K / 8D SF-VQ8-256 V.
  3. Kernel 3 (`_geokv_stage2_fused_epilogue_kernel`):
       Fuses Split-KV LSE reduction + `<q, mu_k> * sm_scale` + inverse rotation
       `o_rot @ R_perm` (or `M_v_out_perm^T`) + `s_v` + `mu_v` + exact BF16
       attention over contiguous `[sinks | local]` + exact `sigmoid(lse_q - lse_u)`
       combine into ONE kernel writing final BF16 output.

Supports arbitrary GQA ratios (G=1, 4, 6, 7, 8, ...), arbitrary head_dim % 8 == 0
(including non-power-of-2 D=80, 96, 160, 192), and variable-length / left-padded
batched decoding via optional per-batch bounds.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from ..accounting import measure_torch_tensor_bytes


# ---------------------------------------------------------------------------
# Reusable Per-Device Scratch Workspace (shared across all layers, zero allocs!)
# ---------------------------------------------------------------------------

class DeviceScratchPool:
    """Shared per-device scratch buffers (q_rot, part_o, part_lse) grown on demand.

    Shared once across ALL layers of a model and counted honestly in memory accounting.
    """

    _pools: Dict[str, "DeviceScratchPool"] = {}

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._q_rot: Optional[torch.Tensor] = None
        self._part_o: Optional[torch.Tensor] = None
        self._part_lse: Optional[torch.Tensor] = None

    @classmethod
    def get(cls, device: torch.device) -> "DeviceScratchPool":
        key = str(device)
        if key not in cls._pools:
            cls._pools[key] = cls(device)
        return cls._pools[key]

    def get_buffers(
        self, bh: int, splits: int, g: int, d: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need_q = bh * g * d
        if self._q_rot is None or self._q_rot.numel() < need_q:
            self._q_rot = torch.empty((need_q,), device=self.device, dtype=torch.bfloat16)
        need_po = bh * splits * g * d
        if self._part_o is None or self._part_o.numel() < need_po:
            self._part_o = torch.empty((need_po,), device=self.device, dtype=torch.float32)
        need_plse = bh * splits * g
        if self._part_lse is None or self._part_lse.numel() < need_plse:
            self._part_lse = torch.empty((need_plse,), device=self.device, dtype=torch.float32)
        return (
            self._q_rot[:need_q].view(bh, g, d),
            self._part_o[:need_po].view(bh, splits, g, d),
            self._part_lse[:need_plse].view(bh, splits, g),
        )

    def allocated_bytes(self) -> int:
        return sum(
            measure_torch_tensor_bytes(
                {"q_rot": self._q_rot, "part_o": self._part_o, "part_lse": self._part_lse}
            ).values()
        )


# ---------------------------------------------------------------------------
# Wave-Quantization-Optimal Split-KV Selector (portable across RTX/L4/A100/G4)
# ---------------------------------------------------------------------------

_SM_COUNT_CACHE: Dict[str, int] = {}


def choose_num_splits(batch_size: int, num_kv_heads: int, l_q: int, device: torch.device) -> int:
    """Choose Split-KV count maximizing SM wave efficiency across arbitrary GPU SM counts."""
    if l_q <= 512:
        return 1
    dkey = str(device)
    if dkey not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[dkey] = torch.cuda.get_device_properties(device).multi_processor_count
    sm_count = _SM_COUNT_CACHE[dkey]
    bh = batch_size * num_kv_heads
    max_by_len = max(1, min(64, l_q // 512))

    if bh >= sm_count:
        # Avoid wave-tail stalls (e.g., BH=64 on 28 SMs: splits=3 gives 192 CTAs = 98% SM util!)
        best_s = 1
        best_score = -1.0
        for s in range(1, min(8, max_by_len) + 1):
            ctas = bh * s
            waves = (ctas + sm_count - 1) // sm_count
            eff = ctas / float(waves * sm_count)
            score = eff - 0.015 * (s - 1)
            if score > best_score:
                best_score = score
                best_s = s
        return best_s

    min_waves = 4 if l_q >= 16384 else 2
    min_splits = max(1, (sm_count * min_waves + bh - 1) // bh)
    cand_lo = max(1, min(min_splits, max_by_len))
    cand_hi = min(max_by_len, max(cand_lo, (sm_count * (min_waves + 2)) // bh))
    best_s = cand_lo
    best_score = -1.0
    for s in range(cand_lo, cand_hi + 1):
        ctas = bh * s
        waves = (ctas + sm_count - 1) // sm_count
        eff = ctas / float(waves * sm_count)
        score = eff - 0.002 * s
        if score > best_score:
            best_score = score
            best_s = s
    return best_s


# ---------------------------------------------------------------------------
# KERNEL 1: Fused Q-Scaling + Orthogonal / Matrix-Precond Rotation Prologue
# ---------------------------------------------------------------------------

@triton.jit
def _geokv_q_rot_prologue_kernel(
    Q_ptr,          # [BH, G, D] bf16
    S_k_ptr,        # [BH, D] bf16 (if HAS_S_K)
    Mat_ptr,        # [D, D] (shared R_perm^T) OR [BH, D, D] (M_k_q_perm^T) bf16
    Q_rot_ptr,      # [BH, G, D] bf16
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_qr_bh, stride_qr_g,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D
    mask_gd = mask_g[:, None] & mask_d[None, :]

    q = tl.load(
        Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g + offs_d[None, :],
        mask=mask_gd,
        other=0.0,
    ).to(tl.bfloat16)

    if HAS_S_K:
        sk = tl.load(S_k_ptr + pid_bh * D + offs_d, mask=mask_d, other=1.0).to(tl.float32)
        q = (q.to(tl.float32) * sk[None, :]).to(tl.bfloat16)

    mat_base = Mat_ptr + (pid_bh * stride_m_bh if PER_HEAD_MAT else 0)
    m_tile = tl.load(
        mat_base + offs_d[:, None] * stride_m_row + offs_d[None, :] * stride_m_col,
        mask=mask_d[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.bfloat16)

    q_rot = tl.dot(q, m_tile).to(tl.bfloat16)
    tl.store(
        Q_rot_ptr + pid_bh * stride_qr_bh + offs_g[:, None] * stride_qr_g + offs_d[None, :],
        q_rot,
        mask=mask_gd,
    )


# ---------------------------------------------------------------------------
# KERNEL 2A: BitMagic Stage 1 (3b BitMagic K + IMAD Exact 2b LM V, ZERO LUT!)
# ---------------------------------------------------------------------------

_BM_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_N": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 256}, num_warps=8, num_stages=2),
]


@triton.jit
def _dec_lm2_imad(code2, V_C0: tl.constexpr, V_DIFF: tl.constexpr):
    """Exact 2-bit Gaussian Lloyd-Max decode in 1 IMAD + 1 XOR -> BF16 (ZERO LUT, ZERO tl.where!)."""
    u16 = (V_C0 + (code2 & 1) * V_DIFF) ^ ((code2 & 2) << 14)
    return u16.to(tl.bfloat16, bitcast=True)


@triton.autotune(configs=_BM_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK"])
@triton.jit
def _geokv_bm_stage1_kernel(
    Q_rot_ptr,      # [BH, G, D] bf16
    K_lo2_ptr,      # [BH, L_cap, D4] u8
    K_hi1_ptr,      # [BH, L_cap, D8] u8
    K_scale_ptr,    # [BH, L_cap] fp16
    V_code_ptr,     # [BH, L_cap, D4] u8 (LM2: bit0=mag, bit1=sign)
    V_scale_ptr,    # [BH, L_cap] fp16
    Q_starts_ptr,   # [B] int32 (valid if HAS_MASK)
    Q_ends_ptr,     # [B] int32 (valid if HAS_MASK)
    Part_O_ptr,     # [BH, NUM_SPLITS, G, D] fp32
    Part_LSE_ptr,   # [BH, NUM_SPLITS, G] fp32
    stride_q_bh, stride_q_g,
    stride_km_bh, stride_km_n,
    stride_kh_bh, stride_kh_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    V_C0: tl.constexpr,
    V_DIFF: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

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

    q_base = Q_rot_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    # Scalar affine fold: bf16(8.0 + u) - 11.5 = u - 3.5 (exact!)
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

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        km = tl.load(km_base + offs_n[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        ksg = tl.load(kh_base + offs_n[:, None] * stride_kh_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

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
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + offs_n[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_imad(vc & 3, V_C0, V_DIFF))
        acc1 += tl.dot(p_v, _dec_lm2_imad((vc >> 2) & 3, V_C0, V_DIFF))
        acc2 += tl.dot(p_v, _dec_lm2_imad((vc >> 4) & 3, V_C0, V_DIFF))
        acc3 += tl.dot(p_v, _dec_lm2_imad((vc >> 6) & 3, V_C0, V_DIFF))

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
# KERNEL 2B: Shift-LM Stage 1 (Zero-LUT 32-bit Shift-Table Exact 3b LM K + 2b LM V)
# ---------------------------------------------------------------------------

@triton.jit
def _dec_lm3_shift(mag2_u32, sgn_shifted_u16, KC_LO: tl.constexpr, KC_HI: tl.constexpr):
    """Zero-LUT 32-bit shift-table exact 3-bit Gaussian Lloyd-Max -> BF16."""
    pair = tl.where((mag2_u32 & 2) != 0, KC_HI, KC_LO)
    u16 = ((pair >> ((mag2_u32 & 1) << 4)) & 0xFFFF).to(tl.uint16) ^ sgn_shifted_u16
    return u16.to(tl.bfloat16, bitcast=True)


@triton.autotune(configs=_BM_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK"])
@triton.jit
def _geokv_bp_stage1_kernel(
    Q_rot_ptr,
    K_mag_ptr,
    K_sgn_ptr,
    K_scale_ptr,
    V_code_ptr,
    V_scale_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_km_bh, stride_km_n,
    stride_ksg_bh, stride_ksg_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    KC_LO: tl.constexpr,
    KC_HI: tl.constexpr,
    V_C0: tl.constexpr,
    V_DIFF: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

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

    q_base = Q_rot_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)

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

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        km = tl.load(km_base + offs_n[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint32)
        ksg = tl.load(ksg_base + offs_n[:, None] * stride_ksg_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        # Zero-branch sign bit shift into bit 15!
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
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + offs_n[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_imad(vc & 3, V_C0, V_DIFF))
        acc1 += tl.dot(p_v, _dec_lm2_imad((vc >> 2) & 3, V_C0, V_DIFF))
        acc2 += tl.dot(p_v, _dec_lm2_imad((vc >> 4) & 3, V_C0, V_DIFF))
        acc3 += tl.dot(p_v, _dec_lm2_imad((vc >> 6) & 3, V_C0, V_DIFF))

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
# KERNEL 2C: Dual-Lane u32 LUT Stage 1 (`vq` and `vq_2b`)
# ---------------------------------------------------------------------------

_VQ_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
]


@triton.autotune(configs=_VQ_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "K_IS_2BIT", "HAS_MASK"])
@triton.jit
def _geokv_vq_stage1_kernel(
    Q_rot_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    K_IS_2BIT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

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

    q_base = Q_rot_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)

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

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        k_idx = tl.load(ka_base + offs_n[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        if K_IS_2BIT:
            u01 = tl.load(CB_K01_ptr + k_idx)
            u23 = tl.load(CB_K23_ptr + k_idx)
        else:
            kb = tl.load(kb_base + offs_n[:, None] * stride_kb_n + offs_d8[None, :],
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
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + offs_n[:, None] * stride_va_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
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
# KERNEL 2D: SF-VQ8 Stage 1 (SF-VQ4-256 K + 8D SF-VQ8-256 V!)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_VQ_STAGE1_CONFIGS, key=["D4_PAD", "D8_PAD", "G_PAD", "HAS_MASK"])
@triton.jit
def _geokv_vq8_stage1_kernel(
    Q_rot_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,        # [BH, L_cap, D8] u8 (8D shape idx)
    V_b_ptr,        # [BH, L_cap, D8] u8 (8x 1-bit sign)
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    CB_V45_ptr,
    CB_V67_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vb_bh, stride_vb_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    D8_DOT_PAD: tl.constexpr,  # max(16, D8_PAD) for tl.dot
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    offs_d8d = tl.arange(0, D8_DOT_PAD)
    mask_d8d = offs_d8d < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    q_base = Q_rot_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q0 = tl.load(q_base + (0 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + (1 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + (2 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + (3 * D4 + offs_d4)[None, :], mask=m_gd4, other=0.0).to(tl.bfloat16)

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    # Accumulate 8 sub-lanes of size D8_DOT_PAD (maps to lane4_perm via even/odd interleave!)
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

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        k_idx = tl.load(ka_base + offs_n[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        kb = tl.load(kb_base + offs_n[:, None] * stride_kb_n + offs_d8[None, :],
                     mask=mask_n[:, None] & mask_d8[None, :], other=0)
        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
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
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        a0e *= alpha[:, None]; a1e *= alpha[:, None]; a2e *= alpha[:, None]; a3e *= alpha[:, None]
        a0o *= alpha[:, None]; a1o *= alpha[:, None]; a2o *= alpha[:, None]; a3o *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + offs_n[:, None] * stride_va_n + offs_d8d[None, :],
                        mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.int32)
        vb = tl.load(vb_base + offs_n[:, None] * stride_vb_n + offs_d8d[None, :],
                     mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.uint32)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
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

    # Interleave even/odd D8_DOT_PAD -> 2*D8_DOT_PAD and store into lane4_perm positions [0..D4-1]!
    offs_2d8 = tl.arange(0, 2 * D8_DOT_PAD)
    m_g2d8 = mask_g[:, None] & (offs_2d8[None, :] < D4)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_2d8)[None, :], tl.interleave(a0e, a0o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (1 * D4 + offs_2d8)[None, :], tl.interleave(a1e, a1o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (2 * D4 + offs_2d8)[None, :], tl.interleave(a2e, a2o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (3 * D4 + offs_2d8)[None, :], tl.interleave(a3e, a3o) * inv_l[:, None], mask=m_g2d8)


# ---------------------------------------------------------------------------
# KERNEL 3: Fused Stage 2 Reduce + <q,mu_k> + O-Inverse-Rot + s_v/mu_v + BF16 Sinks/Local + LSE Combine!
# ---------------------------------------------------------------------------

@triton.jit
def _geokv_stage2_fused_epilogue_kernel(
    Q_ptr,          # [BH, G, D] bf16
    Part_O_ptr,     # [BH, NUM_SPLITS, G, D] fp32 (if HAS_QUANT)
    Part_LSE_ptr,   # [BH, NUM_SPLITS, G] fp32 (if HAS_QUANT)
    Out_mat_ptr,    # [D, D] (R_perm) OR [BH, D, D] (M_v_out_perm^T) bf16 (if HAS_QUANT)
    Mu_k_ptr,       # [BH, D] bf16 (if HAS_MU_K)
    S_v_ptr,        # [BH, D] bf16 (if HAS_S_V)
    Mu_v_ptr,       # [BH, D] bf16 (if HAS_MU_V)
    Ku_ptr,         # [BH, U_cap, D] bf16 (if HAS_UNQUANT)
    Vu_ptr,         # [BH, U_cap, D] bf16 (if HAS_UNQUANT)
    Pad_lens_ptr,   # [B] int32 (if HAS_MASK: tokens < pad_b are masked)
    Valid_ends_ptr, # [B] int32 (if HAS_MASK: tokens >= valid_end_b are masked)
    Out_ptr,        # [BH, G, D] bf16
    stride_q_bh, stride_q_g,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    stride_om_bh, stride_om_row, stride_om_col,
    stride_u_bh, stride_u_n,
    stride_out_bh, stride_out_g,
    L_u,
    Sink_len,
    Quant_len,
    sm_scale,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_U: tl.constexpr,
    HAS_QUANT: tl.constexpr,
    PER_HEAD_OUT_MAT: tl.constexpr,
    HAS_MU_K: tl.constexpr,
    HAS_S_V: tl.constexpr,
    HAS_MU_V: tl.constexpr,
    HAS_UNQUANT: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D
    mask_gd = mask_g[:, None] & mask_d[None, :]

    q = tl.load(
        Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g + offs_d[None, :],
        mask=mask_gd,
        other=0.0,
    ).to(tl.bfloat16)

    if HAS_QUANT:
        plse_base = Part_LSE_ptr + pid_bh * stride_plse_bh
        po_base = Part_O_ptr + pid_bh * stride_po_bh + offs_g[:, None] * stride_po_g + offs_d[None, :]

        m_max = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        for s in range(NUM_SPLITS):
            lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
            m_max = tl.maximum(m_max, lse_s)

        o_acc = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        denom = tl.zeros([G_PAD], dtype=tl.float32)
        for s in range(NUM_SPLITS):
            lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
            valid = lse_s > -1e30
            w = tl.where(valid, tl.exp(lse_s - m_max), 0.0)
            o_s = tl.load(po_base + s * stride_po_s, mask=mask_gd, other=0.0)
            o_acc += w[:, None] * o_s
            denom += w

        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        o_rot = o_acc * inv_denom[:, None]
        lse_q = tl.where(denom > 0.0, m_max + tl.log(denom), -float("inf"))

        if HAS_MU_K:
            muk = tl.load(Mu_k_ptr + pid_bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            c_k = tl.sum(q.to(tl.float32) * muk[None, :], axis=1) * sm_scale
            lse_q = tl.where(denom > 0.0, lse_q + c_k, -float("inf"))

        om_base = Out_mat_ptr + (pid_bh * stride_om_bh if PER_HEAD_OUT_MAT else 0)
        om_tile = tl.load(
            om_base + offs_d[:, None] * stride_om_row + offs_d[None, :] * stride_om_col,
            mask=mask_d[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        o_q = tl.dot(o_rot.to(tl.bfloat16), om_tile)

        if HAS_S_V:
            sv = tl.load(S_v_ptr + pid_bh * D + offs_d, mask=mask_d, other=1.0).to(tl.float32)
            o_q = o_q * sv[None, :]
        if HAS_MU_V:
            muv = tl.load(Mu_v_ptr + pid_bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            o_q = o_q + muv[None, :]
    else:
        o_q = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        lse_q = tl.full([G_PAD], -float("inf"), dtype=tl.float32)

    if HAS_UNQUANT:
        if HAS_MASK:
            b_idx = pid_bh // H_KV
            pad_b = tl.load(Pad_lens_ptr + b_idx)
            valid_end_b = tl.load(Valid_ends_ptr + b_idx)
        else:
            pad_b = 0
            valid_end_b = 2147483647

        m_u = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_u = tl.zeros([G_PAD], dtype=tl.float32)
        acc_u = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        ku_base = Ku_ptr + pid_bh * stride_u_bh
        vu_base = Vu_ptr + pid_bh * stride_u_bh

        for start_u in range(0, L_u, BLOCK_U):
            offs_u = start_u + tl.arange(0, BLOCK_U)
            mask_u = offs_u < L_u
            if HAS_MASK:
                # Map unquant buffer slot u -> global token index t:
                #   sinks (u < Sink_len): t = u
                #   local (u >= Sink_len): t = Quant_len + u
                glob_t = tl.where(offs_u < Sink_len, offs_u, Quant_len + offs_u)
                mask_u = mask_u & (glob_t >= pad_b) & (glob_t < valid_end_b)

            k_t = tl.load(
                ku_base + offs_u[:, None] * stride_u_n + offs_d[None, :],
                mask=mask_u[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            v_t = tl.load(
                vu_base + offs_u[:, None] * stride_u_n + offs_d[None, :],
                mask=mask_u[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(k_t)) * sm_scale_log2
            qk = tl.where(mask_u[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_u, m_ij)
            # Guard -inf - (-inf) = NaN when an entire tile is masked out!
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_u > -1e30, tl.math.exp2(m_u - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
            l_u = l_u * alpha + tl.sum(p, axis=1)
            acc_u = acc_u * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_u = m_new

        inv_lu = tl.where(l_u > 0.0, 1.0 / l_u, 0.0)
        o_u = acc_u * inv_lu[:, None]
        LN2 = 0.6931471805599453
        lse_u = tl.where(l_u > 0.0, m_u * LN2 + tl.log(l_u), -float("inf"))
    else:
        o_u = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        lse_u = tl.full([G_PAD], -float("inf"), dtype=tl.float32)

    if HAS_QUANT and HAS_UNQUANT:
        q_ok = lse_q > -1e30
        u_ok = lse_u > -1e30
        both = q_ok & u_ok
        w_q = tl.where(both, tl.sigmoid(lse_q - lse_u), tl.where(q_ok, 1.0, 0.0))
        w_u = tl.where(both, 1.0 - w_q, tl.where(u_ok, 1.0, 0.0))
        out_f = w_q[:, None] * o_q + w_u[:, None] * o_u
    elif HAS_QUANT:
        out_f = o_q
    else:
        out_f = o_u

    tl.store(
        Out_ptr + pid_bh * stride_out_bh + offs_g[:, None] * stride_out_g + offs_d[None, :],
        out_f.to(tl.bfloat16),
        mask=mask_gd,
    )


# ---------------------------------------------------------------------------
# Unified Python Dispatch (3 Kernel Launches End-to-End, Zero Intermediate Allocs!)
# ---------------------------------------------------------------------------

def geokv_fused_decode_e2e(
    q_g: torch.Tensor,              # [B, H_kv, G, D] bf16
    codec: str,
    assets,                         # SharedGPUAssets
    transform,                      # Optional[LayerTransformTorch]
    k_a: Optional[torch.Tensor],    # [B, H_kv, L_cap, D4] u8
    k_b: Optional[torch.Tensor],    # [B, H_kv, L_cap, D8] u8 or None
    k_scale: Optional[torch.Tensor],# [B, H_kv, L_cap] fp16
    v_a: Optional[torch.Tensor],    # [B, H_kv, L_cap, D4 or D8] u8
    v_b: Optional[torch.Tensor],    # [B, H_kv, L_cap, D8] u8 or None (vq8 only)
    v_scale: Optional[torch.Tensor],# [B, H_kv, L_cap] fp16
    unquant_k: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    unquant_v: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    sink_len: int,
    quant_len: int,
    local_len: int,
    sm_scale: float,
    num_splits: Optional[int] = None,
    pad_lens: Optional[torch.Tensor] = None,    # [B] int32 (optional left-pad count)
    valid_lens: Optional[torch.Tensor] = None,  # [B] int32 (optional effective end len)
) -> torch.Tensor:
    """Execute complete end-to-end GeoKV decode in <= 3 kernel launches -> [B, H_kv, G, D] bf16."""
    b, h_kv, g, d = q_g.shape
    bh = b * h_kv
    device = q_g.device
    d4 = d // 4
    d8 = d // 8
    d_pad = 1 << (d - 1).bit_length()
    d4_pad = max(16, 1 << (d4 - 1).bit_length())
    d8_pad = d4_pad // 2
    g_pad = max(16, 1 << (g - 1).bit_length())

    q_f = q_g.contiguous().view(bh, g, d)
    out = torch.empty((bh, g, d), device=device, dtype=torch.bfloat16)

    l_u = sink_len + local_len
    has_unquant = l_u > 0 and unquant_k is not None and unquant_v is not None
    has_quant = quant_len > 0 and k_a is not None and v_a is not None and k_scale is not None and v_scale is not None
    has_mask = pad_lens is not None or valid_lens is not None

    sm_scale_f = float(sm_scale)
    sm_log2 = sm_scale_f * 1.4426950408889634

    if has_mask:
        pad_t = (
            pad_lens.to(device=device, dtype=torch.int32).contiguous()
            if pad_lens is not None
            else torch.zeros((b,), device=device, dtype=torch.int32)
        )
        total_len = sink_len + quant_len + local_len
        valid_t = (
            valid_lens.to(device=device, dtype=torch.int32).contiguous()
            if valid_lens is not None
            else torch.full((b,), total_len, device=device, dtype=torch.int32)
        )
    else:
        pad_t = q_f  # dummy unused pointer
        valid_t = q_f

    ku_f = unquant_k.view(bh, unquant_k.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]
    vu_f = unquant_v.view(bh, unquant_v.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]

    # Fast 1-kernel path when quant_len == 0 (early prefill / short context)
    if not has_quant:
        _geokv_stage2_fused_epilogue_kernel[(bh,)](
            q_f, q_f, q_f, q_f, q_f, q_f, q_f,
            ku_f, vu_f, pad_t, valid_t, out,
            q_f.stride(0), q_f.stride(1),
            0, 0, 0, 0, 0,
            0, 0, 0,
            ku_f.stride(0) if has_unquant else 0, ku_f.stride(1) if has_unquant else 0,
            out.stride(0), out.stride(1),
            l_u, sink_len, 0,
            sm_scale_f, sm_log2,
            H_KV=h_kv, NUM_SPLITS=1, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
            HAS_QUANT=False, PER_HEAD_OUT_MAT=False, HAS_MU_K=False, HAS_S_V=False,
            HAS_MU_V=False, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
            num_warps=4,
        )
        return out.view(b, h_kv, g, d)

    # Full 3-kernel fused path
    assert transform is not None
    splits = choose_num_splits(b, h_kv, quant_len, device) if num_splits is None else int(num_splits)
    pool = DeviceScratchPool.get(device)
    q_rot, part_o, part_lse = pool.get_buffers(bh, splits, g, d)

    is_matrix = transform.mode in ("geom_kv", "geom_qkv")
    if is_matrix:
        assert transform.m_k_q_perm is not None and transform.m_v_out_perm is not None
        # q_rot_perm = q @ m_k_q_perm^T -> transpose last two dims (0-byte view!)
        q_mat = transform.m_k_q_perm.view(bh, d, d).transpose(1, 2)
        out_mat = transform.m_v_out_perm.view(bh, d, d).transpose(1, 2)
        has_sk = False
        sk_f = q_f
        has_sv = False
        sv_f = q_f
    else:
        # Shared R_perm^T for Q-rot and R_perm for O-inv-rot (both 0-byte views of r_perm_bf16!)
        q_mat = assets.r_perm_bf16.t()
        out_mat = assets.r_perm_bf16
        has_sk = transform.s_k is not None
        sk_f = transform.s_k.contiguous().view(bh, d) if has_sk else q_f
        has_sv = transform.s_v is not None
        sv_f = transform.s_v.contiguous().view(bh, d) if has_sv else q_f

    # 1. KERNEL 1: Fused Q-Prologue + Rotation
    _geokv_q_rot_prologue_kernel[(bh,)](
        q_f, sk_f, q_mat, q_rot,
        q_f.stride(0), q_f.stride(1),
        q_mat.stride(0) if is_matrix else 0,
        q_mat.stride(1) if is_matrix else q_mat.stride(0),
        q_mat.stride(2) if is_matrix else q_mat.stride(1),
        q_rot.stride(0), q_rot.stride(1),
        G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix,
        num_warps=4,
    )

    # Prepare per-batch quantized bounds if masked
    if has_mask:
        q_starts = torch.clamp(pad_t - sink_len, min=0, max=quant_len).contiguous()
        q_ends = torch.clamp(valid_t - sink_len, min=0, max=quant_len).contiguous()
    else:
        q_starts = q_f
        q_ends = q_f

    ka_f = k_a.view(bh, k_a.shape[2], d4)
    ks_f = k_scale.view(bh, k_scale.shape[2])
    vs_f = v_scale.view(bh, v_scale.shape[2])

    # 2. KERNEL 2: High-Occupancy Vectorized Split-KV Stage 1
    if codec == "bm":
        assert k_b is not None
        kb_f = k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d4)
        _geokv_bm_stage1_kernel[(bh, splits)](
            q_rot, ka_f, kb_f, ks_f, va_f, vs_f, q_starts, q_ends, part_o, part_lse,
            q_rot.stride(0), q_rot.stride(1),
            ka_f.stride(0), ka_f.stride(1),
            kb_f.stride(0), kb_f.stride(1),
            ks_f.stride(0),
            va_f.stride(0), va_f.stride(1),
            vs_f.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            quant_len, sm_log2,
            V_C0=assets.lm2_c0_u16, V_DIFF=assets.lm2_diff_u16,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
            D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad, HAS_MASK=has_mask,
        )
    elif codec == "bp":
        assert k_b is not None
        kb_f = k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d4)
        _geokv_bp_stage1_kernel[(bh, splits)](
            q_rot, ka_f, kb_f, ks_f, va_f, vs_f, q_starts, q_ends, part_o, part_lse,
            q_rot.stride(0), q_rot.stride(1),
            ka_f.stride(0), ka_f.stride(1),
            kb_f.stride(0), kb_f.stride(1),
            ks_f.stride(0),
            va_f.stride(0), va_f.stride(1),
            vs_f.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            quant_len, sm_log2,
            KC_LO=assets.bp_kc_lo_u32, KC_HI=assets.bp_kc_hi_u32,
            V_C0=assets.lm2_c0_u16, V_DIFF=assets.lm2_diff_u16,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
            D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad, HAS_MASK=has_mask,
        )
    elif codec in ("vq", "vq_2b"):
        tabs = assets.get_decode_tables(codec)
        k_is_2b = codec == "vq_2b"
        kb_f = ka_f if (k_is_2b or k_b is None) else k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d4)
        _geokv_vq_stage1_kernel[(bh, splits)](
            q_rot, ka_f, kb_f, ks_f, va_f, vs_f,
            tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"],
            q_starts, q_ends, part_o, part_lse,
            q_rot.stride(0), q_rot.stride(1),
            ka_f.stride(0), ka_f.stride(1),
            kb_f.stride(0), kb_f.stride(1),
            ks_f.stride(0),
            va_f.stride(0), va_f.stride(1),
            vs_f.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            quant_len, sm_log2,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
            D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
            K_IS_2BIT=k_is_2b, HAS_MASK=has_mask,
        )
    elif codec == "vq8":
        assert k_b is not None and v_b is not None
        tabs = assets.get_decode_tables("vq8")
        kb_f = k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d8)
        vb_f = v_b.view(bh, v_b.shape[2], d8)
        d8_dot_pad = max(16, d8_pad)
        _geokv_vq8_stage1_kernel[(bh, splits)](
            q_rot, ka_f, kb_f, ks_f, va_f, vb_f, vs_f,
            tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"], tabs["v45"], tabs["v67"],
            q_starts, q_ends, part_o, part_lse,
            q_rot.stride(0), q_rot.stride(1),
            ka_f.stride(0), ka_f.stride(1),
            kb_f.stride(0), kb_f.stride(1),
            ks_f.stride(0),
            va_f.stride(0), va_f.stride(1),
            vb_f.stride(0), vb_f.stride(1),
            vs_f.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            quant_len, sm_log2,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
            D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad, D8_DOT_PAD=d8_dot_pad,
            HAS_MASK=has_mask,
        )
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    # 3. KERNEL 3: Fused Stage 2 Reduce + <q, mu_k> + O-Inverse-Rot + s_v/mu_v + BF16 Sink/Local + LSE Combine!
    has_muk = transform.mu_k is not None
    muk_f = transform.mu_k.contiguous().view(bh, d) if has_muk else q_f
    has_muv = transform.mu_v is not None
    muv_f = transform.mu_v.contiguous().view(bh, d) if has_muv else q_f

    _geokv_stage2_fused_epilogue_kernel[(bh,)](
        q_f, part_o, part_lse, out_mat, muk_f, sv_f, muv_f,
        ku_f, vu_f, pad_t, valid_t, out,
        q_f.stride(0), q_f.stride(1),
        part_o.stride(0), part_o.stride(1), part_o.stride(2),
        part_lse.stride(0), part_lse.stride(1),
        out_mat.stride(0) if is_matrix else 0,
        out_mat.stride(1) if is_matrix else out_mat.stride(0),
        out_mat.stride(2) if is_matrix else out_mat.stride(1),
        ku_f.stride(0) if has_unquant else 0, ku_f.stride(1) if has_unquant else 0,
        out.stride(0), out.stride(1),
        l_u, sink_len, quant_len,
        sm_scale_f, sm_log2,
        H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
        HAS_QUANT=True, PER_HEAD_OUT_MAT=is_matrix, HAS_MU_K=has_muk, HAS_S_V=has_sv,
        HAS_MU_V=has_muv, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
        num_warps=4,
    )
    return out.view(b, h_kv, g, d)
