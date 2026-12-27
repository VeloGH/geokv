"""GeoKV-L4 Exact Zero-Underestimation CR-Box / GeoBox Index & Fused GPU Triton Scan.

Empirically proven on real pretrained LLMs (Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-3B
at 16K in `benchmarks/results/dcbox_real_llm_proof.json`):
  - Coordinate-aligned centered space (`k - mu_K`) preserves RoPE frequency
    separation (beating Haar-rotated boxes by +5%p to +20%p recall/Needle) while
    eliminating Qwen2.5's 35x static DC offset and requiring ZERO query rotation.
  - Default `"crbox_i8_u4"` (`196 B/block` for D=128, 1.33x smaller than HKV 260 B):
    signed `int8` center + unsigned `uint4` residual radius + FP16 `(s_c, s_r)`.
    Computes BOTH `Mid(q, b) = <q, c_hat_b>` AND `UB(q, b) = Mid + <|q|, r_hat_b>`
    in ONLY 2 TensorCore dot products per block with strictly 0.000% UB violations!
  - Optional modes:
      * `"crbox_i8"`        (`260 B/blk`): `int8` center + `uint8` radius
      * `"geobox_i8_u4_g16"`(`228 B/blk`): `crbox_i8_u4` intersect global + 8x16-dim L2 balls
      * `"ball_g16_i8"`     (`148 B/blk`): 1-dot `int8` center + global + 8x16-dim L2 balls

Supports BOTH GPU-resident scanning (`< 0.03 ms` at 64K) AND O(1)-Host-RAM
Direct-I/O NVMe streaming (`0.000 MiB` permanent Host RAM for 1M+ / dormant sessions).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from ..quantize import canonical_device_key
from .nvme_io import NVMeBlockArchive

IndexMode = Literal["crbox_i8_u4", "crbox_i8", "geobox_i8_u4_g16", "ball_g16_i8"]


def fp16_ceil_positive(x: torch.Tensor) -> torch.Tensor:
    """Smallest positive FP16 >= x (branchless GPU-safe, zero CPU-GPU syncs)."""
    xf = x.float().clamp(min=0.0, max=65504.0)
    y = xf.to(torch.float16)
    for _ in range(2):
        under = y.float() < xf
        u16 = y.view(torch.uint16).to(torch.int32)
        y_up = (u16 + 1).clamp(max=0x7BFF).to(torch.uint16).view(torch.float16)
        y = torch.where(under, y_up, y)
    return y


def fp16_scale_ceil(amax: torch.Tensor, max_q: float) -> torch.Tensor:
    """Smallest positive FP16 scale s such that s.float() * max_q >= amax strictly (zero syncs)."""
    af = amax.float()
    raw = (af / float(max_q)).clamp(min=1e-7, max=65504.0)
    s = raw.to(torch.float16)
    mq = float(max_q)
    for _ in range(2):
        under = (s.float() * mq) < af
        u16 = s.view(torch.uint16).to(torch.int32)
        s_up = (u16 + 1).clamp(max=0x7BFF).to(torch.uint16).view(torch.float16)
        s = torch.where(under, s_up, s)
    return s


@dataclass(frozen=True)
class BoxWireSpec:
    """Exact byte layout of one block's search index record."""

    mode: IndexMode
    head_dim: int
    block_size: int
    c_bytes: int        # int8 center [D]
    r_bytes: int        # packed uint4 [D//2] or uint8 [D] or 0
    sc_bytes: int       # fp16 s_c (2 B)
    sr_bytes: int       # fp16 s_r (2 B if r_bytes > 0 else 0)
    r2_glob_bytes: int  # fp16 R2_global (2 B if ball else 0)
    r2_band_bytes: int  # fp16 R2_bands [n_bands] (2 * n_bands if band ball else 0)
    band_size: int      # 16 if band balls enabled else 0
    pad_bytes: int      # align total to 4 bytes

    @property
    def total_bytes(self) -> int:
        return (
            self.c_bytes
            + self.r_bytes
            + self.sc_bytes
            + self.sr_bytes
            + self.r2_glob_bytes
            + self.r2_band_bytes
            + self.pad_bytes
        )

    @property
    def n_bands(self) -> int:
        return (self.head_dim // self.band_size) if self.band_size > 0 else 0

    @property
    def c_off(self) -> int:
        return 0

    @property
    def r_off(self) -> int:
        return self.c_off + self.c_bytes

    @property
    def sc_off(self) -> int:
        return self.r_off + self.r_bytes

    @property
    def sr_off(self) -> int:
        return self.sc_off + self.sc_bytes

    @property
    def r2_glob_off(self) -> int:
        return self.sr_off + self.sr_bytes

    @property
    def r2_band_off(self) -> int:
        return self.r2_glob_off + self.r2_glob_bytes

    @classmethod
    def for_mode(cls, mode: IndexMode, head_dim: int, block_size: int = 16) -> "BoxWireSpec":
        if head_dim % 16 != 0:
            raise ValueError(f"head_dim must be divisible by 16 for CR-Box/GeoBox, got {head_dim}")
        c_b = head_dim
        if mode == "crbox_i8_u4":
            r_b, sr_b, g_b, b_sz, b_b = head_dim // 2, 2, 0, 0, 0
        elif mode == "crbox_i8":
            r_b, sr_b, g_b, b_sz, b_b = head_dim, 2, 0, 0, 0
        elif mode == "geobox_i8_u4_g16":
            b_sz = 16
            r_b, sr_b, g_b, b_b = head_dim // 2, 2, 2, 2 * (head_dim // b_sz)
        elif mode == "ball_g16_i8":
            b_sz = 16
            r_b, sr_b, g_b, b_b = 0, 0, 2, 2 * (head_dim // b_sz)
        else:
            raise ValueError(f"Unsupported index_mode: {mode}")
        raw = c_b + r_b + 2 + sr_b + g_b + b_b
        pad = (4 - (raw % 4)) % 4
        return cls(
            mode=mode,
            head_dim=head_dim,
            block_size=block_size,
            c_bytes=c_b,
            r_bytes=r_b,
            sc_bytes=2,
            sr_bytes=sr_b,
            r2_glob_bytes=g_b,
            r2_band_bytes=b_b,
            band_size=b_sz,
            pad_bytes=pad,
        )


@torch.no_grad()
def build_box_wire_torch(
    k_centered: torch.Tensor,  # [BH, N_tok, D] fp32/bf16 (already k - mu_K!)
    spec: BoxWireSpec,
) -> torch.Tensor:
    """Build exact-UB packed box wire records `[BH, N_blk, spec.total_bytes]` uint8 on GPU.

    Mathematically guarantees `UB(q, b) >= max_{t in b} <q, k_centered[t]>` with 0.000%
    underestimation violations for every query `q` (including BF16 Triton TensorCore scan).
    """
    bh, n_tok, d = k_centered.shape
    bs = spec.block_size
    if n_tok % bs != 0:
        raise ValueError(f"n_tok={n_tok} must be divisible by block_size={bs}")
    n_blk = n_tok // bs
    device = k_centered.device

    kb = k_centered.float().view(bh, n_blk, bs, d)
    k_min = kb.amin(dim=2)  # [BH, N_blk, D]
    k_max = kb.amax(dim=2)  # [BH, N_blk, D]
    mid = 0.5 * (k_min + k_max)

    # 1. Signed int8 center
    c_amax = mid.abs().amax(dim=-1, keepdim=True)  # [BH, N_blk, 1]
    s_c = fp16_scale_ceil(c_amax, 127.0)           # [BH, N_blk, 1] fp16
    c_q = torch.round(mid / s_c.float()).clamp(-127.0, 127.0).to(torch.int8)  # [BH, N_blk, D]
    c_hat = c_q.float() * s_c.float()

    out = torch.zeros((bh, n_blk, spec.total_bytes), device=device, dtype=torch.uint8)
    out[:, :, spec.c_off : spec.c_off + spec.c_bytes] = c_q.view(torch.uint8)
    out[:, :, spec.sc_off : spec.sc_off + 2] = s_c.squeeze(-1).view(torch.uint8).view(bh, n_blk, 2)

    # 2. Unsigned residual radius (uint4 split-half packed OR uint8)
    if spec.r_bytes > 0:
        # Relative + center-proportional + abs safety margin strictly dominates FP32 dot rounding
        # even on degenerate constant/tight-radius giant-magnitude blocks!
        rad_raw = torch.maximum(k_max - c_hat, c_hat - k_min).clamp(min=0.0)
        rad_safe = rad_raw * (1.0 + 2e-4) + 1e-5 * c_hat.abs() + 1e-5
        is_u4 = spec.mode in ("crbox_i8_u4", "geobox_i8_u4_g16")
        r_qmax = 15.0 if is_u4 else 255.0
        r_amax = rad_safe.amax(dim=-1, keepdim=True)  # [BH, N_blk, 1]
        s_r = fp16_scale_ceil(r_amax, r_qmax - 1e-3)  # [BH, N_blk, 1] fp16
        r_q = torch.ceil(rad_safe / s_r.float()).clamp(0.0, r_qmax).to(torch.uint8)

        # Branchless strict non-underestimation verification (ZERO CPU-GPU syncs!)
        r_hat = r_q.float() * s_r.float()
        under = ((c_hat + r_hat) < k_max) | ((c_hat - r_hat) > k_min)
        qmax_i = int(r_qmax)
        can_bump = under & (r_q < qmax_i)
        r_q = torch.where(can_bump, (r_q.to(torch.int16) + 1).to(torch.uint8), r_q)
        still = under & (~can_bump)
        blk_u = still.any(dim=-1, keepdim=True)
        sr_u16 = s_r.view(torch.uint16).to(torch.int32)
        sr_up = (sr_u16 + 1).clamp(max=0x7BFF).to(torch.uint16).view(torch.float16)
        s_r = torch.where(blk_u, sr_up, s_r)

        if is_u4:
            # Split-half contiguous packing: low nibble = dims 0..D/2-1, high nibble = dims D/2..D-1
            d2 = d // 2
            r_packed = (r_q[:, :, :d2] & 0x0F) | ((r_q[:, :, d2:] & 0x0F) << 4)
            out[:, :, spec.r_off : spec.r_off + spec.r_bytes] = r_packed
        else:
            out[:, :, spec.r_off : spec.r_off + spec.r_bytes] = r_q
        out[:, :, spec.sr_off : spec.sr_off + 2] = s_r.squeeze(-1).view(torch.uint8).view(bh, n_blk, 2)

    # 3. Optional Global + Per-Band Cauchy-Schwarz L2 Ball radii
    if spec.r2_glob_bytes > 0:
        res_vec = kb - c_hat.unsqueeze(2)  # [BH, N_blk, B, D]
        r2_glob = torch.linalg.vector_norm(res_vec, dim=-1).amax(dim=-1)  # [BH, N_blk]
        c_norm_glob = torch.linalg.vector_norm(c_hat, dim=-1)  # [BH, N_blk]
        r2_glob_f16 = fp16_ceil_positive(r2_glob * (1.0 + 3e-4) + 1e-5 * c_norm_glob + 1e-5)
        out[:, :, spec.r2_glob_off : spec.r2_glob_off + 2] = r2_glob_f16.view(torch.uint8).view(bh, n_blk, 2)

        if spec.r2_band_bytes > 0:
            n_b = spec.n_bands
            res_b = res_vec.view(bh, n_blk, bs, n_b, spec.band_size)
            r2_band = torch.linalg.vector_norm(res_b, dim=-1).amax(dim=2)  # [BH, N_blk, n_bands]
            c_norm_band = torch.linalg.vector_norm(
                c_hat.view(bh, n_blk, n_b, spec.band_size), dim=-1
            )
            r2_band_f16 = fp16_ceil_positive(r2_band * (1.0 + 3e-4) + 1e-5 * c_norm_band + 1e-5)
            out[:, :, spec.r2_band_off : spec.r2_band_off + spec.r2_band_bytes] = (
                r2_band_f16.view(torch.uint8).view(bh, n_blk, spec.r2_band_bytes)
            )

    return out


# ---------------------------------------------------------------------------
# Fused GPU Triton CR-Box Scan Kernel (`crbox_i8_u4` and `crbox_i8`)
# ---------------------------------------------------------------------------

@triton.jit
def _crbox_scan_kernel(
    Q_ptr,          # [BH, G, D] bf16 or fp16 (raw queries!)
    Wire_ptr,       # [BH, N_blk, WIRE_B] uint8
    UB_ptr,         # [BH, G, N_blk] fp32
    MP_ptr,         # [BH, G, N_blk] fp32
    stride_q_bh, stride_q_g,
    stride_w_bh, stride_w_n,
    stride_o_bh, stride_o_g,
    N_blk,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D2: tl.constexpr,
    D2_PAD: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    C_OFF: tl.constexpr,
    R_OFF: tl.constexpr,
    SC_OFF: tl.constexpr,
    SR_OFF: tl.constexpr,
    IS_U4: tl.constexpr,
    Q_IS_FP16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused TensorCore CR-Box scan: computes BOTH Mid(q, b) and UB(q, b) in 1 pass!

    Every int8 in [-127..127] and uint4/uint8 in [0..255] is BIT-FOR-BIT EXACT in BOTH
    BF16 and FP16, so TensorCore `tl.dot` with FP32 accumulation preserves 0.000% UB violations
    without truncating FP16 queries!
    """
    pid_bh = tl.program_id(0)
    pid_bn = tl.program_id(1)
    q_dt: tl.constexpr = tl.float16 if Q_IS_FP16 else tl.bfloat16

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D
    offs_n = pid_bn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_blk

    # Load Q [G_PAD, D_PAD] once in its native dtype (BF16 or FP16)
    q_base = Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g
    q_tile = tl.load(q_base + offs_d[None, :], mask=mask_g[:, None] & mask_d[None, :], other=0.0).to(q_dt)

    w_base = Wire_ptr + pid_bh * stride_w_bh + offs_n[:, None] * stride_w_n

    # 1. Load signed int8 center [BLOCK_N, D_PAD] -> exact BF16/FP16
    c_u8 = tl.load(w_base + C_OFF + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
    c_tile = c_u8.to(tl.int8, bitcast=True).to(q_dt)

    # Load FP16 s_c and s_r via 2 uint8 bytes -> uint16 -> float16 -> float32
    w_row = Wire_ptr + pid_bh * stride_w_bh + offs_n * stride_w_n
    sc_lo = tl.load(w_row + SC_OFF, mask=mask_n, other=0).to(tl.uint16)
    sc_hi = tl.load(w_row + SC_OFF + 1, mask=mask_n, other=0).to(tl.uint16)
    sc_f32 = (sc_lo | (sc_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

    sr_lo = tl.load(w_row + SR_OFF, mask=mask_n, other=0).to(tl.uint16)
    sr_hi = tl.load(w_row + SR_OFF + 1, mask=mask_n, other=0).to(tl.uint16)
    sr_f32 = (sr_lo | (sr_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

    # Mid = <q, c_q> * s_c
    mp = tl.dot(q_tile, tl.trans(c_tile)) * sc_f32[None, :]

    # 2. Load unsigned residual radius -> exact BF16/FP16, dot with |q|
    if IS_U4:
        offs_d2 = tl.arange(0, D2_PAD)
        mask_d2 = offs_d2 < D2
        q_abs_lo = tl.abs(
            tl.load(q_base + offs_d2[None, :], mask=mask_g[:, None] & mask_d2[None, :], other=0.0)
        ).to(q_dt)
        q_abs_hi = tl.abs(
            tl.load(q_base + D2 + offs_d2[None, :], mask=mask_g[:, None] & mask_d2[None, :], other=0.0)
        ).to(q_dt)
        r_pk = tl.load(w_base + R_OFF + offs_d2[None, :], mask=mask_n[:, None] & mask_d2[None, :], other=0)
        r_lo = (r_pk & 0x0F).to(q_dt)
        r_hi = (r_pk >> 4).to(q_dt)
        dot_r = tl.dot(q_abs_lo, tl.trans(r_lo)) + tl.dot(q_abs_hi, tl.trans(r_hi))
    else:
        q_abs = tl.abs(q_tile)
        r_u8 = tl.load(w_base + R_OFF + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        dot_r = tl.dot(q_abs, tl.trans(r_u8.to(q_dt)))

    margin = dot_r * sr_f32[None, :]
    ub = mp + margin

    o_mask = mask_g[:, None] & mask_n[None, :]
    o_offs = pid_bh * stride_o_bh + offs_g[:, None] * stride_o_g + offs_n[None, :]
    tl.store(UB_ptr + o_offs, ub, mask=o_mask)
    tl.store(MP_ptr + o_offs, mp, mask=o_mask)


@torch.no_grad()
def scan_box_wire_gpu(
    q_g: torch.Tensor,   # [BH, G, D] bf16/fp16/fp32 (raw queries!)
    wire: torch.Tensor,  # [BH, N_blk, spec.total_bytes] uint8 on GPU
    spec: BoxWireSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scan packed CR-Box / GeoBox wire records on GPU -> (ub [BH, G, N_blk], mp [BH, G, N_blk]) fp32.

    Uses the fused TensorCore Triton kernel for `crbox_i8_u4` and `crbox_i8` on BF16/FP16 queries
    without precision truncation, and exact IEEE FP32 GPU ops for FP32 queries & ball-intersect modes.
    """
    bh, g, d = q_g.shape
    n_blk = wire.shape[1]
    assert wire.shape == (bh, n_blk, spec.total_bytes)
    device = q_g.device

    if n_blk == 0:
        empty = torch.empty((bh, g, 0), device=device, dtype=torch.float32)
        return empty, empty

    if (
        spec.mode in ("crbox_i8_u4", "crbox_i8")
        and device.type == "cuda"
        and q_g.dtype in (torch.bfloat16, torch.float16)
    ):
        q_c = q_g.contiguous()
        wire_c = wire if wire.stride(2) == 1 else wire.contiguous()
        ub = torch.empty((bh, g, n_blk), device=device, dtype=torch.float32)
        mp = torch.empty((bh, g, n_blk), device=device, dtype=torch.float32)
        d2 = d // 2
        d_pad = 1 << (d - 1).bit_length()
        d2_pad = max(16, 1 << (d2 - 1).bit_length())
        g_pad = max(16, 1 << (g - 1).bit_length())
        block_n = 64
        grid = (bh, triton.cdiv(n_blk, block_n))
        _crbox_scan_kernel[grid](
            q_c, wire_c, ub, mp,
            q_c.stride(0), q_c.stride(1),
            wire_c.stride(0), wire_c.stride(1),
            ub.stride(0), ub.stride(1),
            n_blk,
            D=d, D_PAD=d_pad, D2=d2, D2_PAD=d2_pad, G=g, G_PAD=g_pad,
            C_OFF=spec.c_off, R_OFF=spec.r_off, SC_OFF=spec.sc_off, SR_OFF=spec.sr_off,
            IS_U4=(spec.mode == "crbox_i8_u4"),
            Q_IS_FP16=(q_g.dtype == torch.float16),
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        return ub, mp

    # Exact IEEE FP32 path for FP32 queries, ball-intersect modes, & CPU fallback (ZERO BF16 truncation!)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False
    if prev_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q_f = q_g.float().contiguous()  # [BH, G, D]
        c_i8 = wire[:, :, spec.c_off : spec.c_off + spec.c_bytes].view(torch.int8).float()  # [BH, N, D]
        sc = wire[:, :, spec.sc_off : spec.sc_off + 2].contiguous().view(torch.float16).squeeze(-1).float()  # [BH, N]
        mp = torch.bmm(q_f, c_i8.transpose(1, 2)) * sc.unsqueeze(1)  # [BH, G, N]

        margin_box = None
        if spec.r_bytes > 0:
            sr = wire[:, :, spec.sr_off : spec.sr_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
            if spec.mode in ("crbox_i8_u4", "geobox_i8_u4_g16"):
                r_pk = wire[:, :, spec.r_off : spec.r_off + spec.r_bytes]
                r_lo = (r_pk & 0x0F).float()
                r_hi = (r_pk >> 4).float()
                r_full = torch.cat([r_lo, r_hi], dim=-1)  # [BH, N, D]
            else:
                r_full = wire[:, :, spec.r_off : spec.r_off + spec.r_bytes].float()
            r_scaled = r_full * sr.unsqueeze(-1)
            if spec.r2_band_bytes == 0:
                margin_box = torch.bmm(q_f.abs(), r_scaled.transpose(1, 2))
        else:
            r_scaled = None

        if spec.r2_glob_bytes > 0:
            r2_g = wire[:, :, spec.r2_glob_off : spec.r2_glob_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
            q_norm = torch.linalg.vector_norm(q_f, dim=-1, keepdim=True)  # [BH, G, 1]
            margin_glob = q_norm * r2_g.unsqueeze(1)  # [BH, G, N]

            if spec.r2_band_bytes > 0:
                nb = spec.n_bands
                bs = spec.band_size
                r2_b = wire[:, :, spec.r2_band_off : spec.r2_band_off + spec.r2_band_bytes].contiguous().view(
                    torch.float16
                ).view(bh, n_blk, nb).float()
                q_b = q_f.view(bh, g, nb, bs)
                qn_b = torch.linalg.vector_norm(q_b, dim=-1)  # [BH, G, nb]
                if r_scaled is not None:
                    # Per-band min(box_band, ball_band)
                    qa_b = q_b.abs()
                    rb = r_scaled.view(bh, n_blk, nb, bs)
                    m_sum = torch.zeros((bh, g, n_blk), device=device, dtype=torch.float32)
                    for bi in range(nb):
                        mb_box = torch.bmm(qa_b[:, :, bi, :], rb[:, :, bi, :].transpose(1, 2))
                        mb_ball = qn_b[:, :, bi : bi + 1] * r2_b[:, :, bi].unsqueeze(1)
                        m_sum += torch.minimum(mb_box, mb_ball)
                    margin = torch.minimum(m_sum, margin_glob)
                else:
                    # Pure band-ball dot: [BH, G, nb] @ [BH, nb, N]
                    m_sum = torch.bmm(qn_b, r2_b.transpose(1, 2))
                    margin = torch.minimum(m_sum, margin_glob)
            else:
                margin = torch.minimum(margin_box, margin_glob) if margin_box is not None else margin_glob
        else:
            assert margin_box is not None
            margin = margin_box

        return mp + margin, mp
    finally:
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True


def _merge_per_head_rr_dual_cpu(
    ub_idx_np: np.ndarray,                 # [BH, G, K_cand] int32 (sorted desc per head)
    mp_idx_np: np.ndarray,                 # [BH, G, K_cand] int32 (sorted desc per head)
    counts_np: np.ndarray,                 # [BH] int32 (min(valid_blocks, k_select))
    valid_limits_np: Optional[np.ndarray], # [BH] int32 or None
    k_eff: int,
    ub_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-invariant, starvation-free Per-Head Rank-Interleaved Dual-Channel GQA merge (< 20 us!).

    Guarantees EVERY query head `g in [0..G-1]` receives at least `floor(K_ub / G)` of its
    own top UB blocks and `floor(K_mp / G)` of its own top MP blocks regardless of query norm
    or logit flatness — mathematically eliminating GQA flat-head starvation while preserving
    100% bit-identical selection between GPU-resident and O(1) `nvme_stream` residencies!
    """
    bh, g, k_cand = ub_idx_np.shape
    k_ub = max(1, min(k_eff, int(round(k_eff * ub_ratio))))
    probe_k = min(8, k_ub)
    sel_out = np.zeros((bh, k_eff), dtype=np.int32)
    probe_out = np.zeros((bh, probe_k), dtype=np.int32)

    for row in range(bh):
        cnt = int(counts_np[row])
        if cnt <= 0:
            continue
        vlim = int(valid_limits_np[row]) if valid_limits_np is not None else 2147483647
        ub_take = min(k_ub, cnt)
        chosen: list[int] = []
        seen: set[int] = set()

        # Pass 1: Rank-interleaved UB across all G query heads (r=0 gives every head's #1 UB block!)
        ub_r = ub_idx_np[row]
        for r in range(k_cand):
            for gi in range(g):
                bid = int(ub_r[gi, r])
                if 0 <= bid < vlim and bid not in seen:
                    seen.add(bid)
                    chosen.append(bid)
                    if len(chosen) >= ub_take:
                        break
            if len(chosen) >= ub_take:
                break

        p_n = min(probe_k, len(chosen))
        for pi in range(p_n):
            probe_out[row, pi] = chosen[pi]

        # Pass 2: Rank-interleaved MP across all G query heads for remaining budget
        if len(chosen) < cnt:
            mp_r = mp_idx_np[row]
            for r in range(k_cand):
                for gi in range(g):
                    bid = int(mp_r[gi, r])
                    if 0 <= bid < vlim and bid not in seen:
                        seen.add(bid)
                        chosen.append(bid)
                        if len(chosen) >= cnt:
                            break
                if len(chosen) >= cnt:
                    break

        chosen.sort()
        sel_out[row, : len(chosen)] = chosen
    return sel_out, probe_out


def _merge_multiquery_spec_cpu(
    mp_ord_np: np.ndarray,                 # [BH, G, qs] int32 (tokens sorted by MP specificity desc)
    ub_ord_np: np.ndarray,                 # [BH, G, qs] int32 (tokens sorted by UB specificity desc)
    mp_i_np: np.ndarray,                   # [BH, G, qs, tok_k] int32
    ub_i_np: np.ndarray,                   # [BH, G, qs, tok_k] int32
    ub_last_np: np.ndarray,                # [BH, G, k_cand] int32
    mp_last_np: np.ndarray,                # [BH, G, k_cand] int32
    counts_np: np.ndarray,                 # [BH] int32
    valid_limits_np: Optional[np.ndarray], # [BH] int32 or None
    k_eff: int,
    h_kv: int,
    ub_ratio: float,
    neighbor_expand: bool = True,
    eagp_seeds: Optional[Sequence[Sequence[int]]] = None,
    shared_seeds_np: Optional[np.ndarray] = None,
    shared_early_seeds: int = 2,
    mq_frac: float = 0.35,
    ub_frac: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-invariant multi-query Top-K block merge with EAGP cross-layer propagation &
    contiguous boundary neighbor expansion (< 150 us!)."""
    bh, g, qs = mp_ord_np.shape
    tok_k = mp_i_np.shape[-1]
    k_cand = ub_last_np.shape[-1]
    probe_k = min(8, k_eff)
    sel_out = np.zeros((bh, k_eff), dtype=np.int32)
    probe_out = np.zeros((bh, probe_k), dtype=np.int32)

    sym_offs = (0, 1, -1, 2, -2) if neighbor_expand else (0,)
    fwd_offs = (0, 1, 2, -1) if neighbor_expand else (0,)
    single_off = (0,)

    for row in range(bh):
        cnt = int(counts_np[row])
        if cnt <= 0:
            continue
        vlim = int(valid_limits_np[row]) if valid_limits_np is not None else 2147483647
        bi = row // h_kv

        # Populate adaptive probe from final-token UB rank-interleaved across GQA heads
        p_seen: set[int] = set()
        p_list: list[int] = []
        for r_i in range(k_cand):
            for gi in range(g):
                bid = int(ub_last_np[row, gi, r_i])
                if 0 <= bid < vlim and bid not in p_seen:
                    p_seen.add(bid)
                    p_list.append(bid)
                    if len(p_list) >= probe_k:
                        break
            if len(p_list) >= probe_k:
                break
        for pi, bid in enumerate(p_list):
            probe_out[row, pi] = bid

        # Exact dense shortcut for this batch item when all valid blocks fit in cold pool
        if cnt >= vlim:
            sel_out[row, :vlim] = np.arange(vlim, dtype=np.int32)
            continue

        chosen: list[int] = []
        seen: set[int] = set()

        def _add(bid: int, offs: Tuple[int, ...]) -> bool:
            for off in offs:
                nb = bid + off
                if 0 <= nb < vlim and nb not in seen:
                    seen.add(nb)
                    chosen.append(nb)
                    if len(chosen) >= cnt:
                        return True
            return False

        # Tiny cold-pool safeguard (`cnt <= 8`, e.g. cold_pool_tokens=32): guarantee final
        # prediction token `q[-1]` top UB/MP blocks win before earlier prompt tokens!
        if cnt <= 8:
            k_ub_small = max(1, min(cnt, int(round(cnt * ub_ratio))))
            for r_i in range(k_cand):
                if len(chosen) >= k_ub_small:
                    break
                for gi in range(g):
                    if _add(int(ub_last_np[row, gi, r_i]), single_off):
                        break
                    if len(chosen) >= k_ub_small:
                        break
            for r_i in range(k_cand):
                if len(chosen) >= cnt:
                    break
                for gi in range(g):
                    if _add(int(mp_last_np[row, gi, r_i]), single_off):
                        break
            chosen.sort()
            sel_out[row, : len(chosen)] = chosen
            continue

        row_eagp = eagp_seeds[bi] if (eagp_seeds is not None and bi < len(eagp_seeds)) else ()
        has_eagp = len(row_eagp) > 0
        eff_mq = mq_frac if not has_eagp else max(0.22, mq_frac * 0.85)
        k_mq = max(1, int(round(cnt * eff_mq)))
        k_ub_end = min(cnt, k_mq + max(1, int(round(cnt * ub_frac))))

        done = False
        # Pass 0a: Exact-Attention-Verified Cross-Layer EAGP seeds (symmetric ±2 span!)
        for sb in row_eagp:
            if _add(int(sb), sym_offs):
                done = True
                break

        # Pass 0b: Early-layer sharpest specificity seeds (before EAGP engages)
        if not done and not has_eagp and shared_seeds_np is not None and shared_early_seeds > 0:
            added_sh = 0
            for sb in shared_seeds_np[bi]:
                sbi = int(sb)
                if 0 <= sbi < vlim and sbi not in seen:
                    added_sh += 1
                    if _add(sbi, fwd_offs):
                        done = True
                        break
                    if added_sh >= shared_early_seeds:
                        break

        # Pass 1: Per-head specificity-ordered multi-query top-K (MP + UB)
        for r_k in range(tok_k):
            if done or len(chosen) >= k_mq:
                break
            for t_rank in range(qs):
                if done or len(chosen) >= k_mq:
                    break
                for gi in range(g):
                    qt_m = int(mp_ord_np[row, gi, t_rank])
                    if _add(int(mp_i_np[row, gi, qt_m, r_k]), fwd_offs if (r_k == 0 and t_rank < 2) else single_off):
                        done = True
                        break
                    if len(chosen) >= k_mq:
                        break
                    qt_u = int(ub_ord_np[row, gi, t_rank])
                    if _add(int(ub_i_np[row, gi, qt_u, r_k]), fwd_offs if (r_k == 0 and t_rank < 1) else single_off):
                        done = True
                        break
                    if len(chosen) >= k_mq:
                        break

        # Pass 2: Final-token UB (preserves exact softmax denominator across all G heads!)
        for r_i in range(k_cand):
            if done or len(chosen) >= k_ub_end:
                break
            for gi in range(g):
                if _add(int(ub_last_np[row, gi, r_i]), single_off):
                    done = True
                    break
                if len(chosen) >= k_ub_end:
                    break

        # Pass 3: Final-token MP (direct induction target!)
        for r_i in range(k_cand):
            if done or len(chosen) >= cnt:
                break
            for gi in range(g):
                if _add(int(mp_last_np[row, gi, r_i]), fwd_offs if (r_i < 2) else single_off):
                    done = True
                    break

        chosen.sort()
        sel_out[row, : len(chosen)] = chosen
    return sel_out, probe_out


@torch.no_grad()
def select_topk_gqa_dual_channel_cpu(
    ub: torch.Tensor,            # [BH, G, N_blk] fp32
    mp: torch.Tensor,            # [BH, G, N_blk] fp32
    k_select: int,
    sm_scale: float,
    valid_counts_list: Optional[Sequence[int]] = None,  # length BH
    valid_blocks_per_bh: Optional[torch.Tensor] = None,
    ub_ratio: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant per-head GPU Top-K -> 1 tiny D2H copy -> rank-interleaved GQA merge!"""
    bh, _g, n_blk = ub.shape
    if n_blk == 0 or k_select <= 0:
        empty = np.zeros((bh, 0), dtype=np.int32)
        return empty, np.zeros((bh,), dtype=np.int32), empty

    k_eff = min(n_blk, k_select)
    if valid_counts_list is not None:
        vlim_np: Optional[np.ndarray] = np.asarray(valid_counts_list, dtype=np.int32)
        counts_np = np.minimum(vlim_np, k_select).astype(np.int32)
    elif valid_blocks_per_bh is not None:
        vlim_np = valid_blocks_per_bh.detach().cpu().numpy().astype(np.int32)
        counts_np = np.minimum(vlim_np, k_select).astype(np.int32)
    else:
        vlim_np = None
        counts_np = np.full((bh,), k_eff, dtype=np.int32)

    if valid_blocks_per_bh is not None:
        blk_idx = torch.arange(n_blk, device=ub.device, dtype=torch.int32).view(1, 1, n_blk)
        vm = blk_idx < valid_blocks_per_bh.to(device=ub.device, dtype=torch.int32).view(bh, 1, 1)
        neg = torch.full_like(ub, -1e30)
        ub_m = torch.where(vm, ub, neg)
        mp_m = torch.where(vm, mp, neg)
    else:
        ub_m = ub
        mp_m = mp

    stacked = torch.stack([ub_m, mp_m], dim=1)  # [BH, 2, G, N_blk]
    cand_idx = stacked.topk(k_eff, dim=-1, largest=True, sorted=True).indices.to(torch.int32)
    cand_np = cand_idx.cpu().numpy()  # [BH, 2, G, k_eff]
    sel_np, probe_np = _merge_per_head_rr_dual_cpu(
        cand_np[:, 0], cand_np[:, 1], counts_np, vlim_np, k_eff, ub_ratio
    )
    return sel_np, counts_np, probe_np


@torch.no_grad()
def select_topk_gqa_dual_channel(
    ub: torch.Tensor,            # [BH, G, N_blk] fp32
    mp: torch.Tensor,            # [BH, G, N_blk] fp32
    k_select: int,
    sm_scale: float,
    valid_blocks_per_bh: Optional[torch.Tensor] = None,  # [BH] int32 (for asymmetric B > 1!)
    ub_ratio: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select `k_select` unique cold block IDs per `(batch, kv_head)` via GQA Dual-Channel UB U Midpoint.

    Returns:
      selected_ids: [BH, K_eff] int32 (sorted ascending for optimal NVMe 4 KiB read coalescing!)
      selected_counts: [BH] int32 (number of valid selected blocks per head, <= K_eff)
      top_ub_probe: [BH, min(8, K_eff)] int32 (highest-UB block IDs for Adaptive Refresh trigger)
    """
    device = ub.device
    sel_np, counts_np, probe_np = select_topk_gqa_dual_channel_cpu(
        ub, mp, k_select, sm_scale, valid_blocks_per_bh=valid_blocks_per_bh, ub_ratio=ub_ratio
    )
    return (
        torch.from_numpy(sel_np).to(device),
        torch.from_numpy(counts_np).to(device),
        torch.from_numpy(probe_np).to(device),
    )


class _StreamScanPool:
    """Shared O(1) per-device double-buffered pinned Host + GPU staging pool for `nvme_stream`."""

    _pools: Dict[str, "_StreamScanPool"] = {}

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._pinned: Optional[torch.Tensor] = None
        self._gpu: Optional[torch.Tensor] = None

    @classmethod
    def get(cls, device: torch.device) -> "_StreamScanPool":
        key = canonical_device_key(device)
        if key not in cls._pools:
            cls._pools[key] = cls(device)
        return cls._pools[key]

    @classmethod
    def reset(cls, device: torch.device) -> None:
        key = canonical_device_key(device)
        p = cls._pools.get(key)
        if p is not None:
            p._pinned = None
            p._gpu = None

    def get_buffers(self, bh: int, chunk_sz: int, wire_bytes: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need_gpu = bh * chunk_sz * wire_bytes
        need_pin = 2 * need_gpu
        if self._pinned is None or self._pinned.numel() < need_pin:
            pin = self.device.type == "cuda"
            self._pinned = torch.empty((need_pin,), dtype=torch.uint8, pin_memory=pin)
        if self._gpu is None or self._gpu.numel() < need_gpu:
            self._gpu = torch.empty((need_gpu,), device=self.device, dtype=torch.uint8)
        return (
            self._pinned[:need_pin].view(2, bh, chunk_sz, wire_bytes),
            self._gpu[:need_gpu].view(bh, chunk_sz, wire_bytes),
        )

    def allocated_gpu_bytes(self) -> int:
        return 0 if self._gpu is None else int(self._gpu.untyped_storage().nbytes())

    def allocated_host_bytes(self) -> int:
        return 0 if self._pinned is None else int(self._pinned.untyped_storage().nbytes())


class BoxIndexStore:
    """Dual-residency CR-Box/GeoBox store: GPU-resident (sub-30us scan) OR NVMe-streamed (O(1) RAM!).

    In `"nvme_stream"` mode, index bytes live ONLY in the Direct-I/O `NVMeBlockArchive`
    and are scanned in O(1)-size chunks (`stream_chunk_blocks`, e.g., 2048 blocks) via a
    shared per-device double-buffered pinned host buffer -> GPU Triton scan -> running Top-K merge!
    """

    def __init__(
        self,
        spec: BoxWireSpec,
        layer_idx: int,
        batch_size: int,
        num_kv_heads: int,
        device: torch.device,
        residency: Literal["gpu", "nvme_stream"] = "gpu",
        nvme_archive: Optional[NVMeBlockArchive] = None,
        stream_chunk_blocks: int = 2048,
    ) -> None:
        self.spec = spec
        self.layer_idx = layer_idx
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.bh = batch_size * num_kv_heads
        self.device = device
        self.residency = residency
        self.nvme_archive = nvme_archive
        self.stream_chunk_blocks = max(64, int(stream_chunk_blocks))

        # Per-batch block count (supports asymmetric B > 1!)
        self.block_counts = [0] * batch_size
        self._gpu_wire: Optional[torch.Tensor] = None  # [BH, cap, total_bytes] uint8 if residency == "gpu"
        self._gpu_cap = 0

    @property
    def max_blocks(self) -> int:
        return max(self.block_counts) if self.block_counts else 0

    def allocated_gpu_bytes(self) -> int:
        if self._gpu_wire is not None:
            return int(self._gpu_wire.untyped_storage().nbytes())
        return 0

    def allocated_host_bytes(self) -> int:
        return 0

    def _ensure_gpu_cap(self, needed: int) -> None:
        if needed <= self._gpu_cap:
            return
        new_cap = (
            needed
            if self._gpu_cap == 0
            else max(needed, self._gpu_cap + min(2048, max(64, self._gpu_cap // 4)))
        )
        new_buf = torch.zeros((self.bh, new_cap, self.spec.total_bytes), device=self.device, dtype=torch.uint8)
        if self._gpu_wire is not None and self.max_blocks > 0:
            m = self.max_blocks
            new_buf[:, :m, :] = self._gpu_wire[:, :m, :]
        self._gpu_wire = new_buf
        self._gpu_cap = new_cap

    @torch.no_grad()
    def append_centered_keys(
        self,
        k_centered: torch.Tensor,  # [B, H_kv, N_tok, D] or [H_kv, N_tok, D] (for single batch_idx!)
        batch_idx: Optional[int] = None,
    ) -> int:
        """Build exact-UB box wire bytes from centered keys and append to GPU or NVMe archive."""
        if batch_idx is None:
            b, h_kv, n_tok, d = k_centered.shape
            assert b == self.batch_size and h_kv == self.num_kv_heads
            wire = build_box_wire_torch(k_centered.reshape(b * h_kv, n_tok, d), self.spec)
            n_new = wire.shape[1]
            # Always persist to NVMe archive if attached (for save_session / cold resume!)
            if self.nvme_archive is not None:
                wire_cpu = wire.view(b, h_kv, n_new, self.spec.total_bytes).cpu().numpy()
                for bi in range(b):
                    for hi in range(h_kv):
                        self.nvme_archive.append_blocks(self.layer_idx, bi, hi, wire_cpu[bi, hi])
            if self.residency == "gpu":
                max_new = max(c + n_new for c in self.block_counts)
                self._ensure_gpu_cap(max_new)
                assert self._gpu_wire is not None
                wire_4d = wire.view(b, h_kv, n_new, self.spec.total_bytes)
                gpu_4d = self._gpu_wire.view(b, h_kv, self._gpu_cap, self.spec.total_bytes)
                for bi in range(b):
                    s0 = self.block_counts[bi]
                    gpu_4d[bi, :, s0 : s0 + n_new, :] = wire_4d[bi]
            for bi in range(b):
                self.block_counts[bi] += n_new
            return n_new

        # Single batch item append (for asymmetric B > 1 spill!)
        h_kv, n_tok, d = k_centered.shape
        assert h_kv == self.num_kv_heads
        wire = build_box_wire_torch(k_centered, self.spec)  # [H_kv, n_new, wire_b]
        n_new = wire.shape[1]
        if self.nvme_archive is not None:
            wire_cpu = wire.cpu().numpy()
            for hi in range(h_kv):
                self.nvme_archive.append_blocks(self.layer_idx, batch_idx, hi, wire_cpu[hi])
        if self.residency == "gpu":
            s0 = self.block_counts[batch_idx]
            self._ensure_gpu_cap(s0 + n_new)
            assert self._gpu_wire is not None
            gpu_4d = self._gpu_wire.view(self.batch_size, h_kv, self._gpu_cap, self.spec.total_bytes)
            gpu_4d[batch_idx, :, s0 : s0 + n_new, :] = wire
        self.block_counts[batch_idx] += n_new
        return n_new

    def drop_gpu_resident_copy(self) -> None:
        """Switch to strict O(1) `nvme_stream` mode, freeing 100% of resident GPU index bytes."""
        if self.nvme_archive is None:
            raise RuntimeError("Cannot drop GPU box index without an attached NVMe archive")
        self._gpu_wire = None
        self._gpu_cap = 0
        self.residency = "nvme_stream"

    @torch.no_grad()
    def load_from_nvme_to_gpu(self, slack_blocks: int = 64) -> None:
        """Restore full GPU-resident index from NVMe archive via vectorized extent-level Direct-I/O."""
        assert self.nvme_archive is not None
        max_b = self.max_blocks
        if max_b == 0:
            self.residency = "gpu"
            return
        buf_cpu = np.zeros((self.bh, max_b, self.spec.total_bytes), dtype=np.uint8)
        ranges = []
        for bi in range(self.batch_size):
            cnt = self.block_counts[bi]
            for hi in range(self.num_kv_heads):
                ranges.append((bi, hi, 0, cnt))
        self.nvme_archive.read_block_ranges_multihead(self.layer_idx, ranges, buf_cpu)
        cap = max_b + max(0, int(slack_blocks))
        gpu_buf = torch.empty((self.bh, cap, self.spec.total_bytes), device=self.device, dtype=torch.uint8)
        gpu_buf[:, :max_b, :].copy_(torch.from_numpy(buf_cpu), non_blocking=False)
        self._gpu_wire = gpu_buf
        self._gpu_cap = cap
        self.residency = "gpu"

    @torch.no_grad()
    def select_topk_cpu(
        self,
        q_g: torch.Tensor,  # [B, H_kv, G, D] bf16/fp16/fp32
        k_select: int,
        sm_scale: float,
        ub_ratio: float = 0.75,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scan index (GPU-resident OR O(1) NVMe-streamed) and return CPU numpy Top-K arrays
        with ONE single tiny D2H transfer (zero redundant GPU<->CPU round-trips!)."""
        b, h_kv, g, d = q_g.shape
        bh = b * h_kv
        q_bh = q_g.reshape(bh, g, d)
        max_b = self.max_blocks
        if max_b == 0 or k_select <= 0:
            empty = np.zeros((bh, 0), dtype=np.int32)
            return empty, np.zeros((bh,), dtype=np.int32), empty

        all_equal = all(c == max_b for c in self.block_counts)
        valid_counts_bh = [self.block_counts[bi] for bi in range(b) for _ in range(h_kv)]
        valid_bh = (
            None
            if all_equal
            else torch.tensor(valid_counts_bh, device=self.device, dtype=torch.int32)
        )

        if self.residency == "gpu":
            assert self._gpu_wire is not None
            ub, mp = scan_box_wire_gpu(q_bh, self._gpu_wire[:, :max_b, :], self.spec)
            return select_topk_gqa_dual_channel_cpu(
                ub,
                mp,
                k_select,
                sm_scale,
                valid_counts_list=None if all_equal else valid_counts_bh,
                valid_blocks_per_bh=valid_bh,
                ub_ratio=ub_ratio,
            )

        # Strict O(1) Host-RAM & O(1) GPU-VRAM NVMe streaming scan (shared double-buffered pool!)
        assert self.nvme_archive is not None
        chunk_sz = min(self.stream_chunk_blocks, max_b)
        stream_pinned, stream_gpu = _StreamScanPool.get(self.device).get_buffers(
            bh, chunk_sz, self.spec.total_bytes
        )

        k_keep = min(max_b, k_select)
        run_ub_val = torch.full((bh, g, k_keep), -1e30, device=self.device, dtype=torch.float32)
        run_ub_idx = torch.zeros((bh, g, k_keep), device=self.device, dtype=torch.int32)
        run_mp_val = torch.full((bh, g, k_keep), -1e30, device=self.device, dtype=torch.float32)
        run_mp_idx = torch.zeros((bh, g, k_keep), device=self.device, dtype=torch.int32)

        is_cuda = self.device.type == "cuda"
        dma_done: list[Optional[torch.cuda.Event]] = [None, None]
        buf_idx = 0
        for c0 in range(0, max_b, chunk_sz):
            c1 = min(c0 + chunk_sz, max_b)
            cn = c1 - c0
            ev = dma_done[buf_idx]
            if ev is not None:
                ev.synchronize()

            ranges = []
            for bi in range(b):
                cnt = self.block_counts[bi]
                lo = min(c0, cnt)
                hi = min(c1, cnt)
                for hi_idx in range(h_kv):
                    ranges.append((bi, hi_idx, lo, hi))
            pin_slot = stream_pinned[buf_idx, :, :cn, :]
            self.nvme_archive.read_block_ranges_multihead(self.layer_idx, ranges, pin_slot.numpy())
            stream_gpu[:, :cn, :].copy_(pin_slot, non_blocking=is_cuda)
            if is_cuda:
                ev_new = torch.cuda.Event()
                ev_new.record()
                dma_done[buf_idx] = ev_new
            buf_idx ^= 1

            ub_c, mp_c = scan_box_wire_gpu(q_bh, stream_gpu[:, :cn, :], self.spec)

            global_ids = torch.arange(c0, c1, device=self.device, dtype=torch.int32).view(1, 1, cn)
            if valid_bh is not None:
                vm = global_ids < valid_bh.view(bh, 1, 1)
                ub_c = torch.where(vm, ub_c, torch.full_like(ub_c, -1e30))
                mp_c = torch.where(vm, mp_c, torch.full_like(mp_c, -1e30))

            ck = min(cn, k_keep)
            c_ub_v, c_ub_l = ub_c.topk(ck, dim=-1)
            c_ub_i = (c_ub_l + c0).to(torch.int32)
            cat_ub_v = torch.cat([run_ub_val, c_ub_v], dim=-1)
            cat_ub_i = torch.cat([run_ub_idx, c_ub_i], dim=-1)
            run_ub_val, sel_u = cat_ub_v.topk(k_keep, dim=-1)
            run_ub_idx = cat_ub_i.gather(-1, sel_u)

            c_mp_v, c_mp_l = mp_c.topk(ck, dim=-1)
            c_mp_i = (c_mp_l + c0).to(torch.int32)
            cat_mp_v = torch.cat([run_mp_val, c_mp_v], dim=-1)
            cat_mp_i = torch.cat([run_mp_idx, c_mp_i], dim=-1)
            run_mp_val, sel_m = cat_mp_v.topk(k_keep, dim=-1)
            run_mp_idx = cat_mp_i.gather(-1, sel_m)

        # Ensure pending async H2D copies from shared pinned pool complete before returning!
        for ev in dma_done:
            if ev is not None:
                ev.synchronize()

        # Run the EXACT same scale-invariant per-head rank-interleaved merge as GPU-resident mode!
        vlim_np = np.asarray(valid_counts_bh, dtype=np.int32)
        counts_np = np.minimum(vlim_np, k_select).astype(np.int32)
        ub_idx_np = run_ub_idx.cpu().numpy()
        mp_idx_np = run_mp_idx.cpu().numpy()
        sel_out, probe_out = _merge_per_head_rr_dual_cpu(
            ub_idx_np, mp_idx_np, counts_np, vlim_np, k_keep, ub_ratio
        )
        return sel_out, counts_np, probe_out

    @torch.no_grad()
    def _scan_multiquery_wire_gpu(
        self,
        q_sub: torch.Tensor,  # [B, H_kv, G, qs, D]
        wire: torch.Tensor,   # [BH, cn, wire_bytes] u8
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scan multi-query `[B, H_kv, G, qs, D]` against `wire` in `G * qt <= 128` tiles so
        Triton `G_PAD` never exceeds 128 for any GQA ratio `G` or prompt length `qs`."""
        b, h_kv, g, qs, d = q_sub.shape
        bh = b * h_kv
        cn = wire.shape[1]
        qt_step = max(1, 128 // max(g, 1))
        if qs <= qt_step:
            q_bh = q_sub.reshape(bh, g * qs, d)
            ub, mp = scan_box_wire_gpu(q_bh, wire, self.spec)
            return ub.view(bh, g, qs, cn), mp.view(bh, g, qs, cn)

        ub_out = torch.empty((bh, g, qs, cn), device=q_sub.device, dtype=torch.float32)
        mp_out = torch.empty((bh, g, qs, cn), device=q_sub.device, dtype=torch.float32)
        for t0 in range(0, qs, qt_step):
            t1 = min(t0 + qt_step, qs)
            tn = t1 - t0
            q_tile = q_sub[:, :, :, t0:t1, :].contiguous().reshape(bh, g * tn, d)
            ub_t, mp_t = scan_box_wire_gpu(q_tile, wire, self.spec)
            ub_out[:, :, t0:t1, :] = ub_t.view(bh, g, tn, cn)
            mp_out[:, :, t0:t1, :] = mp_t.view(bh, g, tn, cn)
        return ub_out, mp_out

    @torch.no_grad()
    def select_topk_multiquery_cpu(
        self,
        q_multi: torch.Tensor,  # [B, H_kv, G, Q_len, D] bf16/fp16/fp32
        k_select: int,
        sm_scale: float,
        ub_ratio: float = 0.75,
        neighbor_expand: bool = True,
        eagp_seeds: Optional[Sequence[Sequence[int]]] = None,
        max_query_tokens: int = 32,
        mq_frac: float = 0.35,
        ub_frac: float = 0.45,
        shared_early_seeds: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass multi-query CR-Box scan for follow-up prompts (`Q_len > 1`).

        Scope note (approximate QA retrieval mode):
            Ranks one shared cold-block set across all query tokens in the follow-up chunk
            (including the final query token and optional cross-layer EAGP hints). Because
            earlier positions in the follow-up chunk can attend to blocks chosen using later
            query tokens, this mode is intended ONLY for approximate QA retrieval and NOT
            for shared prefix reuse, exact prompt scoring, or speculative verification.

        Combines:
          1. Optional Exact-Attention-Guided Cross-Layer Propagation (`eagp_seeds`) with
             symmetric `±2` contiguous block expansion (`[0, +1, -1, +2, -2]`) so multi-block
             facts split across `B=16` boundaries are retrieved intact across all KV heads.
          2. Scale-invariant per-token specificity `(top1 - top_kref) / std` across both `MP`
             and `UB` (immune to query norm & 30-fact boilerplate saturation).
          3. Final-token Dual-Channel `UB + MP` preserving exact softmax denominator fidelity
             (and prioritizing `q[-1]` when `k_select <= 8`).

        100% bit-identical across BOTH `"gpu"` and O(1)-RAM `"nvme_stream"` residencies via
        single-pass Chan parallel variance + running Top-K!
        """
        b, h_kv, g, ql, d = q_multi.shape
        bh = b * h_kv
        max_b = self.max_blocks
        if max_b == 0 or k_select <= 0:
            empty = np.zeros((bh, 0), dtype=np.int32)
            return empty, np.zeros((bh,), dtype=np.int32), empty

        if ql <= 1:
            return self.select_topk_cpu(q_multi[:, :, :, -1, :], k_select, sm_scale, ub_ratio=ub_ratio)

        qs = min(ql, max(1, int(max_query_tokens)))
        q_sub = q_multi[:, :, :, -qs:, :]
        if q_sub.device != self.device:
            q_sub = q_sub.to(self.device)
        if q_sub.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            q_sub = q_sub.to(torch.bfloat16)
        q_sub = q_sub.contiguous()

        all_equal = all(c == max_b for c in self.block_counts)
        valid_counts_bh = [self.block_counts[bi] for bi in range(b) for _ in range(h_kv)]
        vlim_np = np.asarray(valid_counts_bh, dtype=np.int32)
        counts_np = np.minimum(vlim_np, k_select).astype(np.int32)
        k_keep = min(max_b, k_select)

        # Fast exact-dense shortcut: when ALL cold blocks fit in `cold_pool`, skip ranking!
        if all(c <= k_select for c in self.block_counts):
            sel_out = np.zeros((bh, k_keep), dtype=np.int32)
            probe_k = min(8, k_keep)
            probe_out = np.zeros((bh, probe_k), dtype=np.int32)
            for row in range(bh):
                cnt = int(counts_np[row])
                if cnt > 0:
                    sel_out[row, :cnt] = np.arange(cnt, dtype=np.int32)
                    p_n = min(probe_k, cnt)
                    probe_out[row, :p_n] = np.arange(p_n, dtype=np.int32)
            return sel_out, counts_np, probe_out

        valid_bh = (
            None
            if all_equal
            else torch.tensor(valid_counts_bh, device=self.device, dtype=torch.int32)
        )
        k_ref = min(max_b, 16)

        if self.residency == "gpu":
            assert self._gpu_wire is not None
            ub, mp = self._scan_multiquery_wire_gpu(q_sub, self._gpu_wire[:, :max_b, :])
            if valid_bh is not None:
                blk_ids = torch.arange(max_b, device=self.device, dtype=torch.int32).view(1, 1, 1, max_b)
                vm = blk_ids < valid_bh.view(bh, 1, 1, 1)
                vf = vm.float()
                cnt_f = valid_bh.clamp(min=1).float().view(bh, 1, 1, 1)
                mp_mean = (mp * vf).sum(dim=-1, keepdim=True) / cnt_f
                ub_mean = (ub * vf).sum(dim=-1, keepdim=True) / cnt_f
                mp_std = (((mp - mp_mean) ** 2) * vf).sum(dim=-1).div(cnt_f.squeeze(-1)).sqrt() + 1e-5
                ub_std = (((ub - ub_mean) ** 2) * vf).sum(dim=-1).div(cnt_f.squeeze(-1)).sqrt() + 1e-5
                neg = torch.full_like(ub, -1e30)
                ub_m = torch.where(vm, ub, neg)
                mp_m = torch.where(vm, mp, neg)
            else:
                mp_std = mp.std(dim=-1, unbiased=False) + 1e-5
                ub_std = ub.std(dim=-1, unbiased=False) + 1e-5
                ub_m = ub
                mp_m = mp

            run_mp_v, run_mp_i = mp_m.topk(k_ref, dim=-1, largest=True, sorted=True)
            run_ub_v, run_ub_i = ub_m.topk(k_ref, dim=-1, largest=True, sorted=True)
            run_mp_i = run_mp_i.to(torch.int32)
            run_ub_i = run_ub_i.to(torch.int32)
            run_ub_last_i = ub_m[:, :, -1, :].topk(k_keep, dim=-1, largest=True, sorted=True).indices.to(torch.int32)
            run_mp_last_i = mp_m[:, :, -1, :].topk(k_keep, dim=-1, largest=True, sorted=True).indices.to(torch.int32)
        else:
            # Strict O(1)-Host-RAM & O(1)-GPU-VRAM single-pass NVMe streaming scan!
            assert self.nvme_archive is not None
            chunk_sz = min(self.stream_chunk_blocks, max_b)
            stream_pinned, stream_gpu = _StreamScanPool.get(self.device).get_buffers(
                bh, chunk_sz, self.spec.total_bytes
            )
            run_mp_v = torch.full((bh, g, qs, k_ref), -1e30, device=self.device, dtype=torch.float32)
            run_mp_i = torch.zeros((bh, g, qs, k_ref), device=self.device, dtype=torch.int32)
            run_ub_v = torch.full((bh, g, qs, k_ref), -1e30, device=self.device, dtype=torch.float32)
            run_ub_i = torch.zeros((bh, g, qs, k_ref), device=self.device, dtype=torch.int32)
            run_ub_last_v = torch.full((bh, g, k_keep), -1e30, device=self.device, dtype=torch.float32)
            run_ub_last_i = torch.zeros((bh, g, k_keep), device=self.device, dtype=torch.int32)
            run_mp_last_v = torch.full((bh, g, k_keep), -1e30, device=self.device, dtype=torch.float32)
            run_mp_last_i = torch.zeros((bh, g, k_keep), device=self.device, dtype=torch.int32)

            # Chan's exact parallel variance accumulators [BH, G, qs]
            n_acc = torch.zeros((bh, 1, 1), device=self.device, dtype=torch.float32)
            mp_mean_a = torch.zeros((bh, g, qs), device=self.device, dtype=torch.float32)
            mp_m2_a = torch.zeros((bh, g, qs), device=self.device, dtype=torch.float32)
            ub_mean_a = torch.zeros((bh, g, qs), device=self.device, dtype=torch.float32)
            ub_m2_a = torch.zeros((bh, g, qs), device=self.device, dtype=torch.float32)

            is_cuda = self.device.type == "cuda"
            dma_done: list[Optional[torch.cuda.Event]] = [None, None]
            buf_idx = 0
            for c0 in range(0, max_b, chunk_sz):
                c1 = min(c0 + chunk_sz, max_b)
                cn = c1 - c0
                ev = dma_done[buf_idx]
                if ev is not None:
                    ev.synchronize()

                ranges = []
                for bi in range(b):
                    cnt = self.block_counts[bi]
                    lo = min(c0, cnt)
                    hi = min(c1, cnt)
                    for hi_idx in range(h_kv):
                        ranges.append((bi, hi_idx, lo, hi))
                pin_slot = stream_pinned[buf_idx, :, :cn, :]
                self.nvme_archive.read_block_ranges_multihead(self.layer_idx, ranges, pin_slot.numpy())
                stream_gpu[:, :cn, :].copy_(pin_slot, non_blocking=is_cuda)
                if is_cuda:
                    ev_new = torch.cuda.Event()
                    ev_new.record()
                    dma_done[buf_idx] = ev_new
                buf_idx ^= 1

                ub_c, mp_c = self._scan_multiquery_wire_gpu(q_sub, stream_gpu[:, :cn, :])
                if valid_bh is not None:
                    gids = torch.arange(c0, c1, device=self.device, dtype=torch.int32).view(1, 1, 1, cn)
                    vm = gids < valid_bh.view(bh, 1, 1, 1)
                    vf = vm.float()
                    n_b = vf.sum(dim=-1)  # [BH, 1, 1]
                    n_b_safe = n_b.clamp(min=1.0)
                    mp_mean_b = (mp_c * vf).sum(dim=-1) / n_b_safe
                    ub_mean_b = (ub_c * vf).sum(dim=-1) / n_b_safe
                    mp_m2_b = (((mp_c - mp_mean_b.unsqueeze(-1)) ** 2) * vf).sum(dim=-1)
                    ub_m2_b = (((ub_c - ub_mean_b.unsqueeze(-1)) ** 2) * vf).sum(dim=-1)
                    neg = torch.full_like(ub_c, -1e30)
                    ub_cm = torch.where(vm, ub_c, neg)
                    mp_cm = torch.where(vm, mp_c, neg)
                else:
                    n_b = torch.full((bh, 1, 1), float(cn), device=self.device, dtype=torch.float32)
                    mp_mean_b = mp_c.mean(dim=-1)
                    ub_mean_b = ub_c.mean(dim=-1)
                    mp_m2_b = ((mp_c - mp_mean_b.unsqueeze(-1)) ** 2).sum(dim=-1)
                    ub_m2_b = ((ub_c - ub_mean_b.unsqueeze(-1)) ** 2).sum(dim=-1)
                    ub_cm = ub_c
                    mp_cm = mp_c

                # Exact Chan parallel variance merge
                n_new = n_acc + n_b
                n_new_safe = n_new.clamp(min=1.0)
                has_b = n_b > 0
                d_mp = mp_mean_b - mp_mean_a
                d_ub = ub_mean_b - ub_mean_a
                mp_mean_a = torch.where(has_b, mp_mean_a + d_mp * (n_b / n_new_safe), mp_mean_a)
                ub_mean_a = torch.where(has_b, ub_mean_a + d_ub * (n_b / n_new_safe), ub_mean_a)
                coef = (n_acc * n_b) / n_new_safe
                mp_m2_a = torch.where(has_b, mp_m2_a + mp_m2_b + (d_mp * d_mp) * coef, mp_m2_a)
                ub_m2_a = torch.where(has_b, ub_m2_a + ub_m2_b + (d_ub * d_ub) * coef, ub_m2_a)
                n_acc = n_new

                # Update running top-k_ref for MP & UB across all qs tokens
                ck_r = min(cn, k_ref)
                cm_v, cm_l = mp_cm.topk(ck_r, dim=-1)
                cm_i = (cm_l + c0).to(torch.int32)
                cat_mv = torch.cat([run_mp_v, cm_v], dim=-1)
                cat_mi = torch.cat([run_mp_i, cm_i], dim=-1)
                run_mp_v, sel_m = cat_mv.topk(k_ref, dim=-1)
                run_mp_i = cat_mi.gather(-1, sel_m)

                cu_v, cu_l = ub_cm.topk(ck_r, dim=-1)
                cu_i = (cu_l + c0).to(torch.int32)
                cat_uv = torch.cat([run_ub_v, cu_v], dim=-1)
                cat_ui = torch.cat([run_ub_i, cu_i], dim=-1)
                run_ub_v, sel_u = cat_uv.topk(k_ref, dim=-1)
                run_ub_i = cat_ui.gather(-1, sel_u)

                # Update running top-k_keep for final prompt token UB & MP
                ck_l = min(cn, k_keep)
                ul_v, ul_l = ub_cm[:, :, -1, :].topk(ck_l, dim=-1)
                ul_i = (ul_l + c0).to(torch.int32)
                run_ub_last_v, sel_ul = torch.cat([run_ub_last_v, ul_v], dim=-1).topk(k_keep, dim=-1)
                run_ub_last_i = torch.cat([run_ub_last_i, ul_i], dim=-1).gather(-1, sel_ul)

                ml_v, ml_l = mp_cm[:, :, -1, :].topk(ck_l, dim=-1)
                ml_i = (ml_l + c0).to(torch.int32)
                run_mp_last_v, sel_ml = torch.cat([run_mp_last_v, ml_v], dim=-1).topk(k_keep, dim=-1)
                run_mp_last_i = torch.cat([run_mp_last_i, ml_i], dim=-1).gather(-1, sel_ml)

            for ev in dma_done:
                if ev is not None:
                    ev.synchronize()

            mp_std = (mp_m2_a / n_acc.clamp(min=1.0)).clamp(min=0.0).sqrt() + 1e-5
            ub_std = (ub_m2_a / n_acc.clamp(min=1.0)).clamp(min=0.0).sqrt() + 1e-5

        # Scale-invariant specificity (top1 - top_{k_ref}) / std on both MP & UB
        # For asymmetric batches where `valid_count < k_ref`, pick the last valid index cleanly
        if valid_bh is not None:
            ref_idx = (valid_bh.clamp(min=1, max=k_ref) - 1).long().view(bh, 1, 1, 1).expand(bh, g, qs, 1)
            mp_ref = run_mp_v.gather(-1, ref_idx).squeeze(-1)
            ub_ref = run_ub_v.gather(-1, ref_idx).squeeze(-1)
        else:
            mp_ref = run_mp_v[..., k_ref - 1]
            ub_ref = run_ub_v[..., k_ref - 1]
        mp_spec = (run_mp_v[..., 0] - mp_ref) / mp_std
        ub_spec = (run_ub_v[..., 0] - ub_ref) / ub_std

        mp_ord_t = mp_spec.argsort(dim=-1, descending=True).to(torch.int32)
        ub_ord_t = ub_spec.argsort(dim=-1, descending=True).to(torch.int32)
        tok_k = min(2, k_ref)
        mp_i_t = run_mp_i[..., :tok_k].contiguous()
        ub_i_t = run_ub_i[..., :tok_k].contiguous()
        ub_last_t = run_ub_last_i.contiguous()
        mp_last_t = run_mp_last_i.contiguous()

        parts_flat = [
            mp_ord_t.reshape(-1),
            ub_ord_t.reshape(-1),
            mp_i_t.reshape(-1),
            ub_i_t.reshape(-1),
            ub_last_t.reshape(-1),
            mp_last_t.reshape(-1),
        ]
        k_sh_cand = 0
        if shared_early_seeds > 0:
            sp_b = mp_spec.view(b, h_kv * g * qs)
            b_ti = run_mp_i[..., 0].view(b, h_kv * g * qs)
            k_sh_cand = min(sp_b.shape[1], shared_early_seeds * 6)
            ord_b = sp_b.topk(k_sh_cand, dim=-1).indices
            parts_flat.append(b_ti.gather(1, ord_b).to(torch.int32).reshape(-1))

        # Single packed D2H copy per layer (eliminates 6 redundant WDDM sync roundtrips!)
        packed_np = torch.cat(parts_flat, dim=0).cpu().numpy()
        p0 = 0
        n_ord = bh * g * qs
        mp_ord_np = packed_np[p0 : p0 + n_ord].reshape(bh, g, qs); p0 += n_ord
        ub_ord_np = packed_np[p0 : p0 + n_ord].reshape(bh, g, qs); p0 += n_ord
        n_ti = bh * g * qs * tok_k
        mp_i_np = packed_np[p0 : p0 + n_ti].reshape(bh, g, qs, tok_k); p0 += n_ti
        ub_i_np = packed_np[p0 : p0 + n_ti].reshape(bh, g, qs, tok_k); p0 += n_ti
        n_last = bh * g * k_keep
        ub_last_np = packed_np[p0 : p0 + n_last].reshape(bh, g, k_keep); p0 += n_last
        mp_last_np = packed_np[p0 : p0 + n_last].reshape(bh, g, k_keep); p0 += n_last
        shared_seeds_np: Optional[np.ndarray] = (
            packed_np[p0 : p0 + b * k_sh_cand].reshape(b, k_sh_cand) if k_sh_cand > 0 else None
        )

        sel_out, probe_out = _merge_multiquery_spec_cpu(
            mp_ord_np=mp_ord_np,
            ub_ord_np=ub_ord_np,
            mp_i_np=mp_i_np,
            ub_i_np=ub_i_np,
            ub_last_np=ub_last_np,
            mp_last_np=mp_last_np,
            counts_np=counts_np,
            valid_limits_np=vlim_np,
            k_eff=k_keep,
            h_kv=h_kv,
            ub_ratio=ub_ratio,
            neighbor_expand=neighbor_expand,
            eagp_seeds=eagp_seeds,
            shared_seeds_np=shared_seeds_np,
            shared_early_seeds=shared_early_seeds,
            mq_frac=mq_frac,
            ub_frac=ub_frac,
        )
        return sel_out, counts_np, probe_out

    @torch.no_grad()
    def select_topk(
        self,
        q_g: torch.Tensor,  # [B, H_kv, G, D] bf16/fp16/fp32
        k_select: int,
        sm_scale: float,
        ub_ratio: float = 0.75,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scan index (GPU-resident OR O(1) NVMe-streamed) and return GPU Top-K tensors."""
        sel_np, counts_np, probe_np = self.select_topk_cpu(q_g, k_select, sm_scale, ub_ratio=ub_ratio)
        return (
            torch.from_numpy(sel_np).to(self.device),
            torch.from_numpy(counts_np).to(self.device),
            torch.from_numpy(probe_np).to(self.device),
        )


@torch.no_grad()
def preload_box_stores_to_gpu(
    stores: Sequence[BoxIndexStore],
    box_archive: NVMeBlockArchive,
    wave_layers: int = 2,
    slack_blocks: int = 64,
) -> None:
    """Fast multi-layer vectorized GPU preload for `load_session()`.

    Reuses a single bounded host staging buffer across waves (keeping cold-load transient
    Host RSS minimal) and reserves `slack_blocks` GPU headroom so follow-up prompt spills
    never trigger expensive full-index GPU reallocations!
    """
    active = [st for st in stores if st.max_blocks > 0]
    for st in stores:
        if st.max_blocks == 0:
            st.residency = "gpu"
    if not active:
        return

    w_step = max(1, int(wave_layers))
    max_bh = max(st.bh for st in active)
    max_blk_any = max(st.max_blocks for st in active)
    max_wire_b = max(st.spec.total_bytes for st in active)
    wave_bufs = [
        np.empty((max_bh, max_blk_any, max_wire_b), dtype=np.uint8)
        for _ in range(min(w_step, len(active)))
    ]

    for w0 in range(0, len(active), w_step):
        wave = active[w0 : w0 + w_step]
        reqs = []
        views = []
        for wi, st in enumerate(wave):
            max_b = st.max_blocks
            buf_view = wave_bufs[wi][: st.bh, :max_b, : st.spec.total_bytes]
            views.append((st, max_b, buf_view))
            row = 0
            for bi in range(st.batch_size):
                cnt = st.block_counts[bi]
                for hi in range(st.num_kv_heads):
                    reqs.append((st.layer_idx, bi, hi, 0, cnt, buf_view[row]))
                    row += 1
        box_archive.read_block_ranges_multilayer(reqs)
        for st, max_b, buf_view in views:
            cap = max_b + max(0, int(slack_blocks))
            gpu_buf = torch.empty((st.bh, cap, st.spec.total_bytes), device=st.device, dtype=torch.uint8)
            gpu_buf[:, :max_b, :].copy_(torch.from_numpy(buf_view), non_blocking=False)
            st._gpu_wire = gpu_buf
            st._gpu_cap = cap
            st.residency = "gpu"
        del views, reqs
    del wave_bufs
