"""Zero-repack single wire format (.gblk) for GeoKV-L4.

Packs and unpacks GeoKV `B=16` quantized blocks directly between GPU Triton
buffers and 4 KiB-aligned NVMe `.gblk` bytes with ZERO re-quantization and
ZERO CPU bit manipulation. Supports all 5 GeoKV codecs (`bm`, `bp`, `vq`, `vq8`,
`vq_2b`) and arbitrary `head_dim % 8 == 0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass(frozen=True)
class WireBlockSpec:
    """Exact byte layout of one `B`-token GeoKV block inside `.gblk`."""

    codec: str
    head_dim: int
    block_size: int
    ka_bytes: int
    kb_bytes: int
    ks_bytes: int
    va_bytes: int
    vb_bytes: int
    vs_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.ka_bytes
            + self.kb_bytes
            + self.ks_bytes
            + self.va_bytes
            + self.vb_bytes
            + self.vs_bytes
        )

    @property
    def ka_off(self) -> int:
        return 0

    @property
    def kb_off(self) -> int:
        return self.ka_off + self.ka_bytes

    @property
    def ks_off(self) -> int:
        return self.kb_off + self.kb_bytes

    @property
    def va_off(self) -> int:
        return self.ks_off + self.ks_bytes

    @property
    def vb_off(self) -> int:
        return self.va_off + self.va_bytes

    @property
    def vs_off(self) -> int:
        return self.vb_off + self.vb_bytes

    @classmethod
    def for_codec(cls, codec: str, head_dim: int, block_size: int = 16) -> "WireBlockSpec":
        if head_dim % 8 != 0:
            raise ValueError(f"head_dim must be divisible by 8, got {head_dim}")
        d4 = head_dim // 4
        d8 = head_dim // 8
        ka_b = block_size * d4
        kb_b = 0 if codec == "vq_2b" else (block_size * d8)
        ks_b = block_size * 2  # fp16
        va_b = block_size * (d8 if codec == "vq8" else d4)
        vb_b = (block_size * d8) if codec == "vq8" else 0
        vs_b = block_size * 2  # fp16
        return cls(
            codec=codec,
            head_dim=head_dim,
            block_size=block_size,
            ka_bytes=ka_b,
            kb_bytes=kb_b,
            ks_bytes=ks_b,
            va_bytes=va_b,
            vb_bytes=vb_b,
            vs_bytes=vs_b,
        )


@torch.no_grad()
def pack_geokv_blocks_to_wire(
    spec: WireBlockSpec,
    k_a: torch.Tensor,              # [BH, N_tok, D4] uint8
    k_b: Optional[torch.Tensor],    # [BH, N_tok, D8] uint8 or None
    k_scale: torch.Tensor,          # [BH, N_tok] fp16
    v_a: torch.Tensor,              # [BH, N_tok, D4 or D8] uint8
    v_b: Optional[torch.Tensor],    # [BH, N_tok, D8] uint8 or None
    v_scale: torch.Tensor,          # [BH, N_tok] fp16
) -> torch.Tensor:
    """Pack `[BH, N_blk * B, ...]` GPU tensors -> contiguous `[BH, N_blk, block_bytes]` uint8."""
    bh, n_tok = k_a.shape[0], k_a.shape[1]
    bs = spec.block_size
    if n_tok % bs != 0:
        raise ValueError(f"n_tok={n_tok} must be a multiple of block_size={bs}")
    n_blk = n_tok // bs

    parts = [k_a.contiguous().view(bh, n_blk, spec.ka_bytes)]
    if spec.kb_bytes > 0:
        assert k_b is not None
        parts.append(k_b.contiguous().view(bh, n_blk, spec.kb_bytes))
    parts.append(k_scale.contiguous().view(torch.uint8).view(bh, n_blk, spec.ks_bytes))
    parts.append(v_a.contiguous().view(bh, n_blk, spec.va_bytes))
    if spec.vb_bytes > 0:
        assert v_b is not None
        parts.append(v_b.contiguous().view(bh, n_blk, spec.vb_bytes))
    parts.append(v_scale.contiguous().view(torch.uint8).view(bh, n_blk, spec.vs_bytes))
    return torch.cat(parts, dim=-1).contiguous()


@torch.no_grad()
def unpack_wire_into_buffers(
    spec: WireBlockSpec,
    wire: torch.Tensor,             # [BH, K_blk, block_bytes] uint8 (on GPU)
    dst_ka: torch.Tensor,           # [BH, K_blk * B, D4] uint8 (slice view into pool)
    dst_kb: Optional[torch.Tensor], # [BH, K_blk * B, D8] uint8 or None
    dst_ks: torch.Tensor,           # [BH, K_blk * B] fp16
    dst_va: torch.Tensor,           # [BH, K_blk * B, D4 or D8] uint8
    dst_vb: Optional[torch.Tensor], # [BH, K_blk * B, D8] uint8 or None
    dst_vs: torch.Tensor,           # [BH, K_blk * B] fp16
) -> None:
    """Zero-repack GPU scatter from `[BH, K_blk, block_bytes]` directly into Triton decode buffers."""
    bh, k_blk, bb = wire.shape
    assert bb == spec.total_bytes
    n_tok = k_blk * spec.block_size
    d4 = spec.head_dim // 4
    d8 = spec.head_dim // 8

    dst_ka.copy_(wire[:, :, spec.ka_off : spec.ka_off + spec.ka_bytes].reshape(bh, n_tok, d4))
    if spec.kb_bytes > 0:
        assert dst_kb is not None
        dst_kb.copy_(wire[:, :, spec.kb_off : spec.kb_off + spec.kb_bytes].reshape(bh, n_tok, d8))
    dst_ks.view(torch.uint8).copy_(
        wire[:, :, spec.ks_off : spec.ks_off + spec.ks_bytes].reshape(bh, n_tok * 2)
    )
    va_cols = d8 if spec.codec == "vq8" else d4
    dst_va.copy_(wire[:, :, spec.va_off : spec.va_off + spec.va_bytes].reshape(bh, n_tok, va_cols))
    if spec.vb_bytes > 0:
        assert dst_vb is not None
        dst_vb.copy_(wire[:, :, spec.vb_off : spec.vb_off + spec.vb_bytes].reshape(bh, n_tok, d8))
    dst_vs.view(torch.uint8).copy_(
        wire[:, :, spec.vs_off : spec.vs_off + spec.vs_bytes].reshape(bh, n_tok * 2)
    )


@torch.no_grad()
def unpack_wire_scatter_slots(
    spec: WireBlockSpec,
    wire_flat: torch.Tensor,        # [M, block_bytes] uint8 on GPU
    dst_rows: torch.Tensor,         # [M] long on GPU
    dst_slots: torch.Tensor,        # [M] long on GPU
    pool_ka: torch.Tensor,          # [BH, pool_blocks, B, D4] uint8
    pool_kb: Optional[torch.Tensor],# [BH, pool_blocks, B, D8] uint8 or None
    pool_ks: torch.Tensor,          # [BH, pool_blocks, B] fp16
    pool_va: torch.Tensor,          # [BH, pool_blocks, B, D4 or D8] uint8
    pool_vb: Optional[torch.Tensor],# [BH, pool_blocks, B, D8] uint8 or None
    pool_vs: torch.Tensor,          # [BH, pool_blocks, B] fp16
) -> None:
    """Vectorized zero-repack GPU scatter of `M` delta blocks directly into arbitrary
    `(row, slot)` positions of the GPU block pool (zero per-head Python loops!)."""
    m, bb = wire_flat.shape
    if m == 0:
        return
    assert bb == spec.total_bytes
    bs = spec.block_size
    d4 = spec.head_dim // 4
    d8 = spec.head_dim // 8
    va_cols = d8 if spec.codec == "vq8" else d4

    pool_ka[dst_rows, dst_slots] = wire_flat[:, spec.ka_off : spec.ka_off + spec.ka_bytes].reshape(m, bs, d4)
    if spec.kb_bytes > 0:
        assert pool_kb is not None
        pool_kb[dst_rows, dst_slots] = wire_flat[:, spec.kb_off : spec.kb_off + spec.kb_bytes].reshape(m, bs, d8)
    pool_ks[dst_rows, dst_slots] = (
        wire_flat[:, spec.ks_off : spec.ks_off + spec.ks_bytes].contiguous().view(torch.float16).reshape(m, bs)
    )
    pool_va[dst_rows, dst_slots] = wire_flat[:, spec.va_off : spec.va_off + spec.va_bytes].reshape(m, bs, va_cols)
    if spec.vb_bytes > 0:
        assert pool_vb is not None
        pool_vb[dst_rows, dst_slots] = wire_flat[:, spec.vb_off : spec.vb_off + spec.vb_bytes].reshape(m, bs, d8)
    pool_vs[dst_rows, dst_slots] = (
        wire_flat[:, spec.vs_off : spec.vs_off + spec.vs_bytes].contiguous().view(torch.float16).reshape(m, bs)
    )
