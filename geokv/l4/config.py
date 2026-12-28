"""Configuration for GeoKV-L4 tiered GPU + Direct-I/O NVMe KV-cache engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from ..config import GeoKVConfig

IndexMode = Literal["crbox_i8_u4", "crbox_i8", "geobox_i8_u4_g16", "ball_g16_i8"]
IndexResidency = Literal["auto", "gpu", "nvme_stream"]


@dataclass(frozen=True)
class GeoKVL4Config:
    """Configuration for `GeoKV-L4` unified 2-tier CUDA + Direct-I/O NVMe engine.

    Tier-1 / Tier-2 automatic shift:
      - When sequence length fits within `sink_size + hot_quant_tokens + local_window`
        and no cold spill has occurred, execution stays 100% pure dense GPU GeoKV v1
        with zero NVMe overhead, zero token dropping, and zero latency/accuracy regression.
      - Once quantized length exceeds `hot_quant_tokens` (or upon `save_session()` /
        `prefill_layerwise_l4()`), older `B=16` GeoKV blocks spill directly in zero-repack
        `.gblk` wire format to NVMe with an exact-UB `CR-Box`/`GeoBox` search index.
    """

    geokv: GeoKVConfig = field(default_factory=GeoKVConfig)
    block_size: int = 16
    hot_quant_tokens: int = 2048      # GPU Hot GeoKV ring capacity (multiple of block_size)
    cold_pool_tokens: int = 1536      # GPU retrieved Cold Pool capacity (multiple of block_size)
    index_mode: IndexMode = "crbox_i8_u4"
    index_residency: IndexResidency = "auto"
    max_index_gpu_mb: float = 512.0   # Auto-demote index to nvme_stream beyond this GPU budget
    stream_chunk_blocks: int = 4096   # O(1) streaming chunk size in nvme_stream mode
    ub_ratio: float = 0.75            # Dual-Channel split: 75% UB + 25% Midpoint
    refresh_interval: int = 32        # Max decode steps between cold-pool scans
    adaptive_probe_interval: int = 16 # Lightweight GPU scan cadence for topic-shift detection
    neighbor_expand: bool = True      # Expand top retrieved seeds across [0, +1, +2, -1] B=16 boundaries
    direct_io: bool = True            # OS page-cache bypass (Win32 NO_BUFFERING / O_DIRECT / F_NOCACHE)
    io_workers: int = 8               # Concurrent NVMe Direct-I/O worker threads
    min_mu_fit_tokens: int = 512      # Preferred initial prefix length for freezing mu_K/mu_V
    storage_dir: Optional[str] = None # Session directory (auto temp dir if None)

    def __post_init__(self) -> None:
        if self.block_size != self.geokv.flush_block:
            raise ValueError(
                f"GeoKV-L4 block_size ({self.block_size}) must match geokv.flush_block ({self.geokv.flush_block})"
            )
        if self.block_size != 16:
            raise ValueError(f"GeoKV-L4 Paged Stage-1 currently requires block_size=16, got {self.block_size}")
        if self.hot_quant_tokens < self.block_size or (self.hot_quant_tokens % self.block_size) != 0:
            raise ValueError("hot_quant_tokens must be a positive multiple of block_size")
        if self.cold_pool_tokens < self.block_size or (self.cold_pool_tokens % self.block_size) != 0:
            raise ValueError("cold_pool_tokens must be a positive multiple of block_size")
        if not (0.0 < self.ub_ratio <= 1.0):
            raise ValueError("ub_ratio must be in (0, 1]")
        if self.refresh_interval < 1 or self.adaptive_probe_interval < 1:
            raise ValueError("refresh_interval and adaptive_probe_interval must be >= 1")

    @property
    def hot_blocks(self) -> int:
        return self.hot_quant_tokens // self.block_size

    @property
    def cold_pool_blocks(self) -> int:
        return self.cold_pool_tokens // self.block_size
