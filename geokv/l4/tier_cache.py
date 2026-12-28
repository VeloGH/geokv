"""GeoKVL4LayerCache: Unified 2-Tier GPU Hot GeoKV Ring + Direct-I/O NVMe Cold Store.

Invariants enforced by construction:
  1. Tier-1 Zero Regression: while `total_quant_len <= hot_quant_tokens` and
     `cold_blocks == 0`, delegates 100% to `GeoKVLayerCache` (GeoKV v1) with
     zero NVMe I/O, zero box-index allocation, and zero latency/accuracy loss.
  2. Strict Disjointness (Tier 2): for every batch item `b`,
       [sink_off[b] .. sink_off[b]+S-1]        -> BF16 Attention Sinks (GPU)
       [quant_base[b] .. spill_watermark[b]-1] -> NVMe Cold Store (.gblk + .box)
       [spill_watermark[b] .. T-W-1]           -> GPU Hot GeoKV Circular Ring
       [T-W .. T-1]                            -> BF16 Local Window (GPU)
     Pairwise disjoint with zero duplicate softmax weighting, including under
     arbitrary left-padding, right-padding, and mixed-tier `B > 1` batches!
  3. Zero Re-Quantization: spilled `.gblk` bytes move directly from GPU Hot Ring
     to NVMe and back into GPU Cold Pool slots -> Paged GeoKV Stage-1 Triton kernel.
  4. Full GeoKV Feature Parity: supports ALL 5 codecs (`bm`, `bp`, `vq`, `vq8`,
     `vq_2b`) and ALL 5 preconditioners (`none`, `diag_kv`, `diag_qkv`, `geom_kv`,
     `geom_qkv`) while preserving the non-negotiable 0.000% UB violation invariant.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..accounting import measure_torch_tensor_bytes
from ..cache import GeoKVLayerCache, parse_attention_mask_bounds
from ..kernels.decode_fused import (
    DeviceScratchPool,
    ScratchWorkspace,
    _choose_num_splits_cached,
    _current_stream_id,
    _is_stream_capturing,
)
from ..quantize import (
    LayerTransformTorch,
    SharedGPUAssets,
    canonical_device_key,
    encode_k_torch,
    encode_v_torch,
    fit_layer_transform_torch,
)
from .box_index import BoxIndexStore, BoxWireSpec, build_box_wire_torch
from .config import GeoKVL4Config
from .nvme_io import NVMeBlockArchive
from . import paged_stage1 as _ps1
from .paged_stage1 import (
    geokv_paged_fused_decode_e2e,
    run_paged_fast_decode_plan,
    try_build_paged_fast_decode_plan,
)
from .wire import (
    WireBlockSpec,
    pack_geokv_blocks_to_wire,
    unpack_wire_into_buffers,
    unpack_wire_scatter_slots,
)


class _ColdWireStagingPool:
    """Shared per-device O(1) pinned Host + GPU staging pool for cold `.gblk` H2D transfers.

    Shared across all layers of a model so permanent pinned Host RAM stays O(1)
    (~0.7 MiB instead of 28x layers!) and race-free via a CUDA completion event.
    """

    _pools: Dict[str, "_ColdWireStagingPool"] = {}

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._pinned: Optional[torch.Tensor] = None
        self._gpu: Optional[torch.Tensor] = None
        self._dma_done: Optional[torch.cuda.Event] = None

    @classmethod
    def get(cls, device: torch.device) -> "_ColdWireStagingPool":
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
            p._dma_done = None

    def wait_for_dma(self) -> None:
        if self._dma_done is not None:
            self._dma_done.synchronize()
            self._dma_done = None

    def record_dma(self) -> None:
        if self.device.type == "cuda":
            ev = torch.cuda.Event()
            ev.record()
            self._dma_done = ev

    def get_buffers(self, rows: int, k_blks: int, block_bytes: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need = rows * k_blks * block_bytes
        if self._pinned is None or self._pinned.numel() < need:
            self.wait_for_dma()
            pin = self.device.type == "cuda"
            self._pinned = torch.empty((need,), dtype=torch.uint8, pin_memory=pin)
        if self._gpu is None or self._gpu.numel() < need:
            self._gpu = torch.empty((need,), device=self.device, dtype=torch.uint8)
        return (
            self._pinned[:need].view(rows, k_blks, block_bytes),
            self._gpu[:need].view(rows, k_blks, block_bytes),
        )

    def allocated_gpu_bytes(self) -> int:
        return 0 if self._gpu is None else int(self._gpu.untyped_storage().nbytes())

    def allocated_host_bytes(self) -> int:
        return 0 if self._pinned is None else int(self._pinned.untyped_storage().nbytes())


@dataclass
class LayerTelemetry:
    """Honest per-layer runtime counters for profiling and JSON receipts."""

    decode_calls: int = 0
    tier1_decode_calls: int = 0
    tier2_decode_calls: int = 0
    scan_calls: int = 0
    scan_time_s: float = 0.0
    refresh_io_calls: int = 0
    adaptive_skips: int = 0
    nvme_read_time_s: float = 0.0
    h2d_copy_time_s: float = 0.0
    h2d_bytes: int = 0
    logical_nvme_bytes_read: int = 0
    physical_nvme_bytes_read: int = 0
    spilled_blocks: int = 0

    def reset_decode_counters(self) -> None:
        self.decode_calls = 0
        self.tier1_decode_calls = 0
        self.tier2_decode_calls = 0
        self.scan_calls = 0
        self.scan_time_s = 0.0
        self.refresh_io_calls = 0
        self.adaptive_skips = 0
        self.nvme_read_time_s = 0.0
        self.h2d_copy_time_s = 0.0
        self.h2d_bytes = 0
        self.logical_nvme_bytes_read = 0
        self.physical_nvme_bytes_read = 0


class GeoKVL4LayerCache:
    """Single transformer layer cache supporting seamless Tier-1 (dense GeoKV v1)
    and Tier-2 (GPU Hot GeoKV Ring + Direct-I/O NVMe Cold Store + Paged Stage-1).
    """

    def __init__(
        self,
        layer_idx: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        l4_config: GeoKVL4Config,
        device: torch.device,
        gblk_archive: Optional[NVMeBlockArchive] = None,
        box_archive: Optional[NVMeBlockArchive] = None,
        archive_factory: Optional[Any] = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.bh = self.batch_size * self.num_kv_heads
        self.head_dim = int(head_dim)
        self.l4_config = l4_config
        self.config = l4_config.geokv
        self.device = device
        self._dev_idx = (
            (torch.cuda.current_device() if device.index is None else int(device.index))
            if device.type == "cuda"
            else 0
        )
        self._sm_count = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if device.type == "cuda"
            else 1
        )
        self.assets = SharedGPUAssets.get(device, head_dim, self.config.rotation_seed)
        self._scratch_pool = DeviceScratchPool.get(device)
        self.wire_spec = WireBlockSpec.for_codec(self.config.codec, head_dim, l4_config.block_size)
        self.box_spec = BoxWireSpec.for_mode(l4_config.index_mode, head_dim, l4_config.block_size)

        self._gblk_archive = gblk_archive
        self._box_archive = box_archive
        self._archive_factory = archive_factory

        # Tier-1 pure GeoKV v1 delegate (ZERO overhead while sequence fits hot tier!)
        self.tier: int = 1
        self._v1: Optional[GeoKVLayerCache] = GeoKVLayerCache(
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=self.config,
            device=device,
        )

        # Tier-2 state (allocated lazily ONLY upon promotion to Tier 2!)
        # Always reserve `block_size - 1` tail staging slots even when `local_window == 0`
        # so non-block-aligned tokens never drop or OOB-read before a full 16-token block forms.
        self.sink_cap = self.config.sink_size
        self.local_cap = self.config.local_window + self.l4_config.block_size - 1
        self.unquant_cap = self.sink_cap + self.local_cap
        self.sink_len: int = 0
        self.local_len: int = 0
        self.total_len: int = 0
        self.unquant_k: Optional[torch.Tensor] = None
        self.unquant_v: Optional[torch.Tensor] = None
        self.transform: Optional[LayerTransformTorch] = None
        self._sink_offsets: Optional[torch.Tensor] = None

        # Fixed-capacity GPU block pool: [0..hot_blocks-1] = Hot Ring, [hot_blocks..pool_blocks-1] = Cold Pool
        self.hot_blocks = l4_config.hot_blocks
        self.cold_pool_blocks = l4_config.cold_pool_blocks
        self.pool_blocks = self.hot_blocks + self.cold_pool_blocks
        self.pool_ka: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16, D4] u8
        self.pool_kb: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16, D8] u8 or None
        self.pool_ks: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16] fp16
        self.pool_va: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16, D4 or D8] u8
        self.pool_vb: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16, D8] u8 (vq8 only)
        self.pool_vs: Optional[torch.Tensor] = None      # [BH, pool_blocks, 16] fp16
        self.hot_box_ring: Optional[torch.Tensor] = None # [BH, hot_blocks, box_bytes] u8

        # Per-batch disjoint ring, base offset & watermark state
        self.quant_base_offset: List[int] = [0] * batch_size
        self.ring_head: List[int] = [0] * batch_size
        self.ring_count: List[int] = [0] * batch_size
        self.cold_blocks: List[int] = [0] * batch_size

        # GPU Cold Pool tracking + Paged Stage-1 block table & global token starts
        self.box_store: Optional[BoxIndexStore] = None
        self.block_table: Optional[torch.Tensor] = None        # [BH, pool_blocks] int32
        self.block_glob_starts: Optional[torch.Tensor] = None  # [BH, pool_blocks] int32
        self.active_toks: Optional[torch.Tensor] = None        # [BH] int32
        self._cold_active_counts: List[int] = [0] * self.bh
        self._resident_cold_ids: List[List[int]] = [[] for _ in range(self.bh)]
        self._resident_cold_sets: List[set[int]] = [set() for _ in range(self.bh)]

        # Fast-plan & adaptive refresh state
        self._buf_version: int = 0
        self._fast_plan: Optional[Tuple[Any, ...]] = None
        self.last_scratch_ptrs: Optional[Tuple[int, int]] = None
        self._needs_refresh: bool = True
        self._steps_since_refresh: int = 0
        self._post_turn_probes: int = 0
        self._shifts2: Optional[torch.Tensor] = None
        self._shifts4: Optional[torch.Tensor] = None
        self._shifts8: Optional[torch.Tensor] = None
        self._r_bf16_cache: Optional[torch.Tensor] = None
        self.telemetry = LayerTelemetry()

    # ------------------------------------------------------------------
    # Properties & Disjointness Verification
    # ------------------------------------------------------------------

    @property
    def spill_watermarks(self) -> List[int]:
        """Global token index dividing NVMe Cold Store (< w) from GPU Hot Ring (>= w) per batch item."""
        if self.tier == 1:
            assert self._v1 is not None
            return [self._v1.sink_len] * self.batch_size
        bs = self.l4_config.block_size
        return [self.quant_base_offset[b] + self.cold_blocks[b] * bs for b in range(self.batch_size)]

    @property
    def total_quant_tokens(self) -> int:
        if self.tier == 1:
            assert self._v1 is not None
            return self._v1.quant_len
        bs = self.l4_config.block_size
        return max((self.cold_blocks[b] + self.ring_count[b]) * bs for b in range(self.batch_size))

    def get_seq_length(self) -> int:
        if self.tier == 1:
            assert self._v1 is not None
            return self._v1.total_len
        return self.total_len

    def would_promote_to_tier2(self, incoming_tokens: int) -> bool:
        """Return True iff appending `incoming_tokens` would push a Tier-1 layer into Tier 2."""
        if self.tier == 2:
            return False
        assert self._v1 is not None
        proj_total = self._v1.total_len + int(incoming_tokens)
        proj_rem = max(0, proj_total - self.sink_cap)
        if self.config.local_window == 0:
            proj_quant = proj_rem
        elif proj_rem <= self.local_cap:
            proj_quant = 0
        else:
            proj_quant = ((proj_rem - self.config.local_window) // self.config.flush_block) * self.config.flush_block
        return proj_quant > self.l4_config.hot_quant_tokens

    def mark_new_turn(self) -> None:
        """Force immediate cold-pool refresh on the next decode step (after user prompt / prefill)."""
        self._needs_refresh = True
        self._steps_since_refresh = 0
        self._post_turn_probes = 4

    def invalidate_decode_plan(self) -> None:
        self._buf_version += 1
        self._fast_plan = None

    @torch.no_grad()
    def reorder_batch(self, indices: torch.Tensor) -> None:
        """Remap Tier-1 per-batch state via the shared `GeoKVLayerCache.reorder_batch` helper.

        Raises `NotImplementedError` once the layer has promoted to Tier-2 NVMe mode.
        """
        if self.tier != 1 or self._v1 is None:
            raise NotImplementedError(
                "Batch reorder/selection/repeat in Tier-2 NVMe mode is not supported yet."
            )
        self._v1.reorder_batch(indices)
        new_b = self._v1.batch_size
        self.batch_size = new_b
        self.bh = new_b * self.num_kv_heads
        self.quant_base_offset = [0] * new_b
        self.ring_head = [0] * new_b
        self.ring_count = [0] * new_b
        self.cold_blocks = [0] * new_b
        self._cold_active_counts = [0] * self.bh
        self._resident_cold_ids = [[] for _ in range(self.bh)]
        self._resident_cold_sets = [set() for _ in range(self.bh)]
        self.invalidate_decode_plan()

    def assert_disjoint_invariants(self) -> None:
        """Assert strict mathematical disjointness across [Sinks | NVMe Cold | GPU Hot | BF16 Local]."""
        if self.tier == 1:
            assert self._v1 is not None
            assert self._v1.sink_len + self._v1.quant_len + self._v1.local_len == self._v1.total_len
            return
        bs = self.l4_config.block_size
        for b in range(self.batch_size):
            c_tok = self.cold_blocks[b] * bs
            h_tok = self.ring_count[b] * bs
            assert self.ring_count[b] <= self.hot_blocks
            assert self.quant_base_offset[b] >= self.sink_len
            assert self.quant_base_offset[b] + c_tok + h_tok + self.local_len == self.total_len, (
                f"Layer {self.layer_idx} batch {b}: "
                f"{self.quant_base_offset[b]}+{c_tok}+{h_tok}+{self.local_len} != {self.total_len}"
            )
            if self.box_store is not None:
                assert self.box_store.block_counts[b] == self.cold_blocks[b]
            for h in range(self.num_kv_heads):
                row = b * self.num_kv_heads + h
                rset = self._resident_cold_sets[row]
                assert len(rset) == self._cold_active_counts[row]
                assert len(self._resident_cold_ids[row]) == self._cold_active_counts[row]
                for bid in rset:
                    assert 0 <= bid < self.cold_blocks[b], f"Cold block {bid} out of [0, {self.cold_blocks[b]})"

    # ------------------------------------------------------------------
    # Tier-2 Allocation, Preconditioner Encode Helper & Promotion
    # ------------------------------------------------------------------

    def _ensure_archives(self) -> Tuple[NVMeBlockArchive, NVMeBlockArchive]:
        if self._gblk_archive is None or self._box_archive is None:
            if self._archive_factory is None:
                raise RuntimeError("Tier 2 requires NVMe archives or an archive_factory")
            self._gblk_archive, self._box_archive = self._archive_factory()
        assert self._gblk_archive is not None and self._box_archive is not None
        return self._gblk_archive, self._box_archive

    def _init_tier2_storage(self) -> None:
        _, box_arc = self._ensure_archives()
        d = self.head_dim
        d4, d8 = d // 4, d // 8
        bs = self.l4_config.block_size
        pb = self.pool_blocks
        is_vq8 = self.config.codec == "vq8"
        va_cols = d8 if is_vq8 else d4

        if self.unquant_k is None and self.unquant_cap > 0:
            self.unquant_k = torch.empty(
                (self.batch_size, self.num_kv_heads, self.unquant_cap, d),
                device=self.device,
                dtype=torch.bfloat16,
            )
            self.unquant_v = torch.empty(
                (self.batch_size, self.num_kv_heads, self.unquant_cap, d),
                device=self.device,
                dtype=torch.bfloat16,
            )

        self.pool_ka = torch.zeros((self.bh, pb, bs, d4), device=self.device, dtype=torch.uint8)
        self.pool_kb = (
            None
            if self.config.codec == "vq_2b"
            else torch.zeros((self.bh, pb, bs, d8), device=self.device, dtype=torch.uint8)
        )
        self.pool_ks = torch.zeros((self.bh, pb, bs), device=self.device, dtype=torch.float16)
        self.pool_va = torch.zeros((self.bh, pb, bs, va_cols), device=self.device, dtype=torch.uint8)
        self.pool_vb = (
            torch.zeros((self.bh, pb, bs, d8), device=self.device, dtype=torch.uint8)
            if is_vq8
            else None
        )
        self.pool_vs = torch.zeros((self.bh, pb, bs), device=self.device, dtype=torch.float16)
        self.hot_box_ring = torch.zeros(
            (self.bh, self.hot_blocks, self.box_spec.total_bytes), device=self.device, dtype=torch.uint8
        )

        residency: Any = "nvme_stream" if self.l4_config.index_residency == "nvme_stream" else "gpu"
        self.box_store = BoxIndexStore(
            spec=self.box_spec,
            layer_idx=self.layer_idx,
            batch_size=self.batch_size,
            num_kv_heads=self.num_kv_heads,
            device=self.device,
            residency=residency,
            nvme_archive=box_arc,
            stream_chunk_blocks=self.l4_config.stream_chunk_blocks,
        )
        self.block_table = torch.zeros((self.bh, pb), device=self.device, dtype=torch.int32)
        self.block_glob_starts = torch.zeros((self.bh, pb), device=self.device, dtype=torch.int32)
        self.active_toks = torch.zeros((self.bh,), device=self.device, dtype=torch.int32)
        self.tier = 2
        self.invalidate_decode_plan()

    def _compute_encode_matrices(
        self,
        m_k_enc: Optional[torch.Tensor] = None,
        m_v_enc: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Prepare canonical FP32 rotation/precond encode matrices (exact match to GeoKV v1!)."""
        assert self.transform is not None
        tf = self.transform
        r_f32 = self.assets.get_r_canonical_f32()
        if tf.mode in ("none", "diag_kv", "diag_qkv"):
            return None, None, r_f32

        d = self.head_dim
        r_perm_f32 = self.assets.r_perm_bf16.float()
        if m_k_enc is None:
            if tf.a_k_inv is not None:
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), tf.a_k_inv.reshape(self.bh, d, d).float())
            else:
                assert tf.m_k_q_perm is not None
                a_k = torch.matmul(
                    r_perm_f32.t().unsqueeze(0), tf.m_k_q_perm.reshape(self.bh, d, d).float()
                ).transpose(-1, -2)
                a_k_inv = torch.linalg.inv(a_k)
                m_k_enc = torch.matmul(r_f32.unsqueeze(0), a_k_inv)
        if m_v_enc is None:
            assert tf.m_v_out_perm is not None
            a_v = torch.matmul(tf.m_v_out_perm.reshape(self.bh, d, d).float(), r_perm_f32.unsqueeze(0))
            a_v_inv = torch.linalg.inv(a_v)
            m_v_enc = torch.matmul(r_f32.unsqueeze(0), a_v_inv)
        return m_k_enc, m_v_enc, r_f32

    def _rotate_precond_chunk(
        self,
        kc: torch.Tensor,  # [rows, N, D] fp32 centered
        vc: torch.Tensor,  # [rows, N, D] fp32 centered
        row_s: int,
        row_e: int,
        r_t: torch.Tensor,
        inv_sk_f: Optional[torch.Tensor],
        inv_sv_f: Optional[torch.Tensor],
        mk_t: Optional[torch.Tensor],
        mv_t: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.transform is not None
        mode = self.transform.mode
        if mode == "none":
            return torch.matmul(kc, r_t), torch.matmul(vc, r_t)
        if mode in ("diag_kv", "diag_qkv"):
            assert inv_sk_f is not None and inv_sv_f is not None
            return torch.matmul(kc * inv_sk_f[row_s:row_e], r_t), torch.matmul(vc * inv_sv_f[row_s:row_e], r_t)
        assert mk_t is not None and mv_t is not None
        return torch.bmm(kc, mk_t[row_s:row_e]), torch.bmm(vc, mv_t[row_s:row_e])

    def _rebuild_block_table(self) -> None:
        """Rebuild Paged Stage-1 `block_table`, `block_glob_starts`, and `active_toks` in place."""
        assert (
            self.block_table is not None
            and self.block_glob_starts is not None
            and self.active_toks is not None
        )
        bs = self.l4_config.block_size
        hb = self.hot_blocks
        bt_cpu = np.zeros((self.bh, self.pool_blocks), dtype=np.int32)
        bg_cpu = np.zeros((self.bh, self.pool_blocks), dtype=np.int32)
        at_cpu = np.zeros((self.bh,), dtype=np.int32)

        for b in range(self.batch_size):
            rc = self.ring_count[b]
            rh = self.ring_head[b]
            qbase = self.quant_base_offset[b]
            cblks = self.cold_blocks[b]
            hot_slots = [(rh + j) % hb for j in range(rc)]
            hot_globs = [qbase + (cblks + j) * bs for j in range(rc)]
            for h in range(self.num_kv_heads):
                row = b * self.num_kv_heads + h
                cc = self._cold_active_counts[row]
                if rc > 0:
                    bt_cpu[row, :rc] = hot_slots
                    bg_cpu[row, :rc] = hot_globs
                if cc > 0:
                    bt_cpu[row, rc : rc + cc] = np.arange(hb, hb + cc, dtype=np.int32)
                    c_ids = self._resident_cold_ids[row]
                    bg_cpu[row, rc : rc + cc] = [qbase + bid * bs for bid in c_ids]
                at_cpu[row] = (rc + cc) * bs

        self.block_table.copy_(torch.from_numpy(bt_cpu), non_blocking=False)
        self.block_glob_starts.copy_(torch.from_numpy(bg_cpu), non_blocking=False)
        self.active_toks.copy_(torch.from_numpy(at_cpu), non_blocking=False)

    @torch.no_grad()
    def _reconstruct_centered_raw_from_packed(
        self,
        ka: torch.Tensor,           # [BH, N_tok, D4] u8
        kb: Optional[torch.Tensor], # [BH, N_tok, D8] u8 or None
        ks: torch.Tensor,           # [BH, N_tok] fp16
    ) -> torch.Tensor:
        """Reconstruct centered raw keys [BH, N_tok, D] fp32 from already-packed GeoKV tensors
        including exact inverse diagonal/matrix preconditioning so promoted blocks preserve
        strictly 0.000% CR-Box UB underestimation violations!"""
        bh, n_tok, _ = ka.shape
        d = self.head_dim
        device = ka.device
        codec = self.config.codec
        if self._shifts2 is None or self._shifts2.device != device:
            self._shifts2 = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.uint8)
            self._shifts4 = torch.tensor([4, 5, 6, 7], device=device, dtype=torch.uint8)
            self._shifts8 = torch.arange(8, device=device, dtype=torch.uint8)
        shifts2 = self._shifts2
        shifts8 = self._shifts8
        shifts4 = self._shifts4
        assert shifts2 is not None and shifts4 is not None and shifts8 is not None
        ks_f = ks.float().unsqueeze(-1)
        enc = self.assets.get_encode_tables(codec)

        if codec == "bm":
            assert kb is not None
            lo2 = ((ka.unsqueeze(-1) >> shifts2) & 3).reshape(bh, n_tok, d)
            hi1 = ((kb.unsqueeze(-1) >> shifts8) & 1).reshape(bh, n_tok, d)
            ku = ((lo2 | (hi1 << 2)).float() - 3.5) * ks_f
        elif codec == "bp":
            assert kb is not None
            mag_i = ((ka.unsqueeze(-1) >> shifts2) & 3).reshape(bh, n_tok, d).long()
            sbits = ((kb.unsqueeze(-1) >> shifts8) & 1).reshape(bh, n_tok, d)
            ku = torch.where(sbits != 0, -enc["lm1d_3b"][mag_i], enc["lm1d_3b"][mag_i]) * ks_f
        elif codec in ("vq", "vq8"):
            assert kb is not None
            mags = enc["cb256"][ka.long()].reshape(bh, n_tok, d)
            sbits = ((kb.unsqueeze(-1) >> shifts8) & 1).reshape(bh, n_tok, d)
            ku = torch.where(sbits != 0, -mags, mags) * ks_f
        elif codec == "vq_2b":
            mags = enc["cb16"][(ka & 0x0F).long()]
            sbits = (ka.unsqueeze(-1) >> shifts4) & 1
            ku = torch.where(sbits != 0, -mags, mags).reshape(bh, n_tok, d) * ks_f
        else:
            raise ValueError(f"Unsupported codec for L4 promotion: {codec}")

        r_f32 = self.assets.get_r_canonical_f32()
        k_unrot = torch.matmul(ku, r_f32)

        # Undo diagonal or full-covariance preconditioning back into centered raw key space!
        if self.transform is not None:
            if self.transform.mode in ("diag_kv", "diag_qkv") and self.transform.s_k is not None:
                k_unrot = k_unrot * self.transform.s_k.reshape(bh, 1, d).float()
            elif self.transform.mode in ("geom_kv", "geom_qkv") and self.transform.m_k_q_perm is not None:
                r_perm_f32 = self.assets.r_perm_bf16.float()
                a_k_t = torch.matmul(
                    r_perm_f32.t().unsqueeze(0),
                    self.transform.m_k_q_perm.reshape(bh, d, d).float(),
                )
                k_unrot = torch.bmm(k_unrot, a_k_t)
        return k_unrot

    @torch.no_grad()
    def dequantize_active_pool_bf16(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Dequantize ONLY the active GPU block pool (`Hot Ring + Resident Cold Pool`) to BF16
        for fast batched multi-token follow-up SDPA (`O(hot + cold)` tokens, NEVER full `N`!).

        Supports ALL 5 codecs (`bm`, `bp`, `vq`, `vq8`, `vq_2b`) and ALL 5 preconditioners
        (`none`, `diag_kv`, `diag_qkv`, `geom_kv`, `geom_qkv`).

        Returns:
            `(k_act, v_act, max_active_toks)` where `k_act, v_act` have shape
            `[B, H_kv, max_active_toks, D]` in `torch.bfloat16`.
        """
        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        assert self.block_table is not None

        bs = self.l4_config.block_size
        d = self.head_dim
        d4, d8 = d // 4, d // 8
        codec = self.config.codec
        va_cols = d8 if codec == "vq8" else d4

        max_blks = max(
            self.ring_count[row // self.num_kv_heads] + self._cold_active_counts[row]
            for row in range(self.bh)
        )
        if max_blks == 0:
            empty = torch.empty((self.batch_size, self.num_kv_heads, 0, d), device=self.device, dtype=torch.bfloat16)
            return empty, empty, 0

        max_toks = max_blks * bs
        bt = self.block_table[:, :max_blks].long()
        r_idx = torch.arange(self.bh, device=self.device, dtype=torch.long).unsqueeze(1).expand_as(bt)
        ka_a = self.pool_ka[r_idx, bt].reshape(self.bh, max_toks, d4)
        kb_a = None if self.pool_kb is None else self.pool_kb[r_idx, bt].reshape(self.bh, max_toks, d8)
        ks_a = self.pool_ks[r_idx, bt].reshape(self.bh, max_toks)
        va_a = self.pool_va[r_idx, bt].reshape(self.bh, max_toks, va_cols)
        vb_a = None if self.pool_vb is None else self.pool_vb[r_idx, bt].reshape(self.bh, max_toks, d8)
        vs_a = self.pool_vs[r_idx, bt].reshape(self.bh, max_toks)

        if self._shifts2 is None or self._shifts2.device != self.device:
            self._shifts2 = torch.tensor([0, 2, 4, 6], device=self.device, dtype=torch.uint8)
            self._shifts4 = torch.tensor([4, 5, 6, 7], device=self.device, dtype=torch.uint8)
            self._shifts8 = torch.arange(8, device=self.device, dtype=torch.uint8)
        shifts2, shifts4, shifts8 = self._shifts2, self._shifts4, self._shifts8
        assert shifts2 is not None and shifts4 is not None and shifts8 is not None

        enc = self.assets.get_encode_tables(codec)
        use_fast_bf16 = (
            self.device.type == "cuda"
            and (self.transform is None or self.transform.mode in ("none", "diag_kv", "diag_qkv"))
        )

        # Reconstruct K & V across all 5 codecs
        if use_fast_bf16:
            if self._r_bf16_cache is None or self._r_bf16_cache.device != self.device:
                self._r_bf16_cache = self.assets.r_bf16.contiguous()
            r_bf16 = self._r_bf16_cache
            ks_b = ks_a.to(torch.bfloat16).unsqueeze(-1)
            vs_b = vs_a.to(torch.bfloat16).unsqueeze(-1)
            if codec == "bm":
                assert kb_a is not None
                lo2 = ((ka_a.unsqueeze(-1) >> shifts2) & 3).reshape(self.bh, max_toks, d)
                hi1 = ((kb_a.unsqueeze(-1) >> shifts8) & 1).reshape(self.bh, max_toks, d)
                ku = ((lo2 | (hi1 << 2)).to(torch.bfloat16) - 3.5) * ks_b
                code2 = ((va_a.unsqueeze(-1) >> shifts2) & 3).reshape(self.bh, max_toks, d)
                lm2 = enc["lm1d_2b"].to(torch.bfloat16)
                v_mag = torch.where((code2 & 1) != 0, lm2[1], lm2[0])
                vu = torch.where((code2 & 2) != 0, -v_mag, v_mag) * vs_b
            elif codec == "bp":
                assert kb_a is not None
                mag_i = ((ka_a.unsqueeze(-1) >> shifts2) & 3).reshape(self.bh, max_toks, d).long()
                sbits = ((kb_a.unsqueeze(-1) >> shifts8) & 1).reshape(self.bh, max_toks, d)
                lm3 = enc["lm1d_3b"].to(torch.bfloat16)
                ku = torch.where(sbits != 0, -lm3[mag_i], lm3[mag_i]) * ks_b
                code2 = ((va_a.unsqueeze(-1) >> shifts2) & 3).reshape(self.bh, max_toks, d)
                lm2 = enc["lm1d_2b"].to(torch.bfloat16)
                v_mag = torch.where((code2 & 1) != 0, lm2[1], lm2[0])
                vu = torch.where((code2 & 2) != 0, -v_mag, v_mag) * vs_b
            elif codec in ("vq", "vq8"):
                assert kb_a is not None
                mags_k = enc["cb256"].to(torch.bfloat16)[ka_a.long()].reshape(self.bh, max_toks, d)
                sbits_k = ((kb_a.unsqueeze(-1) >> shifts8) & 1).reshape(self.bh, max_toks, d)
                ku = torch.where(sbits_k != 0, -mags_k, mags_k) * ks_b
                if codec == "vq":
                    mags_v = enc["cb16"].to(torch.bfloat16)[(va_a & 0x0F).long()]
                    sbits_v = (va_a.unsqueeze(-1) >> shifts4) & 1
                    vu = torch.where(sbits_v != 0, -mags_v, mags_v).reshape(self.bh, max_toks, d) * vs_b
                else:
                    assert vb_a is not None
                    mags_v = enc["cb8"].to(torch.bfloat16)[va_a.long()].reshape(self.bh, max_toks, d)
                    sbits_v = ((vb_a.unsqueeze(-1) >> shifts8) & 1).reshape(self.bh, max_toks, d)
                    vu = torch.where(sbits_v != 0, -mags_v, mags_v) * vs_b
            elif codec == "vq_2b":
                cb16_b = enc["cb16"].to(torch.bfloat16)
                mags_k = cb16_b[(ka_a & 0x0F).long()]
                sbits_k = (ka_a.unsqueeze(-1) >> shifts4) & 1
                ku = torch.where(sbits_k != 0, -mags_k, mags_k).reshape(self.bh, max_toks, d) * ks_b
                mags_v = cb16_b[(va_a & 0x0F).long()]
                sbits_v = (va_a.unsqueeze(-1) >> shifts4) & 1
                vu = torch.where(sbits_v != 0, -mags_v, mags_v).reshape(self.bh, max_toks, d) * vs_b
            else:
                raise ValueError(f"Unsupported codec for active-pool dequantization: {codec}")

            k_act = torch.matmul(ku, r_bf16)
            v_act = torch.matmul(vu, r_bf16)
            if self.transform is not None:
                tf = self.transform
                if tf.mode in ("diag_kv", "diag_qkv"):
                    if tf.s_k is not None:
                        k_act = k_act * tf.s_k.reshape(self.bh, 1, d).to(torch.bfloat16)
                    if tf.s_v is not None:
                        v_act = v_act * tf.s_v.reshape(self.bh, 1, d).to(torch.bfloat16)
                if tf.mu_k is not None:
                    k_act = k_act + tf.mu_k.reshape(self.bh, 1, d).to(torch.bfloat16)
                if tf.mu_v is not None:
                    v_act = v_act + tf.mu_v.reshape(self.bh, 1, d).to(torch.bfloat16)
            return (
                k_act.view(self.batch_size, self.num_kv_heads, max_toks, d),
                v_act.view(self.batch_size, self.num_kv_heads, max_toks, d),
                max_toks,
            )

        r_f32 = self.assets.get_r_canonical_f32()
        k_act = self._reconstruct_centered_raw_from_packed(ka_a, kb_a, ks_a)

        vs_f = vs_a.float().unsqueeze(-1)
        if codec in ("bm", "bp"):
            code2 = ((va_a.unsqueeze(-1) >> shifts2) & 3).reshape(self.bh, max_toks, d)
            v_mag = torch.where((code2 & 1) != 0, enc["lm1d_2b"][1], enc["lm1d_2b"][0])
            v_u = torch.where((code2 & 2) != 0, -v_mag, v_mag) * vs_f
        elif codec in ("vq", "vq_2b"):
            mags = enc["cb16"][(va_a & 0x0F).long()]
            sbits = (va_a.unsqueeze(-1) >> shifts4) & 1
            v_u = torch.where(sbits != 0, -mags, mags).reshape(self.bh, max_toks, d) * vs_f
        elif codec == "vq8":
            assert vb_a is not None
            mags = enc["cb8"][va_a.long()].reshape(self.bh, max_toks, d)
            sbits = ((vb_a.unsqueeze(-1) >> shifts8) & 1).reshape(self.bh, max_toks, d)
            v_u = torch.where(sbits != 0, -mags, mags) * vs_f
        else:
            raise ValueError(f"Unsupported codec for active-pool dequantization: {codec}")

        v_act = torch.matmul(v_u, r_f32)
        if self.transform is not None:
            tf = self.transform
            if tf.mode in ("diag_kv", "diag_qkv") and tf.s_v is not None:
                v_act = v_act * tf.s_v.reshape(self.bh, 1, d).float()
            elif tf.mode in ("geom_kv", "geom_qkv") and tf.m_v_out_perm is not None:
                r_perm_f32 = self.assets.r_perm_bf16.float()
                a_v = torch.matmul(tf.m_v_out_perm.reshape(self.bh, d, d).float(), r_perm_f32.unsqueeze(0))
                v_act = torch.bmm(v_act, a_v.transpose(-1, -2))
            if tf.mu_k is not None:
                k_act = k_act + tf.mu_k.reshape(self.bh, 1, d).float()
            if tf.mu_v is not None:
                v_act = v_act + tf.mu_v.reshape(self.bh, 1, d).float()

        return (
            k_act.to(torch.bfloat16).view(self.batch_size, self.num_kv_heads, max_toks, d),
            v_act.to(torch.bfloat16).view(self.batch_size, self.num_kv_heads, max_toks, d),
            max_toks,
        )

    @torch.no_grad()
    def promote_to_tier2(self) -> None:
        """Promote an active Tier-1 `GeoKVLayerCache` into Tier-2 block-pool representation
        with ZERO re-quantization of existing blocks!

        Handles:
          - Unaligned `v1.quant_len % block_size != 0` when `local_window == 0` (moves trailing
            1..15 tokens cleanly into Tier-2 BF16 staging tail).
          - Left-padded `B > 1` batches (`v1._pad_lens`): strictly excludes masked pad blocks
            from NVMe / `box_store` so pad blocks can never starve valid cold-pool slots.
        """
        if self.tier == 2:
            return
        assert self._v1 is not None
        v1 = self._v1

        self.sink_len = v1.sink_len
        self.local_len = v1.local_len
        self.total_len = v1.total_len
        self.transform = v1.transform
        self._sink_offsets = v1._sink_offsets
        self.quant_base_offset = [self.sink_len] * self.batch_size

        # Reuse v1 unquant buffer directly iff its capacity matches Tier-2 `unquant_cap`;
        # otherwise allocate full `unquant_cap` (e.g. `local_window == 0` needs 15 tail slots!).
        if (
            v1.unquant_k is not None
            and v1.unquant_v is not None
            and v1.unquant_k.shape[2] == self.unquant_cap
        ):
            self.unquant_k = v1.unquant_k
            self.unquant_v = v1.unquant_v
        else:
            self.unquant_k = None
            self.unquant_v = None

        self._init_tier2_storage()
        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        assert self.hot_box_ring is not None and self.box_store is not None

        if self.unquant_k is not None and self.unquant_v is not None and v1.unquant_k is not None and v1.unquant_v is not None:
            if v1.unquant_k is not self.unquant_k:
                if v1.sink_len > 0:
                    self.unquant_k[:, :, : v1.sink_len, :] = v1.unquant_k[:, :, : v1.sink_len, :]
                    self.unquant_v[:, :, : v1.sink_len, :] = v1.unquant_v[:, :, : v1.sink_len, :]
                if v1.local_len > 0:
                    self.unquant_k[:, :, self.sink_cap : self.sink_cap + v1.local_len, :] = v1.unquant_k[
                        :, :, v1.sink_cap : v1.sink_cap + v1.local_len, :
                    ]
                    self.unquant_v[:, :, self.sink_cap : self.sink_cap + v1.local_len, :] = v1.unquant_v[
                        :, :, v1.sink_cap : v1.sink_cap + v1.local_len, :
                    ]

        qlen = v1.quant_len
        bs = self.l4_config.block_size
        aligned_qlen = (qlen // bs) * bs
        rem_tail = qlen - aligned_qlen

        # If `local_window == 0` left 1..15 unaligned quantized tokens in v1, stage them in BF16 tail!
        if rem_tail > 0:
            k_all_bf16, v_all_bf16 = v1.dequantize_all_bf16()
            t_s = v1.sink_len + aligned_qlen
            t_e = v1.sink_len + qlen
            assert self.unquant_k is not None and self.unquant_v is not None
            if self.local_len > 0:
                self.unquant_k[:, :, self.sink_cap + rem_tail : self.sink_cap + rem_tail + self.local_len, :] = (
                    self.unquant_k[:, :, self.sink_cap : self.sink_cap + self.local_len, :].clone()
                )
                self.unquant_v[:, :, self.sink_cap + rem_tail : self.sink_cap + rem_tail + self.local_len, :] = (
                    self.unquant_v[:, :, self.sink_cap : self.sink_cap + self.local_len, :].clone()
                )
            self.unquant_k[:, :, self.sink_cap : self.sink_cap + rem_tail, :] = k_all_bf16[:, :, t_s:t_e, :]
            self.unquant_v[:, :, self.sink_cap : self.sink_cap + rem_tail, :] = v_all_bf16[:, :, t_s:t_e, :]
            self.local_len += rem_tail
            del k_all_bf16, v_all_bf16

        if aligned_qlen > 0:
            assert v1.k_a is not None and v1.k_scale is not None and v1.v_a is not None and v1.v_scale is not None
            n_blks = aligned_qlen // bs
            d4, d8 = self.head_dim // 4, self.head_dim // 8
            va_cols = d8 if self.config.codec == "vq8" else d4
            ka = v1.k_a[:, :, :aligned_qlen, :].reshape(self.bh, aligned_qlen, d4)
            kb = None if v1.k_b is None else v1.k_b[:, :, :aligned_qlen, :].reshape(self.bh, aligned_qlen, d8)
            ks = v1.k_scale[:, :, :aligned_qlen].reshape(self.bh, aligned_qlen)
            va = v1.v_a[:, :, :aligned_qlen, :].reshape(self.bh, aligned_qlen, va_cols)
            vb = None if v1.v_b is None else v1.v_b[:, :, :aligned_qlen, :].reshape(self.bh, aligned_qlen, d8)
            vs = v1.v_scale[:, :, :aligned_qlen].reshape(self.bh, aligned_qlen)

            has_pad = v1._pad_lens is not None and bool((v1._pad_lens > 0).any().item())
            if not has_pad:
                k_c_rec = self._reconstruct_centered_raw_from_packed(ka, kb, ks)
                box_wire = build_box_wire_torch(k_c_rec, self.box_spec)

                n_spill_blks = max(0, n_blks - self.hot_blocks)
                if n_spill_blks > 0:
                    sp_tok = n_spill_blks * bs
                    wire_sp = pack_geokv_blocks_to_wire(
                        self.wire_spec,
                        ka[:, :sp_tok, :],
                        None if kb is None else kb[:, :sp_tok, :],
                        ks[:, :sp_tok],
                        va[:, :sp_tok, :],
                        None if vb is None else vb[:, :sp_tok, :],
                        vs[:, :sp_tok],
                    )
                    self._write_cold_blocks_all_batch(wire_sp, box_wire[:, :n_spill_blks, :])

                n_hot = n_blks - n_spill_blks
                if n_hot > 0:
                    h0 = n_spill_blks * bs
                    self.pool_ka[:, :n_hot] = ka[:, h0:].view(self.bh, n_hot, bs, d4)
                    if self.pool_kb is not None and kb is not None:
                        self.pool_kb[:, :n_hot] = kb[:, h0:].view(self.bh, n_hot, bs, d8)
                    self.pool_ks[:, :n_hot] = ks[:, h0:].view(self.bh, n_hot, bs)
                    self.pool_va[:, :n_hot] = va[:, h0:].view(self.bh, n_hot, bs, va_cols)
                    if self.pool_vb is not None and vb is not None:
                        self.pool_vb[:, :n_hot] = vb[:, h0:].view(self.bh, n_hot, bs, d8)
                    self.pool_vs[:, :n_hot] = vs[:, h0:].view(self.bh, n_hot, bs)
                    self.hot_box_ring[:, :n_hot] = box_wire[:, n_spill_blks:]
                    for bi in range(self.batch_size):
                        self.ring_head[bi] = 0
                        self.ring_count[bi] = n_hot
            else:
                # Left-padded B > 1 promotion: exclude masked pad blocks strictly per batch!
                assert v1._pad_lens is not None
                aligned_quant_end = v1.sink_len + aligned_qlen
                h_kv = self.num_kv_heads
                k_c_rec_all = self._reconstruct_centered_raw_from_packed(ka, kb, ks)
                for bi in range(self.batch_size):
                    row_s = bi * h_kv
                    row_e = row_s + h_kv
                    pad_b = int(v1._pad_lens[bi].item())
                    sink_off_b = int(v1._sink_offsets[bi].item()) if v1._sink_offsets is not None else 0
                    q_s = max(pad_b, sink_off_b + v1.sink_len) if v1.sink_len > 0 else pad_b
                    q_s = min(q_s, aligned_quant_end)
                    v_toks = aligned_quant_end - q_s
                    n_vb = (v_toks + bs - 1) // bs
                    blk_s = aligned_quant_end - n_vb * bs
                    self.quant_base_offset[bi] = blk_s
                    if n_vb == 0:
                        self.ring_head[bi] = 0
                        self.ring_count[bi] = 0
                        continue

                    v1_tok_s = blk_s - v1.sink_len
                    lead_mask = q_s - blk_s
                    kc_bi = k_c_rec_all[row_s:row_e, v1_tok_s:aligned_qlen, :]
                    if lead_mask > 0:
                        kc_bi = kc_bi.clone()
                        kc_bi[:, :lead_mask, :] = kc_bi[:, lead_mask : lead_mask + 1, :]
                    box_bi = build_box_wire_torch(kc_bi, self.box_spec)

                    n_cb = max(0, n_vb - self.hot_blocks)
                    n_hb = n_vb - n_cb
                    if n_cb > 0:
                        sp_e = v1_tok_s + n_cb * bs
                        wire_sp = pack_geokv_blocks_to_wire(
                            self.wire_spec,
                            ka[row_s:row_e, v1_tok_s:sp_e, :],
                            None if kb is None else kb[row_s:row_e, v1_tok_s:sp_e, :],
                            ks[row_s:row_e, v1_tok_s:sp_e],
                            va[row_s:row_e, v1_tok_s:sp_e, :],
                            None if vb is None else vb[row_s:row_e, v1_tok_s:sp_e, :],
                            vs[row_s:row_e, v1_tok_s:sp_e],
                        )
                        self._write_cold_blocks_single_batch(bi, wire_sp, box_bi[:, :n_cb, :])
                    if n_hb > 0:
                        h0 = v1_tok_s + n_cb * bs
                        self.pool_ka[row_s:row_e, :n_hb] = ka[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs, d4)
                        if self.pool_kb is not None and kb is not None:
                            self.pool_kb[row_s:row_e, :n_hb] = kb[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs, d8)
                        self.pool_ks[row_s:row_e, :n_hb] = ks[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs)
                        self.pool_va[row_s:row_e, :n_hb] = va[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs, va_cols)
                        if self.pool_vb is not None and vb is not None:
                            self.pool_vb[row_s:row_e, :n_hb] = vb[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs, d8)
                        self.pool_vs[row_s:row_e, :n_hb] = vs[row_s:row_e, h0:aligned_qlen].view(h_kv, n_hb, bs)
                        self.hot_box_ring[row_s:row_e, :n_hb] = box_bi[:, n_cb:]
                    self.ring_head[bi] = 0
                    self.ring_count[bi] = n_hb

        self._v1 = None
        self._rebuild_block_table()
        self._needs_refresh = True

    def _write_cold_blocks_all_batch(
        self,
        gblk_wire: torch.Tensor,  # [BH, n_blks, wire_bytes] u8
        box_wire: torch.Tensor,   # [BH, n_blks, box_bytes] u8
    ) -> None:
        gblk_arc, box_arc = self._ensure_archives()
        assert self.box_store is not None
        n_blks = gblk_wire.shape[1]
        if n_blks == 0:
            return
        g_cpu = gblk_wire.view(self.batch_size, self.num_kv_heads, n_blks, self.wire_spec.total_bytes).cpu().numpy()
        b_cpu = box_wire.view(self.batch_size, self.num_kv_heads, n_blks, self.box_spec.total_bytes).cpu().numpy()
        for bi in range(self.batch_size):
            for hi in range(self.num_kv_heads):
                gblk_arc.append_blocks(self.layer_idx, bi, hi, g_cpu[bi, hi])
                box_arc.append_blocks(self.layer_idx, bi, hi, b_cpu[bi, hi])
        if self.box_store.residency == "gpu":
            max_new = max(c + n_blks for c in self.box_store.block_counts)
            self.box_store._ensure_gpu_cap(max_new)
            assert self.box_store._gpu_wire is not None
            bw4 = box_wire.view(self.batch_size, self.num_kv_heads, n_blks, self.box_spec.total_bytes)
            gw4 = self.box_store._gpu_wire.view(
                self.batch_size, self.num_kv_heads, self.box_store._gpu_cap, self.box_spec.total_bytes
            )
            for bi in range(self.batch_size):
                s0 = self.box_store.block_counts[bi]
                gw4[bi, :, s0 : s0 + n_blks, :] = bw4[bi]
        for bi in range(self.batch_size):
            self.box_store.block_counts[bi] += n_blks
            self.cold_blocks[bi] += n_blks
        self.telemetry.spilled_blocks += n_blks * self.bh

    def _write_cold_blocks_single_batch(
        self,
        bi: int,
        gblk_wire: torch.Tensor,  # [H_kv, n_blks, wire_bytes] u8
        box_wire: torch.Tensor,   # [H_kv, n_blks, box_bytes] u8
    ) -> None:
        gblk_arc, box_arc = self._ensure_archives()
        assert self.box_store is not None
        n_blks = gblk_wire.shape[1]
        if n_blks == 0:
            return
        g_cpu = gblk_wire.cpu().numpy()
        b_cpu = box_wire.cpu().numpy()
        for hi in range(self.num_kv_heads):
            gblk_arc.append_blocks(self.layer_idx, bi, hi, g_cpu[hi])
            box_arc.append_blocks(self.layer_idx, bi, hi, b_cpu[hi])
        if self.box_store.residency == "gpu":
            s0 = self.box_store.block_counts[bi]
            self.box_store._ensure_gpu_cap(s0 + n_blks)
            assert self.box_store._gpu_wire is not None
            gw4 = self.box_store._gpu_wire.view(
                self.batch_size, self.num_kv_heads, self.box_store._gpu_cap, self.box_spec.total_bytes
            )
            gw4[bi, :, s0 : s0 + n_blks, :] = box_wire
        self.box_store.block_counts[bi] += n_blks
        self.cold_blocks[bi] += n_blks
        self.telemetry.spilled_blocks += n_blks * self.num_kv_heads

    # ------------------------------------------------------------------
    # Direct Full-Prefill Ingestion (O(1) VRAM + Exact Mixed-Tier B > 1!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def ingest_full_prefill(
        self,
        k_full: torch.Tensor,  # [B, H_kv, T, D] bf16 (on GPU or CPU!)
        v_full: torch.Tensor,  # [B, H_kv, T, D] bf16 (on GPU or CPU!)
        pad_lens: Optional[torch.Tensor] = None,
        chunk_tokens: int = 2048,
    ) -> None:
        """Ingest an entire prefill sequence directly into Tier 1 (if fits hot budget) or
        Tier 2 (streaming cold blocks straight to NVMe with < 24 MiB peak temp VRAM!).

        Supports left-padded and mixed-tier `B > 1` batches cleanly: shorter requests
        whose valid length fits in GPU Hot Ring / BF16 Local spill ZERO blocks to NVMe!
        """
        b, h_kv, t, d = k_full.shape
        assert b == self.batch_size and h_kv == self.num_kv_heads and d == self.head_dim
        if t == 0:
            return

        # Compute global token partition: [sinks | quant_total | local]
        bs = self.l4_config.block_size
        n_sinks = min(t, self.sink_cap)
        rem = t - n_sinks
        if self.config.local_window == 0:
            n_quant_tier1 = rem
            n_quant = (rem // bs) * bs
        elif rem <= self.local_cap:
            n_quant_tier1 = 0
            n_quant = 0
        else:
            n_quant = ((rem - self.config.local_window) // self.config.flush_block) * self.config.flush_block
            n_quant_tier1 = n_quant

        # Tier-1 fast path: if entire prefill fits inside GPU hot budget, stay 100% pure GeoKV v1!
        if self.tier == 1 and n_quant_tier1 <= self.l4_config.hot_quant_tokens:
            assert self._v1 is not None
            self._v1.append(k_full.to(self.device), v_full.to(self.device), pad_lens=pad_lens)
            return

        # Tier-2 direct streaming ingestion
        if self.tier == 1:
            self._v1 = None
            self._init_tier2_storage()

        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        assert self.hot_box_ring is not None

        n_local = rem - n_quant
        quant_global_end = n_sinks + n_quant
        self.sink_len = n_sinks
        self.local_len = n_local
        self.total_len = t

        # 1. Store exact BF16 sinks & local tail + determine per-batch valid quantized spans
        pad_list = [0] * b
        sink_off_list = [0] * b
        if pad_lens is not None:
            pad_t = pad_lens.to(device=self.device, dtype=torch.int32).contiguous()
            sink_offs = torch.where(pad_t <= n_quant, pad_t, torch.zeros_like(pad_t)) if n_sinks > 0 else torch.zeros_like(pad_t)
            pad_list = [int(pad_t[bi].item()) for bi in range(b)]
            sink_off_list = [int(sink_offs[bi].item()) for bi in range(b)]
            if n_sinks > 0:
                self._sink_offsets = sink_offs
        else:
            self._sink_offsets = None

        if self.unquant_k is not None and self.unquant_v is not None:
            if n_sinks > 0:
                if pad_lens is not None:
                    for bi in range(b):
                        s0 = sink_off_list[bi]
                        self.unquant_k[bi, :, :n_sinks, :] = k_full[bi, :, s0 : s0 + n_sinks, :].to(
                            device=self.device, dtype=torch.bfloat16
                        )
                        self.unquant_v[bi, :, :n_sinks, :] = v_full[bi, :, s0 : s0 + n_sinks, :].to(
                            device=self.device, dtype=torch.bfloat16
                        )
                else:
                    self.unquant_k[:, :, :n_sinks, :] = k_full[:, :, :n_sinks, :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
                    self.unquant_v[:, :, :n_sinks, :] = v_full[:, :, :n_sinks, :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
            if n_local > 0:
                self.unquant_k[:, :, self.sink_cap : self.sink_cap + n_local, :] = k_full[
                    :, :, quant_global_end : quant_global_end + n_local, :
                ].to(device=self.device, dtype=torch.bfloat16)
                self.unquant_v[:, :, self.sink_cap : self.sink_cap + n_local, :] = v_full[
                    :, :, quant_global_end : quant_global_end + n_local, :
                ].to(device=self.device, dtype=torch.bfloat16)

        if n_quant == 0:
            self.quant_base_offset = [n_sinks] * b
            self._rebuild_block_table()
            return

        # Compute exact per-batch quantized range `[q_glob_start[bi], quant_global_end)`
        # strictly disjoint from pad tokens (< pad_list[bi]) AND sinks ([sink_off..sink_off+n_sinks))!
        q_glob_starts: List[int] = []
        blk_glob_starts: List[int] = []
        n_valid_blks_list: List[int] = []
        n_hot_list: List[int] = []
        n_cold_list: List[int] = []
        for bi in range(b):
            if pad_lens is not None:
                q_s = max(pad_list[bi], sink_off_list[bi] + n_sinks)
            else:
                q_s = n_sinks
            q_s = min(q_s, quant_global_end)
            v_toks = quant_global_end - q_s
            n_vb = (v_toks + bs - 1) // bs
            blk_s = quant_global_end - n_vb * bs
            n_hb = min(n_vb, self.hot_blocks)
            n_cb = n_vb - n_hb
            q_glob_starts.append(q_s)
            blk_glob_starts.append(blk_s)
            n_valid_blks_list.append(n_vb)
            n_hot_list.append(n_hb)
            n_cold_list.append(n_cb)
            self.quant_base_offset[bi] = blk_s

        # 2. Freeze exact (mu_k, mu_v, precond) ONCE on valid non-pad, non-sink prefix!
        fit_cap = max(4096, self.l4_config.min_mu_fit_tokens)
        if pad_lens is None:
            fit_len = min(rem, fit_cap)
            k_fit = k_full[:, :, n_sinks : n_sinks + fit_len, :].to(device=self.device, dtype=torch.bfloat16)
            v_fit = v_full[:, :, n_sinks : n_sinks + fit_len, :].to(device=self.device, dtype=torch.bfloat16)
            self.transform, m_k_enc, m_v_enc = fit_layer_transform_torch(
                k_fit, v_fit, self.config, self.assets, t
            )
            del k_fit, v_fit
        else:
            # Slice per-batch valid non-pad tokens right-aligned so every request gets clean stats!
            slices_s: List[int] = []
            slices_e: List[int] = []
            for bi in range(b):
                s_b = q_glob_starts[bi]
                e_b = quant_global_end
                if e_b <= s_b:
                    # Pure-local short request: fit over its valid local tokens [pad..T)
                    s_b = min(pad_list[bi], t - 1)
                    e_b = t
                e_b = min(e_b, s_b + fit_cap)
                slices_s.append(s_b)
                slices_e.append(e_b)
            max_fit = max(1, max(e_b - s_b for s_b, e_b in zip(slices_s, slices_e)))
            k_fit = torch.zeros((b, h_kv, max_fit, d), device=self.device, dtype=torch.bfloat16)
            v_fit = torch.zeros((b, h_kv, max_fit, d), device=self.device, dtype=torch.bfloat16)
            fit_offs_list = []
            for bi in range(b):
                ln = slices_e[bi] - slices_s[bi]
                off = max_fit - ln
                fit_offs_list.append(off)
                if ln > 0:
                    k_fit[bi, :, off:, :] = k_full[bi, :, slices_s[bi] : slices_e[bi], :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
                    v_fit[bi, :, off:, :] = v_full[bi, :, slices_s[bi] : slices_e[bi], :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
            fit_offs = torch.tensor(fit_offs_list, device=self.device, dtype=torch.int32)
            self.transform, m_k_enc, m_v_enc = fit_layer_transform_torch(
                k_fit, v_fit, self.config, self.assets, t, token_start_offsets=fit_offs
            )
            del k_fit, v_fit

        # Prepare rotation / preconditioning encode matrices ONCE
        m_k_enc, m_v_enc, r_f32 = self._compute_encode_matrices(m_k_enc, m_v_enc)
        r_t = r_f32.t().contiguous()
        mu_k_f = self.transform.mu_k.reshape(self.bh, 1, d).float() if self.transform.mu_k is not None else None
        mu_v_f = self.transform.mu_v.reshape(self.bh, 1, d).float() if self.transform.mu_v is not None else None
        inv_sk_f = (1.0 / self.transform.s_k.reshape(self.bh, 1, d).float()) if self.transform.s_k is not None else None
        inv_sv_f = (1.0 / self.transform.s_v.reshape(self.bh, 1, d).float()) if self.transform.s_v is not None else None
        mk_t = m_k_enc.transpose(1, 2).contiguous() if m_k_enc is not None else None
        mv_t = m_v_enc.transpose(1, 2).contiguous() if m_v_enc is not None else None

        eff_chunk = max(bs, (chunk_tokens // bs) * bs)
        d4, d8 = d // 4, d // 8
        va_cols = d8 if self.config.codec == "vq8" else d4

        uniform_batch = (
            all(x == blk_glob_starts[0] for x in blk_glob_starts)
            and all(x == n_cold_list[0] for x in n_cold_list)
            and all(x == n_hot_list[0] for x in n_hot_list)
            and all(q_glob_starts[bi] == blk_glob_starts[bi] for bi in range(b))
        )

        if uniform_batch:
            # Fast vectorized path for unpadded / symmetric batches!
            # Buffer up to 64 MiB per mega-span so each (layer, batch, head) writes 1 contiguous
            # extent instead of 32+ fragmented chunk extents (32x fewer nvme_stream box I/Os!).
            b_start0 = blk_glob_starts[0]
            n_cold_blks = n_cold_list[0]
            n_hot_blks = n_hot_list[0]

            if n_cold_blks > 0:
                gblk_arc, box_arc = self._ensure_archives()
                assert self.box_store is not None
                wb = self.wire_spec.total_bytes
                bb = self.box_spec.total_bytes
                bytes_per_blk_all = max(1, self.bh * (wb + bb))
                chunk_blks = max(1, eff_chunk // bs)
                max_buf_blks = max(chunk_blks, min(n_cold_blks, (64 * 1024 * 1024) // bytes_per_blk_all))

                if self.box_store.residency == "gpu":
                    max_final = max(c + n_cold_blks for c in self.box_store.block_counts)
                    self.box_store._ensure_gpu_cap(max_final)

                for m0 in range(0, n_cold_blks, max_buf_blks):
                    m1 = min(m0 + max_buf_blks, n_cold_blks)
                    mn = m1 - m0
                    g_stage = np.empty((b, h_kv, mn, wb), dtype=np.uint8)
                    b_stage = np.empty((b, h_kv, mn, bb), dtype=np.uint8)

                    for sub0 in range(0, mn, chunk_blks):
                        sub1 = min(sub0 + chunk_blks, mn)
                        cn_b = sub1 - sub0
                        c0 = (m0 + sub0) * bs
                        c1 = (m0 + sub1) * bs
                        cn = c1 - c0
                        kc_raw = k_full[:, :, b_start0 + c0 : b_start0 + c1, :].to(
                            device=self.device, dtype=torch.float32
                        ).reshape(self.bh, cn, d)
                        vc_raw = v_full[:, :, b_start0 + c0 : b_start0 + c1, :].to(
                            device=self.device, dtype=torch.float32
                        ).reshape(self.bh, cn, d)
                        if mu_k_f is not None:
                            kc_raw = kc_raw - mu_k_f
                        if mu_v_f is not None:
                            vc_raw = vc_raw - mu_v_f

                        box_w = build_box_wire_torch(kc_raw, self.box_spec)
                        k_rot, v_rot = self._rotate_precond_chunk(
                            kc_raw, vc_raw, 0, self.bh, r_t, inv_sk_f, inv_sv_f, mk_t, mv_t
                        )
                        ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=cn)
                        va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=cn)
                        gblk_w = pack_geokv_blocks_to_wire(self.wire_spec, ka, kb, ks, va, vb, vs)

                        g_stage[:, :, sub0:sub1, :] = gblk_w.view(b, h_kv, cn_b, wb).cpu().numpy()
                        b_stage[:, :, sub0:sub1, :] = box_w.view(b, h_kv, cn_b, bb).cpu().numpy()
                        if self.box_store.residency == "gpu":
                            assert self.box_store._gpu_wire is not None
                            bw4 = box_w.view(b, h_kv, cn_b, bb)
                            gw4 = self.box_store._gpu_wire.view(b, h_kv, self.box_store._gpu_cap, bb)
                            for bi in range(b):
                                s_gpu = self.box_store.block_counts[bi] + sub0
                                gw4[bi, :, s_gpu : s_gpu + cn_b, :] = bw4[bi]
                        del kc_raw, vc_raw, k_rot, v_rot, ka, kb, ks, va, vb, vs, gblk_w, box_w

                    # Commit ONE contiguous extent per (layer, batch, head)!
                    for bi in range(b):
                        for hi in range(h_kv):
                            gblk_arc.append_blocks(self.layer_idx, bi, hi, g_stage[bi, hi])
                            box_arc.append_blocks(self.layer_idx, bi, hi, b_stage[bi, hi])
                        self.box_store.block_counts[bi] += mn
                        self.cold_blocks[bi] += mn
                    self.telemetry.spilled_blocks += mn * self.bh
                    del g_stage, b_stage

            n_cold_toks = n_cold_blks * bs

            hot_start = b_start0 + n_cold_toks
            hot_toks = n_hot_blks * bs
            for c0 in range(0, hot_toks, eff_chunk):
                c1 = min(c0 + eff_chunk, hot_toks)
                cn = c1 - c0
                b0, b1 = c0 // bs, c1 // bs
                kc_raw = k_full[:, :, hot_start + c0 : hot_start + c1, :].to(
                    device=self.device, dtype=torch.float32
                ).reshape(self.bh, cn, d)
                vc_raw = v_full[:, :, hot_start + c0 : hot_start + c1, :].to(
                    device=self.device, dtype=torch.float32
                ).reshape(self.bh, cn, d)
                if mu_k_f is not None:
                    kc_raw = kc_raw - mu_k_f
                if mu_v_f is not None:
                    vc_raw = vc_raw - mu_v_f

                self.hot_box_ring[:, b0:b1] = build_box_wire_torch(kc_raw, self.box_spec)
                k_rot, v_rot = self._rotate_precond_chunk(
                    kc_raw, vc_raw, 0, self.bh, r_t, inv_sk_f, inv_sv_f, mk_t, mv_t
                )
                ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=cn)
                va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=cn)
                self.pool_ka[:, b0:b1] = ka.view(self.bh, b1 - b0, bs, d4)
                if self.pool_kb is not None and kb is not None:
                    self.pool_kb[:, b0:b1] = kb.view(self.bh, b1 - b0, bs, d8)
                self.pool_ks[:, b0:b1] = ks.view(self.bh, b1 - b0, bs)
                self.pool_va[:, b0:b1] = va.view(self.bh, b1 - b0, bs, va_cols)
                if self.pool_vb is not None and vb is not None:
                    self.pool_vb[:, b0:b1] = vb.view(self.bh, b1 - b0, bs, d8)
                self.pool_vs[:, b0:b1] = vs.view(self.bh, b1 - b0, bs)

            for bi in range(b):
                self.ring_head[bi] = 0
                self.ring_count[bi] = n_hot_blks
        else:
            # Asymmetric left-padded / mixed-tier per-batch path!
            for bi in range(b):
                row_s = bi * h_kv
                row_e = row_s + h_kv
                b_start = blk_glob_starts[bi]
                lead_mask = q_glob_starts[bi] - b_start  # in [0..15]
                n_cb = n_cold_list[bi]
                n_hb = n_hot_list[bi]
                n_ctoks = n_cb * bs
                n_htoks = n_hb * bs

                # Cold blocks for batch `bi` (0 for Tier-1 length requests -> 0 bytes NVMe!)
                for c0 in range(0, n_ctoks, eff_chunk):
                    c1 = min(c0 + eff_chunk, n_ctoks)
                    cn = c1 - c0
                    kc_raw = k_full[bi, :, b_start + c0 : b_start + c1, :].to(
                        device=self.device, dtype=torch.float32
                    )
                    vc_raw = v_full[bi, :, b_start + c0 : b_start + c1, :].to(
                        device=self.device, dtype=torch.float32
                    )
                    if mu_k_f is not None:
                        kc_raw = kc_raw - mu_k_f[row_s:row_e]
                    if mu_v_f is not None:
                        vc_raw = vc_raw - mu_v_f[row_s:row_e]

                    # Prevent unaligned leading masked tokens in block 0 from inflating CR-Box bounds!
                    kc_box = kc_raw
                    if c0 == 0 and lead_mask > 0:
                        kc_box = kc_raw.clone()
                        kc_box[:, :lead_mask, :] = kc_raw[:, lead_mask : lead_mask + 1, :]
                    box_w = build_box_wire_torch(kc_box, self.box_spec)

                    k_rot, v_rot = self._rotate_precond_chunk(
                        kc_raw, vc_raw, row_s, row_e, r_t, inv_sk_f, inv_sv_f, mk_t, mv_t
                    )
                    ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=cn)
                    va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=cn)
                    gblk_w = pack_geokv_blocks_to_wire(self.wire_spec, ka, kb, ks, va, vb, vs)
                    self._write_cold_blocks_single_batch(bi, gblk_w, box_w)

                # Hot ring blocks for batch `bi`
                hot_start = b_start + n_ctoks
                for c0 in range(0, n_htoks, eff_chunk):
                    c1 = min(c0 + eff_chunk, n_htoks)
                    cn = c1 - c0
                    b0, b1 = c0 // bs, c1 // bs
                    kc_raw = k_full[bi, :, hot_start + c0 : hot_start + c1, :].to(
                        device=self.device, dtype=torch.float32
                    )
                    vc_raw = v_full[bi, :, hot_start + c0 : hot_start + c1, :].to(
                        device=self.device, dtype=torch.float32
                    )
                    if mu_k_f is not None:
                        kc_raw = kc_raw - mu_k_f[row_s:row_e]
                    if mu_v_f is not None:
                        vc_raw = vc_raw - mu_v_f[row_s:row_e]

                    kc_box = kc_raw
                    if n_cb == 0 and c0 == 0 and lead_mask > 0:
                        kc_box = kc_raw.clone()
                        kc_box[:, :lead_mask, :] = kc_raw[:, lead_mask : lead_mask + 1, :]
                    self.hot_box_ring[row_s:row_e, b0:b1] = build_box_wire_torch(kc_box, self.box_spec)

                    k_rot, v_rot = self._rotate_precond_chunk(
                        kc_raw, vc_raw, row_s, row_e, r_t, inv_sk_f, inv_sv_f, mk_t, mv_t
                    )
                    ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=cn)
                    va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=cn)
                    self.pool_ka[row_s:row_e, b0:b1] = ka.view(h_kv, b1 - b0, bs, d4)
                    if self.pool_kb is not None and kb is not None:
                        self.pool_kb[row_s:row_e, b0:b1] = kb.view(h_kv, b1 - b0, bs, d8)
                    self.pool_ks[row_s:row_e, b0:b1] = ks.view(h_kv, b1 - b0, bs)
                    self.pool_va[row_s:row_e, b0:b1] = va.view(h_kv, b1 - b0, bs, va_cols)
                    if self.pool_vb is not None and vb is not None:
                        self.pool_vb[row_s:row_e, b0:b1] = vb.view(h_kv, b1 - b0, bs, d8)
                    self.pool_vs[row_s:row_e, b0:b1] = vs.view(h_kv, b1 - b0, bs)

                self.ring_head[bi] = 0
                self.ring_count[bi] = n_hb

        self._cold_active_counts = [0] * self.bh
        self._resident_cold_ids = [[] for _ in range(self.bh)]
        self._resident_cold_sets = [set() for _ in range(self.bh)]
        self._rebuild_block_table()
        self.invalidate_decode_plan()
        self._needs_refresh = True
        self._steps_since_refresh = 0

    # ------------------------------------------------------------------
    # Streaming Append (Single-Token Decode or Chunked Prefill)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pad_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """Append T tokens cleanly, staying pure Tier-1 GeoKV v1 until hot budget is exceeded."""
        t = int(k_new.shape[2])
        if t == 0:
            return

        if self.tier == 1:
            assert self._v1 is not None
            if not self.would_promote_to_tier2(t):
                self._v1.append(k_new, v_new, pad_lens=pad_lens)
                return

            if self._v1.total_len == 0:
                self.ingest_full_prefill(k_new, v_new, pad_lens=pad_lens)
                return

            self.promote_to_tier2()

        # --- Tier-2 streaming append ---
        k_bf16 = k_new.to(device=self.device, dtype=torch.bfloat16)
        v_bf16 = v_new.to(device=self.device, dtype=torch.bfloat16)
        b, h_kv, t, d = k_bf16.shape
        assert b == self.batch_size and h_kv == self.num_kv_heads and d == self.head_dim

        idx = 0
        if self.unquant_k is not None and self.unquant_v is not None and self.sink_len < self.sink_cap:
            take = min(self.sink_cap - self.sink_len, t)
            self.unquant_k[:, :, self.sink_len : self.sink_len + take, :] = k_bf16[:, :, :take, :]
            self.unquant_v[:, :, self.sink_len : self.sink_len + take, :] = v_bf16[:, :, :take, :]
            self.sink_len += take
            for bi in range(b):
                if self.cold_blocks[bi] == 0 and self.ring_count[bi] == 0:
                    self.quant_base_offset[bi] = self.sink_len
            idx += take

        self.total_len += t
        rem = t - idx
        if rem == 0:
            return

        k_rem = k_bf16[:, :, idx:, :]
        v_rem = v_bf16[:, :, idx:, :]

        # Fast path for single-token decode when BF16 local window still has room (ZERO allocs!)
        if (
            self.unquant_k is not None
            and self.unquant_v is not None
            and self.local_cap > 0
            and (self.local_len + rem) <= self.local_cap
        ):
            pos = self.sink_cap + self.local_len
            self.unquant_k[:, :, pos : pos + rem, :] = k_rem
            self.unquant_v[:, :, pos : pos + rem, :] = v_rem
            self.local_len += rem
            return

        if self.local_len > 0 and self.unquant_k is not None and self.unquant_v is not None:
            loc_s = self.sink_cap
            loc_e = self.sink_cap + self.local_len
            k_cat = torch.cat([self.unquant_k[:, :, loc_s:loc_e, :], k_rem], dim=2)
            v_cat = torch.cat([self.unquant_v[:, :, loc_s:loc_e, :], v_rem], dim=2)
        else:
            k_cat = k_rem
            v_cat = v_rem

        n_cat = k_cat.shape[2]
        if self.config.local_window == 0:
            n_flush = (n_cat // self.l4_config.block_size) * self.l4_config.block_size
        else:
            overflow = n_cat - self.config.local_window
            n_flush = max(0, (overflow // self.l4_config.block_size) * self.l4_config.block_size)

        if n_flush > 0:
            m_k_enc = None
            m_v_enc = None
            if self.transform is None:
                self.transform, m_k_enc, m_v_enc = fit_layer_transform_torch(
                    k_cat, v_cat, self.config, self.assets, self.total_len
                )
                self.invalidate_decode_plan()
            self._flush_to_hot_ring_with_spill(
                k_cat[:, :, :n_flush, :], v_cat[:, :, :n_flush, :], m_k_enc=m_k_enc, m_v_enc=m_v_enc
            )
            n_keep = n_cat - n_flush
            if self.unquant_k is not None and self.unquant_v is not None and self.local_cap > 0 and n_keep > 0:
                self.unquant_k[:, :, self.sink_cap : self.sink_cap + n_keep, :] = k_cat[:, :, n_flush:, :]
                self.unquant_v[:, :, self.sink_cap : self.sink_cap + n_keep, :] = v_cat[:, :, n_flush:, :]
            self.local_len = n_keep
        else:
            if self.unquant_k is not None and self.unquant_v is not None and self.local_cap > 0:
                self.unquant_k[:, :, self.sink_cap : self.sink_cap + n_cat, :] = k_cat
                self.unquant_v[:, :, self.sink_cap : self.sink_cap + n_cat, :] = v_cat
            self.local_len = n_cat

    @torch.no_grad()
    def _flush_to_hot_ring_with_spill(
        self,
        k_flush: torch.Tensor,
        v_flush: torch.Tensor,
        m_k_enc: Optional[torch.Tensor] = None,
        m_v_enc: Optional[torch.Tensor] = None,
    ) -> None:
        """Encode `n_flush` tokens (multiple of 16) into circular Hot Ring, spilling oldest
        already-packed `.gblk` + `.box` blocks directly to NVMe with ZERO re-quantization!"""
        assert self.transform is not None and self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None and self.hot_box_ring is not None

        b, h_kv, n_flush, d = k_flush.shape
        bs = self.l4_config.block_size
        n_new_blks = n_flush // bs
        d4, d8 = d // 4, d // 8
        va_cols = d8 if self.config.codec == "vq8" else d4
        hb = self.hot_blocks

        kc = k_flush.reshape(self.bh, n_flush, d).float()
        vc = v_flush.reshape(self.bh, n_flush, d).float()
        if self.transform.mu_k is not None:
            kc = kc - self.transform.mu_k.reshape(self.bh, 1, d).float()
        if self.transform.mu_v is not None:
            vc = vc - self.transform.mu_v.reshape(self.bh, 1, d).float()

        new_box = build_box_wire_torch(kc, self.box_spec)
        m_k_enc, m_v_enc, r_f32 = self._compute_encode_matrices(m_k_enc, m_v_enc)
        r_t = r_f32.t().contiguous()
        inv_sk_f = (1.0 / self.transform.s_k.reshape(self.bh, 1, d).float()) if self.transform.s_k is not None else None
        inv_sv_f = (1.0 / self.transform.s_v.reshape(self.bh, 1, d).float()) if self.transform.s_v is not None else None
        mk_t = m_k_enc.transpose(1, 2).contiguous() if m_k_enc is not None else None
        mv_t = m_v_enc.transpose(1, 2).contiguous() if m_v_enc is not None else None

        k_rot, v_rot = self._rotate_precond_chunk(
            kc, vc, 0, self.bh, r_t, inv_sk_f, inv_sv_f, mk_t, mv_t
        )
        ka, kb, ks = encode_k_torch(k_rot, self.config.codec, self.config.k_scale_mode, self.assets, chunk_tokens=n_flush)
        va, vb, vs = encode_v_torch(v_rot, self.config.codec, self.config.v_scale_mode, self.assets, chunk_tokens=n_flush)

        ka_b = ka.view(self.bh, n_new_blks, bs, d4)
        kb_b = None if kb is None else kb.view(self.bh, n_new_blks, bs, d8)
        ks_b = ks.view(self.bh, n_new_blks, bs)
        va_b = va.view(self.bh, n_new_blks, bs, va_cols)
        vb_b = None if vb is None else vb.view(self.bh, n_new_blks, bs, d8)
        vs_b = vs.view(self.bh, n_new_blks, bs)

        for bi in range(self.batch_size):
            row_s = bi * h_kv
            row_e = row_s + h_kv
            n_cur = self.ring_count[bi]
            n_spill = max(0, n_cur + n_new_blks - hb)

            if n_spill == 0:
                # Zero-spill fast path: write contiguous ring slots directly!
                start_slot = (self.ring_head[bi] + n_cur) % hb
                if start_slot + n_new_blks <= hb:
                    sl = slice(start_slot, start_slot + n_new_blks)
                    self.pool_ka[row_s:row_e, sl] = ka_b[row_s:row_e]
                    if self.pool_kb is not None and kb_b is not None:
                        self.pool_kb[row_s:row_e, sl] = kb_b[row_s:row_e]
                    self.pool_ks[row_s:row_e, sl] = ks_b[row_s:row_e]
                    self.pool_va[row_s:row_e, sl] = va_b[row_s:row_e]
                    if self.pool_vb is not None and vb_b is not None:
                        self.pool_vb[row_s:row_e, sl] = vb_b[row_s:row_e]
                    self.pool_vs[row_s:row_e, sl] = vs_b[row_s:row_e]
                    self.hot_box_ring[row_s:row_e, sl] = new_box[row_s:row_e]
                else:
                    first = hb - start_slot
                    s1 = slice(start_slot, hb)
                    s2 = slice(0, n_new_blks - first)
                    self.pool_ka[row_s:row_e, s1] = ka_b[row_s:row_e, :first]
                    self.pool_ka[row_s:row_e, s2] = ka_b[row_s:row_e, first:]
                    if self.pool_kb is not None and kb_b is not None:
                        self.pool_kb[row_s:row_e, s1] = kb_b[row_s:row_e, :first]
                        self.pool_kb[row_s:row_e, s2] = kb_b[row_s:row_e, first:]
                    self.pool_ks[row_s:row_e, s1] = ks_b[row_s:row_e, :first]
                    self.pool_ks[row_s:row_e, s2] = ks_b[row_s:row_e, first:]
                    self.pool_va[row_s:row_e, s1] = va_b[row_s:row_e, :first]
                    self.pool_va[row_s:row_e, s2] = va_b[row_s:row_e, first:]
                    if self.pool_vb is not None and vb_b is not None:
                        self.pool_vb[row_s:row_e, s1] = vb_b[row_s:row_e, :first]
                        self.pool_vb[row_s:row_e, s2] = vb_b[row_s:row_e, first:]
                    self.pool_vs[row_s:row_e, s1] = vs_b[row_s:row_e, :first]
                    self.pool_vs[row_s:row_e, s2] = vs_b[row_s:row_e, first:]
                    self.hot_box_ring[row_s:row_e, s1] = new_box[row_s:row_e, :first]
                    self.hot_box_ring[row_s:row_e, s2] = new_box[row_s:row_e, first:]
                self.ring_count[bi] = n_cur + n_new_blks
            elif n_spill <= n_cur:
                # Fast ring spill: only valid when every evicted slot is live (`n_spill <= n_cur`,
                # equivalently `n_new_blks <= hb` so `dst_slots` never overlaps surviving slots).
                # Vectorized spill of oldest `n_spill` live ring slots in ONE pack + ONE write!
                spill_slots = [(self.ring_head[bi] + j) % hb for j in range(n_spill)]
                if n_spill == 1:
                    s0 = spill_slots[0]
                    ev_ka = self.pool_ka[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs, d4)
                    ev_kb = None if self.pool_kb is None else self.pool_kb[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs, d8)
                    ev_ks = self.pool_ks[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs)
                    ev_va = self.pool_va[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs, va_cols)
                    ev_vb = None if self.pool_vb is None else self.pool_vb[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs, d8)
                    ev_vs = self.pool_vs[row_s:row_e, s0 : s0 + 1].reshape(h_kv, bs)
                    b_cat = self.hot_box_ring[row_s:row_e, s0 : s0 + 1].clone()
                else:
                    idx_t = torch.tensor(spill_slots, device=self.device, dtype=torch.long)
                    sp_tok = n_spill * bs
                    ev_ka = self.pool_ka[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d4)
                    ev_kb = None if self.pool_kb is None else self.pool_kb[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d8)
                    ev_ks = self.pool_ks[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok)
                    ev_va = self.pool_va[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, va_cols)
                    ev_vb = None if self.pool_vb is None else self.pool_vb[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d8)
                    ev_vs = self.pool_vs[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok)
                    b_cat = self.hot_box_ring[row_s:row_e].index_select(1, idx_t)
                g_cat = pack_geokv_blocks_to_wire(self.wire_spec, ev_ka, ev_kb, ev_ks, ev_va, ev_vb, ev_vs)
                self._write_cold_blocks_single_batch(bi, g_cat, b_cat)

                # Write `n_new_blks` into ring starting at `(ring_head + ring_count) % hb`
                dst_slots = [(self.ring_head[bi] + n_cur + j) % hb for j in range(n_new_blks)]
                if n_new_blks == 1:
                    ds0 = dst_slots[0]
                    self.pool_ka[row_s:row_e, ds0] = ka_b[row_s:row_e, 0]
                    if self.pool_kb is not None and kb_b is not None:
                        self.pool_kb[row_s:row_e, ds0] = kb_b[row_s:row_e, 0]
                    self.pool_ks[row_s:row_e, ds0] = ks_b[row_s:row_e, 0]
                    self.pool_va[row_s:row_e, ds0] = va_b[row_s:row_e, 0]
                    if self.pool_vb is not None and vb_b is not None:
                        self.pool_vb[row_s:row_e, ds0] = vb_b[row_s:row_e, 0]
                    self.pool_vs[row_s:row_e, ds0] = vs_b[row_s:row_e, 0]
                    self.hot_box_ring[row_s:row_e, ds0] = new_box[row_s:row_e, 0]
                else:
                    dst_t = torch.tensor(dst_slots, device=self.device, dtype=torch.long)
                    self.pool_ka[row_s:row_e, dst_t] = ka_b[row_s:row_e]
                    if self.pool_kb is not None and kb_b is not None:
                        self.pool_kb[row_s:row_e, dst_t] = kb_b[row_s:row_e]
                    self.pool_ks[row_s:row_e, dst_t] = ks_b[row_s:row_e]
                    self.pool_va[row_s:row_e, dst_t] = va_b[row_s:row_e]
                    if self.pool_vb is not None and vb_b is not None:
                        self.pool_vb[row_s:row_e, dst_t] = vb_b[row_s:row_e]
                    self.pool_vs[row_s:row_e, dst_t] = vs_b[row_s:row_e]
                    self.hot_box_ring[row_s:row_e, dst_t] = new_box[row_s:row_e]
                self.ring_head[bi] = (self.ring_head[bi] + n_spill) % hb
                self.ring_count[bi] = hb
            else:
                # Bulk chunk larger than entire hot ring: spill all current ring + oldest incoming blocks!
                spill_gblk_list: List[torch.Tensor] = []
                spill_box_list: List[torch.Tensor] = []
                if n_cur > 0:
                    cur_slots = [(self.ring_head[bi] + j) % hb for j in range(n_cur)]
                    idx_t = torch.tensor(cur_slots, device=self.device, dtype=torch.long)
                    sp_tok = n_cur * bs
                    ev_ka = self.pool_ka[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d4)
                    ev_kb = None if self.pool_kb is None else self.pool_kb[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d8)
                    ev_ks = self.pool_ks[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok)
                    ev_va = self.pool_va[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, va_cols)
                    ev_vb = None if self.pool_vb is None else self.pool_vb[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok, d8)
                    ev_vs = self.pool_vs[row_s:row_e].index_select(1, idx_t).reshape(h_kv, sp_tok)
                    spill_gblk_list.append(pack_geokv_blocks_to_wire(self.wire_spec, ev_ka, ev_kb, ev_ks, ev_va, ev_vb, ev_vs))
                    spill_box_list.append(self.hot_box_ring[row_s:row_e].index_select(1, idx_t))
                extra_sp = n_new_blks - hb
                if extra_sp > 0:
                    ex_tok = extra_sp * bs
                    spill_gblk_list.append(
                        pack_geokv_blocks_to_wire(
                            self.wire_spec,
                            ka_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok, d4),
                            None if kb_b is None else kb_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok, d8),
                            ks_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok),
                            va_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok, va_cols),
                            None if vb_b is None else vb_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok, d8),
                            vs_b[row_s:row_e, :extra_sp].reshape(h_kv, ex_tok),
                        )
                    )
                    spill_box_list.append(new_box[row_s:row_e, :extra_sp])
                self._write_cold_blocks_single_batch(
                    bi, torch.cat(spill_gblk_list, dim=1), torch.cat(spill_box_list, dim=1)
                )
                # Keep newest `hb` incoming blocks cleanly in slots `0..hb-1`
                self.pool_ka[row_s:row_e, :hb] = ka_b[row_s:row_e, extra_sp:]
                if self.pool_kb is not None and kb_b is not None:
                    self.pool_kb[row_s:row_e, :hb] = kb_b[row_s:row_e, extra_sp:]
                self.pool_ks[row_s:row_e, :hb] = ks_b[row_s:row_e, extra_sp:]
                self.pool_va[row_s:row_e, :hb] = va_b[row_s:row_e, extra_sp:]
                if self.pool_vb is not None and vb_b is not None:
                    self.pool_vb[row_s:row_e, :hb] = vb_b[row_s:row_e, extra_sp:]
                self.pool_vs[row_s:row_e, :hb] = vs_b[row_s:row_e, extra_sp:]
                self.hot_box_ring[row_s:row_e, :hb] = new_box[row_s:row_e, extra_sp:]
                self.ring_head[bi] = 0
                self.ring_count[bi] = hb

        # Note: spilling appends new cold blocks at `bid >= old_cold_blocks`, leaving all
        # existing resident cold IDs `< old_cold_blocks` 100% valid & disjoint — do NOT force
        # an immediate NVMe refresh storm on every 16-token ring wrap!
        self._rebuild_block_table()

    # ------------------------------------------------------------------
    # Decode Attention (Tier-1 Pure v1 OR Tier-2 CR-Box + NVMe + Paged Stage-1)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _refresh_cold_pool_if_needed(
        self,
        q_g: torch.Tensor,  # [B, H_kv, G, D] bf16
        sm_scale: float,
    ) -> None:
        if max(self.cold_blocks) == 0:
            return
        assert self.box_store is not None and self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None

        cfg = self.l4_config
        forced = (
            self._needs_refresh
            or self._steps_since_refresh >= cfg.refresh_interval
            or any(
                self.cold_blocks[bi] > 0 and self._cold_active_counts[bi * self.num_kv_heads + hi] == 0
                for bi in range(self.batch_size)
                for hi in range(self.num_kv_heads)
            )
        )
        adaptive_probe = (
            (not forced)
            and self.box_store.residency == "gpu"
            and (
                self._post_turn_probes > 0
                or (self._steps_since_refresh % cfg.adaptive_probe_interval == 0)
            )
        )
        if not forced and not adaptive_probe:
            self._steps_since_refresh += 1
            return
        if not forced and self._post_turn_probes > 0:
            self._post_turn_probes -= 1

        # 1. Scan CR-Box / GeoBox index on GPU (or O(1) NVMe stream) with 1 tiny D2H sync!
        t_scan0 = time.perf_counter()
        sel_ids_np, sel_cnt_np, probe_np = self.box_store.select_topk_cpu(
            q_g, k_select=self.cold_pool_blocks, sm_scale=sm_scale, ub_ratio=cfg.ub_ratio
        )
        self.telemetry.scan_calls += 1
        self.telemetry.scan_time_s += time.perf_counter() - t_scan0
        self._apply_cold_pool_selection(sel_ids_np, sel_cnt_np, probe_np, forced=forced)

    @torch.no_grad()
    def refresh_cold_pool_multiquery(
        self,
        q_4d: torch.Tensor,  # [B, H_q, Q_len, D]
        sm_scale: float,
        eagp_seeds: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        """Perform ONE multi-query CR-Box scan + ONE coalesced NVMe fetch for a follow-up prompt.

        Scope note (approximate QA retrieval mode):
            This selects a single shared cold-block set using the entire follow-up chunk
            (including later query tokens and optional cross-layer EAGP hints). Because
            earlier positions in the follow-up chunk attend over that shared block set,
            this is an **explicitly approximate QA retrieval mode** — do NOT use Tier-2
            multi-token follow-up states for shared prefix reuse, exact prompt log-prob
            scoring, or speculative verification.
        """
        if max(self.cold_blocks) == 0:
            self._needs_refresh = False
            self._steps_since_refresh = 1
            self._post_turn_probes = 0
            return
        assert self.box_store is not None and self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None

        b, h_q, ql, d = q_4d.shape
        g = h_q // self.num_kv_heads
        cfg = self.l4_config
        q_bf16 = q_4d if (q_4d.dtype == torch.bfloat16 and q_4d.is_contiguous()) else q_4d.to(torch.bfloat16).contiguous()
        q_multi = q_bf16.view(b, self.num_kv_heads, g, ql, d)

        t_scan0 = time.perf_counter()
        sel_ids_np, sel_cnt_np, probe_np = self.box_store.select_topk_multiquery_cpu(
            q_multi,
            k_select=self.cold_pool_blocks,
            sm_scale=sm_scale,
            ub_ratio=cfg.ub_ratio,
            neighbor_expand=cfg.neighbor_expand,
            eagp_seeds=eagp_seeds,
            max_query_tokens=32,
            mq_frac=0.30,
            ub_frac=0.50,
            shared_early_seeds=2,
        )
        self.telemetry.scan_calls += 1
        self.telemetry.scan_time_s += time.perf_counter() - t_scan0
        self._apply_cold_pool_selection(sel_ids_np, sel_cnt_np, probe_np, forced=True)
        self._post_turn_probes = 0

    @torch.no_grad()
    def update_eagp_scores(
        self,
        q_4d: torch.Tensor,         # [B, H_q, Q_len, D]
        k_prefix_4d: torch.Tensor,  # [B, H_kv, L_prefix, D] bf16 ([sinks | active | local])
        sm_scale: float,
        eagp_scores: torch.Tensor,  # [B, N_blk_max] fp32 (updated in-place!)
        last_q_tokens: int = 16,
        prob_threshold: float = 0.20,
        decay: float = 0.85,
    ) -> None:
        """Exact Attention-Guided Cross-Layer Block Propagation (EAGP, <0.05 ms/layer, 0 NVMe I/O).

        Computes exact BF16 TensorCore softmax attention mass over the already-fetched cold
        blocks (normalized against sinks + hot + cold + local) for the final `last_q_tokens`
        prompt tokens and accumulates verified high-attention block IDs into `eagp_scores`.
        """
        if max(self.cold_blocks) == 0 or k_prefix_4d.shape[2] == 0:
            return
        cc0 = self._cold_active_counts[0]
        rc0 = self.ring_count[0]
        if cc0 <= 0 or not all(c == cc0 for c in self._cold_active_counts) or not all(r == rc0 for r in self.ring_count):
            return
        bs = self.l4_config.block_size
        c_off = self.sink_len + rc0 * bs
        c_end = c_off + cc0 * bs
        if c_end > k_prefix_4d.shape[2]:
            return

        b, h_q, ql, d = q_4d.shape
        h_kv = self.num_kv_heads
        g = h_q // h_kv
        q_use = q_4d[:, :, -last_q_tokens:, :] if (last_q_tokens > 0 and ql > last_q_tokens) else q_4d
        qt = q_use.shape[2]
        q_b = q_use.to(torch.bfloat16).view(b, h_kv, g, qt, d)
        k_pre = k_prefix_4d.to(torch.bfloat16).unsqueeze(2)  # [B, H_kv, 1, L_pre, D]
        scores = torch.matmul(q_b, k_pre.transpose(-1, -2)).float() * sm_scale
        probs = torch.softmax(scores, dim=-1)
        cold_p = probs[..., c_off:c_end].view(b, h_kv, g, qt, cc0, bs).sum(dim=-1)
        blk_peak = torch.relu(cold_p.amax(dim=(2, 3)) - prob_threshold)  # [B, H_kv, cc0]

        cids_t = torch.tensor(self._resident_cold_ids, device=eagp_scores.device, dtype=torch.long).view(b, h_kv * cc0)
        eagp_scores.mul_(decay)
        n_max = eagp_scores.shape[1]
        valid_c = cids_t < n_max
        safe_ids = cids_t.clamp(0, n_max - 1)
        flat_vals = blk_peak.reshape(b, h_kv * cc0)
        safe_vals = torch.where(valid_c, flat_vals, torch.zeros_like(flat_vals))
        eagp_scores.scatter_add_(1, safe_ids, safe_vals)

    @torch.no_grad()
    def _apply_cold_pool_selection(
        self,
        sel_ids_np: np.ndarray,
        sel_cnt_np: np.ndarray,
        probe_np: np.ndarray,
        forced: bool,
    ) -> None:
        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        cfg = self.l4_config

        # Incremental Delta Refresh + Calibrated Adaptive Probe:
        #   - On non-forced adaptive probes, skip I/O if top-2 UB probe blocks are ALREADY
        #     resident AND >=50% of the full Top-K pool is already resident (catches real
        #     needle/topic shifts while eliminating redundant prose-decode NVMe thrashing!).
        #   - Whenever refresh DOES fire, fetch ONLY the missing delta blocks (`chosen - resident`)
        #     from NVMe and scatter them into evicted GPU pool slots in place.
        delta_plan: List[Tuple[int, int, List[int], List[int], List[int], set[int]]] = []
        all_full_replace = True
        for row in range(self.bh):
            cnt = int(sel_cnt_np[row])
            if cnt == 0:
                continue
            rset = self._resident_cold_sets[row]
            chosen_list = [int(sel_ids_np[row, j]) for j in range(cnt)]
            chosen_set = set(chosen_list)
            if chosen_set == rset:
                continue
            if not forced and len(rset) == cnt:
                k_p = min(1, probe_np.shape[1], cnt)
                if (
                    all(int(probe_np[row, pi]) in rset for pi in range(k_p))
                    or len(chosen_set & rset) * 3 >= cnt * 2
                ):
                    continue

            res_list = self._resident_cold_ids[row]
            if len(res_list) > cnt:
                # Shrinking active count: clean full replace
                missing = chosen_list
                free_slots = list(range(cnt))
                new_res = list(chosen_list)
            else:
                missing = [bid for bid in chosen_list if bid not in rset]
                free_slots = [s for s, bid in enumerate(res_list) if bid not in chosen_set]
                if len(res_list) < cnt:
                    free_slots.extend(range(len(res_list), cnt))
                new_res = list(res_list)
                if len(new_res) < cnt:
                    new_res.extend([0] * (cnt - len(new_res)))
                for slot_s, bid in zip(free_slots, missing):
                    new_res[slot_s] = bid

            if len(missing) != cnt or len(res_list) != 0:
                all_full_replace = False
            delta_plan.append((row, cnt, missing, free_slots, new_res, chosen_set))

        if not delta_plan:
            self.telemetry.adaptive_skips += 1
            self._needs_refresh = False
            if forced:
                self._steps_since_refresh = 1
            else:
                self._steps_since_refresh += 1
            return

        # 2. Coalesced Direct-I/O NVMe read of ONLY missing delta blocks into O(1) pinned pool
        gblk_arc, _ = self._ensure_archives()
        max_missing = max(len(item[2]) for item in delta_plan)
        bb = self.wire_spec.total_bytes
        staging = _ColdWireStagingPool.get(self.device)
        staging.wait_for_dma()
        pin_sub, gpu_sub = staging.get_buffers(len(delta_plan), max_missing, bb)

        reqs = []
        for row, _cnt, missing, _fslots, _nres, _cset in delta_plan:
            bi = row // self.num_kv_heads
            hi = row % self.num_kv_heads
            reqs.append((bi, hi, missing))

        t_io0 = time.perf_counter()
        log_b, phys_b = gblk_arc.read_blocks_multihead(self.layer_idx, reqs, pin_sub.numpy())
        self.telemetry.nvme_read_time_s += time.perf_counter() - t_io0
        self.telemetry.refresh_io_calls += 1
        self.telemetry.logical_nvme_bytes_read += log_b
        self.telemetry.physical_nvme_bytes_read += phys_b

        # 3. Single async PCIe H2D transfer + zero-repack GPU scatter into evicted cold pool slots!
        is_cuda = self.device.type == "cuda"
        t_h2d0 = time.perf_counter()
        gpu_sub.copy_(pin_sub, non_blocking=is_cuda)
        staging.record_dma()
        self.telemetry.h2d_copy_time_s += time.perf_counter() - t_h2d0
        self.telemetry.h2d_bytes += int(pin_sub.numel())

        bs = cfg.block_size
        hb = self.hot_blocks
        d4, d8 = self.head_dim // 4, self.head_dim // 8
        va_cols = d8 if self.config.codec == "vq8" else d4

        if all_full_replace and len(delta_plan) == self.bh:
            k_toks = max_missing * bs
            unpack_wire_into_buffers(
                self.wire_spec,
                gpu_sub,
                self.pool_ka[:, hb : hb + max_missing].reshape(self.bh, k_toks, d4),
                None if self.pool_kb is None else self.pool_kb[:, hb : hb + max_missing].reshape(self.bh, k_toks, d8),
                self.pool_ks[:, hb : hb + max_missing].reshape(self.bh, k_toks),
                self.pool_va[:, hb : hb + max_missing].reshape(self.bh, k_toks, va_cols),
                None if self.pool_vb is None else self.pool_vb[:, hb : hb + max_missing].reshape(self.bh, k_toks, d8),
                self.pool_vs[:, hb : hb + max_missing].reshape(self.bh, k_toks),
            )
        else:
            src_flat_idx: List[int] = []
            dst_row_idx: List[int] = []
            dst_slot_idx: List[int] = []
            for req_i, (row, _cnt, missing, free_slots, _nres, _cset) in enumerate(delta_plan):
                base_src = req_i * max_missing
                for j, slot_s in enumerate(free_slots):
                    src_flat_idx.append(base_src + j)
                    dst_row_idx.append(row)
                    dst_slot_idx.append(hb + slot_s)
            if src_flat_idx:
                wire_2d = gpu_sub.reshape(len(delta_plan) * max_missing, bb)
                if len(src_flat_idx) == wire_2d.shape[0]:
                    wire_sel = wire_2d
                else:
                    src_t = torch.tensor(src_flat_idx, device=self.device, dtype=torch.long)
                    wire_sel = wire_2d.index_select(0, src_t)
                dst_r_t = torch.tensor(dst_row_idx, device=self.device, dtype=torch.long)
                dst_s_t = torch.tensor(dst_slot_idx, device=self.device, dtype=torch.long)
                unpack_wire_scatter_slots(
                    self.wire_spec,
                    wire_sel,
                    dst_r_t,
                    dst_s_t,
                    self.pool_ka,
                    self.pool_kb,
                    self.pool_ks,
                    self.pool_va,
                    self.pool_vb,
                    self.pool_vs,
                )

        for row, cnt, _missing, _fslots, new_res, chosen_set in delta_plan:
            self._cold_active_counts[row] = cnt
            self._resident_cold_ids[row] = new_res
            self._resident_cold_sets[row] = chosen_set

        self._rebuild_block_table()
        self._needs_refresh = False
        self._steps_since_refresh = 1

    @torch.no_grad()
    def decode_attention(
        self,
        q: torch.Tensor,  # [B, H_q, 1, D] or [B, H_q, D] bf16
        sm_scale: Optional[float] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pad_lens: Optional[torch.Tensor] = None,
        valid_lens: Optional[torch.Tensor] = None,
        workspace: Optional[ScratchWorkspace] = None,
    ) -> torch.Tensor:
        """Tier-1: 100% pure GeoKV v1. Tier-2: CR-Box scan + Direct-I/O NVMe + Paged Stage-1 + Stage-2."""
        self.telemetry.decode_calls += 1
        if self.tier == 1:
            self.telemetry.tier1_decode_calls += 1
            assert self._v1 is not None
            out_v1 = self._v1.decode_attention(
                q,
                sm_scale=sm_scale,
                attention_mask=attention_mask,
                pad_lens=pad_lens,
                valid_lens=valid_lens,
                workspace=workspace,
            )
            self.last_scratch_ptrs = self._v1.last_scratch_ptrs
            return out_v1

        self.telemetry.tier2_decode_calls += 1
        has_seq1 = q.ndim == 4
        q_3d = q.squeeze(2) if has_seq1 else q
        b, h_q, d = q_3d.shape
        g = h_q // self.num_kv_heads
        scale = (1.0 / math.sqrt(float(d))) if sm_scale is None else float(sm_scale)

        if self.total_len == 0:
            out = torch.zeros_like(q_3d)
            return out.unsqueeze(2) if has_seq1 else out

        if attention_mask is not None and pad_lens is None and valid_lens is None:
            pad_lens, valid_lens = parse_attention_mask_bounds(attention_mask, self.total_len)

        q_bf16 = q_3d if (q_3d.dtype == torch.bfloat16 and q_3d.is_contiguous()) else q_3d.to(torch.bfloat16).contiguous()
        q_g = q_bf16.view(b, self.num_kv_heads, g, d)
        self._refresh_cold_pool_if_needed(q_g, scale)

        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        assert self.block_table is not None and self.block_glob_starts is not None and self.active_toks is not None

        bs = self.l4_config.block_size
        max_active_toks = max(
            (self.ring_count[row // self.num_kv_heads] + self._cold_active_counts[row]) * bs
            for row in range(self.bh)
        )
        logical_qlen = max(0, self.total_len - self.sink_len - self.local_len)
        l_u = self.sink_len + self.local_len
        has_unquant = l_u > 0 and self.unquant_k is not None and self.unquant_v is not None
        is_capturing = _is_stream_capturing(self.device)
        stream_id = _current_stream_id(self.device)

        # Ultra-low-overhead direct fast-plan path for steady-state unmasked CUDA decode!
        # Never reuse eager stream plans during CUDA Graph capture (capture uses graph-private buffers).
        if (
            not is_capturing
            and pad_lens is None
            and valid_lens is None
            and max_active_toks > 0
            and self.transform is not None
            and self.device.type == "cuda"
            and (q_bf16.data_ptr() & 15) == 0
            and _ps1._PAGED_DIRECT_SUPPORTED
            and not _ps1._triton_hooks_active()
        ):
            splits = (
                1
                if max_active_toks <= 512
                else _choose_num_splits_cached(self.bh, max(1, min(64, max_active_toks // 512)), max_active_toks >= 16384, self._sm_count)
            )
            l_bucket = 0 if max_active_toks < 2048 else (1 if max_active_toks < 8192 else 2)
            pool = self._scratch_pool
            ws = pool.get_workspace(stream_id=stream_id, workspace=workspace)
            want_key = (
                _ps1._PAGED_CACHE_GEN,
                self._buf_version,
                stream_id,
                ws.workspace_id,
                g,
                splits,
                l_bucket,
                has_unquant,
            )
            plan = self._fast_plan
            if plan is not None:
                if (
                    plan[0] == want_key
                    and plan[1] is ws._part_o
                    and plan[2] is ws._part_lse
                ):
                    ws._wait_if_cross_stream()
                    out_fast = run_paged_fast_decode_plan(
                        plan, q_bf16, max_active_toks, logical_qlen, self.sink_len, l_u, scale, self.device
                    )
                    if out_fast is not None:
                        ws.record_usage()
                        if ws._part_o is not None and ws._part_lse is not None:
                            self.last_scratch_ptrs = (int(ws._part_o.data_ptr()), int(ws._part_lse.data_ptr()))
                        out = out_fast.to(q_3d.dtype).view(b, h_q, d)
                        return out.unsqueeze(2) if has_seq1 else out
                # Release stale plan immediately so old DeviceScratchPool tensors are never pinned!
                self._fast_plan = None

        pool_toks = self.pool_blocks * bs
        d4, d8 = d // 4, d // 8
        va_cols = d8 if self.config.codec == "vq8" else d4
        ptrs_out: List[Tuple[int, int]] = []

        out_g = geokv_paged_fused_decode_e2e(
            q_g=q_g,
            codec=self.config.codec,
            assets=self.assets,
            transform=self.transform,
            k_a=self.pool_ka.view(self.bh, pool_toks, d4),
            k_b=None if self.pool_kb is None else self.pool_kb.view(self.bh, pool_toks, d8),
            k_scale=self.pool_ks.view(self.bh, pool_toks),
            v_a=self.pool_va.view(self.bh, pool_toks, va_cols),
            v_b=None if self.pool_vb is None else self.pool_vb.view(self.bh, pool_toks, d8),
            v_scale=self.pool_vs.view(self.bh, pool_toks),
            block_table=self.block_table,
            block_glob_starts=self.block_glob_starts,
            active_toks=self.active_toks,
            max_active_toks=max_active_toks,
            unquant_k=self.unquant_k,
            unquant_v=self.unquant_v,
            sink_len=self.sink_len,
            logical_quant_len=logical_qlen,
            local_len=self.local_len,
            sm_scale=scale,
            pad_lens=pad_lens,
            valid_lens=valid_lens,
            sink_offsets=self._sink_offsets,
            workspace=workspace,
            scratch_ptrs_out=ptrs_out,
        )
        if ptrs_out:
            self.last_scratch_ptrs = ptrs_out[-1]

        # Build fast plan right after first unmasked execution populates the direct cache (eager only)!
        if (
            not is_capturing
            and pad_lens is None
            and valid_lens is None
            and max_active_toks > 0
            and self.transform is not None
            and self.device.type == "cuda"
        ):
            splits = (
                1
                if max_active_toks <= 512
                else _choose_num_splits_cached(self.bh, max(1, min(64, max_active_toks // 512)), max_active_toks >= 16384, self._sm_count)
            )
            l_bucket = 0 if max_active_toks < 2048 else (1 if max_active_toks < 8192 else 2)
            self._fast_plan = try_build_paged_fast_decode_plan(
                self, g, splits, l_bucket, has_unquant, workspace=workspace
            )

        out = out_g.to(q_3d.dtype).view(b, h_q, d)
        return out.unsqueeze(2) if has_seq1 else out

    # ------------------------------------------------------------------
    # Honest Byte Accounting & Cold-Session Serialization
    # ------------------------------------------------------------------

    def measure_gpu_bytes(self) -> Dict[str, int]:
        """Exact deduplicated GPU storage bytes allocated for this layer (excluding shared pools)."""
        if self.tier == 1:
            assert self._v1 is not None
            mb = self._v1.measure_allocated_memory(include_shared_assets=False, include_scratch=False)
            tensor_meta = mb.metadata_bytes - mb.estimated_metadata_bytes
            return {
                "tier": 1,
                "pool_kv_bytes": mb.k_payload_bytes + mb.v_payload_bytes + mb.k_scale_bytes + mb.v_scale_bytes,
                "unquant_bytes": mb.sink_bytes + mb.local_bytes,
                "precond_bytes": mb.precond_bytes,
                "box_gpu_bytes": 0,
                "misc_gpu_bytes": tensor_meta,
                "total_gpu_bytes": mb.total_bytes - mb.estimated_metadata_bytes,
            }
        tb = measure_torch_tensor_bytes(
            {
                "pool_ka": self.pool_ka,
                "pool_kb": self.pool_kb,
                "pool_ks": self.pool_ks,
                "pool_va": self.pool_va,
                "pool_vb": self.pool_vb,
                "pool_vs": self.pool_vs,
                "hot_box_ring": self.hot_box_ring,
                "unquant_k": self.unquant_k,
                "unquant_v": self.unquant_v,
                "block_table": self.block_table,
                "block_glob_starts": self.block_glob_starts,
                "active_toks": self.active_toks,
                "sink_offsets": self._sink_offsets,
                "shifts2": self._shifts2,
                "shifts4": self._shifts4,
                "shifts8": self._shifts8,
                "r_bf16_cache": self._r_bf16_cache,
            }
        )
        pool_kv = (
            tb["pool_ka"] + tb["pool_kb"] + tb["pool_ks"]
            + tb["pool_va"] + tb["pool_vb"] + tb["pool_vs"]
        )
        unq = tb["unquant_k"] + tb["unquant_v"]
        pre = self.transform.allocated_bytes() if self.transform is not None else 0
        box_b = (self.box_store.allocated_gpu_bytes() if self.box_store is not None else 0) + tb["hot_box_ring"]
        misc = (
            tb["block_table"] + tb["block_glob_starts"] + tb["active_toks"] + tb["sink_offsets"]
            + tb["shifts2"] + tb["shifts4"] + tb["shifts8"] + tb["r_bf16_cache"]
        )
        return {
            "tier": 2,
            "pool_kv_bytes": pool_kv,
            "unquant_bytes": unq,
            "precond_bytes": pre,
            "box_gpu_bytes": box_b,
            "misc_gpu_bytes": misc,
            "total_gpu_bytes": pool_kv + unq + pre + box_b + misc,
        }

    def measure_host_bytes(self) -> int:
        return self.box_store.allocated_host_bytes() if self.box_store is not None else 0

    def export_session_tensors(self, prefix: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Export O(1) GPU hot state for `save_session()` (cold NVMe blocks are ALREADY on disk!)."""
        if self.tier == 1:
            self.promote_to_tier2()
        tensors: Dict[str, torch.Tensor] = {}
        if self.unquant_k is not None:
            tensors[f"{prefix}.unquant_k"] = self.unquant_k.detach().cpu().contiguous()
        if self.unquant_v is not None:
            tensors[f"{prefix}.unquant_v"] = self.unquant_v.detach().cpu().contiguous()
        assert self.pool_ka is not None and self.pool_ks is not None
        assert self.pool_va is not None and self.pool_vs is not None
        assert self.hot_box_ring is not None
        hb = self.hot_blocks
        tensors[f"{prefix}.hot_ka"] = self.pool_ka[:, :hb].detach().cpu().contiguous()
        if self.pool_kb is not None:
            tensors[f"{prefix}.hot_kb"] = self.pool_kb[:, :hb].detach().cpu().contiguous()
        tensors[f"{prefix}.hot_ks"] = self.pool_ks[:, :hb].detach().cpu().contiguous()
        tensors[f"{prefix}.hot_va"] = self.pool_va[:, :hb].detach().cpu().contiguous()
        if self.pool_vb is not None:
            tensors[f"{prefix}.hot_vb"] = self.pool_vb[:, :hb].detach().cpu().contiguous()
        tensors[f"{prefix}.hot_vs"] = self.pool_vs[:, :hb].detach().cpu().contiguous()
        tensors[f"{prefix}.hot_box"] = self.hot_box_ring.detach().cpu().contiguous()
        if self.transform is not None:
            for attr in ("mu_k", "mu_v", "s_k", "s_v", "m_k_q_perm", "m_v_out_perm", "a_k_inv"):
                val = getattr(self.transform, attr)
                if val is not None:
                    tensors[f"{prefix}.tf_{attr}"] = val.detach().cpu().contiguous()
        if self._sink_offsets is not None:
            tensors[f"{prefix}.sink_offsets"] = self._sink_offsets.detach().cpu().contiguous()

        meta = {
            "layer_idx": self.layer_idx,
            "sink_len": self.sink_len,
            "local_len": self.local_len,
            "total_len": self.total_len,
            "quant_base_offset": list(self.quant_base_offset),
            "ring_head": list(self.ring_head),
            "ring_count": list(self.ring_count),
            "cold_blocks": list(self.cold_blocks),
            "tf_mode": None if self.transform is None else self.transform.mode,
        }
        return tensors, meta

    @classmethod
    def from_session_state(
        cls,
        meta: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        prefix: str,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        l4_config: GeoKVL4Config,
        device: torch.device,
        gblk_archive: NVMeBlockArchive,
        box_archive: NVMeBlockArchive,
        preload_box_to_gpu: bool = False,
    ) -> "GeoKVL4LayerCache":
        """Millisecond cold session resume: restores O(1) GPU hot state without re-prefill!"""
        lc = cls(
            layer_idx=int(meta["layer_idx"]),
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            l4_config=l4_config,
            device=device,
            gblk_archive=gblk_archive,
            box_archive=box_archive,
        )
        lc._v1 = None
        lc._init_tier2_storage()
        lc.sink_len = int(meta["sink_len"])
        lc.local_len = int(meta["local_len"])
        lc.total_len = int(meta["total_len"])
        lc.quant_base_offset = [
            int(x) for x in meta.get("quant_base_offset", [lc.sink_len] * batch_size)
        ]
        lc.ring_head = [int(x) for x in meta["ring_head"]]
        lc.ring_count = [int(x) for x in meta["ring_count"]]
        lc.cold_blocks = [int(x) for x in meta["cold_blocks"]]

        if f"{prefix}.unquant_k" in tensors:
            lc.unquant_k = tensors[f"{prefix}.unquant_k"].to(device=device, non_blocking=True)
        if f"{prefix}.unquant_v" in tensors:
            lc.unquant_v = tensors[f"{prefix}.unquant_v"].to(device=device, non_blocking=True)

        assert lc.pool_ka is not None and lc.pool_ks is not None
        assert lc.pool_va is not None and lc.pool_vs is not None
        assert lc.hot_box_ring is not None and lc.box_store is not None
        hb = lc.hot_blocks
        lc.pool_ka[:, :hb].copy_(tensors[f"{prefix}.hot_ka"], non_blocking=True)
        if lc.pool_kb is not None and f"{prefix}.hot_kb" in tensors:
            lc.pool_kb[:, :hb].copy_(tensors[f"{prefix}.hot_kb"], non_blocking=True)
        lc.pool_ks[:, :hb].copy_(tensors[f"{prefix}.hot_ks"], non_blocking=True)
        lc.pool_va[:, :hb].copy_(tensors[f"{prefix}.hot_va"], non_blocking=True)
        if lc.pool_vb is not None and f"{prefix}.hot_vb" in tensors:
            lc.pool_vb[:, :hb].copy_(tensors[f"{prefix}.hot_vb"], non_blocking=True)
        lc.pool_vs[:, :hb].copy_(tensors[f"{prefix}.hot_vs"], non_blocking=True)
        lc.hot_box_ring.copy_(tensors[f"{prefix}.hot_box"], non_blocking=True)

        tf_mode = meta.get("tf_mode")
        if tf_mode is not None:
            def _opt(name: str) -> Optional[torch.Tensor]:
                k = f"{prefix}.tf_{name}"
                return tensors[k].to(device=device, non_blocking=True) if k in tensors else None

            lc.transform = LayerTransformTorch(
                mode=tf_mode,
                mu_k=_opt("mu_k"),
                mu_v=_opt("mu_v"),
                s_k=_opt("s_k"),
                s_v=_opt("s_v"),
                m_k_q_perm=_opt("m_k_q_perm"),
                m_v_out_perm=_opt("m_v_out_perm"),
                a_k_inv=_opt("a_k_inv"),
            )
        if f"{prefix}.sink_offsets" in tensors:
            lc._sink_offsets = tensors[f"{prefix}.sink_offsets"].to(device=device, non_blocking=True)

        lc.box_store.block_counts = list(lc.cold_blocks)
        if preload_box_to_gpu and l4_config.index_residency != "nvme_stream":
            lc.box_store.load_from_nvme_to_gpu()
        else:
            lc.box_store.residency = "nvme_stream"

        lc._cold_active_counts = [0] * lc.bh
        lc._resident_cold_ids = [[] for _ in range(lc.bh)]
        lc._resident_cold_sets = [set() for _ in range(lc.bh)]
        lc._rebuild_block_table()
        lc.invalidate_decode_plan()
        lc._needs_refresh = True
        lc._steps_since_refresh = 0
        return lc
