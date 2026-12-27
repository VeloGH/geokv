"""GeoKV-L4: Unified 2-Tier Sub-3-Bit CUDA KV-Cache + Direct-I/O NVMe Virtual Attention."""

from .box_index import BoxIndexStore, BoxWireSpec, IndexMode, build_box_wire_torch, scan_box_wire_gpu
from .config import GeoKVL4Config, IndexResidency
from .hf_cache_l4 import (
    GeoKVL4HFCache,
    geokv_l4_patched,
    patch_model_with_geokv_l4,
    register_geokv_l4_attention,
    unpatch_model_from_geokv_l4,
)
from .layerwise_prefill import prefill_layerwise_l4
from .nvme_io import DirectIOFile, IOStats, NVMeBlockArchive, SECTOR_SIZE
from .paged_stage1 import geokv_paged_fused_decode_e2e
from .tier_cache import GeoKVL4LayerCache, LayerTelemetry
from .wire import WireBlockSpec, pack_geokv_blocks_to_wire, unpack_wire_into_buffers

__all__ = [
    "BoxIndexStore",
    "BoxWireSpec",
    "DirectIOFile",
    "GeoKVL4Config",
    "GeoKVL4HFCache",
    "GeoKVL4LayerCache",
    "IOStats",
    "IndexMode",
    "IndexResidency",
    "LayerTelemetry",
    "NVMeBlockArchive",
    "SECTOR_SIZE",
    "WireBlockSpec",
    "build_box_wire_torch",
    "geokv_l4_patched",
    "geokv_paged_fused_decode_e2e",
    "pack_geokv_blocks_to_wire",
    "patch_model_with_geokv_l4",
    "prefill_layerwise_l4",
    "register_geokv_l4_attention",
    "scan_box_wire_gpu",
    "unpack_wire_into_buffers",
    "unpatch_model_from_geokv_l4",
]
