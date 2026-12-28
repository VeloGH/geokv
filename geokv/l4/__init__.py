"""GeoKV-L4: Unified 2-Tier Sub-3-Bit CUDA KV-Cache + Direct-I/O NVMe Virtual Attention.

Pure-NumPy/stdlib components (`GeoKVL4Config`, `IndexResidency`, `DirectIOFile`,
`IOStats`, `NVMeBlockArchive`, `SECTOR_SIZE`) load with zero optional GPU dependencies.
Torch/Triton/Transformers components are loaded lazily on attribute access (PEP 562).
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

from .config import GeoKVL4Config, IndexMode, IndexResidency
from .nvme_io import DirectIOFile, IOStats, NVMeBlockArchive, SECTOR_SIZE

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BoxIndexStore": (".box_index", "BoxIndexStore"),
    "BoxWireSpec": (".box_index", "BoxWireSpec"),
    "build_box_wire_torch": (".box_index", "build_box_wire_torch"),
    "scan_box_wire_gpu": (".box_index", "scan_box_wire_gpu"),
    "GeoKVL4HFCache": (".hf_cache_l4", "GeoKVL4HFCache"),
    "geokv_l4_patched": (".hf_cache_l4", "geokv_l4_patched"),
    "patch_model_with_geokv_l4": (".hf_cache_l4", "patch_model_with_geokv_l4"),
    "register_geokv_l4_attention": (".hf_cache_l4", "register_geokv_l4_attention"),
    "unpatch_model_from_geokv_l4": (".hf_cache_l4", "unpatch_model_from_geokv_l4"),
    "prefill_layerwise_l4": (".layerwise_prefill", "prefill_layerwise_l4"),
    "geokv_paged_fused_decode_e2e": (".paged_stage1", "geokv_paged_fused_decode_e2e"),
    "GeoKVL4LayerCache": (".tier_cache", "GeoKVL4LayerCache"),
    "LayerTelemetry": (".tier_cache", "LayerTelemetry"),
    "WireBlockSpec": (".wire", "WireBlockSpec"),
    "pack_geokv_blocks_to_wire": (".wire", "pack_geokv_blocks_to_wire"),
    "unpack_wire_into_buffers": (".wire", "unpack_wire_into_buffers"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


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
