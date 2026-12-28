"""Strict, zero-omission byte accounting for GeoKV and baseline KV caches.

Every single allocated byte is counted:
  - Packed quantized K & V payloads
  - Per-token K & V scales (FP16)
  - Exact BF16 attention sink buffer (allocated capacity)
  - Exact BF16 local unquantized tail buffer (allocated capacity)
  - Per-(batch, layer, kv_head) centering & preconditioning parameters
  - Shared orthogonal rotation matrix & universal codebooks
  - Auxiliary scalar/index metadata
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .codebooks import load_codebooks
from .config import GeoKVConfig, PrecondMode


@dataclass(frozen=True)
class MemoryBreakdown:
    """Complete byte-level breakdown of a KV cache configuration."""

    batch_size: int
    num_layers: int
    num_kv_heads: int
    seq_len: int
    head_dim: int
    # Exact byte components
    k_payload_bytes: int
    v_payload_bytes: int
    k_scale_bytes: int
    v_scale_bytes: int
    sink_bytes: int
    local_bytes: int
    precond_bytes: int
    shared_asset_bytes: int
    metadata_bytes: int
    # Reference BF16 baseline (exact K + V in BF16 for same B, L_layers, H_kv, seq_len, D)
    bf16_total_bytes: int
    # Optional granular separation between estimated scalar metadata, measured tensor storage,
    # and peak device allocation (populated by runtime GPU/CPU memory meters).
    estimated_metadata_bytes: int = 0
    measured_tensor_bytes: int | None = None
    peak_device_allocated_bytes: int | None = None

    @property
    def total_bytes(self) -> int:
        return (
            self.k_payload_bytes
            + self.v_payload_bytes
            + self.k_scale_bytes
            + self.v_scale_bytes
            + self.sink_bytes
            + self.local_bytes
            + self.precond_bytes
            + self.shared_asset_bytes
            + self.metadata_bytes
        )

    @property
    def total_kv_elements(self) -> int:
        return 2 * self.batch_size * self.num_layers * self.num_kv_heads * self.seq_len * self.head_dim

    @property
    def true_bits_per_elem(self) -> float:
        elems = self.total_kv_elements
        if elems == 0:
            return 0.0
        return (self.total_bytes * 8.0) / float(elems)

    @property
    def compression_ratio_vs_bf16(self) -> float:
        if self.total_bytes == 0:
            return float("inf")
        return float(self.bf16_total_bytes) / float(self.total_bytes)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "seq_len": self.seq_len,
            "head_dim": self.head_dim,
            "k_payload_bytes": self.k_payload_bytes,
            "v_payload_bytes": self.v_payload_bytes,
            "k_scale_bytes": self.k_scale_bytes,
            "v_scale_bytes": self.v_scale_bytes,
            "sink_bytes": self.sink_bytes,
            "local_bytes": self.local_bytes,
            "precond_bytes": self.precond_bytes,
            "shared_asset_bytes": self.shared_asset_bytes,
            "metadata_bytes": self.metadata_bytes,
            "estimated_metadata_bytes": self.estimated_metadata_bytes,
            "total_bytes": self.total_bytes,
            "bf16_total_bytes": self.bf16_total_bytes,
            "true_bits_per_elem": round(self.true_bits_per_elem, 6),
            "compression_ratio_vs_bf16": round(self.compression_ratio_vs_bf16, 4),
        }
        if self.measured_tensor_bytes is not None:
            out["measured_tensor_bytes"] = self.measured_tensor_bytes
        if self.peak_device_allocated_bytes is not None:
            out["peak_device_allocated_bytes"] = self.peak_device_allocated_bytes
        return out


def precond_bytes_per_head(mode: PrecondMode, head_dim: int, center_k: bool, center_v: bool) -> int:
    """Exact runtime FP16 bytes per (batch, layer, kv_head) for centering & preconditioning.

    - Centering vectors: mu_k (D*2 B if center_k) + mu_v (D*2 B if center_v)
    - none: 0 extra
    - diag_kv / diag_qkv: s_k (D*2 B) + s_v (D*2 B)
    - geom_kv: symmetric eigenfactors U_k (D*D*2 B) + l_k (D*2 B) + U_v (D*D*2 B) + l_v (D*2 B)
      (note: storing folded M_k_q & M_v_out when encode is done via U^T uses exact same 2*D*D*2 B!)
    - geom_qkv: A_k (D*D*2 B) + A_k_inv (D*D*2 B) + U_v (D*D*2 B) + l_v (D*2 B)
    """
    b = 0
    if center_k:
        b += head_dim * 2
    if center_v:
        b += head_dim * 2
    if mode == "none":
        return b
    if mode in ("diag_kv", "diag_qkv"):
        return b + 2 * head_dim * 2
    if mode == "geom_kv":
        # U_k, U_v (FP16) + l_k, l_v (FP16)
        return b + 2 * (head_dim * head_dim * 2) + 2 * (head_dim * 2)
    if mode == "geom_qkv":
        # A_k, A_k_inv, U_v (FP16) + l_v (FP16)
        return b + 3 * (head_dim * head_dim * 2) + (head_dim * 2)
    raise ValueError(f"Unknown mode: {mode}")


def compute_analytical_memory(
    config: GeoKVConfig,
    batch_size: int,
    num_layers: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    quantized_capacity: int | None = None,
    count_allocated_local_capacity: bool = True,
) -> MemoryBreakdown:
    """Exact analytical byte count for GeoKV under a given geometry.

    If `count_allocated_local_capacity` is True (default, strict worst-case),
    the BF16 local window is charged its full ring/buffer capacity
    `min(seq_len, local_window + flush_block - 1)` when `seq_len > sink_size`.
    """
    n_heads_total = batch_size * num_layers * num_kv_heads
    dtype_b = config.unquantized_dtype_bytes

    n_sinks = min(seq_len, config.sink_size)
    rem = max(0, seq_len - n_sinks)

    max_local_cap = config.local_window + config.flush_block - 1 if config.local_window > 0 else 0
    if config.local_window == 0:
        n_quant_used = rem
        n_local_used = 0
    elif rem <= max_local_cap:
        n_local_used = rem
        n_quant_used = 0
    else:
        # Tokens flushed in multiples of flush_block keeping at least local_window in BF16
        overflow = rem - config.local_window
        n_flushes = overflow // config.flush_block
        n_quant_used = n_flushes * config.flush_block
        n_local_used = rem - n_quant_used

    n_quant_alloc = n_quant_used if quantized_capacity is None else max(n_quant_used, quantized_capacity)
    if count_allocated_local_capacity and rem > 0:
        n_local_alloc = min(rem, max_local_cap) if n_quant_used == 0 else max_local_cap
    else:
        n_local_alloc = n_local_used

    k_bpt = config.k_payload_bytes_per_token(head_dim)
    v_bpt = config.v_payload_bytes_per_token(head_dim)

    k_payload_bytes = n_heads_total * n_quant_alloc * k_bpt
    v_payload_bytes = n_heads_total * n_quant_alloc * v_bpt
    k_scale_bytes = n_heads_total * n_quant_alloc * 2  # FP16
    v_scale_bytes = n_heads_total * n_quant_alloc * 2  # FP16

    sink_bytes = n_heads_total * n_sinks * 2 * head_dim * dtype_b
    local_bytes = n_heads_total * n_local_alloc * 2 * head_dim * dtype_b

    eff_mode = config.effective_precond_mode(seq_len)
    if n_quant_used > 0:
        p_bytes = n_heads_total * precond_bytes_per_head(
            eff_mode, head_dim, config.center_k, config.center_v
        )
    else:
        p_bytes = 0

    # Shared orthogonal rotation matrix R (FP16 D*D*2) + universal FP16 codebooks (shared across model)
    cb = load_codebooks()
    shared_asset_bytes = (head_dim * head_dim * 2) + cb.total_runtime_bytes_fp16(config.codec)

    # Exact per-layer/per-cache scalar metadata (lengths, capacities, flags): 64 bytes per layer
    metadata_bytes = num_layers * 64

    bf16_total_bytes = 2 * n_heads_total * seq_len * head_dim * 2

    return MemoryBreakdown(
        batch_size=batch_size,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        k_payload_bytes=k_payload_bytes,
        v_payload_bytes=v_payload_bytes,
        k_scale_bytes=k_scale_bytes,
        v_scale_bytes=v_scale_bytes,
        sink_bytes=sink_bytes,
        local_bytes=local_bytes,
        precond_bytes=p_bytes,
        shared_asset_bytes=shared_asset_bytes,
        metadata_bytes=metadata_bytes,
        bf16_total_bytes=bf16_total_bytes,
        estimated_metadata_bytes=metadata_bytes,
    )


def compute_numpy_oracle_memory(oracle_cache: Any) -> MemoryBreakdown:
    """Measure exact allocated bytes of a GeoKVOracleCacheNP (converted to runtime FP16/BF16 dtypes)."""
    return oracle_cache.measure_runtime_memory()


def measure_torch_tensor_bytes(tensors: Dict[str, Any]) -> Dict[str, int]:
    """Measure exact allocated GPU/CPU storage bytes of a dict of PyTorch tensors.

    Deduplicates strictly by underlying `untyped_storage().data_ptr()` and charges the full
    allocated storage size `untyped_storage().nbytes()` once to the first tensor referencing
    that storage. This prevents both double-counting overlapping views and under-counting
    disjoint slices of a shared allocation.
    """
    seen_storages: set[int] = set()
    out: Dict[str, int] = {}
    for name, t in tensors.items():
        if t is None:
            out[name] = 0
            continue
        storage = t.untyped_storage()
        ptr = int(storage.data_ptr())
        if ptr == 0 or ptr in seen_storages:
            out[name] = 0
        else:
            seen_storages.add(ptr)
            out[name] = int(storage.nbytes())
    return out
