"""Drop-in HuggingFace `transformers.Cache` & Cold-Session Engine for GeoKV-L4.

Features:
  - 100% zero-regression Tier-1 pass-through to GeoKV v1 when sequence fits hot budget.
  - Seamless Tier-2 execution (CR-Box/GeoBox GPU scan + Direct-I/O NVMe + Paged Stage-1)
    including follow-up multi-token question prefill (`q_len > 1` on a Tier-2 session!)
    without ever materializing full cold BF16 KV tensors.
    NOTE: Tier-2 multi-token follow-up retrieval selects one shared cold-block set across
    the follow-up chunk (including later query tokens and cross-layer EAGP hints); it is
    an **explicitly approximate QA retrieval mode** and must NOT be used for shared prefix
    reuse, exact prompt log-probability scoring, or speculative verification.
  - Millisecond `save_session(dir)` & `GeoKVL4HFCache.load_session(dir)` cold resume
    via `manifest.json` + `hot_state.safetensors` + zero-copy `.gblk`/`.box` archives.
  - Strict zero-omission memory, Host RAM, NVMe disk, and I/O latency telemetry.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pathlib
import shutil
import tempfile
import threading
import time
import weakref
from dataclasses import asdict
from typing import Any, Dict, Iterator, List, Optional, Tuple

import psutil
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..cache import parse_attention_mask_bounds
from ..config import GeoKVConfig
from ..hf_cache import (
    _prefill_sdpa_memory_safe,
    get_layer_sliding_window,
    resolve_decode_mask_bounds,
)
from ..kernels.decode_fused import DeviceScratchPool
from .box_index import BoxWireSpec, _StreamScanPool, preload_box_stores_to_gpu
from .config import GeoKVL4Config
from .nvme_io import NVMeBlockArchive
from .tier_cache import GeoKVL4LayerCache, _ColdWireStagingPool
from .wire import WireBlockSpec

_L4_TLS = threading.local()


def _get_active_l4_cache() -> Optional["GeoKVL4HFCache"]:
    return getattr(_L4_TLS, "cache", None)


def _set_active_l4_cache(cache: Optional["GeoKVL4HFCache"]) -> None:
    _L4_TLS.cache = cache


class GeoKVL4HFCache(Cache):
    """Drop-in HuggingFace `Cache` backed by `GeoKVL4LayerCache` + single-FD NVMe archives."""

    def __init__(
        self,
        l4_config: Optional[GeoKVL4Config] = None,
        num_layers: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.layers: List[Any] = []
        self.l4_config: GeoKVL4Config = GeoKVL4Config() if l4_config is None else l4_config
        self.geokv_config: GeoKVConfig = self.l4_config.geokv
        self.num_layers = num_layers
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.layer_caches: Dict[int, GeoKVL4LayerCache] = {}
        self._seen_tokens: int = 0
        self.decode_kernel_calls: int = 0
        self.prefill_calls: int = 0

        self._step_pad_lens: Optional[torch.Tensor] = None
        self._step_valid_lens: Optional[torch.Tensor] = None
        self._step_mask_parsed: bool = False
        self._step_mask_cache: Dict[
            Tuple[int, int], Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = {}
        # Track per-layer multi-token follow-up prefill on Tier-2 sessions & transient EAGP scores
        self._tier2_followup_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._eagp_scores: Optional[torch.Tensor] = None
        self._eagp_has_signal: bool = False

        # Lazily initialized single-FD NVMe archives (ZERO files created in Tier 1!)
        # Separate immutable source snapshot metadata from writable scratch storage so
        # `reset()` NEVER reopens any loaded or saved snapshot directory with `w+b`.
        self._temp_dir: Optional[pathlib.Path] = None
        self._storage_dir: Optional[pathlib.Path] = (
            pathlib.Path(self.l4_config.storage_dir) if self.l4_config.storage_dir else None
        )
        self._source_session_dir: Optional[pathlib.Path] = None
        self._source_read_only: bool = False
        self._protected_snapshot_dirs: set[pathlib.Path] = set()
        self._gblk_archive: Optional[NVMeBlockArchive] = None
        self._box_archive: Optional[NVMeBlockArchive] = None
        self._archive_lock = threading.Lock()
        self._head_dim: Optional[int] = None
        self._batch_size: Optional[int] = None
        self._num_kv_heads: Optional[int] = None
        self._loaded_read_only: bool = False
        self._load_io_stats: Optional[Dict[str, Any]] = None
        self._index_demoted: bool = False
        self._closed: bool = False

    def _ensure_archives(self) -> Tuple[NVMeBlockArchive, NVMeBlockArchive]:
        if self._gblk_archive is not None and self._box_archive is not None:
            return self._gblk_archive, self._box_archive
        with self._archive_lock:
            if self._gblk_archive is not None and self._box_archive is not None:
                return self._gblk_archive, self._box_archive
            assert self._head_dim is not None
            # Defense in depth: never open any loaded/saved snapshot directory with `w+b`!
            if (
                self._storage_dir is not None
                and self._storage_dir.resolve() in self._protected_snapshot_dirs
            ):
                self._storage_dir = None
            if self._storage_dir is None:
                self._temp_dir = pathlib.Path(tempfile.mkdtemp(prefix="geokv_l4_"))
                self._storage_dir = self._temp_dir
            else:
                self._storage_dir.mkdir(parents=True, exist_ok=True)
            w_spec = WireBlockSpec.for_codec(self.geokv_config.codec, self._head_dim, self.l4_config.block_size)
            b_spec = BoxWireSpec.for_mode(self.l4_config.index_mode, self._head_dim, self.l4_config.block_size)
            self._gblk_archive = NVMeBlockArchive(
                self._storage_dir / "blocks.gblk",
                block_bytes=w_spec.total_bytes,
                mode="w+b",
                direct_io=self.l4_config.direct_io,
                max_workers=self.l4_config.io_workers,
                write_coalesce=True,
            )
            self._box_archive = NVMeBlockArchive(
                self._storage_dir / "index.box",
                block_bytes=b_spec.total_bytes,
                mode="w+b",
                direct_io=self.l4_config.direct_io,
                max_workers=self.l4_config.io_workers,
                write_coalesce=True,
            )
            return self._gblk_archive, self._box_archive

    def _maybe_auto_demote_index_residency(self) -> None:
        """If `index_residency == 'auto'` and total GPU box index exceeds `max_index_gpu_mb`,
        demote all layers cleanly to O(1) `nvme_stream` mode."""
        if self.l4_config.index_residency != "auto":
            return
        max_bytes = int(self.l4_config.max_index_gpu_mb * 1024 * 1024)
        if not self._index_demoted:
            tot_box = sum(
                lc.box_store.allocated_gpu_bytes()
                for lc in self.layer_caches.values()
                if lc.box_store is not None
            )
            if tot_box > max_bytes:
                self._index_demoted = True
        if self._index_demoted:
            for lc in self.layer_caches.values():
                if lc.box_store is not None and lc.box_store.residency == "gpu":
                    lc.box_store.drop_gpu_resident_copy()

    def get_or_create_layer(
        self,
        layer_idx: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
    ) -> GeoKVL4LayerCache:
        lc = self.layer_caches.get(layer_idx)
        if lc is None:
            self._batch_size = batch_size
            self._num_kv_heads = num_kv_heads
            self._head_dim = head_dim
            self.device = device
            cache_ref = weakref.ref(self)

            def _weak_ensure_archives() -> Tuple[NVMeBlockArchive, NVMeBlockArchive]:
                c_obj = cache_ref()
                if c_obj is None:
                    raise RuntimeError("Parent GeoKVL4HFCache was garbage-collected")
                return c_obj._ensure_archives()

            lc = GeoKVL4LayerCache(
                layer_idx=layer_idx,
                batch_size=batch_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                l4_config=self.l4_config,
                device=device,
                gblk_archive=self._gblk_archive,
                box_archive=self._box_archive,
                archive_factory=_weak_ensure_archives,
            )
            self.layer_caches[layer_idx] = lc
        return lc

    # ------------------------------------------------------------------
    # HuggingFace `Cache` Contract (transformers 4.48 - 5.27+)
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        if self.num_layers is not None:
            return self.num_layers
        return len(self.layer_caches)

    @property
    def is_initialized(self) -> bool:
        return len(self.layer_caches) > 0

    @property
    def has_previous_state(self) -> bool:
        return self.get_seq_length(0) > 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_croppable(self) -> bool:
        return False

    @property
    def batch_size(self) -> int:
        if not self.layer_caches:
            return -1
        return next(iter(self.layer_caches.values())).batch_size

    @property
    def is_linear(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_dummy(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_sliding(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    def get_seq_length(self, layer_idx: int = 0) -> int:
        lc = self.layer_caches.get(layer_idx)
        if lc is None:
            return 0
        return lc.get_seq_length()

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> Tuple[int, int]:
        if isinstance(query_length, torch.Tensor):
            q_len = int(query_length.shape[0])
        else:
            q_len = int(query_length)
        kv_len = self.get_seq_length(layer_idx) + q_len
        return kv_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h_kv, t, d = key_states.shape
        lc = self.get_or_create_layer(layer_idx, b, h_kv, d, key_states.device)
        prev_len = lc.get_seq_length()

        if t == 1:
            # Autoregressive decode: append cleanly, zero full-sequence BF16 materialization!
            prev_tier = lc.tier
            prev_spilled = lc.telemetry.spilled_blocks
            lc.append(key_states, value_states)
            if (lc.tier == 2 and prev_tier == 1) or (lc.telemetry.spilled_blocks != prev_spilled):
                self._maybe_auto_demote_index_residency()
            if layer_idx == 0:
                self._seen_tokens = lc.get_seq_length()
            self._tier2_followup_kv.pop(layer_idx, None)
            return key_states, value_states

        if prev_len == 0:
            # Initial prefill: exact BF16 SDPA directly on incoming tensors!
            pad_for_append = self._step_pad_lens if self._step_pad_lens is not None else None
            lc.append(key_states, value_states, pad_lens=pad_for_append)
            self._maybe_auto_demote_index_residency()
            if layer_idx == 0:
                self._seen_tokens = lc.get_seq_length()
            self._tier2_followup_kv.pop(layer_idx, None)
            return key_states, value_states

        # Subsequent multi-token chunk (`prev_len > 0` and `t > 1`):
        if lc.tier == 1:
            assert lc._v1 is not None
            if not lc.would_promote_to_tier2(t):
                # Still strictly Tier 1 -> exact GeoKV v1 chunked-prefill semantics!
                # Preserve exact unquantized [sinks | local | incoming] K/V before committing
                # a first-flush transform fit so suffix tokens cannot leak into earlier logits.
                was_unquant = lc._v1.quant_len == 0
                k_exact: Optional[torch.Tensor] = None
                v_exact: Optional[torch.Tensor] = None
                if was_unquant:
                    k_exact, v_exact = lc._v1.exact_unquant_kv_with_incoming(key_states, value_states)
                lc.append(key_states, value_states)
                if layer_idx == 0:
                    self._seen_tokens = lc.get_seq_length()
                self._tier2_followup_kv.pop(layer_idx, None)
                if was_unquant:
                    assert k_exact is not None and v_exact is not None
                    return k_exact, v_exact
                return lc._v1.dequantize_all_bf16()
            # Chunk crosses Tier-1 -> Tier-2 boundary: promote ONLY pre-existing tokens now,
            # and defer the new chunk to Tier-2 multi-query follow-up attention (ZERO double-append!).
            lc.promote_to_tier2()
            self._maybe_auto_demote_index_residency()
            self._tier2_followup_kv[layer_idx] = (key_states, value_states)
            return key_states, value_states

        # Already Tier 2 + multi-token follow-up prompt (e.g., question after cold resume!):
        # Defer append until AFTER attention computes against pre-existing Tier-2 state + new chunk!
        self._tier2_followup_kv[layer_idx] = (key_states, value_states)
        return key_states, value_states

    def mark_new_turn(self) -> None:
        for lc in self.layer_caches.values():
            lc.mark_new_turn()

    def assert_all_disjoint_invariants(self) -> None:
        for lc in self.layer_caches.values():
            lc.assert_disjoint_invariants()

    def reset(self) -> None:
        """Reset cache back to an empty, freshly initialized state (reusable without `close()`).

        Releases all layer caches, closes any open NVMe archives, removes any ephemeral temp
        directory, and ALWAYS diverts subsequent spills to fresh lazy temp scratch storage so
        loaded or saved snapshot directories are never truncated or overwritten across repeated
        resets. Read-only source snapshot restrictions are preserved across all resets.
        """
        if self._closed:
            raise RuntimeError("Cannot reset a closed GeoKVL4HFCache.")
        for lc in self.layer_caches.values():
            lc._fast_plan = None
            lc._r_bf16_cache = None
            lc._shifts2 = None
            lc._shifts4 = None
            lc._shifts8 = None
            lc._archive_factory = None
            lc._gblk_archive = None
            lc._box_archive = None
            if lc.box_store is not None:
                lc.box_store._gpu_wire = None
                lc.box_store.nvme_archive = None
        self.layer_caches.clear()
        self._tier2_followup_kv.clear()
        self._eagp_scores = None
        self._eagp_has_signal = False
        if self._gblk_archive is not None:
            self._gblk_archive.close()
            self._gblk_archive = None
        if self._box_archive is not None:
            self._box_archive.close()
            self._box_archive = None
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None
        # Always allocate fresh temp scratch lazily on next spill; never restore a snapshot dir
        # or `l4_config.storage_dir` into writable `_storage_dir` on reset!
        self._storage_dir = None
        self._seen_tokens = 0
        self.decode_kernel_calls = 0
        self.prefill_calls = 0
        self._step_pad_lens = None
        self._step_valid_lens = None
        self._step_mask_parsed = False
        self._step_mask_cache.clear()
        self._head_dim = None
        self._batch_size = None
        self._num_kv_heads = None
        self._load_io_stats = None
        self._index_demoted = False

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("GeoKVL4HFCache does not support in-place crop().")

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        # Validate atomically across all layers before mutating any layer!
        for lc in self.layer_caches.values():
            if lc.tier != 1 or lc._v1 is None:
                raise NotImplementedError(
                    "Batch reorder/selection/repeat in Tier-2 NVMe mode is not supported yet."
                )
        idx = beam_idx.to(dtype=torch.long)
        for lc in self.layer_caches.values():
            lc.reorder_batch(idx)
        if self.layer_caches:
            self._batch_size = next(iter(self.layer_caches.values())).batch_size

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices.to(dtype=torch.long))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if int(repeats) <= 0:
            raise ValueError(f"repeats must be positive, got {repeats}")
        if not self.layer_caches:
            return
        cur_b = self.batch_size
        idx = torch.arange(cur_b, dtype=torch.long).repeat_interleave(int(repeats))
        self.reorder_cache(idx)

    # ------------------------------------------------------------------
    # Persistent Cold-Session Save & Millisecond Resume
    # ------------------------------------------------------------------

    @torch.no_grad()
    def save_session(
        self,
        session_dir: str | os.PathLike[str],
        model_id: str = "",
    ) -> Dict[str, Any]:
        """Persist the entire GeoKV-L4 session for millisecond cold resume without re-prefill.

        Writes:
          - `manifest.json`         (config, sequence lengths, watermarks, NVMe extent maps)
          - `hot_state.safetensors` (O(1) GPU hot ring + BF16 sinks/local + mu_k/mu_v)
          - `blocks.gblk`           (zero-repack GeoKV cold blocks, zero-copy if already in dir!)
          - `index.box`             (exact-UB CR-Box/GeoBox index, zero-copy if already in dir!)
        """
        t0 = time.perf_counter()
        dst = pathlib.Path(session_dir)
        dst_resolved = dst.resolve()
        if (
            self._source_read_only
            and self._source_session_dir is not None
            and dst_resolved == self._source_session_dir
        ):
            raise PermissionError(
                f"Session {dst} was opened read_only=True; save to a different directory to preserve snapshot."
            )
        dst.mkdir(parents=True, exist_ok=True)
        if not self.layer_caches:
            raise RuntimeError("Cannot save an empty GeoKVL4HFCache")

        # Ensure every layer is in Tier-2 representation and archives are flushed
        for l_idx in sorted(self.layer_caches.keys()):
            lc = self.layer_caches[l_idx]
            if lc.tier == 1:
                lc.promote_to_tier2()

        gblk_arc, box_arc = self._ensure_archives()
        gblk_arc.flush()
        box_arc.flush()

        assert self._storage_dir is not None
        same_dir = self._storage_dir.resolve() == dst_resolved

        if same_dir:
            if gblk_arc.has_overlay or box_arc.has_overlay:
                # Atomic commit of CoW overlay into same directory (when read_only=False)
                tmp_gblk = dst / "blocks.gblk.tmp"
                tmp_box = dst / "index.box.tmp"
                gblk_state = gblk_arc.save_consolidated_to(tmp_gblk)
                box_state = box_arc.save_consolidated_to(tmp_box)
                gblk_arc.close()
                box_arc.close()
                os.replace(tmp_gblk, dst / "blocks.gblk")
                os.replace(tmp_box, dst / "index.box")
            else:
                gblk_state = gblk_arc.export_state()
                box_state = box_arc.export_state()
                if not gblk_arc._cow_overlay or not box_arc._cow_overlay:
                    gblk_arc.close()
                    box_arc.close()
            # Always leave live same-dir cache backed by read-only CoW archives so any
            # subsequent post-save generation NEVER mutates the saved snapshot on disk!
            if (
                self._gblk_archive is None
                or self._gblk_archive._file._closed
                or not self._gblk_archive._cow_overlay
            ):
                self._gblk_archive = NVMeBlockArchive(
                    dst / "blocks.gblk",
                    block_bytes=int(gblk_state["block_bytes"]),
                    mode="rb",
                    direct_io=self.l4_config.direct_io,
                    max_workers=self.l4_config.io_workers,
                    extents_state=gblk_state,
                    cow_overlay=True,
                    write_coalesce=True,
                )
                self._box_archive = NVMeBlockArchive(
                    dst / "index.box",
                    block_bytes=int(box_state["block_bytes"]),
                    mode="rb",
                    direct_io=self.l4_config.direct_io,
                    max_workers=self.l4_config.io_workers,
                    extents_state=box_state,
                    cow_overlay=True,
                    write_coalesce=True,
                )
                for lc in self.layer_caches.values():
                    lc._gblk_archive = self._gblk_archive
                    lc._box_archive = self._box_archive
                    if lc.box_store is not None:
                        lc.box_store.nvme_archive = self._box_archive
        else:
            tmp_gblk = dst / "blocks.gblk.tmp"
            tmp_box = dst / "index.box.tmp"
            gblk_state = gblk_arc.save_consolidated_to(tmp_gblk)
            box_state = box_arc.save_consolidated_to(tmp_box)
            os.replace(tmp_gblk, dst / "blocks.gblk")
            os.replace(tmp_box, dst / "index.box")

        self._protected_snapshot_dirs.add(dst_resolved)

        all_tensors: Dict[str, torch.Tensor] = {}
        layer_metas: List[Dict[str, Any]] = []
        for l_idx in sorted(self.layer_caches.keys()):
            lc = self.layer_caches[l_idx]
            t_dict, l_meta = lc.export_session_tensors(prefix=f"L{l_idx}")
            all_tensors.update(t_dict)
            layer_metas.append(l_meta)

        hot_path = dst / "hot_state.safetensors"
        safetensors_save_file(all_tensors, str(hot_path))

        sample = next(iter(self.layer_caches.values()))
        manifest = {
            "format_version": "geokv_l4_v1",
            "model_id": model_id,
            "batch_size": sample.batch_size,
            "num_layers": len(self.layer_caches),
            "num_kv_heads": sample.num_kv_heads,
            "head_dim": sample.head_dim,
            "total_len": sample.get_seq_length(),
            "l4_config": {
                **{k: v for k, v in asdict(self.l4_config).items() if k not in ("geokv", "storage_dir")},
                "geokv": asdict(self.geokv_config),
            },
            "gblk_archive": gblk_state,
            "box_archive": box_state,
            "layers": layer_metas,
        }
        manifest_path = dst / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        gblk_sz = (dst / "blocks.gblk").stat().st_size
        box_sz = (dst / "index.box").stat().st_size
        hot_sz = hot_path.stat().st_size
        man_sz = manifest_path.stat().st_size
        return {
            "session_dir": str(dst),
            "save_time_ms": round(dt_ms, 3),
            "total_len": sample.get_seq_length(),
            "disk_bytes": {
                "blocks_gblk": gblk_sz,
                "index_box": box_sz,
                "hot_state": hot_sz,
                "manifest": man_sz,
                "total": gblk_sz + box_sz + hot_sz + man_sz,
            },
        }

    @classmethod
    @torch.no_grad()
    def load_session(
        cls,
        session_dir: str | os.PathLike[str],
        device: str | torch.device = "cuda",
        index_residency: Optional[str] = None,
        direct_io: Optional[bool] = None,
        io_workers: Optional[int] = None,
        read_only: bool = False,
    ) -> Tuple["GeoKVL4HFCache", Dict[str, Any]]:
        """Millisecond cold session resume without re-prefill!"""
        t0 = time.perf_counter()
        src = pathlib.Path(session_dir)
        manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != "geokv_l4_v1":
            raise ValueError(f"Unsupported session format: {manifest.get('format_version')}")

        l4_d = dict(manifest["l4_config"])
        geokv_cfg = GeoKVConfig(**l4_d.pop("geokv"))
        if index_residency is not None:
            l4_d["index_residency"] = index_residency
        if direct_io is not None:
            l4_d["direct_io"] = direct_io
        if io_workers is not None:
            l4_d["io_workers"] = io_workers
        # Keep `l4_config.storage_dir` strictly separate from the loaded source snapshot path
        # so subsequent `reset()` calls lazily allocate fresh temp scratch storage.
        l4_d["storage_dir"] = None
        l4_cfg = GeoKVL4Config(geokv=geokv_cfg, **l4_d)

        dev = torch.device(device)
        cache = cls(l4_config=l4_cfg, num_layers=int(manifest["num_layers"]), device=dev)
        cache._batch_size = int(manifest["batch_size"])
        cache._num_kv_heads = int(manifest["num_kv_heads"])
        cache._head_dim = int(manifest["head_dim"])
        src_resolved = src.resolve()
        cache._source_session_dir = src_resolved
        cache._source_read_only = bool(read_only)
        cache._loaded_read_only = bool(read_only)
        cache._protected_snapshot_dirs.add(src_resolved)
        cache._storage_dir = src

        # Always open loaded snapshot archives with Copy-on-Write (`cow_overlay=True`):
        #   - Base files stay strictly read-only on disk (zero PermissionError on follow-up spills,
        #     AND zero silent desync/corruption of saved snapshots when read_only=False!).
        #   - Any follow-up generation spills write cleanly to a lazy ephemeral temp NVMe overlay!
        gblk_state = manifest["gblk_archive"]
        box_state = manifest["box_archive"]
        cache._gblk_archive = NVMeBlockArchive(
            src / "blocks.gblk",
            block_bytes=int(gblk_state["block_bytes"]),
            mode="rb",
            direct_io=l4_cfg.direct_io,
            max_workers=l4_cfg.io_workers,
            extents_state=gblk_state,
            cow_overlay=True,
            write_coalesce=True,
        )
        cache._box_archive = NVMeBlockArchive(
            src / "index.box",
            block_bytes=int(box_state["block_bytes"]),
            mode="rb",
            direct_io=l4_cfg.direct_io,
            max_workers=l4_cfg.io_workers,
            extents_state=box_state,
            cow_overlay=True,
            write_coalesce=True,
        )

        # Load O(1) hot_state directly to target device
        dev_str = str(dev)
        tensors = safetensors_load_file(str(src / "hot_state.safetensors"), device=dev_str)

        # Decide whether to preload box index to GPU based on residency & max_index_gpu_mb
        box_file_mb = (src / "index.box").stat().st_size / (1024 * 1024)
        preload_box = (
            l4_cfg.index_residency == "gpu"
            or (l4_cfg.index_residency == "auto" and box_file_mb <= l4_cfg.max_index_gpu_mb)
        )

        box_stores = []
        for l_meta in manifest["layers"]:
            l_idx = int(l_meta["layer_idx"])
            lc = GeoKVL4LayerCache.from_session_state(
                meta=l_meta,
                tensors=tensors,
                prefix=f"L{l_idx}",
                batch_size=cache._batch_size,
                num_kv_heads=cache._num_kv_heads,
                head_dim=cache._head_dim,
                l4_config=l4_cfg,
                device=dev,
                gblk_archive=cache._gblk_archive,
                box_archive=cache._box_archive,
                preload_box_to_gpu=False,
            )
            cache.layer_caches[l_idx] = lc
            if lc.box_store is not None:
                box_stores.append(lc.box_store)

        if preload_box and l4_cfg.index_residency != "nvme_stream":
            preload_box_stores_to_gpu(box_stores, cache._box_archive, wave_layers=4)

        cache._seen_tokens = int(manifest["total_len"])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        load_ms = (time.perf_counter() - t0) * 1000.0
        # Capture session-open I/O separately from query-time decode I/O and reset archive
        # read counters so subsequent per-query telemetry measures strictly query reads.
        open_gblk_io = cache._gblk_archive.stats.to_dict()
        open_box_io = cache._box_archive.stats.to_dict()
        cache._load_io_stats = {
            "gblk_logical_bytes_read": int(cache._gblk_archive.stats.logical_bytes_read),
            "gblk_physical_bytes_read": int(cache._gblk_archive.stats.physical_bytes_read),
            "box_logical_bytes_read": int(cache._box_archive.stats.logical_bytes_read),
            "box_physical_bytes_read": int(cache._box_archive.stats.physical_bytes_read),
            "total_logical_bytes_read": int(
                cache._gblk_archive.stats.logical_bytes_read + cache._box_archive.stats.logical_bytes_read
            ),
            "total_physical_bytes_read": int(
                cache._gblk_archive.stats.physical_bytes_read + cache._box_archive.stats.physical_bytes_read
            ),
            "gblk_archive_io": open_gblk_io,
            "box_archive_io": open_box_io,
        }
        cache._gblk_archive.reset_read_counters()
        cache._box_archive.reset_read_counters()
        return cache, {
            "session_dir": str(src),
            "load_time_ms": round(load_ms, 3),
            "total_len": cache._seen_tokens,
            "preload_box_to_gpu": preload_box,
            "index_residency_effective": "gpu" if preload_box else "nvme_stream",
            "io_backend": cache._gblk_archive.stats.backend,
            "direct_io_active": cache._gblk_archive.stats.direct_io_active,
            "session_open_io": cache._load_io_stats,
        }

    # ------------------------------------------------------------------
    # Honest Zero-Omission Telemetry & Resource Cleanup
    # ------------------------------------------------------------------

    def reset_decode_telemetry(self) -> None:
        self.decode_kernel_calls = 0
        for lc in self.layer_caches.values():
            lc.telemetry.reset_decode_counters()
        if self._gblk_archive is not None:
            self._gblk_archive.reset_read_counters()
        if self._box_archive is not None:
            self._box_archive.reset_read_counters()

    def measure_full_telemetry(self) -> Dict[str, Any]:
        """Honest zero-omission accounting of GPU VRAM, Host RAM, OS RSS, NVMe disk, and I/O."""
        if not self.layer_caches:
            return {"empty": True}
        sample = next(iter(self.layer_caches.values()))
        n_layers = len(self.layer_caches)
        seq_len = sample.get_seq_length()
        bf16_bytes = 2 * sample.batch_size * n_layers * sample.num_kv_heads * seq_len * sample.head_dim * 2

        gpu_pool = gpu_unq = gpu_pre = gpu_box = gpu_misc = gpu_tot = 0
        host_pin = 0
        dec_calls = t1_calls = t2_calls = scan_calls = io_calls = skips = 0
        scan_s = nvme_s = h2d_s = 0.0
        h2d_b = log_b = phys_b = spilled_blks = 0

        for lc in self.layer_caches.values():
            g = lc.measure_gpu_bytes()
            gpu_pool += g.get("pool_kv_bytes", 0)
            gpu_unq += g.get("unquant_bytes", 0)
            gpu_pre += g.get("precond_bytes", 0)
            gpu_box += g.get("box_gpu_bytes", 0)
            gpu_misc += g.get("misc_gpu_bytes", 0)
            gpu_tot += g.get("total_gpu_bytes", 0)
            host_pin += lc.measure_host_bytes()
            t = lc.telemetry
            dec_calls += t.decode_calls
            t1_calls += t.tier1_decode_calls
            t2_calls += t.tier2_decode_calls
            scan_calls += t.scan_calls
            scan_s += t.scan_time_s
            io_calls += t.refresh_io_calls
            skips += t.adaptive_skips
            nvme_s += t.nvme_read_time_s
            h2d_s += t.h2d_copy_time_s
            h2d_b += t.h2d_bytes
            log_b += t.logical_nvme_bytes_read
            phys_b += t.physical_nvme_bytes_read
            spilled_blks += t.spilled_blocks

        stream_pool = _StreamScanPool.get(sample.device)
        cold_pool = _ColdWireStagingPool.get(sample.device)
        shared_gpu = (
            sample.assets.runtime_asset_bytes(self.geokv_config.codec)
            + DeviceScratchPool.get(sample.device).allocated_bytes()
            + stream_pool.allocated_gpu_bytes()
            + cold_pool.allocated_gpu_bytes()
        )
        gpu_tot_with_shared = gpu_tot + shared_gpu
        staged_host = (
            (self._gblk_archive.staged_host_bytes if self._gblk_archive is not None else 0)
            + (self._box_archive.staged_host_bytes if self._box_archive is not None else 0)
        )
        host_pin += stream_pool.allocated_host_bytes() + cold_pool.allocated_host_bytes() + staged_host

        gblk_disk = self._gblk_archive.physical_file_bytes if self._gblk_archive is not None else 0
        box_disk = self._box_archive.physical_file_bytes if self._box_archive is not None else 0
        disk_tot = gblk_disk + box_disk

        rss_bytes = int(psutil.Process(os.getpid()).memory_info().rss)
        l0 = self.layer_caches.get(0, sample)

        # Combine BOTH `blocks.gblk` AND `index.box` query-time read deltas honestly!
        gblk_log_b = (
            int(self._gblk_archive.stats.logical_bytes_read)
            if self._gblk_archive is not None
            else log_b
        )
        gblk_phys_b = (
            int(self._gblk_archive.stats.physical_bytes_read)
            if self._gblk_archive is not None
            else phys_b
        )
        box_log_b = (
            int(self._box_archive.stats.logical_bytes_read)
            if self._box_archive is not None
            else 0
        )
        box_phys_b = (
            int(self._box_archive.stats.physical_bytes_read)
            if self._box_archive is not None
            else 0
        )
        total_log_b = gblk_log_b + box_log_b
        total_phys_b = gblk_phys_b + box_phys_b

        return {
            "tier": l0.tier,
            "batch_size": sample.batch_size,
            "num_layers": n_layers,
            "num_kv_heads": sample.num_kv_heads,
            "head_dim": sample.head_dim,
            "seq_len": seq_len,
            "codec": self.geokv_config.codec,
            "index_mode": self.l4_config.index_mode,
            "index_residency_effective": (
                "tier1_none" if l0.box_store is None else l0.box_store.residency
            ),
            "spill_watermarks_layer0": l0.spill_watermarks,
            "cold_blocks_layer0": list(l0.cold_blocks) if l0.tier == 2 else [0] * sample.batch_size,
            "gpu_bytes": {
                "pool_kv": gpu_pool,
                "unquant": gpu_unq,
                "precond": gpu_pre,
                "box_index": gpu_box,
                "misc": gpu_misc,
                "shared_assets_and_scratch": shared_gpu,
                "total": gpu_tot_with_shared,
                "total_mib": round(gpu_tot_with_shared / (1024 * 1024), 3),
                "compression_vs_bf16": round(bf16_bytes / max(gpu_tot_with_shared, 1), 3),
            },
            "host_bytes": {
                "pinned_scratch": host_pin,
                "pinned_mib": round(host_pin / (1024 * 1024), 3),
                "process_rss_mib": round(rss_bytes / (1024 * 1024), 2),
            },
            "nvme_bytes": {
                "blocks_gblk": gblk_disk,
                "index_box": box_disk,
                "total": disk_tot,
                "total_mib": round(disk_tot / (1024 * 1024), 3),
                "compression_vs_bf16": round(bf16_bytes / max(disk_tot, 1), 3) if disk_tot > 0 else None,
                "io_backend": None if self._gblk_archive is None else self._gblk_archive.stats.backend,
                "direct_io_active": False if self._gblk_archive is None else self._gblk_archive.stats.direct_io_active,
            },
            "bf16_equivalent_mib": round(bf16_bytes / (1024 * 1024), 3),
            "session_open_io": self._load_io_stats,
            "decode_telemetry": {
                "decode_calls": dec_calls,
                "tier1_calls": t1_calls,
                "tier2_calls": t2_calls,
                "scan_calls": scan_calls,
                "scan_time_ms": round(scan_s * 1000.0, 3),
                "refresh_io_calls": io_calls,
                "adaptive_skips": skips,
                "nvme_read_time_ms": round(nvme_s * 1000.0, 3),
                "h2d_copy_time_ms": round(h2d_s * 1000.0, 3),
                "h2d_bytes": h2d_b,
                "gblk_logical_nvme_bytes_read": gblk_log_b,
                "gblk_physical_nvme_bytes_read": gblk_phys_b,
                "box_logical_nvme_bytes_read": box_log_b,
                "box_physical_nvme_bytes_read": box_phys_b,
                "logical_nvme_bytes_read": total_log_b,
                "physical_nvme_bytes_read": total_phys_b,
                "gblk_archive_io": None if self._gblk_archive is None else self._gblk_archive.stats.to_dict(),
                "box_archive_io": None if self._box_archive is None else self._box_archive.stats.to_dict(),
            },
        }

    def close(self, cleanup_temp: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        for lc in self.layer_caches.values():
            lc._fast_plan = None
            lc._r_bf16_cache = None
            lc._shifts2 = None
            lc._shifts4 = None
            lc._shifts8 = None
            lc._archive_factory = None
            lc._gblk_archive = None
            lc._box_archive = None
            if lc.box_store is not None:
                lc.box_store._gpu_wire = None
                lc.box_store.nvme_archive = None
        self.layer_caches.clear()
        self._tier2_followup_kv.clear()
        self._eagp_scores = None
        self._eagp_has_signal = False
        if self._gblk_archive is not None:
            self._gblk_archive.close()
            self._gblk_archive = None
        if self._box_archive is not None:
            self._box_archive.close()
            self._box_archive = None
        if cleanup_temp and self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def __enter__(self) -> "GeoKVL4HFCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Registered HuggingFace Attention Implementation for GeoKV-L4
# ---------------------------------------------------------------------------

def geokv_l4_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,            # [B, H_q, Q_len, D]
    key: torch.Tensor,              # [B, H_kv, K_len, D]
    value: torch.Tensor,            # [B, H_kv, K_len, D]
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """Registered HF attention implementation for GeoKV-L4.

    - Tier 1: exact GeoKV v1 dense behavior (`q_len > 1` causal BF16 SDPA, `q_len == 1` fused
      Triton decode).
    - Tier 2 (`q_len == 1`): CR-Box scan + Direct-I/O NVMe delta fetch + Paged GeoKV Stage-1.
    - Tier 2 multi-token follow-up (`q_len > 1` on a spilled/resumed session): **explicitly
      approximate QA retrieval mode** — selects one shared cold-block pool across the entire
      follow-up chunk (including later query tokens and cross-layer EAGP hints) to avoid
      per-token NVMe refresh storms. Do NOT use Tier-2 multi-token follow-up states for
      prefix reuse, exact prompt scoring, or speculative verification.
    """
    scale = (1.0 / math.sqrt(float(query.shape[-1]))) if scaling is None else float(scaling)
    sw = get_layer_sliding_window(module, kwargs_sliding_window=kwargs.get("sliding_window"))
    cache = _get_active_l4_cache()

    if cache is not None:
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is not None and layer_idx in cache.layer_caches:
            lc = cache.layer_caches[layer_idx]
            q_len = int(query.shape[2])

            if q_len == 1:
                # Decode path: Tier-1 pure GeoKV v1 OR Tier-2 CR-Box + NVMe + Paged Stage-1!
                pad_l, val_l = resolve_decode_mask_bounds(
                    cache=cache,
                    attention_mask=attention_mask,
                    total_len=lc.get_seq_length(),
                    sliding_window=sw,
                    batch_size=int(query.shape[0]),
                    device=query.device,
                )
                out = lc.decode_attention(
                    query,
                    sm_scale=scale,
                    pad_lens=pad_l,
                    valid_lens=val_l,
                )
                cache.decode_kernel_calls += 1
                return out.transpose(1, 2).contiguous(), None

            # Multi-token follow-up prompt on an existing Tier-2 session (e.g. cold resume + question
            # OR chunked prefill crossing Tier-1 -> Tier-2 boundary!)
            followup = cache._tier2_followup_kv.pop(layer_idx, None)
            if followup is not None and lc.tier == 2:
                k_new, v_new = followup
                b = int(query.shape[0])
                step_pad = cache._step_pad_lens if cache._step_mask_parsed else None
                step_val_full = cache._step_valid_lens if cache._step_mask_parsed else None
                prev_spilled = lc.telemetry.spilled_blocks

                n_layers = int(cache.num_layers or len(cache.layer_caches) or 1)
                use_eagp = n_layers >= 4 and lc.box_store is not None and lc.box_store.max_blocks > 0
                eagp_start = max(1, n_layers // 7)
                eagp_seeds: Optional[List[List[int]]] = None
                if (
                    use_eagp
                    and cache._eagp_has_signal
                    and layer_idx > eagp_start
                    and cache._eagp_scores is not None
                    and cache._eagp_scores.shape[0] == b
                ):
                    n_blk_e = int(cache._eagp_scores.shape[1])
                    ev_t, ei_t = cache._eagp_scores.topk(min(n_blk_e, 16), dim=-1)
                    # Single combined D2H transfer (eliminates extra .max().item() sync!)
                    ev_np = ev_t.cpu().numpy()
                    ec_np = ei_t.to(torch.int32).cpu().numpy()
                    eagp_seeds = []
                    any_pos = False
                    for bi in range(b):
                        pks: List[int] = []
                        if ev_np.shape[1] > 0 and float(ev_np[bi, 0]) > 0.0:
                            any_pos = True
                            for ci_j, cand in enumerate(ec_np[bi]):
                                if float(ev_np[bi, ci_j]) <= 0.0:
                                    break
                                ci = int(cand)
                                if all(abs(ci - p) > 2 for p in pks):
                                    pks.append(ci)
                                    break
                        eagp_seeds.append(pks)
                    if not any_pos:
                        eagp_seeds = None

                # ONE single multi-query CR-Box scan + ONE coalesced NVMe fetch per layer!
                lc.refresh_cold_pool_multiquery(query, scale, eagp_seeds=eagp_seeds)

                active_blk_counts = [
                    lc.ring_count[row // lc.num_kv_heads] + lc._cold_active_counts[row]
                    for row in range(lc.bh)
                ]
                unmasked_uniform = (
                    step_pad is None
                    and step_val_full is None
                    and sw is None
                    and len(set(active_blk_counts)) == 1
                )

                if unmasked_uniform:
                    # Fast batched active-pool BF16 SDPA (10x faster TTFT, zero refresh storm!)
                    k_act, v_act, _ = lc.dequantize_active_pool_bf16()
                    parts_k: List[torch.Tensor] = []
                    parts_v: List[torch.Tensor] = []
                    if lc.sink_len > 0 and lc.unquant_k is not None and lc.unquant_v is not None:
                        parts_k.append(lc.unquant_k[:, :, : lc.sink_len, :])
                        parts_v.append(lc.unquant_v[:, :, : lc.sink_len, :])
                    if k_act.shape[2] > 0:
                        parts_k.append(k_act)
                        parts_v.append(v_act)
                    if lc.local_len > 0 and lc.unquant_k is not None and lc.unquant_v is not None:
                        parts_k.append(lc.unquant_k[:, :, lc.sink_cap : lc.sink_cap + lc.local_len, :])
                        parts_v.append(lc.unquant_v[:, :, lc.sink_cap : lc.sink_cap + lc.local_len, :])
                    parts_k.append(k_new)
                    parts_v.append(v_new)
                    k_cat = torch.cat(parts_k, dim=2)
                    v_cat = torch.cat(parts_v, dim=2)
                    out_cat = _prefill_sdpa_memory_safe(
                        query, k_cat, v_cat, attention_mask=None, scaling=scale, is_causal=True
                    )
                    if use_eagp and eagp_start <= layer_idx < (n_layers - 1) and lc.box_store is not None:
                        max_b_e = lc.box_store.max_blocks
                        if (
                            cache._eagp_scores is None
                            or cache._eagp_scores.shape != (b, max_b_e)
                            or cache._eagp_scores.device != query.device
                        ):
                            cache._eagp_scores = torch.zeros((b, max_b_e), device=query.device, dtype=torch.float32)
                        lc.update_eagp_scores(
                            query,
                            k_cat[:, :, :-q_len, :],
                            scale,
                            cache._eagp_scores,
                            last_q_tokens=16,
                            prob_threshold=0.20,
                            decay=0.85,
                        )
                        cache._eagp_has_signal = True
                    lc.append(k_new, v_new)
                    lc._needs_refresh = False
                    lc._steps_since_refresh = 1
                    lc._post_turn_probes = 0
                else:
                    # Masked / left-padded asymmetric B > 1 fallback: Paged Stage-1 HAS_MASK=True
                    # with ZERO redundant mid-prompt NVMe refreshes!
                    out_steps = []
                    for qi in range(q_len):
                        lc.append(k_new[:, :, qi : qi + 1, :], v_new[:, :, qi : qi + 1, :])
                        lc._needs_refresh = False
                        lc._steps_since_refresh = 1
                        lc._post_turn_probes = 0
                        cur_len = lc.get_seq_length()
                        val_i = torch.clamp(step_val_full, max=cur_len) if step_val_full is not None else None
                        pad_i = step_pad
                        if sw is not None and sw > 0 and cur_len > sw:
                            win_start = cur_len - int(sw)
                            win_pad = torch.full((b,), win_start, device=query.device, dtype=torch.int32)
                            pad_i = win_pad if pad_i is None else torch.maximum(pad_i.to(query.device, torch.int32), win_pad)
                        out_i = lc.decode_attention(
                            query[:, :, qi : qi + 1, :],
                            sm_scale=scale,
                            pad_lens=pad_i,
                            valid_lens=val_i,
                        )
                        out_steps.append(out_i)
                    out_cat = torch.cat(out_steps, dim=2)  # [B, H_q, q_len, D]

                if lc.telemetry.spilled_blocks != prev_spilled:
                    cache._maybe_auto_demote_index_residency()
                if layer_idx == 0:
                    cache._seen_tokens = lc.get_seq_length()
                cache.prefill_calls += 1
                return out_cat.transpose(1, 2).contiguous(), None

            cache.prefill_calls += 1

    causal_flag = (query.shape[2] > 1) if is_causal is None else bool(is_causal)
    attn_out = _prefill_sdpa_memory_safe(
        query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag,
        sliding_window=sw,
    )
    return attn_out.transpose(1, 2).contiguous(), None


def register_geokv_l4_attention() -> None:
    ALL_ATTENTION_FUNCTIONS["geokv_l4"] = geokv_l4_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "geokv_l4" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["geokv_l4"] = sdpa_mask_fn
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "geokv_l4" not in gm:
                gm["geokv_l4"] = sdpa_mask_fn
    except ImportError:
        pass


def patch_model_with_geokv_l4(model: torch.nn.Module) -> Any:
    """Enable GeoKV-L4 tiered CUDA+NVMe attention on a HuggingFace CausalLM model."""
    register_geokv_l4_attention()
    orig_impl = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "geokv_l4"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "geokv_l4"

    def _pre_hook(mod: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        c = kwargs.get("past_key_values", None)
        if c is None:
            c = kwargs.get("cache", None)
        if not isinstance(c, GeoKVL4HFCache):
            found = None
            for a in args:
                if isinstance(a, GeoKVL4HFCache):
                    found = a
                    break
            c = found
        _set_active_l4_cache(c)
        if isinstance(c, GeoKVL4HFCache):
            c._step_mask_cache.clear()
            # Validate & parse model-level attention_mask BEFORE layer 0 mutates cache state!
            am = kwargs.get("attention_mask", None)
            if am is None and len(args) >= 2 and isinstance(args[1], (torch.Tensor, dict)):
                am = args[1]
            if am is None:
                c._step_pad_lens = None
                c._step_valid_lens = None
                c._step_mask_parsed = False
            elif isinstance(am, dict):
                for v_m in am.values():
                    if isinstance(v_m, torch.Tensor) and v_m.shape[-1] > 0:
                        parse_attention_mask_bounds(v_m, int(v_m.shape[-1]))
                c._step_pad_lens = None
                c._step_valid_lens = None
                c._step_mask_parsed = False
            elif isinstance(am, torch.Tensor):
                if am.shape[-1] > 0:
                    pad_l, val_l = parse_attention_mask_bounds(am, int(am.shape[-1]))
                else:
                    pad_l, val_l = None, None
                c._step_pad_lens = pad_l
                c._step_valid_lens = val_l
                c._step_mask_parsed = True
            else:
                raise ValueError(f"Unsupported attention_mask type: {type(am).__name__}")

    def _post_hook(mod: torch.nn.Module, args: tuple, output: Any) -> None:
        c = _get_active_l4_cache()
        if isinstance(c, GeoKVL4HFCache):
            c._step_pad_lens = None
            c._step_valid_lens = None
            c._step_mask_parsed = False
            c._step_mask_cache.clear()
            c._eagp_scores = None
            c._eagp_has_signal = False
        _set_active_l4_cache(None)

    h_pre = base.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = base.register_forward_hook(_post_hook)
    return (orig_impl, h_pre, h_post)


def unpatch_model_from_geokv_l4(model: torch.nn.Module, handle: Any) -> None:
    orig_impl, h_pre, h_post = handle
    h_pre.remove()
    h_post.remove()
    _set_active_l4_cache(None)
    model.config._attn_implementation = orig_impl
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = orig_impl


@contextlib.contextmanager
def geokv_l4_patched(model: torch.nn.Module) -> Iterator[None]:
    handle = patch_model_with_geokv_l4(model)
    try:
        yield
    finally:
        unpatch_model_from_geokv_l4(model, handle)
