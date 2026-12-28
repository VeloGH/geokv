"""Item #7 Benchmark: Continuation-Chunk Profiling & Dense Layerwise Prefill Crossover.

Compares on identical real WikiText-2 prompts (`B=1 x 32K` and `B=4 x 8K`) at
32, 128, 256, and 512 generated tokens:
  1. `bf16_dynamic_cudnn`       : stock HuggingFace BF16 `DynamicCache` with forced native
                                  cuDNN/Memory-Efficient GQA SDPA (avoids Windows MATH 4.3 GiB
                                  score-matrix WDDM paging while keeping stock `DynamicCache`!)
  2. `bf16_prealloc_cudnn`      : preallocated BF16 KV cache + forced native cuDNN GQA
                                  (eliminates BOTH torch.cat copies AND MATH fallback!)
  3. `geokv_chunked`            : existing GeoKVHFCache chunked prefill + fused Triton decode
                                  (profiles dequantize_all_bf16 calls, bytes, and time)
  4. `geokv_layerwise_gpu`      : single-pass dense layerwise prefill (GPU-staged H + native GQA
                                  Flash/cuDNN prefill + pack once) + fused Triton decode
  5. `geokv_layerwise_cpuh`     : diagnostic CPU-staged H variant to isolate host transfer cost

Records: TTFT, median & p95 inter-token latency (including flushes), cumulative wall time at
32/128/256/512 generated tokens, first measured winning output length, peak VRAM, true KV bytes,
and paired quality (top-1 agreement & mean KL vs BF16 on 64 real WikiText-2 tokens).

Usage:
    python benchmarks/bench_prefill_crossover.py --model Qwen/Qwen2.5-3B-Instruct \
        --offline --out benchmarks/results/prefill_crossover_qwen25_3b_rtx3060.json
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import triton
from datasets import load_dataset
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, _prefill_sdpa_memory_safe, geokv_patched
from geokv.layerwise_prefill import prefill_layerwise_dense


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


class PreallocBF16Cache(Cache):
    """Preallocated fixed-capacity BF16 KV cache (zero torch.cat copies, fixed-shape cuDNN decode)."""

    def __init__(self, num_layers: int, max_len: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.layers: List[Any] = []
        self.num_layers = num_layers
        self.max_len = max_len
        self.k_bufs: Dict[int, torch.Tensor] = {}
        self.v_bufs: Dict[int, torch.Tensor] = {}
        self.cur_len: Dict[int, int] = {}
        self._decode_mask = torch.full((1, 1, 1, max_len), float("-inf"), device=device, dtype=dtype)
        self._mask_valid_len: int = 0

    def __len__(self) -> int:
        return self.num_layers

    @property
    def is_initialized(self) -> bool:
        return len(self.k_bufs) > 0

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
    def is_linear(self) -> List[bool]:
        return [False] * max(1, self.num_layers)

    @property
    def is_dummy(self) -> List[bool]:
        return [False] * max(1, self.num_layers)

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * max(1, self.num_layers)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.cur_len.get(layer_idx, 0)

    def get_max_cache_shape(self) -> Optional[int]:
        return self.max_len

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> Tuple[int, int]:
        q_len = int(query_length.shape[0]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h_kv, t, d = key_states.shape
        if layer_idx not in self.k_bufs:
            # Zero-initialize padded tail so CUDNN_ATTENTION never sees `0.0 * NaN` in unused slots!
            self.k_bufs[layer_idx] = torch.zeros((b, h_kv, self.max_len, d), device=key_states.device, dtype=key_states.dtype)
            self.v_bufs[layer_idx] = torch.zeros((b, h_kv, self.max_len, d), device=value_states.device, dtype=value_states.dtype)
            self.cur_len[layer_idx] = 0
        pos = self.cur_len[layer_idx]
        self.k_bufs[layer_idx][:, :, pos : pos + t, :] = key_states
        self.v_bufs[layer_idx][:, :, pos : pos + t, :] = value_states
        end = pos + t
        self.cur_len[layer_idx] = end
        if t == 1:
            if layer_idx == 0:
                if end > self._mask_valid_len:
                    self._decode_mask[..., self._mask_valid_len : end] = 0.0
                    self._mask_valid_len = end
            # Return fixed-shape full buffer so cuDNN graph compiles ONCE (0.27ms/layer!)
            return self.k_bufs[layer_idx], self.v_bufs[layer_idx]
        return self.k_bufs[layer_idx][:, :, :end, :], self.v_bufs[layer_idx][:, :, :end, :]

    def total_kv_bytes(self) -> int:
        return sum(t.untyped_storage().nbytes() for t in self.k_bufs.values()) + sum(
            t.untyped_storage().nbytes() for t in self.v_bufs.values()
        )


_ACTIVE_PREALLOC_CACHE: Optional[PreallocBF16Cache] = None
_BF16_CUDNN_DECODE_HITS: int = 0
_BF16_CUDNN_DECODE_FALLBACKS: int = 0


def _bf16_cudnn_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    global _BF16_CUDNN_DECODE_HITS, _BF16_CUDNN_DECODE_FALLBACKS
    scale = (1.0 / math.sqrt(float(query.shape[-1]))) if scaling is None else float(scaling)
    g = query.shape[1] // key.shape[1]
    if query.shape[2] == 1 and _ACTIVE_PREALLOC_CACHE is not None and key.shape[2] == _ACTIVE_PREALLOC_CACHE.max_len:
        dm = _ACTIVE_PREALLOC_CACHE._decode_mask
        for bk in (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with sdpa_kernel(bk):
                        out = F.scaled_dot_product_attention(
                            query, key, value, attn_mask=dm, is_causal=False, scale=scale, enable_gqa=(g > 1)
                        )
                        _BF16_CUDNN_DECODE_HITS += 1
                        return out.transpose(1, 2).contiguous(), None
            except Exception:
                pass
        _BF16_CUDNN_DECODE_FALLBACKS += 1
    if query.shape[2] == 1 and attention_mask is None:
        # DynamicCache decode: avoid per-token 300ms cuDNN graph recompilation on growing K_len;
        # use native FlashAttention if available (Linux), else PyTorch auto/Efficient!
        for bk in (SDPBackend.FLASH_ATTENTION,):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with sdpa_kernel(bk):
                        out = F.scaled_dot_product_attention(
                            query, key, value, attn_mask=None, is_causal=False, scale=scale, enable_gqa=(g > 1)
                        )
                        return out.transpose(1, 2).contiguous(), None
            except Exception:
                pass
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=None, is_causal=False, scale=scale, enable_gqa=(g > 1)
        )
        return out.transpose(1, 2).contiguous(), None
    causal_flag = (query.shape[2] > 1) if is_causal is None else bool(is_causal)
    out = _prefill_sdpa_memory_safe(
        query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag
    )
    return out.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def _bf16_cudnn_patched(model: torch.nn.Module, prealloc_cache: Optional[PreallocBF16Cache] = None) -> Iterator[None]:
    global _ACTIVE_PREALLOC_CACHE
    ALL_ATTENTION_FUNCTIONS["bf16_cudnn"] = _bf16_cudnn_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "bf16_cudnn" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["bf16_cudnn"] = sdpa_mask_fn
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "bf16_cudnn" not in gm:
                gm["bf16_cudnn"] = sdpa_mask_fn
    except ImportError:
        pass
    orig = getattr(model.config, "_attn_implementation", "sdpa")
    prev_cache = _ACTIVE_PREALLOC_CACHE
    _ACTIVE_PREALLOC_CACHE = prealloc_cache
    model.config._attn_implementation = "bf16_cudnn"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "bf16_cudnn"
    try:
        yield
    finally:
        _ACTIVE_PREALLOC_CACHE = prev_cache
        model.config._attn_implementation = orig
        if hasattr(base, "config"):
            base.config._attn_implementation = orig


@torch.no_grad()
def _prefill_chunked(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    cache: Any,
    chunk_size: int = 2048,
) -> torch.Tensor:
    b, seq_len = input_ids.shape
    eff_chunk = max(256, chunk_size // max(b, 1))
    last_logits = None
    for s in range(0, seq_len, eff_chunk):
        e = min(s + eff_chunk, seq_len)
        out = model(input_ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        last_logits = out.logits[:, -1:, :]
        del out
        if input_ids.is_cuda and seq_len > eff_chunk:
            # Release growing per-chunk SDPA/mask allocator buckets so WDDM VRAM stays flat
            torch.cuda.empty_cache()
    assert last_logits is not None
    return last_logits


@torch.no_grad()
def _run_rollout(
    model: torch.nn.Module,
    inp: torch.Tensor,
    mode: str,
    gen_horizons: List[int],
    chunk_size: int = 2048,
    codec: str = "bm",
) -> Dict[str, Any]:
    """Run one complete prefill + max(gen_horizons)-token greedy rollout, recording exact TTFT,
    per-step inter-token latencies (including flushes), cumulative wall time at each horizon,
    peak VRAM, KV memory, and profiling breakdown."""
    device = inp.device
    b, seq_len = inp.shape
    max_gen = max(gen_horizons)
    num_layers = int(model.config.num_hidden_layers)
    h_kv = int(model.config.num_key_value_heads)
    d = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_vram_mib = torch.cuda.memory_allocated(device) / (1024 * 1024)

    prefill_profile: Dict[str, Any] = {}
    step_ms: List[float] = []
    gen_ids_row0: List[int] = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    if mode == "bf16_dynamic_cudnn":
        cache: Any = DynamicCache()
        with _bf16_cudnn_patched(model):
            last_logits = _prefill_chunked(model, inp, cache, chunk_size=chunk_size)
            next_tok = last_logits.argmax(dim=-1)
            torch.cuda.synchronize(device)
            ttft_s = time.perf_counter() - t_start
            torch.cuda.empty_cache()
            gen_ids_row0.append(int(next_tok[0, 0].item()))
            for step_i in range(max_gen - 1):
                t_s0 = time.perf_counter()
                out = model(next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(device)
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                gen_ids_row0.append(int(next_tok[0, 0].item()))
                del out
                if (step_i + 1) % 64 == 0:
                    torch.cuda.empty_cache()
        kv_bytes = 2 * num_layers * b * h_kv * (seq_len + max_gen - 1) * d * 2
        true_bits = 16.0
        del cache
    elif mode in ("bf16_prealloc_cudnn", "bf16_prealloc_oneshot_cudnn"):
        global _BF16_CUDNN_DECODE_HITS, _BF16_CUDNN_DECODE_FALLBACKS
        _BF16_CUDNN_DECODE_HITS = 0
        _BF16_CUDNN_DECODE_FALLBACKS = 0
        cache = PreallocBF16Cache(num_layers=num_layers, max_len=seq_len + max_gen, device=device)
        with _bf16_cudnn_patched(model, prealloc_cache=cache):
            if mode == "bf16_prealloc_oneshot_cudnn":
                out0 = model(inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                last_logits = out0.logits[:, -1:, :]
                del out0
            else:
                last_logits = _prefill_chunked(model, inp, cache, chunk_size=chunk_size)
            next_tok = last_logits.argmax(dim=-1)
            torch.cuda.synchronize(device)
            ttft_s = time.perf_counter() - t_start
            torch.cuda.empty_cache()
            gen_ids_row0.append(int(next_tok[0, 0].item()))
            for _ in range(max_gen - 1):
                t_s0 = time.perf_counter()
                out = model(next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(device)
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                gen_ids_row0.append(int(next_tok[0, 0].item()))
                del out
        prefill_profile = {
            "cudnn_decode_hits": _BF16_CUDNN_DECODE_HITS,
            "cudnn_decode_fallbacks": _BF16_CUDNN_DECODE_FALLBACKS,
        }
        kv_bytes = cache.total_kv_bytes()
        true_bits = round((kv_bytes * 8.0) / float(2 * num_layers * b * h_kv * (seq_len + max_gen - 1) * d), 4)
        del cache
    elif mode == "geokv_chunked":
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=seq_len + max_gen, profile_prefill=True)
        with geokv_patched(model):
            last_logits = _prefill_chunked(model, inp, cache, chunk_size=chunk_size)
            next_tok = last_logits.argmax(dim=-1)
            torch.cuda.synchronize(device)
            ttft_s = time.perf_counter() - t_start
            prefill_profile = cache.prefill_profile_summary()
            gen_ids_row0.append(int(next_tok[0, 0].item()))
            for _ in range(max_gen - 1):
                t_s0 = time.perf_counter()
                out = model(next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(device)
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                gen_ids_row0.append(int(next_tok[0, 0].item()))
        mb = cache.measure_allocated_memory()
        kv_bytes = mb.total_bytes
        true_bits = round(mb.true_bits_per_elem, 4)
        del cache
    elif mode in ("geokv_layerwise_gpu", "geokv_layerwise_cpuh"):
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=seq_len + max_gen)
        h_stg = "gpu" if mode == "geokv_layerwise_gpu" else "cpu"
        last_logits, lw_stats = prefill_layerwise_dense(
            model,
            inp,
            cache,
            q_chunk_size=max(256, chunk_size // max(b, 1)),
            h_staging=h_stg,  # type: ignore[arg-type]
            expected_gen_tokens=max_gen,
            profile=True,
        )
        next_tok = last_logits.argmax(dim=-1)
        torch.cuda.synchronize(device)
        ttft_s = time.perf_counter() - t_start
        prefill_profile = lw_stats
        gen_ids_row0.append(int(next_tok[0, 0].item()))
        with geokv_patched(model):
            for _ in range(max_gen - 1):
                t_s0 = time.perf_counter()
                out = model(next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(device)
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                gen_ids_row0.append(int(next_tok[0, 0].item()))
        mb = cache.measure_allocated_memory()
        kv_bytes = mb.total_bytes
        true_bits = round(mb.true_bits_per_elem, 4)
        del cache
    else:
        raise ValueError(f"Unknown mode: {mode}")

    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    gc.collect()
    torch.cuda.empty_cache()

    horizons: Dict[str, Any] = {}
    for h in gen_horizons:
        sub = step_ms[: max(0, h - 1)]
        dec_s = sum(sub) / 1000.0
        wall_s = ttft_s + dec_s
        med_ms = float(np.median(sub)) if sub else 0.0
        p95_ms = float(np.percentile(sub, 95)) if sub else 0.0
        max_ms = float(max(sub)) if sub else 0.0
        horizons[str(h)] = {
            "wall_time_s": round(wall_s, 4),
            "decode_time_s": round(dec_s, 4),
            "decode_tok_per_s": round((b * len(sub)) / max(dec_s, 1e-6), 2),
            "wall_tok_per_s": round((b * h) / max(wall_s, 1e-6), 2),
            "median_itl_ms": round(med_ms, 2),
            "p95_itl_ms": round(p95_ms, 2),
            "max_itl_ms": round(max_ms, 2),
        }

    return {
        "mode": mode,
        "ttft_s": round(ttft_s, 4),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "kv_mib": round(kv_bytes / (1024 * 1024), 2),
        "kv_bytes": kv_bytes,
        "true_bits_per_elem": true_bits,
        "base_vram_mib": round(base_vram_mib, 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "prefill_profile": prefill_profile,
        "horizons": horizons,
        "gen_prefix_ids_row0": gen_ids_row0[:32],
    }


@torch.no_grad()
def _eval_paired_quality(
    model: torch.nn.Module,
    pre_ids: torch.Tensor,   # [1, L]
    ev_ids: torch.Tensor,    # [1, 64]
    chunk_size: int = 2048,
    codec: str = "bm",
) -> Dict[str, Any]:
    """Paired WikiText-2 continuation PPL, Mean KL, and Top-1 agreement across BF16,
    GeoKV-BM-Chunked, and GeoKV-BM-Layerwise on the exact same long prompt."""
    device = pre_ids.device
    num_layers = int(model.config.num_hidden_layers)
    ev_len = ev_ids.shape[1]

    # 1. BF16 exact reference (use fused cuDNN/Memory-Efficient SDPA to avoid 4.3 GiB MATH score matrix!)
    pkv = DynamicCache()
    with _bf16_cudnn_patched(model):
        last_b = _prefill_chunked(model, pre_ids, pkv, chunk_size=chunk_size)
        lgs_b = [last_b.float()]
        for i in range(ev_len - 1):
            lgs_b.append(model(ev_ids[:, i : i + 1], past_key_values=pkv, use_cache=True).logits.float())
    ref_logits = torch.cat(lgs_b, dim=1)
    bf16_ppl = math.exp(float(F.cross_entropy(ref_logits.view(-1, ref_logits.size(-1)), ev_ids.view(-1))))
    ref_cpu = ref_logits.cpu()
    del pkv, ref_logits
    torch.cuda.empty_cache()

    out: Dict[str, Any] = {"eval_tokens": ev_len, "bf16_ppl": round(bf16_ppl, 5)}
    for label in ("geokv_chunked", "geokv_layerwise_gpu"):
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        c = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=pre_ids.shape[1] + ev_len)
        if label == "geokv_chunked":
            with geokv_patched(model):
                last_g = _prefill_chunked(model, pre_ids, c, chunk_size=chunk_size)
                lgs_g = [last_g.float()]
                for i in range(ev_len - 1):
                    lgs_g.append(model(ev_ids[:, i : i + 1], past_key_values=c, use_cache=True).logits.float())
        else:
            last_g, _ = prefill_layerwise_dense(model, pre_ids, c, q_chunk_size=chunk_size, expected_gen_tokens=ev_len)
            lgs_g = [last_g.float()]
            with geokv_patched(model):
                for i in range(ev_len - 1):
                    lgs_g.append(model(ev_ids[:, i : i + 1], past_key_values=c, use_cache=True).logits.float())
        lg = torch.cat(lgs_g, dim=1)
        ppl = math.exp(float(F.cross_entropy(lg.view(-1, lg.size(-1)), ev_ids.view(-1))))
        ref_g = ref_cpu.to(device)
        kl = float(F.kl_div(F.log_softmax(lg.view(-1, lg.size(-1)), dim=-1), F.softmax(ref_g.view(-1, ref_g.size(-1)), dim=-1), reduction="batchmean"))
        top1 = float((lg.argmax(dim=-1) == ref_g.argmax(dim=-1)).float().mean().item()) * 100.0
        out[label] = {
            "ppl": round(ppl, 5),
            "rel_ppl_pct": round((ppl / bf16_ppl - 1.0) * 100.0, 3),
            "mean_kl": round(kl, 6),
            "top1_match_pct": round(top1, 2),
        }
        del c, lg, ref_g
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--shapes", type=str, default="1x32768,4x8192")
    parser.add_argument("--horizons", type=str, default="32,128,256,512")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--codec", type=str, default="bm")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=str, default="benchmarks/results/prefill_crossover_qwen25_3b_rtx3060.json")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=args.offline, use_kernels=False
        ).eval()
    except TypeError:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=args.offline
        ).eval()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", download_mode="reuse_cache_if_exists")
    prose = "\n".join(x for x in ds["text"] if len(x.strip()) > 30)
    wiki_ids = tok.encode(prose, add_special_tokens=False)

    # Warm up Triton kernels and cuDNN graphs once before timing (strictly under no_grad!)
    with torch.no_grad():
        w_inp = torch.tensor([wiki_ids[:1024]], dtype=torch.long, device=device)
        with geokv_patched(model):
            wc = GeoKVHFCache(GeoKVConfig(codec=args.codec), num_layers=model.config.num_hidden_layers)  # type: ignore[arg-type]
            o1 = model(w_inp, past_key_values=wc, use_cache=True, logits_to_keep=1)
            o2 = model(w_inp[:, -1:], past_key_values=wc, use_cache=True)
            del o1, o2, wc
        wc2 = PreallocBF16Cache(model.config.num_hidden_layers, 1032, device=device)
        with _bf16_cudnn_patched(model, prealloc_cache=wc2):
            o3 = model(w_inp, past_key_values=wc2, use_cache=True, logits_to_keep=1)
            o4 = model(w_inp[:, -1:], past_key_values=wc2, use_cache=True)
            del o3, o4, wc2
        del w_inp
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Post-warmup VRAM] alloc={torch.cuda.memory_allocated(device)/1024**2:.0f}MiB | "
        f"resv={torch.cuda.memory_reserved(device)/1024**2:.0f}MiB",
        flush=True,
    )

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    shape_list: List[Tuple[int, int]] = []
    for item in args.shapes.split(","):
        bs, ls = item.lower().strip().split("x")
        shape_list.append((int(bs), int(ls)))

    report: Dict[str, Any] = {
        "meta": {
            "model": args.model,
            "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_gib": round(props.total_memory / (1024**3), 2),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "git_sha": _git_sha(),
            "command": " ".join(["python", "benchmarks/bench_prefill_crossover.py", *sys.argv[1:]]),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "horizons": horizons,
            "chunk_size": args.chunk_size,
            "codec": args.codec,
        },
        "configs": {},
    }

    for b, seq_len in shape_list:
        key = f"B{b}_L{seq_len}"
        # Per-shape 1-layer JIT warmup so NEITHER BF16 cuDNN NOR GeoKV Triton pays one-time
        # cold-compile overhead during the timed 32-token decode window!
        with torch.no_grad():
            h_q_w = int(model.config.num_attention_heads)
            h_kv_w = int(model.config.num_key_value_heads)
            d_w = int(getattr(model.config, "head_dim", model.config.hidden_size // h_q_w))
            ml_w = seq_len + max(horizons)
            qw = torch.randn((b, h_q_w, 1, d_w), device=device, dtype=torch.bfloat16)
            kw = torch.zeros((b, h_kv_w, ml_w, d_w), device=device, dtype=torch.bfloat16)
            vw = torch.zeros((b, h_kv_w, ml_w, d_w), device=device, dtype=torch.bfloat16)
            dmw = torch.zeros((1, 1, 1, ml_w), device=device, dtype=torch.bfloat16)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        _ = F.scaled_dot_product_attention(qw, kw, vw, attn_mask=dmw, is_causal=False, enable_gqa=(h_q_w > h_kv_w))
            except Exception:
                pass
            from geokv.cache import GeoKVLayerCache

            wlc = GeoKVLayerCache(b, h_kv_w, d_w, GeoKVConfig(codec=args.codec, precond_mode="none"), device=device, expected_total_len=ml_w)  # type: ignore[arg-type]
            wlc.append(kw[:, :, :seq_len, :], vw[:, :, :seq_len, :], expected_total_len=ml_w)
            _ = wlc.decode_attention(qw)
            del qw, kw, vw, dmw, wlc
        gc.collect()
        torch.cuda.empty_cache()

        reps = ((b * (seq_len + 128)) // len(wiki_ids)) + 3
        pool = wiki_ids * reps
        rows = [pool[bi * (seq_len + 128) : bi * (seq_len + 128) + seq_len] for bi in range(b)]
        inp = torch.tensor(rows, dtype=torch.long, device=device)

        print(f"\n=== Shape {key} ({args.model}, horizons={horizons}) ===", flush=True)
        modes = [
            "bf16_prealloc_cudnn",
            "geokv_layerwise_gpu",
            "geokv_layerwise_cpuh",
            "geokv_chunked",
            "bf16_dynamic_cudnn",
        ]
        res_by_mode: Dict[str, Any] = {}
        for m in modes:
            try:
                r = _run_rollout(model, inp, m, horizons, chunk_size=args.chunk_size, codec=args.codec)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                r = {"mode": m, "oom": True}
            res_by_mode[m] = r
            if r.get("oom"):
                print(f"  [{m:22s}] OOM", flush=True)
                continue
            h_str = " | ".join(
                f"{h}t={r['horizons'][str(h)]['wall_time_s']:.2f}s(med={r['horizons'][str(h)]['median_itl_ms']:.1f}ms,p95={r['horizons'][str(h)]['p95_itl_ms']:.1f}ms)"
                for h in horizons
            )
            print(
                f"  [{m:22s}] TTFT={r['ttft_s']:6.2f}s | KV={r['kv_mib']:7.1f}MiB ({r['true_bits_per_elem']:.2f}b) | "
                f"Peak={r['peak_vram_mib']:6.0f}MiB | {h_str}",
                flush=True,
            )

        # Compute first measured winning output length against BOTH BF16 baselines!
        crossovers: Dict[str, Any] = {}
        for cand in ("geokv_chunked", "geokv_layerwise_gpu", "geokv_layerwise_cpuh"):
            crossovers[cand] = {}
            for ref in ("bf16_prealloc_cudnn", "bf16_dynamic_cudnn"):
                if res_by_mode[ref].get("oom") or res_by_mode[cand].get("oom"):
                    crossovers[cand][f"first_win_vs_{ref}"] = "bf16_oom" if res_by_mode[ref].get("oom") else "cand_oom"
                    continue
                winner_h = None
                for h in horizons:
                    if res_by_mode[cand]["horizons"][str(h)]["wall_time_s"] < res_by_mode[ref]["horizons"][str(h)]["wall_time_s"]:
                        winner_h = h
                        break
                crossovers[cand][f"first_win_vs_{ref}"] = winner_h if winner_h is not None else "none"

        # Verify PreallocBF16Cache matches DynamicCache greedy output (guards against NaN/mask bugs!)
        pre_toks = res_by_mode.get("bf16_prealloc_cudnn", {}).get("gen_prefix_ids_row0", [])
        dyn_toks = res_by_mode.get("bf16_dynamic_cudnn", {}).get("gen_prefix_ids_row0", [])
        bf16_match_n = sum(1 for x, y in zip(pre_toks, dyn_toks) if x == y)
        print(f"  [BF16 Prealloc vs Dynamic Parity] {bf16_match_n}/{min(len(pre_toks), len(dyn_toks))} exact prefix tokens", flush=True)
        if pre_toks and dyn_toks and bf16_match_n < 8:
            raise RuntimeError(f"PreallocBF16Cache diverged from DynamicCache: {pre_toks[:8]} vs {dyn_toks[:8]}")

        # Paired WikiText-2 quality on row 0 (64 real continuation tokens)
        ev_ids = torch.tensor([pool[seq_len : seq_len + 64]], dtype=torch.long, device=device)
        qual = _eval_paired_quality(model, inp[:1], ev_ids, chunk_size=args.chunk_size, codec=args.codec)
        print(f"  [Paired Quality 64t] {qual}", flush=True)
        print(f"  [First Measured Win] {crossovers}", flush=True)

        report["configs"][key] = {
            "batch_size": b,
            "seq_len": seq_len,
            "runs": res_by_mode,
            "first_measured_win": crossovers,
            "paired_quality": qual,
        }
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved Item #7 crossover receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
