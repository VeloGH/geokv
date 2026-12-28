"""Comprehensive Real-Model Evaluation Suite for GeoKV vs BF16 & SOTA KV-Cache Baselines.

Evaluates real pretrained LLMs (Qwen2.5-1.5B/3B/7B-Instruct, Llama-3.1-8B-Instruct)
end-to-end through `GeoKVHFCache` + 2-kernel fused Triton decode AND packed-GPU
`BaselineHFCache` SOTA baselines across ALL 4 dimensions:
  1. Multi-window WikiText-2 Perplexity (real test split, autoregressive decode steps)
     comparing BF16-Exact, GeoKV-{BM,BP,VQ,VQ2B}, KIVI-4bit/INT4, KIVI-2bit (+Sinks),
     TurboQuant-MSE (+SL), TurboQuant-Prod/QJL (+SL), and PolarQuant (+SL & 4b).
  2. Long-Context Needle-in-a-Haystack (real WikiText-2 prose haystack, 4K-64K+, 5 depths)
     across BF16-Exact, GeoKV-{BM,BP,VQ2B}, and SOTA baselines.
  3. Multi-Needle Key-Value + Arithmetic Synthesis & Long-Context CoT Math Reasoning
     across BF16-Exact, GeoKV-{BM,BP,VQ2B}, and SOTA baselines.
  4. Real `model.generate()` End-to-End Wall-Clock `tok/s`, Pure Decode `tok/s`,
     Peak VRAM (`torch.cuda.max_memory_allocated()`), and Strict Zero-Omission KV Memory
     across both single-sequence long contexts and batched decoding (`B=1, 4, 8`).

Usage:
    python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --out benchmarks/results/llm_eval_qwen25_15b_rtx3060.json
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import pathlib
import re
import time
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from geokv.config import GeoKVConfig
from geokv.hf_baselines import BaselineConfig, BaselineHFCache, baseline_patched
from geokv.hf_cache import GeoKVHFCache, _prefill_sdpa_memory_safe, geokv_patched


def _bf16_safe_prefill_attention(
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
    scale = (1.0 / math.sqrt(float(query.shape[-1]))) if scaling is None else float(scaling)
    g = query.shape[1] // key.shape[1]
    if query.shape[2] == 1:
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=False, scale=scale, enable_gqa=(g > 1)
        )
        return out.transpose(1, 2).contiguous(), None
    causal_flag = True if is_causal is None else bool(is_causal)
    out = _prefill_sdpa_memory_safe(
        query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag
    )
    return out.transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def _bf16_memory_safe_prefill(model: torch.nn.Module) -> Iterator[None]:
    """Use memory-safe fused SDPA during long BF16 chunked prefill (prevents Windows MATH OOM)."""
    ALL_ATTENTION_FUNCTIONS["bf16_safe_prefill"] = _bf16_safe_prefill_attention
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "bf16_safe_prefill" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["bf16_safe_prefill"] = sdpa_mask_fn
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "bf16_safe_prefill" not in gm:
                gm["bf16_safe_prefill"] = sdpa_mask_fn
    except ImportError:
        pass
    orig = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "bf16_safe_prefill"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "bf16_safe_prefill"
    try:
        yield
    finally:
        model.config._attn_implementation = orig
        if hasattr(base, "config"):
            base.config._attn_implementation = orig


# ---------------------------------------------------------------------------
# Strict Final-Answer Scoring Helpers (CoT & Multi-Needle)
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_ANS_RE = re.compile(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_EXPLICIT_FINAL_RE = re.compile(
    r"(?:final\s+answer|final|the\s+(?:final\s+)?answer|answer)\s*(?:is|=|:)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def _parse_int_token(raw: str) -> Optional[int]:
    cleaned = raw.strip().replace(",", "")
    if not cleaned:
        return None
    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        if not frac_part or set(frac_part) - {"0"}:
            return None
        cleaned = int_part
    try:
        return int(cleaned)
    except ValueError:
        return None


def extract_final_integer_answer(text: str) -> Optional[int]:
    """Extract ONLY the final integer conclusion from a generated CoT / Multi-Needle response.

    Never matches intermediate reasoning numbers when the final stated conclusion differs.
    """
    if not text or not text.strip():
        return None

    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        nums = _NUM_TOKEN_RE.findall(boxed_matches[-1])
        if nums:
            return _parse_int_token(nums[-1])

    hash_matches = _HASH_ANS_RE.findall(text)
    if hash_matches:
        return _parse_int_token(hash_matches[-1])

    explicit_matches = _EXPLICIT_FINAL_RE.findall(text)
    if explicit_matches:
        return _parse_int_token(explicit_matches[-1])

    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s:
            continue
        nums = _NUM_TOKEN_RE.findall(s)
        if nums:
            return _parse_int_token(nums[-1])
    return None


def score_cot_answer(text: str, expected: int) -> Tuple[bool, Optional[int]]:
    """Score a generated response strictly against its parsed final integer answer."""
    parsed = extract_final_integer_answer(text)
    return (parsed is not None and parsed == int(expected)), parsed


# ---------------------------------------------------------------------------
# Helpers: Chunked Prefill, Greedy Decode, and Real `model.generate()` Timer
# ---------------------------------------------------------------------------


def _prefill_chunked(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    cache: Any,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Chunked prefill returning logits of the last token without exploding prefill/lm_head VRAM."""
    b, seq_len = input_ids.shape
    eff_chunk = max(256, chunk_size // max(b, 1))
    last_logits = None
    for s in range(0, seq_len, eff_chunk):
        e = min(s + eff_chunk, seq_len)
        try:
            out = model(input_ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = model(input_ids[:, s:e], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        last_logits = out.logits[:, -1:, :]
        del out
        if input_ids.is_cuda and seq_len > eff_chunk:
            torch.cuda.empty_cache()
    assert last_logits is not None
    return last_logits


@torch.no_grad()
def _greedy_generate_chunked(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    cache: Any,
    eos_token_id: Optional[int],
    chunk_size: int = 4096,
) -> Tuple[List[int], float]:
    """Chunked prefill + exact greedy autoregressive decode; returns (generated_ids, decode_ms_per_tok)."""
    last_logits = _prefill_chunked(model, input_ids, cache, chunk_size=chunk_size)
    next_tok = last_logits.argmax(dim=-1)
    gen: List[int] = [int(next_tok.item())]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    decode_steps = 0
    for _ in range(max_new_tokens - 1):
        if eos_token_id is not None and gen[-1] == eos_token_id:
            break
        out = model(next_tok, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen.append(int(next_tok.item()))
        decode_steps += 1
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_tok = dt_ms / max(decode_steps, 1)
    return gen, ms_per_tok


class _GenerateDecodeTimer(LogitsProcessor):
    """Exact CUDA-synchronized decode-phase timer invoked inside real `model.generate()`."""

    def __init__(self) -> None:
        self.step = 0
        self.t_prefill_done: float = 0.0
        self.t_decode_end: float = 0.0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.step == 0:
            self.t_prefill_done = now
        self.t_decode_end = now
        self.step += 1
        return scores


def _make_baseline_suite(compact: bool = False) -> List[Tuple[str, BaselineConfig]]:
    """Standard SOTA baseline suite: paper-default, +Sinks/Local (+SL), AND +GeoKV-Centering (+CSL) ablations."""
    if compact:
        return [
            ("KIVI-4bit", BaselineConfig(method="kivi_4bit", group_size=64, residual_len=128, sink_size=0)),
            ("KIVI-2bit+Sinks", BaselineConfig(method="kivi_2bit", group_size=64, residual_len=128, sink_size=4)),
            ("TurboQuant-MSE+SL", BaselineConfig(method="turboquant_mse", sink_size=4, local_window=32, flush_block=16, center=False)),
            ("TurboQuant-MSE+CSL", BaselineConfig(method="turboquant_mse", sink_size=4, local_window=32, flush_block=16, center=True)),
            ("QJL+CSL", BaselineConfig(method="turboquant_prod", sink_size=4, local_window=32, flush_block=16, center=True)),
            ("PolarQuant+CSL", BaselineConfig(method="polarquant", sink_size=4, local_window=32, flush_block=16, center=True)),
        ]
    return [
        ("KIVI-4bit", BaselineConfig(method="kivi_4bit", group_size=64, residual_len=128, sink_size=0)),
        ("KIVI-2bit", BaselineConfig(method="kivi_2bit", group_size=64, residual_len=128, sink_size=0)),
        ("KIVI-2bit+Sinks", BaselineConfig(method="kivi_2bit", group_size=64, residual_len=128, sink_size=4)),
        ("TurboQuant-MSE+SL", BaselineConfig(method="turboquant_mse", sink_size=4, local_window=32, flush_block=16, center=False)),
        ("TurboQuant-MSE+CSL", BaselineConfig(method="turboquant_mse", sink_size=4, local_window=32, flush_block=16, center=True)),
        ("QJL+SL", BaselineConfig(method="turboquant_prod", sink_size=4, local_window=32, flush_block=16, center=False)),
        ("QJL+CSL", BaselineConfig(method="turboquant_prod", sink_size=4, local_window=32, flush_block=16, center=True)),
        ("PolarQuant+SL", BaselineConfig(method="polarquant", sink_size=4, local_window=32, flush_block=16, center=False)),
        ("PolarQuant+CSL", BaselineConfig(method="polarquant", sink_size=4, local_window=32, flush_block=16, center=True)),
        ("PolarQuant-4b+CSL", BaselineConfig(method="polarquant_4b", sink_size=4, local_window=32, flush_block=16, center=True)),
    ]


# ---------------------------------------------------------------------------
# 1. Multi-Window Real WikiText-2 Perplexity (GeoKV vs BF16 vs SOTA Baselines)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_wikitext_ppl(
    model: torch.nn.Module,
    tok: Any,
    wiki_ids: torch.Tensor,
    prefill_len: int = 4096,
    eval_len: int = 256,
    n_windows: int = 3,
    codecs: Tuple[str, ...] = ("bm", "bp", "vq", "vq_2b"),
    include_baselines: bool = True,
) -> Dict[str, Any]:
    """Multi-window real WikiText-2 autoregressive perplexity comparison."""
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    stride = max(prefill_len + eval_len + 1024, 10000)
    windows = [
        (i * stride, prefill_len, eval_len)
        for i in range(n_windows)
        if (i * stride + prefill_len + eval_len) <= wiki_ids.shape[1]
    ]

    # 1. BF16 exact reference (exact causal evaluation over all ev tokens)
    nll_bf16 = 0.0
    n_tok = 0
    ref_logits_list: List[torch.Tensor] = []
    for off, pre, ev in windows:
        seq = wiki_ids[:, off : off + pre + ev].to(device)
        pre_ids, ev_ids = seq[:, :pre], seq[:, pre:]
        try:
            out = model(pre_ids, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = model(pre_ids, use_cache=True)
        pkv = out.past_key_values
        lgs = [out.logits[:, -1:, :].float()]
        if ev > 1:
            o = model(ev_ids[:, :-1], past_key_values=pkv, use_cache=True)
            lgs.append(o.logits.float())
            del o
        logits = torch.cat(lgs, dim=1)
        nll_bf16 += float(F.cross_entropy(logits.view(-1, logits.size(-1)), ev_ids.view(-1), reduction="sum"))
        n_tok += ev
        ref_logits_list.append(logits.cpu())
        del pkv, out, logits
        torch.cuda.empty_cache()

    bf16_ppl = math.exp(nll_bf16 / n_tok)
    results: Dict[str, Any] = {
        "prefill_len": prefill_len,
        "eval_len_per_window": eval_len,
        "n_windows": len(windows),
        "total_eval_tokens": n_tok,
        "bf16_ppl": round(bf16_ppl, 5),
        "variants": {},
        "baselines": {},
    }
    print(f"[WikiText-2 PPL] BF16-Exact ({len(windows)}x[{prefill_len}+{eval_len}]): PPL = {bf16_ppl:.4f}", flush=True)

    # 2. GeoKV variants (all decoded strictly via 2-kernel fused Triton engine!)
    for codec in codecs:
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        nll_sum = 0.0
        kl_sum = 0.0
        top1_hits = 0
        bits_vals: List[float] = []
        ratio_vals: List[float] = []
        decode_calls_total = 0

        for wi, (off, pre, ev) in enumerate(windows):
            seq = wiki_ids[:, off : off + pre + ev].to(device)
            pre_ids, ev_ids = seq[:, :pre], seq[:, pre:]
            with geokv_patched(model):
                cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=pre + ev)
                try:
                    out = model(pre_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                except TypeError:
                    out = model(pre_ids, past_key_values=cache, use_cache=True)
                lgs = [out.logits[:, -1:, :].float()]
                for i in range(ev - 1):
                    o = model(ev_ids[:, i : i + 1], past_key_values=cache, use_cache=True)
                    lgs.append(o.logits.float())
                logits = torch.cat(lgs, dim=1)
                nll_sum += float(F.cross_entropy(logits.view(-1, logits.size(-1)), ev_ids.view(-1), reduction="sum"))
                ref_l = ref_logits_list[wi].to(device)
                kl_sum += float(F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(ref_l, dim=-1), reduction="batchmean"))
                top1_hits += int((logits.argmax(dim=-1) == ref_l.argmax(dim=-1)).sum())
                mb = cache.measure_allocated_memory()
                bits_vals.append(mb.true_bits_per_elem)
                ratio_vals.append(mb.compression_ratio_vs_bf16)
                decode_calls_total += cache.decode_kernel_calls
                del cache, out, logits, ref_l
                torch.cuda.empty_cache()

        ppl = math.exp(nll_sum / n_tok)
        dppl = ppl - bf16_ppl
        rel_pct = (ppl / bf16_ppl - 1.0) * 100.0
        avg_bits = sum(bits_vals) / len(bits_vals)
        avg_ratio = sum(ratio_vals) / len(ratio_vals)
        results["variants"][f"GeoKV-{codec.upper()}"] = {
            "ppl": round(ppl, 5),
            "delta_ppl": round(dppl, 5),
            "rel_ppl_pct": round(rel_pct, 3),
            "mean_kl": round(kl_sum / n_tok, 6),
            "top1_match_pct": round(100.0 * top1_hits / n_tok, 2),
            "true_bits_per_elem": round(avg_bits, 4),
            "compression_vs_bf16": round(avg_ratio, 3),
            "fused_decode_calls": decode_calls_total,
        }
        print(
            f"[WikiText-2 PPL] GeoKV-{codec.upper():5s}: PPL={ppl:.4f} (dPPL={dppl:+.4f}, {rel_pct:+.2f}%) | "
            f"KL={kl_sum/n_tok:.5f} | top1={100.0*top1_hits/n_tok:.1f}% | bits={avg_bits:.3f} ({avg_ratio:.2f}x)",
            flush=True,
        )

    # 3. Head-to-head SOTA KV-cache baselines on exact same windows & hardware!
    if include_baselines:
        for bname, bcfg in _make_baseline_suite(compact=False):
            nll_sum = 0.0
            kl_sum = 0.0
            top1_hits = 0
            bits_vals = []
            ratio_vals = []
            for wi, (off, pre, ev) in enumerate(windows):
                seq = wiki_ids[:, off : off + pre + ev].to(device)
                pre_ids, ev_ids = seq[:, :pre], seq[:, pre:]
                with baseline_patched(model):
                    bcache = BaselineHFCache(bcfg, num_layers=num_layers)
                    try:
                        out = model(pre_ids, past_key_values=bcache, use_cache=True, logits_to_keep=1)
                    except TypeError:
                        out = model(pre_ids, past_key_values=bcache, use_cache=True)
                    lgs = [out.logits[:, -1:, :].float()]
                    # Flush-boundary-exact evaluation: between flushes the quantized/local
                    # partition is invariant across queries, so causal SDPA over non-flushing
                    # spans is mathematically identical to 1-by-1 decode (16x-64x faster!).
                    pos = 0
                    n_rem = ev - 1
                    while pos < n_rem:
                        lc0 = bcache.layer_caches[0]
                        if lc0.local_cap == 0:
                            step = n_rem - pos
                        else:
                            room = lc0.local_cap - lc0.local_len
                            step = min(room, n_rem - pos) if room >= 2 else 1
                        o = model(ev_ids[:, pos : pos + step], past_key_values=bcache, use_cache=True)
                        lgs.append(o.logits.float())
                        pos += step
                        del o
                    logits = torch.cat(lgs, dim=1)
                    nll_sum += float(F.cross_entropy(logits.view(-1, logits.size(-1)), ev_ids.view(-1), reduction="sum"))
                    ref_l = ref_logits_list[wi].to(device)
                    kl_sum += float(F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(ref_l, dim=-1), reduction="batchmean"))
                    top1_hits += int((logits.argmax(dim=-1) == ref_l.argmax(dim=-1)).sum())
                    mb = bcache.measure_allocated_memory()
                    bits_vals.append(mb.true_bits_per_elem)
                    ratio_vals.append(mb.compression_ratio_vs_bf16)
                    del bcache, out, logits, ref_l
                    torch.cuda.empty_cache()

            ppl = math.exp(nll_sum / n_tok)
            dppl = ppl - bf16_ppl
            rel_pct = (ppl / bf16_ppl - 1.0) * 100.0
            avg_bits = sum(bits_vals) / len(bits_vals)
            avg_ratio = sum(ratio_vals) / len(ratio_vals)
            results["baselines"][bname] = {
                "ppl": round(ppl, 5),
                "delta_ppl": round(dppl, 5),
                "rel_ppl_pct": round(rel_pct, 3),
                "mean_kl": round(kl_sum / n_tok, 6),
                "top1_match_pct": round(100.0 * top1_hits / n_tok, 2),
                "true_bits_per_elem": round(avg_bits, 4),
                "compression_vs_bf16": round(avg_ratio, 3),
            }
            print(
                f"[WikiText-2 PPL] {bname:18s}: PPL={ppl:.4f} (dPPL={dppl:+.4f}, {rel_pct:+.2f}%) | "
                f"KL={kl_sum/n_tok:.5f} | top1={100.0*top1_hits/n_tok:.1f}% | bits={avg_bits:.3f} ({avg_ratio:.2f}x)",
                flush=True,
            )

    return results


# ---------------------------------------------------------------------------
# 2. Long-Context Needle-in-a-Haystack (4K-64K+, Multi-Codec + Baselines)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_niah(
    model: torch.nn.Module,
    tok: Any,
    wiki_text: str,
    lengths: List[int],
    depths: List[float] = [0.05, 0.25, 0.50, 0.75, 0.95],
    codecs: Tuple[str, ...] = ("bm", "bp", "vq_2b"),
    include_baselines: bool = True,
) -> Dict[str, Any]:
    """Long-context Needle-in-a-Haystack using REAL WikiText-2 prose across lengths, depths,
    GeoKV codecs, BF16 exact, and SOTA baselines.
    """
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hay_tokens = tok(wiki_text, add_special_tokens=False).input_ids
    while len(hay_tokens) < max(lengths) + 2048:
        hay_tokens = hay_tokens + hay_tokens

    baselines_suite = _make_baseline_suite(compact=True) if include_baselines else []
    by_len: Dict[str, Any] = {}

    for target_len in lengths:
        # Build all depth prompts once so EVERY method sees identical inputs
        prompts: List[Tuple[float, str, torch.Tensor]] = []
        for di, depth in enumerate(depths):
            code = f"{318291 + target_len + di * 7919:06d}"[-6:]
            prefix_ids = tok(
                "You are a precise assistant. Read the following document carefully and remember any secret passkey.\n\n",
                add_special_tokens=True,
            ).input_ids
            needle_ids = tok(
                f"\n\n[IMPORTANT ARCHIVE RECORD: The secret vault passkey is {code}. Remember {code}.]\n\n",
                add_special_tokens=False,
            ).input_ids
            suffix_ids = tok(
                "\n\nQuestion: What is the 6-digit secret vault passkey mentioned in the archive record above? "
                "Answer with ONLY the 6 digits:",
                add_special_tokens=False,
            ).input_ids

            body_budget = max(64, target_len - len(prefix_ids) - len(needle_ids) - len(suffix_ids))
            cut = int(body_budget * depth)
            h_off = (di * 3137) % max(1, len(hay_tokens) - body_budget - 10)
            body = hay_tokens[h_off : h_off + body_budget]
            full_ids = prefix_ids + body[:cut] + needle_ids + body[cut:] + suffix_ids
            prompts.append((depth, code, torch.tensor([full_ids], device=device, dtype=torch.long)))

        len_entry: Dict[str, Any] = {"bf16": {}, "geokv": {}, "baselines": {}}

        # A. BF16 exact reference (whenever KV fits comfortably in free VRAM)
        free_b, _ = torch.cuda.mem_get_info()
        kv_bf16_est = 2 * num_layers * model.config.num_key_value_heads * target_len * (
            model.config.hidden_size // model.config.num_attention_heads
        ) * 2
        if kv_bf16_est < int(free_b * 0.80):
            hits_b = 0
            tested_b = 0
            ms_b_list: List[float] = []
            b_details = []
            for depth, code, inp in prompts:
                try:
                    pkv = transformers.DynamicCache()
                    with _bf16_memory_safe_prefill(model):
                        gen_b, ms_b = _greedy_generate_chunked(model, inp, 14, pkv, tok.eos_token_id, chunk_size=2048)
                    text_b = tok.decode(gen_b, skip_special_tokens=True)
                    ok_b = code in text_b
                    hits_b += int(ok_b)
                    tested_b += 1
                    ms_b_list.append(ms_b)
                    b_details.append({
                        "depth": depth,
                        "passkey": code,
                        "ok": ok_b,
                        "ms_per_tok": round(ms_b, 2),
                        "generated_text": text_b.strip(),
                    })
                    del pkv
                except torch.cuda.OutOfMemoryError:
                    b_details.append({"depth": depth, "passkey": code, "ok": None, "oom": True})
                torch.cuda.empty_cache()
            len_entry["bf16"] = {
                "acc": round(hits_b / tested_b, 4) if tested_b > 0 else None,
                "hits": f"{hits_b}/{tested_b}" if tested_b > 0 else "OOM",
                "avg_true_bits": 16.0,
                "avg_ms_per_tok": round(sum(ms_b_list) / len(ms_b_list), 2) if ms_b_list else None,
                "details": b_details,
            }
        else:
            len_entry["bf16"] = {"acc": None, "hits": "OOM/skipped", "details": []}

        # B. GeoKV codecs (BM, BP, VQ, VQ_2B)
        for codec in codecs:
            cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
            hits = 0
            bits_list: List[float] = []
            ms_list: List[float] = []
            details = []
            for depth, code, inp in prompts:
                actual_len = inp.shape[1]
                with geokv_patched(model):
                    cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=actual_len + 16)
                    gen_ids, ms_tok = _greedy_generate_chunked(model, inp, 14, cache, tok.eos_token_id, chunk_size=2048)
                    mb = cache.measure_allocated_memory()
                    text = tok.decode(gen_ids, skip_special_tokens=True)
                    ok = code in text
                    hits += int(ok)
                    bits_list.append(mb.true_bits_per_elem)
                    ms_list.append(ms_tok)
                    details.append({
                        "depth": depth,
                        "passkey": code,
                        "ok": ok,
                        "true_bits": round(mb.true_bits_per_elem, 4),
                        "ms_per_tok": round(ms_tok, 2),
                        "generated_text": text.strip(),
                    })
                    del cache
                torch.cuda.empty_cache()
            len_entry["geokv"][f"GeoKV-{codec.upper()}"] = {
                "acc": round(hits / len(depths), 4),
                "hits": f"{hits}/{len(depths)}",
                "avg_true_bits": round(sum(bits_list) / len(bits_list), 4),
                "avg_ms_per_tok": round(sum(ms_list) / len(ms_list), 2),
                "details": details,
            }

        # C. SOTA baselines on the EXACT same prompts
        for bname, bcfg in baselines_suite:
            hits = 0
            bits_list = []
            details = []
            for depth, code, inp in prompts:
                try:
                    with baseline_patched(model):
                        bcache = BaselineHFCache(bcfg, num_layers=num_layers)
                        gen_ids, _ = _greedy_generate_chunked(model, inp, 14, bcache, tok.eos_token_id)
                        mb = bcache.measure_allocated_memory()
                        text = tok.decode(gen_ids, skip_special_tokens=True)
                        ok = code in text
                        hits += int(ok)
                        bits_list.append(mb.true_bits_per_elem)
                        details.append({"depth": depth, "ok": ok, "true_bits": round(mb.true_bits_per_elem, 4)})
                        del bcache
                except torch.cuda.OutOfMemoryError:
                    details.append({"depth": depth, "ok": None, "oom": True})
                torch.cuda.empty_cache()
            len_entry["baselines"][bname] = {
                "acc": round(hits / len(depths), 4),
                "hits": f"{hits}/{len(depths)}",
                "avg_true_bits": round(sum(bits_list) / max(len(bits_list), 1), 4),
                "details": details,
            }

        by_len[str(target_len)] = len_entry
        geo_str = " | ".join(
            f"{k}={v['hits']}({v['avg_true_bits']:.2f}b)" for k, v in len_entry["geokv"].items()
        )
        base_str = " | ".join(
            f"{k}={v['hits']}({v['avg_true_bits']:.2f}b)" for k, v in len_entry["baselines"].items()
        )
        print(
            f"[NIAH L={target_len:6d}] BF16={len_entry['bf16']['hits']} | {geo_str}"
            + (f" || {base_str}" if base_str else ""),
            flush=True,
        )

    return {"depths": depths, "by_length": by_len}


# ---------------------------------------------------------------------------
# 3. Multi-Needle Synthesis & Long-Context CoT Reasoning (GeoKV vs Baselines)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_reasoning_and_multineedle(
    model: torch.nn.Module,
    tok: Any,
    wiki_text: str,
    codecs: Tuple[str, ...] = ("bm", "bp", "vq_2b"),
    include_baselines: bool = True,
) -> Dict[str, Any]:
    """Evaluate (A) Long-context Multi-Needle Key-Value + Arithmetic Synthesis (~5K haystack),
    and (B) Multi-Step Chain-of-Thought Word Problems embedded in 2K context across
    BF16, GeoKV codecs, and SOTA baselines.
    """
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hay_words = wiki_text.split()

    mn_tasks = [
        ([("ALPHA", 417), ("BETA", 289), ("GAMMA", 634), ("DELTA", 152)], "ALPHA", "GAMMA", 417 + 634),
        ([("NORTH", 528), ("SOUTH", 193), ("EAST", 741), ("WEST", 365)], "SOUTH", "EAST", 193 + 741),
        ([("RUBY", 812), ("JADE", 246), ("OPAL", 509), ("ONYX", 374)], "RUBY", "ONYX", 812 + 374),
        ([("PINE", 135), ("OAK", 648), ("BIRCH", 297), ("CEDAR", 482)], "OAK", "CEDAR", 648 + 482),
        ([("MARS", 914), ("VENUS", 327), ("TITAN", 456), ("EUROPA", 218)], "VENUS", "TITAN", 327 + 456),
        ([("COBALT", 623), ("NICKEL", 184), ("SILVER", 739), ("COPPER", 415)], "COBALT", "COPPER", 623 + 415),
    ]
    mn_prompts: List[Tuple[torch.Tensor, int]] = []
    for ti, (pairs, k1, k2, ans) in enumerate(mn_tasks):
        chunks = []
        base = ti * 500
        for pi, (kname, kval) in enumerate(pairs):
            seg = " ".join(hay_words[base + pi * 650 : base + (pi + 1) * 650])
            chunks.append(seg + f"\n[LEDGER ENTRY: The value of {kname} is {kval}.]\n")
        chunks.append(" ".join(hay_words[base + 2600 : base + 3100]))
        prompt = (
            "Read the long archive carefully and solve the question at the end.\n\n"
            + "\n".join(chunks)
            + f"\n\nQuestion: Look up the ledger values for {k1} and {k2}, state both values, "
            f"and compute their exact sum ({k1} + {k2}). End your response with 'FINAL: <number>'.\nAnswer:"
        )
        mn_prompts.append((tok(prompt, return_tensors="pt").input_ids.to(device), ans))

    cot_problems = [
        ("A bakery makes 48 loaves of bread every morning. It sells 3/4 of them by noon and gives half of the remaining loaves to a shelter. How many loaves are left?", 6),
        ("Elena has 3 boxes with 14 markers each. She gives 9 markers to her brother and buys 2 more packs of 8 markers. How many markers does she have now?", 49),
        ("A train travels at 65 miles per hour for 3 hours, then slows to 50 miles per hour for 2 hours. What is the total distance traveled in miles?", 295),
        ("A bookstore bought 120 notebooks at $2 each and sold all of them at $5 each. After paying $85 for shipping, what was the total profit in dollars?", 275),
        ("A tank holds 540 liters of water. A pump drains 35 liters per minute for 8 minutes, then refills 20 liters per minute for 5 minutes. How many liters are in the tank?", 360),
        ("Marcus saved $18 each week for 9 weeks. He spent $47 on headphones and $29 on a book. How many dollars does he have left?", 86),
        ("A garden has 7 rows of 16 tomato plants and 5 rows of 12 pepper plants. If 19 plants are harvested, how many plants remain?", 153),
        ("A factory produces 240 widgets per hour. After running for 6 hours, 15% of the widgets fail inspection. How many widgets pass inspection?", 1224),
    ]
    ctx_filler = " ".join(hay_words[5000:6400])
    cot_prompts: List[Tuple[torch.Tensor, int]] = []
    for q_text, expected in cot_problems:
        prompt = (
            "Background reference notes (ignore unless relevant):\n"
            + ctx_filler
            + f"\n\nNow solve this math problem step by step and give the final integer answer:\n{q_text}\nSolution:"
        )
        cot_prompts.append((tok(prompt, return_tensors="pt").input_ids.to(device), expected))

    def _run_suite_method(kind: str, label: str, cfg: Any) -> Dict[str, Any]:
        mn_ok = 0
        mn_bits: List[float] = []
        mn_details: List[Dict[str, Any]] = []
        for idx, (inp, ans) in enumerate(mn_prompts):
            if kind == "bf16":
                pkv = transformers.DynamicCache()
                g_ids, _ = _greedy_generate_chunked(model, inp, 96, pkv, tok.eos_token_id)
                txt = tok.decode(g_ids, skip_special_tokens=True)
                mn_bits.append(16.0)
                del pkv
            elif kind == "geokv":
                with geokv_patched(model):
                    c = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=inp.shape[1] + 96)
                    g_ids, _ = _greedy_generate_chunked(model, inp, 96, c, tok.eos_token_id)
                    txt = tok.decode(g_ids, skip_special_tokens=True)
                    mn_bits.append(c.measure_allocated_memory().true_bits_per_elem)
                    del c
            else:
                with baseline_patched(model):
                    c = BaselineHFCache(cfg, num_layers=num_layers)
                    g_ids, _ = _greedy_generate_chunked(model, inp, 96, c, tok.eos_token_id)
                    txt = tok.decode(g_ids, skip_special_tokens=True)
                    mn_bits.append(c.measure_allocated_memory().true_bits_per_elem)
                    del c
            ok, parsed = score_cot_answer(txt, ans)
            mn_ok += int(ok)
            mn_details.append({
                "idx": idx,
                "expected": ans,
                "parsed_answer": parsed,
                "ok": ok,
                "generated_text": txt,
            })
            torch.cuda.empty_cache()

        cot_ok = 0
        cot_details: List[Dict[str, Any]] = []
        for idx, (inp, expected) in enumerate(cot_prompts):
            if kind == "bf16":
                pkv = transformers.DynamicCache()
                g_ids, _ = _greedy_generate_chunked(model, inp, 192, pkv, tok.eos_token_id)
                txt = tok.decode(g_ids, skip_special_tokens=True)
                del pkv
            elif kind == "geokv":
                with geokv_patched(model):
                    c = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=inp.shape[1] + 192)
                    g_ids, _ = _greedy_generate_chunked(model, inp, 192, c, tok.eos_token_id)
                    txt = tok.decode(g_ids, skip_special_tokens=True)
                    del c
            else:
                with baseline_patched(model):
                    c = BaselineHFCache(cfg, num_layers=num_layers)
                    g_ids, _ = _greedy_generate_chunked(model, inp, 192, c, tok.eos_token_id)
                    txt = tok.decode(g_ids, skip_special_tokens=True)
                    del c
            ok, parsed = score_cot_answer(txt, expected)
            cot_ok += int(ok)
            cot_details.append({
                "idx": idx,
                "expected": expected,
                "parsed_answer": parsed,
                "ok": ok,
                "generated_text": txt,
            })
            torch.cuda.empty_cache()

        res = {
            "multineedle_hits": f"{mn_ok}/{len(mn_prompts)}",
            "multineedle_acc": round(mn_ok / len(mn_prompts), 4),
            "cot_hits": f"{cot_ok}/{len(cot_prompts)}",
            "cot_acc": round(cot_ok / len(cot_prompts), 4),
            "avg_true_bits_5k": round(sum(mn_bits) / len(mn_bits), 4),
            "scoring_mode": "final_answer_only",
            "multineedle_details": mn_details,
            "cot_details": cot_details,
        }
        print(
            f"[Multi-Needle & CoT] {label:18s}: MN={res['multineedle_hits']} | CoT={res['cot_hits']} | bits={res['avg_true_bits_5k']:.3f}",
            flush=True,
        )
        return res

    out: Dict[str, Any] = {"BF16-Exact": _run_suite_method("bf16", "BF16-Exact", None)}
    for codec in codecs:
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        out[f"GeoKV-{codec.upper()}"] = _run_suite_method("geokv", f"GeoKV-{codec.upper()}", cfg)
    if include_baselines:
        for bname, bcfg in _make_baseline_suite(compact=True):
            out[bname] = _run_suite_method("baseline", bname, bcfg)
    return out


# ---------------------------------------------------------------------------
# 4. Real `model.generate()` Wall-Clock tok/s + Peak VRAM + True KV Memory
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_e2e_generate(
    model: torch.nn.Module,
    tok: Any,
    configs: List[Tuple[int, int]],  # list of (batch_size, seq_len)
    gen_tokens: int = 48,
    codecs: Tuple[str, ...] = ("bm", "bp", "vq_2b"),
    include_baselines: bool = True,
) -> List[Dict[str, Any]]:
    """Measure REAL HuggingFace `model.generate()` wall-clock tok/s, pure decode tok/s,
    peak VRAM (`torch.cuda.max_memory_allocated()`), and strict true KV bytes across
    BF16-Exact vs GeoKV-{BM,BP,VQ2B}.

    For lengths <= 16384 (where single-shot prefill fits activation memory), calls
    `model.generate(inp, max_new_tokens=gen_tokens, do_sample=False, past_key_values=cache)`
    directly with an embedded CUDA-synchronized decode-phase timer.
    For ultra-long contexts (32K-64K+), performs bounded-VRAM chunked prefill into `cache`
    followed by real `model.generate()` decode continuation so activation spikes never hide
    KV-cache savings!
    """
    device = next(model.parameters()).device
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    num_layers = model.config.num_hidden_layers
    h_kv = model.config.num_key_value_heads
    d = model.config.hidden_size // model.config.num_attention_heads
    rows: List[Dict[str, Any]] = []

    # Warm up GeoKV Triton JIT kernels once so compilation doesn't pollute timing
    w_inp = torch.randint(100, 5000, (1, 1024), device=device, dtype=torch.long)
    for codec in codecs:
        with geokv_patched(model):
            wc = GeoKVHFCache(GeoKVConfig(codec=codec, precond_mode="none"), num_layers=num_layers)  # type: ignore[arg-type]
            _ = model.generate(w_inp, max_new_tokens=4, min_new_tokens=4, do_sample=False, past_key_values=wc, pad_token_id=tok.pad_token_id)
            del wc
    del w_inp
    torch.cuda.empty_cache()

    def _run_generate_case(
        inp: torch.Tensor,
        use_chunked_pre: bool,
        kind: str,
        codec: Optional[str] = None,
        bcfg: Optional[BaselineConfig] = None,
    ) -> Dict[str, Any]:
        b, l_seq = inp.shape
        pre_chunk = 2048 if (vram_gb < 30.0 or (b * l_seq) > 16384) else 4096
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)

        timer = _GenerateDecodeTimer()
        lp = LogitsProcessorList([timer])
        try:
            if kind == "bf16":
                pkv = transformers.DynamicCache()
                torch.cuda.synchronize()
                t_wall0 = time.perf_counter()
                if use_chunked_pre:
                    _ = _prefill_chunked(model, inp[:, :-1], pkv, chunk_size=pre_chunk)
                    # Pass full attention_mask & last token to real model.generate()
                    attn_m = torch.ones((b, l_seq), device=device, dtype=torch.long)
                    _ = model.generate(
                        inp,
                        attention_mask=attn_m,
                        max_new_tokens=gen_tokens,
                        min_new_tokens=gen_tokens,
                        do_sample=False,
                        past_key_values=pkv,
                        logits_processor=lp,
                        pad_token_id=tok.pad_token_id,
                    )
                else:
                    _ = model.generate(
                        inp,
                        max_new_tokens=gen_tokens,
                        min_new_tokens=gen_tokens,
                        do_sample=False,
                        past_key_values=pkv,
                        logits_processor=lp,
                        pad_token_id=tok.pad_token_id,
                    )
                torch.cuda.synchronize()
                t_wall = time.perf_counter() - t_wall0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                kv_bytes = 2 * num_layers * b * h_kv * (l_seq + gen_tokens) * d * 2
                true_bits = 16.0
                comp = 1.0
                decode_calls = 0
                del pkv
            elif kind == "baseline":
                assert bcfg is not None
                with baseline_patched(model):
                    bcache = BaselineHFCache(bcfg, num_layers=num_layers)
                    torch.cuda.synchronize()
                    t_wall0 = time.perf_counter()
                    if use_chunked_pre:
                        _ = _prefill_chunked(model, inp[:, :-1], bcache, chunk_size=pre_chunk)
                        attn_m = torch.ones((b, l_seq), device=device, dtype=torch.long)
                        _ = model.generate(
                            inp,
                            attention_mask=attn_m,
                            max_new_tokens=gen_tokens,
                            min_new_tokens=gen_tokens,
                            do_sample=False,
                            past_key_values=bcache,
                            logits_processor=lp,
                            pad_token_id=tok.pad_token_id,
                        )
                    else:
                        _ = model.generate(
                            inp,
                            max_new_tokens=gen_tokens,
                            min_new_tokens=gen_tokens,
                            do_sample=False,
                            past_key_values=bcache,
                            logits_processor=lp,
                            pad_token_id=tok.pad_token_id,
                        )
                    torch.cuda.synchronize()
                    t_wall = time.perf_counter() - t_wall0
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                    mb = bcache.measure_allocated_memory()
                    kv_bytes = mb.total_bytes
                    true_bits = mb.true_bits_per_elem
                    comp = mb.compression_ratio_vs_bf16
                    decode_calls = bcache.decode_calls
                    del bcache
            else:
                assert codec is not None
                cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
                with geokv_patched(model):
                    cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=l_seq + gen_tokens)
                    torch.cuda.synchronize()
                    t_wall0 = time.perf_counter()
                    if use_chunked_pre:
                        _ = _prefill_chunked(model, inp[:, :-1], cache, chunk_size=pre_chunk)
                        attn_m = torch.ones((b, l_seq), device=device, dtype=torch.long)
                        _ = model.generate(
                            inp,
                            attention_mask=attn_m,
                            max_new_tokens=gen_tokens,
                            min_new_tokens=gen_tokens,
                            do_sample=False,
                            past_key_values=cache,
                            logits_processor=lp,
                            pad_token_id=tok.pad_token_id,
                        )
                    else:
                        _ = model.generate(
                            inp,
                            max_new_tokens=gen_tokens,
                            min_new_tokens=gen_tokens,
                            do_sample=False,
                            past_key_values=cache,
                            logits_processor=lp,
                            pad_token_id=tok.pad_token_id,
                        )
                    torch.cuda.synchronize()
                    t_wall = time.perf_counter() - t_wall0
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                    mb = cache.measure_allocated_memory()
                    kv_bytes = mb.total_bytes
                    true_bits = mb.true_bits_per_elem
                    comp = mb.compression_ratio_vs_bf16
                    decode_calls = cache.decode_kernel_calls
                    del cache

            decode_steps = max(timer.step - 1, 1)
            decode_s = max(timer.t_decode_end - timer.t_prefill_done, 1e-6)
            decode_ms_per_step = (decode_s * 1000.0) / decode_steps
            decode_tok_s = (b * decode_steps) / decode_s
            wall_tok_s = (b * gen_tokens) / max(t_wall, 1e-6)
            return {
                "oom": False,
                "decode_ms_per_step": round(decode_ms_per_step, 2),
                "decode_tok_per_sec": round(decode_tok_s, 2),
                "wall_generate_s": round(t_wall, 3),
                "wall_tok_per_sec": round(wall_tok_s, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "base_vram_mb": round(mem_before / (1024**2), 1),
                "kv_mb": round(kv_bytes / (1024**2), 2),
                "true_bits_per_elem": round(true_bits, 4),
                "kv_compression_vs_bf16": round(comp, 3),
                "fused_decode_calls": decode_calls,
            }
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            return {"oom": True}

    for b, l_seq in configs:
        torch.cuda.empty_cache()
        inp = torch.randint(100, 10000, (b, l_seq), device=device, dtype=torch.long)
        # Use bounded chunked prefill whenever prompt tokens > 2048 so lm_head logits never dominate peak VRAM
        use_chunked = (b * l_seq) > 2048

        # Check BF16 safety margin to avoid OOM/WDDM hang before prefill activations
        free_b, _ = torch.cuda.mem_get_info()
        bf16_kv_est = 2 * num_layers * b * h_kv * (l_seq + gen_tokens) * d * 2
        if bf16_kv_est < int(free_b * 0.65):
            bf16_res = _run_generate_case(inp, use_chunked, "bf16")
        else:
            bf16_res = {"oom": True, "estimated_kv_mb": round(bf16_kv_est / (1024**2), 1)}

        geo_res: Dict[str, Any] = {}
        for codec in codecs:
            r = _run_generate_case(inp, use_chunked, "geokv", codec=codec)
            if not r.get("oom") and not bf16_res.get("oom"):
                r["decode_speedup_vs_bf16"] = round(bf16_res["decode_ms_per_step"] / r["decode_ms_per_step"], 3)
                r["peak_vram_saved_mb"] = round(bf16_res["peak_vram_mb"] - r["peak_vram_mb"], 1)
            else:
                r["decode_speedup_vs_bf16"] = None
            geo_res[f"GeoKV-{codec.upper()}"] = r

        e2e_baselines: Dict[str, Any] = {}
        if include_baselines:
            for bname, bcfg in [
                ("KIVI-4bit", BaselineConfig(method="kivi_4bit", group_size=64, residual_len=128, sink_size=0)),
                ("QJL+CSL", BaselineConfig(method="turboquant_prod", sink_size=4, local_window=32, flush_block=16, center=True)),
                ("PolarQuant+CSL", BaselineConfig(method="polarquant", sink_size=4, local_window=32, flush_block=16, center=True)),
            ]:
                rb = _run_generate_case(inp, use_chunked, "baseline", bcfg=bcfg)
                rb["implementation"] = "local_pytorch_dequant_sdpa"
                if not rb.get("oom") and not bf16_res.get("oom"):
                    rb["decode_speedup_vs_bf16"] = round(bf16_res["decode_ms_per_step"] / rb["decode_ms_per_step"], 3)
                    rb["peak_vram_saved_mb"] = round(bf16_res["peak_vram_mb"] - rb["peak_vram_mb"], 1)
                else:
                    rb["decode_speedup_vs_bf16"] = None
                e2e_baselines[bname] = rb

        del inp
        torch.cuda.empty_cache()

        row = {
            "batch_size": b,
            "seq_len": l_seq,
            "gen_tokens": gen_tokens,
            "chunked_prefill": use_chunked,
            "bf16": bf16_res,
            "geokv": geo_res,
            "baselines": e2e_baselines,
        }
        rows.append(row)
        b_str = (
            f"{bf16_res['decode_tok_per_sec']:.1f}tok/s ({bf16_res['decode_ms_per_step']:.1f}ms, peak={bf16_res['peak_vram_mb']:.0f}MB, KV={bf16_res['kv_mb']:.0f}MB)"
            if not bf16_res.get("oom")
            else f"OOM (est KV={bf16_res.get('estimated_kv_mb', '?')}MB)"
        )
        bm = geo_res.get("GeoKV-BM", {})
        bm_str = (
            f"{bm['decode_tok_per_sec']:.1f}tok/s ({bm['decode_ms_per_step']:.1f}ms, sp={bm.get('decode_speedup_vs_bf16')}x, peak={bm['peak_vram_mb']:.0f}MB, KV={bm['kv_mb']:.0f}MB, {bm['true_bits_per_elem']:.2f}b)"
            if not bm.get("oom")
            else "OOM"
        )
        print(f"[model.generate B={b} L={l_seq:5d}] BF16={b_str} | BM={bm_str}", flush=True)

    return rows


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_e2e_configs(spec: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "x" in item.lower():
            bs, ls = item.lower().split("x", 1)
            out.append((int(bs), int(ls)))
        else:
            out.append((1, int(item)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default="benchmarks/results/llm_eval.json")
    parser.add_argument("--niah-lengths", type=str, default="4096,16384,32768")
    parser.add_argument("--e2e-configs", type=str, default="1x4096,1x16384,1x32768,4x8192,8x4096")
    parser.add_argument("--e2e-lengths", type=str, default="")  # legacy alias
    parser.add_argument("--e2e-gen-tokens", type=int, default=48)
    parser.add_argument("--prefill-ppl", type=int, default=4096)
    parser.add_argument("--ppl-windows", type=int, default=3)
    parser.add_argument("--codecs", type=str, default="bm,bp,vq,vq_2b")
    parser.add_argument("--niah-codecs", type=str, default="bm,bp,vq_2b")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--sections", type=str, default="ppl,niah,reasoning,e2e")
    parser.add_argument("--enable-yarn-factor", type=float, default=0.0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Merge new sections into existing --out JSON if present")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    gpu_info = {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    print(f"Loading model {args.model} on {gpu_info['name']} ({gpu_info['total_vram_gb']} GB)...", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sections = {s.strip().lower() for s in args.sections.split(",") if s.strip()}
    ppl_codecs = tuple(c.strip() for c in args.codecs.split(",") if c.strip())
    niah_codecs = tuple(c.strip() for c in args.niah_codecs.split(",") if c.strip())
    niah_lens = [int(x) for x in args.niah_lengths.split(",") if x.strip()]
    e2e_spec = args.e2e_lengths if args.e2e_lengths else args.e2e_configs
    e2e_cfgs = _parse_e2e_configs(e2e_spec)
    include_baselines = not args.no_baselines

    max_req_len = max(
        max(niah_lens, default=0) + 32 if "niah" in sections else 0,
        max((l_s for _, l_s in e2e_cfgs), default=0) + args.e2e_gen_tokens if "e2e" in sections else 0,
        args.prefill_ppl + 256 if "ppl" in sections else 0,
    )

    config = transformers.AutoConfig.from_pretrained(args.model, local_files_only=args.offline)
    orig_max = int(getattr(config, "max_position_embeddings", 32768))
    yarn_applied: Optional[float] = None
    if args.enable_yarn_factor > 1.0 and max_req_len > orig_max:
        existing_rp = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        rope_theta = getattr(config, "rope_theta", None)
        if rope_theta is None and isinstance(existing_rp, dict):
            rope_theta = existing_rp.get("rope_theta", 1000000.0)
        yarn_cfg: Dict[str, Any] = {
            "rope_type": "yarn",
            "factor": float(args.enable_yarn_factor),
            "original_max_position_embeddings": orig_max,
        }
        if rope_theta is not None:
            yarn_cfg["rope_theta"] = float(rope_theta)
        config.rope_scaling = dict(yarn_cfg)
        if hasattr(config, "rope_parameters"):
            config.rope_parameters = dict(yarn_cfg)
        config.max_position_embeddings = int(orig_max * args.enable_yarn_factor)
        yarn_applied = float(args.enable_yarn_factor)

    load_kwargs: Dict[str, Any] = {
        "config": config,
        "device_map": "cuda:0",
        "local_files_only": args.offline,
    }
    tf_major = int(transformers.__version__.split(".")[0])
    if tf_major >= 5:
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["use_kernels"] = False
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs).eval()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", download_mode="reuse_cache_if_exists")
    wiki_text = "\n\n".join(x for x in ds["text"] if x.strip())
    wiki_ids = tok(wiki_text, return_tensors="pt").input_ids

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        try:
            report = json.loads(out_path.read_text())
        except Exception:
            report = {}
    report.update({
        "model": args.model,
        "gpu": gpu_info,
        "num_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "num_key_value_heads": model.config.num_key_value_heads,
        "head_dim": model.config.hidden_size // model.config.num_attention_heads,
        "max_position_embeddings": model.config.max_position_embeddings,
        "yarn_factor": yarn_applied,
    })

    def _save_report() -> None:
        out_path.write_text(json.dumps(report, indent=2))

    if "ppl" in sections:
        report["wikitext2_ppl"] = eval_wikitext_ppl(
            model,
            tok,
            wiki_ids,
            prefill_len=args.prefill_ppl,
            eval_len=256,
            n_windows=args.ppl_windows,
            codecs=ppl_codecs,
            include_baselines=include_baselines,
        )
        _save_report()
    if "niah" in sections:
        report["niah"] = eval_niah(
            model,
            tok,
            wiki_text,
            lengths=niah_lens,
            codecs=niah_codecs,
            include_baselines=include_baselines,
        )
        _save_report()
    if "reasoning" in sections:
        report["reasoning_and_multineedle"] = eval_reasoning_and_multineedle(
            model,
            tok,
            wiki_text,
            codecs=niah_codecs,
            include_baselines=include_baselines,
        )
        _save_report()
    if "e2e" in sections:
        report["e2e_model_generate"] = eval_e2e_generate(
            model,
            tok,
            configs=e2e_cfgs,
            gen_tokens=args.e2e_gen_tokens,
            codecs=niah_codecs,
            include_baselines=include_baselines,
        )
        _save_report()

    _save_report()
    print(f"Saved real-LLM evaluation report to {out_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
