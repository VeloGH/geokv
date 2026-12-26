"""Comprehensive Real-Model Evaluation Suite for GeoKV vs PyTorch BF16 SDPA.

Evaluates real pretrained LLMs (Qwen2.5-1.5B/3B/7B-Instruct, Llama-3.1-8B-Instruct)
end-to-end through `GeoKVHFCache` + 2-kernel fused Triton decode across ALL 4 dimensions:
  1. Multi-window WikiText-2 Perplexity (real test split, autoregressive decode steps)
  2. Long-Context Needle-in-a-Haystack (real WikiText prose haystack, 4K–64K+, 5 depths)
  3. Multi-Needle Retrieval + Multi-Step Chain-of-Thought Reasoning (exact match vs BF16)
  4. End-to-End Generation Throughput (ms/tok, tok/s) & Strict True KV Memory (bytes, b/e)

Usage:
    python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-1.5B-Instruct --out benchmarks/results/llm_eval_qwen15b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset

from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched


def _prefill_chunked(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    cache: Any,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Chunked prefill returning logits of the last token without exploding prefill activation VRAM."""
    seq_len = input_ids.shape[1]
    last_logits = None
    for s in range(0, seq_len, chunk_size):
        e = min(s + chunk_size, seq_len)
        out = model(input_ids[:, s:e], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        last_logits = out.logits[:, -1:, :]
        del out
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


@torch.no_grad()
def eval_wikitext_ppl(
    model: torch.nn.Module,
    tok: Any,
    wiki_ids: torch.Tensor,
    prefill_len: int = 4096,
    eval_len: int = 256,
    n_windows: int = 3,
    codecs: Tuple[str, ...] = ("bm", "bp", "vq", "vq_2b"),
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

    # 1. BF16 exact reference
    nll_bf16 = 0.0
    n_tok = 0
    ref_logits_list: List[torch.Tensor] = []
    for off, pre, ev in windows:
        seq = wiki_ids[:, off : off + pre + ev].to(device)
        pre_ids, ev_ids = seq[:, :pre], seq[:, pre:]
        out = model(pre_ids, use_cache=True)
        pkv = out.past_key_values
        lgs = [out.logits[:, -1:, :].float()]
        for i in range(ev - 1):
            o = model(ev_ids[:, i : i + 1], past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            lgs.append(o.logits.float())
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
    }
    print(f"[WikiText-2 PPL] BF16-Exact ({len(windows)}x[{prefill_len}+{eval_len}]): PPL = {bf16_ppl:.4f}", flush=True)

    # 2. GeoKV variants (all decoded strictly via fused Triton kernel!)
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
    return results


@torch.no_grad()
def eval_niah(
    model: torch.nn.Module,
    tok: Any,
    wiki_text: str,
    lengths: List[int],
    depths: List[float] = [0.05, 0.25, 0.50, 0.75, 0.95],
    codec: str = "bm",
) -> Dict[str, Any]:
    """Long-context Needle-in-a-Haystack using REAL WikiText-2 prose across lengths and depths."""
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hay_tokens = tok(wiki_text, add_special_tokens=False).input_ids
    # Repeat real WikiText paragraphs cleanly if requested length exceeds single pass
    while len(hay_tokens) < max(lengths) + 2048:
        hay_tokens = hay_tokens + hay_tokens

    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    by_len: Dict[str, Any] = {}

    for target_len in lengths:
        hits_geo = 0
        hits_bf16 = 0
        bf16_tested = 0
        bits_list: List[float] = []
        details = []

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
            # Offset haystack per trial so trials are diverse
            h_off = (di * 3137) % max(1, len(hay_tokens) - body_budget - 10)
            body = hay_tokens[h_off : h_off + body_budget]
            full_ids = prefix_ids + body[:cut] + needle_ids + body[cut:] + suffix_ids
            inp = torch.tensor([full_ids], device=device, dtype=torch.long)
            actual_len = inp.shape[1]

            # GeoKV evaluation (every decode token through fused Triton kernel)
            with geokv_patched(model):
                cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=actual_len + 16)
                gen_ids, ms_tok = _greedy_generate_chunked(model, inp, 14, cache, tok.eos_token_id)
                mb = cache.measure_allocated_memory()
                text_geo = tok.decode(gen_ids, skip_special_tokens=True)
                ok_geo = code in text_geo
                hits_geo += int(ok_geo)
                bits_list.append(mb.true_bits_per_elem)
                del cache
            torch.cuda.empty_cache()

            # BF16 reference (run whenever KV fits comfortably in free VRAM)
            free_b, _ = torch.cuda.mem_get_info()
            kv_bf16_est = 2 * num_layers * model.config.num_key_value_heads * actual_len * (
                model.config.hidden_size // model.config.num_attention_heads
            ) * 2
            ok_bf16: Optional[bool] = None
            if kv_bf16_est < int(free_b * 0.55):
                try:
                    pkv = transformers.DynamicCache()
                    gen_b, _ = _greedy_generate_chunked(model, inp, 14, pkv, tok.eos_token_id)
                    text_b = tok.decode(gen_b, skip_special_tokens=True)
                    ok_bf16 = code in text_b
                    hits_bf16 += int(ok_bf16)
                    bf16_tested += 1
                    del pkv
                except torch.cuda.OutOfMemoryError:
                    ok_bf16 = None
                torch.cuda.empty_cache()

            details.append({
                "depth": depth,
                "actual_len": actual_len,
                "passkey": code,
                "geokv_ok": ok_geo,
                "bf16_ok": ok_bf16,
                "geokv_bits": round(mb.true_bits_per_elem, 4),
                "geokv_ms_per_tok": round(ms_tok, 2),
            })

        by_len[str(target_len)] = {
            "geokv_acc": round(hits_geo / len(depths), 4),
            "geokv_hits": f"{hits_geo}/{len(depths)}",
            "bf16_acc": round(hits_bf16 / bf16_tested, 4) if bf16_tested > 0 else None,
            "bf16_hits": f"{hits_bf16}/{bf16_tested}" if bf16_tested > 0 else "OOM/skipped",
            "avg_true_bits": round(sum(bits_list) / len(bits_list), 4),
            "details": details,
        }
        print(
            f"[NIAH L={target_len:6d}] GeoKV-{codec.upper()}: {hits_geo}/{len(depths)} "
            f"(bits={sum(bits_list)/len(bits_list):.3f}) | BF16: {by_len[str(target_len)]['bf16_hits']}",
            flush=True,
        )
    return {"codec": codec, "depths": depths, "by_length": by_len}


@torch.no_grad()
def eval_reasoning_and_multineedle(
    model: torch.nn.Module,
    tok: Any,
    wiki_text: str,
    codec: str = "bm",
) -> Dict[str, Any]:
    """Evaluate (A) Long-context Multi-Needle Key-Value + Arithmetic Reasoning (8K haystack),
    and (B) Multi-Step Chain-of-Thought Word Problems comparing BF16 vs GeoKV.
    """
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hay_words = wiki_text.split()
    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]

    # A. 6 Long-Context Multi-Needle + Arithmetic Synthesis tasks (~4K–8K context)
    mn_tasks = [
        ([("ALPHA", 417), ("BETA", 289), ("GAMMA", 634), ("DELTA", 152)], "ALPHA", "GAMMA", 417 + 634),
        ([("NORTH", 528), ("SOUTH", 193), ("EAST", 741), ("WEST", 365)], "SOUTH", "EAST", 193 + 741),
        ([("RUBY", 812), ("JADE", 246), ("OPAL", 509), ("ONYX", 374)], "RUBY", "ONYX", 812 + 374),
        ([("PINE", 135), ("OAK", 648), ("BIRCH", 297), ("CEDAR", 482)], "OAK", "CEDAR", 648 + 482),
        ([("MARS", 914), ("VENUS", 327), ("TITAN", 456), ("EUROPA", 218)], "VENUS", "TITAN", 327 + 456),
        ([("COBALT", 623), ("NICKEL", 184), ("SILVER", 739), ("COPPER", 415)], "COBALT", "COPPER", 623 + 415),
    ]

    mn_bf16_ok = 0
    mn_geo_ok = 0
    mn_bits: List[float] = []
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
        inp = tok(prompt, return_tensors="pt").input_ids.to(device)

        pkv = transformers.DynamicCache()
        g_b, _ = _greedy_generate_chunked(model, inp, 96, pkv, tok.eos_token_id)
        txt_b = tok.decode(g_b, skip_special_tokens=True)
        mn_bf16_ok += int(str(ans) in txt_b)
        del pkv

        with geokv_patched(model):
            cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=inp.shape[1] + 96)
            g_g, _ = _greedy_generate_chunked(model, inp, 96, cache, tok.eos_token_id)
            txt_g = tok.decode(g_g, skip_special_tokens=True)
            mn_geo_ok += int(str(ans) in txt_g)
            mn_bits.append(cache.measure_allocated_memory().true_bits_per_elem)
            del cache
        torch.cuda.empty_cache()

    # B. 8 Multi-Step GSM8K-style Reasoning Problems embedded in 2K context (forces quantized KV during CoT!)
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
    cot_bf16_ok = 0
    cot_geo_ok = 0
    for q_text, expected in cot_problems:
        prompt = (
            "Background reference notes (ignore unless relevant):\n"
            + ctx_filler
            + f"\n\nNow solve this math problem step by step and give the final integer answer:\n{q_text}\nSolution:"
        )
        inp = tok(prompt, return_tensors="pt").input_ids.to(device)

        pkv = transformers.DynamicCache()
        g_b, _ = _greedy_generate_chunked(model, inp, 192, pkv, tok.eos_token_id)
        txt_b = tok.decode(g_b, skip_special_tokens=True)
        nums_b = re.findall(r"-?\d+", txt_b.replace(",", ""))
        cot_bf16_ok += int(str(expected) in nums_b[-4:] if nums_b else False)
        del pkv

        with geokv_patched(model):
            cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=inp.shape[1] + 192)
            g_g, _ = _greedy_generate_chunked(model, inp, 192, cache, tok.eos_token_id)
            txt_g = tok.decode(g_g, skip_special_tokens=True)
            nums_g = re.findall(r"-?\d+", txt_g.replace(",", ""))
            cot_geo_ok += int(str(expected) in nums_g[-4:] if nums_g else False)
            del cache
        torch.cuda.empty_cache()

    print(
        f"[Multi-Needle + Arith 5K] BF16={mn_bf16_ok}/{len(mn_tasks)} | "
        f"GeoKV-{codec.upper()}={mn_geo_ok}/{len(mn_tasks)} (bits={sum(mn_bits)/len(mn_bits):.3f})",
        flush=True,
    )
    print(
        f"[Long-Context CoT Math  ] BF16={cot_bf16_ok}/{len(cot_problems)} | "
        f"GeoKV-{codec.upper()}={cot_geo_ok}/{len(cot_problems)}",
        flush=True,
    )
    return {
        "codec": codec,
        "multineedle_arithmetic": {
            "bf16_hits": f"{mn_bf16_ok}/{len(mn_tasks)}",
            "bf16_acc": round(mn_bf16_ok / len(mn_tasks), 4),
            "geokv_hits": f"{mn_geo_ok}/{len(mn_tasks)}",
            "geokv_acc": round(mn_geo_ok / len(mn_tasks), 4),
            "avg_true_bits": round(sum(mn_bits) / len(mn_bits), 4),
        },
        "long_context_cot_reasoning": {
            "bf16_hits": f"{cot_bf16_ok}/{len(cot_problems)}",
            "bf16_acc": round(cot_bf16_ok / len(cot_problems), 4),
            "geokv_hits": f"{cot_geo_ok}/{len(cot_problems)}",
            "geokv_acc": round(cot_geo_ok / len(cot_problems), 4),
        },
    }


@torch.no_grad()
def eval_e2e_throughput(
    model: torch.nn.Module,
    lengths: List[int],
    gen_tokens: int = 32,
    codec: str = "bm",
) -> List[Dict[str, Any]]:
    """Measure real end-to-end HuggingFace model decode throughput (ms/tok, tok/s) & KV bytes."""
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    h_kv = model.config.num_key_value_heads
    d = model.config.hidden_size // model.config.num_attention_heads
    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    rows: List[Dict[str, Any]] = []

    for L in lengths:
        torch.cuda.empty_cache()
        inp = torch.randint(100, 10000, (1, L), device=device, dtype=torch.long)
        bf16_kv_bytes = 2 * num_layers * h_kv * (L + gen_tokens) * d * 2

        # GeoKV E2E decode speed
        with geokv_patched(model):
            cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=L + gen_tokens)
            _, geo_ms_tok = _greedy_generate_chunked(model, inp, gen_tokens, cache, eos_token_id=None)
            mb = cache.measure_allocated_memory()
            del cache
        torch.cuda.empty_cache()

        # BF16 E2E decode speed if fits safely
        free_b, _ = torch.cuda.mem_get_info()
        bf16_ms_tok: Optional[float] = None
        if bf16_kv_bytes < int(free_b * 0.55):
            try:
                pkv = transformers.DynamicCache()
                _, bf16_ms_tok = _greedy_generate_chunked(model, inp, gen_tokens, pkv, eos_token_id=None)
                del pkv
            except torch.cuda.OutOfMemoryError:
                bf16_ms_tok = None
            torch.cuda.empty_cache()

        speedup = (bf16_ms_tok / geo_ms_tok) if (bf16_ms_tok is not None and geo_ms_tok > 0) else None
        row = {
            "seq_len": L,
            "gen_tokens": gen_tokens,
            "bf16_ms_per_tok": round(bf16_ms_tok, 2) if bf16_ms_tok is not None else None,
            "bf16_tok_per_sec": round(1000.0 / bf16_ms_tok, 2) if bf16_ms_tok is not None else None,
            "bf16_kv_mb": round(bf16_kv_bytes / (1024**2), 2),
            "geokv_ms_per_tok": round(geo_ms_tok, 2),
            "geokv_tok_per_sec": round(1000.0 / geo_ms_tok, 2),
            "geokv_kv_mb": round(mb.total_bytes / (1024**2), 2),
            "geokv_true_bits": round(mb.true_bits_per_elem, 4),
            "kv_compression_vs_bf16": round(mb.compression_ratio_vs_bf16, 3),
            "e2e_decode_speedup": round(speedup, 3) if speedup is not None else None,
        }
        rows.append(row)
        print(
            f"[E2E Decode L={L:6d}] BF16={row['bf16_ms_per_tok']}ms/tok ({row['bf16_kv_mb']}MB) | "
            f"GeoKV-{codec.upper()}={row['geokv_ms_per_tok']}ms/tok ({row['geokv_kv_mb']}MB, "
            f"{row['geokv_true_bits']:.2f}b, {row['kv_compression_vs_bf16']:.2f}x mem, {row['e2e_decode_speedup']}x e2e)",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default="benchmarks/results/llm_eval.json")
    parser.add_argument("--niah-lengths", type=str, default="4096,16384,32768")
    parser.add_argument("--e2e-lengths", type=str, default="8192,16384,32768")
    parser.add_argument("--prefill-ppl", type=int, default=4096)
    parser.add_argument("--ppl-windows", type=int, default=3)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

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
    }
    print(f"Loading model {args.model} on {gpu_info['name']} ({gpu_info['total_vram_gb']} GB)...", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    load_kwargs: Dict[str, Any] = {
        "device_map": "cuda:0",
        "local_files_only": args.offline,
    }
    tf_major = int(transformers.__version__.split(".")[0])
    if tf_major >= 5:
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["use_kernels"] = False
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        **load_kwargs,
    ).eval()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join(x for x in ds["text"] if x.strip())
    wiki_ids = tok(wiki_text, return_tensors="pt").input_ids

    niah_lens = [int(x) for x in args.niah_lengths.split(",") if x.strip()]
    e2e_lens = [int(x) for x in args.e2e_lengths.split(",") if x.strip()]

    report: Dict[str, Any] = {
        "model": args.model,
        "gpu": gpu_info,
        "num_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "num_key_value_heads": model.config.num_key_value_heads,
        "head_dim": model.config.hidden_size // model.config.num_attention_heads,
    }
    report["wikitext2_ppl"] = eval_wikitext_ppl(
        model, tok, wiki_ids, prefill_len=args.prefill_ppl, eval_len=256, n_windows=args.ppl_windows
    )
    report["niah"] = eval_niah(model, tok, wiki_text, lengths=niah_lens)
    report["reasoning_and_multineedle"] = eval_reasoning_and_multineedle(model, tok, wiki_text)
    report["e2e_throughput"] = eval_e2e_throughput(model, lengths=e2e_lens)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved real-LLM evaluation report to {out_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
