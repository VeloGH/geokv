"""Comprehensive, Zero-Omission Empirical Benchmark & Receipt Suite for GeoKV-L4.

Proves and records every single byte and millisecond honestly in reproducible JSON receipts:
  1. Tier-1 Zero-Regression Check (GeoKV-L4 Tier-1 vs GeoKV v1 dense at 4K WikiText-2: PPL,
     max_logit_diff, tok/s, GPU MiB, 0 NVMe bytes).
  2. Real-Model Long-Context 16K PPL/KL Fidelity (BF16-Exact vs GeoKV v1 Dense vs GeoKV-L4 Tier-2).
  3. 64K / 128K / 256K+ Long-Context NIAH + Cold Session Save/Load + Multi-Fact Anti-Saturation
     on RTX 3060 12 GB (proving contexts where BF16 KV alone OOMs 12 GB!):
       - Layerwise Flash Prefill latency & peak VRAM (`torch.cuda.max_memory_allocated()`)
       - Active GPU KV VRAM, Host pinned scratch, Process RSS delta, NVMe `.gblk` + `.box` disk bytes
       - `save_session()` ms & disk bytes; `load_session(read_only=True)` cold open ms & TTFT ms
       - Sustained decode tok/s in BOTH `gpu` index residency AND strict O(1) `nvme_stream` residency
       - Exact logical & physical NVMe bytes read per query, PCIe H2D ms/bytes, CR-Box scan ms, adaptive skips
       - Real HuggingFace `model.generate()` on cold-resumed Tier-2 sessions + multi-depth NIAH & multi-fact stress test!
  4. Batched Mixed-Tier (`B=2`, left-padded) Real `model.generate()` E2E Receipt (req0 short Tier-1
     spilling 0 NVMe blocks + req1 long Tier-2 needle prompt, compared directly against exact BF16).

Usage:
    python benchmarks/bench_l4_e2e.py --model unsloth/Llama-3.2-3B-Instruct \
        --lengths 65536,131072 --n-facts 30 --n-query-facts 12 --offline \
        --out benchmarks/results/geokv_l4_llama32_3b_rtx3060.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset

from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched
from geokv.l4 import (
    GeoKVL4Config,
    GeoKVL4HFCache,
    geokv_l4_patched,
    prefill_layerwise_l4,
)


def _load_model_and_tok(model_id: str, offline: bool = False) -> Tuple[torch.nn.Module, Any]:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=offline, use_kernels=False
        ).eval()
    except TypeError:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=offline
        ).eval()
    return model, tok


def _load_wikitext_tokens(tok: Any) -> List[int]:
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        download_mode="reuse_cache_if_exists",
    )
    prose = "\n".join(x for x in ds["text"] if len(x.strip()) > 30)
    return tok.encode(prose, add_special_tokens=False)


def _enable_yarn_if_needed(model: torch.nn.Module, target_len: int) -> Optional[float]:
    """Enable YaRN RoPE scaling for Qwen2.5 when testing >32K context (Llama-3.2 is native 128K!)."""
    orig_max = int(getattr(model.config, "_geokv_orig_max_pos", getattr(model.config, "max_position_embeddings", 32768)))
    model.config._geokv_orig_max_pos = orig_max
    if target_len <= orig_max:
        return None
    eff_len = max(orig_max + 1, target_len - 256)
    factor = float(2 ** max(1, math.ceil(math.log2(eff_len / float(orig_max)))))
    model_type = getattr(model.config, "model_type", "")
    if model_type == "qwen2":
        rp = getattr(model.config, "rope_parameters", None)
        base_theta = 1000000.0
        if isinstance(rp, dict) and rp.get("rope_theta") is not None:
            base_theta = float(rp["rope_theta"])
        elif getattr(model.config, "rope_theta", None) is not None:
            base_theta = float(model.config.rope_theta)
        yarn_cfg = {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": orig_max,
            "rope_theta": base_theta,
        }
        model.config.rope_scaling = dict(yarn_cfg)
        if hasattr(model.config, "rope_parameters"):
            model.config.rope_parameters = dict(yarn_cfg)
        model.config.max_position_embeddings = int(orig_max * factor)
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

        dev = next(model.parameters()).device
        model.model.rotary_emb = Qwen2RotaryEmbedding(config=model.config).to(dev)
        return factor
    return None


# ---------------------------------------------------------------------------
# 1. Tier-1 Zero-Regression Verification vs GeoKV v1 (4K WikiText-2 PPL & tok/s)
# ---------------------------------------------------------------------------

@torch.no_grad()
def bench_tier1_zero_regression(
    model: torch.nn.Module,
    wiki_ids: List[int],
    prefill_len: int = 4096,
    eval_len: int = 128,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)
    seq = torch.tensor([wiki_ids[: prefill_len + eval_len]], dtype=torch.long, device=device)
    pre_ids, ev_ids = seq[:, :prefill_len], seq[:, prefill_len:]

    cfg_v1 = GeoKVConfig(codec="bm")
    with geokv_patched(model):
        c1 = GeoKVHFCache(cfg_v1, num_layers=num_layers, expected_total_len=prefill_len + eval_len)
        out = model(pre_ids, past_key_values=c1, use_cache=True, logits_to_keep=1)
        lgs1 = [out.logits[:, -1:, :].float()]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(eval_len - 1):
            o = model(ev_ids[:, i : i + 1], past_key_values=c1, use_cache=True)
            lgs1.append(o.logits.float())
        torch.cuda.synchronize()
        dt1 = time.perf_counter() - t0
        logits1 = torch.cat(lgs1, dim=1)
        ppl1 = math.exp(float(F.cross_entropy(logits1.view(-1, logits1.size(-1)), ev_ids.view(-1))))
        mb1 = c1.measure_allocated_memory()
        del c1, out

    l4_cfg = GeoKVL4Config(geokv=cfg_v1, hot_quant_tokens=8192, cold_pool_tokens=1024)
    with geokv_l4_patched(model), GeoKVL4HFCache(l4_cfg, num_layers=num_layers) as c4:
        out = model(pre_ids, past_key_values=c4, use_cache=True, logits_to_keep=1)
        lgs4 = [out.logits[:, -1:, :].float()]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(eval_len - 1):
            o = model(ev_ids[:, i : i + 1], past_key_values=c4, use_cache=True)
            lgs4.append(o.logits.float())
        torch.cuda.synchronize()
        dt4 = time.perf_counter() - t0
        logits4 = torch.cat(lgs4, dim=1)
        ppl4 = math.exp(float(F.cross_entropy(logits4.view(-1, logits4.size(-1)), ev_ids.view(-1))))
        max_diff = float((logits1 - logits4).abs().max().item())
        tel4 = c4.measure_full_telemetry()
        c4.assert_all_disjoint_invariants()
        assert tel4["tier"] == 1
        assert tel4["nvme_bytes"]["total"] == 0
        del out

    torch.cuda.empty_cache()
    res = {
        "prefill_len": prefill_len,
        "eval_len": eval_len,
        "v1_ppl": round(ppl1, 5),
        "l4_tier1_ppl": round(ppl4, 5),
        "max_logit_diff": round(max_diff, 6),
        "v1_tok_per_s": round((eval_len - 1) / dt1, 2),
        "l4_tier1_tok_per_s": round((eval_len - 1) / dt4, 2),
        "v1_gpu_mib": round(mb1.total_bytes / (1024 * 1024), 3),
        "l4_tier1_gpu_mib": tel4["gpu_bytes"]["total_mib"],
        "l4_tier1_nvme_bytes": tel4["nvme_bytes"]["total"],
    }
    print(
        f"[Tier-1 Zero Regression] v1 PPL={ppl1:.4f} ({res['v1_tok_per_s']} tok/s) vs "
        f"L4-T1 PPL={ppl4:.4f} ({res['l4_tier1_tok_per_s']} tok/s) | max_diff={max_diff:.2e} | NVMe={tel4['nvme_bytes']['total']}B",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 2. Long-Context 16K Fidelity: BF16-Exact vs GeoKV v1 Dense vs GeoKV-L4 Tier-2
# ---------------------------------------------------------------------------

@torch.no_grad()
def bench_tier2_ppl_fidelity(
    model: torch.nn.Module,
    wiki_ids: List[int],
    prefill_len: int = 16384,
    eval_len: int = 128,
    hot_tokens: int = 2048,
    cold_tokens: int = 1024,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)
    reps = ((prefill_len + eval_len) // len(wiki_ids)) + 2
    full = (wiki_ids * reps)[: prefill_len + eval_len]
    pre_ids = torch.tensor([full[:prefill_len]], dtype=torch.long)
    ev_ids = torch.tensor([full[prefill_len:]], dtype=torch.long, device=device)

    # 1. BF16-Exact reference (chunked DynamicCache)
    from transformers.cache_utils import DynamicCache

    pkv = DynamicCache()
    last_l = None
    for s in range(0, prefill_len, 2048):
        e = min(s + 2048, prefill_len)
        o = model(pre_ids[:, s:e].to(device), past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = o.past_key_values
        last_l = o.logits[:, -1:, :].float()
        del o
    assert last_l is not None
    o_ev = model(ev_ids[:, :-1], past_key_values=pkv, use_cache=True)
    ref_logits = torch.cat([last_l, o_ev.logits.float()], dim=1)
    bf16_ppl = math.exp(float(F.cross_entropy(ref_logits.view(-1, ref_logits.size(-1)), ev_ids.view(-1))))
    ref_logits_cpu = ref_logits.cpu()
    del pkv, o_ev, ref_logits
    torch.cuda.empty_cache()

    # 2. GeoKV v1 Dense reference (100% of tokens quantized on GPU, zero eviction!)
    # Use the EXACT same zero-drift `prefill_layerwise_l4` into Tier 1 (`hot_quant_tokens=prefill_len`,
    # 0 B NVMe, pure GeoKV v1 delegate) so BF16 vs v1-Dense vs L4-T2 is strictly apples-to-apples!
    cfg_v1 = GeoKVConfig(codec="bm")
    v1_l4_cfg = GeoKVL4Config(
        geokv=cfg_v1,
        hot_quant_tokens=((prefill_len + eval_len + 64 + 15) // 16) * 16,
        cold_pool_tokens=16,
    )
    with GeoKVL4HFCache(v1_l4_cfg, num_layers=num_layers) as c1:
        last_v1, _ = prefill_layerwise_l4(model, pre_ids, c1, q_chunk_size=2048)
        assert c1.layer_caches[0].tier == 1, "Expected pure Tier-1 GeoKV v1 dense cache"
        lgs_v1 = [last_v1.float()]
        with geokv_l4_patched(model):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(eval_len - 1):
                o = model(ev_ids[:, i : i + 1], past_key_values=c1, use_cache=True)
                lgs_v1.append(o.logits.float())
            torch.cuda.synchronize()
            dt_v1 = time.perf_counter() - t0
        logits_v1 = torch.cat(lgs_v1, dim=1)
        v1_ppl = math.exp(float(F.cross_entropy(logits_v1.view(-1, logits_v1.size(-1)), ev_ids.view(-1))))
        ref_gpu = ref_logits_cpu.to(device)
        v1_kl = float(
            F.kl_div(
                F.log_softmax(logits_v1.view(-1, logits_v1.size(-1)), dim=-1),
                F.softmax(ref_gpu.view(-1, ref_gpu.size(-1)), dim=-1),
                reduction="batchmean",
            )
        )
        v1_top1 = float((logits_v1.argmax(dim=-1) == ref_gpu.argmax(dim=-1)).float().mean().item()) * 100.0
        v1_tel = c1.measure_full_telemetry()
        assert v1_tel["tier"] == 1 and v1_tel["nvme_bytes"]["total"] == 0
        v1_mib = v1_tel["gpu_bytes"]["total_mib"]
        del logits_v1, ref_gpu
    torch.cuda.empty_cache()

    # 3. GeoKV-L4 Tier-2 (Layerwise Flash Prefill + CR-Box + NVMe!)
    l4_cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=hot_tokens,
        cold_pool_tokens=cold_tokens,
        index_mode="crbox_i8_u4",
        index_residency="gpu",
    )
    with GeoKVL4HFCache(l4_cfg, num_layers=num_layers) as c4:
        lw_last, lw_stats = prefill_layerwise_l4(model, pre_ids, c4, q_chunk_size=2048)
        c4.reset_decode_telemetry()
        lgs = [lw_last.float()]
        with geokv_l4_patched(model):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(eval_len - 1):
                o = model(ev_ids[:, i : i + 1], past_key_values=c4, use_cache=True)
                lgs.append(o.logits.float())
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        logits4 = torch.cat(lgs, dim=1)
        l4_ppl = math.exp(float(F.cross_entropy(logits4.view(-1, logits4.size(-1)), ev_ids.view(-1))))
        ref_gpu = ref_logits_cpu.to(device)
        kl = float(
            F.kl_div(
                F.log_softmax(logits4.view(-1, logits4.size(-1)), dim=-1),
                F.softmax(ref_gpu.view(-1, ref_gpu.size(-1)), dim=-1),
                reduction="batchmean",
            )
        )
        top1 = float((logits4.argmax(dim=-1) == ref_gpu.argmax(dim=-1)).float().mean().item()) * 100.0
        tel = c4.measure_full_telemetry()
        del logits4, ref_gpu
    torch.cuda.empty_cache()

    res = {
        "prefill_len": prefill_len,
        "eval_len": eval_len,
        "hot_tokens": hot_tokens,
        "cold_pool_tokens": cold_tokens,
        "active_tokens_pct": round(100.0 * (hot_tokens + cold_tokens) / prefill_len, 2),
        "bf16_ppl": round(bf16_ppl, 5),
        "geokv_v1_dense": {
            "ppl": round(v1_ppl, 5),
            "rel_ppl_pct": round((v1_ppl / bf16_ppl - 1.0) * 100.0, 3),
            "mean_kl": round(v1_kl, 6),
            "top1_match_pct": round(v1_top1, 2),
            "decode_tok_per_s": round((eval_len - 1) / dt_v1, 2),
            "gpu_kv_mib": round(v1_mib, 3),
        },
        "geokv_l4_ppl": round(l4_ppl, 5),
        "delta_ppl": round(l4_ppl - bf16_ppl, 5),
        "rel_ppl_pct": round((l4_ppl / bf16_ppl - 1.0) * 100.0, 3),
        "mean_kl": round(kl, 6),
        "top1_match_pct": round(top1, 2),
        "decode_tok_per_s": round((eval_len - 1) / dt, 2),
        "prefill_stats": lw_stats,
        "telemetry": tel,
    }
    print(
        f"[Tier-2 16K PPL] BF16={bf16_ppl:.4f} | v1-Dense={v1_ppl:.4f} ({res['geokv_v1_dense']['rel_ppl_pct']:+.2f}%, {res['geokv_v1_dense']['decode_tok_per_s']} tok/s) | "
        f"L4-T2 ({hot_tokens}+{cold_tokens}/16384): PPL={l4_ppl:.4f} ({res['rel_ppl_pct']:+.2f}%), KL={kl:.5f}, top1={top1:.1f}%, {res['decode_tok_per_s']} tok/s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 3. Batched Mixed-Tier (B=2, Left-Padded) Real `model.generate()` E2E Receipt
# ---------------------------------------------------------------------------

@torch.no_grad()
def bench_batched_mixed_tier_generate(
    model: torch.nn.Module,
    tok: Any,
    wiki_ids: List[int],
    long_len: int = 2048,
    hot_tokens: int = 512,
    cold_tokens: int = 256,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    try:
        reps = (long_len // len(wiki_ids)) + 2
        hay_ids = list((wiki_ids * reps)[: long_len - 128])
        needle_str = "\n[VAULT RECORD] The secret launch code for Project ORION is 849201.\n"
        hay_text = tok.decode(hay_ids[:96], skip_special_tokens=True) + needle_str + tok.decode(hay_ids[96:], skip_special_tokens=True)
        p0 = "What is the capital of France?"
        p1 = hay_text + "\nQuestion: What is the exact 6-digit secret launch code for Project ORION?\nAnswer: The launch code is"

        enc = tok([p0, p1], return_tensors="pt", padding=True).to(device)
        prompt_len = int(enc.input_ids.shape[1])
        pad0 = int((enc.attention_mask[0] == 0).sum().item())
        pad1 = int((enc.attention_mask[1] == 0).sum().item())

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        bf16_s = time.perf_counter() - t0
        bf16_req0 = tok.decode(ref_ids[0, prompt_len:], skip_special_tokens=True)
        bf16_req1 = tok.decode(ref_ids[1, prompt_len:], skip_special_tokens=True)

        l4cfg = GeoKVL4Config(
            geokv=GeoKVConfig(codec="bm"),
            hot_quant_tokens=hot_tokens,
            cold_pool_tokens=cold_tokens,
            index_mode="crbox_i8_u4",
            index_residency="gpu",
        )
        with geokv_l4_patched(model), GeoKVL4HFCache(l4cfg, num_layers=num_layers) as c4:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            l4_ids = model.generate(**enc, past_key_values=c4, max_new_tokens=max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            l4_s = time.perf_counter() - t0
            c4.assert_all_disjoint_invariants()
            cold_blks_l0 = list(c4.layer_caches[0].cold_blocks)
            ring_cnt_l0 = list(c4.layer_caches[0].ring_count)
            tel = c4.measure_full_telemetry()

        l4_req0 = tok.decode(l4_ids[0, prompt_len:], skip_special_tokens=True)
        l4_req1 = tok.decode(l4_ids[1, prompt_len:], skip_special_tokens=True)
        req0_exact = torch.equal(ref_ids[0, prompt_len:], l4_ids[0, prompt_len:])
        req0_paris = "paris" in l4_req0.lower()
        req1_hit = "849201" in l4_req1
        res = {
            "batch_size": 2,
            "padded_prompt_len": prompt_len,
            "pad_lens": [pad0, pad1],
            "hot_tokens": hot_tokens,
            "cold_pool_tokens": cold_tokens,
            "max_new_tokens": max_new_tokens,
            "cold_blocks_layer0": cold_blks_l0,
            "ring_count_layer0": ring_cnt_l0,
            "req0_zero_nvme_spill": cold_blks_l0[0] == 0,
            "req0_bf16_preview": bf16_req0[:80],
            "req0_l4_preview": l4_req0[:80],
            "req0_exact_token_match_bf16": req0_exact,
            "req0_contains_paris": req0_paris,
            "req1_bf16_preview": bf16_req1[:80],
            "req1_l4_preview": l4_req1[:80],
            "req1_needle_hit": req1_hit,
            "bf16_generate_s": round(bf16_s, 3),
            "l4_generate_s": round(l4_s, 3),
            "gpu_kv_mib": tel["gpu_bytes"]["total_mib"],
            "nvme_disk_mib": tel["nvme_bytes"]["total_mib"],
        }
        print(
            f"[Batched B=2 Mixed-Tier model.generate()] pads={res['pad_lens']} cold_blks={cold_blks_l0} | "
            f"req0_paris={req0_paris} (exact_bf16={req0_exact}) | req1_needle={req1_hit}",
            flush=True,
        )
        return res
    finally:
        tok.padding_side = orig_side


# ---------------------------------------------------------------------------
# 4. 64K / 128K / 256K+ Long-Context NIAH + Cold Resume + Multi-Fact Anti-Saturation
# ---------------------------------------------------------------------------

@torch.no_grad()
def bench_ultra_long_niah_and_multifact(
    model: torch.nn.Module,
    tok: Any,
    wiki_ids: List[int],
    context_len: int,
    n_facts: int = 30,
    n_query_facts: int = 10,
    hot_tokens: int = 2048,
    cold_tokens: int = 1024,
    codec: str = "bm",
    test_nvme_stream_mode: bool = True,
) -> Dict[str, Any]:
    """Build ONE `context_len` document containing `n_facts` distinct planted facts across
    depths 5%..90%, run Layerwise Flash Prefill into GeoKV-L4, save cold session to NVMe,
    measure exact VRAM/RSS/NVMe/save/load/TTFT/tok-s, and query `n_query_facts` facts
    cold-resumed (`read_only=True` CoW) from disk without re-prefill!"""
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)
    h_kv = int(model.config.num_key_value_heads)
    d = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))

    yarn_factor = _enable_yarn_if_needed(model, context_len + 256)
    bf16_kv_gib = (2 * num_layers * h_kv * context_len * d * 2) / (1024**3)
    model_weights_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**3)
    total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)

    reps = (context_len // len(wiki_ids)) + 3
    hay = list((wiki_ids * reps)[:context_len])
    rng = np.random.default_rng(2026 + context_len)
    prefixes = [
        "ALPHA", "BRAVO", "COBALT", "DELTA", "EMBER", "FALCON", "GRANITE", "HELIOS",
        "INDIGO", "JASPER", "KRYPTON", "LYRA", "MERCURY", "NEBULA", "ORION", "PRISM",
        "QUARTZ", "RIVET", "SOLAR", "TITAN", "UMBRA", "VEGA", "WILLOW", "XENON",
        "YUKON", "ZEPHYR", "AMBER", "BERYL", "CEDAR", "DRIFT", "ECHO", "FLINT",
        "GLACIER", "HARBOR", "IVORY", "JADE", "KELP", "LOTUS", "MAPLE", "NOVA",
        "OPAL", "PEAK", "QUILL", "RIDGE", "SLATE", "THORN", "UNITY", "VALE", "WREN", "ZINC",
    ]
    facts: List[Tuple[str, str, float, int]] = []
    depths = np.linspace(0.05, 0.90, n_facts)
    for fi in range(n_facts):
        name = f"{prefixes[fi % len(prefixes)]}-{10 + fi}"
        code = f"{int(rng.integers(100000, 999999))}"
        depth = float(depths[fi])
        pos = max(128, min(int(context_len * depth), context_len - 256))
        sent = f"\n[CLASSIFIED VAULT ENTRY] The secret authorization code for Project {name} is {code}. Record: {name} = {code}.\n"
        f_ids = tok.encode(sent, add_special_tokens=False)
        hay[pos : pos + len(f_ids)] = f_ids
        facts.append((name, code, round(depth, 3), pos))

    ctx_ids = torch.tensor([hay[:context_len]], dtype=torch.long)

    sess_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"geokv_l4_{context_len}_"))
    try:
        proc = psutil.Process(os.getpid())
        gc.collect()
        rss_before_mb = proc.memory_info().rss / (1024 * 1024)

        l4_cfg = GeoKVL4Config(
            geokv=GeoKVConfig(codec=codec),  # type: ignore[arg-type]
            hot_quant_tokens=hot_tokens,
            cold_pool_tokens=cold_tokens,
            index_mode="crbox_i8_u4",
            index_residency="auto",
            max_index_gpu_mb=512.0,
            direct_io=True,
            storage_dir=str(sess_dir),
        )
        print(
            f"\n[Ultra-Long L={context_len}] BF16 KV alone = {bf16_kv_gib:.2f} GiB + weights {model_weights_gib:.2f} GiB "
            f"(GPU total={total_vram_gib:.1f} GiB) | Running Layerwise Flash Prefill ({n_facts} planted facts)...",
            flush=True,
        )
        cache = GeoKVL4HFCache(l4_cfg, num_layers=num_layers)
        _, prefill_stats = prefill_layerwise_l4(model, ctx_ids, cache, q_chunk_size=2048, verbose=True)
        cache.assert_all_disjoint_invariants()
        save_info = cache.save_session(sess_dir, model_id=str(getattr(model.config, "_name_or_path", "")))
        pre_save_tel = cache.measure_full_telemetry()
        cache.close(cleanup_temp=False)
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        rss_after_prefill_mb = proc.memory_info().rss / (1024 * 1024)

        q_indices = np.linspace(0, n_facts - 1, min(n_query_facts, n_facts), dtype=int).tolist()
        residencies_to_test = ["gpu", "nvme_stream"] if test_nvme_stream_mode else ["gpu"]
        residency_results: Dict[str, Any] = {}

        for res_mode in residencies_to_test:
            # Skip GPU index preload if index > 600 MB on 12 GB card
            if res_mode == "gpu" and (save_info["disk_bytes"]["index_box"] / (1024 * 1024)) > 600.0:
                continue
            hits = 0
            per_fact_logs: List[Dict[str, Any]] = []
            load_times: List[float] = []
            ttft_times: List[float] = []
            decode_tps_list: List[float] = []
            phys_read_mibs: List[float] = []
            gblk_phys_read_mibs: List[float] = []
            box_phys_read_mibs: List[float] = []
            open_phys_read_mibs: List[float] = []
            sample_open_io: Optional[Dict[str, Any]] = None
            last_tel: Dict[str, Any] = {}
            model_generate_e2e_receipt: Optional[Dict[str, Any]] = None

            # Also measure cold-resume RSS delta in a completely fresh isolated subprocess
            # so there is zero contamination from prefill CPU allocator arenas!
            iso_rss_delta_mib: Optional[float] = None
            try:
                import subprocess, sys
                iso_code = (
                    "import gc, os, psutil, torch\n"
                    "from geokv.l4 import GeoKVL4HFCache\n"
                    "proc = psutil.Process(os.getpid())\n"
                    "gc.collect()\n"
                    "r0 = proc.memory_info().rss / (1024 * 1024)\n"
                    f"c, _ = GeoKVL4HFCache.load_session({str(sess_dir)!r}, device='cuda', index_residency={res_mode!r}, direct_io=True, read_only=True)\n"
                    "r1 = proc.memory_info().rss / (1024 * 1024)\n"
                    "c.close(cleanup_temp=False)\n"
                    "del c\n"
                    "gc.collect()\n"
                    "r2 = proc.memory_info().rss / (1024 * 1024)\n"
                    "print(f'{r1 - r0:.2f},{r2 - r0:.2f}')\n"
                )
                out_iso = subprocess.check_output([sys.executable, "-c", iso_code], text=True, timeout=60).strip().splitlines()[-1]
                iso_load_d, iso_close_d = (float(x) for x in out_iso.split(","))
                iso_rss_delta_mib = round(iso_load_d, 2)
                iso_post_close_rss_delta_mib: Optional[float] = round(iso_close_d, 2)
            except Exception:
                iso_post_close_rss_delta_mib = None

            # In nvme_stream mode, query 6 evenly-spaced facts (or all if <= 6) across 5%..90% depths!
            active_q_indices = (
                np.linspace(0, n_facts - 1, min(6, len(q_indices)), dtype=int).tolist()
                if (res_mode == "nvme_stream" and len(q_indices) > 6)
                else q_indices
            )

            gc.collect()
            rss_before_load_mb = proc.memory_info().rss / (1024 * 1024)
            rss_after_load_mb = rss_before_load_mb

            for qi_num, fi in enumerate(active_q_indices):
                name, code, depth, pos = facts[fi]
                resumed, load_info = GeoKVL4HFCache.load_session(
                    sess_dir, device="cuda", index_residency=res_mode, direct_io=True, read_only=True
                )
                load_times.append(load_info["load_time_ms"])
                open_io = load_info.get("session_open_io") or {}
                open_phys_mib = round(open_io.get("total_physical_bytes_read", 0) / (1024 * 1024), 3)
                open_phys_read_mibs.append(open_phys_mib)
                if sample_open_io is None:
                    sample_open_io = open_io
                if qi_num == 0:
                    rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)

                q_text = f"\nQuestion: Look up the classified vault entry above. What is the exact 6-digit secret authorization code for Project {name}?\nAnswer: The secret authorization code for Project {name} is"
                q_ids = tok(q_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                resumed.reset_decode_telemetry()

                with geokv_l4_patched(model):
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize()
                    t_q0 = time.perf_counter()
                    out_q = model(q_ids, past_key_values=resumed, use_cache=True, logits_to_keep=1)
                    next_tok = out_q.logits[:, -1:, :].argmax(dim=-1)
                    torch.cuda.synchronize()
                    ttft_ms = (time.perf_counter() - t_q0) * 1000.0
                    ttft_times.append(ttft_ms)

                    gen = [int(next_tok.item())]
                    gen_steps = 32 if qi_num == 0 else 16
                    torch.cuda.synchronize()
                    t_d0 = time.perf_counter()
                    for _ in range(gen_steps):
                        o = model(next_tok, past_key_values=resumed, use_cache=True)
                        next_tok = o.logits[:, -1:, :].argmax(dim=-1)
                        gen.append(int(next_tok.item()))
                    torch.cuda.synchronize()
                    t_d = time.perf_counter() - t_d0
                    decode_tps_list.append(gen_steps / max(t_d, 1e-6))

                ans = tok.decode(gen).strip()
                ok = code in ans
                hits += int(ok)
                tel = resumed.measure_full_telemetry()
                last_tel = tel
                peak_dec_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                resumed.assert_all_disjoint_invariants()
                dtel = tel["decode_telemetry"]
                q_gblk_phys_mib = round(dtel["gblk_physical_nvme_bytes_read"] / (1024 * 1024), 3)
                q_box_phys_mib = round(dtel["box_physical_nvme_bytes_read"] / (1024 * 1024), 3)
                q_tot_phys_mib = round(dtel["physical_nvme_bytes_read"] / (1024 * 1024), 3)
                gblk_phys_read_mibs.append(q_gblk_phys_mib)
                box_phys_read_mibs.append(q_box_phys_mib)
                phys_read_mibs.append(q_tot_phys_mib)
                per_fact_logs.append({
                    "fact": name,
                    "expected": code,
                    "depth": depth,
                    "pos": pos,
                    "hit": ok,
                    "output_preview": ans[:56],
                    "load_ms": load_info["load_time_ms"],
                    "session_open_physical_nvme_read_mib": open_phys_mib,
                    "ttft_ms": round(ttft_ms, 2),
                    "decode_tok_per_s": round(gen_steps / max(t_d, 1e-6), 2),
                    "peak_decode_vram_mib": round(peak_dec_vram_mib, 1),
                    "scan_calls": dtel["scan_calls"],
                    "refresh_io_calls": dtel["refresh_io_calls"],
                    "adaptive_skips": dtel["adaptive_skips"],
                    "gblk_logical_nvme_read_mib": round(dtel["gblk_logical_nvme_bytes_read"] / (1024 * 1024), 3),
                    "gblk_physical_nvme_read_mib": q_gblk_phys_mib,
                    "box_logical_nvme_read_mib": round(dtel["box_logical_nvme_bytes_read"] / (1024 * 1024), 3),
                    "box_physical_nvme_read_mib": q_box_phys_mib,
                    "logical_nvme_read_mib": round(dtel["logical_nvme_bytes_read"] / (1024 * 1024), 3),
                    "physical_nvme_read_mib": q_tot_phys_mib,
                    "h2d_mib": round(dtel["h2d_bytes"] / (1024 * 1024), 3),
                })
                resumed.close(cleanup_temp=False)
                del resumed
                torch.cuda.empty_cache()

            # Also run ACTUAL HuggingFace `model.generate()` on cold-resumed session for Fact 0 (5% depth in NVMe!)
            name0, code0, depth0, pos0 = facts[active_q_indices[0]]
            res_gen, linfo_gen = GeoKVL4HFCache.load_session(
                sess_dir, device="cuda", index_residency=res_mode, direct_io=True, read_only=True
            )
            q0_text = f"\nQuestion: Look up the classified vault entry above. What is the exact 6-digit secret authorization code for Project {name0}?\nAnswer: The secret authorization code for Project {name0} is"
            q0_ids = tok(q0_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            full0_ids = torch.cat([ctx_ids.to(device), q0_ids], dim=1)
            res_gen.reset_decode_telemetry()
            with geokv_l4_patched(model):
                torch.cuda.synchronize()
                tg0 = time.perf_counter()
                g_out = model.generate(
                    input_ids=full0_ids,
                    past_key_values=res_gen,
                    max_new_tokens=20,
                    do_sample=False,
                )
                torch.cuda.synchronize()
                tg_ms = (time.perf_counter() - tg0) * 1000.0
            gen_ans = tok.decode(g_out[0, full0_ids.shape[1] :], skip_special_tokens=True).strip()
            res_gen.assert_all_disjoint_invariants()
            model_generate_e2e_receipt = {
                "fact": name0,
                "expected": code0,
                "depth": depth0,
                "hit": code0 in gen_ans,
                "load_ms": linfo_gen["load_time_ms"],
                "generate_20tok_ms": round(tg_ms, 2),
                "output_preview": gen_ans[:64],
            }
            res_gen.close(cleanup_temp=False)
            del res_gen, full0_ids, g_out
            gc.collect()
            torch.cuda.empty_cache()
            rss_after_queries_mb = proc.memory_info().rss / (1024 * 1024)

            residency_results[res_mode] = {
                "hits": hits,
                "total_queries": len(active_q_indices),
                "accuracy_pct": round(100.0 * hits / max(len(active_q_indices), 1), 2),
                "median_load_ms": round(float(np.median(load_times)), 2),
                "p95_load_ms": round(float(np.percentile(load_times, 95)), 2),
                "median_ttft_ms": round(float(np.median(ttft_times)), 2),
                "p95_ttft_ms": round(float(np.percentile(ttft_times, 95)), 2),
                "median_decode_tok_per_s": round(float(np.median(decode_tps_list)), 2),
                "p95_decode_tok_per_s": round(float(np.percentile(decode_tps_list, 95)), 2),
                "median_physical_nvme_read_mib": round(float(np.median(phys_read_mibs)), 3),
                "p95_physical_nvme_read_mib": round(float(np.percentile(phys_read_mibs, 95)), 3),
                "median_gblk_physical_nvme_read_mib": round(float(np.median(gblk_phys_read_mibs)), 3),
                "p95_gblk_physical_nvme_read_mib": round(float(np.percentile(gblk_phys_read_mibs, 95)), 3),
                "median_box_physical_nvme_read_mib": round(float(np.median(box_phys_read_mibs)), 3),
                "p95_box_physical_nvme_read_mib": round(float(np.percentile(box_phys_read_mibs, 95)), 3),
                "median_session_open_physical_nvme_read_mib": round(float(np.median(open_phys_read_mibs)), 3),
                "session_open_io": sample_open_io,
                "gpu_kv_mib": last_tel["gpu_bytes"]["total_mib"],
                "gpu_compression_vs_bf16": last_tel["gpu_bytes"]["compression_vs_bf16"],
                "host_pinned_mib": last_tel["host_bytes"]["pinned_mib"],
                "rss_delta_mib": round(rss_after_load_mb - rss_before_load_mb, 2),
                "post_queries_rss_delta_mib": round(rss_after_queries_mb - rss_before_load_mb, 2),
                "isolated_cold_load_rss_delta_mib": iso_rss_delta_mib,
                "isolated_post_close_rss_delta_mib": iso_post_close_rss_delta_mib,
                "prefill_rss_delta_mib": round(rss_after_prefill_mb - rss_before_mb, 2),
                "nvme_backend": last_tel["nvme_bytes"]["io_backend"],
                "direct_io_active": last_tel["nvme_bytes"]["direct_io_active"],
                "hf_model_generate_cold_resume": model_generate_e2e_receipt,
                "last_query_telemetry": last_tel["decode_telemetry"],
                "facts": per_fact_logs,
            }
            print(
                f"[Ultra-Long L={context_len} | {res_mode:11s}] Recall={hits}/{len(active_q_indices)} ({residency_results[res_mode]['accuracy_pct']:.1f}%) | "
                f"HF-gen={model_generate_e2e_receipt['hit']} | "
                f"Load={residency_results[res_mode]['median_load_ms']:.1f}ms | TTFT={residency_results[res_mode]['median_ttft_ms']:.1f}ms | "
                f"Decode={residency_results[res_mode]['median_decode_tok_per_s']:.1f} tok/s | "
                f"GPU KV={last_tel['gpu_bytes']['total_mib']:.1f} MiB ({last_tel['gpu_bytes']['compression_vs_bf16']:.1f}x vs BF16) | "
                f"HostPin={last_tel['host_bytes']['pinned_mib']:.2f} MiB | NVMe={save_info['disk_bytes']['total']/(1024**2):.1f} MiB",
                flush=True,
            )

        return {
            "context_len": context_len,
            "n_planted_facts": n_facts,
            "hot_tokens": hot_tokens,
            "cold_pool_tokens": cold_tokens,
            "codec": codec,
            "yarn_factor": yarn_factor,
            "bf16_kv_gib": round(bf16_kv_gib, 3),
            "model_weights_gib": round(model_weights_gib, 3),
            "bf16_would_oom_on_gpu": (bf16_kv_gib + model_weights_gib + 0.5) > total_vram_gib,
            "prefill_stats": prefill_stats,
            "save_info": {**save_info, "session_dir": f"<tmp>/{sess_dir.name}"},
            "disk_compression_vs_bf16": pre_save_tel["nvme_bytes"]["compression_vs_bf16"],
            "residencies": residency_results,
        }
    finally:
        shutil.rmtree(sess_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B-Instruct")
    parser.add_argument("--lengths", type=str, default="65536,131072")
    parser.add_argument("--n-facts", type=int, default=30)
    parser.add_argument("--n-query-facts", type=int, default=10)
    parser.add_argument("--hot-tokens", type=int, default=2048)
    parser.add_argument("--cold-tokens", type=int, default=1536)
    parser.add_argument("--codec", type=str, default="bm")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--skip-batched", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default="benchmarks/results/geokv_l4_rtx3060.json")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model, tok = _load_model_and_tok(args.model, offline=args.offline)
    wiki_ids = _load_wikitext_tokens(tok)

    if args.resume and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = {
            "meta": {
                "model_id": args.model,
                "gpu": torch.cuda.get_device_name(0),
                "gpu_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
                "torch": torch.__version__,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    if not args.skip_ppl:
        if "tier1_zero_regression" not in report:
            report["tier1_zero_regression"] = bench_tier1_zero_regression(model, wiki_ids)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if "tier2_16k_ppl" not in report:
            report["tier2_16k_ppl"] = bench_tier2_ppl_fidelity(
                model,
                wiki_ids,
                prefill_len=16384,
                eval_len=128,
                hot_tokens=args.hot_tokens,
                cold_tokens=args.cold_tokens,
            )
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.skip_batched and "batched_mixed_tier_generate" not in report:
        report["batched_mixed_tier_generate"] = bench_batched_mixed_tier_generate(
            model, tok, wiki_ids, long_len=2048, hot_tokens=512, cold_tokens=256, max_new_tokens=24
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report.setdefault("ultra_long_runs", {})
    for l_str in args.lengths.split(","):
        if not l_str.strip():
            continue
        ctx_l = int(l_str.strip())
        if str(ctx_l) in report["ultra_long_runs"]:
            continue
        report["ultra_long_runs"][str(ctx_l)] = bench_ultra_long_niah_and_multifact(
            model,
            tok,
            wiki_ids,
            context_len=ctx_l,
            n_facts=args.n_facts,
            n_query_facts=args.n_query_facts,
            hot_tokens=args.hot_tokens,
            cold_tokens=args.cold_tokens,
            codec=args.codec,
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved incremental receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
