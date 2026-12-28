"""Item #9 Diagnostic: Apples-to-Apples Qwen2.5-3B 64K Retrieval & Oracle Forced-Inclusion Analysis.

Runs IDENTICAL 65,536-token document, 30 planted facts, 10 queried facts (5%..90% depths),
seeds, and token budgets (`hot=2048, cold_pool=1536`) across FIVE controlled conditions:
  1. `bf16_exact`         : Exact 64K BF16 (DynamicCache, zero compression, zero pruning)
  2. `dense_geokv_bm`     : Dense 64K GPU GeoKV-BM (zero eviction, zero NVMe)
  3. `l4_gpu`             : GeoKV-L4 (`index_residency="gpu"`) using real runtime selector
  4. `l4_nvme_stream`     : GeoKV-L4 (`index_residency="nvme_stream"`) using real runtime selector
                            + exact per-(layer, head) block-ID parity vs `l4_gpu`
  5. `l4_oracle_swap1`    : Real runtime `l4_gpu` selector with ONE lowest-priority selected block
                            per (layer, head) swapped for the ground-truth answer block (`code_blk`)
  6. `l4_oracle_span`     : Same, swapping 1..2 blocks covering the exact `code` token span (in case
                            the 6-digit code crosses a B=16 block boundary)

Logs per query & per layer:
  - Ground-truth `target_blocks` (both `code_blk` and full `fact_blks`)
  - Target inclusion rate across layers/heads under normal selection vs oracle
  - Exact softmax attention mass placed on the answer block(s) during follow-up prompt ingestion
  - Exact selected block IDs per layer and `gpu` vs `nvme_stream` selector parity %

Usage:
    python benchmarks/bench_l4_oracle_diag.py --model Qwen/Qwen2.5-3B-Instruct \
        --context-len 65536 --n-facts 30 --n-query-facts 10 --offline \
        --out benchmarks/results/geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
import triton
from datasets import load_dataset
from transformers.cache_utils import DynamicCache

from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, _prefill_sdpa_memory_safe, geokv_patched
from geokv.l4 import GeoKVL4Config, GeoKVL4HFCache, geokv_l4_patched, prefill_layerwise_l4
from geokv.layerwise_prefill import prefill_layerwise_dense
import contextlib
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def _bf16_safe_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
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
def _bf16_safe_patched(model: torch.nn.Module):
    ALL_ATTENTION_FUNCTIONS["bf16_safe_diag"] = _bf16_safe_attn
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "bf16_safe_diag" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["bf16_safe_diag"] = sdpa_mask_fn
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "bf16_safe_diag" not in gm:
                gm["bf16_safe_diag"] = sdpa_mask_fn
    except ImportError:
        pass
    orig = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "bf16_safe_diag"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "bf16_safe_diag"
    try:
        yield
    finally:
        model.config._attn_implementation = orig
        if hasattr(base, "config"):
            base.config._attn_implementation = orig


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


def _enable_yarn_qwen2(model: torch.nn.Module, target_len: int) -> Optional[float]:
    orig_max = int(getattr(model.config, "max_position_embeddings", 32768))
    if target_len <= orig_max:
        return None
    factor = float(2 ** max(1, math.ceil(math.log2((target_len - 256) / float(orig_max)))))
    if getattr(model.config, "model_type", "") == "qwen2":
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


def _build_identical_document(
    tok: Any,
    wiki_ids: List[int],
    context_len: int,
    n_facts: int,
    n_query_facts: int,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], List[int]]:
    reps = (context_len // len(wiki_ids)) + 3
    hay = list((wiki_ids * reps)[:context_len])
    rng = np.random.default_rng(2026 + context_len)
    prefixes = [
        "ALPHA", "BRAVO", "COBALT", "DELTA", "EMBER", "FALCON", "GRANITE", "HELIOS",
        "INDIGO", "JASPER", "KRYPTON", "LYRA", "MERCURY", "NEBULA", "ORION", "PRISM",
        "QUARTZ", "RIVET", "SOLAR", "TITAN", "UMBRA", "VEGA", "WILLOW", "XENON",
        "YUKON", "ZEPHYR", "AMBER", "BERYL", "CEDAR", "DRIFT",
    ]
    facts: List[Dict[str, Any]] = []
    depths = np.linspace(0.05, 0.90, n_facts)
    for fi in range(n_facts):
        name = f"{prefixes[fi % len(prefixes)]}-{10 + fi}"
        code = f"{int(rng.integers(100000, 999999))}"
        depth = float(depths[fi])
        pos = max(128, min(int(context_len * depth), context_len - 256))
        prefix_part = f"\n[CLASSIFIED VAULT ENTRY] The secret authorization code for Project {name} is "
        mid_part = f"{code}. Record: {name} = "
        tail_part = f"{code}.\n"
        p_ids = tok.encode(prefix_part, add_special_tokens=False)
        c1_ids = tok.encode(code, add_special_tokens=False)
        full_sent = prefix_part + mid_part + tail_part
        f_ids = tok.encode(full_sent, add_special_tokens=False)
        hay[pos : pos + len(f_ids)] = f_ids
        code1_start = pos + len(p_ids)
        code1_end = code1_start + len(c1_ids)
        # Convert global token positions to Tier-2 cold block IDs (sink_size=4, B=16)
        code1_blk_start = max(0, (code1_start - 4) // 16)
        code1_blk_end = max(0, (code1_end - 1 - 4) // 16)
        fact_blk_start = max(0, (pos - 4) // 16)
        fact_blk_end = max(0, (pos + len(f_ids) - 1 - 4) // 16)
        facts.append({
            "idx": fi,
            "name": name,
            "code": code,
            "depth": round(depth, 3),
            "pos": pos,
            "end_pos": pos + len(f_ids),
            "primary_code_block": code1_blk_start,
            "code_span_blocks": list(range(code1_blk_start, code1_blk_end + 1)),
            "fact_span_blocks": list(range(fact_blk_start, fact_blk_end + 1)),
        })
    q_indices = np.linspace(0, n_facts - 1, min(n_query_facts, n_facts), dtype=int).tolist()
    return torch.tensor([hay[:context_len]], dtype=torch.long), facts, q_indices


def _make_query_ids(tok: Any, name: str, device: torch.device) -> torch.Tensor:
    q_text = (
        f"\nQuestion: Look up the classified vault entry above. "
        f"What is the exact 6-digit secret authorization code for Project {name}?\n"
        f"Answer: The secret authorization code for Project {name} is"
    )
    return tok(q_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.no_grad()
def _eval_bf16_exact_64k(
    model: torch.nn.Module,
    tok: Any,
    ctx_ids: torch.Tensor,
    facts: List[Dict[str, Any]],
    q_indices: List[int],
    gen_steps: int = 20,
) -> Dict[str, Any]:
    """Run exact BF16 64K once into DynamicCache, then evaluate all 10 identical queries
    by cropping DynamicCache back to `ctx_len` between queries (zero re-prefill!)."""
    device = next(model.parameters()).device
    ctx_len = int(ctx_ids.shape[1])
    gc.collect()
    torch.cuda.empty_cache()

    pkv = DynamicCache()
    try:
        with _bf16_safe_patched(model):
            for s in range(0, ctx_len, 2048):
                e = min(s + 2048, ctx_len)
                out = model(ctx_ids[:, s:e].to(device), past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv = out.past_key_values
                del out
                torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        del pkv
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": True, "hits": 0, "total": len(q_indices), "facts": []}

    hits = 0
    logs = []
    with _bf16_safe_patched(model):
        for fi in q_indices:
            f = facts[fi]
            q_ids = _make_query_ids(tok, f["name"], device)
            out_q = model(q_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            nt = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen = [int(nt.item())]
            for _ in range(gen_steps - 1):
                o = model(nt, past_key_values=pkv, use_cache=True)
                nt = o.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nt.item()))
            ans = tok.decode(gen, skip_special_tokens=True).strip()
            ok = f["code"] in ans
            hits += int(ok)
            logs.append({"fact": f["name"], "expected": f["code"], "depth": f["depth"], "hit": ok, "output": ans[:64]})
            # Crop DynamicCache cleanly back to exact `ctx_len` before next query!
            # transformers 5.27+ requires a negative delta (`-tokens_to_remove`).
            extra_toks = pkv.get_seq_length(0) - ctx_len
            if extra_toks > 0:
                try:
                    pkv.crop(-extra_toks)
                except ValueError:
                    pkv.crop(ctx_len)
            torch.cuda.empty_cache()

    del pkv
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Diag 64K | BF16-Exact     ] Recall={hits}/{len(q_indices)} ({100.0*hits/len(q_indices):.1f}%)", flush=True)
    return {
        "oom": False,
        "hits": hits,
        "total": len(q_indices),
        "accuracy_pct": round(100.0 * hits / len(q_indices), 2),
        "facts": logs,
    }


@torch.no_grad()
def _eval_dense_geokv_bm_64k(
    model: torch.nn.Module,
    tok: Any,
    ctx_ids: torch.Tensor,
    facts: List[Dict[str, Any]],
    q_indices: List[int],
    gen_steps: int = 20,
) -> Dict[str, Any]:
    """Run dense 64K GeoKV-BM via single-pass `prefill_layerwise_dense`, then evaluate all 10
    identical queries by snapshotting/restoring only the tiny mutable tail metadata (~4 MiB)."""
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)
    ctx_len = int(ctx_ids.shape[1])
    gc.collect()
    torch.cuda.empty_cache()

    cfg = GeoKVConfig(codec="bm", precond_mode="none")
    cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=ctx_len + 128)
    _, lw_stats = prefill_layerwise_dense(
        model, ctx_ids.to(device), cache, q_chunk_size=2048, expected_gen_tokens=128
    )
    # Snapshot mutable tail per layer so we can restore exact 64K state in <1 ms between queries!
    snaps = {}
    for li, lc in cache.layer_caches.items():
        snaps[li] = (
            lc.total_len,
            lc.quant_len,
            lc.local_len,
            lc.sink_len,
            lc.unquant_k.clone() if lc.unquant_k is not None else None,
            lc.unquant_v.clone() if lc.unquant_v is not None else None,
        )

    hits = 0
    logs = []
    with geokv_patched(model):
        for fi in q_indices:
            # Restore exact 64K cache state
            for li, lc in cache.layer_caches.items():
                tl, ql, ll, sl, uk, uv = snaps[li]
                lc.total_len = tl
                lc.quant_len = ql
                lc.local_len = ll
                lc.sink_len = sl
                if uk is not None and lc.unquant_k is not None:
                    lc.unquant_k.copy_(uk)
                if uv is not None and lc.unquant_v is not None:
                    lc.unquant_v.copy_(uv)
                lc._fast_plan = None
            cache._seen_tokens = ctx_len

            f = facts[fi]
            q_ids = _make_query_ids(tok, f["name"], device)
            out_q = model(q_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nt = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen = [int(nt.item())]
            for _ in range(gen_steps - 1):
                o = model(nt, past_key_values=cache, use_cache=True)
                nt = o.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nt.item()))
            ans = tok.decode(gen, skip_special_tokens=True).strip()
            ok = f["code"] in ans
            hits += int(ok)
            logs.append({"fact": f["name"], "expected": f["code"], "depth": f["depth"], "hit": ok, "output": ans[:64]})

    mb = cache.measure_allocated_memory()
    del cache, snaps
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Diag 64K | Dense GeoKV-BM ] Recall={hits}/{len(q_indices)} ({100.0*hits/len(q_indices):.1f}%) | "
        f"KV={mb.total_bytes/(1024**2):.1f}MiB ({mb.true_bits_per_elem:.2f}b)",
        flush=True,
    )
    return {
        "hits": hits,
        "total": len(q_indices),
        "accuracy_pct": round(100.0 * hits / len(q_indices), 2),
        "kv_mib": round(mb.total_bytes / (1024 * 1024), 2),
        "true_bits_per_elem": round(mb.true_bits_per_elem, 4),
        "prefill_stats": lw_stats,
        "facts": logs,
    }


def _instrument_l4_selector_and_attn_mass(
    cache: GeoKVL4HFCache,
    target_blocks: Sequence[int],
    force_blocks: Optional[Sequence[int]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Instrument every layer's real runtime `BoxIndexStore.select_topk_multiquery_cpu` and
    `update_eagp_scores` (or follow-up SDPA) to log exact selected block IDs, target inclusion,
    and exact softmax attention mass on `target_blocks`, optionally forcing `force_blocks` into
    the selected set by replacing the lowest-priority selected block(s)."""
    layer_logs: Dict[int, Dict[str, Any]] = {}
    target_set = set(int(b) for b in target_blocks)
    force_list = [int(b) for b in force_blocks] if force_blocks else []

    for l_idx, lc in cache.layer_caches.items():
        assert lc.box_store is not None
        orig_select = lc.box_store.select_topk_multiquery_cpu

        def _make_wrapped_select(li: int, orig_fn, layer_cache):
            def _wrapped(q_multi, k_select, sm_scale, **kw):
                sel_ids, sel_cnt, probe = orig_fn(q_multi, k_select, sm_scale, **kw)
                n_cold = layer_cache.cold_blocks[0]
                raw_per_head: List[List[int]] = []
                raw_hit_heads = 0
                for row in range(sel_ids.shape[0]):
                    cnt = int(sel_cnt[row])
                    ids_r = [int(sel_ids[row, j]) for j in range(cnt)]
                    raw_per_head.append(ids_r)
                    if target_set.issubset(set(ids_r)):
                        raw_hit_heads += 1
                raw_union = set().union(*raw_per_head) if raw_per_head else set()

                final_per_head = [list(r) for r in raw_per_head]
                if force_list:
                    for row in range(sel_ids.shape[0]):
                        cnt = int(sel_cnt[row])
                        if cnt == 0:
                            continue
                        ids_r = [int(sel_ids[row, j]) for j in range(cnt)]
                        # Swap lowest-priority tail slot(s) for any missing forced block(s) < n_cold
                        swap_pos = cnt - 1
                        for fb in force_list:
                            if 0 <= fb < n_cold and fb not in ids_r and swap_pos >= 0:
                                while swap_pos >= 0 and ids_r[swap_pos] in force_list:
                                    swap_pos -= 1
                                if swap_pos >= 0:
                                    ids_r[swap_pos] = fb
                                    swap_pos -= 1
                        for j, val in enumerate(ids_r):
                            sel_ids[row, j] = val
                        final_per_head[row] = ids_r

                # Also compute exact attention mass on target blocks right after unpack!
                layer_logs[li] = {
                    "n_cold": n_cold,
                    "raw_selected_by_head": raw_per_head,
                    "final_selected_by_head": final_per_head,
                    "raw_any_head_has_all_targets": bool(target_set.issubset(raw_union)),
                    "raw_any_head_has_primary": any(target_blocks[0] in r for r in raw_per_head),
                    "raw_heads_with_all_targets": raw_hit_heads,
                    "final_any_head_has_primary": any(target_blocks[0] in r for r in final_per_head),
                    "target_attn_mass_max_head_tok": 0.0,
                    "target_attn_mass_mean_last16": 0.0,
                }
                return sel_ids, sel_cnt, probe

            return _wrapped

        lc.box_store.select_topk_multiquery_cpu = _make_wrapped_select(l_idx, orig_select, lc)  # type: ignore[method-assign]

        # Wrap `update_eagp_scores` OR compute exact attention mass on `target_blocks` for every layer!
        orig_dequant = lc.dequantize_active_pool_bf16
        # Compute exact attention mass during follow-up by wrapping `refresh_cold_pool_multiquery`?
        # Even cleaner: hook `dequantize_active_pool_bf16` + capture `q_4d` from `refresh_cold_pool_multiquery`!
        orig_ref_mq = lc.refresh_cold_pool_multiquery
        q_holder: List[Tuple[torch.Tensor, float]] = []

        def _make_ref_mq(orig_fn, holder):
            def _wrap_mq(q_4d, sm_scale, eagp_seeds=None):
                holder.clear()
                holder.append((q_4d, float(sm_scale)))
                return orig_fn(q_4d, sm_scale, eagp_seeds=eagp_seeds)
            return _wrap_mq

        def _make_deq(li: int, orig_fn, layer_cache, holder):
            def _wrap_deq():
                k_act, v_act, max_t = orig_fn()
                if holder and li in layer_logs:
                    q_4d, sc = holder[0]
                    bs = layer_cache.l4_config.block_size
                    rc0 = layer_cache.ring_count[0]
                    cc0 = layer_cache._cold_active_counts[0]
                    if cc0 > 0:
                        parts_k = []
                        if layer_cache.sink_len > 0 and layer_cache.unquant_k is not None:
                            parts_k.append(layer_cache.unquant_k[:, :, : layer_cache.sink_len, :])
                        parts_k.append(k_act)
                        if layer_cache.local_len > 0 and layer_cache.unquant_k is not None:
                            parts_k.append(
                                layer_cache.unquant_k[
                                    :, :, layer_cache.sink_cap : layer_cache.sink_cap + layer_cache.local_len, :
                                ]
                            )
                        k_pre = torch.cat(parts_k, dim=2)
                        q_last = q_4d[:, :, -16:, :]
                        b, h_q, qt, d = q_last.shape
                        h_kv = layer_cache.num_kv_heads
                        g = h_q // h_kv
                        qb = q_last.to(torch.bfloat16).view(b, h_kv, g, qt, d)
                        kp = k_pre.to(torch.bfloat16).unsqueeze(2)
                        scores = torch.matmul(qb, kp.transpose(-1, -2)).float() * sc
                        probs = torch.softmax(scores, dim=-1)  # [1, H_kv, G, qt, L_pre]
                        c_off = layer_cache.sink_len + rc0 * bs
                        cold_p = probs[0, :, :, :, c_off : c_off + cc0 * bs].view(h_kv, g, qt, cc0, bs).sum(dim=-1)
                        # Sum mass across any resident slots matching target_set per KV head
                        max_mass = 0.0
                        mean_masses = []
                        for hi in range(h_kv):
                            res_ids = layer_cache._resident_cold_ids[hi]
                            t_slots = [s_i for s_i, bid in enumerate(res_ids) if bid in target_set]
                            if t_slots:
                                m_hi = cold_p[hi, :, :, t_slots].sum(dim=-1)  # [G, qt]
                                max_mass = max(max_mass, float(m_hi.max().item()))
                                mean_masses.append(float(m_hi.mean().item()))
                        layer_logs[li]["target_attn_mass_max_head_tok"] = round(max_mass, 5)
                        layer_logs[li]["target_attn_mass_mean_last16"] = round(
                            sum(mean_masses) / max(len(mean_masses), 1), 5
                        )
                return k_act, v_act, max_t
            return _wrap_deq

        lc.refresh_cold_pool_multiquery = _make_ref_mq(orig_ref_mq, q_holder)  # type: ignore[method-assign]
        lc.dequantize_active_pool_bf16 = _make_deq(l_idx, orig_dequant, lc, q_holder)  # type: ignore[method-assign]

    return layer_logs


@torch.no_grad()
def _eval_l4_condition(
    model: torch.nn.Module,
    tok: Any,
    sess_dir: pathlib.Path,
    facts: List[Dict[str, Any]],
    q_indices: List[int],
    residency: str,
    oracle_mode: str = "none",  # "none" | "swap1" | "span"
    gen_steps: int = 20,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    hits = 0
    per_query: List[Dict[str, Any]] = []
    # Also return raw per-query per-layer selected sets for gpu vs nvme_stream parity check!
    raw_selections: Dict[str, Dict[int, List[List[int]]]] = {}

    for fi in q_indices:
        f = facts[fi]
        resumed, load_info = GeoKVL4HFCache.load_session(
            sess_dir, device="cuda", index_residency=residency, direct_io=True, read_only=True
        )
        resumed.reset_decode_telemetry()
        target_blks = f["code_span_blocks"]
        if oracle_mode == "swap1":
            force_blks: Optional[Sequence[int]] = [f["primary_code_block"]]
        elif oracle_mode == "span":
            force_blks = f["code_span_blocks"]
        else:
            force_blks = None

        layer_logs = _instrument_l4_selector_and_attn_mass(
            resumed, target_blocks=target_blks, force_blocks=force_blks
        )
        q_ids = _make_query_ids(tok, f["name"], device)
        with geokv_l4_patched(model):
            out_q = model(q_ids, past_key_values=resumed, use_cache=True, logits_to_keep=1)
            nt = out_q.logits[:, -1:, :].argmax(dim=-1)
            gen = [int(nt.item())]
            for _ in range(gen_steps - 1):
                o = model(nt, past_key_values=resumed, use_cache=True)
                nt = o.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nt.item()))
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        ok = f["code"] in ans
        hits += int(ok)
        dtel = resumed.measure_full_telemetry()["decode_telemetry"]

        n_L = len(layer_logs)
        raw_primary_layers = sum(1 for v in layer_logs.values() if v["raw_any_head_has_primary"])
        raw_all_layers = sum(1 for v in layer_logs.values() if v["raw_any_head_has_all_targets"])
        final_primary_layers = sum(1 for v in layer_logs.values() if v["final_any_head_has_primary"])
        max_masses = [v["target_attn_mass_max_head_tok"] for v in layer_logs.values()]
        mean_masses = [v["target_attn_mass_mean_last16"] for v in layer_logs.values()]

        raw_selections[f["name"]] = {li: v["raw_selected_by_head"] for li, v in layer_logs.items()}
        # Store compact per-layer summary (first 12 selected block IDs of head 0 + inclusion + mass)
        compact_layers = {
            str(li): {
                "raw_has_primary": v["raw_any_head_has_primary"],
                "raw_has_all_targets": v["raw_any_head_has_all_targets"],
                "max_attn_mass": v["target_attn_mass_max_head_tok"],
                "head0_top8_selected": v["final_selected_by_head"][0][:8] if v["final_selected_by_head"] else [],
            }
            for li, v in sorted(layer_logs.items())
        }
        per_query.append({
            "fact": f["name"],
            "expected": f["code"],
            "depth": f["depth"],
            "primary_code_block": f["primary_code_block"],
            "code_span_blocks": f["code_span_blocks"],
            "hit": ok,
            "output": ans[:64],
            "raw_primary_inclusion_layers": f"{raw_primary_layers}/{n_L}",
            "raw_primary_inclusion_rate": round(raw_primary_layers / max(n_L, 1), 3),
            "raw_full_span_inclusion_rate": round(raw_all_layers / max(n_L, 1), 3),
            "final_primary_inclusion_rate": round(final_primary_layers / max(n_L, 1), 3),
            "peak_target_attn_mass_across_layers": round(max(max_masses) if max_masses else 0.0, 5),
            "mean_peak_target_attn_mass": round(float(np.mean(max_masses)) if max_masses else 0.0, 5),
            "mean_target_attn_mass_last16": round(float(np.mean(mean_masses)) if mean_masses else 0.0, 5),
            "gblk_physical_read_mib": round(dtel["gblk_physical_nvme_bytes_read"] / (1024 * 1024), 3),
            "box_physical_read_mib": round(dtel["box_physical_nvme_bytes_read"] / (1024 * 1024), 3),
            "total_physical_read_mib": round(dtel["physical_nvme_bytes_read"] / (1024 * 1024), 3),
            "per_layer_summary": compact_layers,
        })
        resumed.close(cleanup_temp=False)
        del resumed
        torch.cuda.empty_cache()

    tag = f"l4_{residency}" if oracle_mode == "none" else f"l4_{residency}_oracle_{oracle_mode}"
    avg_inc = float(np.mean([q["raw_primary_inclusion_rate"] for q in per_query]))
    avg_mass = float(np.mean([q["peak_target_attn_mass_across_layers"] for q in per_query]))
    print(
        f"[Diag 64K | {tag:22s}] Recall={hits}/{len(q_indices)} ({100.0*hits/len(q_indices):.1f}%) | "
        f"raw_inc={avg_inc*100:.1f}% | avg_peak_target_mass={avg_mass:.4f}",
        flush=True,
    )
    return {
        "residency": residency,
        "oracle_mode": oracle_mode,
        "hits": hits,
        "total": len(q_indices),
        "accuracy_pct": round(100.0 * hits / len(q_indices), 2),
        "mean_raw_primary_inclusion_rate": round(avg_inc, 4),
        "mean_peak_target_attn_mass": round(avg_mass, 5),
        "facts": per_query,
        "_raw_selections": raw_selections,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--context-len", type=int, default=65536)
    parser.add_argument("--n-facts", type=int, default=30)
    parser.add_argument("--n-query-facts", type=int, default=10)
    parser.add_argument("--hot-tokens", type=int, default=2048)
    parser.add_argument("--cold-tokens", type=int, default=1536)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=str, default="benchmarks/results/geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json")
    args = parser.parse_args()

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

    yarn_factor = _enable_yarn_qwen2(model, args.context_len + 256)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", download_mode="reuse_cache_if_exists")
    prose = "\n".join(x for x in ds["text"] if len(x.strip()) > 30)
    wiki_ids = tok.encode(prose, add_special_tokens=False)

    ctx_ids, facts, q_indices = _build_identical_document(
        tok, wiki_ids, args.context_len, args.n_facts, args.n_query_facts
    )
    print(
        f"Built identical {args.context_len}-tok doc ({args.n_facts} facts, querying {len(q_indices)} identical facts, "
        f"YaRN={yarn_factor}) on {args.model}",
        flush=True,
    )

    # 1. BF16-Exact on identical 10 queries
    bf16_res = _eval_bf16_exact_64k(model, tok, ctx_ids, facts, q_indices)

    # 2. Dense GeoKV-BM on identical 10 queries
    dense_res = _eval_dense_geokv_bm_64k(model, tok, ctx_ids, facts, q_indices)

    # 3. Build & save ONE 64K GeoKV-L4 session for all L4 conditions
    sess_dir = pathlib.Path(tempfile.mkdtemp(prefix="geokv_l4_diag_"))
    try:
        l4_cfg = GeoKVL4Config(
            geokv=GeoKVConfig(codec="bm", precond_mode="none"),
            hot_quant_tokens=args.hot_tokens,
            cold_pool_tokens=args.cold_tokens,
            index_mode="crbox_i8_u4",
            index_residency="auto",
            max_index_gpu_mb=512.0,
            direct_io=True,
            storage_dir=str(sess_dir),
        )
        c4 = GeoKVL4HFCache(l4_cfg, num_layers=int(model.config.num_hidden_layers))
        _, l4_pre_stats = prefill_layerwise_l4(model, ctx_ids, c4, q_chunk_size=2048, verbose=True)
        c4.save_session(sess_dir, model_id=args.model)
        c4.close(cleanup_temp=False)
        del c4
        gc.collect()
        torch.cuda.empty_cache()

        l4_gpu_res = _eval_l4_condition(model, tok, sess_dir, facts, q_indices, residency="gpu", oracle_mode="none")
        l4_stream_res = _eval_l4_condition(model, tok, sess_dir, facts, q_indices, residency="nvme_stream", oracle_mode="none")
        l4_oracle1_res = _eval_l4_condition(model, tok, sess_dir, facts, q_indices, residency="gpu", oracle_mode="swap1")
        l4_oraclespan_res = _eval_l4_condition(model, tok, sess_dir, facts, q_indices, residency="gpu", oracle_mode="span")

        # Measure EXACT selector parity between `gpu` and `nvme_stream` across all (query, layer, head)!
        sel_gpu = l4_gpu_res.pop("_raw_selections")
        sel_str = l4_stream_res.pop("_raw_selections")
        l4_oracle1_res.pop("_raw_selections", None)
        l4_oraclespan_res.pop("_raw_selections", None)

        exact_list_matches = 0
        exact_set_matches = 0
        total_comparisons = 0
        jaccard_sum = 0.0
        for fname in sel_gpu:
            for li in sel_gpu[fname]:
                gh = sel_gpu[fname][li]
                sh = sel_str[fname][li]
                for hi in range(min(len(gh), len(sh))):
                    total_comparisons += 1
                    if gh[hi] == sh[hi]:
                        exact_list_matches += 1
                    sg, ss = set(gh[hi]), set(sh[hi])
                    if sg == ss:
                        exact_set_matches += 1
                    jaccard_sum += len(sg & ss) / max(len(sg | ss), 1)

        parity = {
            "total_query_layer_head_pairs": total_comparisons,
            "exact_ordered_list_match_pct": round(100.0 * exact_list_matches / max(total_comparisons, 1), 3),
            "exact_set_match_pct": round(100.0 * exact_set_matches / max(total_comparisons, 1), 3),
            "mean_jaccard": round(jaccard_sum / max(total_comparisons, 1), 5),
        }
        print(f"[Index Parity gpu vs nvme_stream] {parity}", flush=True)

        report = {
            "meta": {
                "model": args.model,
                "context_len": args.context_len,
                "n_facts": args.n_facts,
                "n_query_facts": len(q_indices),
                "query_indices": q_indices,
                "hot_tokens": args.hot_tokens,
                "cold_pool_tokens": args.cold_tokens,
                "yarn_factor": yarn_factor,
                "gpu": props.name,
                "torch": torch.__version__,
                "triton": triton.__version__,
                "transformers": transformers.__version__,
                "python": platform.python_version(),
                "git_sha": _git_sha(),
                "command": " ".join(["python", "benchmarks/bench_l4_oracle_diag.py", *sys.argv[1:]]),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "summary": {
                "bf16_exact": f"{bf16_res['hits']}/{bf16_res['total']}" if not bf16_res.get("oom") else "OOM",
                "dense_geokv_bm": f"{dense_res['hits']}/{dense_res['total']}",
                "l4_gpu": f"{l4_gpu_res['hits']}/{l4_gpu_res['total']}",
                "l4_nvme_stream": f"{l4_stream_res['hits']}/{l4_stream_res['total']}",
                "l4_oracle_swap1": f"{l4_oracle1_res['hits']}/{l4_oracle1_res['total']}",
                "l4_oracle_span": f"{l4_oraclespan_res['hits']}/{l4_oraclespan_res['total']}",
                "gpu_vs_nvme_stream_parity": parity,
            },
            "bf16_exact": bf16_res,
            "dense_geokv_bm": dense_res,
            "l4_prefill_stats": l4_pre_stats,
            "l4_gpu": l4_gpu_res,
            "l4_nvme_stream": l4_stream_res,
            "l4_oracle_swap1": l4_oracle1_res,
            "l4_oracle_span": l4_oraclespan_res,
        }
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Item #9 oracle diagnostic receipt to {out_p}", flush=True)
    finally:
        shutil.rmtree(sess_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
