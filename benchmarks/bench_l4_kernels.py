"""GeoKV-L4 Kernel, CR-Box Scan, and Direct-I/O NVMe Microbenchmark Receipt Suite.

Produces a reproducible JSON receipt measuring:
  1. Paged Stage-1 + Stage-2 (`GeoKVL4LayerCache` fast-plan) vs GeoKV v1 Dense vs
     the strictly fastest NATIVE GQA PyTorch BF16 SDPA backend (`enable_gqa=True`,
     verified numerically against FP32 and benchmarked independently in eager and
     CUDA-Graph modes, with expanded-head BF16 recorded strictly as a diagnostic)
     across `L in {1024, 2048, 3072, 4096}` and codecs `bm, bp, vq, vq8, vq_2b`.
  2. GPU TensorCore CR-Box Triton Scan latency at `16K, 64K, 128K, 256K` + explicit
     UB check (`ub_checked=True` at 16K; `ub_violations_checked=null` where unchecked).
  3. Real Direct-I/O NVMe latency & throughput (128K shape: `28L x 8 H_kv x 8,064` blocks):
       - `nvme_stream` extent-level streaming scan
       - `preload_box_stores_to_gpu` cold session GPU box preload
       - Random 64-block/head `.gblk` Direct-I/O fetch (Win32 QD=48 async overlapped)
       - Streaming single-block spill disk efficiency (`write_coalesce=True` vs bulk prefill)

Usage:
    python benchmarks/bench_l4_kernels.py --out benchmarks/results/l4_kernel_bench_rtx3060.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig
from geokv.kernels.decode_fused import DeviceScratchPool
from geokv.l4 import GeoKVL4Config, GeoKVL4HFCache
from geokv.l4.box_index import (
    BoxIndexStore,
    BoxWireSpec,
    build_box_wire_torch,
    preload_box_stores_to_gpu,
    scan_box_wire_gpu,
)
from geokv.l4.nvme_io import NVMeBlockArchive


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


def _lock_gpu_p0_clock(device: torch.device) -> None:
    a = torch.empty((4096, 4096), device=device, dtype=torch.bfloat16)
    a.fill_(0.01)
    for _ in range(10):
        _ = a @ a
    torch.cuda.synchronize(device)
    del a


@torch.no_grad()
def _time_cuda_us(fn, warmup: int = 20, iters: int = 120) -> float:
    device = torch.device("cuda:0")
    _lock_gpu_p0_clock(device)
    fn()
    fn()
    torch.cuda.synchronize(device)
    _lock_gpu_p0_clock(device)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(4):
        fn()
    e.record()
    torch.cuda.synchronize(device)
    est_us = max(1.0, (s.elapsed_time(e) * 1000.0) / 4.0)
    inner = 32 if est_us < 200.0 else (16 if est_us < 500.0 else 8)
    n_trials = 11
    trials: List[float] = []
    for _ in range(n_trials):
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        torch.cuda.synchronize(device)
        trials.append((s.elapsed_time(e) * 1000.0) / float(inner))
    trials.sort()
    return float(trials[n_trials // 2])


@torch.no_grad()
def _try_cgraph_us(fn) -> Tuple[Optional[float], Optional[str]]:
    try:
        fn()
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _ = fn()
        torch.cuda.synchronize()
        us = _time_cuda_us(lambda: cg.replay(), warmup=15, iters=120)
        del cg
        return round(us, 2), None
    except Exception as exc:
        return None, str(exc)[:140]


@torch.no_grad()
def _bench_bf16_native_gqa_candidates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
) -> Dict[str, Any]:
    """Benchmark native BF16 GQA (`enable_gqa=True`) across all PyTorch SDPA backends with
    FP32 numerical agreement verification, selecting eager and CUDA-Graph winners independently.
    Expanded-head (`repeat_interleave`) BF16 is also measured strictly as a labeled diagnostic."""
    g = q.shape[1] // k.shape[1]
    k_ref = k.repeat_interleave(g, dim=1).float()
    v_ref = v.repeat_interleave(g, dim=1).float()
    scores = torch.matmul(q.float(), k_ref.transpose(-1, -2)) * sm_scale
    ref_out = torch.matmul(torch.softmax(scores, dim=-1), v_ref)
    del k_ref, v_ref, scores

    details: Dict[str, Any] = {}
    skipped: Dict[str, str] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for bname, bk in (
            ("cudnn_gqa", SDPBackend.CUDNN_ATTENTION),
            ("flash_gqa", SDPBackend.FLASH_ATTENTION),
            ("efficient_gqa", SDPBackend.EFFICIENT_ATTENTION),
        ):
            def _run_bk(backend=bk):
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v, scale=sm_scale, enable_gqa=(g > 1))

            try:
                out_bk = _run_bk()
                if not torch.isfinite(out_bk).all():
                    skipped[bname] = "non-finite output"
                    continue
                max_err = float((out_bk.float() - ref_out).abs().max().item())
                if max_err > 0.05:
                    skipped[bname] = f"numerical mismatch vs fp32 ref (max_abs={max_err:.4f})"
                    continue
                details[f"{bname}_max_err_fp32"] = round(max_err, 5)
                details[f"{bname}_us"] = round(_time_cuda_us(_run_bk), 2)
                cg_us, cg_err = _try_cgraph_us(_run_bk)
                if cg_us is not None:
                    details[f"{bname}_cgraph_us"] = cg_us
                elif cg_err is not None:
                    skipped[f"{bname}_cgraph"] = cg_err
            except Exception as exc:
                skipped[bname] = str(exc)[:140]

        def _run_auto():
            return F.scaled_dot_product_attention(q, k, v, scale=sm_scale, enable_gqa=(g > 1))

        try:
            out_auto = _run_auto()
            max_err = float((out_auto.float() - ref_out).abs().max().item())
            if torch.isfinite(out_auto).all() and max_err <= 0.05:
                details["auto_gqa_max_err_fp32"] = round(max_err, 5)
                details["auto_gqa_us"] = round(_time_cuda_us(_run_auto), 2)
                cg_us, cg_err = _try_cgraph_us(_run_auto)
                if cg_us is not None:
                    details["auto_gqa_cgraph_us"] = cg_us
                elif cg_err is not None:
                    skipped["auto_gqa_cgraph"] = cg_err
            else:
                skipped["auto_gqa"] = f"numerical mismatch vs fp32 ref (max_abs={max_err:.4f})"
        except Exception as exc:
            skipped["auto_gqa"] = str(exc)[:140]

        # Diagnostic only: expanded-head BF16 (repeat_interleave materializes Gx larger KV)
        k_exp = k.repeat_interleave(g, dim=1).contiguous()
        v_exp = v.repeat_interleave(g, dim=1).contiguous()
        diag_exp_us = round(
            _time_cuda_us(lambda: F.scaled_dot_product_attention(q, k_exp, v_exp, scale=sm_scale)), 2
        )
        diag_exp_cg_us, _ = _try_cgraph_us(
            lambda: F.scaled_dot_product_attention(q, k_exp, v_exp, scale=sm_scale)
        )
        del k_exp, v_exp

    eager_cands = {
        k_n: v_n
        for k_n, v_n in details.items()
        if k_n.endswith("_us") and not k_n.endswith("_cgraph_us") and isinstance(v_n, (int, float))
    }
    cg_cands = {
        k_n: v_n
        for k_n, v_n in details.items()
        if k_n.endswith("_cgraph_us") and isinstance(v_n, (int, float))
    }
    best_eager_bk = min(eager_cands, key=eager_cands.get) if eager_cands else None  # type: ignore[arg-type]
    best_eager_us = float(eager_cands[best_eager_bk]) if best_eager_bk else None
    best_cg_bk = min(cg_cands, key=cg_cands.get) if cg_cands else None  # type: ignore[arg-type]
    best_cg_us = float(cg_cands[best_cg_bk]) if best_cg_bk else None
    return {
        "best_backend": best_eager_bk,
        "best_us": best_eager_us,
        "best_cgraph_backend": best_cg_bk,
        "best_cgraph_us": best_cg_us,
        "details": details,
        "skipped_candidates": skipped,
        "diagnostic_bf16_expanded_us": diag_exp_us,
        "diagnostic_bf16_expanded_cgraph_us": diag_exp_cg_us,
    }


@torch.no_grad()
def bench_paged_vs_v1_and_bf16(device: torch.device) -> Dict[str, Any]:
    b, h_kv, g, d = 1, 8, 4, 128
    results: Dict[str, Any] = {
        "shape": {"B": b, "H_kv": h_kv, "G": g, "D": d},
        "baseline_note": "Primary BF16 baseline is fastest numerically verified native GQA (enable_gqa=True) SDPA backend; eager and CUDA-Graph winners are selected independently. Expanded-head BF16 is retained strictly as a labeled diagnostic.",
        "rows": [],
    }
    sm_scale = 1.0 / math.sqrt(d)

    for L in (1024, 2048, 3072, 4096):
        DeviceScratchPool.reset(device)
        torch.cuda.empty_cache()
        torch.manual_seed(100 + L)
        k = torch.randn((b, h_kv, L + 36, d), device=device, dtype=torch.bfloat16)
        v = torch.randn((b, h_kv, L + 36, d), device=device, dtype=torch.bfloat16)
        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)

        bf16_info = _bench_bf16_native_gqa_candidates(q, k, v, sm_scale)
        bf16_us = bf16_info["best_us"]
        bf16_cg_us = bf16_info["best_cgraph_us"]

        for codec in ("bm", "bp", "vq", "vq8", "vq_2b"):
            DeviceScratchPool.reset(device)
            gcfg = GeoKVConfig(codec=codec)  # type: ignore[arg-type]
            v1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
            v1.append(k, v)
            v1_us = _time_cuda_us(lambda: v1.decode_attention(q, sm_scale=sm_scale))
            v1_cg_us, _ = _try_cgraph_us(lambda: v1.decode_attention(q, sm_scale=sm_scale))

            # GeoKV-L4 Tier-2 (hot = L - 256, cold_pool = 256 -> active = L, zero NVMe on steady decode!)
            hot_t = max(256, L - 256)
            cold_t = max(256, L - hot_t)
            with tempfile.TemporaryDirectory() as td:
                l4cfg = GeoKVL4Config(
                    geokv=gcfg,
                    hot_quant_tokens=hot_t,
                    cold_pool_tokens=cold_t,
                    refresh_interval=100000,
                    adaptive_probe_interval=100000,
                    storage_dir=td,
                )
                with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c4:
                    lc = c4.get_or_create_layer(0, b, h_kv, d, device)
                    lc.ingest_full_prefill(k, v)
                    # Trigger initial refresh once so steady-state GPU Paged decode is measured cleanly
                    lc.decode_attention(q, sm_scale=sm_scale)
                    l4_us = _time_cuda_us(lambda: lc.decode_attention(q, sm_scale=sm_scale))
                    l4_cg_us, _ = _try_cgraph_us(lambda: lc.decode_attention(q, sm_scale=sm_scale))

            row = {
                "active_quant_tokens": L,
                "codec": codec,
                "bf16_native_gqa_best_backend": bf16_info["best_backend"],
                "bf16_native_gqa_us": bf16_us,
                "bf16_native_gqa_best_cgraph_backend": bf16_info["best_cgraph_backend"],
                "bf16_native_gqa_cgraph_us": bf16_cg_us,
                "bf16_native_gqa_details": bf16_info["details"],
                "bf16_skipped_candidates": bf16_info["skipped_candidates"],
                "diagnostic_bf16_expanded_us": bf16_info["diagnostic_bf16_expanded_us"],
                "diagnostic_bf16_expanded_cgraph_us": bf16_info["diagnostic_bf16_expanded_cgraph_us"],
                "geokv_v1_us": round(v1_us, 2),
                "geokv_v1_cgraph_us": v1_cg_us,
                "geokv_l4_paged_us": round(l4_us, 2),
                "geokv_l4_paged_cgraph_us": l4_cg_us,
                "l4_vs_v1_ratio": round(l4_us / max(v1_us, 1e-6), 3),
                "l4_cgraph_vs_v1_cgraph_ratio": (
                    round(l4_cg_us / max(v1_cg_us, 1e-6), 3)
                    if (l4_cg_us is not None and v1_cg_us is not None)
                    else None
                ),
                "l4_vs_bf16_native_gqa_speedup": (
                    round(bf16_us / max(l4_us, 1e-6), 3) if bf16_us is not None else None
                ),
                "l4_cgraph_vs_bf16_cgraph_speedup": (
                    round(bf16_cg_us / max(l4_cg_us, 1e-6), 3)
                    if (bf16_cg_us is not None and l4_cg_us is not None)
                    else None
                ),
            }
            results["rows"].append(row)
            sp_e = row["l4_vs_bf16_native_gqa_speedup"]
            sp_c = row["l4_cgraph_vs_bf16_cgraph_speedup"]
            print(
                f"[Paged vs v1] L={L:4d} codec={codec:5s} | "
                f"BF16-GQA={bf16_us}us(cg={bf16_cg_us}us,{bf16_info['best_cgraph_backend']}) | "
                f"v1={v1_us:5.1f}us(cg={v1_cg_us}us) | L4-Paged={l4_us:5.1f}us(cg={l4_cg_us}us) | "
                f"vs-GQA={sp_e}x(cg={sp_c}x) | diag-exp={bf16_info['diagnostic_bf16_expanded_us']}us",
                flush=True,
            )
            del v1
    return results


@torch.no_grad()
def bench_crbox_gpu_scan(device: torch.device) -> Dict[str, Any]:
    bh, g, d, bs = 8, 4, 128, 16
    spec = BoxWireSpec.for_mode("crbox_i8_u4", d, bs)
    rows = []
    for ctx_len in (16384, 65536, 131072, 262144):
        n_blk = ctx_len // bs
        torch.manual_seed(42)
        wire = torch.randint(0, 256, (bh, n_blk, spec.total_bytes), device=device, dtype=torch.uint8)
        q = torch.randn((bh, g, d), device=device, dtype=torch.bfloat16)
        scan_us = _time_cuda_us(lambda: scan_box_wire_gpu(q, wire, spec))
        # Verify 0.000% UB violations on real random keys at 16K; emit null where unchecked!
        ub_checked = False
        ub_violations: Optional[int] = None
        if ctx_len == 16384:
            k_c = torch.randn((bh, ctx_len, d), device=device, dtype=torch.bfloat16).float()
            w_real = build_box_wire_torch(k_c, spec)
            ub, _ = scan_box_wire_gpu(q, w_real, spec)
            exact_max = torch.bmm(q.float(), k_c.transpose(1, 2)).view(bh, g, n_blk, bs).amax(dim=-1)
            ub_violations = int((ub < exact_max).sum().item())
            ub_checked = True
            del k_c, w_real
        row = {
            "context_len": ctx_len,
            "num_blocks": n_blk,
            "box_wire_bytes_per_layer": int(wire.numel()),
            "scan_us_per_layer": round(scan_us, 2),
            "scan_ms_28_layers": round(scan_us * 28 / 1000.0, 3),
            "ub_checked": ub_checked,
            "ub_violations_checked": ub_violations,
        }
        rows.append(row)
        print(
            f"[CR-Box GPU Scan] L={ctx_len:6d} ({n_blk:5d} blks) | {scan_us:6.1f} us/layer "
            f"({row['scan_ms_28_layers']:.2f} ms / 28L) | UB checked={ub_checked} violations={ub_violations}",
            flush=True,
        )
        del wire
    return {"mode": "crbox_i8_u4", "bytes_per_block": spec.total_bytes, "rows": rows}


@torch.no_grad()
def bench_nvme_128k_direct_io(device: torch.device) -> Dict[str, Any]:
    """Measure real NVMe Direct-I/O on Llama-3.2-3B 128K shape (8 H_kv x 8,064 blocks/layer)."""
    spec = BoxWireSpec.for_mode("crbox_i8_u4", 128, 16)
    n_L, h_kv, n_blk = 4, 8, 8064
    scale_28 = 28.0 / n_L
    rng = np.random.default_rng(2026)
    raw_box = rng.integers(0, 256, size=(h_kv, n_blk, spec.total_bytes), dtype=np.uint8)
    raw_gblk = rng.integers(0, 256, size=(h_kv, n_blk, 1344), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        with NVMeBlockArchive(td_p / "index.box", spec.total_bytes, mode="w+b", direct_io=True, write_coalesce=True) as ba, \
             NVMeBlockArchive(td_p / "blocks.gblk", 1344, mode="w+b", direct_io=True, write_coalesce=True) as ga:
            for l_i in range(n_L):
                for h_i in range(h_kv):
                    ba.append_blocks(l_i, 0, h_i, raw_box[h_i])
                    ga.append_blocks(l_i, 0, h_i, raw_gblk[h_i])
            ba.flush()
            ga.flush()

            # 1. nvme_stream full scan
            stores = [BoxIndexStore(spec, l_i, 1, h_kv, device, "nvme_stream", ba, stream_chunk_blocks=4096) for l_i in range(n_L)]
            for s in stores:
                s.block_counts = [n_blk]
            q = torch.randn((1, h_kv, 4, 128), device=device, dtype=torch.bfloat16)
            stores[0].select_topk(q, 64, 128**-0.5)
            torch.cuda.synchronize()
            ba.stats.reset_read_counters()
            t0 = time.perf_counter()
            for s in stores:
                s.select_topk(q, 64, 128**-0.5)
            torch.cuda.synchronize()
            dt_stream_ms = (time.perf_counter() - t0) * 1000.0
            stream_io_ms = ba.stats.read_time_s * 1000.0

            # 2. load_session GPU box preload
            stores2 = [BoxIndexStore(spec, l_i, 1, h_kv, device, "nvme_stream", ba) for l_i in range(n_L)]
            for s in stores2:
                s.block_counts = [n_blk]
            torch.cuda.synchronize()
            ba.stats.reset_read_counters()
            t0 = time.perf_counter()
            preload_box_stores_to_gpu(stores2, ba, wave_layers=4)
            torch.cuda.synchronize()
            dt_preload_ms = (time.perf_counter() - t0) * 1000.0
            preload_io_ms = ba.stats.read_time_s * 1000.0

            # 3. Random 64-block/head .gblk fetch
            dst = np.empty((h_kv, 64, 1344), dtype=np.uint8)
            reqs_l = [
                [(0, h_i, sorted(rng.choice(n_blk, 64, replace=False).tolist())) for h_i in range(h_kv)]
                for _ in range(n_L)
            ]
            ga.stats.reset_read_counters()
            t0 = time.perf_counter()
            for l_i in range(n_L):
                ga.read_blocks_multihead(l_i, reqs_l[l_i], dst)
            dt_rand_ms = (time.perf_counter() - t0) * 1000.0
            rand_log_b = ga.stats.logical_bytes_read
            rand_phys_b = ga.stats.physical_bytes_read
            backend = ga.stats.backend
            direct_active = ga.stats.direct_io_active

        # 4. Streaming single-block spill disk efficiency (256 spills x 8 heads)
        n_sp = 256
        sp_g = rng.integers(0, 256, size=(h_kv, n_sp, 1344), dtype=np.uint8)
        sp_b = rng.integers(0, 256, size=(h_kv, n_sp, 196), dtype=np.uint8)
        with NVMeBlockArchive(td_p / "bulk.gblk", 1344, mode="w+b", direct_io=True, write_coalesce=True) as gb, \
             NVMeBlockArchive(td_p / "bulk.box", 196, mode="w+b", direct_io=True, write_coalesce=True) as bb:
            for h_i in range(h_kv):
                gb.append_blocks(0, 0, h_i, sp_g[h_i])
                bb.append_blocks(0, 0, h_i, sp_b[h_i])
            gb.flush(); bb.flush()
            bulk_g_bytes = gb.physical_file_bytes
            bulk_b_bytes = bb.physical_file_bytes
        with NVMeBlockArchive(td_p / "st.gblk", 1344, mode="w+b", direct_io=True, write_coalesce=True) as gs, \
             NVMeBlockArchive(td_p / "st.box", 196, mode="w+b", direct_io=True, write_coalesce=True) as bs_a:
            for i in range(n_sp):
                for h_i in range(h_kv):
                    gs.append_blocks(0, 0, h_i, sp_g[h_i, i : i + 1])
                    bs_a.append_blocks(0, 0, h_i, sp_b[h_i, i : i + 1])
            gs.flush(); bs_a.flush()
            st_g_bytes = gs.physical_file_bytes
            st_b_bytes = bs_a.physical_file_bytes

    res = {
        "backend": backend,
        "direct_io_active": direct_active,
        "shape": {"measured_layers": n_L, "scaled_layers": 28, "H_kv": h_kv, "cold_blocks_per_head": n_blk},
        "nvme_stream_scan_4l_ms": round(dt_stream_ms, 2),
        "nvme_stream_scan_28l_est_ms": round(dt_stream_ms * scale_28, 2),
        "nvme_stream_io_4l_ms": round(stream_io_ms, 2),
        "gpu_box_preload_4l_ms": round(dt_preload_ms, 2),
        "gpu_box_preload_28l_est_ms": round(dt_preload_ms * scale_28, 2),
        "gpu_box_preload_io_4l_ms": round(preload_io_ms, 2),
        "random_64blk_gblk_4l_ms": round(dt_rand_ms, 2),
        "random_64blk_gblk_28l_est_ms": round(dt_rand_ms * scale_28, 2),
        "random_64blk_logical_kib_4l": round(rand_log_b / 1024.0, 2),
        "random_64blk_physical_kib_4l": round(rand_phys_b / 1024.0, 2),
        "streaming_spill_disk_ratio_gblk": round(st_g_bytes / float(bulk_g_bytes), 3),
        "streaming_spill_disk_ratio_box": round(st_b_bytes / float(bulk_b_bytes), 3),
    }
    print(
        f"[NVMe Direct-I/O 128K | {backend}] stream_28L={res['nvme_stream_scan_28l_est_ms']:.1f}ms | "
        f"preload_28L={res['gpu_box_preload_28l_est_ms']:.1f}ms | rand64_28L={res['random_64blk_gblk_28l_est_ms']:.1f}ms | "
        f"spill_ratio(gblk={res['streaming_spill_disk_ratio_gblk']}x, box={res['streaming_spill_disk_ratio_box']}x)",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="benchmarks/results/l4_kernel_bench_rtx3060.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    report = {
        "meta": {
            "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "gpu_vram_gib": round(props.total_memory / (1024**3), 2),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "python": platform.python_version(),
            "git_sha": _git_sha(),
            "command": " ".join(["python", "benchmarks/bench_l4_kernels.py", *sys.argv[1:]]),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "paged_stage1_vs_v1": bench_paged_vs_v1_and_bf16(device),
        "crbox_gpu_scan": bench_crbox_gpu_scan(device),
        "nvme_128k_direct_io": bench_nvme_128k_direct_io(device),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved L4 kernel & NVMe benchmark receipt to {out_p}", flush=True)


if __name__ == "__main__":
    main()
