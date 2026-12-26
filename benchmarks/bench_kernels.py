"""Standalone GPU benchmark: GeoKV 2-Kernel Fused Triton Decode vs Fastest PyTorch BF16 SDPA.

Measures BOTH:
  1. True total allocated GPU KV memory (every byte of payloads, scales, sinks,
     local buffer, centering/preconditioner, shared rotation matrix, codebooks,
     shared device scratch pool, and metadata), reported BOTH for an isolated
     single layer AND amortized across the target model's full layer count.
  2. End-to-end wall-clock decode attention latency (including Q rotation, Split-KV
     Triton Stage 1 + Stage 2, BF16 sink/local attention, inverse rotation, and
     exact LSE combine) vs the STRICTLY FASTEST PyTorch BF16 SDPA backend available
     on the hardware (`CUDNN_ATTENTION`, `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`,
     and default auto-dispatch, tested with both native `enable_gqa=True` and
     expanded KV when VRAM permits).

Compares GeoKV-BM, GeoKV-BP, GeoKV-VQ, and GeoKV-VQ2B side-by-side on the exact
same hardware, sequence lengths, and batch sizes.

Usage:
    python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import warnings
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig
from geokv.kernels.decode_fused import DeviceScratchPool


def _lock_gpu_p0_clock(device: torch.device) -> None:
    """Run ~15 ms of sustained BF16 GEMM to lock desktop/mobile GPUs at P0 boost clocks."""
    a = torch.empty((4096, 4096), device=device, dtype=torch.bfloat16)
    a.fill_(0.01)
    for _ in range(12):
        _ = a @ a
    torch.cuda.synchronize(device)
    del a


def bench_cuda_us(fn, warmup: int = 20, iters: int = 80) -> Tuple[float, float]:
    """Measure (p50 median, p20) CUDA execution latency in microseconds using burst CUDA events.

    Grouping `inner` consecutive calls per CUDA event pair avoids Windows WDDM injecting
    per-event queue-flush stalls between short 2-kernel launches, while taking the median
    across `n_trials` bursts remains outlier-robust and matches wall-clock throughput.
    """
    # Lock P0 clock BEFORE JIT/autotune so Triton's autotuner benchmarks at steady P0 clocks,
    # then lock again after compilation pauses before timing.
    device = torch.device("cuda:0")
    _lock_gpu_p0_clock(device)
    fn()
    fn()
    torch.cuda.synchronize(device)
    _lock_gpu_p0_clock(device)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    # Calibrate burst size so each burst spans ~4-10 ms (matches a real 28-80 layer decode
    # step and prevents Windows WDDM idle-queue flush stalls from skewing sub-200us kernels).
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(4):
        fn()
    e.record()
    torch.cuda.synchronize(device)
    est_us = max(1.0, (s.elapsed_time(e) * 1000.0) / 4.0)
    if est_us < 200.0:
        inner = 32
    elif est_us < 500.0:
        inner = 16
    elif est_us < 1500.0:
        inner = 8
    else:
        inner = 4

    n_trials = 11
    trial_us: List[float] = []
    for _ in range(n_trials):
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        torch.cuda.synchronize(device)
        trial_us.append((s.elapsed_time(e) * 1000.0) / float(inner))

    trial_us.sort()
    return float(trial_us[n_trials // 2]), float(trial_us[n_trials // 5])


def bench_bf16_sdpa_best(
    q: torch.Tensor,  # [B, H_q, 1, D] bf16
    k: torch.Tensor,  # [B, H_kv, L, D] bf16
    v: torch.Tensor,  # [B, H_kv, L, D] bf16
) -> Dict[str, Any]:
    """Probe ALL PyTorch BF16 SDPA backends and return the strictly fastest baseline."""
    results: Dict[str, Any] = {}
    h_q = q.shape[1]
    h_kv = k.shape[1]
    g = h_q // h_kv

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # 1. Explicit native GQA probes across ALL fused PyTorch backends (never silently fall back to MATH!)
        for bname, bk in (
            ("cudnn_gqa", SDPBackend.CUDNN_ATTENTION),
            ("flash_gqa", SDPBackend.FLASH_ATTENTION),
            ("efficient_gqa", SDPBackend.EFFICIENT_ATTENTION),
        ):
            try:
                with sdpa_kernel(bk):
                    t_us, _ = bench_cuda_us(
                        lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
                        warmup=12,
                        iters=60,
                    )
                results[f"{bname}_us"] = round(t_us, 2)
            except Exception as exc:
                results[f"{bname}_err"] = str(exc)[:120]

        # 2. Default auto-dispatch with enable_gqa=True
        try:
            t_auto, _ = bench_cuda_us(
                lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
                warmup=10,
                iters=40,
            )
            results["auto_gqa_us"] = round(t_auto, 2)
        except Exception as exc:
            results["auto_gqa_err"] = str(exc)[:120]

        # 3. Expanded repeat_interleave probe if plenty of free VRAM (avoids WDDM spill on Windows)
        free_b, _ = torch.cuda.mem_get_info()
        exp_bytes = int(k.numel() * g * 2 * 2)
        if exp_bytes < min(1_500_000_000, int(free_b * 0.35)):
            try:
                k_exp = k.repeat_interleave(g, dim=1)
                v_exp = v.repeat_interleave(g, dim=1)
                for bname, bk in (
                    ("cudnn_exp", SDPBackend.CUDNN_ATTENTION),
                    ("flash_exp", SDPBackend.FLASH_ATTENTION),
                    ("efficient_exp", SDPBackend.EFFICIENT_ATTENTION),
                ):
                    try:
                        with sdpa_kernel(bk):
                            t_exp, _ = bench_cuda_us(
                                lambda: F.scaled_dot_product_attention(q, k_exp, v_exp),
                                warmup=8,
                                iters=40,
                            )
                        results[f"{bname}_us"] = round(t_exp, 2)
                    except Exception:
                        pass
                del k_exp, v_exp
            except Exception as exc:
                results["expanded_err"] = str(exc)[:120]

    valid = {k_n: v_n for k_n, v_n in results.items() if k_n.endswith("_us") and isinstance(v_n, (int, float))}
    if valid:
        best_backend = min(valid, key=valid.get)  # type: ignore[arg-type]
        best_us = float(valid[best_backend])
    else:
        best_backend = None
        best_us = None

    # Also capture the winning BF16 SDPA backend in a CUDA Graph for apples-to-apples CGraph comparison!
    best_cgraph_us = None
    if best_backend is not None:
        bk_map = {
            "cudnn_gqa_us": (SDPBackend.CUDNN_ATTENTION, False),
            "flash_gqa_us": (SDPBackend.FLASH_ATTENTION, False),
            "efficient_gqa_us": (SDPBackend.EFFICIENT_ATTENTION, False),
            "auto_gqa_us": (None, False),
            "cudnn_exp_us": (SDPBackend.CUDNN_ATTENTION, True),
            "flash_exp_us": (SDPBackend.FLASH_ATTENTION, True),
            "efficient_exp_us": (SDPBackend.EFFICIENT_ATTENTION, True),
        }
        bk_sel, is_exp = bk_map.get(best_backend, (None, False))
        if not is_exp:
            try:
                def _run_best():
                    if bk_sel is not None:
                        with sdpa_kernel(bk_sel):
                            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
                    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    _run_best()
                    torch.cuda.synchronize()
                    cg_b = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_b):
                        _ = _run_best()
                    t_cg, _ = bench_cuda_us(lambda: cg_b.replay(), warmup=12, iters=60)
                    best_cgraph_us = round(t_cg, 2)
                    del cg_b
            except Exception:
                best_cgraph_us = None

    bf16_bytes = int((k.numel() + v.numel()) * k.element_size())
    bf16_bw = round((bf16_bytes / (best_us * 1e-6)) / 1e9, 2) if (best_us and best_us > 0) else None
    return {
        "best_backend": best_backend,
        "best_us": best_us,
        "best_cgraph_us": best_cgraph_us,
        "bf16_kv_bytes": bf16_bytes,
        "bf16_effective_bw_gbs": bf16_bw,
        "details": results,
    }


def run_benchmark_suite(quick: bool = False) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    gpu_info = {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
    }
    print(f"GPU: {gpu_info}", flush=True)

    # (name, num_layers, H_q, H_kv, D)
    shapes = [
        ("Qwen2.5-7B", 28, 28, 4, 128),
        ("Llama-3.1-8B", 32, 32, 8, 128),
        ("Llama-3.1-70B", 80, 64, 8, 128),
    ]
    if quick:
        seq_lens = [8192, 32768, 65536, 131072]
        batched_configs = [(4, 32768), (8, 32768)]
    else:
        seq_lens = [8192, 16384, 32768, 65536, 131072]
        batched_configs = [(4, 32768), (8, 32768), (16, 32768)]

    codecs = [
        ("GeoKV-BM", GeoKVConfig(codec="bm", precond_mode="none")),
        ("GeoKV-BP", GeoKVConfig(codec="bp", precond_mode="none")),
        ("GeoKV-VQ", GeoKVConfig(codec="vq", precond_mode="none")),
        ("GeoKV-VQ2B", GeoKVConfig(codec="vq_2b", precond_mode="none")),
    ]

    records: List[Dict[str, Any]] = []

    def eval_case(model_name: str, num_layers: int, h_q: int, h_kv: int, d: int, b: int, l_seq: int) -> Dict[str, Any]:
        DeviceScratchPool.reset(device)
        torch.cuda.empty_cache()
        rec: Dict[str, Any] = {
            "model_shape": model_name,
            "num_layers": num_layers,
            "B": b,
            "H_q": h_q,
            "H_kv": h_kv,
            "G": h_q // h_kv,
            "D": d,
            "L": l_seq,
        }
        q = torch.randn((b, h_q, 1, d), device=device, dtype=torch.bfloat16)

        # 1. Measure BF16 SDPA baseline first, then FREE BF16 tensors before measuring GeoKV
        #    so Windows WDDM never spills GeoKV buffers to system RAM due to co-resident BF16 KV!
        free_bytes, _ = torch.cuda.mem_get_info()
        bf16_bytes_needed = 2 * b * h_kv * l_seq * d * 2
        if bf16_bytes_needed < int(free_bytes * 0.55):
            try:
                k_bf16 = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
                v_bf16 = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
                rec["bf16_sdpa"] = bench_bf16_sdpa_best(q, k_bf16, v_bf16)
                del k_bf16, v_bf16
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec["bf16_sdpa"] = {"best_us": None, "oom": True, "bf16_kv_bytes": int(bf16_bytes_needed)}
        else:
            rec["bf16_sdpa"] = {"best_us": None, "oom": True, "bf16_kv_bytes": int(bf16_bytes_needed)}

        # 2. Measure GeoKV-BM, GeoKV-BP, GeoKV-VQ, GeoKV-VQ2B side-by-side (clean VRAM per codec)
        rec["geokv"] = {}
        for cname, cfg in codecs:
            DeviceScratchPool.reset(device)
            torch.cuda.empty_cache()
            try:
                # Default streaming constructor (NO oracle max_quant_capacity hint!)
                cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
                chunk = min(16384, l_seq)
                for s in range(0, l_seq, chunk):
                    c_len = min(chunk, l_seq - s)
                    kc = torch.randn((b, h_kv, c_len, d), device=device, dtype=torch.bfloat16)
                    vc = torch.randn((b, h_kv, c_len, d), device=device, dtype=torch.bfloat16)
                    cache.append(kc, vc)
                    del kc, vc

                # Eager end-to-end decode_attention (direct CompiledKernel dispatch after warmup)
                lat_us, lat_p20_us = bench_cuda_us(lambda: cache.decode_attention(q), warmup=20, iters=80)

                # CUDA-graph end-to-end latency (pure GPU kernel execution with zero host launch gap)
                cg_us = None
                try:
                    cache.decode_attention(q)
                    torch.cuda.synchronize()
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        _ = cache.decode_attention(q)
                    cg_us, _ = bench_cuda_us(lambda: cg.replay(), warmup=15, iters=80)
                    del cg
                except Exception:
                    pass

                # Honest single-layer AND model-wide (num_layers) true bits/elem
                mb_1 = cache.measure_allocated_memory(include_shared_assets=True, include_scratch=True)
                mb_layer_only = cache.measure_allocated_memory(include_shared_assets=False, include_scratch=False)
                shared_and_scratch = mb_1.total_bytes - mb_layer_only.total_bytes
                model_total_bytes = num_layers * mb_layer_only.total_bytes + shared_and_scratch
                model_bf16_bytes = num_layers * mb_1.bf16_total_bytes
                model_true_bits = (model_total_bytes * 8.0) / float(2 * num_layers * b * h_kv * l_seq * d)
                model_comp = float(model_bf16_bytes) / float(model_total_bytes)

                bf16_us = rec["bf16_sdpa"].get("best_us")
                bf16_cg_us = rec["bf16_sdpa"].get("best_cgraph_us")
                speedup = (bf16_us / lat_us) if (bf16_us is not None and lat_us > 0) else None
                cg_ref_us = bf16_cg_us if (bf16_cg_us is not None and bf16_cg_us > 0) else bf16_us
                cg_speedup = (cg_ref_us / cg_us) if (cg_ref_us is not None and cg_us and cg_us > 0) else None
                eff_bw_gbs = (mb_layer_only.total_bytes / (lat_us * 1e-6)) / 1e9
                rec["geokv"][cname] = {
                    "latency_us": round(lat_us, 2),
                    "latency_p20_us": round(lat_p20_us, 2),
                    "cgraph_us": round(cg_us, 2) if cg_us is not None else None,
                    "speedup_vs_bf16_sdpa": round(speedup, 3) if speedup is not None else None,
                    "cgraph_speedup_vs_bf16_cgraph": round(cg_speedup, 3) if cg_speedup is not None else None,
                    "true_bits_per_elem": round(mb_1.true_bits_per_elem, 4),
                    "model_true_bits_per_elem": round(model_true_bits, 4),
                    "compression_vs_bf16": round(mb_1.compression_ratio_vs_bf16, 3),
                    "model_compression_vs_bf16": round(model_comp, 3),
                    "total_kv_bytes": mb_1.total_bytes,
                    "layer_kv_bytes": mb_layer_only.total_bytes,
                    "effective_bw_gbs": round(eff_bw_gbs, 2),
                }
                del cache
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec["geokv"][cname] = {"oom": True}

        del q
        DeviceScratchPool.reset(device)
        torch.cuda.empty_cache()

        bf16_us = rec["bf16_sdpa"].get("best_us")
        bf16_bk = rec["bf16_sdpa"].get("best_backend", "OOM")
        bf16_str = f"{bf16_us:.1f}us({bf16_bk})" if bf16_us else "OOM"
        bm_r = rec["geokv"].get("GeoKV-BM", {})
        bp_r = rec["geokv"].get("GeoKV-BP", {})
        vq_r = rec["geokv"].get("GeoKV-VQ", {})
        v2_r = rec["geokv"].get("GeoKV-VQ2B", {})
        def _fmt_sp(d_row: Dict[str, Any]) -> str:
            sp = d_row.get("speedup_vs_bf16_sdpa")
            return f"{sp:.2f}x" if isinstance(sp, (int, float)) else "BF16-OOM"

        print(
            f"{model_name:13s} B={b:2d} L={l_seq:6d} | BF16={bf16_str:>21s} | "
            f"BM={bm_r.get('latency_us', -1):6.1f}us({_fmt_sp(bm_r)},{bm_r.get('model_true_bits_per_elem', 0):.2f}b,{bm_r.get('effective_bw_gbs', 0):.0f}GB/s) | "
            f"BP={bp_r.get('latency_us', -1):6.1f}us({_fmt_sp(bp_r)}) | "
            f"VQ={vq_r.get('latency_us', -1):6.1f}us({_fmt_sp(vq_r)}) | "
            f"VQ2B={v2_r.get('latency_us', -1):6.1f}us({_fmt_sp(v2_r)},{v2_r.get('model_true_bits_per_elem', 0):.2f}b)",
            flush=True,
        )
        return rec

    for model_name, n_layers, h_q, h_kv, d in shapes:
        for l_seq in seq_lens:
            records.append(eval_case(model_name, n_layers, h_q, h_kv, d, 1, l_seq))

    for model_name, n_layers, h_q, h_kv, d in [("Qwen2.5-7B", 28, 28, 4, 128), ("Llama-3.1-8B", 32, 32, 8, 128)]:
        for b, l_seq in batched_configs:
            records.append(eval_case(model_name, n_layers, h_q, h_kv, d, b, l_seq))

    return {"gpu": gpu_info, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="benchmarks/results/kernel_bench.json")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    out = run_benchmark_suite(quick=args.quick)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
