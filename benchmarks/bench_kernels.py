"""Standalone GPU benchmark: GeoKV Fused Triton Decode vs PyTorch BF16 SDPA.

Measures BOTH:
  1. True total allocated GPU KV memory (every byte of payloads, scales, sinks,
     local buffer, preconditioner, rotation matrix, codebooks, metadata).
  2. End-to-end wall-clock decode attention latency (including query transform,
     Triton Stage 1 + Stage 2, BF16 sink/local attention, output inverse transform,
     and LSE combine!) vs the FASTEST PyTorch BF16 SDPA backend on the hardware.

Usage:
    python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig


def bench_cuda_us(fn, warmup: int = 15, iters: int = 80) -> float:
    """Measure median CUDA kernel execution latency in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return float(times_ms[len(times_ms) // 2]) * 1000.0  # median in microseconds


def bench_bf16_sdpa_best(
    q: torch.Tensor,  # [B, H_q, 1, D] bf16
    k: torch.Tensor,  # [B, H_kv, L, D] bf16
    v: torch.Tensor,  # [B, H_kv, L, D] bf16
) -> Dict[str, Any]:
    """Benchmark PyTorch BF16 SDPA with enable_gqa=True (and fallback), returning fastest."""
    results: Dict[str, float] = {}
    b, h_q, _, d = q.shape
    h_kv = k.shape[1]
    g = h_q // h_kv

    # 1. Native enable_gqa=True (zero KV expansion, best case for PyTorch 2.5+)
    try:
        t_gqa = bench_cuda_us(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True))
        results["sdpa_enable_gqa_us"] = t_gqa
    except Exception as exc:
        results["sdpa_enable_gqa_err"] = str(exc)  # type: ignore[assignment]

    # 2. Flash/Efficient explicit backend check via repeat_interleave only if small enough
    if k.numel() * g * 2 < 2_500_000_000:
        try:
            k_exp = k.repeat_interleave(g, dim=1)
            v_exp = v.repeat_interleave(g, dim=1)
            t_exp = bench_cuda_us(lambda: F.scaled_dot_product_attention(q, k_exp, v_exp))
            results["sdpa_expanded_us"] = t_exp
            del k_exp, v_exp
        except Exception as exc:
            results["sdpa_expanded_err"] = str(exc)  # type: ignore[assignment]

    valid = [v for k_name, v in results.items() if k_name.endswith("_us") and isinstance(v, float)]
    best_us = min(valid) if valid else None
    bf16_bytes = int((k.numel() + v.numel()) * k.element_size())
    return {
        "best_us": best_us,
        "bf16_kv_bytes": bf16_bytes,
        "details": results,
    }


def run_benchmark_suite(quick: bool = False) -> Dict[str, Any]:
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    gpu_info = {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
    }
    print(f"GPU: {gpu_info}")

    # Real LLM KV shapes
    shapes = [
        ("Qwen2.5-7B", 28, 4, 128),
        ("Llama-3.1-8B", 32, 8, 128),
        ("Llama-3.1-70B", 64, 8, 128),
    ]
    if quick:
        seq_lens = [8192, 32768, 65536]
        batched_configs = [(4, 32768), (8, 32768)]
    else:
        seq_lens = [4096, 16384, 32768, 65536, 131072]
        batched_configs = [(4, 32768), (8, 32768), (16, 32768)]

    codecs = [
        ("GeoKV-VQ-diag", GeoKVConfig(codec="vq", precond_mode="diag_kv")),
        ("GeoKV-VQ-geom", GeoKVConfig(codec="vq", precond_mode="geom_kv")),
        ("GeoKV-BP-diag", GeoKVConfig(codec="bp", precond_mode="diag_kv")),
        ("GeoKV-VQ2B-diag", GeoKVConfig(codec="vq_2b", precond_mode="diag_kv")),
    ]

    records: List[Dict[str, Any]] = []

    def eval_case(model_name: str, h_q: int, h_kv: int, d: int, b: int, l_seq: int) -> Dict[str, Any]:
        torch.cuda.empty_cache()
        rec: Dict[str, Any] = {
            "model_shape": model_name,
            "B": b,
            "H_q": h_q,
            "H_kv": h_kv,
            "G": h_q // h_kv,
            "D": d,
            "L": l_seq,
        }
        q = torch.randn((b, h_q, 1, d), device=device, dtype=torch.bfloat16)

        # Build BF16 KV and benchmark SDPA if it fits comfortably in VRAM
        bf16_est_gb = (2 * b * h_kv * l_seq * d * 2) / (1024**3)
        k_bf16 = None
        v_bf16 = None
        if bf16_est_gb < gpu_info["total_vram_gb"] * 0.55:
            try:
                k_bf16 = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
                v_bf16 = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
                sdpa_res = bench_bf16_sdpa_best(q, k_bf16, v_bf16)
                rec["bf16_sdpa"] = sdpa_res
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec["bf16_sdpa"] = {"best_us": None, "oom": True, "bf16_kv_bytes": int(2 * b * h_kv * l_seq * d * 2)}
        else:
            rec["bf16_sdpa"] = {"best_us": None, "oom": True, "bf16_kv_bytes": int(2 * b * h_kv * l_seq * d * 2)}

        # Benchmark each GeoKV variant (build from k_bf16/v_bf16 or chunked random if BF16 OOMed)
        rec["geokv"] = {}
        for cname, cfg in codecs:
            try:
                n_q_exact = max(0, ((l_seq - cfg.sink_size - cfg.local_window) // cfg.flush_block) * cfg.flush_block)
                cache = GeoKVLayerCache(b, h_kv, d, cfg, device, max_quant_capacity=n_q_exact)
                if k_bf16 is not None and v_bf16 is not None:
                    cache.append(k_bf16, v_bf16)
                else:
                    # Stream in chunks so we can benchmark GeoKV even when BF16 OOMs!
                    chunk = 16384
                    for s in range(0, l_seq, chunk):
                        c_len = min(chunk, l_seq - s)
                        kc = torch.randn((b, h_kv, c_len, d), device=device, dtype=torch.bfloat16)
                        vc = torch.randn((b, h_kv, c_len, d), device=device, dtype=torch.bfloat16)
                        cache.append(kc, vc)
                        del kc, vc

                # Measure end-to-end decode_attention (triggers autotune during warmup)
                lat_us = bench_cuda_us(lambda: cache.decode_attention(q), warmup=12, iters=60)
                mb = cache.measure_allocated_memory(include_shared_assets=True)
                bf16_us = rec["bf16_sdpa"].get("best_us")
                speedup = (bf16_us / lat_us) if (bf16_us is not None and lat_us > 0) else None
                eff_bw_gbs = (mb.total_bytes / (lat_us * 1e-6)) / 1e9
                rec["geokv"][cname] = {
                    "latency_us": round(lat_us, 2),
                    "speedup_vs_bf16_sdpa": round(speedup, 3) if speedup is not None else None,
                    "true_bits_per_elem": round(mb.true_bits_per_elem, 4),
                    "compression_vs_bf16": round(mb.compression_ratio_vs_bf16, 3),
                    "total_kv_bytes": mb.total_bytes,
                    "effective_bw_gbs": round(eff_bw_gbs, 2),
                }
                del cache
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec["geokv"][cname] = {"oom": True}

        del k_bf16, v_bf16, q
        torch.cuda.empty_cache()

        bf16_str = f"{rec['bf16_sdpa']['best_us']:.1f}us" if rec["bf16_sdpa"].get("best_us") else "OOM"
        vq_r = rec["geokv"].get("GeoKV-VQ-diag", {})
        bp_r = rec["geokv"].get("GeoKV-BP-diag", {})
        print(
            f"{model_name:14s} B={b:2d} L={l_seq:6d} | BF16={bf16_str:>9s} | "
            f"VQ={vq_r.get('latency_us', -1):7.1f}us ({vq_r.get('speedup_vs_bf16_sdpa', 0)}x, {vq_r.get('true_bits_per_elem', 0):.2f}b, {vq_r.get('effective_bw_gbs', 0):.0f}GB/s) | "
            f"BP={bp_r.get('latency_us', -1):7.1f}us ({bp_r.get('speedup_vs_bf16_sdpa', 0)}x, {bp_r.get('effective_bw_gbs', 0):.0f}GB/s)"
        )
        return rec

    for model_name, h_q, h_kv, d in shapes:
        for l_seq in seq_lens:
            records.append(eval_case(model_name, h_q, h_kv, d, 1, l_seq))

    # Batched decoding on Llama-3.1-8B & Qwen2.5-7B shapes
    for model_name, h_q, h_kv, d in [("Qwen2.5-7B", 28, 4, 128), ("Llama-3.1-8B", 32, 8, 128)]:
        for b, l_seq in batched_configs:
            records.append(eval_case(model_name, h_q, h_kv, d, b, l_seq))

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
