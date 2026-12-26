"""Colab GPU entrypoint: runs GPU correctness & baseline parity tests, standalone Triton
kernel benchmarks against fastest PyTorch BF16 SDPA, and real-LLM evaluation (WikiText-2 PPL,
4K-64K NIAH, Multi-Needle, CoT reasoning, and real `model.generate()` tok/s + peak VRAM)
head-to-head against SOTA KV-cache baselines.

Automatically adapts NIAH lengths and E2E batch/length shapes to detected GPU VRAM
(A100 40/80 GB, G4 / RTX PRO 6000, or L4 24 GB) so BF16 baseline comparisons never crash
from OOM, always passes `--resume`, and writes both GPU-tagged JSONs and stable
`*_latest.json` aliases for deterministic `--download` under multi-GPU fallback.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

WORK_DIR = "/content/work"
if os.path.isdir(WORK_DIR):
    os.chdir(WORK_DIR)
    sys.path.insert(0, WORK_DIR)
    os.environ["PYTHONPATH"] = WORK_DIR


def _detect_gpu_tag(gpu_name: str) -> str:
    upper = gpu_name.upper()
    if "A100" in upper:
        return "A100"
    if "H100" in upper:
        return "H100"
    if "L4" in upper:
        return "L4"
    if "RTX PRO" in upper or "RTX 6000" in upper or "BLACKWELL" in upper or "G4" in upper:
        return "G4"
    return gpu_name.replace(" ", "_").replace("/", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default=os.environ.get("COLAB_TAG", ""))
    parser.add_argument("--model", type=str, default=os.environ.get("COLAB_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    parser.add_argument("--niah-lengths", type=str, default=os.environ.get("COLAB_NIAH_LENGTHS", ""))
    parser.add_argument("--e2e-configs", type=str, default=os.environ.get("COLAB_E2E_CONFIGS", ""))
    parser.add_argument("--e2e-gen-tokens", type=int, default=int(os.environ.get("COLAB_E2E_GEN_TOKENS", "32")))
    parser.add_argument("--ppl-windows", type=int, default=int(os.environ.get("COLAB_PPL_WINDOWS", "3")))
    parser.add_argument("--enable-yarn-factor", type=float, default=float(os.environ.get("COLAB_YARN_FACTOR", "2.0")))
    parser.add_argument("--sections", type=str, default=os.environ.get("COLAB_SECTIONS", "ppl,niah,reasoning,e2e"))
    parser.add_argument("--no-baselines", action="store_true", default=(os.environ.get("COLAB_NO_BASELINES", "0") == "1"))
    parser.add_argument("--skip-tests", action="store_true", default=(os.environ.get("COLAB_SKIP_TESTS", "0") == "1"))
    parser.add_argument("--skip-kernels", action="store_true", default=(os.environ.get("COLAB_SKIP_KERNELS", "0") == "1"))
    parser.add_argument("--skip-llm", action="store_true", default=(os.environ.get("COLAB_SKIP_LLM", "0") == "1"))
    parser.add_argument("--quick-kernels", action="store_true", default=(os.environ.get("COLAB_QUICK_KERNELS", "0") == "1"))
    args = parser.parse_args()

    print("=== Environment Check ===", flush=True)
    import torch
    import triton

    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Triton: {triton.__version__}", flush=True)
    print(f"GPU: {gpu_name} | Capability: {cap} | VRAM: {vram_gb:.1f} GB", flush=True)

    tag = args.tag or _detect_gpu_tag(gpu_name)
    is_high_vram = vram_gb >= 35.0
    niah_lengths = args.niah_lengths or ("4096,16384,32768,65536" if is_high_vram else "4096,16384,32768")
    e2e_configs = args.e2e_configs or (
        "1x4096,1x16384,1x32768,1x65536,4x8192,4x16384,8x4096,8x16384"
        if is_high_vram
        else "1x4096,1x16384,1x32768,4x8192,8x4096,8x16384"
    )
    print(f"Tag: {tag} | High-VRAM: {is_high_vram} | NIAH: {niah_lengths} | E2E: {e2e_configs}", flush=True)

    os.makedirs("benchmarks/results", exist_ok=True)

    if not args.skip_tests:
        print("\n=== Step 1: GPU Correctness & Baseline Parity Suite ===", flush=True)
        rc1 = subprocess.call([
            sys.executable, "-m", "pytest", "-q",
            "tests/test_gpu_correctness.py", "tests/test_baselines.py",
        ])
        if rc1 != 0:
            print(f"GPU tests failed with exit code {rc1}!", flush=True)
            sys.exit(rc1)

    if not args.skip_kernels:
        print("\n=== Step 2: Standalone Fused Triton Decode vs Fastest PyTorch BF16 SDPA ===", flush=True)
        k_out = f"benchmarks/results/kernel_bench_{tag}.json"
        k_cmd = [sys.executable, "benchmarks/bench_kernels.py", "--out", k_out]
        if args.quick_kernels:
            k_cmd.append("--quick")
        rc2 = subprocess.call(k_cmd)
        if rc2 != 0:
            print(f"Kernel benchmark failed with exit code {rc2}!", flush=True)
            sys.exit(rc2)
        shutil.copyfile(k_out, "benchmarks/results/kernel_bench_latest.json")

    if not args.skip_llm:
        print(f"\n=== Step 3: Real-Model Evaluation ({args.model}) ===", flush=True)
        m_slug = args.model.split("/")[-1].lower().replace(".", "").replace("-", "_")
        l_out = f"benchmarks/results/llm_eval_{m_slug}_{tag}.json"
        l_cmd = [
            sys.executable, "benchmarks/eval_real_llm.py",
            "--model", args.model,
            "--niah-lengths", niah_lengths,
            "--e2e-configs", e2e_configs,
            "--e2e-gen-tokens", str(args.e2e_gen_tokens),
            "--ppl-windows", str(args.ppl_windows),
            "--sections", args.sections,
            "--resume",
            "--out", l_out,
        ]
        if args.enable_yarn_factor > 1.0:
            l_cmd += ["--enable-yarn-factor", str(args.enable_yarn_factor)]
        if args.no_baselines:
            l_cmd.append("--no-baselines")
        rc3 = subprocess.call(l_cmd)
        if rc3 != 0:
            print(f"Real-LLM eval failed with exit code {rc3}!", flush=True)
            sys.exit(rc3)
        shutil.copyfile(l_out, "benchmarks/results/llm_eval_latest.json")

    print("\n=== ALL COLAB GPU STEPS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
