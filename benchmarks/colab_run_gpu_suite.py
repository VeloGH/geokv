"""Colab GPU entrypoint: runs GPU correctness suite + standalone Triton kernel benchmark."""

from __future__ import annotations

import os
import subprocess
import sys

WORK_DIR = "/content/work"
os.chdir(WORK_DIR)
sys.path.insert(0, WORK_DIR)
os.environ["PYTHONPATH"] = WORK_DIR

print("=== Environment Check ===")
import torch
import triton
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Triton:", triton.__version__)
print("GPU:", torch.cuda.get_device_name(0), "Capability:", torch.cuda.get_device_capability(0))

print("\n=== Step 1: GPU Correctness Suite vs Independent fp64 Oracle ===")
rc = subprocess.call([sys.executable, "-m", "pytest", "-v", "tests/test_gpu_correctness.py"])
if rc != 0:
    print(f"GPU correctness tests failed with exit code {rc}!")
    sys.exit(rc)

print("\n=== Step 2: Standalone Fused Triton Decode vs PyTorch BF16 SDPA Benchmark ===")
rc2 = subprocess.call(
    [sys.executable, "benchmarks/bench_kernels.py", "--out", "benchmarks/results/kernel_bench_L4.json"]
)
sys.exit(rc2)
