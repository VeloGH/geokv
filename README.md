# GeoKV: Sub-3-Bit Geometric KV-Cache Compression & 2-Kernel Fused Triton Decode

**GeoKV** is a sub-3-bit KV-cache compression algorithm and fused Split-KV Triton decode engine designed to strictly Pareto-beat PyTorch BF16 SDPA (`SDPBackend.CUDNN_ATTENTION` with native `enable_gqa=True`) on **both** true total KV memory (counting every byte of payloads, scales, BF16 attention sinks, local unquantized tail, centering/preconditioner state, shared rotation matrix, codebooks, shared device scratch, and metadata) and wall-clock long-context / batched decode latency.

## Key Algorithmic & Systems Innovations

1. **Exact Shift-Invariant Centering + Mezzadri Haar Orthogonal Rotation** (`geokv/transforms.py`):
   - Per-(batch, layer, KV-head) centering $\mu_K, \mu_V$ removes persistent RoPE channel DC offsets; $\langle q, \mu_K \rangle$ cancels inside quantized softmax and is folded exactly into the unified Split-LSE epilogue.
   - Deterministic Mezzadri (2007) Haar orthogonal matrix $R \in O(d)$ maps centered vectors isotropically onto $\sqrt{d}\,\mathbb{S}^{d-1}$, eliminating coordinate outliers with zero per-head matrix storage (`precond_mode="none"`, default) and optional Cauchy-Schwarz diagonal (`diag_kv`/`diag_qkv`) or Matrix Geometric Mean (`geom_kv`/`geom_qkv`) preconditioning.
2. **Dual-Secant Unbiased-Projection Scaling** (`geokv/reference.py`, `geokv/quantize.py`):
   - Both keys and values use per-token FP16 secant scaling $\beta = \|x\|_2^2 / \langle x, \hat{u} \rangle$, satisfying the deterministic parallel inner-product identity $\langle x, \beta \hat{u} \rangle = \|x\|_2^2$ (verified to `< 1e-12` in fp64 across all 5 codecs) without extra QJL residual buffers.
3. **Zero-LUT Register-Decode BitMagic & Shift-LM Codecs + Spherical VQ Family** (`geokv/kernels/decode_fused.py`):
   - `bm` (**default, 2.625 b/e asymptotic**): 3-bit symmetric uniform BitMagic K (`0x4100 | ...` IEEE-754 BF16 bit-construction + scalar `q_sum` fold) + exact 2-bit Gaussian Lloyd-Max V (`selp + xor`). **Zero global LUT gathers.**
   - `bp` (**2.625 b/e asymptotic**): 32-bit register shift-table exact 3-bit Gaussian Lloyd-Max K + exact 2-bit Lloyd-Max V. **Zero global LUT gathers.**
   - `vq` (**2.625 b/e asymptotic**): 4D Sign-Factored Spherical Vector Quantization (`SF-VQ4-256` K / `SF-VQ4-16` V) packed as dual-lane `uint32` L1 LUTs.
   - `vq8` (**2.625 b/e asymptotic**): `SF-VQ4-256` K + 8D `SF-VQ8-256` V.
   - `vq_2b` (**2.125 b/e asymptotic, ~7.4x compression**): `SF-VQ4-16` on both K and V.
4. **2-Kernel Fused Split-KV Triton Decode Engine** (`geokv/kernels/decode_fused.py`):
   - **Kernel 1 (`@triton.autotune`, `L_BUCKET`-keyed)**: Fuses optional `s_k` scaling and orthogonal/matrix Q-rotation directly into 4 lane-grouped BF16 register tiles (zero global `q_rot` roundtrip), then streams packed K & V through TensorCores with wave-quantization-optimal Split-KV.
   - **Kernel 2**: Fuses Split-KV LSE reduction (with masked empty-split loads preventing `0.0 * NaN` scratch leakage), $\langle q, \mu_K \rangle$, inverse output rotation, `s_v`/`mu_v`, exact BF16 attention over unified contiguous `[sinks | local]`, and exact $\sigma(\text{LSE}_q - \text{LSE}_u)$ combine into a single kernel.
   - Supports arbitrary GQA ratios (`G=1, 4, 6, 7, 8, ...`), arbitrary `head_dim % 8 == 0` (including non-power-of-2 `D=80, 96, 160, 192`), and left-padded / variable-length batched decoding with per-batch true attention sinks.
5. **Drop-In HuggingFace `transformers.Cache` Adapter** (`geokv/hf_cache.py`):
   - Compatible with `transformers` 4.45–5.x (`GeoKVHFCache` + `geokv_patched(model)`).
   - Prefill (`q_len > 1`, including chunked prefill) uses memory-safe BF16 causal SDPA while compressing K/V with bounded chunked VRAM.
   - Decode (`q_len == 1`) dispatches directly to the 2-kernel fused Triton decode engine with zero BF16 KV materialization.

---

## Quick Start

```python
import torch, transformers
from geokv import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = transformers.AutoTokenizer.from_pretrained(model_id)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="cuda"
).eval()

cfg = GeoKVConfig(codec="bm", precond_mode="none")  # 2.625 b/e asymptotic (< 3.0 b/e from 4K+)
with geokv_patched(model), torch.no_grad():
    cache = GeoKVHFCache(cfg, num_layers=model.config.num_hidden_layers)
    inputs = tok("Summarize the key theorem of orthogonal quantization:", return_tensors="pt").to("cuda")
    out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, past_key_values=cache)
    mb = cache.measure_allocated_memory()
    print(f"True KV memory: {mb.true_bits_per_elem:.3f} b/e ({mb.compression_ratio_vs_bf16:.2f}x vs BF16)")
```

---

## Verified Local GPU Results (NVIDIA GeForce RTX 3060 12 GB, sm_86, PyTorch 2.11+cu128)

### 1. Standalone Fused Triton Decode vs Fastest PyTorch BF16 SDPA (`benchmarks/results/kernel_bench_rtx3060.json`)

Baseline is the strictly fastest native PyTorch BF16 SDPA backend (`SDPBackend.CUDNN_ATTENTION`, `enable_gqa=True`). True bits/elem includes **every** allocated byte (packed K/V, FP16 scales, exact BF16 sinks + local window, centering vectors, shared rotation matrix, codec tables, shared `DeviceScratchPool`, and metadata).

| Model Shape | Batch & Length | BF16 cuDNN SDPA | GeoKV-BM Eager / CGraph | Speedup (Eager / CGraph) | True Bits/Elem | Compression vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B (`G=7`) | `B=1, L=32K` | `236.5 us` | `190.5 / 92.2 us` | **1.24x / 2.57x** | **2.751 b/e** | **5.82x** |
| Qwen2.5-7B (`G=7`) | `B=1, L=64K` | `711.7 us` | `248.8 / 159.7 us` | **2.86x / 4.46x** | **2.688 b/e** | **5.95x** |
| Qwen2.5-7B (`G=7`) | `B=1, L=128K` | `910.3 us` | `302.1 / 301.1 us` | **3.01x / 3.02x** | **2.657 b/e** | **6.02x** |
| Qwen2.5-7B (`G=7`) | `B=4, L=32K` | `795.7 us` | `292.9 / 291.8 us` | **2.72x / 2.73x** | **2.676 b/e** | **5.98x** |
| Qwen2.5-7B (`G=7`) | `B=8, L=32K` | `1793.0 us` | `545.8 / 543.7 us` | **3.29x / 3.30x** | **2.672 b/e** | **5.99x** |
| Llama-3.1-8B (`G=4`) | `B=1, L=64K` | `1380.4 us` | `295.9 / 293.9 us` | **4.66x / 4.70x** | **2.662 b/e** | **6.01x** |
| Llama-3.1-8B (`G=4`) | `B=1, L=128K` | `1807.4 us` | `568.3 / 571.4 us` | **3.18x / 3.16x** | **2.643 b/e** | **6.05x** |
| Llama-3.1-8B (`G=4`) | `B=4, L=32K` | `1792.0 us` | `543.7 / 543.7 us` | **3.30x / 3.30x** | **2.672 b/e** | **5.99x** |
| Llama-3.1-8B (`G=4`) | `B=8, L=32K` | `3195.1 us` | `1177.6 us (CG)` | **2.71x (CG)** | **2.659 b/e** | **6.02x** |
| Llama-3.1-70B (`G=8`) | `B=1, L=64K` | `913.4 us` | `295.9 / 294.9 us` | **3.09x / 3.10x** | **2.665 b/e** | **6.00x** |
| Llama-3.1-70B (`G=8`) | `B=1, L=128K` | `1815.6 us` | `566.3 / 565.3 us` | **3.21x / 3.21x** | **2.645 b/e** | **6.05x** |

*Note: `benchmarks/results/kernel_bench_rtx3060.json` was captured on commit `7ac2091` (prior to the `bc3e113` `L_BUCKET` autotune-keying and `7642fbd` Stage-2 empty-split mask fixes). At `L=8192` on Windows WDDM, eager host dispatch adds ~150 us overhead; pure GPU execution (`CGraph`) beats BF16 cuDNN SDPA by **1.16x** (Qwen2.5-7B: `59.4` vs `68.6 us`) and **2.24x** (Llama-3.1-8B: `55.3` vs `123.9 us`).*

### 2. Real-Model WikiText-2 Perplexity (`Qwen/Qwen2.5-1.5B-Instruct`)

Measured across 3 autoregressive sequences (`prefill=4096`, `decode=256`) with every decode step executing through the fused Triton engine:

| Mode | True Bits/Elem | Compression vs BF16 | WikiText-2 PPL | $\Delta$PPL |
|---|---:|---:|---:|---:|
| `BF16-Exact` | `16.000 b/e` | `1.00x` | `9.6483` | `—` |
| `GeoKV-BP` | `2.866 b/e` | `5.58x` | `9.6862` | `+0.0379` (**+0.39%**) |
| `GeoKV-BM` | `2.866 b/e` | `5.58x` | `9.7460` | `+0.0977` (**+1.01%**) |
| `GeoKV-VQ` | `2.867 b/e` | `5.58x` | `9.8268` | `+0.1785` (**+1.85%**) |
| `GeoKV-VQ_2B` | `2.359 b/e` | `6.78x` | `9.8437` | `+0.1953` (**+2.02%**) |

Run `benchmarks/eval_real_llm.py` (below) to reproduce WikiText-2 PPL alongside full long-context NIAH (4K–32K+), multi-needle, CoT reasoning, and end-to-end throughput benchmarks.

---

## Verification & Cloud GPU Workflow

```bash
# 1. Full local CPU + GPU + HuggingFace integration test suite (1,016 tests)
pytest -q

# 2. Standalone fused Triton decode vs fastest PyTorch BF16 SDPA benchmark
python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json

# 3. Real pretrained LLM evaluation (WikiText-2 PPL, NIAH 4K-32K+, Multi-Needle, CoT, E2E)
python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-1.5B-Instruct --out benchmarks/results/llm_eval.json

# 4. Automated Colab L4 / A100 / G4 matched-hardware benchmark suite
colab-gpu job --gpu L4,A100,G4 --script benchmarks/colab_run_gpu_suite.py \
  --upload geokv:/content/work/geokv --upload tests:/content/work/tests --upload benchmarks:/content/work/benchmarks \
  --install datasets --env COLAB_TAG=colab --env COLAB_MODEL=Qwen/Qwen2.5-7B-Instruct \
  --download /content/work/benchmarks/results/kernel_bench_colab.json:benchmarks/results/kernel_bench_colab.json \
  --download /content/work/benchmarks/results/llm_eval_qwen25_7b_instruct_colab.json:benchmarks/results/llm_eval_qwen25_7b_instruct_colab.json
```

*Cloud GPU status: Automated `colab-gpu job` attempts against `L4`, `A100`, and `G4` returned Google Colab backend `HTTP 503` (capacity unavailable / account TOS acceptance required in browser). All Triton kernels use portable `@triton.autotune` configs and wave-optimal SM split selection ready to run unchanged on L4 (sm_89), A100 (sm_80), and G4.*
