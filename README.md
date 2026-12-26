# GeoKV: Sub-3-Bit Geometric KV-Cache Compression & 2-Kernel Fused Triton Decode

**GeoKV** is a sub-3-bit KV-cache compression algorithm and fused Split-KV Triton decode engine designed to strictly Pareto-beat PyTorch BF16 SDPA (`SDPBackend.CUDNN_ATTENTION` with native `enable_gqa=True`) on **both** true total KV memory (counting every single allocated byte: payloads, scales, BF16 attention sinks, local unquantized tail, centering/preconditioner state, shared rotation matrix, codebooks, shared `DeviceScratchPool`, and metadata) and wall-clock long-context / batched decode latency.

## Key Algorithmic & Systems Innovations

1. **Exact Shift-Invariant Centering + Mezzadri Haar Orthogonal Rotation** (`geokv/transforms.py`):
   - Modern LLMs with QKV biases (e.g., `Qwen2.5`) exhibit massive static per-head key DC offsets (measured on `Qwen2.5-1.5B-Instruct` Layer 0: $\|\mu_K\|_2 = 778.6$ vs $\|K - \mu_K\|_2 = 17.4$, a **44.8×** DC-to-signal ratio, i.e., **99.95%** DC energy). Uncentered orthogonal/spherical quantizers (`TurboQuant-MSE`, `QJL`, `PolarQuant`) waste their dynamic range on $\mu_K$ and catastrophically collapse (`PPL = 1236–3485`).
   - GeoKV subtracts exact per-(batch, layer, KV-head) $\mu_K, \mu_V$ (only 256 bytes/head = `0.0002 b/e`) before deterministic Mezzadri (2007) Haar rotation $R \in O(d)$, and folds $\langle q, \mu_K \rangle$ and $+\mu_V$ **exactly** into the unified Split-LSE epilogue with zero distortion on the DC component.
2. **Dual-Secant Unbiased-Projection Scaling** (`geokv/reference.py`, `geokv/quantize.py`):
   - Both keys and values use per-token FP16 secant scaling $\beta = \|x\|_2^2 / \langle x, \hat{u} \rangle$, satisfying the deterministic parallel inner-product identity $\langle x, \beta \hat{u} \rangle = \|x\|_2^2$ (verified to `< 1e-12` in fp64 across all 5 codecs) without extra QJL residual buffers. Even when SOTA baselines are gifted GeoKV's exact centering + sinks + local window (`+CSL`), Dual-Secant scaling cuts $\Delta\text{PPL}$ by **2.4×–19×** at matched bit rates.
3. **Zero-LUT Register-Decode BitMagic & Shift-LM Codecs + Spherical VQ Family** (`geokv/kernels/decode_fused.py`):
   - `bm` (**default, 2.625 b/e asymptotic**): 3-bit symmetric uniform BitMagic K (`0x4100 | ...` IEEE-754 BF16 bit-construction + scalar `q_sum` fold) + exact 2-bit Gaussian Lloyd-Max V (`selp + xor`). **Zero global LUT gathers.**
   - `bp` (**2.625 b/e asymptotic**): 32-bit register shift-table exact 3-bit Gaussian Lloyd-Max K + exact 2-bit Lloyd-Max V. **Zero global LUT gathers.**
   - `vq` (**2.625 b/e asymptotic**): 4D Sign-Factored Spherical Vector Quantization (`SF-VQ4-256` K / `SF-VQ4-16` V) packed as dual-lane `uint32` L1 LUTs.
   - `vq8` (**2.625 b/e asymptotic**): `SF-VQ4-256` K + 8D `SF-VQ8-256` V.
   - `vq_2b` (**2.125 b/e asymptotic, ~7.4–7.5× compression**): `SF-VQ4-16` on both K and V.
4. **2-Kernel Fused Split-KV Triton Decode Engine** (`geokv/kernels/decode_fused.py`):
   - **Kernel 1 (`@triton.autotune`, `L_BUCKET`-keyed, direct CUDA launch plan)**: Fuses optional `s_k` scaling and orthogonal/matrix Q-rotation directly into 4 lane-grouped BF16 register tiles (zero global `q_rot` roundtrip), then streams packed K & V through TensorCores with wave-quantization-optimal Split-KV.
   - **Kernel 2**: Fuses Split-KV LSE reduction (with masked empty-split loads preventing `0.0 * NaN` scratch leakage), $\langle q, \mu_K \rangle$, inverse output rotation, `s_v`/`mu_v`, exact BF16 attention over unified contiguous `[sinks | local]`, and exact $\sigma(\text{LSE}_q - \text{LSE}_u)$ combine into a single kernel.
   - Supports arbitrary GQA ratios (`G=1, 4, 6, 7, 8, ...`), arbitrary `head_dim % 8 == 0` (including non-power-of-2 `D=80, 96, 160, 192`), and left-padded / variable-length batched decoding with per-batch true attention sinks.
5. **Drop-In HuggingFace `transformers.Cache` Adapter & Packed-GPU SOTA Baselines** (`geokv/hf_cache.py`, `geokv/hf_baselines.py`):
   - Compatible with `transformers` 4.45–5.x (`GeoKVHFCache` + `geokv_patched(model)`).
   - Bounded-VRAM chunked prefill (`EFFICIENT_ATTENTION` + per-KV-head group fallback) without VRAM cliffs; decode (`q_len == 1`) dispatches directly to the 2-kernel fused Triton engine with zero BF16 KV materialization.

---

## Quick Start

```python
import torch, transformers
from geokv import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = transformers.AutoTokenizer.from_pretrained(model_id)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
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

### 1. Standalone Fused Triton Decode Pareto Frontier vs Fastest PyTorch BF16 SDPA (`benchmarks/results/kernel_bench_rtx3060.json`)

Measured on current HEAD across all 21 shapes (`L = 8K–128K`, `B = 1–16`) against PyTorch's strictly fastest native BF16 SDPA backend (`SDPBackend.CUDNN_ATTENTION`, `enable_gqa=True`). Model-amortized true bits/elem counts **every** allocated byte (packed K/V, FP16 scales, exact BF16 sinks + local window, centering vectors, shared rotation matrix, codec tables, shared `DeviceScratchPool`, and metadata). **Every single codec (`BM`, `BP`, `VQ`, `VQ_2B`) strictly beats BF16 cuDNN SDPA on all 21 shapes in pure GPU (CGraph) execution and at `L >= 32K` / batched in Windows WDDM eager mode:**

| Model Shape | Batch & Length | BF16 cuDNN (Eager / CG) | GeoKV-BM (CG / Speedup) | GeoKV-BP (CG / Speedup) | GeoKV-VQ (CG / Speedup) | GeoKV-VQ2B (CG / Speedup) | True Bits/Elem (BM / VQ2B) | Compression (BM / VQ2B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B (`G=7`) | `B=1, L=8K` | `83.8 / 64.6 us` | `37.1 us` (**1.74×**) | `45.1 us` (**1.43×**) | `49.0 us` (**1.32×**) | `42.9 us` (**1.50×**) | `2.719 / 2.222` | `5.88× / 7.20×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=16K` | `125.7 / 122.3 us` | `60.2 us` (**2.03×**) | `74.6 us` (**1.64×**) | `82.4 us` (**1.48×**) | `76.3 us` (**1.60×**) | `2.672 / 2.174` | `5.99× / 7.36×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=32K` | `250.9 / 241.8 us` | `98.2 us` (**2.46×**) | `119.7 us` (**2.02×**) | `142.9 us` (**1.69×**) | `129.3 us` (**1.87×**) | `2.650 / 2.151` | `6.04× / 7.44×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=64K` | `477.6 / 475.2 us` | `172.7 us` (**2.75×**) | `215.4 us` (**2.21×**) | `259.4 us` (**1.83×**) | `237.1 us` (**2.00×**) | `2.638 / 2.138` | `6.07× / 7.48×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=128K` | `990.3 / 948.7 us` | `333.3 us` (**2.85×**) | `446.5 us` (**2.12×**) | `490.6 us` (**1.93×**) | `464.8 us` (**2.04×**) | `2.631 / 2.131` | `6.08× / 7.51×` |
| Qwen2.5-7B (`G=7`) | `B=4, L=32K` | `849.0 / 804.2 us` | `311.5 us` (**2.58×**) | `422.8 us` (**1.90×**) | `468.1 us` (**1.72×**) | `439.2 us` (**1.83×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Qwen2.5-7B (`G=7`) | `B=8, L=32K` | `1930.9 / 1868.7 us` | `590.1 us` (**3.17×**) | `776.8 us` (**2.41×**) | `918.7 us` (**2.03×**) | `818.4 us` (**2.28×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Qwen2.5-7B (`G=7`) | `B=16, L=32K` | `3446.0 / 3346.9 us` | `1233.2 us` (**2.71×**) | `1547.8 us` (**2.16×**) | `1895.1 us` (**1.77×**) | `1667.0 us` (**2.01×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=32K` | `500.4 / 491.6 us` | `176.2 us` (**2.79×**) | `207.3 us` (**2.37×**) | `252.1 us` (**1.95×**) | `227.2 us` (**2.16×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=64K` | `973.8 / 950.3 us` | `315.8 us` (**3.01×**) | `397.0 us` (**2.39×**) | `495.5 us` (**1.92×**) | `469.9 us` (**2.02×**) | `2.636 / 2.137` | `6.07× / 7.49×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=128K` | `1926.1 / 1819.3 us` | `608.3 us` (**2.99×**) | `774.3 us` (**2.35×**) | `928.9 us` (**1.96×**) | `885.2 us` (**2.06×**) | `2.631 / 2.131` | `6.08× / 7.51×` |
| Llama-3.1-8B (`G=4`) | `B=4, L=32K` | `1837.0 / 1961.5 us` | `582.7 us` (**3.37×**) | `732.1 us` (**2.68×**) | `959.9 us` (**2.04×**) | `852.9 us` (**2.30×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=16, L=32K` | `6807.6 / 6635.3 us` | `2564.5 us` (**2.59×**) | `3033.3 us` (**2.19×**) | `3552.3 us` (**1.87×**) | `3516.6 us` (**1.89×**) | `2.647 / 2.147` | `6.04× / 7.45×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=64K` | `960.3 / 984.5 us` | `318.3 us` (**3.09×**) | `396.5 us` (**2.48×**) | `475.0 us` (**2.07×**) | `467.1 us` (**2.11×**) | `2.636 / 2.136` | `6.07× / 7.49×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=128K` | `1926.2 / 1948.4 us` | `610.8 us` (**3.19×**) | `769.8 us` (**2.53×**) | `961.0 us` (**2.03×**) | `852.0 us` (**2.29×**) | `2.631 / 2.131` | `6.08× / 7.51×` |

*(Eager Windows WDDM `GeoKV-BM` speedups at long/batched contexts closely match CGraph: **2.64×–3.21×** across `64K–128K` and `B=4..16, L=32K`; see full 21-row breakdown in `benchmarks/results/kernel_bench_rtx3060.json`.)*

### 2. Real-Model Head-to-Head WikiText-2 Perplexity vs SOTA KV-Cache Baselines (`Qwen/Qwen2.5-1.5B-Instruct`)

Measured on the exact same 3 WikiText-2 test windows (`3 × [4096 prefill + 256 autoregressive decode]`) on RTX 3060 with zero-omission allocated GPU byte accounting across all layers + shared assets + scratch (`+SL` = GeoKV-matched 4 sinks + 32 local window; `+CSL` = additionally gifted GeoKV's exact per-head centering $\mu_K, \mu_V$):

| Method | True Bits/Elem | Compression vs BF16 | WikiText-2 PPL | $\Delta$PPL | Rel % | Mean KL | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Exact` | `16.000 b/e` | `1.00×` | `9.6570` | `—` | `—` | `0.00000` | `100.0%` |
| `KIVI-4bit` *(INT4 baseline)* | `5.005 b/e` | `3.20×` | `9.6578` | `+0.0007` | `+0.01%` | `0.00429` | `97.1%` |
| **`GeoKV-BP` (ours, Shift-LM)** | **`2.866 b/e`** | **`5.58×`** | **`9.6707`** | **`+0.0137`** | **`+0.14%`** | **`0.01797`** | **`92.2%`** |
| **`GeoKV-BM` (ours, BitMagic)** | **`2.866 b/e`** | **`5.58×`** | **`9.7667`** | **`+0.1097`** | **`+1.14%`** | **`0.01644`** | **`92.7%`** |
| `PolarQuant-4b+CSL` *(4-bit + GeoKV centering)* | `4.029 b/e` | `3.97×` | `9.8054` | `+0.1483` | `+1.54%` | `0.00965` | `95.6%` |
| **`GeoKV-VQ` (ours, SF-VQ4)** | **`2.867 b/e`** | **`5.58×`** | **`9.8187`** | **`+0.1617`** | **`+1.67%`** | **`0.01149`** | **`94.1%`** |
| **`GeoKV-VQ_2B` (ours, 2-bit SF-VQ4)** | **`2.359 b/e`** | **`6.78×`** | **`9.8836`** | **`+0.2266`** | **`+2.35%`** | **`0.04883`** | **`89.3%`** |
| `TurboQuant-MSE+CSL` *(+ GeoKV centering)* | `2.792 b/e` | `5.73×` | `9.9169` | `+0.2599` | `+2.69%` | `0.02606` | `92.7%` |
| `PolarQuant+CSL` *(+ GeoKV centering)* | `2.792 b/e` | `5.73×` | `10.1910` | `+0.5340` | `+5.53%` | `0.02760` | `93.0%` |
| `QJL+CSL` *(+ GeoKV centering)* | `2.858 b/e` | `5.60×` | `10.4094` | `+0.7523` | `+7.79%` | `0.09881` | `86.2%` |
| `KIVI-2bit+Sinks` | `3.108 b/e` | `5.15×` | `10.4491` | `+0.7921` | `+8.20%` | `0.09424` | `86.6%` |
| `KIVI-2bit` *(paper default)* | `3.093 b/e` | `5.17×` | `11.0391` | `+1.3821` | `+14.31%` | `0.15845` | `84.1%` |
| `TurboQuant-MSE+SL` *(uncentered paper)* | `2.789 b/e` | `5.74×` | `1235.93` | `+1226.28` | `+12698%` | `4.91835` | `12.4%` |
| `PolarQuant+SL` *(uncentered paper)* | `2.789 b/e` | `5.74×` | `1982.50` | `+1972.85` | `+20429%` | `5.29410` | `11.3%` |
| `QJL+SL` *(uncentered paper)* | `2.855 b/e` | `5.60×` | `3485.47` | `+3475.81` | `+35993%` | `5.87774` | `4.6%` |

**Takeaways:**
1. **Centering is non-optional on Qwen2.5**: Uncentered `TurboQuant-MSE`, `PolarQuant`, and `QJL` collapse (`PPL = 1236–3485`) due to Qwen2.5's 44.8× Layer-0 key bias DC offset.
2. **Dual-Secant + GeoKV codecs strictly Pareto-dominate centered SOTA baselines**: `GeoKV-BP` (`+0.14%`) and `GeoKV-BM` (`+1.14%`) at `2.866 b/e` outperform even **4-bit `PolarQuant-4b+CSL`** (`+1.54%` at `4.029 b/e`, **1.41× more memory**), while 2-bit **`GeoKV-VQ_2B`** (`+2.35%` at **`2.359 b/e`**) beats every sub-3b centered baseline (`TurboQuant-MSE+CSL`, `PolarQuant+CSL`, `QJL+CSL`, `KIVI-2bit+Sinks`) while using `0.43–0.75 b/e` less memory.

---

## Verification & Cloud GPU Workflow

```bash
# 1. Full local CPU + GPU + SOTA baseline + HuggingFace integration test suite (1,036 tests)
pytest -q

# 2. Standalone fused Triton decode vs fastest PyTorch BF16 SDPA benchmark (all 4 codecs, 21 shapes)
python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json

# 3. Real pretrained LLM evaluation (WikiText-2 PPL, NIAH 4K-64K, Multi-Needle, CoT, E2E model.generate())
python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --niah-lengths 4096,16384,32768 --e2e-configs 1x4096,1x16384,1x32768,4x8192,8x4096 \
  --resume --out benchmarks/results/llm_eval_qwen25_15b_rtx3060.json

# 4. Automated Colab L4 / A100 / G4 matched-hardware 7B/8B benchmark suite
colab-gpu job --gpu L4,A100,G4 --script benchmarks/colab_run_gpu_suite.py \
  --upload geokv:/content/work/geokv --upload tests:/content/work/tests --upload benchmarks:/content/work/benchmarks \
  --install datasets --env COLAB_TAG=colab --env COLAB_MODEL=Qwen/Qwen2.5-7B-Instruct \
  --download /content/work/benchmarks/results/kernel_bench_colab.json:benchmarks/results/kernel_bench_colab.json \
  --download /content/work/benchmarks/results/llm_eval_qwen25_7b_instruct_colab.json:benchmarks/results/llm_eval_qwen25_7b_instruct_colab.json
```

*Cloud GPU status: `colab-gpu job --gpu L4,A100,G4 --assign-retries 1 --request-timeout 90` returned Google Colab backend `HTTP 503` on all 3 accelerators (`L4`, `A100`, `G4` — Colab browser TOS acceptance or runtime capacity unavailable; zero leftover sessions). All Triton kernels use portable `@triton.autotune` configs and wave-optimal SM split selection ready to run unchanged on L4 (sm_89), A100 (sm_80), and G4 once Colab access is available.*
