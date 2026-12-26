# GeoKV: Sub-3-Bit Geometric KV-Cache Compression & 2-Kernel Fused Triton Decode

**GeoKV** is a sub-3-bit KV-cache compression algorithm and fused Split-KV Triton decode engine designed to strictly Pareto-beat PyTorch BF16 SDPA (`SDPBackend.CUDNN_ATTENTION` with native `enable_gqa=True`) on **both** true total KV memory (counting every single allocated byte: payloads, scales, BF16 attention sinks, local unquantized tail, centering/preconditioner state, shared rotation matrix, codebooks, shared `DeviceScratchPool`, and metadata) and wall-clock long-context / batched decode latency.

## Key Algorithmic & Systems Innovations

1. **Exact Shift-Invariant Centering + Mezzadri Haar Orthogonal Rotation** (`geokv/transforms.py`):
   - Modern LLMs with QKV biases (e.g., `Qwen2.5`) exhibit massive static per-head key DC offsets (measured on `Qwen2.5-1.5B-Instruct` Layer 0: $\|\mu_K\|_2 = 778.6$ vs $\|K - \mu_K\|_2 = 17.4$, a **44.8×** DC-to-signal ratio, i.e., **99.95%** DC energy). Uncentered orthogonal/spherical quantizers (`TurboQuant-MSE`, `QJL`, `PolarQuant`) waste their dynamic range on $\mu_K$ and catastrophically collapse (`PPL = 1236–3485`, `0/5` NIAH).
   - GeoKV subtracts exact per-(batch, layer, KV-head) $\mu_K, \mu_V$ (`256 B/head = 0.0002 b/e`) before deterministic Mezzadri (2007) Haar rotation $R \in O(d)$, and folds $\langle q, \mu_K \rangle$ and $+\mu_V$ **exactly** into the unified Split-LSE epilogue with zero distortion on the DC component.
2. **Asymmetric Secant-K / MSE-V Scaling** (`geokv/config.py`, `geokv/reference.py`, `geokv/quantize.py`):
   - **Keys (3-bit):** Per-token FP16 **Secant** scaling $\beta_K = \|k\|_2^2 / \langle k, \hat{u}_K \rangle$ satisfies the exact deterministic parallel inner-product identity $\langle k, \beta_K \hat{u}_K \rangle = \|k\|_2^2$ (verified to `< 1e-12` in fp64 across all 5 codecs), preserving sharp softmax logits without QJL residual buffers.
   - **Values (2-bit):** Per-token FP16 **$\ell_2$-optimal MSE** scaling $\beta_V = \langle v, \hat{u}_V \rangle / \|\hat{u}_V\|_2^2$ minimizes linear value-aggregation error $\|v - \hat{v}\|_2^2$ without $1/\cos\theta$ norm inflation across deep layers (lifting `Qwen2.5-1.5B` 32K NIAH from `0/5` to **`4/5`** on `GeoKV-BP` and `Qwen2.5-3B` 32K NIAH on 2-bit `GeoKV-VQ_2B` from `3/5` to **`5/5`** at zero speed or byte cost).
   - Configurable `k_scale_mode` / `v_scale_mode` (`"secant"`, `"mse"`, `"norm"`): e.g., `Dual-Secant` (`secant/secant`) achieves `GeoKV-BP` WikiText-2 PPL `+0.14%` (`9.6707`) and `CoT 7/8` at 4K–16K, while `mse/mse` lifts `GeoKV-BM` 1.5B 32K NIAH to `4/5`.
3. **Zero-LUT Register-Decode BitMagic & Shift-LM Codecs + Spherical VQ Family** (`geokv/kernels/decode_fused.py`):
   - `bm` (**default, 2.625 b/e asymptotic**): 3-bit symmetric uniform BitMagic K (`0x4100 | ...` IEEE-754 BF16 bit-construction + scalar `q_sum` fold) + exact 2-bit Gaussian Lloyd-Max V (`selp + xor`). **Zero global LUT gathers.**
   - `bp` (**2.625 b/e asymptotic**): 32-bit register shift-table exact 3-bit Gaussian Lloyd-Max K + exact 2-bit Lloyd-Max V. **Zero global LUT gathers.** Best accuracy/retrieval Pareto point (`15/15` 4K–32K NIAH on 3B, `14/15` on 1.5B, `+1.47%` PPL).
   - `vq` (**2.625 b/e asymptotic**): 4D Sign-Factored Spherical Vector Quantization (`SF-VQ4-256` K / `SF-VQ4-16` V) packed as dual-lane `uint32` L1 LUTs.
   - `vq8` (**2.625 b/e asymptotic**): `SF-VQ4-256` K + 8D `SF-VQ8-256` V.
   - `vq_2b` (**2.125 b/e asymptotic, ~7.4–7.5× compression**): `SF-VQ4-16` on both K and V (`5/5` 32K NIAH on 3B at `2.16 b/e`).
4. **2-Kernel Fused Split-KV Triton Decode Engine** (`geokv/kernels/decode_fused.py`):
   - **Kernel 1 (`@triton.autotune`, `L_BUCKET`-keyed, per-layer direct launch plan)**: Fuses optional `s_k` scaling and orthogonal/matrix Q-rotation directly into 4 lane-grouped BF16 register tiles (zero global `q_rot` roundtrip), then streams packed K & V through TensorCores with wave-quantization-optimal Split-KV.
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

model_id = "Qwen/Qwen2.5-3B-Instruct"
tok = transformers.AutoTokenizer.from_pretrained(model_id)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
).eval()

# Use codec="bm" for peak throughput (up to 3.37x vs BF16 cuDNN) or codec="bp" for peak long-context accuracy
cfg = GeoKVConfig(codec="bp", precond_mode="none")  # 2.625 b/e asymptotic (< 3.0 b/e from 4K+)
with geokv_patched(model), torch.no_grad():
    cache = GeoKVHFCache(cfg, num_layers=model.config.num_hidden_layers)
    inputs = tok("Summarize the key theorem of orthogonal quantization:", return_tensors="pt").to("cuda")
    out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, past_key_values=cache)
    mb = cache.measure_allocated_memory()
    print(f"True KV memory: {mb.true_bits_per_elem:.3f} b/e ({mb.compression_ratio_vs_bf16:.2f}x vs BF16)")
```

---

## Verified HEAD GPU Results (NVIDIA GeForce RTX 3060 12 GB, sm_86, PyTorch 2.11+cu128)

### 1. Standalone Fused Triton Decode vs Fastest PyTorch BF16 SDPA (`benchmarks/results/kernel_bench_rtx3060.json`)

Measured across all 21 shapes (`L = 8K–128K`, `B = 1–16`) against PyTorch's strictly fastest native BF16 SDPA backend (`SDPBackend.CUDNN_ATTENTION`, `enable_gqa=True`). Model-amortized true bits/elem counts **every** allocated byte (packed K/V, FP16 scales, exact BF16 sinks + local window, centering vectors, shared rotation matrix, codec tables, shared `DeviceScratchPool`, and metadata). **All 4 codecs (`BM`, `BP`, `VQ`, `VQ_2B`) strictly beat BF16 cuDNN SDPA on all 21 shapes in pure GPU (CGraph) execution and at `L >= 32K` / batched in WDDM eager mode:**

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

*(Eager Windows WDDM `GeoKV-BM` speedups closely match CGraph: **2.64×–3.21×** across `64K–128K` and `B=4..16, L=32K`; full 21-row breakdown in `benchmarks/results/kernel_bench_rtx3060.json`.)*

---

### 2. Real-Model Head-to-Head Accuracy vs SOTA Baselines (`Qwen/Qwen2.5-1.5B-Instruct`, `benchmarks/results/llm_eval_qwen25_15b_rtx3060.json`)

Measured on identical prompts & windows with strict zero-omission allocated GPU byte accounting across all layers + shared assets + scratch (`+SL` = GeoKV-matched 4 sinks + 32 local window; `+CSL` = additionally gifted GeoKV's exact per-head centering $\mu_K, \mu_V$):

#### WikiText-2 Perplexity (`3 × [4096 + 256]`) & Long-Context NIAH (`4K–32K`, 5 depths each) & Multi-Needle / CoT

| Method | True Bits/Elem (4K / 32K) | WikiText-2 PPL ($\Delta$%) | Top-1 | NIAH 4K | NIAH 16K | NIAH 32K | Multi-Needle (`~5K`) | CoT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Exact` | `16.00 / 16.00` | `9.6570` (`—`) | `100.0%` | `5/5` | `5/5` | `5/5` | `6/6` | `5/8` |
| `KIVI-4bit` *(INT4 baseline)* | `5.01 / 4.57` | `9.6578` (`+0.01%`) | `97.1%` | `5/5` | `5/5` | `5/5` | `6/6` | `5/8` |
| **`GeoKV-BP` (ours, Shift-LM)** | **`2.87 / 2.66`** | **`9.7986` (`+1.47%`)** | **`92.2%`** | **`5/5`** | **`5/5`** | **`4/5`** | **`5/6`** | **`4/8`** |
| `PolarQuant-4b+CSL` *(4-bit + centering)* | `4.03 / —` | `9.8054` (`+1.54%`) | `95.6%` | `—` | `—` | `—` | `—` | `—` |
| **`GeoKV-BM` (ours, BitMagic)** | **`2.87 / 2.66`** | **`9.8125` (`+1.61%`)** | **`93.0%`** | **`5/5`** | **`5/5`** | **`2/5`** | **`6/6`** | **`3/8`** |
| **`GeoKV-VQ` (ours, SF-VQ4)** | **`2.87 / —`** | **`9.9144` (`+2.66%`)** | **`94.0%`** | `—` | `—` | `—` | `—` | `—` |
| `TurboQuant-MSE+CSL` *(+ GeoKV centering)* | `2.79 / 2.65` | `9.9169` (`+2.69%`) | `92.7%` | `5/5` | `5/5` | `4/5` | `6/6` | `5/8` |
| **`GeoKV-VQ_2B` (ours, 2-bit SF-VQ4)** | **`2.36 / 2.16`** | **`9.9337` (`+2.87%`)** | **`89.6%`** | **`4/5`** | **`3/5`** | **`0/5`** | **`5/6`** | **`6/8`** |
| `PolarQuant+CSL` *(+ GeoKV centering)* | `2.79 / 2.65` | `10.1910` (`+5.53%`) | `93.0%` | `5/5` | `5/5` | `0/5` | `6/6` | `4/8` |
| `QJL+CSL` *(+ GeoKV centering)* | `2.86 / 2.71` | `10.4094` (`+7.79%`) | `86.2%` | `5/5` | `0/5` | `0/5` | `3/6` | `3/8` |
| `KIVI-2bit+Sinks` | `3.11 / 2.58` | `10.4491` (`+8.20%`) | `86.6%` | `4/5` | `3/5` | `2/5` | `5/6` | `5/8` |
| `KIVI-2bit` *(paper default)* | `3.09 / —` | `11.0391` (`+14.31%`) | `84.1%` | `—` | `—` | `—` | `—` | `—` |
| `TurboQuant-MSE+SL` *(uncentered paper)* | `2.79 / 2.65` | `1235.93` (`+12698%`) | `12.4%` | `1/5` | `0/5` | `0/5` | `0/6` | `0/8` |
| `PolarQuant+SL` *(uncentered paper)* | `2.79 / —` | `1982.50` (`+20429%`) | `11.3%` | `—` | `—` | `—` | `—` | `—` |
| `QJL+SL` *(uncentered paper)* | `2.86 / —` | `3485.47` (`+35993%`) | `4.6%` | `—` | `—` | `—` | `—` | `—` |

*Scaling ablation note: Default `GeoKVConfig` uses Asymmetric `Secant-K / MSE-V`. Setting `v_scale_mode="secant"` (`Dual-Secant`) further lowers 4K WikiText-2 PPL (`GeoKV-BP` `+0.14%` / `9.6707`, `GeoKV-BM` `+1.14%` / `9.7667`, `CoT 7/8`), while `k_scale_mode="mse", v_scale_mode="mse"` lifts `GeoKV-BM` 1.5B 32K NIAH to `4/5`.*

---

### 3. `Qwen/Qwen2.5-3B-Instruct` Long-Context NIAH & Real `model.generate()` E2E (`benchmarks/results/llm_eval_qwen25_3b_rtx3060.json`)

#### Long-Context NIAH (5 depths each, `GeoKV` Asymmetric Secant-K / MSE-V vs `BF16-Exact`)

| Context Length | `BF16-Exact` | `GeoKV-BM` (`2.66–2.90 b/e`) | **`GeoKV-BP` (`2.66–2.90 b/e`)** | **`GeoKV-VQ_2B` (`2.16–2.39 b/e`, `7.4×`)** |
|---:|---:|---:|---:|---:|
| `4,096` | `5/5` | `5/5` | **`5/5`** | **`5/5`** |
| `16,384` | `5/5` | `4/5` | **`5/5`** | `4/5` |
| `32,768` | `5/5` | **`5/5`** | **`5/5`** | **`5/5`** |

#### Real HuggingFace `model.generate()` End-to-End Throughput, Peak VRAM & True KV Memory

| Model & Shape | `BF16-Exact` (tok/s / Peak / KV) | **`GeoKV-BM`** (tok/s / Speedup / Peak / KV) | **`GeoKV-BP`** (tok/s) | **`GeoKV-VQ_2B`** (tok/s / KV) | Packed-GPU Baselines (tok/s) |
|---|---:|---:|---:|---:|---:|
| `1.5B` `B=1, L=4K` | `26.2` / `5.01 GB` / `113 MB` | **`30.7`** (`1.18×`) / `3.23 GB` / `20 MB` | `29.7` (`1.14×`) | `25.5` (`17 MB`) | `KIVI-4b 20.5`, `QJL 14.3`, `Polar 7.8` |
| `1.5B` `B=1, L=16K` | `10.2` / `5.01 GB` / `449 MB` | **`31.3`** (**3.08×**) / `3.54 GB` / `76 MB` | `29.2` (`2.87×`) | `28.4` (`62 MB`) | `KIVI-4b 10.6`, `QJL 7.4`, `Polar 3.1` |
| `1.5B` `B=1, L=32K` | `5.7` / `5.01 GB` / `897 MB` | **`34.3`** (**6.05×**) / `4.08 GB` / `149 MB` | `31.4` (`5.54×`) | `32.8` (`121 MB`) | `KIVI-4b 6.4`, `QJL 4.4`, `Polar 1.7` |
| `1.5B` `B=4, L=8K` | `22.6` / `4.51 GB` / `900 MB` | **`123.4`** (**5.45×**) / `3.53 GB` / `154 MB` | `121.3` (`5.36×`) | `122.9` (`126 MB`) | `KIVI-4b 49.2`, `QJL 26.6`, `Polar 22.8` |
| `1.5B` `B=8, L=4K` | `45.0` / `4.52 GB` / `903 MB` | **`260.4`** (**5.79×**) / `3.47 GB` / `161 MB` | `259.0` (`5.76×`) | `266.3` (`133 MB`) | `KIVI-4b 105.7`, `QJL 56.0`, `Polar 52.1` |
| `1.5B` `B=8, L=16K` | `0.5`* / `9.13 GB` / `3591 MB` | **`255.3`** (**488×***) / `4.13 GB` / `603 MB` | `212.9` (`407×*`) | `217.8` (`490 MB`) | `KIVI-4b 32.6`, `QJL 16.3`, `Polar 15.0` |
| `3B` `B=1, L=4K` | `16.2` / `8.61 GB` / `145 MB` | **`21.5`** (`1.33×`) / `6.25 GB` / `26 MB` | `22.1` (`1.37×`) | `24.6` (`22 MB`) | `—` |
| `3B` `B=1, L=16K` | `6.2` / `8.61 GB` / `577 MB` | **`23.9`** (**3.83×**) / `6.54 GB` / `97 MB` | `26.0` (`4.17×`) | `26.2` (`79 MB`) | `—` |
| `3B` `B=1, L=32K` | `3.4` / `8.61 GB` / `1153 MB` | **`25.5`** (**7.44×**) / `7.09 GB` / `192 MB` | `24.9` (`7.27×`) | `25.9` (`156 MB`) | `—` |
| `3B` `B=4, L=8K` | `13.4` / `7.90 GB` / `1156 MB` | **`90.0`** (**6.72×**) / `6.48 GB` / `199 MB` | `88.8` (`6.63×`) | `101.4` (`162 MB`) | `—` |
| `3B` `B=4, L=16K` | `0.4`* / `9.88 GB` / `2308 MB` | **`101.3`** (**257×***) / `6.82 GB` / `388 MB` | `92.6` (`235×*`) | `89.0` (`315 MB`) | `—` |
| **`3B` `B=8, L=16K`** | **OOM** (`est KV 4.62 GB`) | **`177.2`** / **`7.26 GB`** / `775 MB` (`2.69 b/e`) | **`184.2`** | **`178.5`** (`630 MB`) | `—` |

*\*Note: Stock HuggingFace `model.generate()` BF16 SDPA falls back to PyTorch's MATH path on GQA and hits Windows WDDM shared-VRAM paging near ~9–10 GB; Section 1 isolates our Triton engine directly against explicitly forced native `SDPBackend.CUDNN_ATTENTION` (`enable_gqa=True`), where GeoKV still achieves **2.46×–3.37×** across 32K–128K and batched decoding.*

---

## Verification & Cloud GPU Workflow

```bash
# 1. Full local CPU + GPU + SOTA baseline + HuggingFace integration test suite (1,036 tests)
pytest -q

# 2. Standalone fused Triton decode vs fastest PyTorch BF16 SDPA benchmark (all 4 codecs, 21 shapes)
python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json

# 3. Real pretrained LLM evaluation (WikiText-2 PPL, NIAH 4K-64K, Multi-Needle, CoT, E2E model.generate())
python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --niah-lengths 4096,16384,32768 --e2e-configs 1x4096,1x16384,1x32768,4x8192,8x4096,8x16384 \
  --resume --out benchmarks/results/llm_eval_qwen25_15b_rtx3060.json

# 4. Automated Colab A100 / L4 / G4 matched-hardware 7B/8B benchmark suite
colab-gpu job --gpu A100,L4,G4 --script benchmarks/colab_run_gpu_suite.py \
  --upload geokv:/content/work/geokv --upload tests:/content/work/tests --upload benchmarks:/content/work/benchmarks \
  --install datasets --install pytest --install accelerate --env COLAB_MODEL=Qwen/Qwen2.5-7B-Instruct \
  --download /content/work/benchmarks/results/kernel_bench_latest.json:benchmarks/results/kernel_bench_cloud.json \
  --download /content/work/benchmarks/results/llm_eval_latest.json:benchmarks/results/llm_eval_qwen25_7b_cloud.json
```

*Cloud GPU status: Automated `colab-gpu job --gpu A100,L4,G4` attempts hit the known upstream `google-colab-cli` `HTTP 503` 30-second timeout on `POST /tun/m/assign` across all three accelerators (zero active sessions left running; `683.56` CCU intact). `benchmarks/colab_run_gpu_suite.py` auto-adapts NIAH/E2E presets to A100 (40/80 GB), G4, or L4 (24 GB) VRAM and writes stable `*_latest.json` receipts ready to run either via `colab-gpu` once `/tun/m/assign` (or Colab Public API `colaboratory.googleapis.com`) is enabled, or directly in a browser Colab A100/L4 notebook.*
