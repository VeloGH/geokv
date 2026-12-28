# GeoKV: Sub-3-Bit Geometric KV-Cache Compression & 2-Kernel Fused Triton Decode

**GeoKV** is a sub-3-bit KV-cache compression algorithm and fused Split-KV Triton decode engine designed to strictly Pareto-beat PyTorch BF16 SDPA (native Flash / cuDNN GQA with `enable_gqa=True`) on **both** true total KV memory (counting every single allocated byte: payloads, scales, BF16 attention sinks, local unquantized tail, centering/preconditioner state, shared rotation matrix, codebooks, live scratch workspaces, and metadata) and wall-clock long-context / batched decode latency.

## At a Glance: End-to-End Dense `GeoKV-BM` vs BF16 (`Qwen/Qwen2.5-3B-Instruct`, RTX 3060 12 GB)

Single-session paired prefill + 512-token rollout on real WikiText-2 prompts ([prefill_crossover_qwen25_3b_rtx3060.json](benchmarks/results/prefill_crossover_qwen25_3b_rtx3060.json)). Replacing continuation-chunked prefill (`540` `dequantize_all_bf16()` calls reconstructing `9,720 MiB` of BF16 KV on `1×32K`) with single-pass dense layerwise prefill (`prefill_layerwise_dense`, `0` reconstructions, `0 MiB` host transfer with GPU-staged `H`) beats both stock `DynamicCache` and a preallocated fixed-capacity cuDNN BF16 cache starting at **`<= 32` generated tokens**, saves **`0.91–1.39 GiB`** peak VRAM (`6.0×` KV compression), and cuts paired KL divergence by **`2.7×–3.0×`** vs chunked GeoKV:

| Shape & Method (`codec="bm"`, `chunk=2048`) | KV Storage (True b/e) | Peak VRAM | Paired Quality (`64t`: PPL / KL / Top-1) | TTFT | Wall `32t / 128t / 256t / 512t` | ITL `med / p95` (`512t`)* | First Win (`vs Prealloc / Dyn`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1×32K` `BF16` *(prealloc cuDNN)* | `1,170.0 MiB` (`16.00 b`) | `7,547 MiB` | `15.552` / `0.0000` / `100.0%` | `26.35 s` | `27.79 / 32.66 / 38.09 / 48.29 s` | `39.8 / 62.9 ms` | `baseline` |
| `1×32K` `BF16` *(stock DynamicCache)* | `1,170.0 MiB` (`16.00 b`) | `7,913 MiB` | `15.552` / `0.0000` / `100.0%` | `27.33 s` | `37.84 / 70.19 / 113.49 / 194.80 s` | `325.2 / 359.2 ms` | `baseline` |
| `1×32K` `GeoKV-BM` *(chunked prefill)* | `194.0 MiB` (`2.65 b`) | `6,606 MiB` | `15.954 (+2.59%)` / `0.0565` / `87.5%` | `29.05 s` | `30.27 / 34.17 / 39.44 / 69.48 s` | `43.6 / 170.0 ms` | `none / 32t` |
| **`1×32K` `GeoKV-BM` *(layerwise GPU)*** | **`194.0 MiB` (`2.65 b`)** | **`6,523 MiB`** | **`15.950 (+2.55%)` / `0.0186` / `92.2%`** | **`16.95 s`** | **`18.22 / 22.18 / 27.53 / 38.45 s`** | **`35.6 / 94.3 ms`** | **`32t / 32t`** |
| `1×32K` `GeoKV-BM` *(layerwise CPU-H)* | `194.0 MiB` (`2.65 b`) | `6,403 MiB` | *(exact same prefill as GPU-H)* | `19.84 s` | `21.23 / 25.14 / 30.21 / 41.44 s` | `35.4 / 93.6 ms` | `32t / 32t` |
| `4×8K` `BF16` *(prealloc cuDNN)* | `1,224.0 MiB` (`16.00 b`) | `7,437 MiB` | `2.699` / `0.0000` / `100.0%` | `14.25 s` | `18.15 / 30.66 / 45.77 / 74.97 s` | `110.0 / 194.4 ms` | `baseline` |
| `4×8K` `BF16` *(stock DynamicCache)* | `1,223.9 MiB` (`16.00 b`) | `8,008 MiB` | `2.699` / `0.0000` / `100.0%` | `14.05 s` | `23.84 / 52.69 / 92.38 / 173.45 s` | `312.4 / 324.6 ms` | `baseline` |
| `4×8K` `GeoKV-BM` *(chunked prefill)* | `207.5 MiB` (`2.71 b`) | `6,435 MiB` | `2.938 (+8.85%)` / `0.0322` / `92.2%` | `21.99 s` | `26.18 / 38.65 / 56.25 / 70.27 s` | `89.7 / 221.2 ms` | `512t / 128t` |
| **`4×8K` `GeoKV-BM` *(layerwise GPU)*** | **`207.5 MiB` (`2.71 b`)** | **`6,528 MiB`** | **`2.890 (+7.05%)` / `0.0120` / `95.3%`** | **`13.08 s`** | **`16.99 / 28.72 / 45.35 / 77.44 s`†** | **`105.1 / 274.8 ms`** | **`32t / 32t`** |
| `4×8K` `GeoKV-BM` *(layerwise CPU-H)* | `207.5 MiB` (`2.71 b`) | `6,408 MiB` | *(exact same prefill as GPU-H)* | `17.97 s` | `22.05 / 34.13 / 49.79 / 80.70 s` | `103.0 / 273.5 ms` | `none / 32t` |

*\*Profiling breakdown (`1×32K`): `geokv_chunked` runs `540` `dequantize_all_bf16()` calls (`9,720.0 MiB`, `2.78 s` dequant + `1.63 s` quant + `15.68 s` expanded-head SDPA); `geokv_layerwise_gpu` runs `0` dequants (`0 MiB` host transfer, `6.82 s` native cuDNN GQA SDPA + `1.05 s` one-shot pack); `geokv_layerwise_cpuh` trades `-120 MiB` peak VRAM for `13,952 MiB` PCIe transfers (`2.73 s` on `1×32K`, `5.52 s` on `4×8K`). GeoKV's `p95` ITL reflects the 1-in-16 decode step that flushes `flush_block=16` tokens across all 36 layers. †On `4×8K`, `geokv_layerwise_gpu` beat preallocated BF16 at `32t`, `128t`, and `256t`, while transient Windows host CPU contention during the `4×8K` pass raised all modes' ITL and flush-step p95 so `512t` trailed preallocated BF16 by `+2.47 s` (in an idle-CPU `4×8K` run on the same commit, `geokv_layerwise_gpu` recorded `31.16 s` vs `32.53 s` at `512t`, `33.0 ms` vs `35.4 ms` median ITL). Preallocated BF16 was numerically verified against `DynamicCache` (`19/32` and `32/32` exact prefix tokens, zero NaNs, `18,396/18,396` cuDNN decode hits).*

## Key Algorithmic & Systems Innovations

1. **Exact Shift-Invariant Centering + Mezzadri Haar Orthogonal Rotation** (`geokv/transforms.py`):
   - Modern LLMs with QKV biases (e.g., `Qwen2.5`) exhibit massive static per-head key DC offsets (measured on `Qwen2.5-1.5B-Instruct` Layer 0: $\|\mu_K\|_2 = 778.6$ vs $\|K - \mu_K\|_2 = 17.4$, a **44.8×** DC-to-signal ratio, i.e., **99.95%** DC energy). Uncentered orthogonal/spherical quantizers (`TurboQuant-MSE`, `QJL`, `PolarQuant`) waste their dynamic range on $\mu_K$ and catastrophically collapse (`PPL = 16.5–11,126.6`, `0/5` 16K–32K NIAH on `Qwen2.5-7B-Instruct`).
   - GeoKV subtracts exact per-(batch, layer, KV-head) $\mu_K, \mu_V$ (`256 B/head = 0.0002 b/e`) before deterministic Mezzadri (2007) Haar rotation $R \in O(d)$, and folds $\langle q, \mu_K \rangle$ and $+\mu_V$ **exactly** into the unified Split-LSE epilogue with zero distortion on the DC component.
   - Across both QKV-biased (`Qwen2.5-1.5B / 3B / 7B`) and non-biased (`Meta-Llama-3.1-8B-Instruct`) architectures, GeoKV decisively beats every uncentered sub-3-bit paper baseline on WikiText-2 (`768` evaluated tokens across `3 × 256` windows) and achieves the lowest sub-3-bit KL divergence across all tested models. On `Qwen2.5-7B`, `TurboQuant-MSE+CSL` (gifted GeoKV's centering + sinks + local window) records slightly lower PPL (`7.0092` vs `GeoKV-VQ`'s `7.0454`) at higher KL (`0.0234` vs `0.0150`) and lower top-1 agreement (`92.2%` vs `93.2%`); on `Llama-3.1-8B` and `Qwen2.5-1.5B`, GeoKV wins on both PPL and KL.
2. **Asymmetric Secant-K / MSE-V Scaling** (`geokv/config.py`, `geokv/reference.py`, `geokv/quantize.py`):
   - **Keys (3-bit):** Per-token FP16 **Secant** scaling $\beta_K = \|k\|_2^2 / \langle k, \hat{u}_K \rangle$ satisfies the exact deterministic parallel inner-product identity $\langle k, \beta_K \hat{u}_K \rangle = \|k\|_2^2$ in exact arithmetic (verified to `< 1e-12` in fp64 across all 5 codecs; arbitrary-query logit fidelity under FP16 scales is evaluated empirically via real-LLM KL/NIAH below), preserving sharp softmax logits without QJL residual buffers.
   - **Values (2-bit):** Per-token FP16 **$\ell_2$-optimal MSE** scaling $\beta_V = \langle v, \hat{u}_V \rangle / \|\hat{u}_V\|_2^2$ minimizes linear value-aggregation error $\|v - \hat{v}\|_2^2$ without $1/\cos\theta$ norm inflation across deep layers (lifting `Qwen2.5-1.5B` 32K NIAH from `0/5` to **`4/5`** on `GeoKV-BP` and `Qwen2.5-3B` 32K NIAH on 2-bit `GeoKV-VQ_2B` from `3/5` to **`5/5`** at zero speed or byte cost).
   - Configurable `k_scale_mode` / `v_scale_mode` (`"secant"`, `"mse"`, `"norm"`).
3. **Zero-LUT Register-Decode BitMagic & Shift-LM Codecs + Spherical VQ Family** (`geokv/kernels/decode_fused.py`):
   - `bm` (**default, 2.625 b/e asymptotic**): 3-bit symmetric uniform BitMagic K (`0x4100 | ...` IEEE-754 BF16 bit-construction + scalar `q_sum` fold) + exact 2-bit Gaussian Lloyd-Max V (`selp + xor`). **Zero global LUT gathers.** Peak throughput across all shapes (up to **5.65×** eager / **5.52×** CGraph vs native Flash/cuDNN GQA on L4).
   - `bp` (**2.625 b/e asymptotic**): 32-bit register shift-table exact 3-bit Gaussian Lloyd-Max K + exact 2-bit Lloyd-Max V. **Zero global LUT gathers.**
   - `vq` (**2.625 b/e asymptotic**): 4D Sign-Factored Spherical Vector Quantization (`SF-VQ4-256` K / `SF-VQ4-16` V) packed as dual-lane `uint32` L1 LUTs. Lowest sub-3-bit perplexity (`+0.07%` on `Qwen2.5-7B`, `+0.78%` on `Llama-3.1-8B`).
   - `vq8` (**2.625 b/e asymptotic**): `SF-VQ4-256` K + 8D `SF-VQ8-256` V.
   - `vq_2b` (**2.125 b/e asymptotic, ~7.4–7.5× compression**): `SF-VQ4-16` on both K and V (`15/15` 4K–32K NIAH on `Llama-3.1-8B` at `2.16 b/e`, `5/5` 32K NIAH on `Qwen2.5-3B`).
4. **2-Kernel Fused Split-KV Triton Decode Engine** (`geokv/kernels/decode_fused.py`):
   - **Kernel 1 (`@triton.autotune`, `L_BUCKET`-keyed, per-layer direct launch plan)**: Fuses optional `s_k` scaling and orthogonal/matrix Q-rotation directly into 4 lane-grouped BF16 register tiles (zero global `q_rot` roundtrip), then streams packed K & V through TensorCores with wave-quantization-optimal Split-KV.
   - **Kernel 2**: Fuses Split-KV LSE reduction (with masked empty-split loads preventing `0.0 * NaN` scratch leakage), $\langle q, \mu_K \rangle$, inverse output rotation, `s_v`/`mu_v`, exact BF16 attention over unified contiguous `[sinks | local]`, and exact $\sigma(\text{LSE}_q - \text{LSE}_u)$ combine into a single kernel.
   - Supports arbitrary GQA ratios (`G=1, 4, 6, 7, 8, ...`), arbitrary `head_dim % 8 == 0` (including non-power-of-2 `D=80, 96, 160, 192`), and left-padded / variable-length batched decoding with per-batch true attention sinks.
5. **Drop-In HuggingFace `transformers.Cache` Adapter, Single-Pass Dense Layerwise Prefill & Packed-GPU Baselines** (`geokv/hf_cache.py`, `geokv/layerwise_prefill.py`, `geokv/hf_baselines.py`):
   - Compatible with `transformers` **4.48** through **5.27+** (`ALL_ATTENTION_FUNCTIONS` was introduced in `transformers 4.48.0`; `GeoKVHFCache` implements `is_linear`, `is_croppable`, `is_dummy`, `batch_size`, `reset`, `reorder_cache`, `batch_select_indices`, and `batch_repeat_interleave` cleanly, honors per-layer `sliding_window` masks, and isolates per-stream/per-graph CUDA scratch workspaces).
   - Provides both standard drop-in `model.generate()` chunked prefill AND `prefill_layerwise_dense()` for long prompts (keeping 1 layer of BF16 K/V live, running native GQA Flash/cuDNN causal SDPA, and packing each layer once with zero `dequantize_all_bf16()` reconstruction); decode (`q_len == 1`) dispatches directly to the 2-kernel fused Triton engine.

---

## Quick Start

```python
import torch, transformers
from geokv import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched
from geokv.layerwise_prefill import prefill_layerwise_dense

model_id = "Qwen/Qwen2.5-7B-Instruct"
tok = transformers.AutoTokenizer.from_pretrained(model_id)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
).eval()

# Option A: Drop-in HuggingFace model.generate()
# codec="bm" for peak decode throughput; codec="bp" / "vq" for peak accuracy
cfg = GeoKVConfig(codec="bm", precond_mode="none")  # 2.625 b/e asymptotic (< 3.0 b/e from 4K+)
with geokv_patched(model), torch.no_grad():
    cache = GeoKVHFCache(cfg, num_layers=model.config.num_hidden_layers)
    inputs = tok("Summarize the key theorem of orthogonal quantization:", return_tensors="pt").to("cuda")
    out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, past_key_values=cache)
    mb = cache.measure_allocated_memory()
    print(f"True KV memory: {mb.true_bits_per_elem:.3f} b/e ({mb.compression_ratio_vs_bf16:.2f}x vs BF16)")

# Option B: Zero-reconstruction single-pass layerwise prefill for long prompts (16K-64K+)
cache_lw = GeoKVHFCache(cfg, num_layers=model.config.num_hidden_layers, expected_total_len=33280)
last_logits, prefill_stats = prefill_layerwise_dense(model, inputs["input_ids"], cache_lw, expected_gen_tokens=512)
```

---

## Verified Cloud GPU Results — NVIDIA L4 24 GB (`sm_89`, PyTorch 2.14.1+cu130, Triton 3.8.0, Transformers 5.24.1)

All L4 GPU correctness & baseline parity tests (`tests/test_gpu_correctness.py`, `tests/test_baselines.py`) passed on `sm_89`.

### 1. Standalone Fused Triton Decode vs Fastest Native PyTorch BF16 Flash/cuDNN GQA (`benchmarks/results/kernel_bench_l4.json`)

Measured across all 21 shapes (`L = 8K–128K`, `B = 1–16`) against the strictly fastest native PyTorch 2.14 BF16 GQA backend (`cudnn_gqa`, `flash_gqa`, or `auto_gqa`). Model-amortized true bits/elem counts **every** allocated byte across all layers + shared buffers + scratch. Once BF16 KV spills L4's `48 MB` L2 cache (`L >= 32K` on `Qwen2.5-7B`; `L >= 16K` on `Llama-3.1-8B / 70B`), **all 4 GeoKV codecs strictly Pareto-beat native Flash/cuDNN BF16 GQA by `2.72×–5.52×` (CGraph) and up to `5.65×` (eager) at `2.13–2.67` true bits/elem:**

| Model Shape | Batch & Length | BF16 Native GQA (Eager / CG) | GeoKV-BM (CG / Speedup) | GeoKV-BP (CG / Speedup) | GeoKV-VQ (CG / Speedup) | GeoKV-VQ2B (CG / Speedup) | True Bits/Elem (BM / VQ2B) | Compression (BM / VQ2B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B (`G=7`) | `B=1, L=8K`* | `35.1 / 24.8 us` | `28.7 us` (`0.86×`) | `31.6 us` (`0.78×`) | `35.1 us` (`0.71×`) | `36.3 us` (`0.68×`) | `2.720 / 2.223` | `5.88× / 7.20×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=16K`* | `36.5 / 39.3 us` | `42.2 us` (`0.93×`) | `46.2 us` (`0.85×`) | `53.3 us` (`0.74×`) | `50.0 us` (`0.79×`) | `2.676 / 2.177` | `5.98× / 7.35×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=32K` | `270.1 / 267.6 us` | `79.9 us` (**3.35×**) | `91.4 us` (**2.93×**) | `98.1 us` (**2.73×**) | `98.5 us` (**2.72×**) | `2.654 / 2.155` | `6.03× / 7.43×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=64K` | `532.4 / 526.7 us` | `124.9 us` (**4.22×**) | `140.7 us` (**3.74×**) | `157.0 us` (**3.36×**) | `153.9 us` (**3.42×**) | `2.639 / 2.140` | `6.06× / 7.48×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=128K` | `1039.4 / 1032.8 us` | `201.9 us` (**5.12×**) | `247.7 us` (**4.17×**) | `279.6 us` (**3.69×**) | `281.6 us` (**3.67×**) | `2.632 / 2.132` | `6.08× / 7.50×` |
| Qwen2.5-7B (`G=7`) | `B=4, L=32K` | `1036.7 / 1030.3 us` | `188.6 us` (**5.46×**) | `230.3 us` (**4.47×**) | `278.9 us` (**3.69×**) | `250.8 us` (**4.11×**) | `2.649 / 2.150` | `6.04× / 7.44×` |
| Qwen2.5-7B (`G=7`) | `B=8, L=32K` | `2060.0 / 2048.3 us` | `483.2 us` (**4.24×**) | `579.5 us` (**3.53×**) | `641.0 us` (**3.19×**) | `577.0 us` (**3.55×**) | `2.648 / 2.148` | `6.04× / 7.45×` |
| Qwen2.5-7B (`G=7`) | `B=16, L=32K` | `4090.6 / 4072.4 us` | `918.9 us` (**4.43×**) | `1128.1 us` (**3.61×**) | `1283.2 us` (**3.17×**) | `1172.9 us` (**3.47×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=16K` | `270.8 / 266.3 us` | `63.7 us` (**4.18×**) | `72.1 us` (**3.69×**) | `86.6 us` (**3.08×**) | `84.6 us` (**3.15×**) | `2.672 / 2.173` | `5.99× / 7.36×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=32K` | `529.4 / 523.6 us` | `103.5 us` (**5.06×**) | `123.1 us` (**4.25×**) | `139.1 us` (**3.76×**) | `136.3 us` (**3.84×**) | `2.648 / 2.149` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=64K` | `1036.3 / 1031.3 us` | `186.9 us` (**5.52×**) | `227.1 us` (**4.54×**) | `269.4 us` (**3.83×**) | `253.0 us` (**4.08×**) | `2.637 / 2.137` | `6.07× / 7.49×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=128K` | `2054.7 / 2042.9 us` | `475.6 us` (**4.29×**) | `567.4 us` (**3.60×**) | `647.2 us` (**3.16×**) | `586.5 us` (**3.48×**) | `2.631 / 2.131` | `6.08× / 7.51×` |
| Llama-3.1-8B (`G=4`) | `B=4, L=32K` | `2060.8 / 2043.9 us` | `478.7 us` (**4.27×**) | `574.9 us` (**3.56×**) | `638.2 us` (**3.20×**) | `557.7 us` (**3.67×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=16, L=32K` | `8374.3 / 8338.7 us` | `1963.3 us` (**4.25×**) | `2261.2 us` (**3.69×**) | `2541.1 us` (**3.28×**) | `2315.5 us` (**3.60×**) | `2.647 / 2.147` | `6.04× / 7.45×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=32K` | `531.6 / 526.3 us` | `110.0 us` (**4.79×**) | `130.8 us` (**4.03×**) | `145.2 us` (**3.62×**) | `140.8 us` (**3.74×**) | `2.648 / 2.149` | `6.04× / 7.45×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=64K` | `1039.9 / 1033.2 us` | `196.4 us` (**5.26×**) | `234.7 us` (**4.40×**) | `270.1 us` (**3.83×**) | `265.6 us` (**3.89×**) | `2.636 / 2.137` | `6.07× / 7.49×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=128K` | `2056.7 / 2045.2 us` | `475.6 us` (**4.30×**) | `586.6 us` (**3.49×**) | `636.0 us` (**3.22×**) | `602.9 us` (**3.39×**) | `2.631 / 2.131` | `6.08× / 7.51×` |

*\*At `L=8K` (and `L=16K` on `Qwen2.5-7B`), BF16 KV is `16.8–33.6 MB`, fitting entirely inside L4's `48 MB` L2 cache (`~920 GB/s` L2 BW). Eager `GeoKV-BM` speedups on `L >= 32K` & batched shapes reach **`3.57×–5.65×`** (e.g., `5.65×` on `Llama-3.1-70B 32K`, `5.60×` on `Qwen2.5-7B B=4 L=32K`, `5.51×` on `Llama-3.1-8B 32K`); full 21-row breakdown in `benchmarks/results/kernel_bench_l4.json`.*

---

### 2. Real 7B & 8B Head-to-Head Accuracy vs SOTA Baselines on NVIDIA L4

Measured on identical WikiText-2 (`3 × [4096 prefill + 256 eval] = 768` evaluated tokens), NIAH (`4K–32K`, 5 depths each), Multi-Needle (`~5K`), and CoT prompts with strict zero-omission allocated GPU byte accounting (`+SL` = GeoKV-matched 4 sinks + 32 local window; `+CSL` = additionally gifted GeoKV's exact per-head centering $\mu_K, \mu_V$). Because the WikiText-2 evaluation uses a `768`-token sample, small PPL differences should be read alongside Mean KL and Top-1 token agreement.

#### `Qwen/Qwen2.5-7B-Instruct` (`benchmarks/results/llm_eval_qwen25_7b_l4.json`)

On this `768`-token WikiText-2 sample, `TurboQuant-MSE+CSL` (gifted GeoKV's exact centering + sinks + local window) records slightly lower PPL (`7.0092`, `-0.44%`) than `GeoKV-VQ` (`7.0454`, `+0.07%`), while **`GeoKV-VQ` achieves substantially lower KL divergence (`0.0150` vs `0.0234`) and higher top-1 agreement (`93.2%` vs `92.2%`)**. All three 2.87 b/e GeoKV codecs (`VQ`, `BP`, `BM`) also beat both 4-bit baselines (`KIVI-4bit` at `5.00 b/e` and `PolarQuant-4b+CSL` at `4.03 b/e`) on WikiText-2 PPL while using `1.4×–1.75×` less memory, and `GeoKV-BM` matches BF16 identically on Multi-Needle (`6/6`) and CoT (`3/8`):

| Method | True Bits/Elem (4K / 32K) | WikiText-2 PPL ($\Delta$%) | Mean KL | Top-1 | NIAH 4K | NIAH 16K | NIAH 32K | Multi-Needle | CoT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Exact` | `16.00 / 16.00` | `7.0404` (`—`) | `—` | `100.0%` | `5/5` | `5/5` | `5/5` | `6/6` | `3/8` |
| `TurboQuant-MSE+CSL` *(+ GeoKV centering)* | `2.79 / 2.65` | `7.0092` (`-0.44%`) | `0.0234` | `92.2%` | `5/5` | `5/5` | `4/5` | `6/6` | `3/8` |
| **`GeoKV-VQ` (ours, SF-VQ4)** | **`2.87 / —`** | **`7.0454` (`+0.07%`)** | **`0.0150`** | **`93.2%`** | `—` | `—` | `—` | `—` | `—` |
| **`GeoKV-BP` (ours, Shift-LM)** | **`2.87 / 2.66`** | **`7.0462` (`+0.08%`)** | **`0.0184`** | **`93.1%`** | **`5/5`** | **`5/5`** | `3/5` | **`6/6`** | `2/8` |
| **`GeoKV-BM` (ours, BitMagic)** | **`2.87 / 2.66`** | **`7.0553` (`+0.21%`)** | **`0.0187`** | **`93.2%`** | **`5/5`** | `4/5` | **`4/5`** | **`6/6`** | **`3/8`** |
| `KIVI-4bit` *(INT4 baseline)* | `5.00 / 4.57` | `7.0589` (`+0.26%`) | `0.0047` | `96.7%` | `5/5` | `5/5` | `5/5` | `6/6` | `3/8` |
| `PolarQuant-4b+CSL` *(4-bit + centering)* | `4.03 / —` | `7.0665` (`+0.37%`) | `0.0083` | `95.8%` | `—` | `—` | `—` | `—` | `—` |
| `PolarQuant+CSL` *(+ GeoKV centering)* | `2.79 / 2.65` | `7.1314` (`+1.29%`) | `0.0269` | `92.1%` | `5/5` | `5/5` | `1/5` | `6/6` | `2/8` |
| **`GeoKV-VQ_2B` (ours, 2-bit SF-VQ4)** | **`2.36 / 2.16`** | **`7.1384` (`+1.39%`)** | **`0.0417`** | **`90.9%`** | **`5/5`** | `2/5` | `0/5` | **`6/6`** | `2/8` |
| `KIVI-2bit+Sinks` | `3.11 / 2.58` | `7.3543` (`+4.46%`) | `0.0467` | `89.6%` | `5/5` | `5/5` | `5/5` | `6/6` | `2/8` |
| `KIVI-2bit` *(paper default)* | `3.09 / —` | `7.6979` (`+9.34%`) | `0.1090` | `85.4%` | `—` | `—` | `—` | `—` | `—` |
| `QJL+CSL` *(+ GeoKV centering)* | `2.85 / 2.71` | `8.3154` (`+18.11%`) | `0.1973` | `82.0%` | `5/5` | `0/5` | `0/5` | `6/6` | `2/8` |
| `TurboQuant-MSE+SL` *(uncentered paper)* | `2.79 / 2.65` | `16.5348` (`+134.85%`) | `0.8900` | `65.9%` | `4/5` | `0/5` | `0/5` | `5/6` | `1/8` |
| `PolarQuant+SL` *(uncentered paper)* | `2.79 / —` | `1317.81` (`+18618%`) | `5.4092` | `17.1%` | `—` | `—` | `—` | `—` | `—` |
| `QJL+SL` *(uncentered paper)* | `2.85 / —` | `11126.57` (`+157938%`) | `7.4658` | `3.3%` | `—` | `—` | `—` | `—` | `—` |

#### `NousResearch/Meta-Llama-3.1-8B-Instruct` (`benchmarks/results/llm_eval_llama31_8b_l4.json`)

Cross-architecture validation on a non-QKV-bias model (`H_kv=8, G=4`, native 128K RoPE): **`GeoKV-VQ` (`+0.78%`, `KL=0.0076`) and `GeoKV-BM` (`+1.37%`, `96.0%` top-1) rank #1 and #2 among all sub-3-bit methods**, and **all three GeoKV codecs — including `2.16 b/e` `GeoKV-VQ_2B` (`7.42×`) — score a perfect `15/15` across `4K`, `16K`, and `32K` NIAH** (where BF16 32K NIAH was skipped by the 22 GiB VRAM guard):

| Method | True Bits/Elem (4K / 32K) | WikiText-2 PPL ($\Delta$%) | Mean KL | Top-1 | NIAH 4K | NIAH 16K | NIAH 32K | Multi-Needle | CoT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Exact` | `16.00 / 16.00` | `7.0474` (`—`) | `—` | `100.0%` | `5/5` | `5/5` | `Skipped (VRAM guard)*` | `6/6` | `3/8` |
| `KIVI-4bit` *(INT4 baseline)* | `5.00 / 4.57` | `7.0895` (`+0.60%`) | `0.0031` | `97.1%` | `5/5` | `5/5` | `5/5` | `6/6` | `3/8` |
| `PolarQuant-4b+CSL` *(4-bit + centering)* | `4.03 / —` | `7.0941` (`+0.66%`) | `0.0049` | `97.4%` | `—` | `—` | `—` | `—` | `—` |
| **`GeoKV-VQ` (ours, SF-VQ4)** | **`2.86 / —`** | **`7.1026` (`+0.78%`)** | **`0.0076`** | **`95.4%`** | `—` | `—` | `—` | `—` | `—` |
| **`GeoKV-BM` (ours, BitMagic)** | **`2.86 / 2.66`** | **`7.1439` (`+1.37%`)** | **`0.0104`** | **`96.0%`** | **`5/5`** | **`5/5`** | **`5/5`** | **`6/6`** | **`6/8`** |
| `TurboQuant-MSE+SL` | `2.79 / 2.65` | `7.1561` (`+1.54%`) | `0.0147` | `93.6%` | `5/5` | `5/5` | `5/5` | `6/6` | `1/8` |
| `KIVI-2bit+Sinks` | `3.11 / 2.58` | `7.1602` (`+1.60%`) | `0.0198` | `93.9%` | `5/5` | `5/5` | `5/5` | `6/6` | `7/8` |
| `PolarQuant+SL` | `2.79 / —` | `7.1874` (`+1.99%`) | `0.0161` | `94.4%` | `—` | `—` | `—` | `—` | `—` |
| **`GeoKV-BP` (ours, Shift-LM)** | **`2.86 / 2.66`** | **`7.1888` (`+2.01%`)** | **`0.0102`** | **`95.6%`** | **`5/5`** | **`5/5`** | **`5/5`** | **`6/6`** | **`4/8`** |
| `PolarQuant+CSL` | `2.79 / 2.65` | `7.2331` (`+2.63%`) | `0.0139` | `95.7%` | `5/5` | `5/5` | `5/5` | `6/6` | `6/8` |
| `TurboQuant-MSE+CSL` | `2.79 / 2.65` | `7.2444` (`+2.80%`) | `0.0169` | `94.8%` | `5/5` | `5/5` | `5/5` | `6/6` | `5/8` |
| **`GeoKV-VQ_2B` (ours, 2-bit SF-VQ4)** | **`2.35 / 2.16`** | **`7.2890` (`+3.43%`)** | **`0.0204`** | **`95.6%`** | **`5/5`** | **`5/5`** | **`5/5`** | **`6/6`** | **`6/8`** |
| `QJL+CSL` | `2.85 / 2.71` | `7.3799` (`+4.72%`) | `0.0358` | `91.4%` | `5/5` | `5/5` | `5/5` | `6/6` | `5/8` |
| `KIVI-2bit` *(paper default)* | `3.09 / —` | `7.5349` (`+6.92%`) | `0.0608` | `89.8%` | `—` | `—` | `—` | `—` | `—` |
| `QJL+SL` | `2.85 / —` | `7.6938` (`+9.17%`) | `0.0738` | `87.5%` | `—` | `—` | `—` | `—` | `—` |

*\*`BF16` 32K NIAH was skipped proactively by the 65% free-VRAM guard in `eval_real_llm.py` on the 22.03 GiB L4 (`est KV = 4,100 MiB` on top of `~15.0 GiB` weights + prefill activations), rather than crashing with an observed CUDA OOM.*

---

### 3. Real Full-Model HuggingFace `model.generate()` End-to-End on NVIDIA L4 (vs Native Flash/cuDNN BF16 & Packed-GPU Baselines)

Unlike consumer Windows WDDM runs, PyTorch `2.14.1+cu130` on Linux L4 executes BF16 `model.generate()` on **native Flash/cuDNN GQA**. Measured with `--e2e-gen-tokens 32` and chunked prefill (`(B × L) > 2048`): even including full 7B/8B MLP + LM-head weight streaming on every decode step, GeoKV achieves up to **`1.60×` steady-state decode speedup over native Flash/cuDNN BF16**, **`3.8×–6.2×` over `KIVI-4bit`**, **`5.7×–13.4×` over `QJL+CSL`**, **`12.6×–13.5×` over `PolarQuant+CSL`**, and runs `Qwen2.5-7B B=8, L=16K` at **`107.39 tok/s`** where BF16 is skipped by the 65% free-VRAM guard (`est KV 7,182 MiB` on top of `14.54 GiB` weights).

**Important prefill vs. decode-length tradeoff (`wall_generate_s` at 32 output tokens):** All 10 matched L4 cases take **longer total wall time** (`wall_generate_s` = chunked prefill + 32 generated tokens) under `GeoKV-BM` than under `BF16` (see column below). In the HuggingFace `GeoKVHFCache` adapter, continuation chunks during chunked prefill transiently call `dequantize_all_bf16()`, adding prefill overhead that is not yet amortized over only 32 generated tokens. At `Llama-3.1-8B 1×32K`, `GeoKV-BM` cuts decode step time from `116.52 ms` to `72.66 ms` (`-43.86 ms/step`, `6.02×` smaller KV) while full 32-token wall time is `35.42 s` vs `26.82 s` (`+32.1%`), implying a linear single-request crossover around `~228` generated tokens (or immediate wins when prefill is amortized across multi-turn decode or higher request concurrency):

| Model & Shape (`gen=32`) | `BF16-Exact` (decode tok/s / Peak / KV) | **`GeoKV-BM`** (decode tok/s / Speedup / Peak / KV) | `Wall 32-tok` (`BF16` / `BM`) | **`GeoKV-BP`** (tok/s) | **`GeoKV-VQ_2B`** (tok/s / KV) | Local PyTorch Dequant+SDPA Baselines† (decode tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` `B=1, L=4K` | `16.28` / `14.69 GiB` / `226 MiB` | **`15.30`** (`0.94×`) / `14.51 GiB` / `40 MiB` (`2.86 b`) | `3.16s / 3.42s` | `15.26` (`0.94×`) | `15.34` (`33 MiB`, `2.35 b`) | `KIVI-4b 12.65`, `QJL 8.52`, `Polar 5.65` |
| `Qwen2.5-7B` `B=1, L=16K` | `14.72` / `15.50 GiB` / `898 MiB` | **`15.21`** (**1.03×**) / `14.82 GiB` / `151 MiB` (`2.69 b`) | `8.92s / 13.28s` | `15.09` (`1.02×`) | `15.14` (`123 MiB`, `2.19 b`) | `KIVI-4b 6.33`, `QJL 4.33`, `Polar 2.17` |
| `Qwen2.5-7B` `B=1, L=32K` | `12.33` / `16.75 GiB` / `1794 MiB` | **`14.93`** (**1.21×**) / `15.05 GiB` / `298 MiB` (`2.66 b`) | `21.31s / 23.92s` | `14.81` (`1.20×`) | `14.60` (`242 MiB`, `2.16 b`) | `KIVI-4b 3.79`, `QJL 2.63`, `Polar 1.18` |
| `Qwen2.5-7B` `B=4, L=8K` | `47.36` / `16.50 GiB` / `1799 MiB` | **`57.25`** (**1.21×**) / `14.77 GiB` / `309 MiB` (`2.75 b`) | `14.62s / 18.50s` | `56.76` (`1.20×`) | `56.69` (`253 MiB`, `2.25 b`) | `KIVI-4b 27.70`, `QJL 15.95`, `Polar 14.38` |
| `Qwen2.5-7B` `B=8, L=4K` | `94.68` / `16.47 GiB` / `1806 MiB` | **`113.01`** (**1.19×**) / `14.91 GiB` / `322 MiB` (`2.85 b`) | `13.65s / 14.87s` | `112.05` (`1.18×`) | `112.12` (`265 MiB`, `2.35 b`) | `KIVI-4b 49.46`, `QJL 26.65`, `Polar 27.28` |
| **`Qwen2.5-7B` `B=8, L=16K`** | **VRAM guard skip** (`est KV 7,182 MiB`)* | **`107.39`** / `15.95 GiB` / `1205 MiB` (`2.69 b`) | `— / 90.11s` | **`106.24`** | **`104.45`** (`980 MiB`, `2.18 b`) | `KIVI-4b 17.24`, `QJL 8.00`, `Polar 8.18` |
| `Llama-3.1-8B` `B=1, L=4K` | `14.75` / `15.70 GiB` / `516 MiB` | **`14.29`** (`0.97×`) / `15.29 GiB` / `92 MiB` (`2.85 b`) | `3.60s / 3.82s` | `14.16` (`0.96×`) | `14.07` (`76 MiB`, `2.35 b`) | `KIVI-4b 11.43`, `QJL 7.38`, `Polar 5.04` |
| `Llama-3.1-8B` `B=1, L=16K` | `11.38` / `17.44 GiB` / `2052 MiB` | **`13.91`** (**1.22×**) / `15.71 GiB` / `345 MiB` (`2.69 b`) | `11.13s / 14.13s` | `13.82` (`1.22×`) | `13.69` (`280 MiB`, `2.19 b`) | `KIVI-4b 5.45`, `QJL 3.69`, `Polar 1.86` |
| **`Llama-3.1-8B` `B=1, L=32K`** | `8.58` / `19.84 GiB` / `4100 MiB` | **`13.76`** (**1.60×**) / `16.26 GiB` / `681 MiB` (`2.66 b`) | `26.82s / 35.42s` | `13.54` (`1.58×`) | `13.48` (`552 MiB`, `2.16 b`) | `KIVI-4b 3.34`, `QJL 2.26`, `Polar 1.02` |
| **`Llama-3.1-8B` `B=4, L=8K`** | `33.50` / `19.60 GiB` / `4112 MiB` | **`52.88`** (**1.58×**) / `16.13 GiB` / `705 MiB` (`2.74 b`) | `17.96s / 23.10s` | `52.14` (`1.56×`) | `52.05` (`576 MiB`, `2.24 b`) | `KIVI-4b 13.88`, `QJL 6.71`, `Polar 6.82` |
| **`Llama-3.1-8B` `B=8, L=4K`** | `66.58` / `19.56 GiB` / `4128 MiB` | **`104.72`** (**1.57×**) / `16.41 GiB` / `735 MiB` (`2.85 b`) | `16.79s / 19.86s` | `104.34` (`1.57×`) | `103.42` (`605 MiB`, `2.35 b`) | `KIVI-4b 25.85`, `QJL 12.49`, `Polar 11.92` |

*\*`Qwen2.5-7B B=8, L=16K` BF16 was skipped proactively by `eval_real_llm.py`'s 65% free-VRAM safety guard (`est KV = 7,182 MiB` on top of `14.54 GiB` weights on 22.03 GiB L4) rather than crashing with an observed CUDA OOM. †`KIVI-4b`, `QJL`, and `Polar` speeds are measured using this repository's local PyTorch packed-GPU dequantize-then-SDPA baseline implementation (`geokv/hf_baselines.py`), not external custom CUDA/Triton kernels from those papers.*

---

## Verified Local GPU Results — NVIDIA GeForce RTX 3060 12 GB (`sm_86`, PyTorch 2.11+cu128)

### 1. Standalone Fused Triton Decode vs Fastest PyTorch BF16 SDPA (`benchmarks/results/kernel_bench_rtx3060.json`)

Measured across all 21 shapes (`L = 8K–128K`, `B = 1–16`) against PyTorch's strictly fastest native BF16 SDPA backend (`SDPBackend.CUDNN_ATTENTION`, `enable_gqa=True`, selecting eager and CUDA-Graph winners independently). **All 4 codecs (`BM`, `BP`, `VQ`, `VQ_2B`) strictly beat BF16 cuDNN SDPA on all 21 shapes in pure GPU (CGraph) execution and at `L >= 32K` / batched in WDDM eager mode:**

| Model Shape | Batch & Length | BF16 cuDNN (Eager / CG) | GeoKV-BM (CG / Speedup) | GeoKV-BP (CG / Speedup) | GeoKV-VQ (CG / Speedup) | GeoKV-VQ2B (CG / Speedup) | True Bits/Elem (BM / VQ2B) | Compression (BM / VQ2B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B (`G=7`) | `B=1, L=8K` | `67.7 / 64.6 us` | `39.0 us` (**1.66×**) | `51.1 us` (**1.26×**) | `49.8 us` (**1.30×**) | `47.7 us` (**1.35×**) | `2.719 / 2.222` | `5.88× / 7.20×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=16K` | `193.9 / 122.8 us` | `63.5 us` (**1.93×**) | `74.4 us` (**1.65×**) | `81.7 us` (**1.50×**) | `78.4 us` (**1.57×**) | `2.672 / 2.174` | `5.99× / 7.36×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=32K` | `270.2 / 236.2 us` | `96.5 us` (**2.45×**) | `117.9 us` (**2.00×**) | `124.6 us` (**1.90×**) | `128.8 us` (**1.83×**) | `2.650 / 2.151` | `6.04× / 7.44×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=64K` | `525.1 / 517.8 us` | `170.6 us` (**3.04×**) | `212.3 us` (**2.44×**) | `230.1 us` (**2.25×**) | `232.9 us` (**2.22×**) | `2.638 / 2.138` | `6.07× / 7.48×` |
| Qwen2.5-7B (`G=7`) | `B=1, L=128K` | `935.8 / 961.9 us` | `320.6 us` (**3.00×**) | `460.9 us` (**2.09×**) | `438.6 us` (**2.19×**) | `465.4 us` (**2.07×**) | `2.631 / 2.131` | `6.08× / 7.51×` |
| Qwen2.5-7B (`G=7`) | `B=4, L=32K` | `848.6 / 804.4 us` | `310.9 us` (**2.59×**) | `436.0 us` (**1.84×**) | `462.0 us` (**1.74×**) | `498.0 us` (**1.61×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Qwen2.5-7B (`G=7`) | `B=8, L=32K` | `2029.7 / 2048.2 us` | `633.6 us` (**3.23×**) | `768.1 us` (**2.67×**) | `1114.1 us` (**1.84×**) | `1099.5 us` (**1.86×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Qwen2.5-7B (`G=7`) | `B=16, L=32K` | `3858.9 / 3802.9 us` | `1290.4 us` (**2.95×**) | `1477.0 us` (**2.58×**) | `1864.6 us` (**2.04×**) | `1764.1 us` (**2.16×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=32K` | `502.4 / 461.2 us` | `167.7 us` (**2.75×**) | `207.4 us` (**2.22×**) | `236.5 us` (**1.95×**) | `229.1 us` (**2.01×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=64K` | `1040.7 / 955.9 us` | `314.0 us` (**3.04×**) | `397.7 us` (**2.40×**) | `460.0 us` (**2.08×**) | `462.7 us` (**2.07×**) | `2.636 / 2.137` | `6.07× / 7.49×` |
| Llama-3.1-8B (`G=4`) | `B=1, L=128K` | `1932.3 / 1859.1 us` | `611.2 us` (**3.04×**) | `772.6 us` (**2.41×**) | `854.0 us` (**2.18×**) | `860.6 us` (**2.16×**) | `2.631 / 2.131` | `6.08× / 7.51×` |
| Llama-3.1-8B (`G=4`) | `B=4, L=32K` | `1930.4 / 1953.8 us` | `587.5 us` (**3.33×**) | `734.8 us` (**2.66×**) | `833.5 us` (**2.34×**) | `933.4 us` (**2.09×**) | `2.647 / 2.148` | `6.04× / 7.45×` |
| Llama-3.1-8B (`G=4`) | `B=16, L=32K` | `6593.8 / 6325.2 us` | `2373.6 us` (**2.67×**) | `2945.8 us` (**2.15×**) | `3425.3 us` (**1.85×**) | `3347.9 us` (**1.89×**) | `2.647 / 2.147` | `6.04× / 7.45×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=64K` | `1045.6 / 1031.3 us` | `349.8 us` (**2.95×**) | `430.7 us` (**2.40×**) | `440.7 us` (**2.34×**) | `467.1 us` (**2.21×**) | `2.636 / 2.136` | `6.07× / 7.49×` |
| Llama-3.1-70B (`G=8`) | `B=1, L=128K` | `2023.7 / 1986.8 us` | `640.9 us` (**3.10×**) | `835.2 us` (**2.38×**) | `1120.4 us` (**1.77×**) | `1130.9 us` (**1.76×**) | `2.631 / 2.131` | `6.08× / 7.51×` |

*(Eager Windows WDDM `GeoKV-BM` speedups closely track CGraph: **2.30×–3.29×** across `64K–128K` and `B=4..16, L=32K`; full 21-row breakdown with all candidate timings, skipped candidates, and run metadata in `benchmarks/results/kernel_bench_rtx3060.json`.)*

---

### 2. `Qwen/Qwen2.5-1.5B-Instruct` & `Qwen/Qwen2.5-3B-Instruct` on RTX 3060 (`llm_eval_qwen25_15b_rtx3060.json`, `llm_eval_qwen25_3b_rtx3060.json`)

#### `Qwen2.5-1.5B-Instruct` WikiText-2 PPL (`3 × [4096 + 256]`), NIAH (`4K–32K`) & Multi-Needle / CoT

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

#### Paired `GeoKV-VQ` vs `GeoKV-BM` vs `BF16` Long-Context NIAH (`16K` & `32K`, Cross-Architecture)

Paired 5-depth (`5%–95%`) retrieval across both QKV-biased (`Qwen/Qwen2.5-3B-Instruct`, [niah_vq_vs_bm_qwen25_3b_rtx3060.json](benchmarks/results/niah_vq_vs_bm_qwen25_3b_rtx3060.json)) and non-biased (`unsloth/Llama-3.2-3B-Instruct`, [niah_vq_vs_bm_llama32_3b_rtx3060.json](benchmarks/results/niah_vq_vs_bm_llama32_3b_rtx3060.json)) models. All three methods achieve **`20/20` (`100%`)** exact passkey retrieval across both models and context lengths at `2.66–2.69` true bits/elem (key centering vs value-only centering is additionally guarded permanently in `tests/test_review_regressions.py::test_key_centering_vs_value_centering_regression`):

| Model & Context | `BF16-Exact` (Hits / Bits / Med Decode) | **`GeoKV-BM`** (Hits / Bits / Warm Med*) | **`GeoKV-VQ`** (Hits / Bits / Warm Med*) |
|---|---:|---:|---:|
| `Qwen2.5-3B-Instruct` `16,384` | `5/5` / `16.00 b` / `182.5 ms` | **`5/5`** / `2.694 b` / **`56.8 ms`** | **`5/5`** / `2.694 b` / **`74.9 ms`** |
| `Qwen2.5-3B-Instruct` `32,768` | `5/5` / `16.00 b` / `319.2 ms` | **`5/5`** / `2.662 b` / **`54.5 ms`** | **`5/5`** / `2.663 b` / **`45.8 ms`** |
| `Llama-3.2-3B-Instruct` `16,384` | `5/5` / `16.00 b` / `219.1 ms` | **`5/5`** / `2.689 b` / **`50.8 ms`** | **`5/5`** / `2.689 b` / **`60.7 ms`** |
| `Llama-3.2-3B-Instruct` `32,768` | `5/5` / `16.00 b` / `10,276 ms`† | **`5/5`** / `2.657 b` / **`49.4 ms`** | **`5/5`** / `2.657 b` / **`52.3 ms`** |

*\*Warm median excludes the depth-0 first-run Triton JIT compile (`avg_ms_per_tok` including depth-0 cold compile is recorded in the saved JSON receipts alongside exact per-depth generated strings). †At `Llama-3.2-3B 32K`, `BF16` KV (`3.50 GiB`) + weights (`5.98 GiB`) pushes near the 12 GB RTX 3060 WDDM ceiling during stock `DynamicCache` decode.*

#### `Qwen2.5-3B-Instruct` Multi-Codec NIAH (`4K–32K`, 5 depths each)

| Context Length | `BF16-Exact` | `GeoKV-BM` (`2.66–2.90 b/e`) | **`GeoKV-BP` (`2.66–2.90 b/e`)** | **`GeoKV-VQ_2B` (`2.16–2.39 b/e`, `7.4×`)** |
|---:|---:|---:|---:|---:|
| `4,096` | `5/5` | `5/5` | **`5/5`** | **`5/5`** |
| `16,384` | `5/5` | `4/5` | **`5/5`** | `4/5` |
| `32,768` | `5/5` | **`5/5`** | **`5/5`** | **`5/5`** |

#### `Qwen2.5-1.5B / 3B` Real `model.generate()` E2E on RTX 3060 (Windows WDDM)

| Model & Shape | `BF16-Exact` (tok/s / Peak / KV) | **`GeoKV-BM`** (tok/s / Speedup / Peak / KV) | **`GeoKV-BP`** (tok/s) | **`GeoKV-VQ_2B`** (tok/s / KV) | Local PyTorch Dequant+SDPA Baselines† (tok/s) |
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
| **`3B` `B=8, L=16K`** | **VRAM guard skip** (`est KV 4.62 GB`) | **`177.2`** / **`7.26 GB`** / `775 MB` (`2.69 b/e`) | **`184.2`** | **`178.5`** (`630 MB`) | `—` |

*\*Note: On Windows WDDM PyTorch 2.11, stock HuggingFace `model.generate()` BF16 SDPA falls back to PyTorch's MATH path on GQA and hits shared-VRAM paging near ~9–10 GB; the NVIDIA L4 Linux results above compare end-to-end `model.generate()` directly against native Flash/cuDNN GQA (`1.21×–1.60×` full-model speedup), and both standalone kernel sections isolate explicitly forced native Flash/cuDNN GQA (`1.66×–5.65×`). †`KIVI-4b`, `QJL`, and `Polar` speeds reflect this repository's local PyTorch dequantize-then-SDPA baseline implementation (`geokv/hf_baselines.py`), not external custom CUDA/Triton kernels.*

---

## GeoKV-L4: 2-Tier Sub-3-Bit CUDA + NVMe Direct-I/O & Persistent Cold Sessions (`geokv/l4/`)

**GeoKV-L4** extends `GeoKV v1` with an opt-in 2-tier CUDA + NVMe virtual attention engine (`geokv/l4/`) that preserves **100% dense GPU `GeoKV v1` behavior in Tier 1** (`0.0` logit diff, `0 B` NVMe I/O) and seamlessly spills older `B=16` packed GeoKV blocks directly to NVMe in Tier 2 with **zero re-quantization / zero repacking** (`.gblk == GPU Triton tile`) and strict mathematical disjointness across `[BF16 sinks | NVMe cold blocks | GPU hot ring | BF16 local window]`.

> **Scope note on Tier-2 multi-token follow-up retrieval (`q_len > 1` on a spilled/resumed session):** To avoid per-token NVMe refresh storms during multi-token questions, `GeoKV-L4` performs one whole-chunk `CR-Box` scan + coalesced NVMe fetch per layer using the full follow-up chunk (including later query tokens and optional cross-layer EAGP hints) and shares the selected cold-block pool across positions in that chunk. Treat Tier-2 multi-token follow-up as an **explicitly approximate QA retrieval mode** — do **not** use its intermediate states for shared prefix reuse, exact prompt log-probability scoring, or speculative verification (where strict per-token causality is required).

### 1. Real-LLM `CR-Box` Indexing Proof (`benchmarks/results/dcbox_real_llm_proof.json`)

Evaluated across **`20,367,360` real `(query, block)` pairs** extracted from `Qwen/Qwen2.5-3B-Instruct`, `unsloth/Llama-3.2-3B-Instruct`, and `Qwen/Qwen2.5-1.5B-Instruct` at `16K` context (`1,024`-token dual-channel UB+Midpoint budget = `93.7%` block pruning). Empirically, dense Haar rotation *hurts* `DC-Box` on real post-RoPE keys (`-5.4%p` to `-20.0%p`) by mixing RoPE frequencies — so `GeoKV-L4` decouples the wire formats: `.gblk` stays in Haar-rotated `2.625 b/e` GeoKV space while `.box` (`crbox_i8_u4`, `196 B/blk`, `1.33×` smaller than raw `int8` `260 B`) stays in centered coordinate-aligned space (`k - mu_K`, zero query rotation):

| Method (`1,024`-tok Dual-Channel Budget) | Block / Wire | UB Violations (`20.37M` pairs) | `Qwen2.5-3B` Top-1 / Needle | `Llama-3.2-3B` Top-1 / Needle | `Qwen2.5-1.5B` Top-1 / Needle |
|---|---:|---:|---:|---:|---:|
| `hkv_raw_uncentered_i8` *(baseline)* | `B=16` / `260 B` | `0` (`0.000%`) | `95.28%` / `91.52%` | `91.71%` / `95.27%` | `92.23%` / `91.27%` |
| `centered_raw_i8` | `B=16` / `260 B` | `0` (`0.000%`) | `95.52%` / `91.46%` | `91.75%` / `95.70%` | `93.40%` / `91.75%` |
| **`crbox_i8_u4` (`geobox_cr_i8_u4_noball`, ours)** | **`B=16` / `196 B`** | **`0` (`0.000%`)** | **`96.01%` / `92.10%`** | **`91.68%` / `95.84%`** | **`92.93%` / `91.89%`** |
| `centered_haar_i8` *(falsified)* | `B=16` / `260 B` | `0` (`0.000%`) | `78.65%` / `80.87%` | `79.03%` / `83.40%` | `91.38%` / `89.15%` |
| `centered_raw_i8_B64` *(large page)* | `B=64` / `260 B` | `0` (`0.000%`) | `79.46%` / `78.24%` | `76.77%` / `80.25%` | `79.73%` / `72.64%` |

### 2. Verified `GeoKV-L4` Kernel, Direct-I/O & Real-LLM E2E Receipts (RTX 3060 12 GB + Samsung 970 EVO Plus NVMe)

- **Fused Triton `CR-Box` Scan, Paged Stage-1 & Direct-I/O ([benchmarks/results/l4_kernel_bench_rtx3060.json](benchmarks/results/l4_kernel_bench_rtx3060.json)):**
  - TensorCore Triton `crbox_i8_u4` GPU scan (`ub_checked=True` with `0` UB violations at `16K`; `ub_violations_checked=null` on unchecked throughput-only `64K–256K` sweeps; starvation-free Per-Head Rank-Interleaved Round-Robin GQA merge + multi-query specificity + Exact Attention-Guided Cross-Layer Block Propagation `EAGP` + symmetric `±2` boundary expansion): **`144.0 us/layer`** (`4.03 ms` / 28L) at `16K`, **`106.2 us/layer`** (`2.98 ms` / 28L) at `64K`, **`120.9 us/layer`** (`3.38 ms` / 28L) at `128K`, **`136.2 us/layer`** (`3.81 ms` / 28L) at `256K`.
  - Paged GeoKV Stage-1 (`geokv/l4/paged_stage1.py`, all 5 codecs, `D=64..256`, `HAS_MASK` disjointness) vs numerically verified **native BF16 GQA (`SDPBackend.CUDNN_ATTENTION`, `enable_gqa=True`, `65.6 us` CGraph / `130.2 us` eager at `4K` active tokens, `B=1, H_kv=8, G=4, D=128`)**: **`1.35×–1.51×` faster under CUDA Graphs** across `bm`, `bp`, `vq`, and `vq_2b` (`vq_2b` `43.5 us` / `1.51×`, `bm` `44.9 us` / `1.46×`, `bp` `47.1 us` / `1.39×`, `vq` `48.5 us` / `1.35×`; `vq8` `99.1 us` / `0.66×`, and `0.63×–0.90×` in eager Windows WDDM at 4K where host launch overhead dominates two short kernels). Expanded-head BF16 (`repeat_interleave`, `515.2 us` CGraph / `523.4 us` eager) is logged strictly as a diagnostic.
  - Single-FD Cross-Platform Direct-I/O (`geokv/l4/nvme_io.py`): Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` with IOCP (`GetQueuedCompletionStatusEx`, QD=64) and contiguous per-head extent writes verified active (`520.3 ms` 28L stream scan, `556.3 ms` 28L GPU box preload, `458.2 ms` 28L random 64-blk fetch, `1.000×` streaming spill disk ratio; Linux `O_DIRECT`/`posix_fadvise`, macOS `F_NOCACHE`, Copy-on-Write immutable cold sessions).

- **Real-LLM E2E Verification (`2048` hot + `1536` cold pool, [geokv_l4_llama32_3b_rtx3060.json](benchmarks/results/geokv_l4_llama32_3b_rtx3060.json), [geokv_l4_qwen25_3b_rtx3060.json](benchmarks/results/geokv_l4_qwen25_3b_rtx3060.json), [geokv_l4_qwen25_15b_rtx3060.json](benchmarks/results/geokv_l4_qwen25_15b_rtx3060.json)):**
  - **Tier-1 Zero Regression (4K WikiText-2):** `max_logit_diff = 0.0`, identical PPL (`21.97318` on `Llama-3.2-3B`, `15.05965` on `Qwen2.5-3B`, `17.37261` on `Qwen2.5-1.5B`), and `0 B` NVMe I/O across all three models.
  - **Tier-2 16K WikiText-2 PPL (`21.88%` active tokens, apples-to-apples layerwise prefill):**

| Model (`16K` WikiText-2) | `BF16-Exact` PPL | `GeoKV v1 Dense` PPL ($\Delta$% / tok/s) | **`GeoKV-L4` Tier-2 PPL ($\Delta$% / KL / top-1)** | `GeoKV-L4` Decode | GPU Compression |
|---|---:|---:|---:|---:|---:|
| `Llama-3.2-3B-Instruct` | `8.2531` | `8.3054` (`+0.63%` / `11.26`) | **`8.3416` (`+1.07%` / `0.0308` / `90.6%`)** | **`9.08 tok/s`** | **`14.6×`** |
| `Qwen2.5-3B-Instruct` | `2.7483` | `2.7389` (`-0.34%` / `8.03`) | `3.0025` (`+9.25%` / `0.0776` / `85.2%`) | `7.61 tok/s` | `14.6×` |
| `Qwen2.5-1.5B-Instruct` | `2.8196` | `2.9123` (`+3.29%` / `10.98`) | `3.0596` (`+8.51%` / `0.0830` / `89.1%`) | `9.27 tok/s` | `14.5×` |

  - **Batched `B=2` Mixed-Tier Left-Padded `model.generate()`:** On all three models, short Request 0 stays 100% GPU Tier-1 (`0` cold blocks spilled; 100% token-for-token match with BF16 on `Llama-3.2-3B` and `Qwen2.5-1.5B`, `"Paris"` on all 3) while long Request 1 retrieves its cold NVMe needle (`849201`).
  - **65,536-Token 30-Fact Cold Resume (`5%–90%` depths, zero re-prefill, `read_only=True` CoW) on RTX 3060 12 GB:**
    On `Llama-3.2-3B`, BF16 KV alone requires `7.00 GiB` + `5.98 GiB` weights = `12.98 GiB` (exceeding 12 GB VRAM); `GeoKV-L4` prefills 64K in `123.6s` (`530.4 tok/s`, `7.16 GiB` peak VRAM), saves in `198.7 ms` (`1.38 GiB` on disk, `5.39×` vs BF16), and retrieves **`9/10` (`90.0%`)** in `gpu` mode and **`5/6` (`83.3%`)** in `nvme_stream` mode at `1.22–1.32s` TTFT, `8.8–9.9 tok/s`, and `0.0–6.2 MiB` cold-load Host RSS delta:

| Model (`64K`, 30 Facts) | Index Residency | Multi-Depth Recall | `HF generate()` (`ALPHA-10`) | Cold Open (`load`) | Median TTFT | Decode (`tok/s`) | Refreshes / Total Phys NVMe Read (`gblk + box`)† | GPU KV (`×` BF16) | Host Pinned / Cold-Load RSS $\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Llama-3.2-3B`** *(BF16 >12 GB)* | `gpu` | **`9/10` (`90.0%`)** | **`True`** (`1,485 ms`) | `220.5 ms` | **`1,316.6 ms`** | **`8.80`** | `38` (`1.36`/L) / `67.3 MiB` (`67.3 + 0.0`) | `246.5 MiB` (**`29.1×`**) | `1.44 MiB` / **`+6.23 MiB`** (`-13.7` post-Q) |
| **`Llama-3.2-3B`** *(BF16 >12 GB)* | `nvme_stream` | **`5/6` (`83.3%`)** | **`True`** (`1,529 ms`) | **`106.8 ms`** | **`1,218.3 ms`** | **`9.86`** | **`28` (`1.00`/L)** / `238.1 MiB` (`64.0 + 174.1`) | **`83.7 MiB` (`85.7×`)** | `13.31 MiB` / **`+0.00 MiB`** (`+32.2` post-Q) |
| `Qwen2.5-3B` *(YaRN 2.0)*\* | `gpu` | `3/10` (`30.0%`) | `True` (`2,693 ms`) | `141.7 ms` | **`914.6 ms`** | `8.06` | `43` (`1.19`/L) / `20.7 MiB` (`20.7 + 0.0`) | `80.2 MiB` (`28.7×`) | `0.39 MiB` / `+6.23 MiB` (`-16.3` post-Q) |
| `Qwen2.5-3B` *(YaRN 2.0)*\* | `nvme_stream` | `2/6` (`33.3%`) | `True` (`3,712 ms`) | `98.7 ms` | `1,025.0 ms` | `8.81` | `36` (`1.00`/L) / `75.3 MiB` (`19.3 + 56.0`) | `27.5 MiB` (`83.9×`) | `3.36 MiB` / `+0.00 MiB` (`+8.2` post-Q) |
| `Qwen2.5-1.5B` *(YaRN 2.0)*\* | `gpu` | `0/10` (`0.0%`) | `False` (`2,978 ms`) | `117.7 ms` | **`772.5 ms`** | `10.57` | `36` (`1.29`/L) / `16.6 MiB` (`16.6 + 0.0`) | `62.5 MiB` (`28.7×`) | `0.36 MiB` / `+6.23 MiB` (`-11.1` post-Q) |
| `Qwen2.5-1.5B` *(YaRN 2.0)*\* | `nvme_stream` | `0/6` (`0.0%`) | `False` (`3,014 ms`) | `70.3 ms` | **`815.3 ms`** | `10.52` | `28` (`1.00`/L) / `58.4 MiB` (`14.9 + 43.5`) | `21.8 MiB` (`82.4×`) | `3.33 MiB` / `+0.00 MiB` (`+7.8` post-Q) |

*†Total per-query physical NVMe reads sum BOTH `blocks.gblk` payload reads AND `index.box` streaming scan reads from the saved archive counters (`gblk_archive_io + box_archive_io`). In `gpu` mode, the `.box` index is preloaded once during `load_session()` (reported separately in `session_open_io`), leaving `0.0 MiB` query-time `.box` reads.*

  - **Apples-to-Apples `Qwen2.5-3B` 64K 6-Way Oracle Diagnostic ([geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json](benchmarks/results/geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json)):**
    To separate YaRN horizon degradation from `gpu` vs `nvme_stream` index divergence and cold-block selection misses, we evaluated **identical** 65,536-token documents, 30 planted facts, 10 queried depths (`5%–90%`), and `2048+1536` active token budgets across all six conditions (including oracle forced inclusion that swaps 1–2 lowest-priority selected blocks per layer for the ground-truth answer block(s) using the real runtime selector):

| Condition (`Qwen2.5-3B` 64K, YaRN 2.0, identical 10 facts) | Recall | Raw Target Inclusion (Layers) | Avg Peak Target Attn Mass | Takeaway |
|---|---:|---:|---:|---|
| `BF16-Exact` *(lossless DynamicCache)* | **`6/10` (`60.0%`)** | `—` | `—` | **Model/YaRN ceiling** (`4/10` misses occur in lossless BF16) |
| `Dense GeoKV-BM` (`380.8 MiB`, `2.64 b/e`) | **`6/10` (`60.0%`)** | `—` | `—` | **Zero dense compression loss** vs lossless BF16 |
| `GeoKV-L4 (gpu index)` | `3/10` (`30.0%`) | `45.6%` (`16.4/36`) | `0.840` | Misses 3 BF16-answerable facts (`DELTA-13`, `JASPER-19`, `TITAN-29`) |
| `GeoKV-L4 (nvme_stream index)` | `3/10` (`30.0%`) | `45.6%` (`16.4/36`) | `0.840` | **`100.0%` exact ordered block-ID parity** across all `720/720` `(q, L, h)` pairs (`Jaccard = 1.0`) |
| `GeoKV-L4 + Oracle Swap-1` *(1 primary code block)* | **`5/10` (`50.0%`)** | `68.6%` *(with EAGP)* | `0.974` | Recovers `DELTA-13` and `JASPER-19` |
| `GeoKV-L4 + Oracle Code-Span` *(1–2 code blocks)* | **`6/10` (`60.0%`)** | `68.3%` *(with EAGP)* | `0.974` | Recovers `TITAN-29` too — **100% of `BF16-Exact` ceiling** |

*\*Diagnosis: (1) `4/10` misses (`GRANITE-16`, `MERCURY-22`, `QUARTZ-26`, `ZEPHYR-35`) are `Qwen2.5-3B + YaRN 2.0` horizon failures present even in lossless `BF16-Exact` and under oracle inclusion (`0.970–0.998` peak attention mass); (2) `0/10` misses come from `gpu` vs `nvme_stream` index divergence (bit-identical `720/720` selections; the earlier `3/10` vs `2/6` appearance in `bench_l4_e2e.py` came from running 6 different queries in `nvme_stream`, now fixed so both residencies run identical query sets); (3) the remaining `3/10` gap is cold-block selection under Qwen2.5's `H_kv=2, G=8` pool sharing and post-RoPE rotation of its giant QKV bias (`||b_K|| ≈ 878`, `7.1×` Layer-0 `s_c` drift under prefix-frozen `mu_K`). Disk-backed `GeoKV-L4` remains strictly opt-in (best suited to native long-context models like `Llama-3.2-3B` at `9/10`), and isolated fresh-process `load_session()` retains only `0–6 MiB` of cache Host RAM beyond one-time `~146 MiB` CUDA context init.*

---

## Reproducibility & Benchmark Commands

```bash
# 1. Full local CPU + GPU + SOTA baseline + GeoKV-L4 + HuggingFace test suite (1,310 tests)
pytest -q

# 2. Standalone fused Triton decode vs fastest PyTorch BF16 SDPA benchmark (all 4 codecs, 21 shapes)
python benchmarks/bench_kernels.py --out benchmarks/results/kernel_bench.json

# 3. Dense layerwise prefill vs chunked GeoKV vs BF16 crossover (32/128/256/512 generated tokens)
python benchmarks/bench_prefill_crossover.py --model Qwen/Qwen2.5-3B-Instruct \
  --shapes 1x32768,4x8192 --horizons 32,128,256,512 --out benchmarks/results/prefill_crossover_qwen25_3b_rtx3060.json

# 4. Paired GeoKV-VQ vs GeoKV-BM vs BF16 16K/32K retrieval (Qwen + Llama)
python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-3B-Instruct \
  --sections niah --no-baselines --niah-codecs bm,vq --niah-lengths 16384,32768 \
  --out benchmarks/results/niah_vq_vs_bm_qwen25_3b_rtx3060.json
python benchmarks/eval_real_llm.py --model unsloth/Llama-3.2-3B-Instruct \
  --sections niah --no-baselines --niah-codecs bm,vq --niah-lengths 16384,32768 \
  --out benchmarks/results/niah_vq_vs_bm_llama32_3b_rtx3060.json

# 5. Real pretrained 7B/8B evaluation (WikiText-2 PPL, NIAH 4K-32K, Multi-Needle, CoT, E2E model.generate())
python benchmarks/eval_real_llm.py --model Qwen/Qwen2.5-7B-Instruct \
  --niah-lengths 4096,16384,32768 --e2e-configs 1x4096,1x16384,1x32768,4x8192,8x4096,8x16384 \
  --e2e-gen-tokens 32 --resume --out benchmarks/results/llm_eval_qwen25_7b_l4.json

python benchmarks/eval_real_llm.py --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --niah-lengths 4096,16384,32768 --e2e-configs 1x4096,1x16384,1x32768,4x8192,8x4096 \
  --e2e-gen-tokens 32 --resume --out benchmarks/results/llm_eval_llama31_8b_l4.json

# 6. GeoKV-L4 indexing math proof, kernel/NVMe Direct-I/O bench, 64K E2E, and 6-way oracle diagnostic
python benchmarks/bench_dcbox_real_llm.py --out benchmarks/results/dcbox_real_llm_proof.json
python benchmarks/bench_l4_kernels.py --out benchmarks/results/l4_kernel_bench_rtx3060.json
python benchmarks/bench_l4_e2e.py --model unsloth/Llama-3.2-3B-Instruct --lengths 65536 \
  --out benchmarks/results/geokv_l4_llama32_3b_rtx3060.json
python benchmarks/bench_l4_oracle_diag.py --model Qwen/Qwen2.5-3B-Instruct --context-len 65536 \
  --n-facts 30 --n-query-facts 10 --out benchmarks/results/geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json

# 7. All-in-one cloud GPU runner (auto-adapts chunk sizes & VRAM guards for A100 40/80GB, L4 24GB, or G4)
COLAB_MODEL=Qwen/Qwen2.5-7B-Instruct python benchmarks/colab_run_gpu_suite.py
```

*Saved receipt inventory (`benchmarks/results/`): Cloud NVIDIA L4 (`kernel_bench_l4.json`, `llm_eval_qwen25_7b_l4.json`, `llm_eval_llama31_8b_l4.json` collected via `colab-mcp`), local RTX 3060 `GeoKV v1` & dense layerwise prefill (`kernel_bench_rtx3060.json`, `prefill_crossover_qwen25_3b_rtx3060.json`, `niah_vq_vs_bm_qwen25_3b_rtx3060.json`, `niah_vq_vs_bm_llama32_3b_rtx3060.json`, `llm_eval_qwen25_15b_rtx3060.json`, `llm_eval_qwen25_3b_rtx3060.json`), and local RTX 3060 `GeoKV-L4` (`dcbox_real_llm_proof.json`, `l4_kernel_bench_rtx3060.json`, `geokv_l4_llama32_3b_rtx3060.json`, `geokv_l4_qwen25_3b_rtx3060.json`, `geokv_l4_qwen25_15b_rtx3060.json`, `geokv_l4_oracle_diag_qwen25_3b_64k_rtx3060.json`).*

## Acknowledgments & References

- **Tier-2 NVMe `L4` & Box-Bound Indexing (`geokv/l4/`):** The `GeoKV-L4` 2-tier NVMe Direct-I/O cold-archive, dual-channel upper-bound + centroid box indexing, layerwise prefill, and persistent cold-session resume architecture is independently implemented for CUDA/Triton and sub-3-bit GeoKV wire formats, directly inspired by [HorizonKV (HKV)](https://github.com/ashhart/HKV) (Ash Hart, MIT License), as well as min-max page-bound retrieval ideas from **Quest** (ICML 2024) and **ArkVale** (NeurIPS 2024).
- **Geometric Compression & Baselines (`geokv/`):** Builds upon and evaluates against **Mezzadri (2007)** (Haar orthogonal sampling), **StreamingLLM** (attention sinks), **KIVI**, **QJL**, **PolarQuant**, and **TurboQuant**.

## License

Released under the [MIT License](LICENSE).
