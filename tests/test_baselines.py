"""Rigorous correctness, parity, and byte-accounting tests for SOTA KV-cache baselines
(KIVI-4bit/INT4, KIVI-2bit, TurboQuant-MSE, TurboQuant-Prod/QJL, PolarQuant, PolarQuant-4b).
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from geokv.baselines import (
    eval_kivi_2bit_np,
    eval_kivi_4bit_np,
    eval_polarquant_np,
    eval_turboquant_mse_np,
    eval_turboquant_prod_np,
    polar_forward_np,
    polar_inverse_np,
    polarquant_bytes_per_token,
    polarquant_level_centroids,
)


def test_polarquant_forward_inverse_exact_roundtrip() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((64, 128))
    for n_levels in (1, 4, 7):
        radii, angles = polar_forward_np(x, n_levels=n_levels)
        x_rec = polar_inverse_np(radii, angles)
        assert np.max(np.abs(x - x_rec)) < 1e-12, f"Polar round-trip error at n_levels={n_levels}"


def test_polarquant_analytical_centroids_symmetry_and_concentration() -> None:
    c1 = polarquant_level_centroids(1, 4)
    assert c1.shape == (16,)
    assert np.all(c1 > -math.pi) and np.all(c1 < math.pi)
    assert abs(float(np.mean(c1))) < 1e-12

    prev_spread = math.pi
    for lvl in range(2, 8):
        c = polarquant_level_centroids(lvl, 2)
        assert c.shape == (4,)
        assert np.all(c > 0.0) and np.all(c < 0.5 * math.pi)
        # Symmetry around pi/4: c[0] + c[-1] == pi/2 and c[1] + c[2] == pi/2
        assert abs(float(c[0] + c[-1]) - 0.5 * math.pi) < 1e-6
        assert abs(float(c[1] + c[2]) - 0.5 * math.pi) < 1e-6
        spread = float(c[-1] - c[0])
        assert spread < prev_spread, f"Level {lvl} should concentrate tighter around pi/4"
        prev_spread = spread


def test_cpu_baselines_byte_rates_and_sanity() -> None:
    rng = np.random.default_rng(77)
    n, d = 1024, 128
    q = rng.standard_normal((8, d))
    k = rng.standard_normal((n, d))
    v = rng.standard_normal((n, d))

    _, _, b_k4 = eval_kivi_4bit_np(q, k, v, group_size=64, residual_len=128)
    _, _, b_k2 = eval_kivi_2bit_np(q, k, v, group_size=64, residual_len=128)
    _, _, b_tqm = eval_turboquant_mse_np(q, k, v)
    _, _, b_tqp = eval_turboquant_prod_np(q, k, v)
    _, _, b_pq = eval_polarquant_np(q, k, v, k_b1=4, v_b1=2, b_hi=2, n_levels=7)
    _, _, b_pq4 = eval_polarquant_np(q, k, v, k_b1=4, v_b1=4, b_hi=2, n_levels=4)

    # At single-head n=1024, D=128: shared R (32KB) adds exactly +1.0 b/e; R+S adds +2.0 b/e
    assert 5.5 < b_k4 < 6.5    # 4.5b quantized + 128/1024 exact residual
    assert 3.8 < b_k2 < 4.5    # 2.5b quantized + 128/1024 exact residual
    assert abs(b_tqm - 3.625) < 1e-6     # 2.625 + 1.000 (shared R)
    assert abs(b_tqp - 4.6875) < 1e-6    # 2.6875 + 2.000 (shared R + S)
    assert polarquant_bytes_per_token(128, 7, 4, 2) == 50  # 32 + 16 + 2
    assert polarquant_bytes_per_token(128, 7, 2, 2) == 34  # 16 + 16 + 2
    assert polarquant_bytes_per_token(128, 4, 4, 2) == 62  # 32 + 14 + 16
    assert 3.62 < b_pq < 3.64            # 2.625 + 1.000 (shared R + tiny codebooks)
    assert 4.87 < b_pq4 < 4.89           # 3.875 + 1.000 (shared R + tiny codebooks)


@pytest.mark.parametrize(
    "method",
    ["kivi_4bit", "kivi_2bit", "turboquant_mse", "turboquant_prod", "polarquant", "polarquant_4b"],
)
def test_gpu_baseline_cache_matches_cpu_reference_and_dequant(method: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from geokv.hf_baselines import BaselineConfig, BaselineLayerCache

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    b, h_kv, g, d, l_seq = 1, 2, 4, 128, 320

    # Use bf16 inputs converted identically for CPU & GPU so quantization inputs match exactly
    k_t = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
    v_t = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
    q_t = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)

    cfg = BaselineConfig(method=method, group_size=64, residual_len=128, sink_size=4, local_window=32, flush_block=16)  # type: ignore[arg-type]
    cache = BaselineLayerCache(b, h_kv, d, cfg, device)
    # Test prefill + streaming single-token appends crossing flush boundaries
    cache.append(k_t[:, :, :280, :], v_t[:, :, :280, :])
    for t in range(280, l_seq):
        cache.append(k_t[:, :, t : t + 1, :], v_t[:, :, t : t + 1, :])

    assert cache.total_len == l_seq
    out_dec = cache.decode_attention(q_t)
    assert torch.isfinite(out_dec).all()

    # 1. Verify chunked decode_attention matches dequantize_all_bf16() + exact SDPA (including QJL algebraic identity!)
    kd, vd = cache.dequantize_all_bf16()
    ref_sdpa = torch.nn.functional.scaled_dot_product_attention(q_t, kd, vd, enable_gqa=True)
    rel_deq = float(torch.linalg.norm(out_dec.float() - ref_sdpa.float()) / torch.linalg.norm(ref_sdpa.float()))
    assert rel_deq < 0.015, f"GPU decode vs dequant mismatch for {method}: rel={rel_deq:.5f}"

    # 2. Verify GPU output matches CPU fp64 reference evaluator on head 0
    k_np = k_t[0, 0].float().cpu().numpy().astype(np.float64)
    v_np = v_t[0, 0].float().cpu().numpy().astype(np.float64)
    q_np = q_t[0, :g, 0].float().cpu().numpy().astype(np.float64)
    n_local_eff = cache.local_len
    if method == "kivi_4bit":
        _, out_np, _ = eval_kivi_4bit_np(q_np, k_np, v_np, group_size=64, residual_len=n_local_eff, sink_size=4)
    elif method == "kivi_2bit":
        _, out_np, _ = eval_kivi_2bit_np(q_np, k_np, v_np, group_size=64, residual_len=n_local_eff, sink_size=4)
    elif method == "turboquant_mse":
        _, out_np, _ = eval_turboquant_mse_np(q_np, k_np, v_np, sink_size=4, local_window=n_local_eff)
    elif method == "turboquant_prod":
        _, out_np, _ = eval_turboquant_prod_np(q_np, k_np, v_np, sink_size=4, local_window=n_local_eff)
    elif method == "polarquant":
        _, out_np, _ = eval_polarquant_np(q_np, k_np, v_np, k_b1=4, v_b1=2, b_hi=2, n_levels=7, sink_size=4, local_window=n_local_eff)
    else:
        _, out_np, _ = eval_polarquant_np(q_np, k_np, v_np, k_b1=4, v_b1=4, b_hi=2, n_levels=4, sink_size=4, local_window=n_local_eff)

    out_gpu_h0 = out_dec[0, :g, 0].float().cpu().numpy().astype(np.float64)
    rel_cpu = float(np.linalg.norm(out_gpu_h0 - out_np) / np.linalg.norm(out_np))
    # QJL sign-thresholding (res @ S^T >= 0) with FP16 vs FP64 S flips ~0.1% near-zero signs
    tol_cpu = 0.05 if method == "turboquant_prod" else 0.03
    assert rel_cpu < tol_cpu, f"GPU vs CPU baseline mismatch for {method}: rel={rel_cpu:.5f}"

    # 3. Verify strict zero-omission allocated GPU byte accounting at long context (L=4096)
    cache_4k = BaselineLayerCache(1, 4, 128, BaselineConfig(method=method), device)  # type: ignore[arg-type]
    cache_4k.append(
        torch.randn((1, 4, 4096, 128), device=device, dtype=torch.bfloat16),
        torch.randn((1, 4, 4096, 128), device=device, dtype=torch.bfloat16),
    )
    mb = cache_4k.measure_allocated_memory(include_shared_assets=False)
    expected_bounds = {
        "kivi_4bit": (4.7, 5.2),
        "kivi_2bit": (2.8, 3.3),
        "turboquant_mse": (2.60, 2.70),
        "turboquant_prod": (2.66, 2.75),
        "polarquant": (2.60, 2.70),
        "polarquant_4b": (3.85, 3.95),
    }
    lo, hi = expected_bounds[method]
    assert lo <= mb.true_bits_per_elem <= hi, (
        f"Unexpected allocated true_bits for {method} at 4K: {mb.true_bits_per_elem:.4f} not in [{lo}, {hi}]"
    )


@pytest.mark.parametrize(
    "method",
    ["kivi_4bit", "kivi_2bit", "turboquant_mse", "turboquant_prod", "polarquant", "polarquant_4b"],
)
def test_gpu_baseline_no_fp16_overflow_on_qwen_outliers(method: str) -> None:
    """Regression test: Qwen2.5 Layer-0 attention queries/keys routinely reach magnitude ~300-400,
    where unscaled FP16 Q@K^T exceeds 65504 -> +inf -> NaN. BF16 matmul + pre-scaled Q must stay finite.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from geokv.hf_baselines import BaselineConfig, BaselineLayerCache

    device = torch.device("cuda:0")
    torch.manual_seed(99)
    b, h_kv, g, d, l_seq = 1, 2, 7, 128, 256
    k_t = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16) * 2.0
    v_t = torch.randn((b, h_kv, l_seq, d), device=device, dtype=torch.bfloat16)
    q_t = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16) * 2.0
    # Inject Qwen2.5-scale outlier channels (~350 magnitude -> Q@K^T > 120,000 before scaling!)
    k_t[:, :, :, 0] = 350.0
    q_t[:, :, :, 0] = 350.0

    cfg = BaselineConfig(method=method, group_size=64, residual_len=128, sink_size=4, local_window=32, flush_block=16, center=True)  # type: ignore[arg-type]
    cache = BaselineLayerCache(b, h_kv, d, cfg, device)
    cache.append(k_t, v_t)
    out = cache.decode_attention(q_t)
    assert torch.isfinite(out).all(), f"Non-finite decode output on Qwen2.5 outlier scale for {method}"
    kd, vd = cache.dequantize_all_bf16()
    assert torch.isfinite(kd).all() and torch.isfinite(vd).all(), f"Non-finite dequant for {method}"
    # Verify exact centering parity on non-saturating query (where BF16 ULP=2.0 around 350 doesn't shift softmax by e^62)
    q_norm = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    out_n = cache.decode_attention(q_norm)
    ref_sdpa = torch.nn.functional.scaled_dot_product_attention(q_norm, kd, vd, enable_gqa=True)
    rel = float(torch.linalg.norm(out_n.float() - ref_sdpa.float()) / torch.linalg.norm(ref_sdpa.float()).clamp(min=1e-6))
    tol = 0.06 if method == "turboquant_prod" else 0.03
    assert rel < tol, f"Centered decode_attention vs dequant SDPA mismatch for {method}: rel={rel:.5f}"
    mb = cache.measure_allocated_memory(include_shared_assets=False)
    assert mb.precond_bytes == 2 * b * h_kv * d * 2, f"Expected mu_k+mu_v bytes counted in precond_bytes, got {mb.precond_bytes}"
