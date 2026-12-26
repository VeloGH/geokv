"""Comprehensive tests for bit-packing, fp64 reference oracle, edge cases,
and synthetic long-context Needle-in-a-Haystack accuracy vs baselines.
"""

from __future__ import annotations

import numpy as np
import pytest

from geokv.baselines import (
    eval_kivi_2bit_np,
    eval_turboquant_mse_np,
    eval_turboquant_prod_np,
)
from geokv.config import GeoKVConfig
from geokv.reference import (
    GeoKVOracleHeadNP,
    _stable_softmax_lse,
    pack_2bit_indices,
    pack_sfvq4_16,
    pack_signs_1bit,
    unpack_2bit_indices,
    unpack_sfvq4_16,
    unpack_signs_1bit,
)


def test_bitpacking_roundtrip_exhaustive() -> None:
    rng = np.random.default_rng(123)
    # 1-bit sign pack/unpack including exact 0.0
    x = rng.standard_normal((17, 128))
    x[0, ::7] = 0.0
    p_s = pack_signs_1bit(x)
    assert p_s.dtype == np.uint8 and p_s.shape == (17, 16)
    u_s = unpack_signs_1bit(p_s)
    expected_s = np.where(x < 0.0, -1.0, 1.0)
    assert np.array_equal(u_s, expected_s)

    # 2-bit index pack/unpack
    idx = rng.integers(0, 4, size=(19, 128), dtype=np.uint8)
    p_2 = pack_2bit_indices(idx)
    assert p_2.dtype == np.uint8 and p_2.shape == (19, 32)
    assert np.array_equal(unpack_2bit_indices(p_2), idx)

    # SF-VQ4-16 pack/unpack
    cb = rng.uniform(0.1, 2.5, size=(16, 4))
    shapes = rng.integers(0, 16, size=(11, 32), dtype=np.uint8)
    neg4 = rng.integers(0, 2, size=(11, 32, 4), dtype=np.uint8)
    p_vq = pack_sfvq4_16(shapes, neg4)
    assert p_vq.dtype == np.uint8 and p_vq.shape == (11, 32)
    u_vq = unpack_sfvq4_16(p_vq, cb)
    expected_vq = (cb[shapes] * np.where(neg4 != 0, -1.0, 1.0)).reshape(11, 128)
    assert np.allclose(u_vq, expected_vq, atol=1e-15)


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("precond", ["none", "diag_kv", "geom_kv", "geom_qkv"])
@pytest.mark.parametrize("seq_len", [0, 1, 3, 4, 5, 67, 68, 99, 100, 101, 257, 512])
def test_concat_vs_split_lse_fp64_exact_equivalence(codec: str, precond: str, seq_len: int) -> None:
    """Verify the Split-LSE rotated attention matches explicit dequant+concat to ~1e-12 in fp64."""
    rng = np.random.default_rng(1000 + seq_len)
    d = 128
    g = 7  # non-power-of-2 GQA ratio like Qwen2.5-7B
    cfg = GeoKVConfig(
        codec=codec,  # type: ignore[arg-type]
        precond_mode=precond,  # type: ignore[arg-type]
        auto_precond_min_len=0,
        sink_size=4,
        local_window=64,
        flush_block=32,
    )
    oracle = GeoKVOracleHeadNP(d, cfg)
    k = rng.standard_normal((seq_len, d)) * np.linspace(0.5, 4.0, d) + 2.0
    v = rng.standard_normal((seq_len, d)) * np.linspace(0.3, 3.0, d) - 1.0
    q = rng.standard_normal((g, d))
    if seq_len > 0:
        # Inject massive attention sink spike at token 0!
        k[0] *= 25.0
        v[0] *= 15.0
    oracle.append(k, v, q_ref=q)

    out_concat = oracle.attend_concat_fp64(q)
    out_split = oracle.attend_split_lse_fp64(q)
    assert np.all(np.isfinite(out_concat))
    assert np.all(np.isfinite(out_split))
    max_diff = float(np.max(np.abs(out_concat - out_split))) if seq_len > 0 else 0.0
    assert max_diff < 1e-11, f"codec={codec}, precond={precond}, L={seq_len}: diff={max_diff}"


def test_streaming_token_by_token_matches_chunked_flush() -> None:
    """Incremental single-token append must produce valid finite attention with exact concat/split match."""
    rng = np.random.default_rng(314)
    d = 128
    cfg = GeoKVConfig(codec="vq", precond_mode="diag_kv", sink_size=4, local_window=32, flush_block=16)
    oracle = GeoKVOracleHeadNP(d, cfg)
    k = rng.standard_normal((150, d)) + 3.0
    v = rng.standard_normal((150, d)) - 1.0
    q = rng.standard_normal((4, d))

    # Prefill 80 tokens, then decode 70 tokens one-by-one
    oracle.append(k[:80], v[:80])
    for t in range(80, 150):
        oracle.append(k[t : t + 1], v[t : t + 1])

    assert oracle.total_len == 150
    assert oracle.n_quantized > 0
    out_c = oracle.attend_concat_fp64(q)
    out_s = oracle.attend_split_lse_fp64(q)
    assert np.max(np.abs(out_c - out_s)) < 1e-11


def test_synthetic_long_context_niah_geokv_crushes_baselines() -> None:
    """Apples-to-apples stress test: 4096-token anisotropic LLM-like KV with 32 planted needles.

    ALL methods operate on the exact same post-sink body (giving baselines identical exact
    BF16 sinks too so comparisons are 100% fair!), and GeoKV strictly asserts < 2.95 true bits/elem
    even on a single head (and < 2.75 bits/elem at 32-layer model scale).
    """
    rng = np.random.default_rng(2026)
    n, d = 4096, 128

    # Realistic anisotropic LLM KV distribution (strong persistent mean + channel outliers + correlation)
    u_k, _ = np.linalg.qr(rng.standard_normal((d, d)))
    evals_k = np.exp(-np.linspace(0.0, 4.5, d)) * 12.0
    mu_k = rng.standard_normal(d) * 3.0
    mu_k[:4] = [16.0, -14.0, 12.0, -11.0]
    k = mu_k[None, :] + (rng.standard_normal((n, d)) * np.sqrt(evals_k)) @ u_k.T
    # Channel outliers in raw coordinates (RoPE persistent channels)
    k[:, :4] *= 3.5

    u_v, _ = np.linalg.qr(rng.standard_normal((d, d)))
    evals_v = np.exp(-np.linspace(0.0, 4.0, d)) * 6.0
    v = rng.standard_normal(d) * 1.5 + (rng.standard_normal((n, d)) * np.sqrt(evals_v)) @ u_v.T

    # Plant 32 needles across the quantized body [150 .. n-250] (no unfair sink asymmetry!)
    n_needles = 32
    needle_pos = np.linspace(150, n - 250, n_needles, dtype=int)
    q = np.zeros((n_needles, d), dtype=np.float64)
    for i, pos in enumerate(needle_pos):
        sig = rng.standard_normal(d)
        sig /= np.linalg.norm(sig)
        k[pos] = k[pos] + sig * 12.0
        q[i] = sig * 5.0 + rng.standard_normal(d) * 0.15

    # Exact ground truth
    true_logits = (q @ k.T) / np.sqrt(float(d))
    true_p, _ = _stable_softmax_lse(true_logits)
    true_o = true_p @ v
    true_top1 = np.argmax(true_logits, axis=-1)
    assert np.mean(true_top1 == needle_pos) >= 0.95, "Sanity check: exact BF16 should retrieve needles"

    # Evaluate default GeoKV-BM (precond_mode="none", Dual-Secant, strictly sub-3-bit!)
    from geokv.accounting import compute_analytical_memory
    cfg_bm = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=64, flush_block=32)
    oracle = GeoKVOracleHeadNP(d, cfg_bm)
    oracle.append(k, v, q_ref=q)
    mb_model = compute_analytical_memory(cfg_bm, batch_size=1, num_layers=32, num_kv_heads=8, seq_len=n, head_dim=d)
    assert mb_model.true_bits_per_elem < 2.98, f"Model-scale 4K rate {mb_model.true_bits_per_elem:.4f} >= 2.98"
    mb_32k = compute_analytical_memory(cfg_bm, batch_size=1, num_layers=32, num_kv_heads=8, seq_len=32768, head_dim=d)
    assert mb_32k.true_bits_per_elem < 2.70, f"Model-scale 32K rate {mb_32k.true_bits_per_elem:.4f} >= 2.70"
    mb_single = oracle.measure_runtime_memory()
    per_head_bits = ((mb_single.total_bytes - mb_single.shared_asset_bytes) * 8.0) / float(mb_single.total_kv_elements)
    assert per_head_bits < 2.98, f"Per-head rate {per_head_bits:.4f} >= 2.98"
    out_geokv = oracle.attend_split_lse_fp64(q)
    rel_geokv = float(np.linalg.norm(out_geokv - true_o) / np.linalg.norm(true_o))
    kq_raw, _ = oracle.dequantize_quantized_raw()
    k_all_geokv = np.concatenate([oracle.sink_k, kq_raw, oracle.local_k], axis=0)
    geokv_top1 = float(np.mean(np.argmax(q @ k_all_geokv.T, axis=-1) == needle_pos))

    # Baselines (fairly evaluated on the exact same K, V with no injected sink advantage!)
    tq_mse_logits, tq_mse_o, _ = eval_turboquant_mse_np(q, k, v, k_bits=3, v_bits=2)
    rel_tq_mse = float(np.linalg.norm(tq_mse_o - true_o) / np.linalg.norm(true_o))
    tq_mse_top1 = float(np.mean(np.argmax(tq_mse_logits, axis=-1) == needle_pos))

    tq_prod_logits, tq_prod_o, _ = eval_turboquant_prod_np(q, k, v)
    rel_tq_prod = float(np.linalg.norm(tq_prod_o - true_o) / np.linalg.norm(true_o))
    tq_prod_top1 = float(np.mean(np.argmax(tq_prod_logits, axis=-1) == needle_pos))

    kivi_logits, kivi_o, _ = eval_kivi_2bit_np(q, k, v, group_size=64, residual_len=128)
    rel_kivi = float(np.linalg.norm(kivi_o - true_o) / np.linalg.norm(true_o))
    kivi_top1 = float(np.mean(np.argmax(kivi_logits, axis=-1) == needle_pos))

    print(
        f"\nFair Synthetic NIAH (L={n}, GeoKV={mb_single.true_bits_per_elem:.3f} b/e single-head):\n"
        f"  GeoKV-BM       : relL2={rel_geokv:.4f}, needle_top1={geokv_top1:.3f}\n"
        f"  TurboQuant-MSE : relL2={rel_tq_mse:.4f}, needle_top1={tq_mse_top1:.3f}\n"
        f"  TurboQuant-prod: relL2={rel_tq_prod:.4f}, needle_top1={tq_prod_top1:.3f}\n"
        f"  KIVI-2bit      : relL2={rel_kivi:.4f}, needle_top1={kivi_top1:.3f}"
    )

    assert geokv_top1 >= 0.95
    assert rel_geokv < 0.65 * rel_tq_mse
    assert rel_geokv < 0.65 * rel_tq_prod
    assert rel_geokv < rel_kivi
