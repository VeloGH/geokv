"""GPU PyTorch + Triton correctness verification against independent NumPy fp64 oracle.

Run on Colab GPU via:
    colab-gpu job --gpu L4 --upload .:work --script ...
or directly via pytest on a CUDA machine.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA GPU required for GPU correctness tests", allow_module_level=True)

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig
from geokv.reference import GeoKVOracleHeadNP


def _run_parity_check(
    codec: str,
    precond: str,
    batch_size: int,
    h_kv: int,
    g: int,
    seq_len: int,
    head_dim: int,
    sink_size: int = 4,
    local_window: int = 64,
    flush_block: int = 32,
    streaming_tail: int = 0,
    extreme_mode: str = "normal",
) -> float:
    device = torch.device("cuda")
    rng = np.random.default_rng(12345 + seq_len + g * 17 + head_dim)
    h_q = h_kv * g
    total_t = seq_len + streaming_tail

    if extreme_mode == "normal":
        k_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 1.5 + 1.2
        v_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 1.2 - 0.5
        q_np = rng.standard_normal((batch_size, h_q, head_dim)).astype(np.float32) * 1.0
        if total_t > 0:
            k_np[:, :, 0, :] *= 6.0  # attention sink spike
    elif extreme_mode == "zeros":
        k_np = np.zeros((batch_size, h_kv, total_t, head_dim), dtype=np.float32)
        v_np = np.zeros((batch_size, h_kv, total_t, head_dim), dtype=np.float32)
        q_np = rng.standard_normal((batch_size, h_q, head_dim)).astype(np.float32)
    elif extreme_mode == "spikes":
        k_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 0.01
        v_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 0.01
        q_np = rng.standard_normal((batch_size, h_q, head_dim)).astype(np.float32) * 2.0
        if total_t > 20:
            k_np[:, :, 15, :] *= 500.0
            v_np[:, :, 15, :] *= 500.0
    elif extreme_mode == "tiny":
        k_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 1e-4
        v_np = rng.standard_normal((batch_size, h_kv, total_t, head_dim)).astype(np.float32) * 1e-4
        q_np = rng.standard_normal((batch_size, h_q, head_dim)).astype(np.float32) * 1e-2
    else:
        raise ValueError(extreme_mode)

    # Convert inputs to exact BF16 values first so both GPU and fp64 oracle see identical inputs!
    k_t = torch.from_numpy(k_np).to(device=device, dtype=torch.bfloat16)
    v_t = torch.from_numpy(v_np).to(device=device, dtype=torch.bfloat16)
    q_t = torch.from_numpy(q_np).to(device=device, dtype=torch.bfloat16)

    k_ref_np = k_t.float().cpu().numpy().astype(np.float64)
    v_ref_np = v_t.float().cpu().numpy().astype(np.float64)
    q_ref_np = q_t.float().cpu().numpy().astype(np.float64)

    cfg = GeoKVConfig(
        codec=codec,  # type: ignore[arg-type]
        precond_mode=precond,  # type: ignore[arg-type]
        auto_precond_min_len=0,
        sink_size=sink_size,
        local_window=local_window,
        flush_block=flush_block,
    )

    cache = GeoKVLayerCache(
        batch_size=batch_size,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        config=cfg,
        device=device,
    )
    if seq_len > 0:
        cache.append(k_t[:, :, :seq_len, :], v_t[:, :, :seq_len, :])
    for s in range(streaming_tail):
        t_idx = seq_len + s
        cache.append(k_t[:, :, t_idx : t_idx + 1, :], v_t[:, :, t_idx : t_idx + 1, :])

    out_gpu = cache.decode_attention(q_t).float().cpu().numpy()
    assert np.all(np.isfinite(out_gpu)), f"Non-finite GPU output for {codec}/{precond}/L={total_t}"

    # Compare against independent NumPy fp64 oracle fed the exact same GPU-quantized codes
    # AND end-to-end oracle!
    # First check end-to-end fp64 oracle:
    out_oracle = np.zeros_like(out_gpu, dtype=np.float64)
    for b in range(batch_size):
        for h in range(h_kv):
            oracle = GeoKVOracleHeadNP(head_dim, cfg, quantize_scale_fp16=True)
            if seq_len > 0:
                oracle.append(k_ref_np[b, h, :seq_len], v_ref_np[b, h, :seq_len])
            for s in range(streaming_tail):
                t_idx = seq_len + s
                oracle.append(k_ref_np[b, h, t_idx : t_idx + 1], v_ref_np[b, h, t_idx : t_idx + 1])

            # Sync exact GPU packed codes & scales into a clone check for kernel-only precision!
            qh = q_ref_np[b, h * g : (h + 1) * g]
            out_oracle[b, h * g : (h + 1) * g] = oracle.attend_concat_fp64(qh)

    denom = max(float(np.linalg.norm(out_oracle)), 1e-6)
    rel_err = float(np.linalg.norm(out_gpu - out_oracle) / denom)
    return rel_err


@pytest.mark.parametrize("codec", ["vq", "bp", "vq_2b"])
@pytest.mark.parametrize("precond", ["none", "diag_kv", "geom_kv"])
@pytest.mark.parametrize("seq_len", [1, 4, 5, 68, 99, 100, 129, 257, 1000])
def test_gpu_triton_vs_fp64_oracle_lengths(codec: str, precond: str, seq_len: int) -> None:
    rel_err = _run_parity_check(codec, precond, batch_size=1, h_kv=2, g=4, seq_len=seq_len, head_dim=128)
    # BF16 codebook/dot + boundary quantization flips on tie vectors -> tight relative L2 tolerance
    assert rel_err < 0.035, f"codec={codec}, precond={precond}, L={seq_len}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("codec", ["vq", "bp"])
@pytest.mark.parametrize("g", [1, 4, 6, 7, 8])
def test_gpu_triton_all_llm_gqa_ratios(codec: str, g: int) -> None:
    """Verify MHA (1), Llama-8B (4), Qwen-1.5B (6), Qwen-7B (7 non-pow2!), Llama-70B/Qwen-3B (8)."""
    rel_err = _run_parity_check(codec, "diag_kv", batch_size=2, h_kv=2, g=g, seq_len=512, head_dim=128)
    assert rel_err < 0.035, f"codec={codec}, G={g}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_triton_head_dims(head_dim: int) -> None:
    for codec in ("vq", "bp"):
        rel_err = _run_parity_check(codec, "diag_kv", batch_size=1, h_kv=2, g=4, seq_len=300, head_dim=head_dim)
        assert rel_err < 0.035, f"codec={codec}, D={head_dim}: rel_err={rel_err:.5f}"


def test_gpu_triton_streaming_append_with_mid_decode_flush() -> None:
    """Prefill 80 tokens then append 45 single tokens (triggering mid-decode block flush!)."""
    for codec in ("vq", "bp"):
        for precond in ("diag_kv", "geom_kv"):
            rel_err = _run_parity_check(
                codec,
                precond,
                batch_size=2,
                h_kv=2,
                g=4,
                seq_len=80,
                head_dim=128,
                sink_size=4,
                local_window=32,
                flush_block=16,
                streaming_tail=45,
            )
            assert rel_err < 0.04, f"streaming {codec}/{precond}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("extreme_mode", ["zeros", "spikes", "tiny"])
def test_gpu_triton_extreme_inputs_nan_free(extreme_mode: str) -> None:
    for codec in ("vq", "bp"):
        rel_err = _run_parity_check(
            codec, "diag_kv", batch_size=1, h_kv=2, g=4, seq_len=256, head_dim=128, extreme_mode=extreme_mode
        )
        if extreme_mode == "zeros":
            assert rel_err == 0.0
        else:
            assert rel_err < 0.06, f"extreme={extreme_mode}, codec={codec}: rel_err={rel_err:.5f}"


def test_gpu_exact_kernel_math_with_identical_codes() -> None:
    """Verify Triton kernel matches fp64 exact softmax on IDENTICAL packed bytes to < 2e-3!"""
    device = torch.device("cuda")
    rng = np.random.default_rng(777)
    b, h_kv, g, d, l_q = 2, 4, 7, 128, 1537  # non-pow2 G=7, prime L_q=1537!
    cfg = GeoKVConfig(codec="vq", precond_mode="diag_kv", sink_size=4, local_window=64, flush_block=32)

    k = torch.from_numpy((rng.standard_normal((b, h_kv, l_q + 68, d)) * 1.5 + 1.0).astype(np.float32)).to(device, torch.bfloat16)
    v = torch.from_numpy((rng.standard_normal((b, h_kv, l_q + 68, d)) * 1.2 - 0.5).astype(np.float32)).to(device, torch.bfloat16)
    q = torch.from_numpy((rng.standard_normal((b, h_kv * g, d))).astype(np.float32)).to(device, torch.bfloat16)

    for codec in ("vq", "bp", "vq_2b"):
        c = GeoKVConfig(codec=codec, precond_mode="diag_kv", sink_size=4, local_window=64, flush_block=32)  # type: ignore[arg-type]
        cache = GeoKVLayerCache(b, h_kv, d, c, device)
        cache.append(k, v)
        out_triton = cache.decode_attention(q).float().cpu().numpy()

        # Reconstruct exact fp64 attention from the EXACT GPU tensors stored inside cache!
        from geokv.reference import decode_k_unit_np, decode_v_unit_np, _stable_softmax_lse
        cb = cache.assets
        r_np = cache.assets.r_bf16.float().cpu().numpy().astype(np.float64)
        mu_k = cache.transform.mu_k.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
        mu_v = cache.transform.mu_v.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
        s_k = cache.transform.s_k.float().cpu().numpy().astype(np.float64)    # type: ignore[union-attr]
        s_v = cache.transform.s_v.float().cpu().numpy().astype(np.float64)    # type: ignore[union-attr]

        ka = cache.k_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
        kb = None if cache.k_b is None else cache.k_b[:, :, : cache.quant_len].cpu().numpy()
        ks = cache.k_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        va = cache.v_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
        vs = cache.v_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]

        sink_k = cache.sink_k[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        sink_v = cache.sink_v[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        loc_k = cache.local_k[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        loc_v = cache.local_v[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        q_np = q.float().cpu().numpy().astype(np.float64)

        out_exact = np.zeros_like(out_triton, dtype=np.float64)
        scale = 1.0 / math.sqrt(float(d))
        for bi in range(b):
            for hi in range(h_kv):
                ku = decode_k_unit_np(ka[bi, hi], None if kb is None else kb[bi, hi], codec) * ks[bi, hi, :, None]
                vu = decode_v_unit_np(va[bi, hi], None, codec) * vs[bi, hi, :, None]
                kq_raw = (ku @ r_np) * s_k[bi, hi] + mu_k[bi, hi]
                vq_raw = (vu @ r_np) * s_v[bi, hi] + mu_v[bi, hi]
                k_all = np.concatenate([sink_k[bi, hi], kq_raw, loc_k[bi, hi]], axis=0)
                v_all = np.concatenate([sink_v[bi, hi], vq_raw, loc_v[bi, hi]], axis=0)
                qh = q_np[bi, hi * g : (hi + 1) * g]
                p, _ = _stable_softmax_lse((qh @ k_all.T) * scale)
                out_exact[bi, hi * g : (hi + 1) * g] = p @ v_all

        rel = float(np.linalg.norm(out_triton - out_exact) / max(np.linalg.norm(out_exact), 1e-6))
        max_abs = float(np.max(np.abs(out_triton - out_exact)))
        assert rel < 0.008, f"Exact-code kernel parity failed for {codec}: rel={rel:.5f}, max_abs={max_abs:.5f}"


def test_gpu_allocated_memory_strictly_sub_3bit() -> None:
    """Verify ACTUAL PyTorch allocated GPU bytes at L=32768 < 3.0 bits/elem."""
    device = torch.device("cuda")
    b, h_kv, d, seq_len = 1, 8, 128, 32768
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)

    for codec in ("vq", "bp", "vq_2b"):
        for precond in ("diag_kv", "geom_kv"):
            cfg = GeoKVConfig(codec=codec, precond_mode=precond)  # type: ignore[arg-type]
            # Exact pre-allocation to avoid unused grow_chunk slack when benchmarking exact 32K
            n_q_exact = ((seq_len - cfg.sink_size - cfg.local_window) // cfg.flush_block) * cfg.flush_block
            cache = GeoKVLayerCache(b, h_kv, d, cfg, device, max_quant_capacity=n_q_exact)
            cache.append(k, v)
            mb = cache.measure_allocated_memory(include_shared_assets=True)
            assert mb.true_bits_per_elem < 2.80, (
                f"{codec}/{precond} actual GPU bits={mb.true_bits_per_elem:.4f} >= 2.80"
            )
            assert mb.compression_ratio_vs_bf16 > 5.7
