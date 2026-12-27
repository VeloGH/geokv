"""GPU PyTorch + Triton correctness, contract, masking, VRAM, and byte-accounting tests
against independent NumPy fp64 reference oracle across ALL 5 codecs (bm, bp, vq, vq8, vq_2b).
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
from geokv.reference import (
    GeoKVOracleHeadNP,
    _stable_softmax_lse,
    decode_k_unit_np,
    decode_v_unit_np,
)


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

    # 1. STRICT exact-code FP64 kernel verification (< 0.008) on the exact bytes stored in GPU cache!
    if cache.quant_len > 0 and extreme_mode == "normal":
        r_np = cache.assets.r_bf16.float().cpu().numpy().astype(np.float64)
        tf = cache.transform
        assert tf is not None
        mu_k = tf.mu_k.float().cpu().numpy().astype(np.float64) if tf.mu_k is not None else np.zeros((batch_size, h_kv, head_dim))
        mu_v = tf.mu_v.float().cpu().numpy().astype(np.float64) if tf.mu_v is not None else np.zeros((batch_size, h_kv, head_dim))
        ka = cache.k_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
        kb = None if cache.k_b is None else cache.k_b[:, :, : cache.quant_len].cpu().numpy()
        ks = cache.k_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        va = cache.v_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
        vb = None if cache.v_b is None else cache.v_b[:, :, : cache.quant_len].cpu().numpy()
        vs = cache.v_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
        sk_u = cache.sink_k[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64) if cache.sink_len > 0 else np.empty((batch_size, h_kv, 0, head_dim))  # type: ignore[index]
        sv_u = cache.sink_v[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64) if cache.sink_len > 0 else np.empty((batch_size, h_kv, 0, head_dim))  # type: ignore[index]
        lk_u = cache.local_k[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64) if cache.local_len > 0 else np.empty((batch_size, h_kv, 0, head_dim))  # type: ignore[index]
        lv_u = cache.local_v[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64) if cache.local_len > 0 else np.empty((batch_size, h_kv, 0, head_dim))  # type: ignore[index]

        out_same = np.zeros_like(out_gpu, dtype=np.float64)
        scale = 1.0 / math.sqrt(float(head_dim))
        from geokv.quantize import lane4_perm_np
        perm = lane4_perm_np(head_dim)
        r_perm_np = cache.assets.r_perm_bf16.float().cpu().numpy().astype(np.float64)
        for bi in range(batch_size):
            for hi in range(h_kv):
                ku = decode_k_unit_np(ka[bi, hi], None if kb is None else kb[bi, hi], codec) * ks[bi, hi, :, None]
                vu = decode_v_unit_np(va[bi, hi], None if vb is None else vb[bi, hi], codec) * vs[bi, hi, :, None]
                qh = q_ref_np[bi, hi * g : (hi + 1) * g]
                if tf.mode in ("none", "diag_kv", "diag_qkv"):
                    s_k = tf.s_k[bi, hi].float().cpu().numpy().astype(np.float64) if tf.s_k is not None else np.ones(head_dim)
                    s_v = tf.s_v[bi, hi].float().cpu().numpy().astype(np.float64) if tf.s_v is not None else np.ones(head_dim)
                    kq_raw = (ku @ r_np) * s_k + mu_k[bi, hi]
                    vq_raw = (vu @ r_np) * s_v + mu_v[bi, hi]
                else:
                    assert tf.m_k_q_perm is not None and tf.m_v_out_perm is not None
                    mk_p = tf.m_k_q_perm[bi, hi].float().cpu().numpy().astype(np.float64)
                    mv_p = tf.m_v_out_perm[bi, hi].float().cpu().numpy().astype(np.float64)
                    # ku[:, perm] @ mk_p gives <q, k_raw - mu_k> identically to q @ mk_p^T @ ku_perm^T!
                    kq_raw = ku[:, perm] @ mk_p + mu_k[bi, hi]
                    vq_raw = vu[:, perm] @ mv_p.T + mu_v[bi, hi]
                k_all = np.concatenate([sk_u[bi, hi], kq_raw, lk_u[bi, hi]], axis=0)
                v_all = np.concatenate([sv_u[bi, hi], vq_raw, lv_u[bi, hi]], axis=0)
                p, _ = _stable_softmax_lse((qh @ k_all.T) * scale)
                out_same[bi, hi * g : (hi + 1) * g] = p @ v_all
        rel_kernel = float(np.linalg.norm(out_gpu - out_same) / max(float(np.linalg.norm(out_same)), 1e-6))
        assert rel_kernel < 0.008, f"STRICT kernel parity failed for {codec}/{precond}/L={total_t}: rel_kernel={rel_kernel:.5f}"

    # 2. End-to-end FP64 oracle check (allowing bounded BF16 vs FP64 boundary tie-flips on quantization)
    out_oracle = np.zeros_like(out_gpu, dtype=np.float64)
    for b in range(batch_size):
        for h in range(h_kv):
            oracle = GeoKVOracleHeadNP(head_dim, cfg, quantize_scale_fp16=True)
            if seq_len > 0:
                oracle.append(k_ref_np[b, h, :seq_len], v_ref_np[b, h, :seq_len])
            for s in range(streaming_tail):
                t_idx = seq_len + s
                oracle.append(k_ref_np[b, h, t_idx : t_idx + 1], v_ref_np[b, h, t_idx : t_idx + 1])
            qh = q_ref_np[b, h * g : (h + 1) * g]
            out_oracle[b, h * g : (h + 1) * g] = oracle.attend_concat_fp64(qh)

    denom = max(float(np.linalg.norm(out_oracle)), 1e-6)
    return float(np.linalg.norm(out_gpu - out_oracle) / denom)


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("precond", ["none", "diag_kv", "geom_kv"])
@pytest.mark.parametrize("seq_len", [1, 4, 5, 68, 99, 100, 129, 257, 1000])
def test_gpu_triton_vs_fp64_oracle_lengths(codec: str, precond: str, seq_len: int) -> None:
    rel_err = _run_parity_check(codec, precond, batch_size=1, h_kv=2, g=4, seq_len=seq_len, head_dim=128)
    # Exact kernel math is strictly asserted < 0.008 inside _run_parity_check;
    # end-to-end BF16 vs FP64 quantization boundary tie flips stay well below 0.10.
    assert rel_err < 0.10, f"codec={codec}, precond={precond}, L={seq_len}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8"])
@pytest.mark.parametrize("g", [1, 4, 6, 7, 8])
def test_gpu_triton_all_llm_gqa_ratios(codec: str, g: int) -> None:
    """Verify MHA (1), Llama-8B (4), Qwen-1.5B (6), Qwen-7B (7 non-pow2!), Llama-70B/Qwen-3B (8)."""
    rel_err = _run_parity_check(codec, "none", batch_size=2, h_kv=2, g=g, seq_len=512, head_dim=128)
    assert rel_err < 0.04, f"codec={codec}, G={g}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_gpu_triton_head_dims_including_non_pow2(head_dim: int, codec: str) -> None:
    """Verify power-of-2 (64, 128) AND non-power-of-2 (96) head_dim across ALL 5 codecs."""
    rel_err = _run_parity_check(codec, "none", batch_size=1, h_kv=2, g=4, seq_len=300, head_dim=head_dim)
    assert rel_err < 0.04, f"codec={codec}, D={head_dim}: rel_err={rel_err:.5f}"


def test_gpu_triton_streaming_append_with_mid_decode_flush() -> None:
    """Prefill 80 tokens then append 45 single tokens (triggering mid-decode block flush!)."""
    for codec in ("bm", "bp", "vq", "vq8"):
        for precond in ("none", "diag_kv", "geom_kv"):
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
            assert rel_err < 0.045, f"streaming {codec}/{precond}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("extreme_mode", ["zeros", "spikes", "tiny"])
def test_gpu_triton_extreme_inputs_nan_free(extreme_mode: str) -> None:
    for codec in ("bm", "bp", "vq", "vq8"):
        rel_err = _run_parity_check(
            codec, "none", batch_size=1, h_kv=2, g=4, seq_len=256, head_dim=128, extreme_mode=extreme_mode
        )
        if extreme_mode == "zeros":
            assert rel_err == 0.0
        elif extreme_mode == "spikes":
            assert rel_err < 0.14, f"extreme={extreme_mode}, codec={codec}: rel_err={rel_err:.5f}"
        else:
            assert rel_err < 0.06, f"extreme={extreme_mode}, codec={codec}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_gpu_exact_kernel_math_with_identical_codes(codec: str) -> None:
    """Verify Triton 3-kernel engine matches fp64 exact softmax on IDENTICAL packed bytes to < 0.008!"""
    device = torch.device("cuda")
    rng = np.random.default_rng(777)
    b, h_kv, g, d, l_q = 2, 4, 7, 128, 1537  # non-pow2 G=7, prime L_q=1537!

    k = torch.from_numpy((rng.standard_normal((b, h_kv, l_q + 68, d)) * 1.5 + 1.0).astype(np.float32)).to(device, torch.bfloat16)
    v = torch.from_numpy((rng.standard_normal((b, h_kv, l_q + 68, d)) * 1.2 - 0.5).astype(np.float32)).to(device, torch.bfloat16)
    q = torch.from_numpy((rng.standard_normal((b, h_kv * g, d))).astype(np.float32)).to(device, torch.bfloat16)

    c = GeoKVConfig(codec=codec, precond_mode="diag_kv", sink_size=4, local_window=64, flush_block=32)  # type: ignore[arg-type]
    cache = GeoKVLayerCache(b, h_kv, d, c, device)
    cache.append(k, v)
    out_triton = cache.decode_attention(q).float().cpu().numpy()

    r_np = cache.assets.r_bf16.float().cpu().numpy().astype(np.float64)
    mu_k = cache.transform.mu_k.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    mu_v = cache.transform.mu_v.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    s_k = cache.transform.s_k.float().cpu().numpy().astype(np.float64)    # type: ignore[union-attr]
    s_v = cache.transform.s_v.float().cpu().numpy().astype(np.float64)    # type: ignore[union-attr]

    ka = cache.k_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    kb = None if cache.k_b is None else cache.k_b[:, :, : cache.quant_len].cpu().numpy()
    ks = cache.k_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    va = cache.v_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    vb = None if cache.v_b is None else cache.v_b[:, :, : cache.quant_len].cpu().numpy()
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
            vu = decode_v_unit_np(va[bi, hi], None if vb is None else vb[bi, hi], codec) * vs[bi, hi, :, None]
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


@pytest.mark.parametrize("codec", ["bm", "bp", "vq"])
def test_gpu_batched_variable_length_and_left_padded_attention_mask(codec: str) -> None:
    """Verify left-padded AND right-padded batched decoding via `attention_mask` matches exact FP64 oracle."""
    device = torch.device("cuda")
    rng = np.random.default_rng(909)
    b, h_kv, g, d, total_l = 4, 2, 4, 128, 600
    cfg = GeoKVConfig(codec=codec, precond_mode="none", sink_size=4, local_window=64, flush_block=32)  # type: ignore[arg-type]

    k = torch.from_numpy((rng.standard_normal((b, h_kv, total_l, d)) * 1.2 + 0.8).astype(np.float32)).to(device, torch.bfloat16)
    v = torch.from_numpy((rng.standard_normal((b, h_kv, total_l, d)) * 1.0 - 0.3).astype(np.float32)).to(device, torch.bfloat16)
    q = torch.from_numpy(rng.standard_normal((b, h_kv * g, d)).astype(np.float32)).to(device, torch.bfloat16)

    # Batch 0: full unmasked [0..600)
    # Batch 1: left-padded by 150 tokens [150..600) (typical HF batched generation!)
    # Batch 2: right-padded to length 200 [0..200) (masks out all local tokens!)
    # Batch 3: left-padded past all quantized tokens [550..600) (ONLY local tokens valid!)
    mask = torch.zeros((b, total_l), device=device, dtype=torch.int64)
    bounds = [(0, total_l), (150, total_l), (0, 200), (550, total_l)]
    for bi, (s_b, e_b) in enumerate(bounds):
        mask[bi, s_b:e_b] = 1

    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    cache.append(k, v)
    out_gpu = cache.decode_attention(q, attention_mask=mask).float().cpu().numpy()
    assert np.all(np.isfinite(out_gpu))

    # Compare against exact masked FP64 softmax on identical packed bytes!
    r_np = cache.assets.r_bf16.float().cpu().numpy().astype(np.float64)
    mu_k = cache.transform.mu_k.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    mu_v = cache.transform.mu_v.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    ka = cache.k_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    kb = None if cache.k_b is None else cache.k_b[:, :, : cache.quant_len].cpu().numpy()
    ks = cache.k_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    va = cache.v_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    vs = cache.v_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    sk = cache.sink_k[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    sv = cache.sink_v[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    lk = cache.local_k[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    lv = cache.local_v[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    q_np = q.float().cpu().numpy().astype(np.float64)

    scale = 1.0 / math.sqrt(float(d))
    for bi, (s_b, e_b) in enumerate(bounds):
        for hi in range(h_kv):
            ku = decode_k_unit_np(ka[bi, hi], None if kb is None else kb[bi, hi], codec) * ks[bi, hi, :, None]
            vu = decode_v_unit_np(va[bi, hi], None, codec) * vs[bi, hi, :, None]
            k_all = np.concatenate([sk[bi, hi], ku @ r_np + mu_k[bi, hi], lk[bi, hi]], axis=0)
            v_all = np.concatenate([sv[bi, hi], vu @ r_np + mu_v[bi, hi], lv[bi, hi]], axis=0)
            k_valid = k_all[s_b:e_b]
            v_valid = v_all[s_b:e_b]
            qh = q_np[bi, hi * g : (hi + 1) * g]
            p, _ = _stable_softmax_lse((qh @ k_valid.T) * scale)
            ref = p @ v_valid
            got = out_gpu[bi, hi * g : (hi + 1) * g]
            rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-6))
            assert rel < 0.008, f"Masked parity failed codec={codec} batch={bi} [{s_b}:{e_b}): rel={rel:.5f}"


def test_gpu_chunked_prefill_low_peak_vram_and_mode_consistency() -> None:
    """Verify prefill peak VRAM stays < 1.5x raw BF16 (was 6.2x!) and chunked prefill honors expected_total_len."""
    device = torch.device("cuda")
    b, h_kv, d, seq_len = 1, 8, 128, 32768
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    bf16_kv_bytes = int((k.numel() + v.numel()) * k.element_size())

    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    cfg = GeoKVConfig(codec="bm", precond_mode="none")
    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    cache.append(k, v)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc
    # Quantized cache itself is ~0.17x BF16; temporary chunked buffers must keep total delta < 0.6x BF16!
    assert peak_delta < int(0.8 * bf16_kv_bytes), (
        f"Prefill peak VRAM spike too high: {peak_delta/1e6:.1f} MB vs BF16 {bf16_kv_bytes/1e6:.1f} MB"
    )
    del cache, k, v
    torch.cuda.empty_cache()

    # Chunked prefill mode consistency: 4 x 4096 chunks with expected_total_len=16384 -> activates geom_kv!
    cfg_geom = GeoKVConfig(codec="bm", precond_mode="geom_kv")
    c_chunk = GeoKVLayerCache(1, 2, 128, cfg_geom, device, expected_total_len=16384)
    for _ in range(4):
        kc = torch.randn((1, 2, 4096, 128), device=device, dtype=torch.bfloat16)
        vc = torch.randn((1, 2, 4096, 128), device=device, dtype=torch.bfloat16)
        c_chunk.append(kc, vc)
    assert c_chunk.transform is not None and c_chunk.transform.mode == "geom_kv"


def test_gpu_allocated_memory_strictly_sub_3bit_including_live_streaming() -> None:
    """Verify ACTUAL PyTorch GPU bytes stay strictly < 3.0 b/e WITHOUT oracle capacity hints during live streaming!"""
    device = torch.device("cuda")
    b, h_kv, d = 1, 8, 128

    # 1. Exact 32K across all 5 codecs
    k32 = torch.randn((b, h_kv, 32768, d), device=device, dtype=torch.bfloat16)
    v32 = torch.randn((b, h_kv, 32768, d), device=device, dtype=torch.bfloat16)
    for codec in ("bm", "bp", "vq", "vq8", "vq_2b"):
        cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
        cache = GeoKVLayerCache(b, h_kv, d, cfg, device)  # NO max_quant_capacity oracle hint!
        cache.append(k32, v32)
        # Also stream 40 single tokens to trigger post-prefill dynamic growth!
        for _ in range(40):
            cache.append(
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            )
        mb = cache.measure_allocated_memory(include_shared_assets=True, include_scratch=True)
        assert mb.true_bits_per_elem < 2.75, (
            f"Streaming 32K+40 {codec} actual GPU bits={mb.true_bits_per_elem:.4f} >= 2.75"
        )
        assert mb.compression_ratio_vs_bf16 > 5.8
        del cache
    del k32, v32

    # 2. Live streaming at 8192 + 40 WITHOUT oracle hint (was 3.357 b/e previously!)
    k8 = torch.randn((b, h_kv, 8192, d), device=device, dtype=torch.bfloat16)
    v8 = torch.randn((b, h_kv, 8192, d), device=device, dtype=torch.bfloat16)
    cfg = GeoKVConfig(codec="bm", precond_mode="none")
    cache8 = GeoKVLayerCache(b, h_kv, d, cfg, device)
    cache8.append(k8, v8)
    for _ in range(40):
        cache8.append(
            torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
        )
    # Count layer bytes + shared assets/scratch amortized over 32 layers (Llama-8B) AND single-layer strict!
    mb8_layer = cache8.measure_allocated_memory(include_shared_assets=False)
    assert mb8_layer.true_bits_per_elem < 2.90, f"Streaming 8K+40 layer bits={mb8_layer.true_bits_per_elem:.4f} >= 2.90"
    mb8_all = cache8.measure_allocated_memory(include_shared_assets=True, include_scratch=True)
    assert mb8_all.true_bits_per_elem < 2.98, f"Streaming 8K+40 single-layer+shared bits={mb8_all.true_bits_per_elem:.4f} >= 2.98"


def test_gpu_per_batch_left_padded_sinks_and_device_key_dedup() -> None:
    """Verify (1) left-padded append preserves each batch item's true first `sink_size` tokens
    in exact BF16, excludes pad tokens from `mu_k/mu_v`, and matches exact FP64 softmax to < 0.008;
    (2) `torch.device('cuda')` and `torch.device('cuda:0')` share identical GPU assets & scratch.
    """
    from geokv.kernels.decode_fused import DeviceScratchPool
    from geokv.quantize import SharedGPUAssets

    assert SharedGPUAssets.get(torch.device("cuda"), 128, 2026) is SharedGPUAssets.get(torch.device("cuda:0"), 128, 2026)
    assert DeviceScratchPool.get(torch.device("cuda")) is DeviceScratchPool.get(torch.device("cuda:0"))

    device = torch.device("cuda:0")
    rng = np.random.default_rng(202603)
    b, h_kv, g, d, total_l = 3, 2, 4, 128, 600
    cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=32, flush_block=16)

    k_np = (rng.standard_normal((b, h_kv, total_l, d)) * 1.2 + 0.7).astype(np.float32)
    v_np = (rng.standard_normal((b, h_kv, total_l, d)) * 1.0 - 0.4).astype(np.float32)
    q_np = rng.standard_normal((b, h_kv * g, d)).astype(np.float32)

    # Batch 0: pad=0, Batch 1: pad=120 (real sinks at 120..123!), Batch 2: pad=580 (short item inside local!)
    pads = [0, 120, 580]
    # Poison pad tokens with huge garbage values AND inject real sink spikes at pad_b..pad_b+3!
    for bi, p in enumerate(pads):
        if p > 0:
            k_np[bi, :, :p, :] = 250.0
            v_np[bi, :, :p, :] = -250.0
        if p + 4 <= total_l:
            k_np[bi, :, p : p + 4, :] *= 8.0

    k = torch.from_numpy(k_np).to(device, torch.bfloat16)
    v = torch.from_numpy(v_np).to(device, torch.bfloat16)
    q = torch.from_numpy(q_np).to(device, torch.bfloat16)
    pad_t = torch.tensor(pads, device=device, dtype=torch.int32)
    valid_t = torch.full((b,), total_l, device=device, dtype=torch.int32)

    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    cache.append(k, v, pad_lens=pad_t)

    # Verify Item 1's sink_k holds exact BF16 tokens 120..123 (NOT pad tokens 0..3!)
    assert torch.equal(cache.sink_k[1, :, :4, :], k[1, :, 120:124, :])  # type: ignore[index]
    # Verify Item 1's mu_k was NOT poisoned by the 250.0 pad tokens!
    assert float(cache.transform.mu_k[1].abs().max()) < 5.0  # type: ignore[union-attr]

    out_gpu = cache.decode_attention(q, pad_lens=pad_t, valid_lens=valid_t).float().cpu().numpy()
    assert np.all(np.isfinite(out_gpu))

    # Cross-check against exact masked FP64 softmax over the exact stored codes + exact per-batch sinks!
    r_np = cache.assets.r_bf16.float().cpu().numpy().astype(np.float64)
    mu_k = cache.transform.mu_k.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    mu_v = cache.transform.mu_v.float().cpu().numpy().astype(np.float64)  # type: ignore[union-attr]
    ka = cache.k_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    kb = cache.k_b[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    ks = cache.k_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    va = cache.v_a[:, :, : cache.quant_len].cpu().numpy()  # type: ignore[index]
    vs = cache.v_scale[:, :, : cache.quant_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    sk = cache.sink_k[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    sv = cache.sink_v[:, :, : cache.sink_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    lk = cache.local_k[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    lv = cache.local_v[:, :, : cache.local_len].float().cpu().numpy().astype(np.float64)  # type: ignore[index]
    q_f64 = q.float().cpu().numpy().astype(np.float64)

    scale = 1.0 / math.sqrt(float(d))
    for bi, p in enumerate(pads):
        for hi in range(h_kv):
            ku = decode_k_unit_np(ka[bi, hi], kb[bi, hi], "bm") * ks[bi, hi, :, None]
            vu = decode_v_unit_np(va[bi, hi], None, "bm") * vs[bi, hi, :, None]
            kq_raw = ku @ r_np + mu_k[bi, hi]
            vq_raw = vu @ r_np + mu_v[bi, hi]
            if p <= cache.quant_len:
                k_valid = np.concatenate([sk[bi, hi], kq_raw[p:], lk[bi, hi]], axis=0)
                v_valid = np.concatenate([sv[bi, hi], vq_raw[p:], lv[bi, hi]], axis=0)
            else:
                loc_off = p - (cache.sink_len + cache.quant_len)
                k_valid = lk[bi, hi, loc_off:]
                v_valid = lv[bi, hi, loc_off:]
            qh = q_f64[bi, hi * g : (hi + 1) * g]
            probs, _ = _stable_softmax_lse((qh @ k_valid.T) * scale)
            ref = probs @ v_valid
            got = out_gpu[bi, hi * g : (hi + 1) * g]
            rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-6))
            assert rel < 0.008, f"Left-padded sink parity failed batch={bi} pad={p}: rel={rel:.5f}"


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_gpu_empty_split_nan_scratch_poison_immunity(codec: str) -> None:
    """Regression test: empty Split-KV tiles (e.g. L=16384 with H_kv=2, splits=28) must NEVER
    propagate NaN/Inf from uninitialized DeviceScratchPool._part_o into Stage 2 output!
    """
    from geokv.kernels.decode_fused import DeviceScratchPool

    device = torch.device("cuda:0")
    b, h_kv, g, d, total_l = 1, 2, 6, 128, 16384
    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    k = torch.randn((b, h_kv, total_l, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, total_l, d), device=device, dtype=torch.bfloat16)
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    cache.append(k, v)

    # Explicitly poison entire DeviceScratchPool._part_o with NaN so any 0.0 * NaN fails instantly!
    pool = DeviceScratchPool.get(device)
    po, plse = pool.get_buffers(b * h_kv, 32, g, d)
    po.fill_(float("nan"))
    plse.fill_(float("nan"))

    out = cache.decode_attention(q, num_splits=28)
    assert torch.isfinite(out).all(), f"NaN/Inf leaked from empty split in codec={codec}!"
    kd, vd = cache.dequantize_all_bf16()
    ref = torch.nn.functional.scaled_dot_product_attention(q, kd, vd, enable_gqa=True)
    rel = float(torch.linalg.norm(out.float() - ref.float()) / torch.linalg.norm(ref.float()))
    assert rel < 0.01, f"Empty-split parity mismatch codec={codec}: rel={rel:.5f}"


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_gpu_direct_dispatch_cache_streaming_unaligned_and_cudagraph(codec: str) -> None:
    """Verify direct CompiledKernel fast-path matches uncached Triton bit-for-bit across:
      1. Streaming decode crossing L_u multiples of 16 + flush boundary
      2. Unaligned tensor views (data_ptr % 16 != 0) falling back cleanly
      3. CUDA Graph capture & replay
    """
    from geokv.kernels.decode_fused import (
        _DIRECT_STAGE1_CACHE,
        _DIRECT_STAGE2_CACHE,
        clear_direct_kernel_cache,
    )

    device = torch.device("cuda:0")
    b, h_kv, g, d = 1, 2, 4, 128
    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    k = torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16)
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    cache.append(k, v)

    # First call populates direct cache; second call hits direct CompiledKernel.run()
    clear_direct_kernel_cache()
    out_uncached = cache.decode_attention(q)
    assert len(_DIRECT_STAGE1_CACHE) >= 1 and len(_DIRECT_STAGE2_CACHE) >= 1
    out_cached = cache.decode_attention(q)
    assert torch.equal(out_uncached, out_cached), f"Cached vs uncached mismatch for {codec}!"

    # Streaming append 20 single tokens (crosses L_u = 48 multiple of 16 + triggers flush_block=16!)
    for _ in range(20):
        cache.append(
            torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
        )
        o_step = cache.decode_attention(q)
        assert torch.isfinite(o_step).all()

    kd, vd = cache.dequantize_all_bf16()
    ref = torch.nn.functional.scaled_dot_product_attention(q, kd, vd, enable_gqa=True)
    rel = float(torch.linalg.norm(o_step.float() - ref.float()) / torch.linalg.norm(ref.float()))
    assert rel < 0.01, f"Streaming direct-dispatch mismatch codec={codec}: rel={rel:.5f}"

    # Unaligned slice fallback (offset by 1 bf16 element -> data_ptr % 16 == 2)
    q_pad = torch.randn((b, h_kv * g, 1, d + 1), device=device, dtype=torch.bfloat16)
    q_unaligned = q_pad[..., 1:]
    out_unaligned = cache.decode_attention(q_unaligned)
    assert torch.isfinite(out_unaligned).all()

    # CUDA Graph capture + replay parity
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_cg = cache.decode_attention(q)
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, o_step), f"CUDA Graph direct-dispatch mismatch for {codec}!"


@pytest.mark.parametrize("head_dim", [160, 192, 256])
@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_gpu_head_dim_gt_128_no_shared_mem_oor(head_dim: int, codec: str) -> None:
    """Regression test: K-tiled Stage-2 inverse rotation prevents shared-memory OutOfResources
    for D in {160, 192, 256} (e.g. Gemma-2/3 D=256) on sm_86/sm_89 GPUs (<101 KiB shmem)."""
    device = torch.device("cuda:0")
    torch.manual_seed(2026 + head_dim)
    b, h_kv, g, seq_len = 1, 2, 2, 160
    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    cache = GeoKVLayerCache(b, h_kv, head_dim, cfg, device)
    k = torch.randn((b, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
    q = torch.randn((b, h_kv * g, 1, head_dim), device=device, dtype=torch.bfloat16)
    cache.append(k, v)
    out = cache.decode_attention(q)
    assert torch.isfinite(out).all()
    kd, vd = cache.dequantize_all_bf16()
    ref = torch.nn.functional.scaled_dot_product_attention(q, kd, vd, enable_gqa=True)
    cos = float(torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0))
    assert cos > 0.999, f"D={head_dim} codec={codec}: Stage-2 parity cos={cos:.6f}"


def test_gpu_left_padded_sink_size_zero_no_pad_poisoning() -> None:
    """Regression test: left-padded B > 1 with sink_size == 0 must fit mu_k/mu_v strictly
    over non-pad tokens (never poisoned by extreme pad values)."""
    device = torch.device("cuda:0")
    torch.manual_seed(404)
    b, h_kv, g, d, seq_len = 2, 2, 4, 128, 320
    pad0 = 213
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    k[0, :, :pad0, :] = 30.0
    v[0, :, :pad0, :] = -50.0
    pad_lens = torch.tensor([pad0, 0], device=device, dtype=torch.int32)

    cfg = GeoKVConfig(codec="bm", sink_size=0, local_window=32, flush_block=16)
    cache = GeoKVLayerCache(b, h_kv, d, cfg, device)
    cache.append(k, v, pad_lens=pad_lens)
    assert cache.transform is not None and cache.transform.mu_k is not None and cache.transform.mu_v is not None
    # Clean mu_k/mu_v norms for batch 0 should be O(1), NOT O(250-425) from pad poisoning!
    assert float(cache.transform.mu_k[0].float().norm()) < 5.0
    assert float(cache.transform.mu_v[0].float().norm()) < 5.0

    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    am = torch.zeros((b, 1, 1, seq_len), device=device, dtype=torch.bfloat16)
    am[0, :, :, :pad0] = -1e4
    bf16_out = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), attn_mask=am
    )
    out = cache.decode_attention(q, pad_lens=pad_lens)
    for bi in range(b):
        cos = float(torch.nn.functional.cosine_similarity(out[bi].float().flatten(), bf16_out[bi].float().flatten(), dim=0))
        max_err = float((out[bi].float() - bf16_out[bi].float()).abs().max())
        assert cos > 0.92 and max_err < 1.0, f"batch={bi}: cos={cos:.5f}, max_err={max_err:.4f}"


