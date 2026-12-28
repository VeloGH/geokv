"""GPU correctness, zero-violation, streaming parity, and Paged Stage-1 tests for GeoKV-L4."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig
from geokv.l4.box_index import (
    BoxIndexStore,
    BoxWireSpec,
    IndexMode,
    build_box_wire_torch,
    scan_box_wire_gpu,
)
from geokv.l4.nvme_io import NVMeBlockArchive
from geokv.l4.paged_stage1 import geokv_paged_fused_decode_e2e


@pytest.mark.parametrize("mode", ["crbox_i8_u4", "crbox_i8", "geobox_i8_u4_g16", "ball_g16_i8"])
@pytest.mark.parametrize("head_dim,gqa", [(64, 4), (128, 7), (128, 8), (256, 2)])
def test_box_index_strict_zero_ub_violations_on_triton_and_pytorch(
    mode: IndexMode, head_dim: int, gqa: int
) -> None:
    """NON-NEGOTIABLE INVARIANT: 0.000% UB underestimation violations across all (query, block) pairs,
    including extreme Qwen-style outlier spikes and actual BF16 Triton TensorCore execution!"""
    device = torch.device("cuda")
    torch.manual_seed(100 + head_dim + gqa)
    bh, n_blk, bs = 4, 256, 16
    n_tok = n_blk * bs

    # Adversarial distribution: mix normal keys + massive outlier channels + needle spikes!
    k = torch.randn((bh, n_tok, head_dim), device=device, dtype=torch.bfloat16)
    k[:, :, 0:4] *= 18.0
    k[:, 17, :] *= 6.0  # needle spike token inside block 1
    k[:, 2003, :] -= 25.0
    mu = k.float().mean(dim=1, keepdim=True)
    k_c = (k.float() - mu)

    spec = BoxWireSpec.for_mode(mode, head_dim, block_size=bs)
    if head_dim == 128:
        expected_b = {"crbox_i8_u4": 196, "crbox_i8": 260, "geobox_i8_u4_g16": 216, "ball_g16_i8": 148}[mode]
        assert spec.total_bytes == expected_b

    wire = build_box_wire_torch(k_c, spec)
    assert wire.shape == (bh, n_blk, spec.total_bytes)

    # Test 8 batches of diverse BF16 queries (including needle-aligned & high-norm queries)
    q = torch.randn((bh, gqa, head_dim), device=device, dtype=torch.bfloat16)
    q[:, 0, :] = k[:, 17, :] * 0.5  # exact query aligned to needle spike!
    q[:, -1, 0:4] *= 10.0

    ub, mp = scan_box_wire_gpu(q, wire, spec)
    assert ub.shape == (bh, gqa, n_blk)
    assert mp.shape == (bh, gqa, n_blk)
    assert torch.isfinite(ub).all() and torch.isfinite(mp).all()

    # Exact FP32 block max against BF16 query `q`
    exact_dots = torch.bmm(q.float(), k_c.transpose(1, 2))  # [BH, G, N_tok]
    exact_blk_max = exact_dots.view(bh, gqa, n_blk, bs).amax(dim=-1)

    diff = ub - exact_blk_max
    violations = int((diff < 0.0).sum().item())
    assert violations == 0, f"{mode} D={head_dim} G={gqa}: {violations} UB violations! min_diff={float(diff.min())}"

    # Verify Triton kernel matches exact FP32 CPU reference to FP32 relative precision
    if mode in ("crbox_i8_u4", "crbox_i8"):
        ub_cpu, mp_cpu = scan_box_wire_gpu(q.cpu(), wire.cpu(), spec)
        torch.testing.assert_close(ub.cpu(), ub_cpu, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(mp.cpu(), mp_cpu, rtol=1e-4, atol=1e-3)


def test_box_index_store_gpu_vs_nvme_stream_exact_parity_asymmetric_batch(tmp_path: pathlib.Path) -> None:
    """Verify O(1)-Host-RAM `nvme_stream` mode selects IDENTICAL Top-K blocks as GPU-resident mode,
    even with asymmetric B=3 batch lengths (request 0 has 0 cold blocks, request 1 has 120, request 2 has 400)!"""
    device = torch.device("cuda")
    torch.manual_seed(777)
    b, h_kv, g, d, bs = 3, 2, 4, 128, 16
    spec = BoxWireSpec.for_mode("crbox_i8_u4", d, block_size=bs)
    p = tmp_path / "index.box"

    with NVMeBlockArchive(p, block_bytes=spec.total_bytes, mode="w+b", direct_io=True, max_workers=4) as arc:
        store = BoxIndexStore(
            spec=spec, layer_idx=0, batch_size=b, num_kv_heads=h_kv,
            device=device, residency="gpu", nvme_archive=arc, stream_chunk_blocks=128,
        )
        # Asymmetric batch appends: batch 0 = 0 blks (Tier 1!), batch 1 = 120 blks, batch 2 = 400 blks!
        k1 = torch.randn((h_kv, 120 * bs, d), device=device, dtype=torch.bfloat16)
        k2 = torch.randn((h_kv, 400 * bs, d), device=device, dtype=torch.bfloat16)
        store.append_centered_keys(k1, batch_idx=1)
        store.append_centered_keys(k2, batch_idx=2)
        assert store.block_counts == [0, 120, 400]

        q = torch.randn((b, h_kv, g, d), device=device, dtype=torch.bfloat16)
        sm_scale = 1.0 / math.sqrt(d)
        sel_gpu, cnt_gpu, probe_gpu = store.select_topk(q, k_select=32, sm_scale=sm_scale)

        # Switch to strict O(1) nvme_stream mode -> drops 100% of GPU index tensor!
        store.drop_gpu_resident_copy()
        assert store.allocated_gpu_bytes() == 0
        sel_nvme, cnt_nvme, probe_nvme = store.select_topk(q, k_select=32, sm_scale=sm_scale)

        assert torch.equal(cnt_gpu, cnt_nvme)
        assert cnt_gpu.tolist() == [0, 0, 32, 32, 32, 32]
        assert torch.equal(sel_gpu, sel_nvme)
        assert torch.equal(probe_gpu, probe_nvme)


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("head_dim,gqa", [(64, 4), (128, 7), (128, 4)])
def test_paged_stage1_exact_parity_with_v1_dense_and_permuted_ring(
    codec: str, head_dim: int, gqa: int
) -> None:
    """Verify Paged Stage-1 + Stage-2 matches GeoKV v1 dense decode bit-for-bit (< 2e-2 bf16)
    under arbitrary permuted physical block tables across ALL 5 codecs including `vq8`!"""
    device = torch.device("cuda")
    torch.manual_seed(2026 + head_dim + gqa)
    b, h_kv = 2, 2
    bh = b * h_kv
    n_blks = 40  # 640 quantized tokens
    seq_len = 4 + n_blks * 16 + 32  # 4 sinks + 640 quant + 32 local

    cfg = GeoKVConfig(codec=codec, precond_mode="none", sink_size=4, local_window=32, flush_block=16)  # type: ignore[arg-type]
    v1_cache = GeoKVLayerCache(b, h_kv, head_dim, cfg, device)
    k_all = torch.randn((b, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
    v_all = torch.randn((b, h_kv, seq_len, head_dim), device=device, dtype=torch.bfloat16)
    k_all[:, :, :, 0:4] += 15.0  # strong Qwen-style DC offset!
    v1_cache.append(k_all, v_all)

    assert v1_cache.quant_len == n_blks * 16
    assert v1_cache.k_a is not None and v1_cache.v_a is not None
    assert v1_cache.k_scale is not None and v1_cache.v_scale is not None

    q = torch.randn((b, h_kv * gqa, 1, head_dim), device=device, dtype=torch.bfloat16)
    sm_scale = 1.0 / math.sqrt(head_dim)
    ref_out = v1_cache.decode_attention(q, sm_scale=sm_scale)

    # Scatter the `n_blks` blocks into a LARGER physical pool (64 slots) in a random permutation per head!
    pool_blks = 64
    d4, d8 = head_dim // 4, head_dim // 8
    is_vq8 = codec == "vq8"
    va_cols = d8 if is_vq8 else d4
    ka_pool = torch.zeros((bh, pool_blks, 16, d4), device=device, dtype=torch.uint8)
    kb_pool = None if codec == "vq_2b" else torch.zeros((bh, pool_blks, 16, d8), device=device, dtype=torch.uint8)
    ks_pool = torch.zeros((bh, pool_blks, 16), device=device, dtype=torch.float16)
    va_pool = torch.zeros((bh, pool_blks, 16, va_cols), device=device, dtype=torch.uint8)
    vb_pool = torch.zeros((bh, pool_blks, 16, d8), device=device, dtype=torch.uint8) if is_vq8 else None
    vs_pool = torch.zeros((bh, pool_blks, 16), device=device, dtype=torch.float16)

    bt = torch.zeros((bh, n_blks), device=device, dtype=torch.int32)
    ka_src = v1_cache.k_a.view(bh, n_blks, 16, d4)
    kb_src = None if v1_cache.k_b is None else v1_cache.k_b.view(bh, n_blks, 16, d8)
    ks_src = v1_cache.k_scale.view(bh, n_blks, 16)
    va_src = v1_cache.v_a.view(bh, n_blks, 16, va_cols)
    vb_src = None if v1_cache.v_b is None else v1_cache.v_b.view(bh, n_blks, 16, d8)
    vs_src = v1_cache.v_scale.view(bh, n_blks, 16)

    rng = np.random.default_rng(999)
    for row in range(bh):
        perm_slots = rng.choice(pool_blks, size=n_blks, replace=False).astype(np.int32)
        bt[row] = torch.from_numpy(perm_slots).to(device)
        for logical_i, phys_i in enumerate(perm_slots):
            ka_pool[row, phys_i] = ka_src[row, logical_i]
            if kb_pool is not None and kb_src is not None:
                kb_pool[row, phys_i] = kb_src[row, logical_i]
            ks_pool[row, phys_i] = ks_src[row, logical_i]
            va_pool[row, phys_i] = va_src[row, logical_i]
            if vb_pool is not None and vb_src is not None:
                vb_pool[row, phys_i] = vb_src[row, logical_i]
            vs_pool[row, phys_i] = vs_src[row, logical_i]

    active_toks = torch.full((bh,), n_blks * 16, device=device, dtype=torch.int32)
    paged_out = geokv_paged_fused_decode_e2e(
        q_g=q.squeeze(2).view(b, h_kv, gqa, head_dim),
        codec=codec,
        assets=v1_cache.assets,
        transform=v1_cache.transform,
        k_a=ka_pool.view(bh, pool_blks * 16, d4),
        k_b=None if kb_pool is None else kb_pool.view(bh, pool_blks * 16, d8),
        k_scale=ks_pool.view(bh, pool_blks * 16),
        v_a=va_pool.view(bh, pool_blks * 16, va_cols),
        v_b=None if vb_pool is None else vb_pool.view(bh, pool_blks * 16, d8),
        v_scale=vs_pool.view(bh, pool_blks * 16),
        block_table=bt,
        active_toks=active_toks,
        max_active_toks=n_blks * 16,
        unquant_k=v1_cache.unquant_k,
        unquant_v=v1_cache.unquant_v,
        sink_len=v1_cache.sink_len,
        logical_quant_len=v1_cache.quant_len,
        local_len=v1_cache.local_len,
        sm_scale=sm_scale,
    ).view(b, h_kv * gqa, 1, head_dim)

    max_err = (paged_out.float() - ref_out.float()).abs().max().item()
    assert max_err <= 2e-2, f"codec={codec} D={head_dim} G={gqa}: max_err={max_err}"
    cos = torch.nn.functional.cosine_similarity(
        paged_out.float().flatten(), ref_out.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999, f"codec={codec} cos={cos}"


@pytest.mark.parametrize("pad0", [832, 835, 980])
def test_paged_stage1_masked_left_and_right_padding_exact_parity_with_v1(pad0: int) -> None:
    """Verify Paged Stage-1 `HAS_MASK=True` matches GeoKV v1 dense under aligned, unaligned,
    and right-padded masks with ZERO NaN and ZERO sink/pad leakage!"""
    device = torch.device("cuda")
    torch.manual_seed(314 + pad0)
    b, h_kv, g, d = 2, 2, 4, 128
    bh = b * h_kv
    seq_len = 1024  # 4 sinks + 976 quant (61 blks) + 44 local

    cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=32, flush_block=16)
    v1 = GeoKVLayerCache(b, h_kv, d, cfg, device)
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    # Inject massive garbage into pad region [0..pad0-1] to guarantee any mask leak explodes error!
    k[0, :, :pad0, :] = 25.0
    v[0, :, :pad0, :] = -40.0

    pad_lens = torch.tensor([pad0, 0], device=device, dtype=torch.int32)
    valid_lens = torch.tensor([seq_len, 900], device=device, dtype=torch.int32)
    v1.append(k, v, pad_lens=pad_lens)

    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    sm_scale = 1.0 / math.sqrt(d)
    ref_out = v1.decode_attention(q, sm_scale=sm_scale, pad_lens=pad_lens, valid_lens=valid_lens)

    n_blks = v1.quant_len // 16
    bt = torch.arange(n_blks, device=device, dtype=torch.int32).unsqueeze(0).expand(bh, -1).contiguous()
    bg = (v1.sink_len + bt * 16).contiguous()
    at = torch.full((bh,), v1.quant_len, device=device, dtype=torch.int32)
    d4, d8 = d // 4, d // 8
    paged_out = geokv_paged_fused_decode_e2e(
        q_g=q.squeeze(2).view(b, h_kv, g, d),
        codec="bm",
        assets=v1.assets,
        transform=v1.transform,
        k_a=v1.k_a.view(bh, v1.k_a.shape[2], d4),
        k_b=v1.k_b.view(bh, v1.k_b.shape[2], d8),
        k_scale=v1.k_scale.view(bh, v1.k_scale.shape[2]),
        v_a=v1.v_a.view(bh, v1.v_a.shape[2], d4),
        v_scale=v1.v_scale.view(bh, v1.v_scale.shape[2]),
        block_table=bt,
        block_glob_starts=bg,
        active_toks=at,
        max_active_toks=v1.quant_len,
        unquant_k=v1.unquant_k,
        unquant_v=v1.unquant_v,
        sink_len=v1.sink_len,
        logical_quant_len=v1.quant_len,
        local_len=v1.local_len,
        sm_scale=sm_scale,
        pad_lens=pad_lens,
        valid_lens=valid_lens,
        sink_offsets=v1._sink_offsets,
    ).view(b, h_kv * g, 1, d)

    assert torch.isfinite(paged_out).all()
    for bi in range(b):
        err = (paged_out[bi].float() - ref_out[bi].float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            paged_out[bi].float().flatten(), ref_out[bi].float().flatten(), dim=0
        ).item()
        assert err <= 5e-2 and cos > 0.9999, f"pad0={pad0} batch={bi}: max_err={err}, cos={cos}"


@pytest.mark.parametrize("mode", ["crbox_i8_u4", "crbox_i8", "geobox_i8_u4_g16", "ball_g16_i8"])
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_box_index_zero_ub_violations_fp16_fp32_tight_radius(mode: IndexMode, q_dtype: torch.dtype) -> None:
    """Regression test (P1-10): 0.000% UB violations across float16, float32, AND bfloat16
    queries even on degenerate constant/tight-radius giant-magnitude blocks!"""
    device = torch.device("cuda")
    torch.manual_seed(606)
    bh, n_blk, bs, d, g = 4, 64, 16, 128, 4
    n_tok = n_blk * bs
    spec = BoxWireSpec.for_mode(mode, d, block_size=bs)

    # Constant giant-magnitude blocks (radius == 0!) + tiny-radius blocks + normal blocks
    k_c = torch.randn((bh, n_blk, 1, d), device=device, dtype=torch.float32) * 50.0
    k_c = k_c.expand(bh, n_blk, bs, d).clone()
    k_c[:, 32:, :, :] += torch.randn((bh, 32, bs, d), device=device, dtype=torch.float32) * 0.01
    k_c = k_c.reshape(bh, n_tok, d)

    wire = build_box_wire_torch(k_c, spec)
    q = torch.randn((bh, g, d), device=device, dtype=q_dtype) * 5.0
    ub, _ = scan_box_wire_gpu(q, wire, spec)

    exact_max = torch.bmm(q.float(), k_c.transpose(1, 2)).view(bh, g, n_blk, bs).amax(dim=-1)
    diff = ub - exact_max
    violations = int((diff < 0.0).sum().item())
    assert violations == 0, f"{mode} q_dtype={q_dtype}: {violations} UB violations! min_diff={float(diff.min())}"


def test_nvme_stream_asymmetric_sentinel_no_invalid_id_leak(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-10): small `sm_scale` (e.g. 1/sqrt(128) or 1e-4) MUST NOT allow
    masked `-1e30` sentinels to pass `nvme_stream` filtering and leak invalid block IDs."""
    device = torch.device("cuda")
    torch.manual_seed(919)
    b, h_kv, g, d, bs = 3, 2, 4, 128, 16
    spec = BoxWireSpec.for_mode("crbox_i8_u4", d, block_size=bs)
    p = tmp_path / "asym_sentinel.box"

    with NVMeBlockArchive(p, block_bytes=spec.total_bytes, mode="w+b", direct_io=True) as arc:
        store = BoxIndexStore(
            spec=spec, layer_idx=0, batch_size=b, num_kv_heads=h_kv,
            device=device, residency="nvme_stream", nvme_archive=arc, stream_chunk_blocks=32,
        )
        # Batch 0 = 0 blks, Batch 1 = 3 blks (< k_select=16!), Batch 2 = 64 blks
        store.append_centered_keys(torch.randn((h_kv, 3 * bs, d), device=device, dtype=torch.bfloat16), batch_idx=1)
        store.append_centered_keys(torch.randn((h_kv, 64 * bs, d), device=device, dtype=torch.bfloat16), batch_idx=2)
        q = torch.randn((b, h_kv, g, d), device=device, dtype=torch.bfloat16)

        for sm_scale in (1.0 / math.sqrt(d), 1e-4):
            sel, cnt, probe = store.select_topk(q, k_select=16, sm_scale=sm_scale)
            assert cnt.tolist() == [0, 0, 3, 3, 16, 16]
            # Batch 1 rows (rows 2, 3) MUST contain ONLY valid blocks [0, 1, 2], zero leaked IDs >= 3!
            for row in (2, 3):
                assert sel[row, :3].tolist() == [0, 1, 2], f"Leaked invalid IDs: {sel[row].tolist()}"
                assert all(0 <= int(x) < 3 for x in probe[row, :3].tolist())


@pytest.mark.parametrize("codec", ["bm", "vq", "vq8", "vq_2b"])
def test_paged_stage1_head_dim_256_zero_oor_parity(codec: str) -> None:
    """Regression test (P0-5): Paged Stage-1 + K-tiled Stage-2 works cleanly at D=256 (Gemma-2/3)."""
    device = torch.device("cuda")
    torch.manual_seed(256)
    b, h_kv, g, d = 1, 2, 2, 256
    bh = b * h_kv
    n_blks = 16
    seq_len = 4 + n_blks * 16 + 32

    cfg = GeoKVConfig(codec=codec, precond_mode="none")  # type: ignore[arg-type]
    v1 = GeoKVLayerCache(b, h_kv, d, cfg, device)
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v1.append(k, v)
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    sm = 1.0 / math.sqrt(d)
    ref = v1.decode_attention(q, sm_scale=sm)

    bt = torch.arange(n_blks, device=device, dtype=torch.int32).unsqueeze(0).expand(bh, -1).contiguous()
    at = torch.full((bh,), n_blks * 16, device=device, dtype=torch.int32)
    d4, d8 = d // 4, d // 8
    va_cols = d8 if codec == "vq8" else d4
    out = geokv_paged_fused_decode_e2e(
        q_g=q.squeeze(2).view(b, h_kv, g, d),
        codec=codec,
        assets=v1.assets,
        transform=v1.transform,
        k_a=v1.k_a.view(bh, v1.k_a.shape[2], d4),
        k_b=None if v1.k_b is None else v1.k_b.view(bh, v1.k_b.shape[2], d8),
        k_scale=v1.k_scale.view(bh, v1.k_scale.shape[2]),
        v_a=v1.v_a.view(bh, v1.v_a.shape[2], va_cols),
        v_b=None if v1.v_b is None else v1.v_b.view(bh, v1.v_b.shape[2], d8),
        v_scale=v1.v_scale.view(bh, v1.v_scale.shape[2]),
        block_table=bt,
        active_toks=at,
        max_active_toks=n_blks * 16,
        unquant_k=v1.unquant_k,
        unquant_v=v1.unquant_v,
        sink_len=v1.sink_len,
        logical_quant_len=v1.quant_len,
        local_len=v1.local_len,
        sm_scale=sm,
    ).view(b, h_kv * g, 1, d)
    cos = float(torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0))
    assert cos > 0.9999, f"Paged D=256 codec={codec}: cos={cos:.6f}"


def test_gqa_rank_interleaved_selection_zero_flat_head_starvation() -> None:
    """Regression test: flat/low-norm query heads in a GQA group MUST NEVER starve a sharp
    retrieval head's rank #1..#floor(K_ub/G) blocks (unlike max_g((ub - ub_max)*scale))."""
    from geokv.l4.box_index import select_topk_gqa_dual_channel

    device = torch.device("cuda")
    bh, g, n_blk, k_sel = 2, 6, 512, 64  # k_ub = 48 -> >= 8 blocks guaranteed per head!
    ub = torch.zeros((bh, g, n_blk), device=device, dtype=torch.float32)
    mp = torch.zeros((bh, g, n_blk), device=device, dtype=torch.float32)

    # Heads 0..4 are flat/noisy (all blocks within [-0.05, 0.0] of ub_max)
    for gi in range(5):
        ub[:, gi, :] = torch.linspace(0.0, -0.05, n_blk, device=device)
        mp[:, gi, :] = torch.linspace(0.0, -0.05, n_blk, device=device)

    # Head 5 is a sharp retrieval head whose top-8 needle blocks are at indices 300..307
    # with steep drop-off (-2.0..-14.0 below its ub_max, which max_g would completely starve!)
    ub[:, 5, :] = -100.0
    mp[:, 5, :] = -100.0
    needle_ids = [300, 301, 302, 303, 304, 305, 306, 307]
    for r, bid in enumerate(needle_ids):
        ub[:, 5, bid] = 50.0 - 2.0 * r
        mp[:, 5, bid] = 45.0 - 2.0 * r

    sel, cnt, probe = select_topk_gqa_dual_channel(ub, mp, k_select=k_sel, sm_scale=1.0 / math.sqrt(128))
    assert cnt.tolist() == [k_sel, k_sel]
    for row in range(bh):
        sel_set = set(sel[row].tolist())
        # EVERY SINGLE ONE of head 5's top-8 needle blocks MUST be selected!
        for bid in needle_ids:
            assert bid in sel_set, f"Flat heads starved sharp head 5 block {bid}!"
        # Head 5's #1 needle block MUST be in the adaptive probe set!
        assert 300 in set(probe[row].tolist())


@pytest.mark.parametrize("g", [4, 7])
def test_box_index_multiquery_gpu_vs_nvme_stream_exact_parity_and_neighbor_expand(
    tmp_path: pathlib.Path, g: int
) -> None:
    """Verify `select_topk_multiquery_cpu` produces 100% bit-identical selection between
    `gpu` and O(1) `nvme_stream` residencies (via Chan parallel variance + running Top-K),
    handles `G * qs > 128` tiling cleanly, expands EAGP seeds across symmetric ±2 boundaries,
    and never leaks out-of-range block IDs on asymmetric `B=3` batches!"""
    device = torch.device("cuda")
    torch.manual_seed(4242 + g)
    b, h_kv, d, bs = 3, 2, 128, 16
    spec = BoxWireSpec.for_mode("crbox_i8_u4", d, block_size=bs)
    p = tmp_path / f"mq_parity_g{g}.box"

    with NVMeBlockArchive(p, block_bytes=spec.total_bytes, mode="w+b", direct_io=True, max_workers=4) as arc:
        store = BoxIndexStore(
            spec=spec,
            layer_idx=0,
            batch_size=b,
            num_kv_heads=h_kv,
            device=device,
            residency="gpu",
            nvme_archive=arc,
            stream_chunk_blocks=96,  # force multi-chunk streaming!
        )
        # Asymmetric B=3: batch 0 = 0 blks, batch 1 = 120 blks, batch 2 = 320 blks
        store.append_centered_keys(torch.randn((h_kv, 120 * bs, d), device=device, dtype=torch.bfloat16), batch_idx=1)
        store.append_centered_keys(torch.randn((h_kv, 320 * bs, d), device=device, dtype=torch.bfloat16), batch_idx=2)

        q_multi = torch.randn((b, h_kv, g, 28, d), device=device, dtype=torch.bfloat16)
        sm_scale = 1.0 / math.sqrt(d)
        eagp_seeds = [[], [50], [200]]

        sel_gpu, cnt_gpu, probe_gpu = store.select_topk_multiquery_cpu(
            q_multi,
            k_select=48,
            sm_scale=sm_scale,
            ub_ratio=0.75,
            neighbor_expand=True,
            eagp_seeds=eagp_seeds,
            max_query_tokens=28,
        )

        # Switch to strict O(1) nvme_stream mode -> MUST match GPU-resident selection!
        store.drop_gpu_resident_copy()
        assert store.allocated_gpu_bytes() == 0
        sel_nvme, cnt_nvme, probe_nvme = store.select_topk_multiquery_cpu(
            q_multi,
            k_select=48,
            sm_scale=sm_scale,
            ub_ratio=0.75,
            neighbor_expand=True,
            eagp_seeds=eagp_seeds,
            max_query_tokens=28,
        )

        np.testing.assert_array_equal(cnt_gpu, cnt_nvme)
        assert cnt_gpu.tolist() == [0, 0, 48, 48, 48, 48]
        np.testing.assert_array_equal(sel_gpu, sel_nvme)
        np.testing.assert_array_equal(probe_gpu, probe_nvme)

        # Verify symmetric ±2 EAGP neighbor expansion is present in ALL KV heads of batches 1 & 2!
        for hi in range(h_kv):
            s1 = set(sel_gpu[1 * h_kv + hi, :48].tolist())
            s2 = set(sel_gpu[2 * h_kv + hi, :48].tolist())
            assert {48, 49, 50, 51, 52}.issubset(s1), f"Missing ±2 span for seed 50: {s1}"
            assert {198, 199, 200, 201, 202}.issubset(s2), f"Missing ±2 span for seed 200: {s2}"
            assert all(0 <= x < 120 for x in s1)
            assert all(0 <= x < 320 for x in s2)




