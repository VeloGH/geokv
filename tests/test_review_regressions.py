"""Regression tests covering all correctness, lifecycle, causality, and archive-integrity
findings from the external engineering review (CPU + CUDA).
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import List, Tuple

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("psutil")

from geokv.cache import GeoKVLayerCache, parse_attention_mask_bounds
from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched
from geokv.l4.config import GeoKVL4Config
from geokv.l4.hf_cache_l4 import GeoKVL4HFCache, geokv_l4_patched
from geokv.quantize import fit_layer_transform_torch

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _read_all_archived_blocks(
    cache: GeoKVL4HFCache, layer_idx: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Read every archived cold block from both `.gblk` and `.box` in block-ID order."""
    lc = cache.layer_caches[layer_idx]
    assert lc.tier == 2
    g_arc, b_arc = cache._ensure_archives()
    g_arc.flush()
    b_arc.flush()
    n_cold = lc.cold_blocks[0]
    h_kv = lc.num_kv_heads
    if n_cold == 0:
        return (
            np.empty((h_kv, 0, lc.wire_spec.total_bytes), dtype=np.uint8),
            np.empty((h_kv, 0, lc.box_spec.total_bytes), dtype=np.uint8),
        )
    bids = list(range(n_cold))
    g_out = np.zeros((h_kv, n_cold, lc.wire_spec.total_bytes), dtype=np.uint8)
    b_out = np.zeros((h_kv, n_cold, lc.box_spec.total_bytes), dtype=np.uint8)
    reqs = [(0, hi, bids) for hi in range(h_kv)]
    g_arc.read_blocks_multihead(layer_idx, reqs, g_out)
    b_arc.read_blocks_multihead(layer_idx, reqs, b_out)
    return g_out, b_out


def _extract_ordered_hot_ring(lc) -> Tuple[np.ndarray, np.ndarray]:
    """Extract live hot-ring packed blocks and box bytes in exact chronological order."""
    from geokv.l4.wire import pack_geokv_blocks_to_wire

    hb = lc.hot_blocks
    rc = lc.ring_count[0]
    rh = lc.ring_head[0]
    h_kv = lc.num_kv_heads
    bs = lc.l4_config.block_size
    d4, d8 = lc.head_dim // 4, lc.head_dim // 8
    va_cols = d8 if lc.config.codec == "vq8" else d4
    if rc == 0:
        return (
            np.empty((h_kv, 0, lc.wire_spec.total_bytes), dtype=np.uint8),
            np.empty((h_kv, 0, lc.box_spec.total_bytes), dtype=np.uint8),
        )
    slots = torch.tensor([(rh + j) % hb for j in range(rc)], device=lc.device, dtype=torch.long)
    toks = rc * bs
    ka = lc.pool_ka[:h_kv].index_select(1, slots).reshape(h_kv, toks, d4)
    kb = None if lc.pool_kb is None else lc.pool_kb[:h_kv].index_select(1, slots).reshape(h_kv, toks, d8)
    ks = lc.pool_ks[:h_kv].index_select(1, slots).reshape(h_kv, toks)
    va = lc.pool_va[:h_kv].index_select(1, slots).reshape(h_kv, toks, va_cols)
    vb = None if lc.pool_vb is None else lc.pool_vb[:h_kv].index_select(1, slots).reshape(h_kv, toks, d8)
    vs = lc.pool_vs[:h_kv].index_select(1, slots).reshape(h_kv, toks)
    g_hot = pack_geokv_blocks_to_wire(lc.wire_spec, ka, kb, ks, va, vb, vs).cpu().numpy()
    b_hot = lc.hot_box_ring[:h_kv].index_select(1, slots).cpu().numpy()
    return g_hot, b_hot


# ---------------------------------------------------------------------------
# 1. P0 — Tier-2 Ring Spill Byte-for-Byte Archive Integrity (CPU + CUDA)
# ---------------------------------------------------------------------------


# (name, pre_fill_blocks, wrap_blocks, large_append_blocks) with hot_blocks=32 (512 tokens)
SPILL_SHAPES = [
    ("partial_ring_bug_22_plus_38", 22, 0, 38),      # exact 400+600 repro: n_cur=22 < n_spill=28 <= hb=32
    ("partial_ring_small_spill", 22, 0, 15),         # n_spill=5 <= n_cur=22
    ("partial_ring_exact_hb_incoming", 10, 0, 32),   # n_spill=10 == n_cur=10, n_new == hb
    ("partial_ring_huge_incoming", 5, 0, 70),        # n_spill=43 > hb=32
    ("full_ring_small_spill", 32, 0, 10),            # n_cur=32, n_spill=10
    ("full_ring_large_incoming", 32, 0, 50),         # n_cur=32, n_spill=50 > hb=32
    ("empty_ring_large_incoming", 0, 0, 45),         # n_cur=0, n_spill=13 > n_cur=0
    ("wrapped_ring_large_incoming", 32, 12, 36),     # non-zero ring_head=12, n_new=36 > hb=32
]


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("shape_name,pre_blks,wrap_blks,big_blks", SPILL_SHAPES)
def test_tier2_ring_spill_archive_byte_identical_to_incremental(
    tmp_path: pathlib.Path,
    device_name: str,
    codec: str,
    shape_name: str,
    pre_blks: int,
    wrap_blks: int,
    big_blks: int,
) -> None:
    """Hold prefix transform fixed and compare `.gblk` + `.box` archive bytes AND surviving
    hot-ring bytes between one large append vs incremental 16-token appends across all 5 codecs,
    8 occupancy/spill shapes, and both CPU and CUDA."""
    device = torch.device(device_name)
    torch.manual_seed(4200 + pre_blks * 13 + big_blks)
    b, h_kv, d = 1, 2, 64
    bs = 16
    sink_size = 4
    local_window = 32
    hb = 32  # hot_quant_tokens = 512

    total_blks = pre_blks + wrap_blks + big_blks
    total_tokens = sink_size + total_blks * bs + local_window
    k_all = (torch.randn((b, h_kv, total_tokens, d), device=device) * 1.3 + 0.7).to(torch.bfloat16)
    v_all = (torch.randn((b, h_kv, total_tokens, d), device=device) * 1.1 - 0.4).to(torch.bfloat16)

    cfg = GeoKVConfig(
        codec=codec,  # type: ignore[arg-type]
        precond_mode="none",
        sink_size=sink_size,
        local_window=local_window,
        flush_block=bs,
    )
    l4_cfg_big = GeoKVL4Config(
        geokv=cfg,
        hot_quant_tokens=hb * bs,
        cold_pool_tokens=256,
        direct_io=False,
        storage_dir=str(tmp_path / f"big_{device_name}_{codec}_{shape_name}"),
    )
    l4_cfg_inc = GeoKVL4Config(
        geokv=cfg,
        hot_quant_tokens=hb * bs,
        cold_pool_tokens=256,
        direct_io=False,
        storage_dir=str(tmp_path / f"inc_{device_name}_{codec}_{shape_name}"),
    )

    with (
        GeoKVL4HFCache(l4_cfg_big, num_layers=1, device=device) as c_big,
        GeoKVL4HFCache(l4_cfg_inc, num_layers=1, device=device) as c_inc,
    ):
        lc_big = c_big.get_or_create_layer(0, b, h_kv, d, device)
        lc_inc = c_inc.get_or_create_layer(0, b, h_kv, d, device)

        # Hold transform fixed on the full non-sink prefix for both caches and enter Tier 2
        fixed_tf, _, _ = fit_layer_transform_torch(
            k_all[:, :, sink_size : sink_size + 64, :],
            v_all[:, :, sink_size : sink_size + 64, :],
            cfg,
            lc_big.assets,
            total_tokens,
        )
        lc_big._v1.transform = fixed_tf  # type: ignore[union-attr]
        lc_inc._v1.transform = fixed_tf  # type: ignore[union-attr]
        lc_big.promote_to_tier2()
        lc_inc.promote_to_tier2()

        # Feed initial sinks + pre_blks + wrap_blks identically to both caches
        init_end = sink_size + (pre_blks + wrap_blks) * bs + local_window
        # Advance in 16-token blocks for wrap_blks so wrapped ring_head is genuinely exercised
        if pre_blks > 0:
            p0 = sink_size + pre_blks * bs + local_window
            lc_big.append(k_all[:, :, :p0, :], v_all[:, :, :p0, :])
            lc_inc.append(k_all[:, :, :p0, :], v_all[:, :, :p0, :])
            cur = p0
        else:
            p0 = sink_size + local_window
            lc_big.append(k_all[:, :, :p0, :], v_all[:, :, :p0, :])
            lc_inc.append(k_all[:, :, :p0, :], v_all[:, :, :p0, :])
            cur = p0

        for _ in range(wrap_blks):
            lc_big.append(k_all[:, :, cur : cur + bs, :], v_all[:, :, cur : cur + bs, :])
            lc_inc.append(k_all[:, :, cur : cur + bs, :], v_all[:, :, cur : cur + bs, :])
            cur += bs
        assert cur == init_end

        # Big cache: append remaining `big_blks * bs` tokens in ONE shot
        lc_big.append(k_all[:, :, cur:, :], v_all[:, :, cur:, :])

        # Incremental cache: append remaining `big_blks * bs` tokens 16 tokens at a time
        for pos in range(cur, total_tokens, bs):
            lc_inc.append(k_all[:, :, pos : pos + bs, :], v_all[:, :, pos : pos + bs, :])

        lc_big.assert_disjoint_invariants()
        lc_inc.assert_disjoint_invariants()
        assert lc_big.cold_blocks == lc_inc.cold_blocks
        assert lc_big.ring_count == lc_inc.ring_count

        g_big, box_big = _read_all_archived_blocks(c_big, 0)
        g_inc, box_inc = _read_all_archived_blocks(c_inc, 0)
        gh_big, bh_big = _extract_ordered_hot_ring(lc_big)
        gh_inc, bh_inc = _extract_ordered_hot_ring(lc_inc)

        # `.box` (coordinate-aligned min/max, no GEMM) MUST be 100% bit-identical on BOTH CPU and CUDA!
        assert np.array_equal(box_big, box_inc), (
            f".box mismatch on {device_name}/{codec}/{shape_name}: "
            f"{int((box_big != box_inc).sum())} differing bytes"
        )
        assert np.array_equal(bh_big, bh_inc), f"Hot-ring box mismatch on {device_name}/{codec}/{shape_name}"

        if device_name == "cpu":
            # On CPU, FP32 matmul is batch-size-invariant -> 100% bit-for-bit identical `.gblk` & hot ring!
            assert np.array_equal(g_big, g_inc), (
                f".gblk mismatch on cpu/{codec}/{shape_name}: "
                f"{int((g_big != g_inc).sum())} differing bytes"
            )
            assert np.array_equal(gh_big, gh_inc), f"Hot-ring packed mismatch on cpu/{codec}/{shape_name}"
        else:
            # On CUDA, cuBLAS can choose different FP32 GEMM tiles for M=big*16 vs M=16 (~5e-7 ULP),
            # which can occasionally flip 1 FP16 scale rounding bit. Verify BOTH:
            # (a) 100% bit-identical `.gblk` + hot-ring placement against direct single-shot wire encoding
            #     of the exact same `big_blks` chunk (0 dropped/zeroed/shifted bytes anywhere!), AND
            # (b) every single archived & hot block matches the 16-token incremental archive at >=98% bytes
            #     (a missing, zeroed, or shifted block drops to ~0-5% byte match!).
            from geokv.l4.wire import pack_geokv_blocks_to_wire
            from geokv.quantize import encode_k_torch, encode_v_torch

            full_big = np.concatenate([g_big, gh_big], axis=1)  # [H_kv, total_blks, wire_bytes]
            full_inc = np.concatenate([g_inc, gh_inc], axis=1)
            assert full_big.shape == full_inc.shape == (h_kv, total_blks, lc_big.wire_spec.total_bytes)

            # Every block from the shared initial prefix MUST be 100% bit-identical!
            n_init_blks = pre_blks + wrap_blks
            if n_init_blks > 0:
                assert np.array_equal(full_big[:, :n_init_blks], full_inc[:, :n_init_blks]), (
                    f"Init-prefix .gblk mismatch on cuda/{codec}/{shape_name}"
                )

            # Direct encode of the big chunk (exact same M = big_blks*bs) must match tail blocks bit-for-bit!
            k_big_flush = k_all[:, :, sink_size + n_init_blks * bs : sink_size + total_blks * bs, :]
            v_big_flush = v_all[:, :, sink_size + n_init_blks * bs : sink_size + total_blks * bs, :]
            kc = k_big_flush.reshape(h_kv, big_blks * bs, d).float() - fixed_tf.mu_k.reshape(h_kv, 1, d).float()
            vc = v_big_flush.reshape(h_kv, big_blks * bs, d).float() - fixed_tf.mu_v.reshape(h_kv, 1, d).float()
            r_t = lc_big.assets.get_r_canonical_f32().t().contiguous()
            ka_e, kb_e, ks_e = encode_k_torch(
                torch.matmul(kc, r_t), codec, cfg.k_scale_mode, lc_big.assets, chunk_tokens=big_blks * bs  # type: ignore[arg-type]
            )
            va_e, vb_e, vs_e = encode_v_torch(
                torch.matmul(vc, r_t), codec, cfg.v_scale_mode, lc_big.assets, chunk_tokens=big_blks * bs  # type: ignore[arg-type]
            )
            exp_tail = pack_geokv_blocks_to_wire(lc_big.wire_spec, ka_e, kb_e, ks_e, va_e, vb_e, vs_e).cpu().numpy()
            assert np.array_equal(full_big[:, n_init_blks:], exp_tail), (
                f"CUDA big-append stream corrupted/misordered for {codec}/{shape_name}"
            )

            # Per-block cross-check against 16-token incremental archive (no zero/shifted blocks!)
            for hi in range(h_kv):
                for bi_blk in range(total_blks):
                    assert full_big[hi, bi_blk].any(), f"All-zero block at head={hi}, blk={bi_blk}"
                    match_frac = float((full_big[hi, bi_blk] == full_inc[hi, bi_blk]).mean())
                    assert match_frac >= 0.98, (
                        f"Per-block mismatch vs incremental on cuda/{codec}/{shape_name} "
                        f"head={hi} blk={bi_blk}: match_frac={match_frac:.4f}"
                    )


@pytest.mark.parametrize("device_name", DEVICES)
def test_tier2_ring_spill_qwen2_400_plus_600_no_zero_archived_blocks(
    tmp_path: pathlib.Path,
    device_name: str,
) -> None:
    """2-layer Qwen2 `400 + 600` chunked-prefill ring-spill regression:
    with `hot_quant_tokens=512`, chunk 1 (400 tokens -> 22 live blocks) + chunk 2 (600 tokens ->
    38 new blocks, 28 evictions) MUST archive all 28 blocks cleanly with zero empty/all-zero blocks
    in either layer (previously blocks 22..27 were all zero in both layers)."""
    transformers = pytest.importorskip("transformers")
    device = torch.device(device_name)

    torch.manual_seed(777)
    qcfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = transformers.Qwen2ForCausalLM(qcfg).to(device=device, dtype=torch.bfloat16).eval()
    inp = torch.randint(1, 250, (1, 1000), device=device, dtype=torch.long)

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=32, flush_block=16),
        hot_quant_tokens=512,
        cold_pool_tokens=256,
        direct_io=False,
        storage_dir=str(tmp_path / f"qwen2_400_600_{device_name}"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=2, device=device) as cache:
        with geokv_l4_patched(model), torch.no_grad():
            o1 = model(inp[:, :400], past_key_values=cache, use_cache=True)
            assert cache.layer_caches[0].tier == 1
            o2 = model(inp[:, 400:], past_key_values=cache, use_cache=True)
        assert torch.isfinite(o1.logits).all() and torch.isfinite(o2.logits).all()
        assert cache.get_seq_length(0) == 1000
        cache.assert_all_disjoint_invariants()
        for li in range(2):
            lc = cache.layer_caches[li]
            assert lc.tier == 2
            assert lc.cold_blocks[0] == 28  # 22 + 38 - 32 = 28 archived cold blocks
            g_arc, b_arc = _read_all_archived_blocks(cache, li)
            for hi in range(lc.num_kv_heads):
                for bid in range(28):
                    assert g_arc[hi, bid].any(), f"Layer {li} head {hi} archived .gblk block {bid} is all zeros!"
                    assert b_arc[hi, bid].any(), f"Layer {li} head {hi} archived .box block {bid} is all zeros!"


# ---------------------------------------------------------------------------
# 2. P0 — Preallocation (`max_quant_capacity > 0`) Regression (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICES)
def test_layer_cache_prealloc_max_quant_capacity(device_name: str) -> None:
    """`GeoKVLayerCache(..., max_quant_capacity=64)` must not raise AttributeError for `_buf_version`."""
    device = torch.device(device_name)
    cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16)
    lc = GeoKVLayerCache(
        batch_size=2,
        num_kv_heads=2,
        head_dim=64,
        config=cfg,
        device=device,
        max_quant_capacity=64,
    )
    assert lc.quant_cap == 64
    assert lc._buf_version == 1
    assert lc._fast_plan is None

    k = torch.randn((2, 2, 48, 64), device=device, dtype=torch.bfloat16)
    v = torch.randn((2, 2, 48, 64), device=device, dtype=torch.bfloat16)
    lc.append(k, v)
    assert lc.total_len == 48
    assert lc.quant_len == 16
    assert lc.quant_cap == 64  # reused preallocated capacity without realloc
    k_rec, v_rec = lc.dequantize_all_bf16()
    assert k_rec.shape == (2, 2, 48, 64) and v_rec.shape == (2, 2, 48, 64)
    if device.type == "cuda":
        q = torch.randn((2, 4, 1, 64), device=device, dtype=torch.bfloat16)
        out = lc.decode_attention(q)
        assert out.shape == (2, 4, 1, 64) and torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 3. P0 — Contiguous Attention-Mask Bounds Validation
# ---------------------------------------------------------------------------


def test_parse_attention_mask_bounds_contiguous_and_rejects_interior_gaps() -> None:
    # Valid contiguous patterns
    assert parse_attention_mask_bounds(torch.ones((2, 6), dtype=torch.long), 6) == (None, None)

    m_valid = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],  # left-padded
            [1, 1, 1, 0, 0, 0],  # right-padded
            [0, 1, 1, 1, 0, 0],  # both-padded contiguous span [1, 4)
            [0, 0, 0, 0, 0, 0],  # all-masked row
        ],
        dtype=torch.long,
    )
    pad_l, val_l = parse_attention_mask_bounds(m_valid, 6)
    assert pad_l is not None and val_l is not None
    assert pad_l.tolist() == [2, 0, 1, 0]
    assert val_l.tolist() == [6, 3, 4, 0]

    # 4D valid additive mask
    m4_ok = torch.zeros((2, 1, 3, 5), dtype=torch.float32)
    m4_ok[0, :, :, :2] = float("-inf")
    p4, v4 = parse_attention_mask_bounds(m4_ok, 5)
    assert p4 is not None and v4 is not None
    assert p4.tolist() == [2, 0] and v4.tolist() == [5, 5]

    # Invalid non-contiguous interior-zero masks MUST raise ValueError!
    with pytest.raises(ValueError, match="Non-contiguous"):
        parse_attention_mask_bounds(torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.long), 5)

    with pytest.raises(ValueError, match="Non-contiguous"):
        parse_attention_mask_bounds(torch.tensor([[True, False, True]], dtype=torch.bool), 3)

    with pytest.raises(ValueError, match="Non-contiguous"):
        parse_attention_mask_bounds(
            torch.tensor([[0, 1, 1, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.long), 5
        )

    m4_bad = torch.tensor([[[[0.0, 0.0, float("-inf"), float("-inf"), 0.0]]]], dtype=torch.float32)
    with pytest.raises(ValueError, match="Non-contiguous"):
        parse_attention_mask_bounds(m4_bad, 5)

    m4_bad_bool = torch.tensor([[[[True, True, False, False, True]]]], dtype=torch.bool)
    with pytest.raises(ValueError, match="Non-contiguous"):
        parse_attention_mask_bounds(m4_bad_bool, 5)

    # Per-head varying 4D mask MUST raise ValueError
    m4_heads = torch.ones((1, 2, 1, 4), dtype=torch.bool)
    m4_heads[0, 1, 0, 0] = False
    with pytest.raises(ValueError, match="Per-head varying"):
        parse_attention_mask_bounds(m4_heads, 4)

    with pytest.raises(ValueError, match="Unsupported attention_mask ndim"):
        parse_attention_mask_bounds(torch.ones((1, 2, 4)), 4)


# ---------------------------------------------------------------------------
# 4. P0 — Unified Reorder & Cache Lifecycle (GeoKVHFCache & GeoKVL4HFCache)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("cache_kind", ["v1", "l4_tier1"])
@pytest.mark.parametrize("precond_mode", ["none", "diag_kv", "geom_kv"])
def test_cache_reorder_swaps_means_and_handles_duplicates_shrink_repeat_reset(
    tmp_path: pathlib.Path,
    device_name: str,
    cache_kind: str,
    precond_mode: str,
) -> None:
    """Verify swapping rows with distinct means, duplicate indices, shrinking batches,
    `batch_select_indices`, `batch_repeat_interleave`, `reset()`, and `crop()` across both
    `GeoKVHFCache` and Tier-1 `GeoKVL4HFCache`."""
    device = torch.device(device_name)
    torch.manual_seed(909)
    b, h_kv, t, d = 2, 2, 96, 64

    # Construct rows with hugely distinct per-row means (+20 vs -15) & scales
    k = torch.randn((b, h_kv, t, d), device=device, dtype=torch.float32)
    v = torch.randn((b, h_kv, t, d), device=device, dtype=torch.float32)
    k[0] = k[0] * 1.5 + 20.0
    k[1] = k[1] * 0.5 - 15.0
    v[0] = v[0] * 1.2 - 12.0
    v[1] = v[1] * 0.6 + 18.0
    k = k.to(torch.bfloat16)
    v = v.to(torch.bfloat16)

    cfg = GeoKVConfig(
        codec="bm",
        precond_mode=precond_mode,  # type: ignore[arg-type]
        auto_precond_min_len=0,
        sink_size=4,
        local_window=16,
        flush_block=16,
    )

    def _make_cache(tag: str):
        if cache_kind == "v1":
            return GeoKVHFCache(cfg, num_layers=1)
        return GeoKVL4HFCache(
            GeoKVL4Config(
                geokv=cfg,
                hot_quant_tokens=512,
                cold_pool_tokens=128,
                direct_io=False,
                storage_dir=str(tmp_path / f"{tag}_{device_name}_{precond_mode}"),
            ),
            num_layers=1,
            device=device,
        )

    def _get_v1(c):
        return c.layer_caches[0] if cache_kind == "v1" else c.layer_caches[0]._v1

    cache = _make_cache("main")
    try:
        # Left-pad batch row 0 by 12 tokens so _sink_offsets & _pad_lens are also exercised!
        cache._step_pad_lens = torch.tensor([12, 0], device=device, dtype=torch.int32)
        cache.update(k, v, layer_idx=0)
        cache._step_pad_lens = None

        v1 = _get_v1(cache)
        assert v1.quant_len > 0
        k_orig, v_orig = v1.dequantize_all_bf16()
        orig_sink_off = v1._sink_offsets.clone()
        orig_pad_len = v1._pad_lens.clone()

        # 1. Swap rows [1, 0] -> zero reconstruction error against swapped originals!
        cache.reorder_cache(torch.tensor([1, 0], dtype=torch.long))
        k_swapped, v_swapped = v1.dequantize_all_bf16()
        assert torch.equal(k_swapped[0], k_orig[1]), "Row 0 K did not move with its transform!"
        assert torch.equal(k_swapped[1], k_orig[0]), "Row 1 K did not move with its transform!"
        assert torch.equal(v_swapped[0], v_orig[1]), "Row 0 V did not move with its transform!"
        assert torch.equal(v_swapped[1], v_orig[0]), "Row 1 V did not move with its transform!"
        assert torch.equal(v1._sink_offsets, orig_sink_off[[1, 0]])
        assert torch.equal(v1._pad_lens, orig_pad_len[[1, 0]])

        # 2. Duplicate indices [0, 0, 1] -> expands batch_size from 2 to 3 cleanly!
        cache.batch_select_indices(torch.tensor([0, 0, 1], dtype=torch.long))
        assert cache.batch_size == 3
        k_dup, v_dup = v1.dequantize_all_bf16()
        assert torch.equal(k_dup[0], k_orig[1])
        assert torch.equal(k_dup[1], k_orig[1])
        assert torch.equal(k_dup[2], k_orig[0])
        assert torch.equal(v_dup[2], v_orig[0])

        # Verify appending a new decode token works with the updated batch_size=3!
        k_next3 = torch.randn((3, h_kv, 1, d), device=device, dtype=torch.bfloat16)
        v_next3 = torch.randn((3, h_kv, 1, d), device=device, dtype=torch.bfloat16)
        cache.update(k_next3, v_next3, layer_idx=0)
        assert cache.get_seq_length(0) == t + 1
        if device.type == "cuda":
            q3 = torch.randn((3, h_kv * 2, 1, d), device=device, dtype=torch.bfloat16)
            out3 = cache.layer_caches[0].decode_attention(q3)
            assert out3.shape == (3, h_kv * 2, 1, d) and torch.isfinite(out3).all()

        # 3. Shrink batch from 3 -> 1 via batch_select_indices([2]) (original row 0)
        cache.batch_select_indices(torch.tensor([2], dtype=torch.long))
        assert cache.batch_size == 1
        k_shrunk, _ = v1.dequantize_all_bf16()
        assert torch.equal(k_shrunk[0, :, :t, :], k_orig[0])

        # 4. batch_repeat_interleave(2) -> expands 1 -> 2 cleanly
        cache.batch_repeat_interleave(2)
        assert cache.batch_size == 2
        k_rep, _ = v1.dequantize_all_bf16()
        assert torch.equal(k_rep[0], k_rep[1])
        assert torch.equal(k_rep[0, :, :t, :], k_orig[0])

        # 5. crop() explicitly raises NotImplementedError (never silent no-op!)
        with pytest.raises(NotImplementedError):
            cache.crop(16)

        # 6. reset() leaves cache identical to a freshly constructed instance!
        cache.reset()
        assert cache.get_seq_length(0) == 0
        assert not cache.is_initialized
        assert not cache.has_previous_state
        assert cache.batch_size == -1
        assert cache._seen_tokens == 0

        fresh = _make_cache("fresh")
        try:
            k_f = torch.randn((1, h_kv, 80, d), device=device, dtype=torch.bfloat16)
            v_f = torch.randn((1, h_kv, 80, d), device=device, dtype=torch.bfloat16)
            cache.update(k_f, v_f, layer_idx=0)
            fresh.update(k_f, v_f, layer_idx=0)
            kr1, vr1 = _get_v1(cache).dequantize_all_bf16()
            kr2, vr2 = _get_v1(fresh).dequantize_all_bf16()
            assert torch.equal(kr1, kr2) and torch.equal(vr1, vr2)
        finally:
            if hasattr(fresh, "close"):
                fresh.close()
    finally:
        if hasattr(cache, "close"):
            cache.close()


@pytest.mark.parametrize("read_only", [True, False])
def test_l4_tier2_lifecycle_rejects_batch_ops_and_repeated_reset_preserves_snapshot(
    tmp_path: pathlib.Path,
    read_only: bool,
) -> None:
    """P0 #1 regression: in Tier-2 mode, reorder/select/repeat/crop MUST raise NotImplementedError,
    and 3 consecutive `reset() -> update()` cycles forcing spills MUST leave all 4 source snapshot
    files byte-for-byte identical for BOTH `read_only=True` and `read_only=False` loads, while
    keeping `read_only=True` save protection active, reloading original cold blocks cleanly, and
    allowing saving the post-reset cache to a new directory."""
    device = torch.device("cpu")
    torch.manual_seed(515)
    b, h_kv, d = 2, 2, 64
    sess_dir = tmp_path / f"snap_ro_{read_only}"
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16),
        hot_quant_tokens=64,
        cold_pool_tokens=64,
        direct_io=False,
        storage_dir=str(sess_dir),
    )
    k = torch.randn((b, h_kv, 200, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, 200, d), device=device, dtype=torch.bfloat16)
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        c.update(k, v, layer_idx=0)
        assert c.layer_caches[0].tier == 2
        assert c.layer_caches[0].cold_blocks[0] > 0
        with pytest.raises(NotImplementedError):
            c.reorder_cache(torch.tensor([1, 0]))
        with pytest.raises(NotImplementedError):
            c.batch_select_indices(torch.tensor([0]))
        with pytest.raises(NotImplementedError):
            c.batch_repeat_interleave(2)
        with pytest.raises(NotImplementedError):
            c.crop(32)
        c.save_session(sess_dir)
        orig_gblk, orig_box = _read_all_archived_blocks(c, 0)

    snap_files = ["manifest.json", "hot_state.safetensors", "blocks.gblk", "index.box"]
    hashes_before = {fn: hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() for fn in snap_files}

    resumed, _ = GeoKVL4HFCache.load_session(sess_dir, device="cpu", direct_io=False, read_only=read_only)
    new_save_dir = tmp_path / f"new_saved_ro_{read_only}"
    try:
        assert resumed.get_seq_length(0) == 200
        assert resumed.l4_config.storage_dir is None
        for cyc in range(3):
            resumed.reset()
            assert resumed.get_seq_length(0) == 0
            assert not resumed.is_initialized
            assert resumed.batch_size == -1
            assert resumed._storage_dir is None
            k_alt = torch.randn((b, h_kv, 240, d), device=device, dtype=torch.bfloat16) * (cyc + 2.0)
            v_alt = torch.randn((b, h_kv, 240, d), device=device, dtype=torch.bfloat16) * (cyc + 2.0)
            resumed.update(k_alt, v_alt, layer_idx=0)
            assert resumed.get_seq_length(0) == 240
            assert resumed.layer_caches[0].tier == 2
            assert resumed.layer_caches[0].cold_blocks[0] > 0
            assert resumed._storage_dir is not None and resumed._storage_dir.resolve() != sess_dir.resolve()
            for fn in snap_files:
                assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_before[fn], (
                    f"Source snapshot file {fn} mutated during reset cycle {cyc} (read_only={read_only})"
                )

        if read_only:
            with pytest.raises(PermissionError):
                resumed.save_session(sess_dir)

        resumed.save_session(new_save_dir)
        assert (new_save_dir / "manifest.json").exists()
        assert (new_save_dir / "blocks.gblk").exists()
    finally:
        resumed.close()

    # Verify source snapshot is still byte-identical after close() AND reloadable with exact cold blocks!
    for fn in snap_files:
        assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_before[fn]

    reloaded, _ = GeoKVL4HFCache.load_session(sess_dir, device="cpu", direct_io=False, read_only=True)
    try:
        assert reloaded.get_seq_length(0) == 200
        assert reloaded.layer_caches[0].cold_blocks[0] == orig_gblk.shape[1]
        rel_gblk, rel_box = _read_all_archived_blocks(reloaded, 0)
        assert rel_gblk.shape == orig_gblk.shape and rel_gblk.any()
        assert np.array_equal(rel_gblk, orig_gblk)
        assert np.array_equal(rel_box, orig_box)
    finally:
        reloaded.close()

    reloaded_new, _ = GeoKVL4HFCache.load_session(new_save_dir, device="cpu", direct_io=False, read_only=True)
    try:
        assert reloaded_new.get_seq_length(0) == 240
    finally:
        reloaded_new.close()


def test_l4_tier1_shrink_then_promote_to_tier2(tmp_path: pathlib.Path) -> None:
    """Shrinking batch size in Tier-1 L4 must keep wrapper metadata synced if later promoted to Tier 2."""
    device = torch.device("cpu")
    torch.manual_seed(616)
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16),
        hot_quant_tokens=128,
        cold_pool_tokens=64,
        direct_io=False,
        storage_dir=str(tmp_path / "shrink_promote"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        k1 = torch.randn((2, 2, 80, 64), device=device, dtype=torch.bfloat16)
        v1 = torch.randn((2, 2, 80, 64), device=device, dtype=torch.bfloat16)
        c.update(k1, v1, layer_idx=0)
        assert c.layer_caches[0].tier == 1
        c.batch_select_indices(torch.tensor([1], dtype=torch.long))
        assert c.batch_size == 1
        assert c.layer_caches[0].batch_size == 1

        # Append enough single tokens for B=1 to promote cleanly to Tier 2!
        k2 = torch.randn((1, 2, 160, 64), device=device, dtype=torch.bfloat16)
        v2 = torch.randn((1, 2, 160, 64), device=device, dtype=torch.bfloat16)
        c.layer_caches[0].append(k2, v2)
        assert c.layer_caches[0].tier == 2
        assert c.layer_caches[0].get_seq_length() == 240
        c.assert_all_disjoint_invariants()


# ---------------------------------------------------------------------------
# 5. P1 — Dense Chunked-Prefill Causality Regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("cache_kind", ["v1", "l4_tier1"])
@pytest.mark.parametrize("splits", [(128,), (32, 96), (64, 64), (16, 16, 96), (32, 60, 36)])
def test_dense_chunked_prefill_strict_causality_two_layer_qwen2(
    tmp_path: pathlib.Path,
    device_name: str,
    cache_kind: str,
    splits: Tuple[int, ...],
) -> None:
    """Dense chunked-prefill causality regression:
    Two 128-token inputs sharing tokens `0..79` and differing on `80..127` run through the
    same randomly initialized 2-layer Qwen2 model MUST produce `0.0` max logit diff across
    ALL shared positions `0..79` for single-chunk, `32+96`, `64+64`, and multi-chunk splits."""
    transformers = pytest.importorskip("transformers")
    device = torch.device(device_name)

    torch.manual_seed(2026)
    qcfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = transformers.Qwen2ForCausalLM(qcfg).to(device=device, dtype=torch.bfloat16).eval()

    shared_prefix = torch.randint(1, 250, (1, 80), device=device, dtype=torch.long)
    suffix_a = torch.randint(1, 250, (1, 48), device=device, dtype=torch.long)
    suffix_b = (suffix_a + 17) % 249 + 1
    inp_a = torch.cat([shared_prefix, suffix_a], dim=1)
    inp_b = torch.cat([shared_prefix, suffix_b], dim=1)
    assert torch.equal(inp_a[:, :80], inp_b[:, :80])
    assert not torch.equal(inp_a[:, 80:], inp_b[:, 80:])

    geo_cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=32, flush_block=16)

    def _run_chunks(inp: torch.Tensor, tag: str) -> torch.Tensor:
        if cache_kind == "v1":
            cache = GeoKVHFCache(geo_cfg, num_layers=2)
            ctx = geokv_patched(model)
        else:
            cache = GeoKVL4HFCache(
                GeoKVL4Config(
                    geokv=geo_cfg,
                    hot_quant_tokens=512,
                    cold_pool_tokens=128,
                    direct_io=False,
                    storage_dir=str(tmp_path / f"causal_{tag}_{device_name}_{splits}"),
                ),
                num_layers=2,
                device=device,
            )
            ctx = geokv_l4_patched(model)
        logits_parts: List[torch.Tensor] = []
        try:
            with ctx, torch.no_grad():
                pos = 0
                for slen in splits:
                    out = model(inp[:, pos : pos + slen], past_key_values=cache, use_cache=True)
                    logits_parts.append(out.logits)
                    pos += slen
        finally:
            if hasattr(cache, "close"):
                cache.close()
        return torch.cat(logits_parts, dim=1)

    logits_a = _run_chunks(inp_a, "a")
    logits_b = _run_chunks(inp_b, "b")
    shared_diff = float((logits_a[:, :80, :] - logits_b[:, :80, :]).abs().max().item())
    assert shared_diff == 0.0, (
        f"Causality leak detected for {cache_kind}/{device_name}/splits={splits}: "
        f"max shared-prefix logit diff = {shared_diff}"
    )


# ---------------------------------------------------------------------------
# 6. P1 — Independent Per-Backend CUDA-Graph BF16 Selection (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_bench_kernels_independent_cgraph_backend_selection() -> None:
    """Verify `bench_bf16_sdpa_best` benchmarks each candidate BF16 backend under CUDA graphs
    independently and selects `best_cgraph_backend` from all captured candidates."""
    from benchmarks.bench_kernels import bench_bf16_sdpa_best

    device = torch.device("cuda:0")
    q = torch.randn((1, 8, 1, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, 2, 512, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, 2, 512, 128), device=device, dtype=torch.bfloat16)

    res = bench_bf16_sdpa_best(q, k, v)
    details = res["details"]
    cg_entries = {k_n: v_n for k_n, v_n in details.items() if k_n.endswith("_cgraph_us")}
    eager_entries = {
        k_n: v_n
        for k_n, v_n in details.items()
        if k_n.endswith("_us") and not k_n.endswith("_cgraph_us")
    }
    assert len(eager_entries) >= 1
    assert len(cg_entries) >= 2, f"Expected multiple backends benchmarked under CGraph, got {cg_entries}"
    assert res["best_backend"] in eager_entries
    assert res["best_us"] == min(eager_entries.values())
    assert res["best_cgraph_backend"] in cg_entries
    assert res["best_cgraph_us"] == min(cg_entries.values())
    assert "skipped_candidates" in res


# ---------------------------------------------------------------------------
# 7. P0 #2 — Isolated Overlapping CUDA Scratch Workspaces (Dense + Paged + CGraph)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("mode", ["dense", "paged_l4"])
def test_overlapping_cuda_streams_and_cudagraphs_isolated_scratch(
    tmp_path: pathlib.Path,
    mode: str,
) -> None:
    """P0 #2 regression: 2 CUDA streams x 2 distinct 8K caches (identical keys, opposite values)
    x 32 decodes per graph x 10 overlapping CUDA Graph replays AND overlapping eager execution.
    Asserts distinct live scratch storage, honest multi-workspace memory accounting, and 0
    mismatches against each cache's serialized reference on BOTH dense and paged L4 paths."""
    from geokv.kernels.decode_fused import DeviceScratchPool

    device = torch.device("cuda:0")
    DeviceScratchPool.reset(device)
    torch.cuda.empty_cache()

    torch.manual_seed(3030)
    b, h_kv, g, d = 1, 2, 4, 128
    seq_len = 8192
    n_decodes = 32
    n_replays = 10

    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v_pos = (torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16) * 0.5 + 3.0).to(torch.bfloat16)
    v_neg = -v_pos
    queries = [torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16) for _ in range(n_decodes)]

    gcfg = GeoKVConfig(codec="bm", precond_mode="none")
    c4_a = c4_b = None
    try:
        if mode == "dense":
            cache1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
            cache2 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
            cache1.append(k, v_pos)
            cache2.append(k, v_neg)
        else:
            l4_a = GeoKVL4Config(
                geokv=gcfg,
                hot_quant_tokens=4096,
                cold_pool_tokens=4096,
                refresh_interval=100000,
                adaptive_probe_interval=100000,
                storage_dir=str(tmp_path / "pg_a"),
            )
            l4_b = GeoKVL4Config(
                geokv=gcfg,
                hot_quant_tokens=4096,
                cold_pool_tokens=4096,
                refresh_interval=100000,
                adaptive_probe_interval=100000,
                storage_dir=str(tmp_path / "pg_b"),
            )
            c4_a = GeoKVL4HFCache(l4_a, num_layers=1, device=device)
            c4_b = GeoKVL4HFCache(l4_b, num_layers=1, device=device)
            cache1 = c4_a.get_or_create_layer(0, b, h_kv, d, device)
            cache2 = c4_b.get_or_create_layer(0, b, h_kv, d, device)
            cache1.ingest_full_prefill(k, v_pos)
            cache2.ingest_full_prefill(k, v_neg)

        # Warm up Triton kernels and compute strictly serialized reference outputs
        refs1 = [cache1.decode_attention(q).clone() for q in queries]
        refs2 = [cache2.decode_attention(q).clone() for q in queries]
        torch.cuda.synchronize(device)
        # Sanity: opposite values MUST produce strongly distinct outputs!
        assert float((refs1[0].float() - refs2[0].float()).abs().max().item()) > 1.0

        s1 = torch.cuda.Stream(device=device)
        s2 = torch.cuda.Stream(device=device)

        # 1. Eager overlapping execution across 2 independent CUDA streams
        DeviceScratchPool.reset(device)
        out_e1: List[torch.Tensor] = []
        out_e2: List[torch.Tensor] = []
        for qi in range(n_decodes):
            with torch.cuda.stream(s1):
                out_e1.append(cache1.decode_attention(queries[qi]))
            with torch.cuda.stream(s2):
                out_e2.append(cache2.decode_attention(queries[qi]))
        torch.cuda.synchronize(device)

        assert cache1.last_scratch_ptrs is not None and cache2.last_scratch_ptrs is not None
        assert cache1.last_scratch_ptrs[0] != cache2.last_scratch_ptrs[0], (
            f"Overlapping streams shared Part_O scratch pointer in {mode} eager mode!"
        )
        assert cache1.last_scratch_ptrs[1] != cache2.last_scratch_ptrs[1], (
            f"Overlapping streams shared Part_LSE scratch pointer in {mode} eager mode!"
        )

        pool = DeviceScratchPool.get(device)
        assert pool.live_workspace_count() >= 2
        single_ws_bytes = next(iter(pool._stream_workspaces.values())).allocated_bytes()
        assert pool.allocated_bytes() >= 2 * single_ws_bytes

        eager_mismatches = sum(
            int(not torch.equal(out_e1[i], refs1[i])) + int(not torch.equal(out_e2[i], refs2[i]))
            for i in range(n_decodes)
        )
        assert eager_mismatches == 0, f"{mode} eager overlapping stream mismatches: {eager_mismatches}"

        # 2. Overlapping CUDA Graph capture & 10 concurrent replays across s1 & s2!
        # Warm up on each stream once before capture
        with torch.cuda.stream(s1):
            _ = cache1.decode_attention(queries[0])
        with torch.cuda.stream(s2):
            _ = cache2.decode_attention(queries[0])
        torch.cuda.synchronize(device)

        g1 = torch.cuda.CUDAGraph()
        g2 = torch.cuda.CUDAGraph()
        buf_g1: List[torch.Tensor] = []
        buf_g2: List[torch.Tensor] = []

        with torch.cuda.graph(g1, stream=s1):
            for q in queries:
                buf_g1.append(cache1.decode_attention(q))
        g1_ptrs = cache1.last_scratch_ptrs

        with torch.cuda.graph(g2, stream=s2):
            for q in queries:
                buf_g2.append(cache2.decode_attention(q))
        g2_ptrs = cache2.last_scratch_ptrs

        assert g1_ptrs is not None and g2_ptrs is not None
        assert g1_ptrs[0] != g2_ptrs[0], f"CUDA Graphs shared Part_O scratch pointer in {mode}!"
        assert g1_ptrs[1] != g2_ptrs[1], f"CUDA Graphs shared Part_LSE scratch pointer in {mode}!"

        # Compute serialized single-graph references
        g1.replay()
        torch.cuda.synchronize(device)
        g1_ref = [t.clone() for t in buf_g1]
        g2.replay()
        torch.cuda.synchronize(device)
        g2_ref = [t.clone() for t in buf_g2]
        for i in range(n_decodes):
            assert torch.equal(g1_ref[i], refs1[i])
            assert torch.equal(g2_ref[i], refs2[i])

        # Launch 10 overlapping back-to-back graph replays on s1 and s2 simultaneously!
        cg_mismatches = 0
        for _ in range(n_replays):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
            torch.cuda.synchronize(device)
            for i in range(n_decodes):
                if not torch.equal(buf_g1[i], g1_ref[i]):
                    cg_mismatches += 1
                if not torch.equal(buf_g2[i], g2_ref[i]):
                    cg_mismatches += 1
        assert cg_mismatches == 0, f"{mode} overlapping CUDA Graph mismatches: {cg_mismatches}"
        del g1, g2
    finally:
        if c4_a is not None:
            c4_a.close()
        if c4_b is not None:
            c4_b.close()
        DeviceScratchPool.reset(device)


# ---------------------------------------------------------------------------
# 8. P0 #3 — Model-Specific Attention Masks & Mistral Sliding Window
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("cache_kind", ["v1", "l4"])
@pytest.mark.parametrize("mask_mode", ["omitted", "all_ones", "left_padded"])
def test_mistral_sliding_window_preserved_before_compression_and_positive_control(
    tmp_path: pathlib.Path,
    cache_kind: str,
    mask_mode: str,
) -> None:
    """P0 #3 regression: 1-layer Mistral (`sliding_window=4`) with two 16-token rows sharing ONLY
    the newest 4 tokens across omitted mask, explicit all-ones mask, and left padding MUST match
    stock HF Mistral BF16 final logits before compression, agree between row 0 and row 1, AND fail
    a positive control when a token inside the newest 4 tokens is modified."""
    import transformers
    from geokv.l4.layerwise_prefill import prefill_layerwise_l4

    device = torch.device("cuda:0")
    torch.manual_seed(4040)
    mcfg = transformers.MistralConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        max_position_embeddings=512,
    )
    model = transformers.MistralForCausalLM(mcfg).to(device=device, dtype=torch.bfloat16).eval()

    shared_tail = torch.tensor([[41, 77, 103, 199]], device=device, dtype=torch.long)
    prefix0 = torch.randint(1, 250, (1, 12), device=device, dtype=torch.long)
    prefix1 = (prefix0 + 37) % 249 + 1
    inp = torch.cat([torch.cat([prefix0, shared_tail], dim=1), torch.cat([prefix1, shared_tail], dim=1)], dim=0)

    if mask_mode == "omitted":
        am_full = None
    elif mask_mode == "all_ones":
        am_full = torch.ones((2, 16), device=device, dtype=torch.long)
    else:
        am_full = torch.ones((2, 16), device=device, dtype=torch.long)
        am_full[0, :4] = 0

    with torch.no_grad():
        ref_pre = model(
            inp[:, :15],
            attention_mask=None if am_full is None else am_full[:, :15],
            use_cache=True,
        )
        ref_dec = model(
            inp[:, 15:16],
            attention_mask=am_full,
            past_key_values=ref_pre.past_key_values,
            use_cache=True,
        )
        ref_logits = ref_dec.logits[:, -1, :].float()

    geo_cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=32, flush_block=16)
    if cache_kind == "v1":
        cache = GeoKVHFCache(geo_cfg, num_layers=1)
        ctx_fn = lambda: geokv_patched(model)
    else:
        cache = GeoKVL4HFCache(
            GeoKVL4Config(
                geokv=geo_cfg,
                hot_quant_tokens=128,
                cold_pool_tokens=64,
                direct_io=False,
                storage_dir=str(tmp_path / f"sw_{mask_mode}"),
            ),
            num_layers=1,
            device=device,
        )
        ctx_fn = lambda: geokv_l4_patched(model)

    try:
        with ctx_fn(), torch.no_grad():
            _ = model(
                inp[:, :15],
                attention_mask=None if am_full is None else am_full[:, :15],
                past_key_values=cache,
                use_cache=True,
            )
            dec_out = model(
                inp[:, 15:16],
                attention_mask=am_full,
                past_key_values=cache,
                use_cache=True,
            )
            got_logits = dec_out.logits[:, -1, :].float()

        assert float((got_logits - ref_logits).abs().max().item()) < 2e-2, (
            f"{cache_kind}/{mask_mode} deviated from stock Mistral BF16: "
            f"max_abs={float((got_logits - ref_logits).abs().max().item()):.5f}"
        )
        assert torch.equal(got_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
        # Row 0 and Row 1 share ONLY the newest 4 tokens -> final logits MUST match closely!
        row_diff = float((got_logits[0] - got_logits[1]).abs().max().item())
        assert row_diff < 2e-2, f"{cache_kind}/{mask_mode} leaked tokens outside window=4: row_diff={row_diff:.5f}"

        # Positive control: mutate 1 token INSIDE the newest 4 tokens (position 13) -> MUST diverge!
        inp_ctrl = inp.clone()
        inp_ctrl[0, 13] = (inp_ctrl[0, 13] + 19) % 249 + 1
        cache.reset()
        with ctx_fn(), torch.no_grad():
            _ = model(
                inp_ctrl[:, :15],
                attention_mask=None if am_full is None else am_full[:, :15],
                past_key_values=cache,
                use_cache=True,
            )
            ctrl_logits = model(
                inp_ctrl[:, 15:16],
                attention_mask=am_full,
                past_key_values=cache,
                use_cache=True,
            ).logits[:, -1, :].float()
        ctrl_diff = float((ctrl_logits[0] - got_logits[0]).abs().max().item())
        assert ctrl_diff > 0.05, f"Positive control failed to change logits: ctrl_diff={ctrl_diff:.5f}"

        # Also verify `prefill_layerwise_l4` honors Mistral sliding_window=4 identically!
        if cache_kind == "l4":
            cache.reset()
            lw_logits, _ = prefill_layerwise_l4(
                model, inp, cache, attention_mask=am_full, q_chunk_size=8
            )
            lw_f = lw_logits[:, -1, :].float()
            assert float((lw_f - ref_logits).abs().max().item()) < 3e-2
            assert float((lw_f[0] - lw_f[1]).abs().max().item()) < 3e-2
    finally:
        if hasattr(cache, "close"):
            cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("sliding_window", [4, 24])
def test_mistral_compressed_decode_matches_reconstructed_kv_with_effective_window_mask(
    sliding_window: int,
) -> None:
    """P0 #3 compressed-decode regression: once `quant_len > 0` (`total_len = 80`), fused GeoKV
    decode under Mistral `sliding_window` MUST match exact SDPA over `dequantize_all_bf16()`
    using the effective sliding-window mask (covering BOTH local-only `sw=4` and
    quantized+local `sw=24` windows)."""
    import torch.nn.functional as F
    import transformers

    device = torch.device("cuda:0")
    torch.manual_seed(4141 + sliding_window)
    mcfg = transformers.MistralConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=sliding_window,
        max_position_embeddings=512,
    )
    model = transformers.MistralForCausalLM(mcfg).to(device=device, dtype=torch.bfloat16).eval()
    inp = torch.randint(1, 250, (2, 80), device=device, dtype=torch.long)
    am = torch.ones((2, 80), device=device, dtype=torch.long)
    am[0, :6] = 0

    geo_cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16)
    cache = GeoKVHFCache(geo_cfg, num_layers=1)
    with geokv_patched(model), torch.no_grad():
        _ = model(inp[:, :79], attention_mask=am[:, :79], past_key_values=cache, use_cache=True)
        assert cache.layer_caches[0].quant_len > 0
        got = model(inp[:, 79:80], attention_mask=am, past_key_values=cache, use_cache=True).logits[:, -1, :].float()

    # Reconstruct compressed K/V and run exact SDPA with effective [max(pad, 80 - sw), 80) mask
    lc = cache.layer_caches[0]
    k_rec, v_rec = lc.dequantize_all_bf16()
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        tok_emb = model.model.embed_tokens(inp[:, 79:80])
        h_in = model.model.layers[0].input_layernorm(tok_emb)
        pos_ids = (am.long().cumsum(dim=-1) - 1).clamp(min=0)[:, 79:80]
        cos, sin = model.model.rotary_emb(h_in, pos_ids)
        q_proj = attn.q_proj(h_in).view(2, 1, 4, 32).transpose(1, 2)
        half = q_proj.shape[-1] // 2
        q_rot = (q_proj * cos.unsqueeze(1)) + (torch.cat((-q_proj[..., half:], q_proj[..., :half]), dim=-1) * sin.unsqueeze(1))
        k_pos = torch.arange(0, 80, device=device).view(1, 1, 1, 80)
        eff_allow = (am != 0).view(2, 1, 1, 80) & (k_pos >= (80 - sliding_window))
        ref_attn = F.scaled_dot_product_attention(
            q_rot, k_rec, v_rec, attn_mask=eff_allow, scale=float(attn.scaling), enable_gqa=True
        )
        h_mid = tok_emb + attn.o_proj(ref_attn.transpose(1, 2).contiguous().view(2, 1, 128))
        h_out = h_mid + model.model.layers[0].mlp(model.model.layers[0].post_attention_layernorm(h_mid))
        ref_logits = model.lm_head(model.model.norm(h_out))[:, -1, :].float()

    max_diff = float((got - ref_logits).abs().max().item())
    assert max_diff < 5e-2, f"Compressed decode sw={sliding_window} diverged from dequant+mask ref: {max_diff:.5f}"
    assert torch.equal(got.argmax(dim=-1), ref_logits.argmax(dim=-1))


@pytest.mark.parametrize("cache_kind", ["v1", "l4"])
def test_unsupported_attention_mask_rejected_before_mutating_cache(
    tmp_path: pathlib.Path,
    cache_kind: str,
) -> None:
    """P0 #3 regression: non-contiguous or wrong-rank attention masks MUST raise ValueError
    BEFORE layer 0 mutates cache state."""
    import transformers
    from geokv.l4.layerwise_prefill import prefill_layerwise_l4

    device = torch.device("cpu")
    torch.manual_seed(4242)
    qcfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(qcfg).to(device=device, dtype=torch.bfloat16).eval()
    geo_cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16)

    if cache_kind == "v1":
        cache = GeoKVHFCache(geo_cfg, num_layers=2)
        ctx = geokv_patched(model)
    else:
        cache = GeoKVL4HFCache(
            GeoKVL4Config(geokv=geo_cfg, hot_quant_tokens=128, cold_pool_tokens=64, direct_io=False, storage_dir=str(tmp_path / "rej")),
            num_layers=2,
            device=device,
        )
        ctx = geokv_l4_patched(model)

    try:
        inp = torch.randint(1, 250, (1, 16), device=device, dtype=torch.long)
        bad_noncontig = torch.tensor([[1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        bad_3d = torch.ones((1, 16, 16), dtype=torch.long)

        with ctx, torch.no_grad():
            # Reject on empty cache -> cache stays completely empty!
            with pytest.raises(ValueError, match="Non-contiguous"):
                model(inp, attention_mask=bad_noncontig, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length(0) == 0 and not cache.is_initialized

            with pytest.raises(ValueError, match="Unsupported attention_mask ndim"):
                model(inp, attention_mask=bad_3d, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length(0) == 0 and not cache.is_initialized

            # Populate 16 tokens cleanly, then pass an invalid mask on continuation -> stays at 16!
            _ = model(inp, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length(0) == 16
            bad_cont = torch.ones((1, 20), dtype=torch.long)
            bad_cont[0, 5:7] = 0
            with pytest.raises(ValueError, match="Non-contiguous"):
                model(inp[:, :4], attention_mask=bad_cont, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length(0) == 16
            assert cache.get_seq_length(1) == 16

        if cache_kind == "l4":
            cache.reset()
            with pytest.raises(ValueError, match="Non-contiguous"):
                prefill_layerwise_l4(model, inp, cache, attention_mask=bad_noncontig)
            assert cache.get_seq_length(0) == 0 and not cache.is_initialized
    finally:
        if hasattr(cache, "close"):
            cache.close()


# ---------------------------------------------------------------------------
# 9. P1 #5 & #6 — Resume Guard, NVMe (gblk + box) Telemetry, Memory Meter, CoT Scoring
# ---------------------------------------------------------------------------


def test_bench_kernels_resume_refuses_incompatible_runs() -> None:
    """P1 #5 regression: `validate_resume_compatibility` accepts identical runs and refuses
    incompatible hardware, library version, git SHA, or quick-mode mismatches."""
    from benchmarks.bench_kernels import validate_resume_compatibility

    base_meta = {
        "gpu_name": "NVIDIA GeForce RTX 3060",
        "torch_version": "2.11.0+cu128",
        "triton_version": "3.9.0",
        "git_sha": "abc1234",
        "quick": False,
    }
    existing = {"gpu": {"name": base_meta["gpu_name"], "torch_version": base_meta["torch_version"]}, "meta": dict(base_meta)}
    validate_resume_compatibility(existing, base_meta)

    for key, bad_val in [
        ("gpu_name", "NVIDIA L4"),
        ("torch_version", "2.14.1+cu128"),
        ("triton_version", "3.10.0"),
        ("git_sha", "def5678"),
        ("quick", True),
    ]:
        mutated = dict(base_meta)
        mutated[key] = bad_val
        with pytest.raises(RuntimeError, match="Refusing to merge incompatible"):
            validate_resume_compatibility(existing, mutated)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_nvme_telemetry_sums_gblk_and_box_and_separates_session_open_io(
    tmp_path: pathlib.Path,
) -> None:
    """P1 #6 regression: query-time `physical_nvme_bytes_read` MUST equal `gblk + box` (with BOTH
    > 0 in `nvme_stream` mode), and session-open GPU box preload I/O MUST be reported separately
    in `session_open_io` rather than mixed into query-time decode reads."""
    device = torch.device("cuda:0")
    torch.manual_seed(6060)
    b, h_kv, g, d = 1, 2, 4, 128
    sess_dir = tmp_path / "io_tel_sess"
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm", precond_mode="none"),
        hot_quant_tokens=128,
        cold_pool_tokens=64,
        direct_io=False,
        storage_dir=str(sess_dir),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(
            torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16),
        )
        c.save_session(sess_dir)

    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)

    # 1. `nvme_stream` mode: query reads BOTH `.box` (streaming scan) AND `.gblk` (cold fetch)
    c_stream, load_stream = GeoKVL4HFCache.load_session(
        sess_dir, device="cuda", index_residency="nvme_stream", direct_io=False, read_only=True
    )
    try:
        assert load_stream["session_open_io"]["total_physical_bytes_read"] == 0
        c_stream.reset_decode_telemetry()
        _ = c_stream.layer_caches[0].decode_attention(q)
        dtel = c_stream.measure_full_telemetry()["decode_telemetry"]
        assert dtel["gblk_physical_nvme_bytes_read"] > 0
        assert dtel["box_physical_nvme_bytes_read"] > 0
        assert dtel["physical_nvme_bytes_read"] == (
            dtel["gblk_physical_nvme_bytes_read"] + dtel["box_physical_nvme_bytes_read"]
        )
        assert dtel["logical_nvme_bytes_read"] == (
            dtel["gblk_logical_nvme_bytes_read"] + dtel["box_logical_nvme_bytes_read"]
        )
    finally:
        c_stream.close()

    # 2. `gpu` mode: session-open preloads `.box` into `session_open_io`, NOT query-time decode reads!
    c_gpu, load_gpu = GeoKVL4HFCache.load_session(
        sess_dir, device="cuda", index_residency="gpu", direct_io=False, read_only=True
    )
    try:
        assert load_gpu["session_open_io"]["box_physical_bytes_read"] > 0
        tel_pre = c_gpu.measure_full_telemetry()
        assert tel_pre["decode_telemetry"]["box_physical_nvme_bytes_read"] == 0
        _ = c_gpu.layer_caches[0].decode_attention(q)
        dtel_g = c_gpu.measure_full_telemetry()["decode_telemetry"]
        assert dtel_g["gblk_physical_nvme_bytes_read"] > 0
        assert dtel_g["box_physical_nvme_bytes_read"] == 0
        assert dtel_g["physical_nvme_bytes_read"] == (
            dtel_g["gblk_physical_nvme_bytes_read"] + dtel_g["box_physical_nvme_bytes_read"]
        )
    finally:
        c_gpu.close()


@pytest.mark.parametrize("device_name", DEVICES)
def test_memory_meter_includes_pad_and_sink_offsets_dedups_and_separates_fields(
    device_name: str,
) -> None:
    """P1 #6 regression: `measure_allocated_memory()` includes `_pad_lens` and `_sink_offsets`,
    deduplicates shared allocations, and cleanly separates estimated metadata, measured tensor
    storage, and peak device allocation."""
    device = torch.device(device_name)
    cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16)
    cache = GeoKVHFCache(cfg, num_layers=2)
    k = torch.randn((2, 2, 96, 64), device=device, dtype=torch.bfloat16)
    v = torch.randn((2, 2, 96, 64), device=device, dtype=torch.bfloat16)
    cache._step_pad_lens = torch.tensor([8, 0], device=device, dtype=torch.int32)
    cache.update(k, v, layer_idx=0)
    cache.update(k, v, layer_idx=1)
    cache._step_pad_lens = None

    lc0 = cache.layer_caches[0]
    assert lc0._pad_lens is not None and lc0._sink_offsets is not None
    mb_l0 = lc0.measure_allocated_memory(include_shared_assets=True, include_scratch=True)
    pad_sink_b = lc0._pad_lens.untyped_storage().nbytes() + lc0._sink_offsets.untyped_storage().nbytes()
    assert pad_sink_b > 0
    assert mb_l0.estimated_metadata_bytes == 64
    assert mb_l0.metadata_bytes == mb_l0.estimated_metadata_bytes + pad_sink_b
    assert mb_l0.measured_tensor_bytes is not None
    assert mb_l0.total_bytes == mb_l0.measured_tensor_bytes + mb_l0.estimated_metadata_bytes
    if device.type == "cuda":
        assert mb_l0.peak_device_allocated_bytes is not None and mb_l0.peak_device_allocated_bytes > 0
    else:
        assert mb_l0.peak_device_allocated_bytes is None

    # Model-wide deduplication: sharing layer 1's transform storage with layer 0 must not double-count it!
    mb_model_before = cache.measure_allocated_memory()
    assert mb_model_before.estimated_metadata_bytes == 128
    assert mb_model_before.measured_tensor_bytes is not None
    assert mb_model_before.total_bytes == mb_model_before.measured_tensor_bytes + mb_model_before.estimated_metadata_bytes
    tf_bytes_1 = cache.layer_caches[1].transform.mu_k.untyped_storage().nbytes()  # type: ignore[union-attr]
    cache.layer_caches[1].transform.mu_k = cache.layer_caches[0].transform.mu_k  # type: ignore[union-attr]
    mb_model_after = cache.measure_allocated_memory()
    assert mb_model_before.measured_tensor_bytes - mb_model_after.measured_tensor_bytes == tf_bytes_1


def test_cot_answer_scoring_rejects_right_intermediate_when_final_answer_wrong() -> None:
    """P1 #6 regression: CoT answer scoring MUST parse ONLY the final conclusion (never pass
    because the expected integer appeared in intermediate reasoning), while preserving full text."""
    from benchmarks.eval_real_llm import extract_final_integer_answer, score_cot_answer

    # Right number (6) appears in intermediate step, but final conclusion is wrong (8)!
    wrong_explicit = (
        "Step 1: 48 * 3/4 = 36 loaves sold, leaving 48 - 36 = 12. "
        "Half of 12 is 6 loaves. Wait, adding 2 extra loaves gives 8.\n"
        "Final answer: 8"
    )
    ok, parsed = score_cot_answer(wrong_explicit, 6)
    assert ok is False and parsed == 8

    # Right number (275) appears in intermediate step, boxed conclusion is wrong (265)!
    wrong_boxed = "Revenue is 600, cost is 240, minus 85 gives 275. Subtracting 10 gives \\boxed{265}."
    ok_b, parsed_b = score_cot_answer(wrong_boxed, 275)
    assert ok_b is False and parsed_b == 265

    # Right number (49) appears in intermediate step, trailing sentence concludes wrongly (51)!
    wrong_trailing = "First we get 42 + 7 = 49 markers, then adding 2 more gives 51 markers."
    ok_t, parsed_t = score_cot_answer(wrong_trailing, 49)
    assert ok_t is False and parsed_t == 51

    # Right number (360) appears in intermediate step, #### marker concludes wrongly (340)!
    wrong_hash = "540 - 280 + 100 = 360, minus 20 = 340.\n#### 340"
    ok_h, parsed_h = score_cot_answer(wrong_hash, 360)
    assert ok_h is False and parsed_h == 340

    # Valid final answers (commas, dollar signs, .00, boxed, FINAL:) pass accurately!
    assert score_cot_answer("Total widgets passing = 1,224.\nFINAL: 1,224", 1224) == (True, 1224)
    assert score_cot_answer("Profit is $275.00.\n\\boxed{$275.00}", 275) == (True, 275)
    assert score_cot_answer("So Marcus has $86 left.", 86) == (True, 86)
    assert extract_final_integer_answer("Final answer: 6.5") is None
    assert score_cot_answer("Final answer: 6.5", 6) == (False, None)


# ---------------------------------------------------------------------------
# 10. P1 #7 — Dense Layerwise Prefill Causality, Padding, Sliding Window & Profiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICES)
def test_dense_layerwise_prefill_causality_padding_sliding_window_and_profiling(
    device_name: str,
) -> None:
    """P1 #7 regression: `prefill_layerwise_dense` preserves strict causality (0.0 shared-prefix
    logit diff), left-padded B=2 parity, Mistral sliding_window=4 parity, pre-mutation rejection
    of non-contiguous masks, and zero `dequantize_all_bf16()` calls vs chunked continuation."""
    import transformers
    from geokv.layerwise_prefill import prefill_layerwise_dense

    device = torch.device(device_name)
    torch.manual_seed(7070)
    qcfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = transformers.Qwen2ForCausalLM(qcfg).to(device=device, dtype=torch.bfloat16).eval()

    shared_prefix = torch.randint(1, 250, (1, 80), device=device, dtype=torch.long)
    suffix_a = torch.randint(1, 250, (1, 48), device=device, dtype=torch.long)
    suffix_b = (suffix_a + 23) % 249 + 1
    inp_a = torch.cat([shared_prefix, suffix_a], dim=1)
    inp_b = torch.cat([shared_prefix, suffix_b], dim=1)

    geo_cfg = GeoKVConfig(codec="bm", precond_mode="none", sink_size=4, local_window=16, flush_block=16)

    # 1. Strict causality across both GPU and CPU H-staging
    for h_stg in (("gpu", "cpu") if device.type == "cuda" else ("auto",)):
        ca = GeoKVHFCache(geo_cfg, num_layers=2)
        cb = GeoKVHFCache(geo_cfg, num_layers=2)
        la, sa = prefill_layerwise_dense(
            model, inp_a, ca, q_chunk_size=32, h_staging=h_stg, return_all_logits=True, profile=True  # type: ignore[arg-type]
        )
        lb, _ = prefill_layerwise_dense(
            model, inp_b, cb, q_chunk_size=32, h_staging=h_stg, return_all_logits=True  # type: ignore[arg-type]
        )
        assert sa["dequant_calls"] == 0 and sa["dequant_bytes_reconstructed"] == 0
        assert ca.dequant_calls == 0 and ca.get_seq_length(0) == 128
        shared_diff = float((la[:, :80, :] - lb[:, :80, :]).abs().max().item())
        assert shared_diff == 0.0, f"Layerwise dense causality leak ({device_name}, {h_stg}): {shared_diff}"
        if device.type == "cuda":
            with geokv_patched(model), torch.no_grad():
                dec_out = model(inp_a[:, -1:], past_key_values=ca, use_cache=True)
            assert torch.isfinite(dec_out.logits).all()
            assert ca.decode_kernel_calls == 2

    # 2. Verify continuation-chunk profiling counters record dequant calls & bytes honestly
    c_chunked = GeoKVHFCache(geo_cfg, num_layers=2, profile_prefill=True)
    with geokv_patched(model), torch.no_grad():
        _ = model(inp_a[:, :64], past_key_values=c_chunked, use_cache=True)
        _ = model(inp_a[:, 64:], past_key_values=c_chunked, use_cache=True)
    prof = c_chunked.prefill_profile_summary()
    assert prof["dequant_calls"] == 2
    assert prof["dequant_bytes_reconstructed"] > 0

    # 3. Left-padded B=2 parity + pre-mutation rejection on non-contiguous mask & non-empty cache
    inp2 = torch.cat([inp_a[:, :64], inp_b[:, :64]], dim=0)
    am_pad = torch.ones((2, 64), device=device, dtype=torch.long)
    am_pad[0, :12] = 0
    pos_ids = (am_pad.long().cumsum(dim=-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref2 = model(inp2, attention_mask=am_pad, position_ids=pos_ids, use_cache=False).logits[:, -1:, :].float()
    c_pad = GeoKVHFCache(geo_cfg, num_layers=2)
    got2, _ = prefill_layerwise_dense(model, inp2, c_pad, attention_mask=am_pad, q_chunk_size=32)
    assert float((got2.float() - ref2).abs().max().item()) < 5e-2
    assert torch.equal(got2.argmax(dim=-1), ref2.argmax(dim=-1))

    # Reject non-empty cache and non-contiguous mask BEFORE mutation!
    with pytest.raises(ValueError, match="empty GeoKVHFCache"):
        prefill_layerwise_dense(model, inp2[:, :8], c_pad)
    c_bad = GeoKVHFCache(geo_cfg, num_layers=2)
    bad_mask = torch.ones((2, 64), device=device, dtype=torch.long)
    bad_mask[1, 10:15] = 0
    with pytest.raises(ValueError, match="Non-contiguous"):
        prefill_layerwise_dense(model, inp2, c_bad, attention_mask=bad_mask)
    assert c_bad.get_seq_length(0) == 0 and not c_bad.is_initialized

    # 4. 1-layer Mistral sliding_window=4 parity (rows sharing newest 4 tokens agree!)
    mcfg = transformers.MistralConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        max_position_embeddings=256,
    )
    m_model = transformers.MistralForCausalLM(mcfg).to(device=device, dtype=torch.bfloat16).eval()
    tail4 = torch.tensor([[17, 55, 91, 203]], device=device, dtype=torch.long)
    p0 = torch.randint(1, 250, (1, 12), device=device, dtype=torch.long)
    p1 = (p0 + 41) % 249 + 1
    m_inp = torch.cat([torch.cat([p0, tail4], dim=1), torch.cat([p1, tail4], dim=1)], dim=0)
    with torch.no_grad():
        m_ref = m_model(m_inp, use_cache=False).logits[:, -1:, :].float()
    c_sw = GeoKVHFCache(geo_cfg, num_layers=1)
    m_got, _ = prefill_layerwise_dense(m_model, m_inp, c_sw, q_chunk_size=8)
    assert float((m_got.float() - m_ref).abs().max().item()) < 3e-2
    assert float((m_got[0].float() - m_got[1].float()).abs().max().item()) < 3e-2


# ---------------------------------------------------------------------------
# 11. P2 #8 — Key-Only vs Value-Only Centering Regression Check
# ---------------------------------------------------------------------------


def test_key_centering_vs_value_centering_regression() -> None:
    """P2 #8 regression guard: key centering MUST remain enabled by default and strictly
    outperform value-only centering on high-DC QKV-bias keys (both real Qwen2.5-1.5B when
    cached locally and exact synthetic QKV-bias fallback)."""
    import os
    import torch.nn.functional as F
    import transformers

    default_cfg = GeoKVConfig()
    assert default_cfg.center_k is True and default_cfg.center_v is True

    if torch.cuda.is_available():
        os.environ["HF_HUB_OFFLINE"] = "1"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        try:
            tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            try:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True, use_kernels=False
                ).eval()
            except TypeError:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
                ).eval()
        except OSError:
            model = None
    else:
        model = None

    if model is not None:
        device = torch.device("cuda")
        num_layers = int(model.config.num_hidden_layers)
        prose = (
            "In mathematical physics, orthogonal projections onto compact Lie groups preserve Euclidean inner "
            "products while dispersing channel-aligned outliers across coordinates. Modern transformer models "
            "with learned key biases exhibit large static mean vectors per attention head that dominate raw "
            "vector norms if left uncentered before low-bit spherical quantization. "
        ) * 30
        ids = tok(prose, return_tensors="pt").input_ids[:, :576].to(device)
        pre_ids, ev_ids = ids[:, :512], ids[:, 512:]
        with torch.no_grad():
            o_ref = model(pre_ids, use_cache=True, logits_to_keep=1)
            o_ev = model(ev_ids[:, :-1], past_key_values=o_ref.past_key_values, use_cache=True)
            ref_l = torch.cat([o_ref.logits[:, -1:, :].float(), o_ev.logits.float()], dim=1)
            del o_ref, o_ev

            scores = {}
            for tag, ck, cv in [("key_only", True, False), ("val_only", False, True), ("both", True, True)]:
                cfg = GeoKVConfig(codec="bm", precond_mode="none", center_k=ck, center_v=cv)
                cache = GeoKVHFCache(cfg, num_layers=num_layers, expected_total_len=576)
                with geokv_patched(model):
                    o0 = model(pre_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    lgs = [o0.logits[:, -1:, :].float()]
                    for i in range(ev_ids.shape[1] - 1):
                        lgs.append(model(ev_ids[:, i : i + 1], past_key_values=cache, use_cache=True).logits.float())
                lg = torch.cat(lgs, dim=1)
                top1 = float((lg.argmax(dim=-1) == ref_l.argmax(dim=-1)).float().mean().item())
                kl = float(
                    F.kl_div(
                        F.log_softmax(lg.view(-1, lg.size(-1)), dim=-1),
                        F.softmax(ref_l.view(-1, ref_l.size(-1)), dim=-1),
                        reduction="batchmean",
                    )
                )
                scores[tag] = (top1, kl)
                del cache, lg
        del model
        torch.cuda.empty_cache()

        assert scores["key_only"][0] >= 0.80, f"Key-only centering top-1 regressed: {scores}"
        assert scores["both"][0] >= 0.80, f"Key+Value centering top-1 regressed: {scores}"
        assert scores["val_only"][0] <= 0.30, f"Expected value-only centering collapse on Qwen2.5: {scores}"
        assert scores["key_only"][1] < scores["val_only"][1] * 0.1, f"KL separation regressed: {scores}"
    else:
        # Pure-CPU fallback on Qwen2.5-like 45x DC-offset keys
        from geokv.reference import GeoKVOracleHeadNP

        rng = np.random.default_rng(8080)
        d, l_seq = 128, 256
        mu_k = rng.standard_normal((1, d)) * 65.0
        k = mu_k + rng.standard_normal((l_seq, d)) * 1.5
        v = rng.standard_normal((l_seq, d)) * 1.0
        q = rng.standard_normal((d,))
        exact_s = (k @ q) / np.sqrt(d)
        exact_p = np.exp(exact_s - exact_s.max())
        exact_p /= exact_p.sum()
        exact_o = exact_p @ v

        errs = {}
        for tag, ck, cv in [("key_only", True, False), ("val_only", False, True)]:
            oc = GeoKVOracleHeadNP(d, GeoKVConfig(codec="bm", center_k=ck, center_v=cv))
            oc.append(k, v)
            o_hat = oc.decode_attention_exact_concat(q, sm_scale=1.0 / np.sqrt(d))
            errs[tag] = float(np.linalg.norm(o_hat - exact_o) / np.linalg.norm(exact_o))
        assert errs["key_only"] < 0.15 and errs["val_only"] > 0.50, f"Key-vs-value error separation failed: {errs}"


# ---------------------------------------------------------------------------
# 12. P2 #9 — Exact Multi-Query Selector Parity (`gpu` vs `nvme_stream`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICES)
def test_l4_multiquery_selector_exact_parity_gpu_vs_nvme_stream(
    tmp_path: pathlib.Path,
    device_name: str,
) -> None:
    """P2 #9 regression guard: `BoxIndexStore.select_topk_multiquery_cpu` MUST return bit-identical
    ordered block-ID lists across `gpu` and O(1)-RAM `nvme_stream` residencies (including
    EAGP seeds, multi-chunk streaming Chan variance, and neighbor expansion)."""
    device = torch.device(device_name)
    torch.manual_seed(9090)
    b, h_kv, g, d = 1, 2, 4, 128
    seq_len = 2400  # 149 cold blocks (> stream_chunk_blocks=32 -> 5 multi-chunk streaming passes!)
    sess_dir = tmp_path / f"mq_parity_{device_name}"

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm", precond_mode="none"),
        hot_quant_tokens=128,
        cold_pool_tokens=128,
        direct_io=False,
        storage_dir=str(sess_dir),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(
            torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
        )
        c.save_session(sess_dir)

    q_multi = torch.randn((b, h_kv, g, 24, d), device=device, dtype=torch.bfloat16)
    sm_scale = 1.0 / (d ** 0.5)

    c_gpu, _ = GeoKVL4HFCache.load_session(
        sess_dir, device=device_name, index_residency="gpu", direct_io=False, read_only=True
    )
    c_str, _ = GeoKVL4HFCache.load_session(
        sess_dir, device=device_name, index_residency="nvme_stream", direct_io=False, read_only=True
    )
    try:
        st_gpu = c_gpu.layer_caches[0].box_store
        st_str = c_str.layer_caches[0].box_store
        assert st_gpu is not None and st_str is not None
        st_str.stream_chunk_blocks = 32  # Force multi-chunk Chan variance + running Top-K merge

        for eagp in (None, [[17, 63]]):
            sel_g, cnt_g, prb_g = st_gpu.select_topk_multiquery_cpu(
                q_multi, k_select=24, sm_scale=sm_scale, eagp_seeds=eagp
            )
            sel_s, cnt_s, prb_s = st_str.select_topk_multiquery_cpu(
                q_multi, k_select=24, sm_scale=sm_scale, eagp_seeds=eagp
            )
            assert np.array_equal(cnt_g, cnt_s), f"Count mismatch ({eagp}): {cnt_g} vs {cnt_s}"
            assert np.array_equal(sel_g, sel_s), f"Selected block-ID mismatch ({eagp}): {sel_g} vs {sel_s}"
            assert np.array_equal(prb_g, prb_s), f"Probe block-ID mismatch ({eagp}): {prb_g} vs {prb_s}"
    finally:
        c_gpu.close()
        c_str.close()

