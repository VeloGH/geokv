"""Regression tests covering all correctness, lifecycle, causality, and archive-integrity
findings from the external engineering review (CPU + CUDA).
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import List, Tuple

import numpy as np
import pytest
import torch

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


def test_l4_tier2_lifecycle_rejects_batch_ops_and_reset_preserves_readonly_snapshot(
    tmp_path: pathlib.Path,
) -> None:
    """In Tier-2 mode, reorder/select/repeat/crop MUST raise NotImplementedError, and
    `reset()` on a read-only loaded session must clear live state without touching disk."""
    device = torch.device("cpu")
    torch.manual_seed(515)
    b, h_kv, d = 2, 2, 64
    sess_dir = tmp_path / "ro_snap"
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
        with pytest.raises(NotImplementedError):
            c.reorder_cache(torch.tensor([1, 0]))
        with pytest.raises(NotImplementedError):
            c.batch_select_indices(torch.tensor([0]))
        with pytest.raises(NotImplementedError):
            c.batch_repeat_interleave(2)
        with pytest.raises(NotImplementedError):
            c.crop(32)
        c.save_session(sess_dir)

    snap_files = ["manifest.json", "hot_state.safetensors", "blocks.gblk", "index.box"]
    hashes_before = {fn: hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() for fn in snap_files}

    resumed, _ = GeoKVL4HFCache.load_session(sess_dir, device="cpu", direct_io=False, read_only=True)
    try:
        assert resumed.get_seq_length(0) == 200
        resumed.reset()
        assert resumed.get_seq_length(0) == 0
        assert not resumed.is_initialized
        assert resumed.batch_size == -1
        # Reusing the reset cache writes to a fresh temp dir and NEVER mutates the snapshot!
        resumed.update(k, v, layer_idx=0)
        assert resumed.get_seq_length(0) == 200
    finally:
        resumed.close()

    for fn in snap_files:
        assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_before[fn]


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
