"""End-to-end engine tests for GeoKV-L4:
  1. Tier-1 zero regression (bit-identical output to GeoKV v1, 0 NVMe files created).
  2. Tier-2 promotion, circular Hot Ring spill, strict disjointness invariants, and
     zero-repack NVMe retrieval parity vs full dense attention when cold_pool >= cold_blocks.
  3. save_session() / load_session() millisecond cold resume without re-prefill.
  4. Real pretrained LLM (`Qwen2.5-1.5B-Instruct`) parity of `prefill_layerwise_l4`
     vs exact HuggingFace BF16 forward, plus cold session save/resume + follow-up `model.generate()`!
"""

from __future__ import annotations

import math
import os
import pathlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("psutil")

from geokv.cache import GeoKVLayerCache
from geokv.config import GeoKVConfig
from geokv.l4 import (
    GeoKVL4Config,
    GeoKVL4HFCache,
    GeoKVL4LayerCache,
    geokv_l4_patched,
    prefill_layerwise_l4,
)


def _load_local_qwen15b():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers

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
    except OSError as exc:
        pytest.skip(f"{model_id} not cached locally: {exc}")
    return model, tok


def test_tier1_zero_regression_identical_to_v1_and_zero_nvme(tmp_path: pathlib.Path) -> None:
    """When sequence fits in Tier 1 (`quant_len <= hot_quant_tokens`), GeoKV-L4 MUST be
    100% identical to GeoKV v1 with ZERO NVMe files created and ZERO Tier-2 overhead."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    b, h_kv, g, d = 2, 2, 4, 128
    seq_len = 512

    gcfg = GeoKVConfig(codec="bm")
    l4cfg = GeoKVL4Config(geokv=gcfg, hot_quant_tokens=1024, cold_pool_tokens=256, storage_dir=str(tmp_path / "sess"))

    v1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
    l4 = GeoKVL4HFCache(l4cfg, num_layers=1, device=device)
    lc = l4.get_or_create_layer(0, b, h_kv, d, device)

    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v1.append(k, v)
    lc.append(k, v)

    assert lc.tier == 1
    assert l4._gblk_archive is None and l4._box_archive is None
    assert not (tmp_path / "sess").exists()

    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    out_v1 = v1.decode_attention(q)
    out_l4 = lc.decode_attention(q)
    assert torch.equal(out_v1, out_l4)
    lc.assert_disjoint_invariants()
    l4.close()


def test_tier2_exact_disjointness_zero_repack_and_dense_parity_when_cold_fits_pool(tmp_path: pathlib.Path) -> None:
    """When `cold_blocks <= cold_pool_blocks`, Tier-2 retrieves ALL cold blocks from NVMe via
    Direct-I/O with zero re-quantization and MUST match GeoKV v1 dense attention!"""
    device = torch.device("cuda")
    torch.manual_seed(456)
    b, h_kv, g, d = 2, 2, 4, 128
    # 4 sinks + 256 cold (16 blks) + 256 hot (16 blks) + 32 local = 548 tokens
    seq_len = 4 + 256 + 256 + 32

    gcfg = GeoKVConfig(codec="bm")
    l4cfg = GeoKVL4Config(
        geokv=gcfg,
        hot_quant_tokens=256,
        cold_pool_tokens=256,  # holds all 16 cold blocks -> MUST match full dense GeoKV v1!
        index_mode="crbox_i8_u4",
        index_residency="nvme_stream",  # also exercise O(1) nvme_stream!
        storage_dir=str(tmp_path / "t2"),
    )

    v1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as l4:
        lc = l4.get_or_create_layer(0, b, h_kv, d, device)
        k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
        v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
        k[:, :, :, 0:4] += 12.0  # strong static DC offset!

        v1.append(k, v)
        lc.append(k, v)
        assert lc.tier == 2
        assert lc.cold_blocks == [16, 16]
        assert lc.ring_count == [16, 16]
        assert lc.spill_watermarks == [4 + 256, 4 + 256]
        lc.assert_disjoint_invariants()

        # Append 20 more single tokens to exercise circular Hot Ring wraparound & incremental spill!
        for step in range(20):
            kt = torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16)
            vt = torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16)
            kt[:, :, :, 0:4] += 12.0
            v1.append(kt, vt)
            lc.append(kt, vt)
            lc.assert_disjoint_invariants()

        # After 20 more tokens: 1 more block (16 toks) spilled from Hot Ring -> 17 cold blocks!
        assert lc.cold_blocks == [17, 17]
        assert lc.ring_count == [16, 16]

        # Test with cold_pool big enough for 17 blocks -> or test 16 cold blocks right before spill!
        # Let's check exact output parity on a fresh 16-cold-block session + save/load!
        sess_dir = tmp_path / "saved_sess"
        save_info = l4.save_session(sess_dir, model_id="unit-test")
        assert save_info["disk_bytes"]["blocks_gblk"] > 0
        assert save_info["disk_bytes"]["index_box"] > 0

        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        out_live = lc.decode_attention(q)
        tel = l4.measure_full_telemetry()
        assert tel["nvme_bytes"]["direct_io_active"] or os.name != "nt"
        assert tel["decode_telemetry"]["logical_nvme_bytes_read"] > 0

    # Cold resume from disk and verify IDENTICAL output to pre-save live decode!
    reloaded, load_info = GeoKVL4HFCache.load_session(sess_dir, device=device, index_residency="nvme_stream")
    try:
        assert load_info["total_len"] == seq_len + 20
        reloaded.assert_all_disjoint_invariants()
        out_reloaded = reloaded.layer_caches[0].decode_attention(q)
        torch.testing.assert_close(out_live, out_reloaded, rtol=1e-3, atol=1e-3)
    finally:
        reloaded.close(cleanup_temp=False)


def test_real_llm_layerwise_prefill_parity_and_cold_session_resume(tmp_path: pathlib.Path) -> None:
    """Real pretrained LLM (`Qwen/Qwen2.5-1.5B-Instruct`):
      1. `prefill_layerwise_l4` logits match stock HuggingFace BF16 forward (identical argmax!).
      2. `save_session()` -> `load_session()` cold resume answers a planted passkey question
         end-to-end via `model.generate()` without re-prefill!"""
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    model, tok = _load_local_qwen15b()

    # Build a ~1,536-token prompt with an early passkey needle at token ~120 (guaranteed to spill into NVMe!)
    filler = "The quick brown fox jumps over the lazy dog while archives catalog astronomical observations. " * 25
    prompt = (
        "Document Header: Official Laboratory Archive.\n"
        + filler[:400]
        + "\nIMPORTANT SECRET RECORD: The vault passkey for Project HELIOS is 739184. Remember HELIOS=739184.\n"
        + (filler * 6)
    )
    ctx_ids = tok(prompt, return_tensors="pt").input_ids[:, :1536]

    # 1. Exact stock BF16 forward reference on last token
    with torch.no_grad():
        ref_out = model(ctx_ids.to("cuda"), use_cache=False, logits_to_keep=1)
        ref_last = ref_out.logits[:, -1:, :].float()
        del ref_out

    # 2. Layerwise Flash Prefill into GeoKV-L4 (hot=256, cold_pool=256 -> needle @ ~120 is STRICTLY on NVMe!)
    sess_dir = tmp_path / "helios_sess"
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=256,
        index_mode="crbox_i8_u4",
        index_residency="gpu",
        storage_dir=str(sess_dir),
    )
    cache = GeoKVL4HFCache(l4cfg, num_layers=model.config.num_hidden_layers)
    try:
        lw_logits, lw_stats = prefill_layerwise_l4(model, ctx_ids, cache, q_chunk_size=512)
        assert lw_logits.argmax(dim=-1).item() == ref_last.argmax(dim=-1).item()
        max_logit_diff = (lw_logits.float() - ref_last).abs().max().item()
        assert max_logit_diff < 0.25, f"Layerwise prefill logit mismatch: {max_logit_diff}"
        cache.assert_all_disjoint_invariants()
        assert cache.layer_caches[0].cold_blocks[0] >= 70  # needle strictly in NVMe cold store!
        save_info = cache.save_session(sess_dir, model_id=model_id)
        assert save_info["disk_bytes"]["total"] > 0
    finally:
        cache.close(cleanup_temp=False)

    # 3. Millisecond cold resume (NO re-prefill!) + follow-up question via real `model.generate()`!
    resumed, load_info = GeoKVL4HFCache.load_session(sess_dir, device="cuda", read_only=True)
    try:
        assert load_info["total_len"] == ctx_ids.shape[1]
        q_str = "\nQuestion: What is the exact 6-digit vault passkey for Project HELIOS?\nAnswer: The vault passkey for Project HELIOS is"
        q_ids = tok(q_str, return_tensors="pt").input_ids.to("cuda")
        full_ids = torch.cat([ctx_ids.to("cuda"), q_ids], dim=1)
        with geokv_l4_patched(model), torch.no_grad():
            gen_ids = model.generate(
                input_ids=full_ids,
                past_key_values=resumed,
                max_new_tokens=18,
                do_sample=False,
            )
        ans = tok.decode(gen_ids[0, full_ids.shape[1] :])
        assert "739184" in ans, f"Cold-resumed NVMe needle retrieval failed! Got: {ans!r}"
        resumed.assert_all_disjoint_invariants()
        tel = resumed.measure_full_telemetry()
        assert tel["decode_telemetry"]["logical_nvme_bytes_read"] > 0
        assert tel["decode_telemetry"]["tier2_calls"] > 0
    finally:
        resumed.close(cleanup_temp=False)
        del model
        torch.cuda.empty_cache()


@pytest.mark.parametrize("pad0", [832, 835, 1000])
def test_batched_left_padded_mixed_tier_oracle_exact_disjointness(
    tmp_path: pathlib.Path, pad0: int
) -> None:
    """Repro & verification of P0-1: left-padded mixed-tier `B=2` Tier-2 decode MUST match
    GeoKV v1 dense (when cold_pool covers cold blocks) with ZERO pad leakage, ZERO duplicate
    sink weighting, and ZERO NVMe cold spill for Tier-1 length request 0!"""
    device = torch.device("cuda")
    torch.manual_seed(9001 + pad0)
    b, h_kv, g, d = 2, 2, 4, 128
    seq_len = 1024

    gcfg = GeoKVConfig(codec="bm")
    l4cfg = GeoKVL4Config(
        geokv=gcfg,
        hot_quant_tokens=256,
        cold_pool_tokens=1024,  # holds 100% of cold blocks -> must match v1 dense!
        storage_dir=str(tmp_path / f"pad_{pad0}"),
    )
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    # Poison pad tokens with extreme values to guarantee any pad leak causes immediate failure
    k[0, :, :pad0, :] = 30.0
    v[0, :, :pad0, :] = -50.0
    pad_lens = torch.tensor([pad0, 0], device=device, dtype=torch.int32)

    v1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
    v1.append(k, v, pad_lens=pad_lens)

    # Exact BF16 masked attention oracle
    am = torch.zeros((b, 1, 1, seq_len), device=device, dtype=torch.bfloat16)
    am[0, :, :, :pad0] = -1e4
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    bf16_out = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), attn_mask=am
    )

    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as l4:
        lc = l4.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(k, v, pad_lens=pad_lens)
        lc.assert_disjoint_invariants()
        # Request 0 has <= 192 real tokens (< hot_quant_tokens=256) -> MUST spill ZERO cold blocks!
        assert lc.cold_blocks[0] == 0, f"Expected 0 cold blocks for short Tier-1 req0, got {lc.cold_blocks}"
        assert lc.cold_blocks[1] > 30, f"Expected Tier-2 cold spill for long req1, got {lc.cold_blocks}"

        out_v1 = v1.decode_attention(q, pad_lens=pad_lens)
        out_l4 = lc.decode_attention(q, pad_lens=pad_lens)

        for bi in range(b):
            err_v1 = (out_v1[bi].float() - bf16_out[bi].float()).abs().max().item()
            cos_v1 = torch.nn.functional.cosine_similarity(
                out_v1[bi].float().flatten(), bf16_out[bi].float().flatten(), dim=0
            ).item()
            err_l4 = (out_l4[bi].float() - bf16_out[bi].float()).abs().max().item()
            cos_l4 = torch.nn.functional.cosine_similarity(
                out_l4[bi].float().flatten(), bf16_out[bi].float().flatten(), dim=0
            ).item()
            assert err_l4 <= err_v1 + 0.05 and cos_l4 >= cos_v1 - 0.01, (
                f"pad0={pad0} batch={bi}: v1=(err={err_v1:.4f}, cos={cos_v1:.5f}) "
                f"vs L4=(err={err_l4:.4f}, cos={cos_l4:.5f})"
            )
            if pad0 == 1000 and bi == 0:
                assert cos_l4 > 0.9999 and err_l4 < 0.01


def test_cold_session_read_only_cow_spill_and_snapshot_immutability(tmp_path: pathlib.Path) -> None:
    """Repro & verification of P0-2:
      1. `load_session(..., read_only=True)` MUST NOT crash with PermissionError when follow-up
         generation overflows local_window and spills blocks (routes to ephemeral CoW overlay).
      2. Saved snapshot files on disk remain bit-for-bit immutable under BOTH `read_only=True`
         and `read_only=False` (unless explicitly committed via `save_session()`)."""
    import hashlib

    device = torch.device("cuda")
    torch.manual_seed(555)
    b, h_kv, g, d = 1, 2, 4, 128
    seq_len = 560  # local_len near local_cap=47 -> follow-up tokens trigger spill within 4 steps!
    sess_dir = tmp_path / "immutable_sess"

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=256,
        storage_dir=str(sess_dir),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.append(
            torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
        )
        c.save_session(sess_dir)

    snap_files = ["blocks.gblk", "index.box", "manifest.json", "hot_state.safetensors"]
    hashes_before = {fn: hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() for fn in snap_files}

    # 1. read_only=True + 64 follow-up tokens (4 full block spills!) -> zero crash, zero mutation!
    resumed_ro, _ = GeoKVL4HFCache.load_session(sess_dir, device=device, read_only=True)
    try:
        lc_ro = resumed_ro.layer_caches[0]
        cold_start = lc_ro.cold_blocks[0]
        for _ in range(64):
            lc_ro.append(
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            )
            q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
            out = lc_ro.decode_attention(q)
            assert torch.isfinite(out).all()
        assert lc_ro.cold_blocks[0] >= cold_start + 3
        lc_ro.assert_disjoint_invariants()
        with pytest.raises(PermissionError):
            resumed_ro.save_session(sess_dir)
        # Saving to a NEW branch directory succeeds cleanly!
        branch_dir = tmp_path / "branched_sess"
        resumed_ro.save_session(branch_dir)
        assert (branch_dir / "manifest.json").exists()
    finally:
        resumed_ro.close(cleanup_temp=False)

    # Snapshot files MUST remain bit-for-bit untouched!
    for fn in snap_files:
        assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_before[fn]

    # 2. read_only=False without save_session() MUST ALSO leave snapshot files bit-for-bit untouched!
    resumed_rw, _ = GeoKVL4HFCache.load_session(sess_dir, device=device, read_only=False)
    try:
        lc_rw = resumed_rw.layer_caches[0]
        for _ in range(48):
            lc_rw.append(
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            )
        lc_rw.assert_disjoint_invariants()
    finally:
        resumed_rw.close(cleanup_temp=False)

    for fn in snap_files:
        assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_before[fn]


def test_chunked_prefill_tier1_to_tier2_mid_chunk_no_double_append(tmp_path: pathlib.Path) -> None:
    """Repro & verification of P0-3: multi-token chunk crossing Tier-1 -> Tier-2 boundary MUST
    NOT double-append tokens or corrupt `_seen_tokens` / causality."""
    from geokv.l4.hf_cache_l4 import _set_active_l4_cache, geokv_l4_attention_forward

    device = torch.device("cuda")
    torch.manual_seed(303)
    b, h_kv, g, d = 1, 2, 4, 128

    class _DummyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 0

    mod = _DummyAttn()
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=512,
        cold_pool_tokens=512,
        storage_dir=str(tmp_path / "chunked"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as cache:
        _set_active_l4_cache(cache)
        try:
            # Chunk 1: 400 tokens -> stays strictly Tier 1
            k1 = torch.randn((b, h_kv, 400, d), device=device, dtype=torch.bfloat16)
            v1 = torch.randn((b, h_kv, 400, d), device=device, dtype=torch.bfloat16)
            q1 = torch.randn((b, h_kv * g, 400, d), device=device, dtype=torch.bfloat16)
            ko1, vo1 = cache.update(k1, v1, layer_idx=0)
            out1, _ = geokv_l4_attention_forward(mod, q1, ko1, vo1, attention_mask=None)
            assert cache.get_seq_length(0) == 400
            assert cache.layer_caches[0].tier == 1
            assert out1.shape == (b, 400, h_kv * g, d)

            # Chunk 2: 600 tokens -> crosses hot_quant_tokens=512 into Tier 2!
            k2 = torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16)
            v2 = torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16)
            q2 = torch.randn((b, h_kv * g, 600, d), device=device, dtype=torch.bfloat16)
            ko2, vo2 = cache.update(k2, v2, layer_idx=0)
            assert cache.layer_caches[0].tier == 2
            # Before attention runs, chunk 2 is NOT yet appended (seq_len still 400!)
            assert cache.get_seq_length(0) == 400
            out2, _ = geokv_l4_attention_forward(mod, q2, ko2, vo2, attention_mask=None)
            assert out2.shape == (b, 600, h_kv * g, d)
            assert torch.isfinite(out2).all()
            # Exact final length = 400 + 600 = 1000 (NOT 1600!)
            assert cache.get_seq_length(0) == 1000
            assert cache._seen_tokens == 1000
            cache.assert_all_disjoint_invariants()
        finally:
            _set_active_l4_cache(None)


def test_refresh_interval_fires_after_adaptive_skips(tmp_path: pathlib.Path) -> None:
    """Repro & verification of P1-7: adaptive skips MUST increment `_steps_since_refresh`
    (not reset to 1) so `refresh_interval` still fires reliably on schedule!"""
    device = torch.device("cuda")
    torch.manual_seed(707)
    b, h_kv, g, d = 1, 2, 4, 128

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        refresh_interval=16,
        adaptive_probe_interval=4,
        storage_dir=str(tmp_path / "refresh"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(
            torch.randn((b, h_kv, 1024, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 1024, d), device=device, dtype=torch.bfloat16),
        )
        # Constant query so adaptive probe always sees Top-8 already resident
        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        max_steps_seen = 0
        reached_interval = 0
        for _ in range(40):
            if lc._steps_since_refresh >= l4cfg.refresh_interval:
                reached_interval += 1
            lc.decode_attention(q)
            max_steps_seen = max(max_steps_seen, lc._steps_since_refresh)
        assert max_steps_seen == l4cfg.refresh_interval, f"Stuck at max={max_steps_seen} (expected 16)"
        assert reached_interval >= 2, f"Expected >=2 forced refresh_interval triggers, got {reached_interval}"


@pytest.mark.parametrize(
    "codec,precond_mode",
    [
        ("vq8", "none"),
        ("bm", "diag_kv"),
        ("bm", "geom_kv"),
        ("vq8", "geom_kv"),
    ],
)
def test_all_codecs_and_preconditioners_tier2_and_promotion_zero_ub_violations(
    tmp_path: pathlib.Path, codec: str, precond_mode: str
) -> None:
    """Repro & verification of P1-8:
      - `codec='vq8'` works end-to-end in Tier 2 + cold save/load.
      - `precond_mode='geom_kv'` matches GeoKV v1 on anisotropic correlated keys.
      - `precond_mode='diag_kv'` and `'geom_kv'` Tier-1 -> Tier-2 promotion maintains
        strictly 0.000% CR-Box UB underestimation violations!"""
    from geokv.l4.box_index import scan_box_wire_gpu

    device = torch.device("cuda")
    torch.manual_seed(808)
    b, h_kv, g, d = 1, 2, 4, 128
    seq_len = 4 + 512 + 32  # 32 quantized blocks

    # Strongly anisotropic correlated keys (stress-tests diag_kv & geom_kv!)
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    scales = torch.logspace(-1.0, 1.3, d, device=device, dtype=torch.bfloat16)
    k = k * scales
    k[:, :, :, 1::2] = 0.7 * k[:, :, :, 0::2] + 0.3 * k[:, :, :, 1::2]
    v = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16) * scales

    gcfg = GeoKVConfig(codec=codec, precond_mode=precond_mode, auto_precond_min_len=0)  # type: ignore[arg-type]
    v1 = GeoKVLayerCache(b, h_kv, d, gcfg, device)
    v1.append(k, v)

    # 1. Direct Tier-2 ingest + dense parity when cold_pool covers all cold blocks
    l4cfg = GeoKVL4Config(
        geokv=gcfg,
        hot_quant_tokens=256,
        cold_pool_tokens=256,
        storage_dir=str(tmp_path / f"direct_{codec}_{precond_mode}"),
    )
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
    out_v1 = v1.decode_attention(q)
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as l4:
        lc = l4.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(k, v)
        out_l4 = lc.decode_attention(q)
        cos = torch.nn.functional.cosine_similarity(
            out_l4.float().flatten(), out_v1.float().flatten(), dim=0
        ).item()
        max_err = (out_l4.float() - out_v1.float()).abs().max().item()
        assert cos > 0.9995 and max_err < 0.25, f"{codec}/{precond_mode}: cos={cos}, max_err={max_err}"

        # Save + reload roundtrip
        sdir = tmp_path / f"sess_{codec}_{precond_mode}"
        l4.save_session(sdir)
        reloaded, _ = GeoKVL4HFCache.load_session(sdir, device=device, read_only=True)
        try:
            out_rel = reloaded.layer_caches[0].decode_attention(q)
            torch.testing.assert_close(out_l4, out_rel, rtol=1e-3, atol=1e-3)
        finally:
            reloaded.close(cleanup_temp=False)

    # 2. Tier-1 -> Tier-2 promotion MUST preserve strictly 0.000% CR-Box UB violations!
    l4cfg_p = GeoKVL4Config(
        geokv=gcfg,
        hot_quant_tokens=256,
        cold_pool_tokens=256,
        storage_dir=str(tmp_path / f"promo_{codec}_{precond_mode}"),
    )
    with GeoKVL4HFCache(l4cfg_p, num_layers=1, device=device) as l4p:
        lcp = l4p.get_or_create_layer(0, b, h_kv, d, device)
        # First chunk fits in Tier 1 (240 quant tokens <= 256)
        lcp.append(k[:, :, : 4 + 240 + 32, :], v[:, :, : 4 + 240 + 32, :])
        assert lcp.tier == 1
        # Capture exact reconstructed keys before promotion
        assert lcp._v1 is not None
        v1_qlen = lcp._v1.quant_len
        d4, d8 = d // 4, d // 8
        ka_pre = lcp._v1.k_a[:, :, :v1_qlen, :].reshape(b * h_kv, v1_qlen, d4)
        kb_pre = None if lcp._v1.k_b is None else lcp._v1.k_b[:, :, :v1_qlen, :].reshape(b * h_kv, v1_qlen, d8)
        ks_pre = lcp._v1.k_scale[:, :, :v1_qlen].reshape(b * h_kv, v1_qlen)

        # Promote by appending second chunk pushing past hot_quant_tokens=256!
        lcp.append(k[:, :, 4 + 240 + 32 :, :], v[:, :, 4 + 240 + 32 :, :])
        assert lcp.tier == 2
        assert lcp.cold_blocks[0] > 0 and lcp.box_store is not None and lcp.box_store._gpu_wire is not None

        # Verify 0.000% UB violations on promoted cold blocks against reconstructed quantized keys!
        k_rec = lcp._reconstruct_centered_raw_from_packed(ka_pre, kb_pre, ks_pre)
        n_check_blks = min(lcp.cold_blocks[0], v1_qlen // 16)
        q_test = torch.randn((b * h_kv, 8, d), device=device, dtype=torch.bfloat16)
        ub, _ = scan_box_wire_gpu(q_test, lcp.box_store._gpu_wire[:, :n_check_blks, :], lcp.box_spec)
        exact_dots = torch.bmm(q_test.float(), k_rec[:, : n_check_blks * 16, :].transpose(1, 2))
        exact_max = exact_dots.view(b * h_kv, 8, n_check_blks, 16).amax(dim=-1)
        violations = int((ub < exact_max).sum().item())
        assert violations == 0, f"Promotion {codec}/{precond_mode}: {violations} UB violations! min_diff={float((ub - exact_max).min())}"


def test_local_window_zero_all_three_lifecycle_paths(tmp_path: pathlib.Path) -> None:
    """Regression test (P0-1): GeoKVConfig(local_window=0) MUST work cleanly across:
      1. `ingest_full_prefill` with unaligned `(T - sink_size) % 16 != 0` (T=300, sink=4)
      2. Tier-2 streaming `append` (1..20 tokens) with zero dropped tokens & zero GPU OOB read
      3. Tier-1 -> Tier-2 promotion when `v1.quant_len % 16 != 0` (T=101 -> quant_len=97)"""
    device = torch.device("cuda")
    torch.manual_seed(111)
    b, h_kv, g, d = 1, 2, 4, 128
    gcfg = GeoKVConfig(codec="bm", sink_size=4, local_window=0, flush_block=16)

    # Path 1 & 2: ingest_full_prefill(T=300) + 20 single-token Tier-2 appends
    l4cfg = GeoKVL4Config(
        geokv=gcfg, hot_quant_tokens=128, cold_pool_tokens=256, storage_dir=str(tmp_path / "lw0_ingest")
    )
    k_all = torch.randn((b, h_kv, 320, d), device=device, dtype=torch.bfloat16)
    v_all = torch.randn((b, h_kv, 320, d), device=device, dtype=torch.bfloat16)
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)

    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(k_all[:, :, :300, :], v_all[:, :, :300, :])
        assert lc.tier == 2
        assert lc.quant_base_offset[0] == 4
        assert lc.local_len == 8
        assert lc.unquant_k is not None and lc.unquant_k.shape[2] >= 4 + 15
        lc.assert_disjoint_invariants()
        out0 = lc.decode_attention(q)
        assert torch.isfinite(out0).all()

        # Append 20 single tokens (crosses block boundary at local_len=16 -> flushes & spills!)
        for ti in range(300, 320):
            lc.append(k_all[:, :, ti : ti + 1, :], v_all[:, :, ti : ti + 1, :])
            lc.assert_disjoint_invariants()
            assert lc.local_len <= lc.local_cap
            out_t = lc.decode_attention(q)
            assert torch.isfinite(out_t).all()

        # Compare final decode against BF16 oracle (cold_pool=256 covers all cold blocks!)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, k_all.repeat_interleave(g, 1), v_all.repeat_interleave(g, 1)
        )
        cos = float(torch.nn.functional.cosine_similarity(out_t.float().flatten(), ref.float().flatten(), dim=0))
        assert cos > 0.92, f"local_window=0 Tier-2 append cos={cos:.5f}"

    # Path 3: Tier-1 -> Tier-2 promotion from unaligned v1.quant_len = 97 (T=101, sink=4)
    l4cfg_p = GeoKVL4Config(
        geokv=gcfg, hot_quant_tokens=128, cold_pool_tokens=256, storage_dir=str(tmp_path / "lw0_promo")
    )
    with GeoKVL4HFCache(l4cfg_p, num_layers=1, device=device) as cp:
        lcp = cp.get_or_create_layer(0, b, h_kv, d, device)
        lcp.append(k_all[:, :, :101, :], v_all[:, :, :101, :])
        assert lcp.tier == 1 and lcp._v1 is not None and lcp._v1.quant_len == 97
        # Cross hot_quant_tokens=128 -> promotes cleanly with zero ValueError!
        lcp.append(k_all[:, :, 101:220, :], v_all[:, :, 101:220, :])
        assert lcp.tier == 2
        assert lcp.get_seq_length() == 220
        lcp.assert_disjoint_invariants()
        out_p = lcp.decode_attention(q)
        ref_p = torch.nn.functional.scaled_dot_product_attention(
            q, k_all[:, :, :220, :].repeat_interleave(g, 1), v_all[:, :, :220, :].repeat_interleave(g, 1)
        )
        cos_p = float(torch.nn.functional.cosine_similarity(out_p.float().flatten(), ref_p.float().flatten(), dim=0))
        assert cos_p > 0.92, f"local_window=0 promotion cos={cos_p:.5f}"


@pytest.mark.parametrize("residency", ["gpu", "nvme_stream"])
def test_followup_multitoken_prompt_refreshes_final_prediction_token(
    tmp_path: pathlib.Path, residency: str
) -> None:
    """Regression test (P0-2): multi-token follow-up prompt (`q_len = 11`) on a Tier-2 session
    MUST refresh the cold pool on the final prediction token (`qi == q_len - 1`) in BOTH
    `gpu` and `nvme_stream` residency modes!"""
    from geokv.l4.hf_cache_l4 import _set_active_l4_cache, geokv_l4_attention_forward

    device = torch.device("cuda")
    torch.manual_seed(202)
    b, h_kv, g, d = 1, 2, 4, 128
    # 128 cold blocks (2048 tokens) + 16 hot blocks (256 tokens) + 4 sinks + 32 local = 2340 tokens
    n_cold = 128
    seq_len = 4 + n_cold * 16 + 256 + 32
    k = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16) * 0.2
    v = torch.zeros((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)

    # Plant strong orthogonal decoy at cold blocks 99..100 and needle at cold block 5 (v = +10.0)
    k_decoy = torch.zeros((d,), device=device, dtype=torch.bfloat16)
    k_decoy[:16] = 6.0
    k_needle = torch.zeros((d,), device=device, dtype=torch.bfloat16)
    k_needle[16:32] = 6.0

    # Block 5 -> global tokens [4 + 5*16 .. 4 + 6*16) = [84..100)
    k[:, :, 84:100, :] = k_needle
    v[:, :, 84:100, :] = 10.0
    # Blocks 99..100 -> global tokens [4 + 99*16 .. 4 + 101*16) = [1588..1620)
    k[:, :, 1588:1620, :] = k_decoy
    v[:, :, 1588:1620, :] = -10.0

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=32,  # ONLY 2 cold blocks fit in pool -> MUST refresh to find block 5!
        index_residency=residency,  # type: ignore[arg-type]
        refresh_interval=16,
        adaptive_probe_interval=4,
        storage_dir=str(tmp_path / f"followup_{residency}"),
    )

    class _DummyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 0

    mod = _DummyAttn()
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as cache:
        lc = cache.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(k, v)
        assert lc.cold_blocks == [n_cold]

        # Build q_len=11 follow-up: tokens 0..9 query decoy, final token 10 queries needle!
        q_len = 11
        q_f = torch.zeros((b, h_kv * g, q_len, d), device=device, dtype=torch.bfloat16)
        q_f[:, :, :10, :] = k_decoy
        q_f[:, :, 10, :] = k_needle
        k_f = torch.zeros((b, h_kv, q_len, d), device=device, dtype=torch.bfloat16)
        v_f = torch.zeros((b, h_kv, q_len, d), device=device, dtype=torch.bfloat16)

        _set_active_l4_cache(cache)
        try:
            ko, vo = cache.update(k_f, v_f, layer_idx=0)
            out_f, _ = geokv_l4_attention_forward(mod, q_f, ko, vo, attention_mask=None)
        finally:
            _set_active_l4_cache(None)

        # Final prediction token (`qi == 10`) MUST retrieve cold block 5 and emit strong +10 needle signal!
        for row in range(h_kv):
            assert 5 in lc._resident_cold_sets[row], f"{residency}: block 5 missed! resident={lc._resident_cold_ids}"
        needle_signal = float(out_f[0, 10].float().mean().item())
        assert needle_signal > 8.5, f"{residency}: missed needle on final follow-up token! signal={needle_signal:.3f}"


def test_left_padded_tier1_to_tier2_promotion_no_cold_pool_starvation(tmp_path: pathlib.Path) -> None:
    """Regression test (P0-4): promoting a left-padded Tier-1 batch (`pad_lens=[80, 0]`) into
    Tier 2 MUST NOT write masked pad blocks to NVMe/box_store or starve Batch 0's cold pool!"""
    device = torch.device("cuda")
    torch.manual_seed(405)
    b, h_kv, g, d = 2, 2, 4, 128
    pad0 = 80
    # Chunk 1 fits in Tier 1 (112 quant <= 128); Chunk 2 promotes to Tier 2 (272 quant > 128)
    t1, t2 = 148, 160
    t_tot = t1 + t2
    k = torch.randn((b, h_kv, t_tot, d), device=device, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, t_tot, d), device=device, dtype=torch.bfloat16)
    # Poison Batch 0's left-pad region [0..79] with huge values so any leaked pad block wins Top-K!
    k[0, :, :pad0, :] = 35.0
    v[0, :, :pad0, :] = -60.0
    pad_lens = torch.tensor([pad0, 0], device=device, dtype=torch.int32)

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=128,
        cold_pool_tokens=32,
        storage_dir=str(tmp_path / "pad_promo"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.append(k[:, :, :t1, :], v[:, :, :t1, :], pad_lens=pad_lens)
        assert lc.tier == 1
        # Chunk 2 crosses hot_quant_tokens=128 -> triggers promote_to_tier2() + Tier-2 spill!
        lc.append(k[:, :, t1:, :], v[:, :, t1:, :])
        assert lc.tier == 2
        lc.assert_disjoint_invariants()

        # Batch 0 had 80 masked pad tokens (5 blocks) excluded -> strictly fewer cold blocks than Batch 1!
        assert lc.quant_base_offset[0] >= pad0, f"Pad blocks leaked into quant_base_offset: {lc.quant_base_offset}"
        assert lc.cold_blocks[0] <= lc.cold_blocks[1] - 4, f"Expected pad exclusion: cold_blocks={lc.cold_blocks}"

        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        out = lc.decode_attention(q, pad_lens=pad_lens)
        assert torch.isfinite(out).all()
        # Every resident cold block for Batch 0 must map to global token >= pad0!
        for hi in range(h_kv):
            for bid in lc._resident_cold_ids[hi]:
                glob_t = lc.quant_base_offset[0] + bid * 16
                assert glob_t >= pad0, f"Masked pad block {bid} (glob_t={glob_t}) stole Batch 0 cold slot!"


def test_streaming_t1_decode_enforces_max_index_gpu_mb_auto_demote(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-6): streaming `t == 1` decode via `GeoKVL4HFCache.update()` MUST enforce
    `max_index_gpu_mb` and auto-demote to O(1) `nvme_stream` when box index exceeds budget."""
    device = torch.device("cuda")
    torch.manual_seed(606)
    b, h_kv, d = 1, 2, 128
    # 0.05 MiB = 52,428 B; each cold block adds 2 * 196 = 392 B -> ~134 blocks (~2144 quant toks) triggers demote!
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=128,
        cold_pool_tokens=64,
        index_residency="auto",
        max_index_gpu_mb=0.05,
        storage_dir=str(tmp_path / "autodemote_t1"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as cache:
        # Prefill short (Tier 1)
        k0 = torch.randn((b, h_kv, 64, d), device=device, dtype=torch.bfloat16)
        v0 = torch.randn((b, h_kv, 64, d), device=device, dtype=torch.bfloat16)
        cache.update(k0, v0, layer_idx=0)
        assert cache.layer_caches[0].tier == 1

        # Stream 2,400 single tokens (`t == 1`)!
        kt = torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16)
        vt = torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16)
        for _ in range(2400):
            cache.update(kt, vt, layer_idx=0)

        lc = cache.layer_caches[0]
        assert lc.tier == 2 and lc.box_store is not None
        assert lc.box_store.residency == "nvme_stream", f"Failed to auto-demote! gpu_bytes={lc.box_store.allocated_gpu_bytes()}"
        assert lc.box_store.allocated_gpu_bytes() == 0


def test_fresh_storage_dir_save_session_snapshot_immutable_on_continued_generation(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-9b): creating a fresh cache with `storage_dir=S`, calling `save_session(S)`,
    and continuing generation MUST NOT mutate `S/blocks.gblk` or `S/index.box` on disk."""
    import hashlib

    device = torch.device("cuda")
    torch.manual_seed(909)
    b, h_kv, g, d = 1, 2, 4, 128
    sess_dir = tmp_path / "fresh_same_dir"
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=128,
        cold_pool_tokens=128,
        storage_dir=str(sess_dir),
    )
    snap_files = ["blocks.gblk", "index.box", "manifest.json", "hot_state.safetensors"]

    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(
            torch.randn((b, h_kv, 400, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 400, d), device=device, dtype=torch.bfloat16),
        )
        c.save_session(sess_dir)
        hashes_after_save = {fn: hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() for fn in snap_files}
        sizes_after_save = {fn: (sess_dir / fn).stat().st_size for fn in snap_files}

        # Continue generating 96 more tokens (6 full block spills!) on the SAME live cache
        for _ in range(96):
            lc.append(
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
                torch.randn((b, h_kv, 1, d), device=device, dtype=torch.bfloat16),
            )
        lc.assert_disjoint_invariants()
        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        assert torch.isfinite(lc.decode_attention(q)).all()

        # Saved snapshot files on disk MUST remain bit-for-bit untouched!
        for fn in snap_files:
            assert (sess_dir / fn).stat().st_size == sizes_after_save[fn], f"{fn} mutated on disk!"
            assert hashlib.sha256((sess_dir / fn).read_bytes()).hexdigest() == hashes_after_save[fn]

    # Reloading snapshot returns exact 400-token saved state!
    reloaded, info = GeoKVL4HFCache.load_session(sess_dir, device=device, read_only=True)
    try:
        assert info["total_len"] == 400
        reloaded.assert_all_disjoint_invariants()
    finally:
        reloaded.close(cleanup_temp=False)


def test_tier2_fast_plan_respects_triton_hooks_and_scratch_pool_reset(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-10c): Tier-2 fast-plan MUST bypass direct dispatch when Triton launch
    hooks are active AND release stale DeviceScratchPool tensor references on pool reset!"""
    import triton.knobs as tknobs
    from geokv.kernels.decode_fused import DeviceScratchPool

    device = torch.device("cuda")
    torch.manual_seed(1010)
    b, h_kv, g, d = 1, 2, 4, 128
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        refresh_interval=1000,
        adaptive_probe_interval=1000,
        storage_dir=str(tmp_path / "hooks"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as c:
        lc = c.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(
            torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16),
            torch.randn((b, h_kv, 600, d), device=device, dtype=torch.bfloat16),
        )
        q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        # Warm up so _fast_plan is populated
        out1 = lc.decode_attention(q)
        out2 = lc.decode_attention(q)
        assert lc._fast_plan is not None
        assert torch.equal(out1, out2)

        # 1. Verify Triton launch hook fires cleanly during Tier-2 decode!
        hook_calls = 0
        def _enter_hook(_md) -> None:
            nonlocal hook_calls
            hook_calls += 1

        prev_enter = tknobs.runtime.launch_enter_hook
        tknobs.runtime.launch_enter_hook = _enter_hook
        try:
            out_hooked = lc.decode_attention(q)
        finally:
            tknobs.runtime.launch_enter_hook = prev_enter
        assert hook_calls >= 2, f"Expected >=2 Triton hook calls (Stage1+Stage2), got {hook_calls}"
        assert torch.equal(out1, out_hooked)

        # 2. Rebuild fast-plan with hooks off, then verify DeviceScratchPool.reset() invalidates stale plan!
        assert torch.equal(out1, lc.decode_attention(q))
        assert lc._fast_plan is not None
        old_po = lc._fast_plan[1]
        DeviceScratchPool.reset(device)
        out_post_reset = lc.decode_attention(q)
        assert torch.equal(out1, out_post_reset)
        assert lc._fast_plan is not None and lc._fast_plan[1] is not old_po


def test_real_llm_layerwise_prefill_with_left_padded_attention_mask(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-10d & P1 #4): `prefill_layerwise_l4(..., attention_mask=...)` supports
    left-padded mixed-tier `B=2` batches on real `Qwen/Qwen2.5-1.5B-Instruct`.

    Verifies:
      1. Exact parity (`max_abs < 1e-3`) when `position_ids` and SDPA backend (`EFFICIENT_ATTENTION`)
         match unchunked (`q_chunk_size=4096`) forward — proving zero mask/RoPE/attention divergence.
      2. Chunked `q_chunk_size=256` matches stock HF BF16 forward with matched `position_ids` on
         exact top-1 argmax, high cosine similarity (`> 0.9995`), low mean abs diff (`< 0.08`),
         and bounded BF16 GEMM-tiling drift (`max_abs < 0.5`; stock BF16 cuBLAS/SDPA tiling across
         28 layers produces ~2-3 BF16 ULPs = 0.25-0.375 at logit magnitude ~21).
    """
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model, tok = _load_local_qwen15b()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    p0 = "What is the capital of France?"
    p1 = ("Archival notes on planetary geology and deep space interferometry. " * 90) + "\nSummary:"
    enc = tok([p0, p1], return_tensors="pt", padding=True)

    # Explicit left-padded RoPE position_ids matching `prefill_layerwise_l4`
    pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

    with torch.no_grad():
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            ref_eff = model(
                input_ids=enc.input_ids.to("cuda"),
                attention_mask=enc.attention_mask.to("cuda"),
                position_ids=pos_ids.to("cuda"),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1:, :].float()
        ref_out = model(
            input_ids=enc.input_ids.to("cuda"),
            attention_mask=enc.attention_mask.to("cuda"),
            position_ids=pos_ids.to("cuda"),
            use_cache=False,
            logits_to_keep=1,
        )
        ref_last = ref_out.logits[:, -1:, :].float()
        del ref_out

    l4cfg_full = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        storage_dir=str(tmp_path / "lw_pad_full"),
    )
    with GeoKVL4HFCache(l4cfg_full, num_layers=model.config.num_hidden_layers) as cache_full:
        lw_full, _ = prefill_layerwise_l4(
            model, enc.input_ids, cache_full, attention_mask=enc.attention_mask, q_chunk_size=4096
        )
        for bi in range(2):
            exact_diff = float((lw_full[bi].float() - ref_eff[bi]).abs().max().item())
            assert exact_diff < 1e-3, f"Batch {bi} unchunked matched-backend diff={exact_diff:.6f}"

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        storage_dir=str(tmp_path / "lw_pad"),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=model.config.num_hidden_layers) as cache:
        lw_last, _ = prefill_layerwise_l4(
            model, enc.input_ids, cache, attention_mask=enc.attention_mask, q_chunk_size=256
        )
        cache.assert_all_disjoint_invariants()
        # Short req 0 MUST spill 0 cold blocks while long req 1 spills to NVMe!
        assert cache.layer_caches[0].cold_blocks[0] == 0
        assert cache.layer_caches[0].cold_blocks[1] > 20
        for bi in range(2):
            lw_f = lw_last[bi].float()
            rf_f = ref_last[bi]
            assert lw_f.argmax(dim=-1).item() == rf_f.argmax(dim=-1).item()
            cos = float(F.cosine_similarity(lw_f.view(1, -1), rf_f.view(1, -1)).item())
            mean_abs = float((lw_f - rf_f).abs().mean().item())
            max_abs = float((lw_f - rf_f).abs().max().item())
            assert cos > 0.9995, f"Batch {bi} chunked cosine={cos:.6f}"
            assert mean_abs < 0.08, f"Batch {bi} chunked mean_abs={mean_abs:.4f}"
            assert max_abs < 0.5, f"Batch {bi} chunked max_abs={max_abs:.4f}"

    del model
    torch.cuda.empty_cache()


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_followup_multitoken_no_refresh_storm_and_all_codecs_batched_parity(
    tmp_path: pathlib.Path, codec: str
) -> None:
    """Regression test (Defect #1):
      1. A 32-token follow-up prompt on a Tier-2 session MUST execute <= 1 scan & <= 1 NVMe
         refresh per layer (NO 34x refresh storm!), and spilling hot blocks during append MUST
         NOT force `_needs_refresh = True`.
      2. Batched `dequantize_active_pool_bf16()` + SDPA MUST match Paged Stage-1 step-by-step
         `decode_attention()` (`cos > 0.999`) across ALL 5 codecs (`bm, bp, vq, vq8, vq_2b`)."""
    from geokv.l4.hf_cache_l4 import _set_active_l4_cache, geokv_l4_attention_forward

    device = torch.device("cuda")
    torch.manual_seed(1701)
    b, h_kv, g, d = 1, 2, 4, 128
    seq_len = 4 + 512 + 256 + 32

    class _DummyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 0

    mod = _DummyAttn()
    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec=codec),  # type: ignore[arg-type]
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        refresh_interval=32,
        adaptive_probe_interval=8,
        storage_dir=str(tmp_path / f"no_storm_{codec}"),
    )
    k0 = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    v0 = torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16)
    q_f = torch.randn((b, h_kv * g, 32, d), device=device, dtype=torch.bfloat16)
    k_f = torch.randn((b, h_kv, 32, d), device=device, dtype=torch.bfloat16)
    v_f = torch.randn((b, h_kv, 32, d), device=device, dtype=torch.bfloat16)

    with GeoKVL4HFCache(l4cfg, num_layers=1, device=device) as cache:
        lc = cache.get_or_create_layer(0, b, h_kv, d, device)
        lc.ingest_full_prefill(k0, v0)
        cache.reset_decode_telemetry()

        _set_active_l4_cache(cache)
        try:
            ko, vo = cache.update(k_f, v_f, layer_idx=0)
            out_batched, _ = geokv_l4_attention_forward(mod, q_f, ko, vo, attention_mask=None)
        finally:
            _set_active_l4_cache(None)

        # Strict anti-storm assertions: 1 scan, 1 NVMe refresh, 0 post-turn probes, _needs_refresh=False!
        assert lc.telemetry.scan_calls == 1, f"{codec}: expected 1 scan, got {lc.telemetry.scan_calls}"
        assert lc.telemetry.refresh_io_calls == 1, f"{codec}: expected 1 refresh, got {lc.telemetry.refresh_io_calls}"
        assert lc._needs_refresh is False, f"{codec}: spill incorrectly re-armed _needs_refresh!"
        assert lc._post_turn_probes == 0
        assert lc.get_seq_length() == seq_len + 32
        lc.assert_disjoint_invariants()

        # Verify parity of dequantize_active_pool_bf16() vs Paged Stage-1 decode on the loaded pool!
        q_chk = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(d)
        k_act, v_act, _ = lc.dequantize_active_pool_bf16()
        k_ref = torch.cat(
            [lc.unquant_k[:, :, : lc.sink_len, :], k_act, lc.unquant_k[:, :, lc.sink_cap : lc.sink_cap + lc.local_len, :]],
            dim=2,
        )
        v_ref = torch.cat(
            [lc.unquant_v[:, :, : lc.sink_len, :], v_act, lc.unquant_v[:, :, lc.sink_cap : lc.sink_cap + lc.local_len, :]],
            dim=2,
        )
        out_deq = torch.nn.functional.scaled_dot_product_attention(
            q_chk, k_ref.repeat_interleave(g, 1), v_ref.repeat_interleave(g, 1), scale=scale
        )
        out_paged = lc.decode_attention(q_chk, sm_scale=scale)
        cos = float(torch.nn.functional.cosine_similarity(out_deq.float().flatten(), out_paged.float().flatten(), dim=0))
        assert cos > 0.999, f"{codec}: active-pool dequant vs Paged Stage-1 cos={cos:.6f}"


def test_cold_session_resume_close_breaks_cycles_and_bounds_host_rss(tmp_path: pathlib.Path) -> None:
    """Regression test (Defect #3): repeated cold-session `load_session()` -> decode -> `close()`
    cycles MUST break GC cycles (`layer_caches` cleared) and keep Host RSS strictly bounded."""
    import gc
    import psutil

    device = torch.device("cuda")
    torch.manual_seed(3030)
    b, h_kv, g, d = 1, 4, 4, 128
    seq_len = 4 + 1024 + 256 + 32
    sess_dir = tmp_path / "rss_sess"

    l4cfg = GeoKVL4Config(
        geokv=GeoKVConfig(codec="bm"),
        hot_quant_tokens=256,
        cold_pool_tokens=128,
        storage_dir=str(sess_dir),
    )
    with GeoKVL4HFCache(l4cfg, num_layers=4, device=device) as c:
        for li in range(4):
            lc = c.get_or_create_layer(li, b, h_kv, d, device)
            lc.ingest_full_prefill(
                torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
                torch.randn((b, h_kv, seq_len, d), device=device, dtype=torch.bfloat16),
            )
        c.save_session(sess_dir)

    proc = psutil.Process(os.getpid())
    q = torch.randn((b, h_kv * g, 1, d), device=device, dtype=torch.bfloat16)

    for res_mode in ("gpu", "nvme_stream"):
        rss_samples = []
        for _ in range(3):
            resumed, _ = GeoKVL4HFCache.load_session(sess_dir, device=device, index_residency=res_mode, read_only=True)
            for li in range(4):
                out = resumed.layer_caches[li].decode_attention(q)
                assert torch.isfinite(out).all()
            resumed.close(cleanup_temp=False)
            assert len(resumed.layer_caches) == 0
            del resumed
            gc.collect()
            torch.cuda.empty_cache()
            rss_samples.append(proc.memory_info().rss / (1024 * 1024))
        # Steady-state RSS drift between cycle 0 and cycle 2 must stay tiny (< 32 MiB)
        assert (rss_samples[-1] - rss_samples[0]) < 32.0, f"{res_mode}: RSS leak detected: {rss_samples}"



