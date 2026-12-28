"""Unit & real-NVMe tests for geokv/l4/nvme_io.py (Direct-I/O + 4 KiB extent archive)."""

from __future__ import annotations

import os
import pathlib
import tempfile

import numpy as np
import pytest

from geokv.l4.nvme_io import DirectIOFile, NVMeBlockArchive, SECTOR_SIZE


def test_direct_io_file_roundtrip_and_unaligned_reads(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "dio_test.bin"
    rng = np.random.default_rng(1234)
    # 50 KB + odd tail (not a multiple of 4096)
    data = rng.integers(0, 256, size=50_123, dtype=np.uint8)

    with DirectIOFile(p, mode="w+b", direct_io=True, max_workers=4) as f:
        if os.name == "nt":
            assert f.stats.direct_io_active is True
            assert f.stats.backend == "win32_no_buffering_overlapped"
        written_phys = f.pwrite_aligned(0, data)
        assert written_phys % SECTOR_SIZE == 0
        assert written_phys >= len(data)
        f.flush()

        # Verify arbitrary unaligned reads spanning sector boundaries
        for off, length in [
            (0, 17),
            (13, 1344),
            (4090, 20),       # crosses 4096 boundary
            (4096, 4096),     # exact sector
            (12345, 9999),    # multi-sector unaligned
            (49000, 1123),    # hits logical end
        ]:
            got = np.frombuffer(f.pread_bytes(off, length), dtype=np.uint8)
            np.testing.assert_array_equal(got, data[off : off + length])

        # Verify coalesced concurrent scatter-gather batch read
        spans_meta = [
            (0, 1344),
            (1344, 1344),     # same 4KiB sector as span 0 -> MUST coalesce!
            (2688, 1344),     # same 4KiB sector as span 0 -> MUST coalesce!
            (4096, 1344),     # directly adjacent 4KiB sector -> coalesces into same window!
            (20480, 1344),    # disjoint sector
            (36864, 1344),    # disjoint sector
        ]
        dsts = [bytearray(l) for _, l in spans_meta]
        spans = [(o, l, memoryview(buf)) for (o, l), buf in zip(spans_meta, dsts)]
        f.stats.reset_read_counters()
        log_b, phys_b = f.read_spans_into_batch(spans)
        assert log_b == sum(l for _, l in spans_meta)
        # Spans 0..3 coalesce into 1 read of 8 KiB + span 4 (4 KiB) + span 5 (4 KiB) = 3 reads, 16 KiB!
        assert f.stats.read_calls == 3
        assert phys_b == 16 * 1024
        for (o, l), buf in zip(spans_meta, dsts):
            np.testing.assert_array_equal(np.frombuffer(buf, dtype=np.uint8), data[o : o + l])


@pytest.mark.parametrize("block_bytes,expect_pack", [(1344, 3), (1088, 0), (672, 6)])
def test_nvme_block_archive_multi_extent_and_cold_reopen(
    tmp_path: pathlib.Path, block_bytes: int, expect_pack: int
) -> None:
    p = tmp_path / f"blocks_{block_bytes}.gblk"
    rng = np.random.default_rng(block_bytes)

    # Simulate 2 layers, 2 batch items, 4 heads, with 2 separate append waves (prefill + decode spill)
    ref: dict[tuple[int, int, int], np.ndarray] = {}
    with NVMeBlockArchive(p, block_bytes=block_bytes, mode="w+b", direct_io=True, max_workers=4) as arc:
        assert arc.page_pack_blocks == expect_pack
        # Wave 1: prefill (11 blocks per head — intentionally not a multiple of 3!)
        for l_idx in range(2):
            for b_idx in range(2):
                for h_idx in range(4):
                    blks = rng.integers(0, 256, size=(11, block_bytes), dtype=np.uint8)
                    cnt = arc.append_blocks(l_idx, b_idx, h_idx, blks)
                    assert cnt == 11
                    ref[(l_idx, b_idx, h_idx)] = blks
        # Wave 2: incremental decode spills (5 more blocks on batch 1 only -> asymmetric batch!)
        for l_idx in range(2):
            for h_idx in range(4):
                extra = rng.integers(0, 256, size=(5, block_bytes), dtype=np.uint8)
                cnt = arc.append_blocks(l_idx, 1, h_idx, extra)
                assert cnt == 16
                ref[(l_idx, 1, h_idx)] = np.concatenate([ref[(l_idx, 1, h_idx)], extra], axis=0)

        # Verify 0% sector straddling whenever page_pack_blocks > 0!
        if expect_pack > 0:
            for (l_i, b_i, h_i), arr in ref.items():
                for blk_id in range(arr.shape[0]):
                    off = arc.locate_block(l_i, b_i, h_i, blk_id)
                    assert (off // SECTOR_SIZE) == ((off + block_bytes - 1) // SECTOR_SIZE)

        state = arc.export_state()
        arc.flush()

    # Cold reopen read-only from serialized manifest state (millisecond resume path!)
    with NVMeBlockArchive(p, block_bytes=block_bytes, mode="rb", direct_io=True, max_workers=4, extents_state=state) as arc2:
        assert arc2.num_blocks(0, 0, 0) == 11
        assert arc2.num_blocks(1, 1, 3) == 16

        # Multi-head scatter-gather across BOTH waves (indices from wave 1 and wave 2)
        reqs = [
            (0, 0, [0, 2, 10]),
            (0, 3, [1, 5, 9]),
            (1, 1, [0, 10, 11, 15]),
            (1, 2, [3, 12, 14]),
        ]
        max_k = max(len(r[2]) for r in reqs)
        dst = np.zeros((len(reqs), max_k, block_bytes), dtype=np.uint8)
        log_b, phys_b = arc2.read_blocks_multihead(1, reqs, dst)
        assert log_b == sum(len(r[2]) for r in reqs) * block_bytes
        assert phys_b >= log_b

        for row_i, (b_i, h_i, bids) in enumerate(reqs):
            for s_i, bid in enumerate(bids):
                np.testing.assert_array_equal(dst[row_i, s_i], ref[(1, b_i, h_i)][bid])


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
def test_wire_pack_unpack_roundtrip_all_codecs(codec: str, head_dim: int) -> None:
    torch = pytest.importorskip("torch")
    from geokv.l4.wire import WireBlockSpec, pack_geokv_blocks_to_wire, unpack_wire_into_buffers

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = WireBlockSpec.for_codec(codec, head_dim, block_size=16)
    if head_dim == 128:
        expected = 1088 if codec == "vq_2b" else 1344
        assert spec.total_bytes == expected

    bh, n_blk, bs = 4, 5, 16
    n_tok = n_blk * bs
    d4, d8 = head_dim // 4, head_dim // 8
    va_cols = d8 if codec == "vq8" else d4

    g = torch.Generator(device="cpu").manual_seed(42 + head_dim)
    ka = torch.randint(0, 256, (bh, n_tok, d4), generator=g, dtype=torch.uint8).to(device)
    kb = None if codec == "vq_2b" else torch.randint(0, 256, (bh, n_tok, d8), generator=g, dtype=torch.uint8).to(device)
    ks = torch.randn((bh, n_tok), generator=g, dtype=torch.float32).to(device=device, dtype=torch.float16)
    va = torch.randint(0, 256, (bh, n_tok, va_cols), generator=g, dtype=torch.uint8).to(device)
    vb = torch.randint(0, 256, (bh, n_tok, d8), generator=g, dtype=torch.uint8).to(device) if codec == "vq8" else None
    vs = torch.randn((bh, n_tok), generator=g, dtype=torch.float32).to(device=device, dtype=torch.float16)

    wire = pack_geokv_blocks_to_wire(spec, ka, kb, ks, va, vb, vs)
    assert wire.shape == (bh, n_blk, spec.total_bytes)
    assert wire.dtype == torch.uint8

    dst_ka = torch.empty_like(ka)
    dst_kb = None if kb is None else torch.empty_like(kb)
    dst_ks = torch.empty_like(ks)
    dst_va = torch.empty_like(va)
    dst_vb = None if vb is None else torch.empty_like(vb)
    dst_vs = torch.empty_like(vs)

    unpack_wire_into_buffers(spec, wire, dst_ka, dst_kb, dst_ks, dst_va, dst_vb, dst_vs)
    assert torch.equal(dst_ka, ka)
    if kb is not None:
        assert dst_kb is not None and torch.equal(dst_kb, kb)
    assert torch.equal(dst_ks.view(torch.uint16), ks.view(torch.uint16))
    assert torch.equal(dst_va, va)
    if vb is not None:
        assert dst_vb is not None and torch.equal(dst_vb, vb)
    assert torch.equal(dst_vs.view(torch.uint16), vs.view(torch.uint16))


def test_nvme_archive_cow_overlay_and_consolidation(tmp_path: pathlib.Path) -> None:
    """Verify Copy-on-Write (`cow_overlay=True`): base snapshot is strictly immutable on disk,
    reads seamlessly span base + overlay (both random and range reads), and consolidation produces
    a clean single-file archive."""
    import hashlib

    base_path = tmp_path / "base.gblk"
    bb = 1344
    rng = np.random.default_rng(777)
    base_data = rng.integers(0, 256, size=(2, 10, bb), dtype=np.uint8)
    ov_data = rng.integers(0, 256, size=(2, 7, bb), dtype=np.uint8)

    with NVMeBlockArchive(base_path, bb, mode="w+b", direct_io=True, write_coalesce=True) as arc:
        for h in range(2):
            arc.append_blocks(0, 0, h, base_data[h])
        state = arc.export_state()

    sha_before = hashlib.sha256(base_path.read_bytes()).hexdigest()
    size_before = base_path.stat().st_size

    # Reopen with cow_overlay=True (base opened read-only!) and append 7 single-block spills
    with NVMeBlockArchive(
        base_path, bb, mode="rb", direct_io=True, extents_state=state, cow_overlay=True, write_coalesce=True
    ) as cow:
        for i in range(7):
            for h in range(2):
                cow.append_blocks(0, 0, h, ov_data[h, i : i + 1])
        assert cow.num_blocks(0, 0, 0) == 17

        # Random read spanning base (0, 9), overlay disk (10, 12), and staged tail (16)
        dst_rand = np.zeros((2, 5, bb), dtype=np.uint8)
        cow.read_blocks_multihead(0, [(0, 0, [0, 9, 10, 12, 16]), (0, 1, [1, 8, 11, 14, 16])], dst_rand)
        full0 = np.concatenate([base_data[0], ov_data[0]], axis=0)
        full1 = np.concatenate([base_data[1], ov_data[1]], axis=0)
        np.testing.assert_array_equal(dst_rand[0], full0[[0, 9, 10, 12, 16]])
        np.testing.assert_array_equal(dst_rand[1], full1[[1, 8, 11, 14, 16]])

        # Vectorized range read spanning base + overlay + staged tail
        dst_rng = np.zeros((2, 17, bb), dtype=np.uint8)
        cow.read_block_ranges_multihead(0, [(0, 0, 0, 17), (0, 1, 0, 17)], dst_rng)
        np.testing.assert_array_equal(dst_rng[0], full0)
        np.testing.assert_array_equal(dst_rng[1], full1)

        # In-place overwrite on cow_overlay raises PermissionError
        with pytest.raises(PermissionError):
            cow.save_consolidated_to(base_path)

        # Consolidating to a NEW path succeeds cleanly
        new_path = tmp_path / "consolidated.gblk"
        new_state = cow.save_consolidated_to(new_path)

    # Base file MUST remain bit-for-bit identical on disk!
    assert base_path.stat().st_size == size_before
    assert hashlib.sha256(base_path.read_bytes()).hexdigest() == sha_before

    # Consolidated file reopens cleanly with all 17 blocks
    with NVMeBlockArchive(new_path, bb, mode="rb", direct_io=True, extents_state=new_state) as arc2:
        dst2 = np.zeros((2, 17, bb), dtype=np.uint8)
        arc2.read_block_ranges_multihead(0, [(0, 0, 0, 17), (0, 1, 0, 17)], dst2)
        np.testing.assert_array_equal(dst2[0], full0)
        np.testing.assert_array_equal(dst2[1], full1)


@pytest.mark.parametrize("block_bytes", [1344, 196, 1088])
def test_nvme_archive_write_coalesce_eliminates_streaming_bloat(
    tmp_path: pathlib.Path, block_bytes: int
) -> None:
    """Streaming 256 single-block spills per head across 8 heads MUST achieve ~1.0x disk size
    relative to bulk prefill (fixing 18.29x .box and 2.98x .gblk bloat)."""
    rng = np.random.default_rng(block_bytes + 99)
    h_kv, n_blk = 8, 256
    data = rng.integers(0, 256, size=(h_kv, n_blk, block_bytes), dtype=np.uint8)

    p_bulk = tmp_path / f"bulk_{block_bytes}.bin"
    with NVMeBlockArchive(p_bulk, block_bytes, mode="w+b", direct_io=True, write_coalesce=True) as a_bulk:
        for h in range(h_kv):
            a_bulk.append_blocks(0, 0, h, data[h])
        a_bulk.flush()
        bulk_bytes = a_bulk.physical_file_bytes

    p_stream = tmp_path / f"stream_{block_bytes}.bin"
    with NVMeBlockArchive(p_stream, block_bytes, mode="w+b", direct_io=True, write_coalesce=True) as a_st:
        for i in range(n_blk):
            for h in range(h_kv):
                a_st.append_blocks(0, 0, h, data[h, i : i + 1])
        a_st.flush()
        stream_bytes = a_st.physical_file_bytes

        # Exact data integrity across all 256 streamed blocks via range read
        dst = np.zeros((h_kv, n_blk, block_bytes), dtype=np.uint8)
        a_st.read_block_ranges_multihead(0, [(0, h, 0, n_blk) for h in range(h_kv)], dst)
        np.testing.assert_array_equal(dst, data)

    ratio = stream_bytes / float(bulk_bytes)
    assert ratio <= 1.05, f"block_bytes={block_bytes}: streaming bloat ratio={ratio:.2f}x (bulk={bulk_bytes}, stream={stream_bytes})"


@pytest.mark.parametrize("block_bytes", [1344, 1088])
def test_truncated_archive_raises_eof_error_never_silent_garbage(
    tmp_path: pathlib.Path, block_bytes: int
) -> None:
    """Regression test (P0-3): truncated/corrupted NVMe archives MUST raise EOFError
    across range reads, random scatter-gather reads, and pread_into (never silent zeros/stale bytes)."""
    p = tmp_path / f"trunc_{block_bytes}.gblk"
    rng = np.random.default_rng(333 + block_bytes)
    data = rng.integers(1, 255, size=(30, block_bytes), dtype=np.uint8)

    with NVMeBlockArchive(p, block_bytes=block_bytes, mode="w+b", direct_io=True) as arc:
        arc.append_blocks(0, 0, 0, data)
        state = arc.export_state()
        full_sz = arc.physical_file_bytes

    # Truncate file on disk to half its physical size (aligned down to 4 KiB)
    trunc_sz = ((full_sz // 2) // SECTOR_SIZE) * SECTOR_SIZE
    with open(p, "r+b") as f:
        f.truncate(trunc_sz)

    with NVMeBlockArchive(p, block_bytes=block_bytes, mode="rb", direct_io=True, extents_state=state) as arc2:
        dst_range = np.full((1, 10, block_bytes), 0x55, dtype=np.uint8)
        with pytest.raises(EOFError):
            arc2.read_block_ranges_multihead(0, [(0, 0, 20, 30)], dst_range)

        dst_rand = np.full((1, 3, block_bytes), 0x55, dtype=np.uint8)
        with pytest.raises(EOFError):
            arc2.read_blocks_multihead(0, [(0, 0, [20, 25, 29])], dst_rand)

        with pytest.raises(EOFError):
            arc2._file.pread_into(trunc_sz, bytearray(block_bytes))


def test_async_overlapped_callback_error_unwind_cancels_and_drains_safely(tmp_path: pathlib.Path) -> None:
    """Regression test (P0-3): raising inside a callback while Win32 async OVERLAPPED IRPs are
    inflight MUST cancel+drain every IRP safely before unwinding (zero kernel UAF) and keep
    the file handle completely usable afterwards."""
    p = tmp_path / "unwind.bin"
    rng = np.random.default_rng(4242)
    n_pages = 32
    payload = rng.integers(0, 256, size=(n_pages, SECTOR_SIZE), dtype=np.uint8)

    with DirectIOFile(p, mode="w+b", direct_io=True, max_workers=4) as f:
        f.pwrite_aligned(0, payload)
        f.flush()

        def _make_cb(idx: int):
            def _cb(mm, nread: int) -> int:
                if idx == 2:
                    raise RuntimeError("injected callback fault with inflight IRPs")
                return nread
            return _cb

        ops = [(i * SECTOR_SIZE, SECTOR_SIZE, _make_cb(i)) for i in range(n_pages)]
        with pytest.raises(RuntimeError, match="injected callback fault"):
            f.read_aligned_callbacks_batch(ops)

        # File handle and scratch slots MUST remain completely healthy after error unwind!
        got = np.frombuffer(f.pread_bytes(5 * SECTOR_SIZE, SECTOR_SIZE), dtype=np.uint8)
        np.testing.assert_array_equal(got, payload[5])


def test_cow_overlay_stats_accounting_and_reset(tmp_path: pathlib.Path) -> None:
    """Regression test (P1-9): NVMeBlockArchive.stats MUST include CoW overlay reads/writes,
    and reset_read_counters() MUST reset both base and overlay read telemetry."""
    base_path = tmp_path / "cow_stats.gblk"
    bb = 1344
    rng = np.random.default_rng(919)
    base_blks = rng.integers(0, 256, size=(6, bb), dtype=np.uint8)
    ov_blks = rng.integers(0, 256, size=(12, bb), dtype=np.uint8)

    with NVMeBlockArchive(base_path, bb, mode="w+b", direct_io=True, write_coalesce=True) as arc:
        arc.append_blocks(0, 0, 0, base_blks)
        state = arc.export_state()

    with NVMeBlockArchive(
        base_path, bb, mode="rb", direct_io=True, extents_state=state, cow_overlay=True, write_coalesce=True
    ) as cow:
        cow.append_blocks(0, 0, 0, ov_blks)
        cow.flush()
        assert cow.stats.write_calls > 0
        assert cow.stats.physical_bytes_written >= 4 * SECTOR_SIZE

        dst = np.zeros((1, 6, bb), dtype=np.uint8)
        cow.read_blocks_multihead(0, [(0, 0, [6, 7, 8, 9, 10, 11])], dst)
        np.testing.assert_array_equal(dst[0], ov_blks[:6])
        assert cow.stats.read_calls > 0
        assert cow.stats.logical_bytes_read == 6 * bb
        assert cow.stats.physical_bytes_read >= 2 * SECTOR_SIZE

        cow.reset_read_counters()
        assert cow.stats.read_calls == 0
        assert cow.stats.logical_bytes_read == 0
        assert cow.stats.physical_bytes_read == 0



