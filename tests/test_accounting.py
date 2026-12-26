"""Strict zero-omission byte accounting tests for GeoKV."""

from __future__ import annotations

import numpy as np
import pytest

from geokv.accounting import compute_analytical_memory, measure_torch_tensor_bytes
from geokv.config import GeoKVConfig
from geokv.reference import GeoKVOracleHeadNP


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
@pytest.mark.parametrize("precond", ["none", "diag_kv", "geom_kv", "geom_qkv"])
@pytest.mark.parametrize(
    "model_shape",
    [
        # (num_layers, num_kv_heads, head_dim)
        (28, 2, 128),  # Qwen2.5-1.5B
        (28, 4, 128),  # Qwen2.5-7B
        (32, 8, 128),  # Llama-3.1-8B
        (80, 8, 128),  # Llama-3.1-70B
    ],
)
@pytest.mark.parametrize("seq_len", [4096, 8192, 8960, 11776, 16384, 32768, 131072])
def test_strict_sub_3bit_true_total_memory(
    codec: str,
    precond: str,
    model_shape: tuple[int, int, int],
    seq_len: int,
) -> None:
    """True total memory (including ALL scales, sinks, local buffer, precond, R, codebooks, metadata) < 3.0 b/elem."""
    num_layers, num_kv_heads, head_dim = model_shape
    cfg = GeoKVConfig(codec=codec, precond_mode=precond)  # type: ignore[arg-type]
    mb = compute_analytical_memory(
        cfg,
        batch_size=1,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        count_allocated_local_capacity=True,
    )
    assert mb.true_bits_per_elem < 3.0, (
        f"Exceeded 3.0 b/elem: {mb.true_bits_per_elem:.4f} for codec={codec}, "
        f"precond={precond}, shape={model_shape}, L={seq_len}"
    )
    if seq_len >= 32768:
        # At 32K+, compression ratio vs BF16 must exceed 5.7x (< 2.81 bits/elem)
        assert mb.true_bits_per_elem < 2.81, f"32K+ bits={mb.true_bits_per_elem:.4f}"
        assert mb.compression_ratio_vs_bf16 > 5.7, f"32K+ ratio={mb.compression_ratio_vs_bf16:.2f}x"


def test_batched_decode_stays_sub_3bit() -> None:
    cfg = GeoKVConfig(codec="bm", precond_mode="none")
    for batch_size in (1, 4, 8, 16, 32):
        mb = compute_analytical_memory(
            cfg,
            batch_size=batch_size,
            num_layers=32,
            num_kv_heads=8,
            seq_len=32768,
            head_dim=128,
        )
        assert mb.true_bits_per_elem < 2.70
        assert mb.compression_ratio_vs_bf16 > 5.9


def test_oracle_actual_buffer_bytes_match_analytical_to_exact_byte() -> None:
    """Cross-check exact allocated buffer bytes in GeoKVOracleHeadNP against analytical formula."""
    rng = np.random.default_rng(55)
    d = 128
    for codec in ("bm", "bp", "vq", "vq8", "vq_2b"):
        for local_w in (0, 64):
            cfg = GeoKVConfig(
                codec=codec,  # type: ignore[arg-type]
                precond_mode="none",
                sink_size=4,
                local_window=local_w,
                flush_block=32,
            )
            for seq_len in (1, 4, 5, 35, 68, 99, 100, 101, 512, 4096):
                oracle = GeoKVOracleHeadNP(d, cfg)
                k = rng.standard_normal((seq_len, d))
                v = rng.standard_normal((seq_len, d))
                oracle.append(k, v)
                measured = oracle.measure_runtime_memory()
                analytical = compute_analytical_memory(
                    cfg,
                    batch_size=1,
                    num_layers=1,
                    num_kv_heads=1,
                    seq_len=seq_len,
                    head_dim=d,
                    count_allocated_local_capacity=False,
                )
                assert measured.total_bytes == analytical.total_bytes, (
                    f"Byte mismatch for codec={codec}, local_w={local_w}, L={seq_len}: "
                    f"measured={measured.total_bytes} vs analytical={analytical.total_bytes}\n"
                    f"measured={measured.to_dict()}\nanalytical={analytical.to_dict()}"
                )


def test_measure_torch_tensor_bytes_handles_views_and_slices_honestly() -> None:
    """Verify storage-level deduplication never double-counts overlapping views or under-counts slices."""
    torch = pytest.importorskip("torch")
    base = torch.empty((100, 128), dtype=torch.bfloat16)  # 25,600 bytes
    expected = 100 * 128 * 2

    # Overlapping views of different sizes sharing one storage -> must report exact storage size once!
    res1 = measure_torch_tensor_bytes({"base": base, "sink": base[:4], "local": base[4:]})
    assert sum(res1.values()) == expected

    # Disjoint equal-size slices of one storage -> must charge full storage size once (NOT half!)
    res2 = measure_torch_tensor_bytes({"a": base[:50], "b": base[50:]})
    assert sum(res2.values()) == expected

    # Two independent allocations of identical size -> must count BOTH!
    other = torch.empty((100, 128), dtype=torch.bfloat16)
    res3 = measure_torch_tensor_bytes({"t1": base, "t2": other})
    assert sum(res3.values()) == 2 * expected
