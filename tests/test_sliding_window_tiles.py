"""Causality when a prefill spans a sliding window but its first tile does not."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("triton")

from geokv.hf_cache import _prefill_sdpa_memory_safe


@pytest.mark.parametrize("past_len", [0, 2])
def test_sliding_window_keeps_early_tiles_causal(past_len: int) -> None:
    # Zero scores make each output the mean of the visible key positions.
    window = 6
    k = torch.zeros(1, 1, 10, 8)
    q = k[:, :, past_len:]
    v = torch.arange(10, dtype=k.dtype).view(1, 1, -1, 1).expand_as(k)
    out = _prefill_sdpa_memory_safe(
        q, k, v, attention_mask=None, scaling=1.0, is_causal=True,
        q_tile=4, sliding_window=window,
    )
    positions = torch.arange(past_len, 10, dtype=k.dtype)
    expected = (positions + (positions - window + 1).clamp_min(0)) / 2
    torch.testing.assert_close(out[0, 0, :, 0], expected)
