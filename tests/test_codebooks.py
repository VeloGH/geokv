"""Tests verifying universal spherical codebooks & u64 FP16 packing."""

from __future__ import annotations

import numpy as np

from geokv.codebooks import (
    load_codebooks,
    pack_4d_codebook_fp16_u64,
    unpack_4d_codebook_u64_fp16,
)
from geokv.reference import decode_k_unit_np, decode_v_unit_np, encode_k_np, encode_v_np


def test_codebook_shapes_positivity_and_ordering() -> None:
    cb = load_codebooks()
    assert cb.d_ref == 128
    assert cb.lm1d_2b.shape == (2,)
    assert cb.lm1d_3b.shape == (4,)
    assert cb.sfvq4_16.shape == (16, 4)
    assert cb.sfvq4_256.shape == (256, 4)
    assert cb.sfvq8_256.shape == (256, 8)

    # All positive-orthant centroids must be strictly non-negative and finite
    for arr in (cb.lm1d_2b, cb.lm1d_3b, cb.sfvq4_16, cb.sfvq4_256, cb.sfvq8_256):
        assert np.all(np.isfinite(arr))
        assert np.all(arr >= 0.0)

    # 1D centroids strictly increasing
    assert np.all(np.diff(cb.lm1d_2b) > 0)
    assert np.all(np.diff(cb.lm1d_3b) > 0)


def test_u64_fp16_codebook_packing_bit_exact() -> None:
    cb = load_codebooks()
    for arr in (cb.sfvq4_16, cb.sfvq4_256):
        packed = pack_4d_codebook_fp16_u64(arr)
        assert packed.dtype == np.uint64
        assert packed.shape == (arr.shape[0],)
        unpacked = unpack_4d_codebook_u64_fp16(packed)
        expected = arr.astype(np.float16)
        assert np.array_equal(unpacked.view(np.uint16), expected.view(np.uint16))


def test_vq_strictly_beats_1d_lloyd_max_on_held_out_sphere() -> None:
    rng = np.random.default_rng(9876)
    n, d = 4096, 128
    x = rng.standard_normal((n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x *= np.sqrt(float(d))

    # 3-bit K: SF-VQ4-256 vs 1D LM 3-bit
    pa_vq, pb_vq, s_vq = encode_k_np(x, "vq", "mse", quantize_scale_fp16=False)
    k_vq = decode_k_unit_np(pa_vq, pb_vq, "vq") * s_vq[:, None]
    mse_k_vq = float(np.mean((x - k_vq) ** 2))

    pa_bp, pb_bp, s_bp = encode_k_np(x, "bp", "mse", quantize_scale_fp16=False)
    k_bp = decode_k_unit_np(pa_bp, pb_bp, "bp") * s_bp[:, None]
    mse_k_bp = float(np.mean((x - k_bp) ** 2))

    assert mse_k_vq < 0.027, f"Expected SF-VQ4-256 MSE < 0.027, got {mse_k_vq}"
    assert mse_k_vq < 0.80 * mse_k_bp, f"Expected >20% MSE win over 1D LM3: {mse_k_vq} vs {mse_k_bp}"

    # 2-bit V: SF-VQ4-16 & SF-VQ8-256 vs 1D LM 2-bit
    va_16, vb_16, sv_16 = encode_v_np(x, "vq", "mse", quantize_scale_fp16=False)
    v_16 = decode_v_unit_np(va_16, vb_16, "vq") * sv_16[:, None]
    mse_v_16 = float(np.mean((x - v_16) ** 2))

    va_8, vb_8, sv_8 = encode_v_np(x, "vq8", "mse", quantize_scale_fp16=False)
    v_8 = decode_v_unit_np(va_8, vb_8, "vq8") * sv_8[:, None]
    mse_v_8 = float(np.mean((x - v_8) ** 2))

    va_bp, vb_bp, sv_bp = encode_v_np(x, "bp", "mse", quantize_scale_fp16=False)
    v_bp = decode_v_unit_np(va_bp, vb_bp, "bp") * sv_bp[:, None]
    mse_v_bp = float(np.mean((x - v_bp) ** 2))

    assert mse_v_8 < mse_v_16 < mse_v_bp
    assert mse_v_16 < 0.105
    assert mse_v_8 < 0.096
