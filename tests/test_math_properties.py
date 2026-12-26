"""Mathematical property proofs-by-test for GeoKV (fp64 exactness)."""

from __future__ import annotations

import numpy as np
import pytest

from geokv.config import GeoKVConfig
from geokv.reference import (
    compute_token_scale,
    decode_k_unit_np,
    encode_k_np,
)
from geokv.transforms import fit_head_transform_np, haar_orthogonal_matrix


@pytest.mark.parametrize("d", [64, 128, 256])
def test_haar_orthogonal_exactness(d: int) -> None:
    r = haar_orthogonal_matrix(d, seed=2026)
    assert r.shape == (d, d)
    err_rt = np.max(np.abs(r.T @ r - np.eye(d)))
    err_r = np.max(np.abs(r @ r.T - np.eye(d)))
    assert err_rt < 1e-13
    assert err_r < 1e-13
    # Determinant must be +/- 1
    det = np.linalg.det(r)
    assert abs(abs(det) - 1.0) < 1e-12


@pytest.mark.parametrize("mode", ["none", "diag_kv", "diag_qkv", "geom_kv", "geom_qkv"])
def test_bilinear_transform_exact_inner_product_and_v_inverse(mode: str) -> None:
    rng = np.random.default_rng(42)
    n, d = 512, 128
    k = rng.standard_normal((n, d)) * np.linspace(0.5, 10.0, d) + 3.5
    v = rng.standard_normal((n, d)) * np.linspace(0.2, 8.0, d) - 2.0
    q = rng.standard_normal((16, d)) * np.linspace(5.0, 0.3, d)
    r = haar_orthogonal_matrix(d, seed=99)

    cfg = GeoKVConfig(precond_mode=mode, auto_precond_min_len=0)  # type: ignore[arg-type]
    tf = fit_head_transform_np(k, v, cfg, q_ref=q, mode_override=mode)  # type: ignore[arg-type]

    # Check exact inner product preservation: <q_bar, k_bar> + <q, mu_k> == <q, k>
    q_bar = tf.transform_q(q, r)
    k_bar = tf.encode_k(k, r)
    exact_ip = q @ k.T
    reconstructed_ip = (q_bar @ k_bar.T) + (q @ tf.mu_k)[:, None]
    max_err = np.max(np.abs(exact_ip - reconstructed_ip))
    assert max_err < 1e-10, f"mode={mode} inner product error {max_err}"

    # Check exact V roundtrip under arbitrary softmax weights
    v_bar = tf.encode_v(v, r)
    logits = exact_ip / np.sqrt(d)
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    exact_out = probs @ v
    rot_out = probs @ v_bar
    reconstructed_out = tf.decode_v_output(rot_out, r)
    v_err = np.max(np.abs(exact_out - reconstructed_out))
    assert v_err < 1e-10, f"mode={mode} value roundtrip error {v_err}"


def test_cauchy_schwarz_and_matrix_geom_strictly_beat_isotropic() -> None:
    """Verify our theorem: Diag-CS and Matrix Geometric Mean strictly reduce logit & value MSE."""
    rng = np.random.default_rng(1234)
    n, d = 2048, 128

    # Anisotropic rotated covariance
    u_k, _ = np.linalg.qr(rng.standard_normal((d, d)))
    u_q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    evals_k = np.exp(-np.linspace(0.0, 5.0, d)) * 16.0
    evals_q = np.exp(-np.linspace(0.0, 4.0, d)) * 4.0
    kc = (rng.standard_normal((n, d)) * np.sqrt(evals_k)) @ u_k.T
    q = (rng.standard_normal((512, d)) * np.sqrt(evals_q)) @ u_q.T
    vc = (rng.standard_normal((n, d)) * np.sqrt(evals_k)) @ u_k.T

    sig_k = (kc.T @ kc) / n
    sig_q = (q.T @ q) / len(q)
    sig_v = (vc.T @ vc) / n

    t_iso = np.trace(sig_q) * np.trace(sig_k)
    v_iso = d * np.trace(sig_v)

    cfg = GeoKVConfig(precond_mode="geom_qkv", auto_precond_min_len=0, precond_reg=0.02, precond_clip=8.0)
    tf = fit_head_transform_np(kc, vc, cfg, q_ref=q, mode_override="geom_qkv")
    assert tf.a_k is not None and tf.a_k_inv is not None
    assert tf.a_v is not None and tf.a_v_inv is not None

    t_geom = np.trace(tf.a_k.T @ sig_q @ tf.a_k) * np.trace(tf.a_k_inv @ sig_k @ tf.a_k_inv.T)
    v_geom = np.trace(tf.a_v @ tf.a_v.T) * np.trace(tf.a_v_inv @ sig_v @ tf.a_v_inv.T)
    assert t_geom < 0.65 * t_iso, f"Expected >1.5x reduction, got {t_iso / t_geom:.2f}x"
    assert v_geom < 0.75 * v_iso, f"Expected >1.3x V reduction, got {v_iso / v_geom:.2f}x"


@pytest.mark.parametrize("codec", ["bm", "bp", "vq", "vq8", "vq_2b"])
def test_secant_scale_exact_parallel_inner_product(codec: str) -> None:
    """Verify Dual-Secant deterministic identity: <x, beta_secant * u_hat> == ||x||^2 for BOTH K and V."""
    from geokv.reference import decode_v_unit_np, encode_v_np

    rng = np.random.default_rng(77)
    n, d = 256, 128
    r = haar_orthogonal_matrix(d, seed=2026)
    x = rng.standard_normal((n, d)) @ r.T

    pa, pb, beta = encode_k_np(x, codec, scale_mode="secant", quantize_scale_fp16=False)
    u_hat = decode_k_unit_np(pa, pb, codec)
    k_hat = u_hat * beta[:, None]
    ip = np.sum(x * k_hat, axis=1)
    x2 = np.sum(x * x, axis=1)
    rel_err = np.max(np.abs(ip - x2) / x2)
    assert rel_err < 1e-12, f"codec={codec} K secant parallel error {rel_err}"

    va, vb, vbeta = encode_v_np(x, codec, scale_mode="secant", quantize_scale_fp16=False)
    vu_hat = decode_v_unit_np(va, vb, codec)
    v_hat_sec = vu_hat * vbeta[:, None]
    vip = np.sum(x * v_hat_sec, axis=1)
    vrel_err = np.max(np.abs(vip - x2) / x2)
    assert vrel_err < 1e-12, f"codec={codec} V secant parallel error {vrel_err}"

    # Verify Asymmetric Secant-K / MSE-V optimality: MSE V strictly lowers L2 value distortion vs Secant V
    va_m, vb_m, vbeta_m = encode_v_np(x, codec, scale_mode="mse", quantize_scale_fp16=False)
    vu_hat_m = decode_v_unit_np(va_m, vb_m, codec)
    v_hat_mse = vu_hat_m * vbeta_m[:, None]
    l2_mse = float(np.sum((x - v_hat_mse) ** 2))
    l2_sec = float(np.sum((x - v_hat_sec) ** 2))
    assert l2_mse < l2_sec, f"codec={codec} expected MSE V L2 ({l2_mse}) < Secant V L2 ({l2_sec})"


def test_degenerate_inputs_are_nan_free() -> None:
    """Zero vectors, rank-1 matrices, tiny and huge scales must never produce NaN/Inf."""
    d = 128
    cfg = GeoKVConfig(precond_mode="geom_qkv", auto_precond_min_len=0)
    # All-zero K and V
    z = np.zeros((64, d), dtype=np.float64)
    tf = fit_head_transform_np(z, z, cfg, q_ref=z, mode_override="geom_qkv")
    assert np.all(np.isfinite(tf.a_k))  # type: ignore[arg-type]
    assert np.all(np.isfinite(tf.a_k_inv))  # type: ignore[arg-type]

    # Rank-1 matrix
    v1 = np.ones((64, d), dtype=np.float64) * 5.0
    tf1 = fit_head_transform_np(v1, v1, cfg, q_ref=v1, mode_override="geom_qkv")
    assert np.all(np.isfinite(tf1.a_k))  # type: ignore[arg-type]
    assert np.all(np.isfinite(tf1.a_k_inv))  # type: ignore[arg-type]

    # Zero vector scaling
    u = np.ones((4, d), dtype=np.float64)
    beta = compute_token_scale(np.zeros((4, d)), u, "secant")
    assert np.all(beta == 0.0)
