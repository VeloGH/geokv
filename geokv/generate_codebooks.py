"""Deterministic generator for GeoKV universal spherical codebooks.

For any unit-norm vector x in R^d rotated by a Haar-random orthogonal matrix R,
the scaled vector u = sqrt(d) * R x is uniformly distributed on sqrt(d) * S^{d-1}.
Its marginal distribution is invariant to the data distribution and depends only on d.
This script computes:
  - Exact 1D symmetric Lloyd-Max centroids (b=2, b=3) via numerical quadrature
    of the exact spherical marginal density f_d(x) proportional to (1 - x^2 / d)^{(d-3)/2}.
  - Converged Sign-Factored Vector Quantization (SF-VQ) positive-orthant codebooks:
      * sfvq4_16  : 4D, 16 shapes (+ 4 sign bits = 2.00 bits/dim)
      * sfvq4_256 : 4D, 256 shapes (+ 4 sign bits = 3.00 bits/dim)
      * sfvq8_256 : 8D, 256 shapes (+ 8 sign bits = 2.00 bits/dim)
"""

from __future__ import annotations

import pathlib
import numpy as np
from scipy import integrate
from scipy.special import gammaln


def spherical_1d_pdf(x: np.ndarray, d: int = 128) -> np.ndarray:
    """Exact marginal PDF of u_i = sqrt(d) * (R x)_i on sqrt(d) * S^{d-1}."""
    r = np.sqrt(float(d))
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    mask = np.abs(x) < r
    xm = x[mask]
    log_norm = (
        gammaln(d / 2.0)
        - gammaln((d - 1) / 2.0)
        - 0.5 * np.log(np.pi * d)
    )
    out[mask] = np.exp(log_norm + 0.5 * (d - 3) * np.log1p(-(xm * xm) / d))
    return out


def solve_exact_lloyd_max_1d(bits: int, d: int = 128, max_iters: int = 200) -> tuple[np.ndarray, float]:
    """Solve exact positive symmetric Lloyd-Max centroids via Gauss-Kronrod quadrature."""
    n_pos = 1 << (bits - 1)
    r = np.sqrt(float(d))
    # Initialize positive centroids nicely in (0, 3)
    c = np.linspace(0.35, 2.2, n_pos, dtype=np.float64)
    for _ in range(max_iters):
        bounds = np.concatenate(([0.0], 0.5 * (c[:-1] + c[1:]), [r]))
        c_new = np.empty_like(c)
        for j in range(n_pos):
            a, b = bounds[j], bounds[j + 1]
            p, _ = integrate.quad(lambda t: float(spherical_1d_pdf(t, d)), a, b, epsabs=1e-13, epsrel=1e-13)
            m, _ = integrate.quad(lambda t: t * float(spherical_1d_pdf(t, d)), a, b, epsabs=1e-13, epsrel=1e-13)
            c_new[j] = m / p if p > 0 else 0.5 * (a + b)
        if np.max(np.abs(c_new - c)) < 1e-12:
            c = c_new
            break
        c = c_new

    # Exact MSE = 2 * sum_j int_{a_j}^{b_j} (t - c_j)^2 f_d(t) dt
    bounds = np.concatenate(([0.0], 0.5 * (c[:-1] + c[1:]), [r]))
    mse = 0.0
    for j in range(n_pos):
        a, b = bounds[j], bounds[j + 1]
        val, _ = integrate.quad(
            lambda t, cj=c[j]: ((t - cj) ** 2) * float(spherical_1d_pdf(t, d)),
            a,
            b,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        mse += 2.0 * val
    return c, mse


def sample_spherical(n_vectors: int, d: int = 128, seed: int = 2026) -> np.ndarray:
    """Sample n_vectors uniformly from sqrt(d) * S^{d-1} in float64."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_vectors, d), dtype=np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x *= np.sqrt(float(d))
    return x


def train_sfvq(
    samples: np.ndarray,
    block_dim: int,
    n_shapes: int,
    iters: int = 80,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Train positive-orthant SF-VQ codebook via k-means++ and full Lloyd iterations."""
    rng = np.random.default_rng(seed)
    A = np.abs(samples).reshape(-1, block_dim).astype(np.float32)
    n_pts = A.shape[0]

    # k-means++ initialization on a subsample for fast deterministic seeding
    init_n = min(n_pts, 250_000)
    sub = A[:init_n]
    C = np.empty((n_shapes, block_dim), dtype=np.float32)
    C[0] = sub[rng.integers(init_n)]
    d2 = np.sum((sub - C[0]) ** 2, axis=1)
    for j in range(1, n_shapes):
        total = float(d2.sum())
        probs = d2 / total if total > 0 else None
        C[j] = sub[rng.choice(init_n, p=probs)]
        new_d2 = np.sum((sub - C[j]) ** 2, axis=1)
        np.minimum(d2, new_d2, out=d2)

    # Chunked Lloyd updates over all samples
    chunk = 200_000
    prev_mse = float("inf")
    for it in range(iters):
        sums = np.zeros((n_shapes, block_dim), dtype=np.float64)
        counts = np.zeros(n_shapes, dtype=np.int64)
        c_half_norm2 = 0.5 * np.sum(C * C, axis=1)
        total_sq = 0.0
        for s in range(0, n_pts, chunk):
            Ac = A[s : s + chunk]
            scores = Ac @ C.T - c_half_norm2[None, :]
            idx = np.argmax(scores, axis=1)
            # accumulate mse
            diff = Ac - C[idx]
            total_sq += float(np.sum(diff * diff, dtype=np.float64))
            np.add.at(counts, idx, 1)
            for dim in range(block_dim):
                sums[:, dim] += np.bincount(idx, weights=Ac[:, dim], minlength=n_shapes)

        mse = total_sq / (n_pts * block_dim)
        # Re-seed any empty clusters from highest-error points
        empty = np.where(counts == 0)[0]
        for j in range(n_shapes):
            if counts[j] > 0:
                C[j] = (sums[j] / counts[j]).astype(np.float32)
        if len(empty) > 0:
            for j in empty:
                C[j] = A[rng.integers(n_pts)]

        if prev_mse - mse < 1e-6 and it >= 25:
            break
        prev_mse = mse

    # Sort centroids by ascending L2 norm for canonical deterministic ordering
    order = np.argsort(np.sum(C.astype(np.float64) ** 2, axis=1))
    C = C[order].astype(np.float64)

    # Final exact fp64 refinement pass
    sums = np.zeros((n_shapes, block_dim), dtype=np.float64)
    counts = np.zeros(n_shapes, dtype=np.int64)
    c_half_norm2 = 0.5 * np.sum(C * C, axis=1)
    total_sq = 0.0
    for s in range(0, n_pts, chunk):
        Ac = A[s : s + chunk].astype(np.float64)
        idx = np.argmax(Ac @ C.T - c_half_norm2[None, :], axis=1)
        diff = Ac - C[idx]
        total_sq += float(np.sum(diff * diff))
        np.add.at(counts, idx, 1)
        for dim in range(block_dim):
            sums[:, dim] += np.bincount(idx, weights=Ac[:, dim], minlength=n_shapes)
    for j in range(n_shapes):
        if counts[j] > 0:
            C[j] = sums[j] / counts[j]
    final_mse = total_sq / (n_pts * block_dim)
    return C, final_mse


def main() -> None:
    d = 128
    c2, mse2 = solve_exact_lloyd_max_1d(2, d=d)
    c3, mse3 = solve_exact_lloyd_max_1d(3, d=d)
    print(f"Exact 1D LM 2-bit (d={d}): centroids={np.round(c2, 6)}, MSE={mse2:.6f} ({-10*np.log10(mse2):.3f} dB)")
    print(f"Exact 1D LM 3-bit (d={d}): centroids={np.round(c3, 6)}, MSE={mse3:.6f} ({-10*np.log10(mse3):.3f} dB)")

    train_x = sample_spherical(40_000, d=d, seed=202601)
    eval_x = sample_spherical(10_000, d=d, seed=202602)

    def eval_vq(C: np.ndarray, bd: int) -> tuple[float, float]:
        Ae = np.abs(eval_x).reshape(-1, bd)
        idx = np.argmax(Ae @ C.T - 0.5 * np.sum(C * C, axis=1)[None, :], axis=1)
        Q = (np.sign(eval_x.reshape(-1, bd)) * C[idx]).reshape(eval_x.shape)
        mse = float(np.mean((eval_x - Q) ** 2))
        dots = np.sum(eval_x * Q, axis=1)
        cos2 = (dots ** 2) / (np.sum(eval_x ** 2, axis=1) * np.sum(Q ** 2, axis=1))
        tan2 = float(np.mean((1.0 - cos2) / cos2))
        return mse, tan2

    sfvq4_16, _ = train_sfvq(train_x, block_dim=4, n_shapes=16, iters=70, seed=101)
    mse4_16, tan4_16 = eval_vq(sfvq4_16, 4)
    print(f"SF-VQ4-16  (2.00b): held-out MSE={mse4_16:.6f} ({-10*np.log10(mse4_16):.3f} dB), tan2={tan4_16:.6f}")

    sfvq4_256, _ = train_sfvq(train_x, block_dim=4, n_shapes=256, iters=70, seed=102)
    mse4_256, tan4_256 = eval_vq(sfvq4_256, 4)
    print(f"SF-VQ4-256 (3.00b): held-out MSE={mse4_256:.6f} ({-10*np.log10(mse4_256):.3f} dB), tan2={tan4_256:.6f}")

    sfvq8_256, _ = train_sfvq(train_x, block_dim=8, n_shapes=256, iters=70, seed=103)
    mse8_256, tan8_256 = eval_vq(sfvq8_256, 8)
    print(f"SF-VQ8-256 (2.00b): held-out MSE={mse8_256:.6f} ({-10*np.log10(mse8_256):.3f} dB), tan2={tan8_256:.6f}")

    assets_dir = pathlib.Path(__file__).parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = assets_dir / "codebooks_v1.npz"
    np.savez_compressed(
        out_path,
        d_ref=np.array(d, dtype=np.int32),
        lm1d_2b=c2,
        lm1d_3b=c3,
        sfvq4_16=sfvq4_16,
        sfvq4_256=sfvq4_256,
        sfvq8_256=sfvq8_256,
    )
    print(f"Saved universal codebooks to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
