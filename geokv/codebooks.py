"""Universal spherical codebooks for GeoKV (data-oblivious, pre-converged)."""

from __future__ import annotations

import functools
import pathlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UniversalCodebooks:
    """Universal codebooks for Haar-rotated unit-sphere vectors (scaled by sqrt(d))."""

    d_ref: int
    lm1d_2b: np.ndarray     # shape (2,), float64 positive centroids
    lm1d_3b: np.ndarray     # shape (4,), float64 positive centroids
    sfvq4_16: np.ndarray    # shape (16, 4), float64 positive-orthant centroids
    sfvq4_256: np.ndarray   # shape (256, 4), float64 positive-orthant centroids
    sfvq8_256: np.ndarray   # shape (256, 8), float64 positive-orthant centroids

    def total_runtime_bytes_fp16(self, codec: str) -> int:
        """Exact GPU runtime codebook bytes stored in FP16 for a given codec."""
        if codec == "bm":
            # K uses 1-instr IEEE-754 uniform bit-or (0 LUT); V uses 2 FP16 LM2 register constants (4 B)
            return self.lm1d_2b.size * 2
        if codec == "bp":
            # 2 + 4 = 6 FP16 scalars (register constants; count honestly as 12 bytes)
            return (self.lm1d_3b.size + self.lm1d_2b.size) * 2
        if codec == "vq":
            # K: sfvq4_256 (256*4*2 = 2048 B) + V: sfvq4_16 (16*4*2 = 128 B)
            return (self.sfvq4_256.size + self.sfvq4_16.size) * 2
        if codec == "vq8":
            # K: sfvq4_256 (2048 B) + V: sfvq8_256 (256*8*2 = 4096 B)
            return (self.sfvq4_256.size + self.sfvq8_256.size) * 2
        if codec == "vq_2b":
            # Shared sfvq4_16 for K and V (128 B)
            return self.sfvq4_16.size * 2
        raise ValueError(f"Unknown codec: {codec}")


@functools.lru_cache(maxsize=1)
def load_codebooks() -> UniversalCodebooks:
    """Load precomputed universal spherical codebooks from package assets."""
    asset_path = pathlib.Path(__file__).parent / "assets" / "codebooks_v1.npz"
    if not asset_path.exists():
        raise FileNotFoundError(
            f"Universal codebook asset not found at {asset_path}. "
            "Run `python -m geokv.generate_codebooks` to build it."
        )
    data = np.load(asset_path)
    return UniversalCodebooks(
        d_ref=int(data["d_ref"]),
        lm1d_2b=np.asarray(data["lm1d_2b"], dtype=np.float64),
        lm1d_3b=np.asarray(data["lm1d_3b"], dtype=np.float64),
        sfvq4_16=np.asarray(data["sfvq4_16"], dtype=np.float64),
        sfvq4_256=np.asarray(data["sfvq4_256"], dtype=np.float64),
        sfvq8_256=np.asarray(data["sfvq8_256"], dtype=np.float64),
    )


def pack_4d_codebook_fp16_u64(codebook_4d: np.ndarray) -> np.ndarray:
    """Pack a (M, 4) codebook into (M,) uint64 of 4 little-endian FP16 lanes.

    Lane j (0..3) occupies bits [16*j : 16*(j+1)]. This enables single-instruction
    64-bit L1/constant loads in Triton decode kernels.
    """
    c = np.asarray(codebook_4d, dtype=np.float16)
    if c.ndim != 2 or c.shape[1] != 4:
        raise ValueError(f"Expected shape (M, 4), got {c.shape}")
    c_u16 = np.ascontiguousarray(c).view(np.uint16).astype(np.uint64)
    packed = (
        c_u16[:, 0]
        | (c_u16[:, 1] << np.uint64(16))
        | (c_u16[:, 2] << np.uint64(32))
        | (c_u16[:, 3] << np.uint64(48))
    )
    return np.ascontiguousarray(packed)


def unpack_4d_codebook_u64_fp16(packed_u64: np.ndarray) -> np.ndarray:
    """Inverse of pack_4d_codebook_fp16_u64 -> (M, 4) float16."""
    p = np.asarray(packed_u64, dtype=np.uint64)
    u16 = np.stack(
        [
            (p & np.uint64(0xFFFF)).astype(np.uint16),
            ((p >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16),
            ((p >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16),
            ((p >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.uint16),
        ],
        axis=1,
    )
    return np.ascontiguousarray(u16).view(np.float16)
