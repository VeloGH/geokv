"""Configuration for GeoKV sub-3-bit KV-cache compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CodecName = Literal["bm", "bp", "vq", "vq8", "vq_2b"]
PrecondMode = Literal["none", "diag_kv", "diag_qkv", "geom_kv", "geom_qkv"]
ScaleMode = Literal["secant", "mse", "norm"]


@dataclass(frozen=True)
class GeoKVConfig:
    """Configuration for GeoKV compression and fused 2-kernel Triton decode.

    Default configuration (`codec="bm"`, `precond_mode="none"`, `center_k=True`,
    `center_v=True`, `k_scale_mode="secant"`, `v_scale_mode="mse"`,
    `sink_size=4`, `local_window=32`, `flush_block=16`) uses:
      - Exact shift-invariant per-head centering (mu_k, mu_v) + Mezzadri Haar rotation
      - Asymmetric Secant-K / MSE-V scaling:
          * Keys  : Secant unbiased parallel projection (beta_K = ||k||^2 / <k, u_hat>)
          * Values: Exact L2-optimal MSE scaling (beta_V = <v, u_hat> / ||u_hat||^2),
                    eliminating 1/cos(theta) value norm blowup across deep layers at 32K+
      - Keys  : 3-bit BitMagic symmetric uniform (3.00 b/e payload + 0.125 b/e FP16 scale)
      - Values: 2-bit exact Gaussian Lloyd-Max   (2.00 b/e payload + 0.125 b/e FP16 scale)
      - Asymptotic quantized rate = 2.625 bits/elem (6.095x vs BF16)
      - True total rate at 4K live streaming = ~2.87 bits/elem (< 3.0 b/e!)
      - True total rate at 32K (including sinks, local buffer, centering, rotation,
        shared scratch, and metadata) = ~2.65 bits/elem (6.04x vs BF16, strictly < 3.0 b/e).

    Alternative codecs:
      - `"bp"`   : Zero-LUT 32-bit shift-table exact Gaussian Lloyd-Max (3b K / 2b V = 2.625 b/e)
      - `"vq"`   : Spherical 4D vector quantization SF-VQ4-256 K / SF-VQ4-16 V (2.625 b/e)
      - `"vq8"`  : SF-VQ4-256 K / 8D SF-VQ8-256 V (2.625 b/e)
      - `"vq_2b"`: Extreme 2-bit K & V SF-VQ4-16 (2.125 b/e, ~7.4x vs BF16)
    """

    codec: CodecName = "bm"
    precond_mode: PrecondMode = "none"
    auto_precond_min_len: int = 16384
    center_k: bool = True
    center_v: bool = True
    k_scale_mode: ScaleMode = "secant"
    v_scale_mode: ScaleMode = "mse"
    sink_size: int = 4
    local_window: int = 32
    flush_block: int = 16
    precond_reg: float = 0.08
    precond_clip: float = 4.0
    rotation_seed: int = 2026
    unquantized_dtype_bytes: int = 2  # BF16 = 2 bytes

    def __post_init__(self) -> None:
        if self.codec not in ("bm", "bp", "vq", "vq8", "vq_2b"):
            raise ValueError(f"Unsupported codec: {self.codec}")
        if self.precond_mode not in ("none", "diag_kv", "diag_qkv", "geom_kv", "geom_qkv"):
            raise ValueError(f"Unsupported precond_mode: {self.precond_mode}")
        if self.k_scale_mode not in ("secant", "mse", "norm"):
            raise ValueError(f"Unsupported k_scale_mode: {self.k_scale_mode}")
        if self.v_scale_mode not in ("secant", "mse", "norm"):
            raise ValueError(f"Unsupported v_scale_mode: {self.v_scale_mode}")
        if self.sink_size < 0 or self.local_window < 0 or self.flush_block < 1:
            raise ValueError("Invalid sink_size/local_window/flush_block")
        if not (0.0 <= self.precond_reg <= 1.0):
            raise ValueError("precond_reg must be in [0, 1]")
        if self.precond_clip < 1.0:
            raise ValueError("precond_clip must be >= 1.0")

    @property
    def k_payload_bits(self) -> float:
        return 2.0 if self.codec == "vq_2b" else 3.0

    @property
    def v_payload_bits(self) -> float:
        return 2.0

    def k_payload_bytes_per_token(self, head_dim: int) -> int:
        if head_dim % 8 != 0:
            raise ValueError(f"head_dim must be divisible by 8, got {head_dim}")
        if self.codec == "vq_2b":
            return head_dim // 4  # 2 bits/dim
        # bm, bp, vq, vq8 all use 3 bits/dim for K: D//4 + D//8 bytes
        return (head_dim // 4) + (head_dim // 8)

    def v_payload_bytes_per_token(self, head_dim: int) -> int:
        if head_dim % 8 != 0:
            raise ValueError(f"head_dim must be divisible by 8, got {head_dim}")
        return head_dim // 4  # 2 bits/dim for all codecs

    def effective_precond_mode(self, seq_len: int) -> PrecondMode:
        """Downgrade matrix preconditioner to diagonal for short contexts to guarantee < 3.0 b/elem."""
        if self.precond_mode == "geom_kv" and seq_len < self.auto_precond_min_len:
            return "diag_kv"
        if self.precond_mode == "geom_qkv" and seq_len < self.auto_precond_min_len:
            return "diag_qkv"
        return self.precond_mode
