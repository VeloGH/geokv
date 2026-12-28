"""Production HuggingFace `transformers.Cache` & Fused Attention Adapter for GeoKV.

Integrates GeoKV seamlessly with HuggingFace `Qwen2ForCausalLM`, `LlamaForCausalLM`,
`MistralForCausalLM`, and any model using `ALL_ATTENTION_FUNCTIONS` across
`transformers` 4.48–5.x:

  - Prefill (`q_len > 1`, including chunked prefill): executes exact BF16 causal
    SDPA (with automatic memory-safe Q-tiling when Flash/cuDNN is unavailable on
    long prefill) while compressing K/V into per-layer `GeoKVLayerCache`.
  - Autoregressive decode (`q_len == 1`): dispatches DIRECTLY to GeoKV's 2-kernel
    fused Split-KV Triton decode (`GeoKVLayerCache.decode_attention`) — NEVER
    materializing dequantized BF16 K/V tensors during decode!
  - Full `model.generate(...)` and batched left-padded `attention_mask` support.
  - Honest model-wide `measure_allocated_memory()` counting every single tensor
    across all layers + shared rotation/codebooks + shared device scratch once.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .accounting import MemoryBreakdown, measure_torch_tensor_bytes
from .cache import GeoKVLayerCache, parse_attention_mask_bounds
from .config import GeoKVConfig
from .kernels.decode_fused import DeviceScratchPool


# Thread-local active cache binding set by forward hook when past_key_values/cache is GeoKVHFCache
_TLS = threading.local()


def _get_active_cache() -> Optional["GeoKVHFCache"]:
    return getattr(_TLS, "cache", None)


def _set_active_cache(cache: Optional["GeoKVHFCache"]) -> None:
    _TLS.cache = cache


def get_layer_sliding_window(
    module: Any,
    config: Any = None,
    layer_idx: Optional[int] = None,
    kwargs_sliding_window: Optional[int] = None,
) -> Optional[int]:
    """Resolve effective positive sliding window for a single attention layer, or None."""
    if kwargs_sliding_window is not None:
        sw = int(kwargs_sliding_window)
        return sw if sw > 0 else None
    if hasattr(module, "sliding_window"):
        mod_sw = getattr(module, "sliding_window")
        if mod_sw is None:
            return None
        sw = int(mod_sw)
        return sw if sw > 0 else None
    cfg = config if config is not None else getattr(module, "config", None)
    if cfg is None:
        return None
    cfg_sw = getattr(cfg, "sliding_window", None)
    if cfg_sw is None or int(cfg_sw) <= 0:
        return None
    idx = layer_idx if layer_idx is not None else getattr(module, "layer_idx", None)
    layer_types = getattr(cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and idx is not None and 0 <= int(idx) < len(layer_types):
        return int(cfg_sw) if layer_types[int(idx)] == "sliding_attention" else None
    use_sw = getattr(cfg, "use_sliding_window", None)
    if use_sw is False:
        return None
    if use_sw is True:
        max_wl = getattr(cfg, "max_window_layers", None)
        if max_wl is not None and idx is not None and int(idx) < int(max_wl):
            return None
    if getattr(module, "is_sliding", None) is False:
        return None
    return int(cfg_sw)


def _intersect_mask_bounds(
    pad_a: Optional[torch.Tensor],
    val_a: Optional[torch.Tensor],
    pad_b: Optional[torch.Tensor],
    val_b: Optional[torch.Tensor],
    total_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Intersect two optional `(pad_lens, valid_lens)` bound pairs on `device`."""
    if pad_a is None and val_a is None:
        return pad_b, val_b
    if pad_b is None and val_b is None:
        return pad_a, val_a
    p_a = (
        pad_a.to(device=device, dtype=torch.int32)
        if pad_a is not None
        else torch.zeros((batch_size,), device=device, dtype=torch.int32)
    )
    p_b = (
        pad_b.to(device=device, dtype=torch.int32)
        if pad_b is not None
        else torch.zeros((batch_size,), device=device, dtype=torch.int32)
    )
    v_a = (
        val_a.to(device=device, dtype=torch.int32)
        if val_a is not None
        else torch.full((batch_size,), total_len, device=device, dtype=torch.int32)
    )
    v_b = (
        val_b.to(device=device, dtype=torch.int32)
        if val_b is not None
        else torch.full((batch_size,), total_len, device=device, dtype=torch.int32)
    )
    return torch.maximum(p_a, p_b), torch.minimum(v_a, v_b)


def resolve_decode_mask_bounds(
    cache: Any,
    attention_mask: Optional[torch.Tensor],
    total_len: int,
    sliding_window: Optional[int],
    batch_size: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute effective decode `(pad_lens, valid_lens)` combining step padding, per-layer
    4D/2D `attention_mask`, and per-layer `sliding_window` with once-per-unique-mask caching."""
    pad_l: Optional[torch.Tensor] = cache._step_pad_lens if cache._step_mask_parsed else None
    val_l: Optional[torch.Tensor] = cache._step_valid_lens if cache._step_mask_parsed else None

    if attention_mask is not None:
        mask_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = (
            cache._step_mask_cache
        )
        mkey = (id(attention_mask), total_len)
        cached = mask_cache.get(mkey)
        if cached is not None and cached[0] is attention_mask:
            lp, lv = cached[1], cached[2]
        else:
            lp, lv = parse_attention_mask_bounds(attention_mask, total_len)
            mask_cache[mkey] = (attention_mask, lp, lv)
        pad_l, val_l = _intersect_mask_bounds(pad_l, val_l, lp, lv, total_len, batch_size, device)

    if sliding_window is not None and sliding_window > 0 and total_len > sliding_window:
        win_start = total_len - int(sliding_window)
        win_pad = torch.full((batch_size,), win_start, device=device, dtype=torch.int32)
        win_val = torch.full((batch_size,), total_len, device=device, dtype=torch.int32)
        pad_l, val_l = _intersect_mask_bounds(pad_l, val_l, win_pad, win_val, total_len, batch_size, device)

    return pad_l, val_l


def _apply_sliding_window_to_mask(
    attention_mask: Optional[torch.Tensor],
    q_start: int,
    q_len: int,
    k_len: int,
    sliding_window: Optional[int],
    is_causal: bool,
    device: torch.device,
    dtype: torch.dtype,
    as_additive: bool = False,
) -> Optional[torch.Tensor]:
    """Intersect optional `attention_mask` with causal + `sliding_window` bounds for `[q_start..q_start+q_len)`."""
    sw_active = sliding_window is not None and sliding_window > 0 and k_len > sliding_window
    if not sw_active and attention_mask is not None:
        return attention_mask
    if not sw_active and attention_mask is None:
        return None

    q_pos = torch.arange(q_start, q_start + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(0, k_len, device=device).unsqueeze(0)
    allow = k_pos > (q_pos - int(sliding_window))  # type: ignore[arg-type]
    if is_causal:
        allow = allow & (k_pos <= q_pos)
    allow_4d = allow.view(1, 1, q_len, k_len)

    if attention_mask is None:
        if as_additive:
            return torch.where(allow_4d, 0.0, float("-inf")).to(dtype=dtype)
        return allow_4d

    am = attention_mask
    if am.ndim == 2:
        am_b = (am[:, :k_len] if am.dtype == torch.bool else (am[:, :k_len] != 0)).view(am.shape[0], 1, 1, k_len)
        comb = (am_b & allow_4d) | (k_pos.view(1, 1, 1, k_len) == q_pos.view(1, 1, q_len, 1))
        if as_additive:
            return torch.where(comb, 0.0, float("-inf")).to(dtype=dtype)
        return comb

    if am.dtype == torch.bool:
        comb = am & allow_4d
        if as_additive:
            return torch.where(comb, 0.0, float("-inf")).to(dtype=dtype)
        return comb

    am_f = am if am.dtype == dtype else am.to(dtype=dtype)
    return torch.where(allow_4d, am_f, float("-inf")).to(dtype=dtype)


def _prefill_sdpa_memory_safe(
    q: torch.Tensor,          # [B, H_q, Q_len, D]
    k: torch.Tensor,          # [B, H_kv, K_len, D]
    v: torch.Tensor,          # [B, H_kv, K_len, D]
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    is_causal: bool,
    q_tile: int = 256,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Run exact BF16 prefill SDPA using fused cuDNN/Flash/Memory-Efficient kernels with bounded VRAM."""
    b, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    k_len = k.shape[2]
    g = h_q // h_kv
    sw_active = sliding_window is not None and sliding_window > 0 and k_len > sliding_window

    # 1. Native fused GQA backends with `is_causal=True` ONLY when q_len == k_len, no explicit mask,
    #    and no active sliding window! (PyTorch `is_causal=True` has no sliding-window support and
    #    uses a top-left mask, NOT bottom-right, when q_len < k_len!)
    if attention_mask is None and not sw_active and (not is_causal or q_len == k_len):
        backends = (
            (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION)
            if q_len > 1
            else (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION)
        )
        for bk in backends:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with sdpa_kernel(bk):
                        return F.scaled_dot_product_attention(
                            q, k, v, attn_mask=None, is_causal=(is_causal and q_len == k_len), scale=scaling, enable_gqa=(g > 1)
                        )
            except Exception:
                pass

    # 2. Fused Memory-Efficient SDPA for chunked/masked/sliding-window prefill (5x-10x faster than MATH!).
    #    PyTorch's EFFICIENT_ATTENTION does not support enable_gqa=True on CUDA, so we expand KV
    #    either all-at-once (when <= 256 MB) or 1 KV-head group at a time to bound peak VRAM.
    if q.is_cuda and q_len > 1:
        eff_mask = attention_mask
        if eff_mask is not None and not sw_active:
            if eff_mask.dtype == torch.bool:
                eff_mask = torch.where(eff_mask, 0.0, float("-inf")).to(dtype=q.dtype)
            elif eff_mask.dtype != q.dtype:
                eff_mask = eff_mask.to(dtype=q.dtype)
        use_square_causal = (eff_mask is None) and (not sw_active) and is_causal and (q_len == k_len)
        need_br_causal = ((eff_mask is None) and is_causal and (q_len < k_len)) or sw_active

        def _run_eff_chunk(q_c: torch.Tensor, k_c: torch.Tensor, v_c: torch.Tensor, m_c: Optional[torch.Tensor], sq_c: bool) -> torch.Tensor:
            kc_len = k_c.shape[2]
            exp_b = 2 * b * h_q * kc_len * d * k_c.element_size()
            if g == 1 or exp_b <= 256_000_000:
                k_e = k_c if g == 1 else k_c.repeat_interleave(g, dim=1)
                v_e = v_c if g == 1 else v_c.repeat_interleave(g, dim=1)
                return F.scaled_dot_product_attention(
                    q_c, k_e, v_e, attn_mask=m_c, is_causal=sq_c, scale=scaling
                )
            out_c = torch.empty_like(q_c)
            for h in range(h_kv):
                qh = q_c[:, h * g : (h + 1) * g, :, :]
                kh = k_c[:, h : h + 1, :, :].expand(b, g, kc_len, d)
                vh = v_c[:, h : h + 1, :, :].expand(b, g, kc_len, d)
                mh = None if m_c is None else (
                    m_c if (m_c.ndim < 4 or m_c.shape[1] == 1) else m_c[:, h * g : (h + 1) * g, :, :]
                )
                out_c[:, h * g : (h + 1) * g, :, :] = F.scaled_dot_product_attention(
                    qh, kh, vh, attn_mask=mh, is_causal=sq_c, scale=scaling
                )
            return out_c

        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                if need_br_causal:
                    past_len = k_len - q_len
                    # Bound mask VRAM strictly <= 128 MB even at 64K-128K chunked prefill!
                    q_step = max(256, min(q_len, 64_000_000 // max(1, b * k_len)))
                    if q_step >= q_len:
                        if sw_active:
                            cm = _apply_sliding_window_to_mask(
                                attention_mask, past_len, q_len, k_len,
                                sliding_window, is_causal, q.device, q.dtype, as_additive=True,
                            )
                        else:
                            q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
                            k_pos = torch.arange(0, k_len, device=q.device).unsqueeze(0)
                            cm = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(dtype=q.dtype).view(1, 1, q_len, k_len)
                        return _run_eff_chunk(q, k, v, cm, False)
                    out_eff = torch.empty_like(q)
                    for qs in range(0, q_len, q_step):
                        qe = min(qs + q_step, q_len)
                        k_end = (past_len + qe) if is_causal else k_len
                        am_sub = None
                        if attention_mask is not None:
                            am_sub = (
                                attention_mask[:, :, qs:qe, :k_end]
                                if attention_mask.ndim == 4
                                else attention_mask[:, :k_end]
                            )
                        if sw_active:
                            cm = _apply_sliding_window_to_mask(
                                am_sub, past_len + qs, qe - qs, k_end,
                                sliding_window, is_causal, q.device, q.dtype, as_additive=True,
                            )
                        else:
                            q_pos = torch.arange(past_len + qs, past_len + qe, device=q.device).unsqueeze(1)
                            k_pos = torch.arange(0, k_end, device=q.device).unsqueeze(0)
                            cm = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(dtype=q.dtype).view(1, 1, qe - qs, k_end)
                        out_eff[:, :, qs:qe, :] = _run_eff_chunk(
                            q[:, :, qs:qe, :], k[:, :, :k_end, :], v[:, :, :k_end, :], cm, False
                        )
                    return out_eff
                return _run_eff_chunk(q, k, v, eff_mask, use_square_causal)
        except Exception:
            pass

    # 3. Small sequence direct path (still handling bottom-right causal AND sliding_window!)
    if q_len <= q_tile and (b * h_q * q_len * k_len * 4) < 256_000_000:
        past_len = k_len - q_len
        if sw_active:
            cmask = _apply_sliding_window_to_mask(
                attention_mask, past_len, q_len, k_len,
                sliding_window, is_causal, q.device, q.dtype, as_additive=False,
            )
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=cmask, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
        if attention_mask is None and is_causal and q_len < k_len:
            q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(0, k_len, device=q.device).unsqueeze(0)
            cmask = k_pos <= q_pos
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=cmask, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=(is_causal and attention_mask is None and q_len == k_len),
            scale=scaling, enable_gqa=(g > 1),
        )

    out = torch.empty_like(q)
    past_len = k_len - q_len
    # Bound per-tile score buffer strictly under ~256 MB even if MATH fallback is used
    eff_tile = min(q_tile, max(32, 64_000_000 // max(1, b * h_q * k_len)))

    for qs in range(0, q_len, eff_tile):
        qe = min(qs + eff_tile, q_len)
        q_blk = q[:, :, qs:qe, :]
        # Tokens after past_len + qe are strictly masked in causal attention -> skip them!
        k_end = (past_len + qe) if is_causal else k_len
        k_blk = k[:, :, :k_end, :]
        v_blk = v[:, :, :k_end, :]

        if sw_active:
            am_sub = None
            if attention_mask is not None:
                am_sub = (
                    attention_mask[:, :, qs:qe, :k_end]
                    if attention_mask.ndim == 4
                    else attention_mask[:, :k_end]
                )
            m_blk = _apply_sliding_window_to_mask(
                am_sub, past_len + qs, qe - qs, k_end,
                sliding_window, is_causal, q.device, q.dtype, as_additive=False,
            )
            out[:, :, qs:qe, :] = F.scaled_dot_product_attention(
                q_blk, k_blk, v_blk, attn_mask=m_blk, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
        elif attention_mask is not None:
            m_blk = attention_mask[:, :, qs:qe, :k_end] if attention_mask.ndim == 4 else attention_mask[:, :k_end]
            out[:, :, qs:qe, :] = F.scaled_dot_product_attention(
                q_blk, k_blk, v_blk, attn_mask=m_blk, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
        elif is_causal:
            # Explicit small causal mask for tile [qs..qe) attending to [0..past_len+qe)
            q_pos = torch.arange(past_len + qs, past_len + qe, device=q.device).unsqueeze(1)
            k_pos = torch.arange(0, k_end, device=q.device).unsqueeze(0)
            cmask = k_pos <= q_pos  # bool [tile, k_end]
            out[:, :, qs:qe, :] = F.scaled_dot_product_attention(
                q_blk, k_blk, v_blk, attn_mask=cmask, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
        else:
            out[:, :, qs:qe, :] = F.scaled_dot_product_attention(
                q_blk, k_blk, v_blk, attn_mask=None, is_causal=False, scale=scaling, enable_gqa=(g > 1)
            )
    return out


class GeoKVHFCache(Cache):
    """Drop-in HuggingFace `Cache` backed by per-layer `GeoKVLayerCache` compressed KV stores.

    Compatible with both `transformers` 4.48+ and 5.x (`past_key_values` / `cache`).
    """

    def __init__(
        self,
        config: GeoKVConfig | None = None,
        num_layers: Optional[int] = None,
        expected_total_len: Optional[int] = None,
        grow_chunk: int = 128,
        profile_prefill: bool = False,
    ) -> None:
        # Avoid transformers 5.x Cache.__init__ requiring layer classes; initialize minimal attrs cleanly
        self.layers: List[Any] = []
        self.geokv_config: GeoKVConfig = GeoKVConfig() if config is None else config
        self.num_layers = num_layers
        self.expected_total_len = expected_total_len
        self.grow_chunk = grow_chunk
        self.profile_prefill = bool(profile_prefill)
        self.layer_caches: Dict[int, GeoKVLayerCache] = {}
        self._last_was_chunked_prefill: Dict[int, bool] = {}
        self.decode_kernel_calls: int = 0
        self.prefill_calls: int = 0
        self.dequant_calls: int = 0
        self.dequant_bytes_reconstructed: int = 0
        self.dequant_time_s: float = 0.0
        self.append_quant_time_s: float = 0.0
        self.prefill_sdpa_time_s: float = 0.0
        self._seen_tokens: int = 0
        self._step_pad_lens: Optional[torch.Tensor] = None
        self._step_valid_lens: Optional[torch.Tensor] = None
        self._step_mask_parsed: bool = False
        self._step_mask_cache: Dict[
            Tuple[int, int], Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = {}

    def __len__(self) -> int:
        if self.num_layers is not None:
            return self.num_layers
        return len(self.layer_caches)

    @property
    def is_initialized(self) -> bool:
        return len(self.layer_caches) > 0

    @property
    def has_previous_state(self) -> bool:
        return self.get_seq_length(0) > 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_croppable(self) -> bool:
        return False

    @property
    def batch_size(self) -> int:
        if not self.layer_caches:
            return -1
        return next(iter(self.layer_caches.values())).batch_size

    @property
    def is_linear(self) -> List[bool]:
        """Required by transformers 5.24+ (`not all(cache.is_linear)` must be True when `layers == []`)."""
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_dummy(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    @property
    def is_sliding(self) -> List[bool]:
        n = len(self) if len(self) > 0 else 1
        return [False] * n

    def get_seq_length(self, layer_idx: int = 0) -> int:
        lc = self.layer_caches.get(layer_idx)
        if lc is None:
            return 0
        return lc.total_len

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any, layer_idx: int = 0) -> Tuple[int, int]:
        """Compatible with transformers 5.x (int or Tensor cache_position) and 4.x."""
        if isinstance(query_length, torch.Tensor):
            q_len = int(query_length.shape[0])
        else:
            q_len = int(query_length)
        kv_len = self.get_seq_length(layer_idx) + q_len
        return kv_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append K/V into compressed `GeoKVLayerCache`.

        - When `q_len == 1` (decode): appends into compressed cache with ZERO BF16
          full-sequence materialization; returns `(key_states, value_states)` as lightweight
          passthroughs while `geokv_attention_forward` executes the fused Triton kernel directly.
        - When `q_len > 1` (prefill): appends into compressed cache and returns either
          `(key_states, value_states)` directly (first prefill chunk, zero extra copy) or
          transiently dequantized `(k_all, v_all)` for subsequent chunks of chunked prefill.
        """
        b, h_kv, t, d = key_states.shape
        lc = self.layer_caches.get(layer_idx)
        prev_len = 0 if lc is None else lc.total_len

        if lc is None:
            lc = GeoKVLayerCache(
                batch_size=b,
                num_kv_heads=h_kv,
                head_dim=d,
                config=self.geokv_config,
                device=key_states.device,
                grow_chunk=self.grow_chunk,
                expected_total_len=self.expected_total_len,
            )
            self.layer_caches[layer_idx] = lc

        # Preserve exact unquantized [sinks | local | incoming] K/V BEFORE committing any
        # first-flush transform fit on a continuation chunk so suffix tokens cannot leak into
        # earlier positions' logits through transform statistics.
        was_unquant_continuation = t > 1 and prev_len > 0 and lc.quant_len == 0
        k_exact: Optional[torch.Tensor] = None
        v_exact: Optional[torch.Tensor] = None
        if was_unquant_continuation:
            k_exact, v_exact = lc.exact_unquant_kv_with_incoming(key_states, value_states)

        pad_for_append = self._step_pad_lens if (prev_len == 0 and self._step_pad_lens is not None) else None
        if self.profile_prefill and t > 1:
            if key_states.is_cuda:
                torch.cuda.synchronize(key_states.device)
            t_a0 = time.perf_counter()
            lc.append(
                key_states,
                value_states,
                expected_total_len=self.expected_total_len,
                pad_lens=pad_for_append,
            )
            if key_states.is_cuda:
                torch.cuda.synchronize(key_states.device)
            self.append_quant_time_s += time.perf_counter() - t_a0
        else:
            lc.append(
                key_states,
                value_states,
                expected_total_len=self.expected_total_len,
                pad_lens=pad_for_append,
            )
        if layer_idx == 0:
            self._seen_tokens = lc.total_len

        if t == 1:
            # Decode step: NEVER materialize dequantized BF16 KV cache!
            self._last_was_chunked_prefill[layer_idx] = False
            return key_states, value_states

        if prev_len == 0:
            # Single-shot or first chunk of prefill: use exact BF16 tensors directly!
            self._last_was_chunked_prefill[layer_idx] = False
            return key_states, value_states

        if was_unquant_continuation:
            assert k_exact is not None and v_exact is not None
            self._last_was_chunked_prefill[layer_idx] = True
            return k_exact, v_exact

        # Subsequent chunk of chunked prefill (transform already fixed on earlier chunks):
        # transiently reconstruct this ONE layer for causal SDPA.
        self._last_was_chunked_prefill[layer_idx] = True
        if self.profile_prefill and key_states.is_cuda:
            torch.cuda.synchronize(key_states.device)
        t_dq0 = time.perf_counter()
        k_rec, v_rec = lc.dequantize_all_bf16()
        if self.profile_prefill and key_states.is_cuda:
            torch.cuda.synchronize(key_states.device)
        self.dequant_time_s += time.perf_counter() - t_dq0
        self.dequant_calls += 1
        self.dequant_bytes_reconstructed += int(
            k_rec.numel() * k_rec.element_size() + v_rec.numel() * v_rec.element_size()
        )
        return k_rec, v_rec

    def prefill_profile_summary(self) -> Dict[str, Any]:
        """Return continuation-chunk prefill profiling telemetry."""
        return {
            "prefill_calls": self.prefill_calls,
            "dequant_calls": self.dequant_calls,
            "dequant_bytes_reconstructed": self.dequant_bytes_reconstructed,
            "dequant_mib_reconstructed": round(self.dequant_bytes_reconstructed / (1024 * 1024), 2),
            "dequant_time_ms": round(self.dequant_time_s * 1000.0, 2),
            "append_quant_time_ms": round(self.append_quant_time_s * 1000.0, 2),
            "prefill_sdpa_time_ms": round(self.prefill_sdpa_time_s * 1000.0, 2),
        }

    def reset(self) -> None:
        """Reset cache back to an empty, freshly initialized state."""
        self.layer_caches.clear()
        self._last_was_chunked_prefill.clear()
        self.decode_kernel_calls = 0
        self.prefill_calls = 0
        self.dequant_calls = 0
        self.dequant_bytes_reconstructed = 0
        self.dequant_time_s = 0.0
        self.append_quant_time_s = 0.0
        self.prefill_sdpa_time_s = 0.0
        self._seen_tokens = 0
        self._step_pad_lens = None
        self._step_valid_lens = None
        self._step_mask_parsed = False
        self._step_mask_cache.clear()

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("GeoKVHFCache does not currently support in-place crop().")

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        idx = beam_idx.to(dtype=torch.long)
        for lc in self.layer_caches.values():
            lc.reorder_batch(idx)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices.to(dtype=torch.long))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if int(repeats) <= 0:
            raise ValueError(f"repeats must be positive, got {repeats}")
        if not self.layer_caches:
            return
        cur_b = self.batch_size
        idx = torch.arange(cur_b, dtype=torch.long).repeat_interleave(int(repeats))
        self.reorder_cache(idx)

    def measure_allocated_memory(self) -> MemoryBreakdown:
        """Exact deduplicated model-wide allocated GPU KV memory across ALL layers + shared assets
        + all live scratch workspaces, separating estimated scalar metadata from measured storage."""
        if not self.layer_caches:
            return MemoryBreakdown(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                estimated_metadata_bytes=0,
                measured_tensor_bytes=0,
                peak_device_allocated_bytes=None,
            )

        sample = next(iter(self.layer_caches.values()))
        t_map: Dict[str, Optional[torch.Tensor]] = {}
        layer_order = sorted(self.layer_caches.keys())
        for l_idx in layer_order:
            t_map.update(self.layer_caches[l_idx].layer_storage_tensors(prefix=f"L{l_idx}"))

        asset_keys: List[str] = []
        for k_a, v_a in sample.assets.runtime_asset_tensors(self.geokv_config.codec).items():
            key = f"shared_asset_{k_a}"
            t_map[key] = v_a
            asset_keys.append(key)

        scratch_keys: List[str] = []
        for k_s, v_s in DeviceScratchPool.get(sample.device).live_tensors().items():
            key = f"shared_scratch_{k_s}"
            t_map[key] = v_s
            scratch_keys.append(key)

        tb = measure_torch_tensor_bytes(t_map)
        k_pay = v_pay = k_sc = v_sc = sink_b = loc_b = pre_b = tensor_meta_b = bf16_b = 0
        for l_idx in layer_order:
            lc = self.layer_caches[l_idx]
            p = f"L{l_idx}_"
            k_pay += tb[f"{p}k_a"] + tb[f"{p}k_b"]
            v_pay += tb[f"{p}v_a"] + tb[f"{p}v_b"]
            k_sc += tb[f"{p}k_scale"]
            v_sc += tb[f"{p}v_scale"]
            u_tot = tb[f"{p}unquant_k"] + tb[f"{p}unquant_v"]
            if lc.unquant_cap > 0:
                s_b = (u_tot * lc.sink_cap) // lc.unquant_cap
                sink_b += s_b
                loc_b += u_tot - s_b
            pre_b += sum(val for k_n, val in tb.items() if k_n.startswith(f"{p}tf_"))
            tensor_meta_b += tb[f"{p}sink_offsets"] + tb[f"{p}pad_lens"]
            bf16_b += 2 * lc.batch_size * lc.num_kv_heads * lc.total_len * lc.head_dim * 2

        shared_b = sum(tb[k] for k in asset_keys) + sum(tb[k] for k in scratch_keys)
        est_meta_b = 64 * len(layer_order)
        meta_b = tensor_meta_b + est_meta_b
        measured_tensor_b = sum(tb.values())
        peak_dev_b = (
            int(torch.cuda.max_memory_allocated(sample.device))
            if sample.device.type == "cuda"
            else None
        )
        return MemoryBreakdown(
            batch_size=sample.batch_size,
            num_layers=len(self.layer_caches),
            num_kv_heads=sample.num_kv_heads,
            seq_len=sample.total_len,
            head_dim=sample.head_dim,
            k_payload_bytes=k_pay,
            v_payload_bytes=v_pay,
            k_scale_bytes=k_sc,
            v_scale_bytes=v_sc,
            sink_bytes=sink_b,
            local_bytes=loc_b,
            precond_bytes=pre_b,
            shared_asset_bytes=shared_b,
            metadata_bytes=meta_b,
            bf16_total_bytes=bf16_b,
            estimated_metadata_bytes=est_meta_b,
            measured_tensor_bytes=measured_tensor_b,
            peak_device_allocated_bytes=peak_dev_b,
        )


def geokv_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,            # [B, H_q, Q_len, D]
    key: torch.Tensor,              # [B, H_kv, K_len, D]
    value: torch.Tensor,            # [B, H_kv, K_len, D]
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """Registered HF attention implementation dispatching decode directly to fused GeoKV Triton."""
    scale = (1.0 / math.sqrt(float(query.shape[-1]))) if scaling is None else float(scaling)
    sw = get_layer_sliding_window(module, kwargs_sliding_window=kwargs.get("sliding_window"))
    cache = _get_active_cache()

    if cache is not None and query.shape[2] == 1:
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is not None and layer_idx in cache.layer_caches:
            lc = cache.layer_caches[layer_idx]
            pad_l, val_l = resolve_decode_mask_bounds(
                cache=cache,
                attention_mask=attention_mask,
                total_len=lc.total_len,
                sliding_window=sw,
                batch_size=int(query.shape[0]),
                device=query.device,
            )
            out = lc.decode_attention(
                query,
                sm_scale=scale,
                pad_lens=pad_l,
                valid_lens=val_l,
            )
            cache.decode_kernel_calls += 1
            # HF attention contract expects [B, Q_len, H_q, D]
            return out.transpose(1, 2).contiguous(), None

    # Prefill (q_len > 1) or standard DynamicCache fallback
    if cache is not None:
        cache.prefill_calls += 1
    causal_flag = (query.shape[2] > 1) if is_causal is None else bool(is_causal)
    if cache is not None and cache.profile_prefill and query.shape[2] > 1:
        if query.is_cuda:
            torch.cuda.synchronize(query.device)
        t_s0 = time.perf_counter()
        attn_out = _prefill_sdpa_memory_safe(
            query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag,
            sliding_window=sw,
        )
        if query.is_cuda:
            torch.cuda.synchronize(query.device)
        cache.prefill_sdpa_time_s += time.perf_counter() - t_s0
    else:
        attn_out = _prefill_sdpa_memory_safe(
            query, key, value, attention_mask=attention_mask, scaling=scale, is_causal=causal_flag,
            sliding_window=sw,
        )
    return attn_out.transpose(1, 2).contiguous(), None


def register_geokv_attention() -> None:
    """Register `'geokv'` in HuggingFace `ALL_ATTENTION_FUNCTIONS` and `ALL_MASK_ATTENTION_FUNCTIONS` (idempotent)."""
    ALL_ATTENTION_FUNCTIONS["geokv"] = geokv_attention_forward
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask_fn = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if sdpa_mask_fn is not None:
            if "geokv" not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS["geokv"] = sdpa_mask_fn
            # transformers 5.x `_preprocess_mask_arguments` checks `_global_mapping` directly!
            gm = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if isinstance(gm, dict) and "geokv" not in gm:
                gm["geokv"] = sdpa_mask_fn
    except ImportError:
        pass


def patch_model_with_geokv(model: torch.nn.Module) -> Any:
    """Enable GeoKV fused Triton decode on a HuggingFace CausalLM model.

    Sets `model.config._attn_implementation = "geokv"` and installs a lightweight
    forward pre/post hook on the base transformer to bind `GeoKVHFCache` whenever
    passed as `past_key_values` or `cache`. Non-GeoKV caches fall back seamlessly
    to BF16 SDPA.

    Returns an opaque handle that can be passed to `unpatch_model_from_geokv(model, handle)`.
    """
    register_geokv_attention()
    orig_impl = getattr(model.config, "_attn_implementation", "sdpa")
    model.config._attn_implementation = "geokv"
    # Also set on inner model config if separate
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "geokv"

    def _pre_hook(mod: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        c = kwargs.get("past_key_values", None)
        if c is None:
            c = kwargs.get("cache", None)
        if not isinstance(c, GeoKVHFCache):
            found = None
            for a in args:
                if isinstance(a, GeoKVHFCache):
                    found = a
                    break
            c = found
        _set_active_cache(c)
        if isinstance(c, GeoKVHFCache):
            c._step_mask_cache.clear()
            # Validate & parse model-level attention_mask BEFORE layer 0 mutates cache state!
            am = kwargs.get("attention_mask", None)
            if am is None and len(args) >= 2 and isinstance(args[1], (torch.Tensor, dict)):
                am = args[1]
            if am is None:
                c._step_pad_lens = None
                c._step_valid_lens = None
                c._step_mask_parsed = False
            elif isinstance(am, dict):
                for v_m in am.values():
                    if isinstance(v_m, torch.Tensor) and v_m.shape[-1] > 0:
                        parse_attention_mask_bounds(v_m, int(v_m.shape[-1]))
                c._step_pad_lens = None
                c._step_valid_lens = None
                c._step_mask_parsed = False
            elif isinstance(am, torch.Tensor):
                if am.shape[-1] > 0:
                    pad_l, val_l = parse_attention_mask_bounds(am, int(am.shape[-1]))
                else:
                    pad_l, val_l = None, None
                c._step_pad_lens = pad_l
                c._step_valid_lens = val_l
                c._step_mask_parsed = True
            else:
                raise ValueError(f"Unsupported attention_mask type: {type(am).__name__}")

    def _post_hook(mod: torch.nn.Module, args: tuple, output: Any) -> None:
        c = _get_active_cache()
        if isinstance(c, GeoKVHFCache):
            c._step_pad_lens = None
            c._step_valid_lens = None
            c._step_mask_parsed = False
            c._step_mask_cache.clear()
        _set_active_cache(None)

    h_pre = base.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h_post = base.register_forward_hook(_post_hook)
    return (orig_impl, h_pre, h_post)


def unpatch_model_from_geokv(model: torch.nn.Module, handle: Any) -> None:
    """Restore original HuggingFace attention implementation and remove GeoKV hooks."""
    orig_impl, h_pre, h_post = handle
    h_pre.remove()
    h_post.remove()
    _set_active_cache(None)
    model.config._attn_implementation = orig_impl
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = orig_impl


@contextlib.contextmanager
def geokv_patched(model: torch.nn.Module) -> Iterator[None]:
    """Context manager patching a HuggingFace model with GeoKV and cleanly restoring it on exit."""
    handle = patch_model_with_geokv(model)
    try:
        yield
    finally:
        unpatch_model_from_geokv(model, handle)
