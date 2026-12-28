"""Dense Single-Pass Layerwise Flash Prefill for `GeoKVHFCache` (Zero Repeated Reconstruction).

Eliminates the O(C^2) `dequantize_all_bf16()` reconstruction tax of continuation-chunked
prefill in `GeoKVHFCache`:

  1. Executes transformer layers `l = 0 .. L-1` strictly one layer at a time.
  2. Keeps hidden states `H [B, T, hidden]` on GPU whenever free VRAM permits (`h_staging="auto"`,
     zero CPU<->GPU PCIe transfers — e.g., only 128 MiB at 32K for hidden=2048!), falling back
     cleanly to CPU RAM when VRAM is tight.
  3. For each layer `l`:
       - Keeps ONLY ONE layer's BF16 `(K_l, V_l)` live on GPU (or CPU-tiled online FlashAttention
         if a single layer exceeds `max_layer_kv_gpu_mb`).
       - Unmasked full-attention path (when `q_layer` fits budget): projects Q/K/V in chunks,
         runs ONE native `FLASH_ATTENTION` / `CUDNN_ATTENTION` GQA causal SDPA call (`enable_gqa=True`,
         zero KV head expansion, zero mask tensor allocation), then runs O-proj + MLP in chunks.
       - Masked / left-padded / sliding-window / tight-VRAM path: single-pass causal chunk loop
         (reads `H`, runs `input_layernorm` and `rotary_emb` ONCE per chunk, updates `H` in place)
         honoring both left-padding `attention_mask` and per-layer `sliding_window`.
       - Quantizes and packs `(K_l, V_l)` into `GeoKVLayerCache` **EXACTLY ONCE** (`0` calls to
         `dequantize_all_bf16()`), then frees BF16 `(K_l, V_l)` before advancing to layer `l + 1`.
  4. Runs final RMSNorm + `lm_head` only on the final token (or all tokens if `return_all_logits=True`).

Compatible with Qwen2/2.5/3 (optional `q_norm`/`k_norm`), Llama-3/3.1/3.2, and Mistral
(including `sliding_window`) across `transformers` 4.48–5.27+.
"""

from __future__ import annotations

import gc
import math
import time
import warnings
from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cache import GeoKVLayerCache, parse_attention_mask_bounds
from .hf_cache import GeoKVHFCache, _prefill_sdpa_memory_safe, get_layer_sliding_window


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _sync_if_profiling(device: torch.device, profile: bool) -> float:
    if profile and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _online_causal_sdpa_cpu_kv(
    q_gpu: torch.Tensor,
    k_cpu: torch.Tensor,
    v_cpu: torch.Tensor,
    q_start: int,
    scaling: float,
    kv_block: int = 8192,
    key_valid_mask: Optional[torch.Tensor] = None,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Exact online-softmax tiled causal attention when a single layer's KV lives in CPU RAM."""
    b, h_q, q_len, d = q_gpu.shape
    h_kv = k_cpu.shape[1]
    k_end = k_cpu.shape[2]
    g = h_q // h_kv
    device = q_gpu.device
    sw_active = sliding_window is not None and sliding_window > 0
    k_min_needed = max(0, q_start - int(sliding_window) + 1) if sw_active else 0

    m_i = torch.full((b, h_q, q_len, 1), -float("inf"), device=device, dtype=torch.float32)
    l_i = torch.zeros((b, h_q, q_len, 1), device=device, dtype=torch.float32)
    o_i = torch.zeros((b, h_q, q_len, d), device=device, dtype=torch.float32)

    q_f = q_gpu.float() * scaling
    q_pos = torch.arange(q_start, q_start + q_len, device=device).view(1, 1, q_len, 1)

    for ks in range(k_min_needed, k_end, kv_block):
        ke = min(ks + kv_block, k_end)
        k_blk = k_cpu[:, :, ks:ke, :].to(device=device, dtype=torch.bfloat16)
        v_blk = v_cpu[:, :, ks:ke, :].to(device=device, dtype=torch.bfloat16)
        sub_step = 2048
        for s0 in range(0, ke - ks, sub_step):
            s1 = min(s0 + sub_step, ke - ks)
            k_sub = k_blk[:, :, s0:s1, :]
            v_sub = v_blk[:, :, s0:s1, :]
            if g > 1:
                k_sub = k_sub.repeat_interleave(g, dim=1)
                v_sub = v_sub.repeat_interleave(g, dim=1)
            scores = torch.matmul(q_f, k_sub.float().transpose(-1, -2))
            k_pos_lo = ks + s0
            k_pos_hi = ks + s1
            need_win_mask = sw_active and (k_pos_lo <= (q_start + q_len - 1 - int(sliding_window)))  # type: ignore[arg-type]
            if k_pos_hi > q_start or key_valid_mask is not None or need_win_mask:
                k_pos = torch.arange(k_pos_lo, k_pos_hi, device=device).view(1, 1, 1, s1 - s0)
                allow = k_pos <= q_pos
                if sw_active:
                    allow = allow & (k_pos > (q_pos - int(sliding_window)))  # type: ignore[arg-type]
                if key_valid_mask is not None:
                    kv_sub = key_valid_mask[:, k_pos_lo:k_pos_hi].view(b, 1, 1, s1 - s0)
                    allow = (allow & kv_sub) | (k_pos == q_pos)
                scores = scores.masked_fill(~allow, -float("inf"))
            m_ij = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, m_ij)
            m_safe = torch.where(m_new > -1e30, m_new, torch.zeros_like(m_new))
            alpha = torch.where(m_i > -1e30, torch.exp(m_i - m_safe), torch.zeros_like(m_i))
            p = torch.where(scores > -1e30, torch.exp(scores - m_safe), torch.zeros_like(scores))
            l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
            o_i = o_i * alpha + torch.matmul(p.to(torch.bfloat16), v_sub).float()
            m_i = m_new
        del k_blk, v_blk

    return (o_i / l_i.clamp(min=1e-12)).to(q_gpu.dtype)


def _try_native_full_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
) -> Optional[torch.Tensor]:
    """Try zero-expansion native Flash/cuDNN GQA causal SDPA for full `[B, H, T, D]` layer."""
    g = q.shape[1] // k.shape[1]
    if not q.is_cuda:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, is_causal=True, scale=scaling, enable_gqa=(g > 1)
        )
    for bk in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with sdpa_kernel(bk):
                    return F.scaled_dot_product_attention(
                        q, k, v, attn_mask=None, is_causal=True, scale=scaling, enable_gqa=(g > 1)
                    )
        except Exception:
            pass
    return None


@torch.no_grad()
def prefill_layerwise_dense(
    model: torch.nn.Module,
    input_ids: torch.Tensor,                        # [B, T] long
    cache: GeoKVHFCache,
    attention_mask: Optional[torch.Tensor] = None,  # [B, T] 0/1 mask (left-padded supported)
    position_ids: Optional[torch.Tensor] = None,    # [B, T] long (optional explicit RoPE positions)
    q_chunk_size: int = 2048,
    h_staging: Literal["auto", "gpu", "cpu"] = "auto",
    max_layer_kv_gpu_mb: float = 1200.0,
    max_full_q_gpu_mb: float = 512.0,
    expected_gen_tokens: int = 0,
    return_all_logits: bool = False,
    profile: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run zero-reconstruction single-pass Layerwise Prefill directly into dense `GeoKVHFCache`.

    Preserves all P0 invariants:
      - Validates `attention_mask` contiguity and empty-cache precondition BEFORE mutating `cache`.
      - Strictly causal exact BF16 prefill (identical math to full-sequence BF16 forward, zero
        suffix-to-prefix leakage through quantization statistics).
      - Honors left-padded `attention_mask`, explicit `position_ids`, and per-layer `sliding_window`.
      - Packs each layer's `(K_l, V_l)` into `GeoKVLayerCache` **once** (`dequant_calls == 0`).
    """
    if cache.get_seq_length(0) > 0:
        raise ValueError(
            "prefill_layerwise_dense requires an empty GeoKVHFCache; "
            "use standard model(...) forward for continuation chunks."
        )

    t0 = _sync_if_profiling(next(model.parameters()).device, profile)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    base = model.model
    cfg = model.config

    b, seq_len = input_ids.shape
    num_layers = int(cfg.num_hidden_layers)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(cfg.num_key_value_heads)
    d = int(getattr(cfg, "head_dim", cfg.hidden_size // h_q))
    hidden_size = int(cfg.hidden_size)

    # 0. Validate attention_mask BEFORE mutating cache or allocating buffers!
    pad_lens: Optional[torch.Tensor] = None
    key_valid_full: Optional[torch.Tensor] = None
    pos_full: Optional[torch.Tensor] = None
    if attention_mask is not None:
        am_dev = attention_mask.to(device=device)
        if am_dev.ndim != 2 or am_dev.shape != (b, seq_len):
            raise ValueError(
                f"prefill_layerwise_dense expects 2D attention_mask [B, T]={(b, seq_len)}, "
                f"got {tuple(am_dev.shape)}"
            )
        pad_lens, _ = parse_attention_mask_bounds(am_dev, seq_len)
        key_valid_full = am_dev != 0
        if not bool(key_valid_full.all().item()):
            pos_full = key_valid_full.long().cumsum(dim=-1) - 1
            pos_full.masked_fill_(~key_valid_full, 0)
        else:
            key_valid_full = None
    if position_ids is not None:
        pos_full = position_ids.to(device=device, dtype=torch.long)

    cache.num_layers = num_layers
    eff_expected_len = max(
        seq_len + max(0, int(expected_gen_tokens)),
        int(cache.expected_total_len or 0),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Choose optimal H and 1-layer KV staging based on free GPU VRAM
    h_bytes = b * seq_len * hidden_size * 2
    one_kv_bytes = 2 * b * h_kv * seq_len * d * 2
    full_q_bytes = b * h_q * seq_len * d * 2
    est_geokv_bytes = int((2 * num_layers * b * h_kv * eff_expected_len * d * 3.0) / 8.0)

    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device)
        safety_b = 512 * 1024 * 1024
        if h_staging == "gpu":
            h_on_gpu = True
        elif h_staging == "cpu":
            h_on_gpu = False
        else:
            h_on_gpu = (h_bytes + one_kv_bytes + est_geokv_bytes + safety_b) < free_b
        kv_on_gpu = (one_kv_bytes <= int(max_layer_kv_gpu_mb * 1024 * 1024)) and (
            (one_kv_bytes + est_geokv_bytes + (h_bytes if h_on_gpu else 0) + 384 * 1024 * 1024) < free_b
        )
        can_full_q = (
            kv_on_gpu
            and key_valid_full is None
            and (full_q_bytes <= int(max_full_q_gpu_mb * 1024 * 1024))
            and (
                (2 * full_q_bytes + one_kv_bytes + est_geokv_bytes + (h_bytes if h_on_gpu else 0) + 384 * 1024 * 1024)
                < free_b
            )
        )
    else:
        h_on_gpu = True
        kv_on_gpu = True
        can_full_q = key_valid_full is None

    h_dev = device if h_on_gpu else torch.device("cpu")
    kv_dev = device if kv_on_gpu else torch.device("cpu")

    t_embed = t_proj_rope = t_sdpa = t_mlp = t_host_xfer = t_quant_pack = t_lm_head = 0.0
    host_xfer_bytes = 0
    native_full_sdpa_layers = 0

    # 1. Input embeddings
    ts = _sync_if_profiling(device, profile)
    h_buf = torch.empty((b, seq_len, hidden_size), dtype=dtype, device=h_dev)
    for s in range(0, seq_len, q_chunk_size):
        e = min(s + q_chunk_size, seq_len)
        ids_c = input_ids[:, s:e].to(device)
        emb = base.embed_tokens(ids_c)
        if h_on_gpu:
            h_buf[:, s:e, :] = emb
        else:
            tx = _sync_if_profiling(device, profile)
            h_buf[:, s:e, :] = emb.to("cpu")
            t_host_xfer += _sync_if_profiling(device, profile) - tx
            host_xfer_bytes += int(emb.numel() * emb.element_size())
        del ids_c, emb
    t_embed += _sync_if_profiling(device, profile) - ts

    dummy_x = torch.empty((1, 1, d), device=device, dtype=dtype)

    # 2. Layer-by-layer exact BF16 causal forward + single-shot GeoKV packing
    for l_idx in range(num_layers):
        layer = base.layers[l_idx]
        attn = layer.self_attn
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(d))))
        sw = get_layer_sliding_window(attn, config=cfg, layer_idx=l_idx)
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)

        k_layer = torch.empty((b, h_kv, seq_len, d), device=kv_dev, dtype=dtype)
        v_layer = torch.empty((b, h_kv, seq_len, d), device=kv_dev, dtype=dtype)

        use_full_sdpa = can_full_q and (sw is None)
        if use_full_sdpa:
            # Fast single-shot native Flash/cuDNN GQA causal SDPA:
            # Project Q/K/V in chunks -> 1 native GQA SDPA call -> chunked O-proj + MLP!
            q_layer = torch.empty((b, h_q, seq_len, d), device=device, dtype=dtype)
            for s in range(0, seq_len, q_chunk_size):
                e = min(s + q_chunk_size, seq_len)
                cn = e - s
                if h_on_gpu:
                    h_in = h_buf[:, s:e, :]
                else:
                    tx = _sync_if_profiling(device, profile)
                    h_in = h_buf[:, s:e, :].to(device)
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += int(h_in.numel() * h_in.element_size())

                tp = _sync_if_profiling(device, profile)
                h_norm = layer.input_layernorm(h_in)
                q_c = attn.q_proj(h_norm).view(b, cn, h_q, d).transpose(1, 2)
                k_c = attn.k_proj(h_norm).view(b, cn, h_kv, d).transpose(1, 2)
                v_c = attn.v_proj(h_norm).view(b, cn, h_kv, d).transpose(1, 2)
                if q_norm is not None:
                    q_c = q_norm(q_c)
                if k_norm is not None:
                    k_c = k_norm(k_c)
                pos_ids = (
                    pos_full[:, s:e]
                    if pos_full is not None
                    else torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                )
                cos, sin = base.rotary_emb(dummy_x, pos_ids)
                cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
                q_layer[:, :, s:e, :] = (q_c * cos_u) + (_rotate_half(q_c) * sin_u)
                k_layer[:, :, s:e, :] = (k_c * cos_u) + (_rotate_half(k_c) * sin_u)
                v_layer[:, :, s:e, :] = v_c
                t_proj_rope += _sync_if_profiling(device, profile) - tp
                del h_norm, q_c, k_c, v_c, cos, sin
                if not h_on_gpu:
                    del h_in

            ta = _sync_if_profiling(device, profile)
            attn_full = _try_native_full_causal_sdpa(q_layer, k_layer, v_layer, scaling)
            if attn_full is None:
                attn_full = _prefill_sdpa_memory_safe(
                    q_layer, k_layer, v_layer, attention_mask=None, scaling=scaling, is_causal=True
                )
            else:
                native_full_sdpa_layers += 1
            t_sdpa += _sync_if_profiling(device, profile) - ta
            del q_layer

            for s in range(0, seq_len, q_chunk_size):
                e = min(s + q_chunk_size, seq_len)
                cn = e - s
                if h_on_gpu:
                    h_in = h_buf[:, s:e, :]
                else:
                    tx = _sync_if_profiling(device, profile)
                    h_in = h_buf[:, s:e, :].to(device)
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += int(h_in.numel() * h_in.element_size())

                tm = _sync_if_profiling(device, profile)
                attn_flat = attn_full[:, :, s:e, :].transpose(1, 2).contiguous().view(b, cn, h_q * d)
                h_mid = h_in + attn.o_proj(attn_flat)
                h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
                t_mlp += _sync_if_profiling(device, profile) - tm

                if h_on_gpu:
                    h_buf[:, s:e, :] = h_out
                else:
                    tx = _sync_if_profiling(device, profile)
                    h_buf[:, s:e, :] = h_out.to("cpu")
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += int(h_out.numel() * h_out.element_size())
                    del h_in
                del attn_flat, h_mid, h_out
            del attn_full
        else:
            # Single-pass causal chunked loop (handles left-padding, sliding_window, CPU KV, tight VRAM)
            for s in range(0, seq_len, q_chunk_size):
                e = min(s + q_chunk_size, seq_len)
                cn = e - s
                if h_on_gpu:
                    h_in = h_buf[:, s:e, :]
                else:
                    tx = _sync_if_profiling(device, profile)
                    h_in = h_buf[:, s:e, :].to(device)
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += int(h_in.numel() * h_in.element_size())

                tp = _sync_if_profiling(device, profile)
                h_norm = layer.input_layernorm(h_in)
                q_c = attn.q_proj(h_norm).view(b, cn, h_q, d).transpose(1, 2)
                k_c = attn.k_proj(h_norm).view(b, cn, h_kv, d).transpose(1, 2)
                v_c = attn.v_proj(h_norm).view(b, cn, h_kv, d).transpose(1, 2)
                if q_norm is not None:
                    q_c = q_norm(q_c)
                if k_norm is not None:
                    k_c = k_norm(k_c)
                pos_ids = (
                    pos_full[:, s:e]
                    if pos_full is not None
                    else torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                )
                cos, sin = base.rotary_emb(dummy_x, pos_ids)
                cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
                q_c = (q_c * cos_u) + (_rotate_half(q_c) * sin_u)
                k_c = (k_c * cos_u) + (_rotate_half(k_c) * sin_u)
                if kv_on_gpu:
                    k_layer[:, :, s:e, :] = k_c
                    v_layer[:, :, s:e, :] = v_c
                else:
                    tx = _sync_if_profiling(device, profile)
                    k_layer[:, :, s:e, :] = k_c.to("cpu")
                    v_layer[:, :, s:e, :] = v_c.to("cpu")
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += 2 * int(k_c.numel() * k_c.element_size())
                t_proj_rope += _sync_if_profiling(device, profile) - tp

                ta = _sync_if_profiling(device, profile)
                if kv_on_gpu:
                    if key_valid_full is None:
                        attn_out = _prefill_sdpa_memory_safe(
                            q_c, k_layer[:, :, :e, :], v_layer[:, :, :e, :],
                            attention_mask=None, scaling=scaling, is_causal=True,
                            sliding_window=sw,
                        )
                    else:
                        q_pos = torch.arange(s, e, device=device).view(1, 1, cn, 1)
                        k_pos = torch.arange(0, e, device=device).view(1, 1, 1, e)
                        kv_m = key_valid_full[:, :e].view(b, 1, 1, e)
                        win_allow = k_pos <= q_pos
                        if sw is not None and sw > 0:
                            win_allow = win_allow & (k_pos > (q_pos - sw))
                        allow = (win_allow & kv_m) | (k_pos == q_pos)
                        attn_out = _prefill_sdpa_memory_safe(
                            q_c, k_layer[:, :, :e, :], v_layer[:, :, :e, :],
                            attention_mask=allow, scaling=scaling, is_causal=False,
                        )
                else:
                    attn_out = _online_causal_sdpa_cpu_kv(
                        q_c, k_layer[:, :, :e, :], v_layer[:, :, :e, :],
                        q_start=s, scaling=scaling,
                        key_valid_mask=None if key_valid_full is None else key_valid_full[:, :e],
                        sliding_window=sw,
                    )
                t_sdpa += _sync_if_profiling(device, profile) - ta

                tm = _sync_if_profiling(device, profile)
                attn_flat = attn_out.transpose(1, 2).contiguous().view(b, cn, h_q * d)
                h_mid = h_in + attn.o_proj(attn_flat)
                h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
                t_mlp += _sync_if_profiling(device, profile) - tm

                if h_on_gpu:
                    h_buf[:, s:e, :] = h_out
                else:
                    tx = _sync_if_profiling(device, profile)
                    h_buf[:, s:e, :] = h_out.to("cpu")
                    t_host_xfer += _sync_if_profiling(device, profile) - tx
                    host_xfer_bytes += int(h_out.numel() * h_out.element_size())
                    del h_in
                del h_norm, q_c, k_c, v_c, attn_out, attn_flat, h_mid, h_out, cos, sin

        # Pack layer (K_l, V_l) ONCE into dense GeoKVLayerCache (0 dequantize_all_bf16 calls!)
        tq = _sync_if_profiling(device, profile)
        lc = GeoKVLayerCache(
            batch_size=b,
            num_kv_heads=h_kv,
            head_dim=d,
            config=cache.geokv_config,
            device=device,
            grow_chunk=cache.grow_chunk,
            expected_total_len=eff_expected_len,
        )
        if kv_on_gpu:
            lc.append(k_layer, v_layer, expected_total_len=eff_expected_len, pad_lens=pad_lens)
        else:
            # Stream CPU KV into GPU GeoKVLayerCache in bounded chunks without allocating full BF16 KV on GPU
            for s in range(0, seq_len, q_chunk_size):
                e = min(s + q_chunk_size, seq_len)
                kc_g = k_layer[:, :, s:e, :].to(device)
                vc_g = v_layer[:, :, s:e, :].to(device)
                lc.append(
                    kc_g,
                    vc_g,
                    expected_total_len=eff_expected_len,
                    pad_lens=pad_lens if s == 0 else None,
                )
                del kc_g, vc_g
        cache.layer_caches[l_idx] = lc
        cache._last_was_chunked_prefill[l_idx] = False
        cache.prefill_calls += 1
        t_quant_pack += _sync_if_profiling(device, profile) - tq

        del k_layer, v_layer

    cache._seen_tokens = seq_len

    # 3. Final norm + lm_head (last token only by default to avoid huge [B, T, V] logits!)
    tl = _sync_if_profiling(device, profile)
    if return_all_logits:
        parts = []
        for s in range(0, seq_len, q_chunk_size):
            e = min(s + q_chunk_size, seq_len)
            hc = h_buf[:, s:e, :] if h_on_gpu else h_buf[:, s:e, :].to(device)
            parts.append(model.lm_head(base.norm(hc)))
        logits = torch.cat(parts, dim=1)
    else:
        h_last = h_buf[:, -1:, :] if h_on_gpu else h_buf[:, -1:, :].to(device)
        logits = model.lm_head(base.norm(h_last))
        del h_last
    t_lm_head += _sync_if_profiling(device, profile) - tl

    del h_buf
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        peak_vram_mib = 0.0
    elapsed_s = time.perf_counter() - t0

    stats = {
        "seq_len": seq_len,
        "batch_size": b,
        "num_layers": num_layers,
        "h_staging": "gpu" if h_on_gpu else "cpu",
        "kv_staging": "gpu" if kv_on_gpu else "cpu_online_flash",
        "native_full_sdpa_layers": native_full_sdpa_layers,
        "dequant_calls": 0,
        "dequant_bytes_reconstructed": 0,
        "host_xfer_mib": round(host_xfer_bytes / (1024 * 1024), 2),
        "prefill_time_s": round(elapsed_s, 4),
        "prefill_tok_per_s": round((b * seq_len) / max(elapsed_s, 1e-6), 1),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "breakdown_ms": {
            "embed": round(t_embed * 1000.0, 2),
            "proj_rope": round(t_proj_rope * 1000.0, 2),
            "sdpa": round(t_sdpa * 1000.0, 2),
            "mlp": round(t_mlp * 1000.0, 2),
            "host_xfer": round(t_host_xfer * 1000.0, 2),
            "quant_pack": round(t_quant_pack * 1000.0, 2),
            "lm_head": round(t_lm_head * 1000.0, 2),
        },
    }
    return logits, stats
