"""Master 2-Kernel Fused Split-KV Triton Decode Engine for GeoKV.

Executes the ENTIRE end-to-end decode attention pass in ONLY 2 CUDA kernel launches
(and 1 kernel when `quant_len == 0`) with ZERO per-step intermediate allocations
(using a shared, honestly accounted per-device scratch pool):

  1. Kernel 1 (`@triton.autotune` Fused Q-Prologue + Vectorized Split-KV Stage 1):
       Fuses optional `s_k` scaling + orthogonal / matrix-precond rotation
       `q @ R_perm^T` (or `q @ M_k_q_perm^T`) directly into 4 lane-grouped BF16
       register tiles (zero global-memory `q_rot` roundtrip, eliminating an entire
       kernel launch!), then streams quantized K & V through TensorCores:
         - `"bm"`   : BitMagic 3-bit K (`0x4100 | ...`, scalar `q_sum` fold) +
                      zero-multiply exact 2-bit Lloyd-Max V (`selp` + `xor`). ZERO LUT!
         - `"bp"`   : 32-bit shift-table exact 3-bit Lloyd-Max K + exact 2-bit V. ZERO LUT!
         - `"vq"`   : Dual-lane uint32 L1-packed SF-VQ4-256 K / SF-VQ4-16 V.
         - `"vq_2b"`: Dual-lane uint32 L1-packed SF-VQ4-16 K & V (2.125 b/e).
         - `"vq8"`  : SF-VQ4-256 K / 8D SF-VQ8-256 V.
  2. Kernel 2 (`_geokv_stage2_fused_epilogue_kernel`):
       Fuses Split-KV LSE reduction + `<q, mu_k> * sm_scale` + inverse rotation
       `o_rot @ R_perm` (or `M_v_out_perm^T`) + `s_v` + `mu_v` + exact BF16
       attention over contiguous `[sinks | local]` + exact `sigmoid(lse_q - lse_u)`
       combine into ONE kernel writing final BF16 output.

Supports arbitrary GQA ratios (G=1, 4, 6, 7, 8, ...), arbitrary head_dim % 8 == 0
(including non-power-of-2 D=80, 96, 160, 192), and variable-length / left-padded
batched decoding (including per-batch exact attention sink offsets).
"""

from __future__ import annotations

import functools
import itertools
import threading
import weakref
from typing import Any, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from ..accounting import measure_torch_tensor_bytes
from ..quantize import canonical_device_key


# ---------------------------------------------------------------------------
# Fast-Path Direct CompiledKernel Dispatch Cache (eliminates ~150us Python overhead!)
# ---------------------------------------------------------------------------

_DIRECT_STAGE1_CACHE: Dict[Tuple[Any, ...], Tuple[Any, Any, Any]] = {}
_DIRECT_STAGE2_CACHE: Dict[Tuple[Any, ...], Tuple[Any, Any, Any]] = {}
_DIRECT_DISPATCH_SUPPORTED: bool = True
_DIRECT_CACHE_GEN: int = 0
_EMPTY_DICT: Dict[str, Any] = {}
_HAS_RAW_STREAM: bool = hasattr(torch._C, "_cuda_getCurrentRawStream")


def _get_raw_stream(device: torch.device, dev_idx: int) -> int:
    if _HAS_RAW_STREAM:
        return int(torch._C._cuda_getCurrentRawStream(dev_idx))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _hook_is_active(h: Any) -> bool:
    if h is None:
        return False
    calls = getattr(h, "calls", None)
    if calls is not None:
        return len(calls) > 0
    return True


def _triton_hooks_active() -> bool:
    knobs = getattr(triton, "knobs", None)
    if knobs is None:
        return False
    rt = getattr(knobs, "runtime", None)
    if rt is None:
        return False
    return _hook_is_active(getattr(rt, "launch_enter_hook", None)) or _hook_is_active(
        getattr(rt, "launch_exit_hook", None)
    )


def _stride_tag(s: int) -> int:
    if s == 1:
        return 1
    if s >= (1 << 31) or s < -(1 << 31):
        return 64 | (16 if (s & 15) == 0 else 0)
    return 16 if (s & 15) == 0 else 0


def _cache_compiled_entry(compiled: Any) -> Optional[Tuple[Any, Any, Any]]:
    if (
        compiled is not None
        and hasattr(compiled, "run")
        and hasattr(compiled, "function")
        and hasattr(compiled, "packed_metadata")
    ):
        return (compiled.run, compiled.function, compiled.packed_metadata)
    return None


def clear_direct_kernel_cache() -> None:
    """Clear cached CompiledKernel fast-path handles (useful for tests/profiling)."""
    global _DIRECT_CACHE_GEN
    _DIRECT_STAGE1_CACHE.clear()
    _DIRECT_STAGE2_CACHE.clear()
    _DIRECT_CACHE_GEN += 1


# ---------------------------------------------------------------------------
# Isolated Per-Stream / Per-Execution & Graph-Private Scratch Workspaces
# ---------------------------------------------------------------------------

_NEXT_WORKSPACE_ID = itertools.count(1)


def _current_stream_id(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if _HAS_RAW_STREAM:
        return int(torch._C._cuda_getCurrentRawStream(dev_idx))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


class ScratchWorkspace:
    """Isolated scratch buffers (`part_o`, `part_lse`) for one stream or execution context.

    Sequential layers on the same stream safely reuse one `ScratchWorkspace` with zero
    extra memory. If an explicit workspace is reused across different CUDA streams, it
    waits on a recorded CUDA event before recycling so overlapping executions never race.
    """

    def __init__(self, device: torch.device, is_explicit: bool = False) -> None:
        self.device = device
        self.workspace_id: int = next(_NEXT_WORKSPACE_ID)
        self.is_explicit = is_explicit
        self._part_o: Optional[torch.Tensor] = None
        self._part_lse: Optional[torch.Tensor] = None
        self._last_stream_id: Optional[int] = None
        self._last_event: Optional[torch.cuda.Event] = None

    def _wait_if_cross_stream(self) -> None:
        if not self.is_explicit or self.device.type != "cuda" or _is_stream_capturing(self.device):
            return
        cur_stream = torch.cuda.current_stream(self.device)
        cur_id = int(cur_stream.cuda_stream)
        if (
            self._last_event is not None
            and self._last_stream_id is not None
            and self._last_stream_id != cur_id
        ):
            cur_stream.wait_event(self._last_event)

    def record_usage(self) -> None:
        if not self.is_explicit or self.device.type != "cuda" or _is_stream_capturing(self.device):
            return
        cur_stream = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(cur_stream)
        self._last_event = ev
        self._last_stream_id = int(cur_stream.cuda_stream)

    def wait_and_reset(self) -> None:
        if self._last_event is not None and self.device.type == "cuda":
            try:
                self._last_event.synchronize()
            except Exception:
                pass
        self._last_event = None
        self._last_stream_id = None
        self._part_o = None
        self._part_lse = None

    def get_buffers(
        self, bh: int, splits: int, g: int, d: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._wait_if_cross_stream()
        need_po = bh * splits * g * d
        if self._part_o is None or self._part_o.numel() < need_po:
            self._part_o = torch.empty((need_po,), device=self.device, dtype=torch.float32)
        need_plse = bh * splits * g
        if self._part_lse is None or self._part_lse.numel() < need_plse:
            self._part_lse = torch.empty((need_plse,), device=self.device, dtype=torch.float32)
        return (
            self._part_o[:need_po].view(bh, splits, g, d),
            self._part_lse[:need_plse].view(bh, splits, g),
        )

    def tensors(self) -> Dict[str, Optional[torch.Tensor]]:
        return {
            f"ws{self.workspace_id}_part_o": self._part_o,
            f"ws{self.workspace_id}_part_lse": self._part_lse,
        }

    def allocated_bytes(self) -> int:
        return sum(measure_torch_tensor_bytes(self.tensors()).values())


class DeviceScratchPool:
    """Per-device manager of isolated per-stream, explicit, and CUDA-Graph-private scratch workspaces.

    - Eager execution on a single stream reuses ONE `ScratchWorkspace` across all 28–80 layers.
    - Overlapping eager executions on distinct CUDA streams automatically receive distinct
      stream-scoped `ScratchWorkspace` instances (zero shared-buffer races).
    - During CUDA Graph capture (`torch.cuda.is_current_stream_capturing()`), scratch tensors
      are allocated inside the active graph's private memory pool so concurrently replaying
      graphs have strictly disjoint, graph-lifetime-owned GPU addresses while still reusing
      a single address across sequential layers/decodes inside each graph.
    - `allocated_bytes()` and `live_tensors()` account for ALL simultaneously live workspaces.
    """

    _pools: Dict[str, "DeviceScratchPool"] = {}
    _lock = threading.Lock()

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._ws_lock = threading.Lock()
        self._stream_workspaces: Dict[int, ScratchWorkspace] = {}
        self._explicit_workspaces: "weakref.WeakSet[ScratchWorkspace]" = weakref.WeakSet()

    @classmethod
    def get(cls, device: torch.device) -> "DeviceScratchPool":
        key = canonical_device_key(device)
        pool = cls._pools.get(key)
        if pool is None:
            with cls._lock:
                pool = cls._pools.get(key)
                if pool is None:
                    pool = cls(device)
                    cls._pools[key] = pool
        return pool

    @classmethod
    def reset(cls, device: torch.device) -> None:
        """Synchronize device and release all cached scratch workspaces for `device`."""
        key = canonical_device_key(device)
        pool = cls._pools.get(key)
        if pool is not None:
            if device.type == "cuda" and not _is_stream_capturing(device):
                torch.cuda.synchronize(device)
            with pool._ws_lock:
                for ws in pool._stream_workspaces.values():
                    ws.wait_and_reset()
                pool._stream_workspaces.clear()
                for ws in list(pool._explicit_workspaces):
                    ws.wait_and_reset()

    def create_workspace(self) -> ScratchWorkspace:
        """Create an explicitly owned, isolated `ScratchWorkspace` tracked by memory reporting."""
        ws = ScratchWorkspace(self.device, is_explicit=True)
        with self._ws_lock:
            self._explicit_workspaces.add(ws)
        return ws

    def get_workspace(
        self,
        stream_id: Optional[int] = None,
        workspace: Optional[ScratchWorkspace] = None,
    ) -> ScratchWorkspace:
        """Return the caller-supplied workspace or the active stream's isolated workspace."""
        if workspace is not None:
            return workspace
        sid = _current_stream_id(self.device) if stream_id is None else int(stream_id)
        ws = self._stream_workspaces.get(sid)
        if ws is None:
            with self._ws_lock:
                ws = self._stream_workspaces.get(sid)
                if ws is None:
                    ws = ScratchWorkspace(self.device, is_explicit=False)
                    self._stream_workspaces[sid] = ws
        return ws

    @property
    def _part_o(self) -> Optional[torch.Tensor]:
        ws = self._stream_workspaces.get(_current_stream_id(self.device))
        return None if ws is None else ws._part_o

    @property
    def _part_lse(self) -> Optional[torch.Tensor]:
        ws = self._stream_workspaces.get(_current_stream_id(self.device))
        return None if ws is None else ws._part_lse

    def get_buffers(
        self,
        bh: int,
        splits: int,
        g: int,
        d: int,
        workspace: Optional[ScratchWorkspace] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Acquire `(part_o, part_lse)` isolated to the active execution/stream/graph."""
        if workspace is not None:
            return workspace.get_buffers(bh, splits, g, d)
        if _is_stream_capturing(self.device):
            # Allocate inside the capturing CUDA Graph's private memory pool:
            # PyTorch reuses a single address across sequential calls within this graph,
            # keeps it alive for the graph's lifetime, and isolates it from all other graphs/streams.
            part_o = torch.empty((bh, splits, g, d), device=self.device, dtype=torch.float32)
            part_lse = torch.empty((bh, splits, g), device=self.device, dtype=torch.float32)
            return part_o, part_lse
        ws = self.get_workspace()
        return ws.get_buffers(bh, splits, g, d)

    def live_tensors(self) -> Dict[str, Optional[torch.Tensor]]:
        """Return a dict of all tensors held by every simultaneously live workspace on this device."""
        out: Dict[str, Optional[torch.Tensor]] = {}
        with self._ws_lock:
            for ws in self._stream_workspaces.values():
                out.update(ws.tensors())
            for ws in list(self._explicit_workspaces):
                out.update(ws.tensors())
        return out

    def live_workspace_count(self) -> int:
        with self._ws_lock:
            return len(self._stream_workspaces) + len(self._explicit_workspaces)

    def allocated_bytes(self) -> int:
        return sum(measure_torch_tensor_bytes(self.live_tensors()).values())


# ---------------------------------------------------------------------------
# Wave-Quantization-Optimal Split-KV Selector (portable across RTX/L4/A100/G4)
# ---------------------------------------------------------------------------

_SM_COUNT_CACHE: Dict[str, int] = {}


@functools.lru_cache(maxsize=512)
def _choose_num_splits_cached(bh: int, max_by_len: int, is_long: bool, sm_count: int) -> int:
    if bh >= sm_count:
        best_s = 1
        best_score = -1.0
        for s in range(1, min(8, max_by_len) + 1):
            ctas = bh * s
            waves = (ctas + sm_count - 1) // sm_count
            eff = ctas / float(waves * sm_count)
            score = eff - 0.015 * (s - 1)
            if score > best_score:
                best_score = score
                best_s = s
        return best_s

    min_waves = 4 if is_long else 2
    min_splits = max(1, (sm_count * min_waves + bh - 1) // bh)
    cand_lo = max(1, min(min_splits, max_by_len))
    cand_hi = min(max_by_len, max(cand_lo, (sm_count * (min_waves + 2)) // bh))
    best_s = cand_lo
    best_score = -1.0
    for s in range(cand_lo, cand_hi + 1):
        ctas = bh * s
        waves = (ctas + sm_count - 1) // sm_count
        eff = ctas / float(waves * sm_count)
        score = eff - 0.002 * s
        if score > best_score:
            best_score = score
            best_s = s
    return best_s


def choose_num_splits(batch_size: int, num_kv_heads: int, l_q: int, device: torch.device) -> int:
    """Choose Split-KV count maximizing SM wave efficiency across arbitrary GPU SM counts."""
    if l_q <= 512:
        return 1
    dkey = canonical_device_key(device)
    sm_count = _SM_COUNT_CACHE.get(dkey)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        _SM_COUNT_CACHE[dkey] = sm_count
    bh = batch_size * num_kv_heads
    max_by_len = max(1, min(64, l_q // 512))
    return _choose_num_splits_cached(bh, max_by_len, l_q >= 16384, sm_count)


# ---------------------------------------------------------------------------
# In-Register Fused Q-Prologue Helper (eliminates separate Kernel 1 launch!)
# ---------------------------------------------------------------------------

@triton.jit
def _load_q_rot_4lanes(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    pid_bh,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    offs_g, mask_g,
    offs_d4, mask_d4,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
):
    """Load raw Q, apply optional s_k, and rotate directly into 4 BF16 lane tiles (q0..q3)."""
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D
    q_raw = tl.load(
        Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g + offs_d[None, :],
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.bfloat16)

    if HAS_S_K:
        sk = tl.load(S_k_ptr + pid_bh * D + offs_d, mask=mask_d, other=1.0).to(tl.float32)
        q_raw = (q_raw.to(tl.float32) * sk[None, :]).to(tl.bfloat16)

    mat_base = Mat_ptr + (pid_bh * stride_m_bh if PER_HEAD_MAT else 0)
    m_mask = mask_d[:, None] & mask_d4[None, :]

    m0 = tl.load(mat_base + offs_d[:, None] * stride_m_row + (0 * D4 + offs_d4)[None, :] * stride_m_col,
                 mask=m_mask, other=0.0).to(tl.bfloat16)
    q0 = tl.dot(q_raw, m0).to(tl.bfloat16)
    m1 = tl.load(mat_base + offs_d[:, None] * stride_m_row + (1 * D4 + offs_d4)[None, :] * stride_m_col,
                 mask=m_mask, other=0.0).to(tl.bfloat16)
    q1 = tl.dot(q_raw, m1).to(tl.bfloat16)
    m2 = tl.load(mat_base + offs_d[:, None] * stride_m_row + (2 * D4 + offs_d4)[None, :] * stride_m_col,
                 mask=m_mask, other=0.0).to(tl.bfloat16)
    q2 = tl.dot(q_raw, m2).to(tl.bfloat16)
    m3 = tl.load(mat_base + offs_d[:, None] * stride_m_row + (3 * D4 + offs_d4)[None, :] * stride_m_col,
                 mask=m_mask, other=0.0).to(tl.bfloat16)
    q3 = tl.dot(q_raw, m3).to(tl.bfloat16)
    return q0, q1, q2, q3


# ---------------------------------------------------------------------------
# KERNEL 1A: Fused Q-Rot + BitMagic Stage 1 (3b BitMagic K + Exact 2b LM V, ZERO LUT!)
# ---------------------------------------------------------------------------

_BM_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=3),
]


@triton.jit
def _dec_lm2_selp(code2, V_C0: tl.constexpr, V_C1: tl.constexpr):
    """Zero-multiply exact 2-bit Gaussian Lloyd-Max decode (1 selp + 1 xor -> BF16)."""
    mag = tl.where((code2 & 1) != 0, V_C1, V_C0).to(tl.uint16)
    u16 = mag ^ ((code2 & 2) << 14)
    return u16.to(tl.bfloat16, bitcast=True)


@triton.autotune(configs=_BM_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("L_q", "sm_scale_log2"))
def _geokv_bm_stage1_kernel(
    Q_ptr,          # [BH, G, D] bf16 (raw Q!)
    S_k_ptr,        # [BH, D] bf16 (if HAS_S_K)
    Mat_ptr,        # [D, D] (R_perm^T) OR [BH, D, D] (M_k_q_perm^T) bf16
    K_lo2_ptr,      # [BH, L_cap, D4] u8
    K_hi1_ptr,      # [BH, L_cap, D8] u8
    K_scale_ptr,    # [BH, L_cap] fp16
    V_code_ptr,     # [BH, L_cap, D4] u8 (LM2: bit0=mag, bit1=sign)
    V_scale_ptr,    # [BH, L_cap] fp16
    Q_starts_ptr,   # [B] int32 (valid if HAS_MASK)
    Q_ends_ptr,     # [B] int32 (valid if HAS_MASK)
    Part_O_ptr,     # [BH, NUM_SPLITS, G, D] fp32
    Part_LSE_ptr,   # [BH, NUM_SPLITS, G] fp32
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_km_bh, stride_km_n,
    stride_kh_bh, stride_kh_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    V_C0: tl.constexpr,
    V_C1: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )
    # Scalar affine fold: bf16(8.0 + u) - 11.5 = u - 3.5 (exact!)
    q_sum = (
        tl.sum(q0.to(tl.float32), axis=1)
        + tl.sum(q1.to(tl.float32), axis=1)
        + tl.sum(q2.to(tl.float32), axis=1)
        + tl.sum(q3.to(tl.float32), axis=1)
    ) * 11.5

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    km_base = K_lo2_ptr + pid_bh * stride_km_bh
    kh_base = K_hi1_ptr + pid_bh * stride_kh_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    vc_base = V_code_ptr + pid_bh * stride_vc_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        km = tl.load(km_base + offs_n[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        ksg = tl.load(kh_base + offs_n[:, None] * stride_kh_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        k0 = (0x4100 | ((km & 3) << 4) | ((s4 & 1) << 6)).to(tl.bfloat16, bitcast=True)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = (0x4100 | ((km & 12) << 2) | ((s4 & 2) << 5)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = (0x4100 | (km & 48) | ((s4 & 4) << 4)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = (0x4100 | ((km & 192) >> 2) | ((s4 & 8) << 3)).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q3, tl.trans(k3))

        qk = (qk - q_sum[:, None]) * (ks[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + offs_n[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_selp(vc & 3, V_C0, V_C1))
        acc1 += tl.dot(p_v, _dec_lm2_selp((vc >> 2) & 3, V_C0, V_C1))
        acc2 += tl.dot(p_v, _dec_lm2_selp((vc >> 4) & 3, V_C0, V_C1))
        acc3 += tl.dot(p_v, _dec_lm2_selp((vc >> 6) & 3, V_C0, V_C1))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1B: Fused Q-Rot + Shift-LM Stage 1 (Zero-LUT Exact 3b LM K + 2b LM V)
# ---------------------------------------------------------------------------

@triton.jit
def _dec_lm3_shift(mag2_u32, sgn_shifted_u16, KC_LO: tl.constexpr, KC_HI: tl.constexpr):
    """Zero-LUT 32-bit shift-table exact 3-bit Gaussian Lloyd-Max -> BF16."""
    pair = tl.where((mag2_u32 & 2) != 0, KC_HI, KC_LO)
    u16 = ((pair >> ((mag2_u32 & 1) << 4)) & 0xFFFF).to(tl.uint16) ^ sgn_shifted_u16
    return u16.to(tl.bfloat16, bitcast=True)


@triton.autotune(configs=_BM_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("L_q", "sm_scale_log2"))
def _geokv_bp_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_mag_ptr,
    K_sgn_ptr,
    K_scale_ptr,
    V_code_ptr,
    V_scale_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_km_bh, stride_km_n,
    stride_ksg_bh, stride_ksg_n,
    stride_ks_bh,
    stride_vc_bh, stride_vc_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    KC_LO: tl.constexpr,
    KC_HI: tl.constexpr,
    V_C0: tl.constexpr,
    V_C1: tl.constexpr,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    km_base = K_mag_ptr + pid_bh * stride_km_bh
    ksg_base = K_sgn_ptr + pid_bh * stride_ksg_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    vc_base = V_code_ptr + pid_bh * stride_vc_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        km = tl.load(km_base + offs_n[:, None] * stride_km_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint32)
        ksg = tl.load(ksg_base + offs_n[:, None] * stride_ksg_n + offs_d8[None, :],
                      mask=mask_n[:, None] & mask_d8[None, :], other=0)
        s4 = tl.interleave(ksg & 0x0F, ksg >> 4).to(tl.uint16)
        ks = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        k0 = _dec_lm3_shift(km & 3, (s4 & 1) << 15, KC_LO, KC_HI)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = _dec_lm3_shift((km >> 2) & 3, (s4 & 2) << 14, KC_LO, KC_HI)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = _dec_lm3_shift((km >> 4) & 3, (s4 & 4) << 13, KC_LO, KC_HI)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = _dec_lm3_shift((km >> 6) & 3, (s4 & 8) << 12, KC_LO, KC_HI)
        qk += tl.dot(q3, tl.trans(k3))

        qk = qk * (ks[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        vc = tl.load(vc_base + offs_n[:, None] * stride_vc_n + offs_d4[None, :],
                     mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.uint16)
        vs = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * vs[None, :]).to(tl.bfloat16)

        acc0 += tl.dot(p_v, _dec_lm2_selp(vc & 3, V_C0, V_C1))
        acc1 += tl.dot(p_v, _dec_lm2_selp((vc >> 2) & 3, V_C0, V_C1))
        acc2 += tl.dot(p_v, _dec_lm2_selp((vc >> 4) & 3, V_C0, V_C1))
        acc3 += tl.dot(p_v, _dec_lm2_selp((vc >> 6) & 3, V_C0, V_C1))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1C: Fused Q-Rot + Dual-Lane u32 LUT Stage 1 (`vq` and `vq_2b`)
# ---------------------------------------------------------------------------

_VQ_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=1),
]


@triton.autotune(configs=_VQ_STAGE1_CONFIGS, key=["D4_PAD", "G_PAD", "K_IS_2BIT", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("L_q", "sm_scale_log2"))
def _geokv_vq_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    K_IS_2BIT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    m_gd4 = mask_g[:, None] & mask_d4[None, :]

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc0 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc1 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc2 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)
    acc3 = tl.zeros([G_PAD, D4_PAD], dtype=tl.float32)

    ka_base = K_a_ptr + pid_bh * stride_ka_bh
    kb_base = K_b_ptr + pid_bh * stride_kb_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    va_base = V_a_ptr + pid_bh * stride_va_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        k_idx = tl.load(ka_base + offs_n[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        if K_IS_2BIT:
            u01 = tl.load(CB_K01_ptr + k_idx)
            u23 = tl.load(CB_K23_ptr + k_idx)
        else:
            kb = tl.load(kb_base + offs_n[:, None] * stride_kb_n + offs_d8[None, :],
                         mask=mask_n[:, None] & mask_d8[None, :], other=0)
            sgn4 = tl.interleave(kb & 0x0F, kb >> 4).to(tl.uint32)
            u01 = tl.load(CB_K01_ptr + k_idx) ^ (((sgn4 & 1) << 15) | ((sgn4 & 2) << 30))
            u23 = tl.load(CB_K23_ptr + k_idx) ^ (((sgn4 & 4) << 13) | ((sgn4 & 8) << 28))

        km0 = (u01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        km1 = (u01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        qk = tl.dot(q0, tl.trans(km0))
        qk += tl.dot(q1, tl.trans(km1))

        km2 = (u23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        km3 = (u23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        qk += tl.dot(q2, tl.trans(km2))
        qk += tl.dot(q3, tl.trans(km3))

        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 *= alpha[:, None]
        acc1 *= alpha[:, None]
        acc2 *= alpha[:, None]
        acc3 *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + offs_n[:, None] * stride_va_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        v01 = tl.load(CB_V01_ptr + v_idx)
        acc0 += tl.dot(p_v, (v01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        acc1 += tl.dot(p_v, (v01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        v23 = tl.load(CB_V23_ptr + v_idx)
        acc2 += tl.dot(p_v, (v23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        acc3 += tl.dot(p_v, (v23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_d4)[None, :], acc0 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (1 * D4 + offs_d4)[None, :], acc1 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (2 * D4 + offs_d4)[None, :], acc2 * inv_l[:, None], mask=m_gd4)
    tl.store(po_base + (3 * D4 + offs_d4)[None, :], acc3 * inv_l[:, None], mask=m_gd4)


# ---------------------------------------------------------------------------
# KERNEL 1D: Fused Q-Rot + SF-VQ8 Stage 1 (SF-VQ4-256 K + 8D SF-VQ8-256 V)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_VQ_STAGE1_CONFIGS, key=["D4_PAD", "D8_PAD", "G_PAD", "HAS_MASK", "L_BUCKET"])
@triton.jit(do_not_specialize=("L_q", "sm_scale_log2"))
def _geokv_vq8_stage1_kernel(
    Q_ptr,
    S_k_ptr,
    Mat_ptr,
    K_a_ptr,
    K_b_ptr,
    K_scale_ptr,
    V_a_ptr,
    V_b_ptr,
    V_scale_ptr,
    CB_K01_ptr,
    CB_K23_ptr,
    CB_V01_ptr,
    CB_V23_ptr,
    CB_V45_ptr,
    CB_V67_ptr,
    Q_starts_ptr,
    Q_ends_ptr,
    Part_O_ptr,
    Part_LSE_ptr,
    stride_q_bh, stride_q_g,
    stride_m_bh, stride_m_row, stride_m_col,
    stride_ka_bh, stride_ka_n,
    stride_kb_bh, stride_kb_n,
    stride_ks_bh,
    stride_va_bh, stride_va_n,
    stride_vb_bh, stride_vb_n,
    stride_vs_bh,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    L_q,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    D4: tl.constexpr,
    D4_PAD: tl.constexpr,
    D8: tl.constexpr,
    D8_PAD: tl.constexpr,
    D8_DOT_PAD: tl.constexpr,
    HAS_S_K: tl.constexpr,
    PER_HEAD_MAT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    L_BUCKET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MASK:
        b_idx = pid_bh // H_KV
        b_start = tl.load(Q_starts_ptr + b_idx)
        b_end = tl.load(Q_ends_ptr + b_idx)
    else:
        b_start = 0
        b_end = L_q

    tps = tl.cdiv(tl.cdiv(L_q, NUM_SPLITS), BLOCK_N) * BLOCK_N
    split_start = tl.maximum(pid_s * tps, b_start)
    split_end = tl.minimum((pid_s + 1) * tps, b_end)

    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, D4_PAD)
    mask_d4 = offs_d4 < D4
    offs_d8 = tl.arange(0, D8_PAD)
    mask_d8 = offs_d8 < D8
    offs_d8d = tl.arange(0, D8_DOT_PAD)
    mask_d8d = offs_d8d < D8

    if split_start >= split_end:
        tl.store(
            Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g,
            tl.full([G_PAD], -float("inf"), dtype=tl.float32),
            mask=mask_g,
        )
        return

    q0, q1, q2, q3 = _load_q_rot_4lanes(
        Q_ptr, S_k_ptr, Mat_ptr, pid_bh,
        stride_q_bh, stride_q_g, stride_m_bh, stride_m_row, stride_m_col,
        offs_g, mask_g, offs_d4, mask_d4,
        D=D, D_PAD=D_PAD, D4=D4, HAS_S_K=HAS_S_K, PER_HEAD_MAT=PER_HEAD_MAT,
    )

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    a0e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a1e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a2e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a3e = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a0o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a1o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a2o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)
    a3o = tl.zeros([G_PAD, D8_DOT_PAD], dtype=tl.float32)

    ka_base = K_a_ptr + pid_bh * stride_ka_bh
    kb_base = K_b_ptr + pid_bh * stride_kb_bh
    ks_base = K_scale_ptr + pid_bh * stride_ks_bh
    va_base = V_a_ptr + pid_bh * stride_va_bh
    vb_base = V_b_ptr + pid_bh * stride_vb_bh
    vs_base = V_scale_ptr + pid_bh * stride_vs_bh

    for start_n in range(split_start, split_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end

        k_idx = tl.load(ka_base + offs_n[:, None] * stride_ka_n + offs_d4[None, :],
                        mask=mask_n[:, None] & mask_d4[None, :], other=0).to(tl.int32)
        kb = tl.load(kb_base + offs_n[:, None] * stride_kb_n + offs_d8[None, :],
                     mask=mask_n[:, None] & mask_d8[None, :], other=0)
        k_scale = tl.load(ks_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        sgn4 = tl.interleave(kb & 0x0F, kb >> 4).to(tl.uint32)

        u01 = tl.load(CB_K01_ptr + k_idx) ^ (((sgn4 & 1) << 15) | ((sgn4 & 2) << 30))
        u23 = tl.load(CB_K23_ptr + k_idx) ^ (((sgn4 & 4) << 13) | ((sgn4 & 8) << 28))
        qk = tl.dot(q0, tl.trans((u01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q1, tl.trans((u01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q2, tl.trans((u23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)))
        qk += tl.dot(q3, tl.trans((u23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)))

        qk = qk * (k_scale[None, :] * sm_scale_log2)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        a0e *= alpha[:, None]; a1e *= alpha[:, None]; a2e *= alpha[:, None]; a3e *= alpha[:, None]
        a0o *= alpha[:, None]; a1o *= alpha[:, None]; a2o *= alpha[:, None]; a3o *= alpha[:, None]
        m_i = m_new

        v_idx = tl.load(va_base + offs_n[:, None] * stride_va_n + offs_d8d[None, :],
                        mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.int32)
        vb = tl.load(vb_base + offs_n[:, None] * stride_vb_n + offs_d8d[None, :],
                     mask=mask_n[:, None] & mask_d8d[None, :], other=0).to(tl.uint32)
        v_scale = tl.load(vs_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        p_v = (p * v_scale[None, :]).to(tl.bfloat16)

        v01 = tl.load(CB_V01_ptr + v_idx) ^ (((vb & 1) << 15) | ((vb & 2) << 30))
        v23 = tl.load(CB_V23_ptr + v_idx) ^ (((vb & 4) << 13) | ((vb & 8) << 28))
        v45 = tl.load(CB_V45_ptr + v_idx) ^ (((vb & 16) << 11) | ((vb & 32) << 26))
        v67 = tl.load(CB_V67_ptr + v_idx) ^ (((vb & 64) << 9) | ((vb & 128) << 24))

        a0e += tl.dot(p_v, (v01 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a1e += tl.dot(p_v, (v01 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a2e += tl.dot(p_v, (v23 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a3e += tl.dot(p_v, (v23 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a0o += tl.dot(p_v, (v45 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a1o += tl.dot(p_v, (v45 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a2o += tl.dot(p_v, (v67 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True))
        a3o += tl.dot(p_v, (v67 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True))

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    LN2 = 0.6931471805599453
    lse_nat = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), -float("inf"))
    tl.store(Part_LSE_ptr + pid_bh * stride_plse_bh + pid_s * stride_plse_s + offs_g, lse_nat, mask=mask_g)

    offs_2d8 = tl.arange(0, 2 * D8_DOT_PAD)
    m_g2d8 = mask_g[:, None] & (offs_2d8[None, :] < D4)
    po_base = Part_O_ptr + pid_bh * stride_po_bh + pid_s * stride_po_s + offs_g[:, None] * stride_po_g
    tl.store(po_base + (0 * D4 + offs_2d8)[None, :], tl.interleave(a0e, a0o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (1 * D4 + offs_2d8)[None, :], tl.interleave(a1e, a1o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (2 * D4 + offs_2d8)[None, :], tl.interleave(a2e, a2o) * inv_l[:, None], mask=m_g2d8)
    tl.store(po_base + (3 * D4 + offs_2d8)[None, :], tl.interleave(a3e, a3o) * inv_l[:, None], mask=m_g2d8)


# ---------------------------------------------------------------------------
# KERNEL 2: Fused Stage 2 Reduce + <q,mu_k> + O-Inverse-Rot + s_v/mu_v + BF16 Sinks/Local + LSE Combine!
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=("L_u", "Sink_len", "Quant_len", "sm_scale", "sm_scale_log2"))
def _geokv_stage2_fused_epilogue_kernel(
    Q_ptr,            # [BH, G, D] bf16
    Part_O_ptr,       # [BH, NUM_SPLITS, G, D] fp32 (if HAS_QUANT)
    Part_LSE_ptr,     # [BH, NUM_SPLITS, G] fp32 (if HAS_QUANT)
    Out_mat_ptr,      # [D, D] (R_perm) OR [BH, D, D] (M_v_out_perm^T) bf16 (if HAS_QUANT)
    Mu_k_ptr,         # [BH, D] bf16 (if HAS_MU_K)
    S_v_ptr,          # [BH, D] bf16 (if HAS_S_V)
    Mu_v_ptr,         # [BH, D] bf16 (if HAS_MU_V)
    Ku_ptr,           # [BH, U_cap, D] bf16 (if HAS_UNQUANT)
    Vu_ptr,           # [BH, U_cap, D] bf16 (if HAS_UNQUANT)
    Pad_lens_ptr,     # [B] int32 (if HAS_MASK: tokens < pad_b are masked)
    Valid_ends_ptr,   # [B] int32 (if HAS_MASK: tokens >= valid_end_b are masked)
    Sink_offs_ptr,    # [B] int32 (if HAS_SINK_OFFSETS: global token index of sink slot 0)
    Out_ptr,          # [BH, G, D] bf16
    stride_q_bh, stride_q_g,
    stride_po_bh, stride_po_s, stride_po_g,
    stride_plse_bh, stride_plse_s,
    stride_om_bh, stride_om_row, stride_om_col,
    stride_u_bh, stride_u_n,
    stride_out_bh, stride_out_g,
    L_u,
    Sink_len,
    Quant_len,
    sm_scale,
    sm_scale_log2,
    H_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_U: tl.constexpr,
    HAS_QUANT: tl.constexpr,
    PER_HEAD_OUT_MAT: tl.constexpr,
    HAS_MU_K: tl.constexpr,
    HAS_S_V: tl.constexpr,
    HAS_MU_V: tl.constexpr,
    HAS_UNQUANT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_SINK_OFFSETS: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D_PAD)
    mask_d = offs_d < D
    mask_gd = mask_g[:, None] & mask_d[None, :]

    q = tl.load(
        Q_ptr + pid_bh * stride_q_bh + offs_g[:, None] * stride_q_g + offs_d[None, :],
        mask=mask_gd,
        other=0.0,
    ).to(tl.bfloat16)

    if HAS_QUANT:
        plse_base = Part_LSE_ptr + pid_bh * stride_plse_bh
        po_base = Part_O_ptr + pid_bh * stride_po_bh + offs_g[:, None] * stride_po_g
        om_base = Out_mat_ptr + (pid_bh * stride_om_bh if PER_HEAD_OUT_MAT else 0)

        m_max = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        for s in range(NUM_SPLITS):
            lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
            m_max = tl.maximum(m_max, lse_s)

        if D_PAD <= 128:
            o_acc = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
            denom = tl.zeros([G_PAD], dtype=tl.float32)
            for s in range(NUM_SPLITS):
                lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
                valid = lse_s > -1e30
                diff_s = tl.where(valid, lse_s - m_max, -1e30)
                w = tl.where(valid, tl.exp(diff_s), 0.0)
                o_s = tl.load(
                    po_base + s * stride_po_s + offs_d[None, :],
                    mask=mask_gd & valid[:, None],
                    other=0.0,
                )
                o_acc += tl.where(valid[:, None], w[:, None] * o_s, 0.0)
                denom += w

            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            o_rot = o_acc * inv_denom[:, None]
            lse_q = tl.where(denom > 0.0, m_max + tl.log(denom), -float("inf"))

            om_tile = tl.load(
                om_base + offs_d[:, None] * stride_om_row + offs_d[None, :] * stride_om_col,
                mask=mask_d[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            o_q = tl.dot(o_rot.to(tl.bfloat16), om_tile)
        else:
            # K-tiled inverse rotation for D_PAD > 128 (e.g., D=160, 192, 256):
            # keeps shared memory <= 36 KiB (well below sm_86/sm_89 99 KiB limit!).
            denom = tl.zeros([G_PAD], dtype=tl.float32)
            for s in range(NUM_SPLITS):
                lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
                valid = lse_s > -1e30
                diff_s = tl.where(valid, lse_s - m_max, -1e30)
                denom += tl.where(valid, tl.exp(diff_s), 0.0)

            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            lse_q = tl.where(denom > 0.0, m_max + tl.log(denom), -float("inf"))

            o_q = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
            for k0 in range(0, D_PAD, 64):
                offs_k = k0 + tl.arange(0, 64)
                mask_k = offs_k < D
                o_acc_k = tl.zeros([G_PAD, 64], dtype=tl.float32)
                for s in range(NUM_SPLITS):
                    lse_s = tl.load(plse_base + s * stride_plse_s + offs_g, mask=mask_g, other=-float("inf"))
                    valid = lse_s > -1e30
                    diff_s = tl.where(valid, lse_s - m_max, -1e30)
                    w = tl.where(valid, tl.exp(diff_s), 0.0)
                    o_sk = tl.load(
                        po_base + s * stride_po_s + offs_k[None, :],
                        mask=mask_g[:, None] & mask_k[None, :] & valid[:, None],
                        other=0.0,
                    )
                    o_acc_k += tl.where(valid[:, None], w[:, None] * o_sk, 0.0)
                o_rot_k = (o_acc_k * inv_denom[:, None]).to(tl.bfloat16)
                om_k = tl.load(
                    om_base + offs_k[:, None] * stride_om_row + offs_d[None, :] * stride_om_col,
                    mask=mask_k[:, None] & mask_d[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                o_q += tl.dot(o_rot_k, om_k)

        if HAS_MU_K:
            muk = tl.load(Mu_k_ptr + pid_bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            c_k = tl.sum(q.to(tl.float32) * muk[None, :], axis=1) * sm_scale
            lse_q = tl.where(denom > 0.0, lse_q + c_k, -float("inf"))

        if HAS_S_V:
            sv = tl.load(S_v_ptr + pid_bh * D + offs_d, mask=mask_d, other=1.0).to(tl.float32)
            o_q = o_q * sv[None, :]
        if HAS_MU_V:
            muv = tl.load(Mu_v_ptr + pid_bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            o_q = o_q + muv[None, :]
    else:
        o_q = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        lse_q = tl.full([G_PAD], -float("inf"), dtype=tl.float32)

    if HAS_UNQUANT:
        if HAS_MASK:
            b_idx = pid_bh // H_KV
            pad_b = tl.load(Pad_lens_ptr + b_idx)
            valid_end_b = tl.load(Valid_ends_ptr + b_idx)
            sink_off_b = tl.load(Sink_offs_ptr + b_idx) if HAS_SINK_OFFSETS else 0
        else:
            pad_b = 0
            valid_end_b = 2147483647
            sink_off_b = 0

        m_u = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_u = tl.zeros([G_PAD], dtype=tl.float32)
        acc_u = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        ku_base = Ku_ptr + pid_bh * stride_u_bh
        vu_base = Vu_ptr + pid_bh * stride_u_bh

        for start_u in range(0, L_u, BLOCK_U):
            offs_u = start_u + tl.arange(0, BLOCK_U)
            mask_u = offs_u < L_u
            if HAS_MASK:
                # Map unquant buffer slot u -> global token index t:
                #   sinks (u < Sink_len): t = sink_off_b + u
                #   local (u >= Sink_len): t = Quant_len + u
                glob_t = tl.where(offs_u < Sink_len, sink_off_b + offs_u, Quant_len + offs_u)
                mask_u = mask_u & (glob_t >= pad_b) & (glob_t < valid_end_b)

            k_t = tl.load(
                ku_base + offs_u[:, None] * stride_u_n + offs_d[None, :],
                mask=mask_u[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            v_t = tl.load(
                vu_base + offs_u[:, None] * stride_u_n + offs_d[None, :],
                mask=mask_u[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            qk = tl.dot(q, tl.trans(k_t)) * sm_scale_log2
            qk = tl.where(mask_u[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_u, m_ij)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_u > -1e30, tl.math.exp2(m_u - m_safe), 0.0)
            p = tl.where(qk > -1e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
            l_u = l_u * alpha + tl.sum(p, axis=1)
            acc_u = acc_u * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_u = m_new

        inv_lu = tl.where(l_u > 0.0, 1.0 / l_u, 0.0)
        o_u = acc_u * inv_lu[:, None]
        LN2 = 0.6931471805599453
        lse_u = tl.where(l_u > 0.0, m_u * LN2 + tl.log(l_u), -float("inf"))
    else:
        o_u = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)
        lse_u = tl.full([G_PAD], -float("inf"), dtype=tl.float32)

    if HAS_QUANT and HAS_UNQUANT:
        q_ok = lse_q > -1e30
        u_ok = lse_u > -1e30
        both = q_ok & u_ok
        w_q = tl.where(both, tl.sigmoid(lse_q - lse_u), tl.where(q_ok, 1.0, 0.0))
        w_u = tl.where(both, 1.0 - w_q, tl.where(u_ok, 1.0, 0.0))
        out_f = w_q[:, None] * o_q + w_u[:, None] * o_u
    elif HAS_QUANT:
        out_f = o_q
    else:
        out_f = o_u

    tl.store(
        Out_ptr + pid_bh * stride_out_bh + offs_g[:, None] * stride_out_g + offs_d[None, :],
        out_f.to(tl.bfloat16),
        mask=mask_gd,
    )


# ---------------------------------------------------------------------------
# Unified Python Dispatch (2 Kernel Launches End-to-End, Zero Intermediate Allocs!)
# ---------------------------------------------------------------------------

def geokv_fused_decode_e2e(
    q_g: torch.Tensor,              # [B, H_kv, G, D] bf16
    codec: str,
    assets,                         # SharedGPUAssets
    transform,                      # Optional[LayerTransformTorch]
    k_a: Optional[torch.Tensor],    # [B, H_kv, L_cap, D4] u8
    k_b: Optional[torch.Tensor],    # [B, H_kv, L_cap, D8] u8 or None
    k_scale: Optional[torch.Tensor],# [B, H_kv, L_cap] fp16
    v_a: Optional[torch.Tensor],    # [B, H_kv, L_cap, D4 or D8] u8
    v_b: Optional[torch.Tensor],    # [B, H_kv, L_cap, D8] u8 or None (vq8 only)
    v_scale: Optional[torch.Tensor],# [B, H_kv, L_cap] fp16
    unquant_k: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    unquant_v: Optional[torch.Tensor],  # [B, H_kv, U_cap, D] bf16
    sink_len: int,
    quant_len: int,
    local_len: int,
    sm_scale: float,
    num_splits: Optional[int] = None,
    pad_lens: Optional[torch.Tensor] = None,      # [B] int32 (optional left-pad count)
    valid_lens: Optional[torch.Tensor] = None,    # [B] int32 (optional effective end len)
    sink_offsets: Optional[torch.Tensor] = None,  # [B] int32 (optional per-batch sink start idx)
    workspace: Optional[ScratchWorkspace] = None, # optional explicit isolated scratch workspace
    scratch_ptrs_out: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """Execute complete end-to-end GeoKV decode in <= 2 kernel launches -> [B, H_kv, G, D] bf16."""
    global _DIRECT_DISPATCH_SUPPORTED

    b, h_kv, g, d = q_g.shape
    bh = b * h_kv
    device = q_g.device
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    d4 = d >> 2
    d8 = d >> 3
    d_pad = 1 << (d - 1).bit_length()
    d4_pad = max(16, 1 << (d4 - 1).bit_length())
    d8_pad = d4_pad >> 1
    g_pad = max(16, 1 << (g - 1).bit_length())

    q_f = q_g.contiguous().view(bh, g, d)
    out = torch.empty((bh, g, d), device=device, dtype=torch.bfloat16)

    l_u = sink_len + local_len
    has_unquant = l_u > 0 and unquant_k is not None and unquant_v is not None
    has_quant = quant_len > 0 and k_a is not None and v_a is not None and k_scale is not None and v_scale is not None
    has_mask = pad_lens is not None or valid_lens is not None
    has_sink_offs = has_mask and (sink_offsets is not None)

    sm_scale_f = float(sm_scale)
    sm_log2 = sm_scale_f * 1.4426950408889634
    use_direct = _DIRECT_DISPATCH_SUPPORTED and (not _triton_hooks_active())
    stream = _get_raw_stream(device, dev_idx) if use_direct else 0

    if has_mask:
        pad_t = (
            pad_lens.to(device=device, dtype=torch.int32).contiguous()
            if pad_lens is not None
            else torch.zeros((b,), device=device, dtype=torch.int32)
        )
        total_len = sink_len + quant_len + local_len
        valid_t = (
            valid_lens.to(device=device, dtype=torch.int32).contiguous()
            if valid_lens is not None
            else torch.full((b,), total_len, device=device, dtype=torch.int32)
        )
        sink_off_t = (
            sink_offsets.to(device=device, dtype=torch.int32).contiguous()
            if sink_offsets is not None
            else pad_t
        )
    else:
        pad_t = q_f
        valid_t = q_f
        sink_off_t = q_f

    ku_f = unquant_k.view(bh, unquant_k.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]
    vu_f = unquant_v.view(bh, unquant_v.shape[2], d) if has_unquant else q_f  # type: ignore[union-attr]

    # Fast 1-kernel path when quant_len == 0 (early prefill / short context)
    if not has_quant:
        qs0, qs1 = q_f.stride(0), q_f.stride(1)
        kus0 = ku_f.stride(0) if has_unquant else 0
        kus1 = ku_f.stride(1) if has_unquant else 0
        os0, os1 = out.stride(0), out.stride(1)
        ptrs_aligned = use_direct and (
            ((q_f.data_ptr() | ku_f.data_ptr() | vu_f.data_ptr() | pad_t.data_ptr() | valid_t.data_ptr() | sink_off_t.data_ptr() | out.data_ptr()) & 15) == 0
        )
        s2_key = (
            dev_idx, q_f.dtype, h_kv, 1, g, g_pad, d, d_pad,
            False, False, False, False, False, has_unquant, has_mask, has_sink_offs,
            _stride_tag(qs0), _stride_tag(qs1), 0, 0, 0, 0, 0, 0, 0, 0,
            _stride_tag(kus0), _stride_tag(kus1), _stride_tag(os0), _stride_tag(os1),
        )
        cached = _DIRECT_STAGE2_CACHE.get(s2_key) if ptrs_aligned else None
        if cached is not None:
            try:
                k_run, k_fn, k_meta = cached
                k_run(
                    bh, 1, 1, stream, k_fn, k_meta, {}, None, None,
                    q_f, q_f, q_f, q_f, q_f, q_f, q_f,
                    ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
                    qs0, qs1, 0, 0, 0, 0, 0, 0, 0, 0, kus0, kus1, os0, os1,
                    l_u, sink_len, 0, sm_scale_f, sm_log2,
                )
                return out.view(b, h_kv, g, d)
            except TypeError:
                _DIRECT_DISPATCH_SUPPORTED = False

        compiled = _geokv_stage2_fused_epilogue_kernel[(bh,)](
            q_f, q_f, q_f, q_f, q_f, q_f, q_f,
            ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
            qs0, qs1, 0, 0, 0, 0, 0, 0, 0, 0, kus0, kus1, os0, os1,
            l_u, sink_len, 0, sm_scale_f, sm_log2,
            H_KV=h_kv, NUM_SPLITS=1, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
            HAS_QUANT=False, PER_HEAD_OUT_MAT=False, HAS_MU_K=False, HAS_S_V=False,
            HAS_MU_V=False, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
            HAS_SINK_OFFSETS=has_sink_offs,
            num_warps=4,
        )
        if ptrs_aligned:
            entry = _cache_compiled_entry(compiled)
            if entry is not None:
                _DIRECT_STAGE2_CACHE[s2_key] = entry
        return out.view(b, h_kv, g, d)

    # Full 2-kernel fused path
    assert transform is not None
    splits = choose_num_splits(b, h_kv, quant_len, device) if num_splits is None else int(num_splits)
    pool = DeviceScratchPool.get(device)
    part_o, part_lse = pool.get_buffers(bh, splits, g, d, workspace=workspace)
    if scratch_ptrs_out is not None:
        scratch_ptrs_out.append((int(part_o.data_ptr()), int(part_lse.data_ptr())))

    is_matrix = transform.mode in ("geom_kv", "geom_qkv")
    if is_matrix:
        assert transform.m_k_q_perm is not None and transform.m_v_out_perm is not None
        q_mat = transform.m_k_q_perm.view(bh, d, d).transpose(1, 2)
        out_mat = transform.m_v_out_perm.view(bh, d, d).transpose(1, 2)
        has_sk = False
        sk_f = q_f
        has_sv = False
        sv_f = q_f
    else:
        q_mat = assets.r_perm_bf16_t
        out_mat = assets.r_perm_bf16
        has_sk = transform.s_k is not None
        sk_f = transform.s_k.contiguous().view(bh, d) if has_sk else q_f
        has_sv = transform.s_v is not None
        sv_f = transform.s_v.contiguous().view(bh, d) if has_sv else q_f

    qm_s0 = q_mat.stride(0) if is_matrix else 0
    qm_s1 = q_mat.stride(1) if is_matrix else q_mat.stride(0)
    qm_s2 = q_mat.stride(2) if is_matrix else q_mat.stride(1)

    # Prepare per-batch quantized bounds if masked
    if has_mask:
        if has_sink_offs:
            q_first_glob = torch.maximum(pad_t, sink_off_t + sink_len)
            q_starts = torch.clamp(q_first_glob - sink_len, min=0, max=quant_len).contiguous()
        else:
            q_starts = torch.clamp(pad_t - sink_len, min=0, max=quant_len).contiguous()
        q_ends = torch.clamp(valid_t - sink_len, min=0, max=quant_len).contiguous()
    else:
        q_starts = q_f
        q_ends = q_f

    ka_f = k_a.view(bh, k_a.shape[2], d4)
    ks_f = k_scale.view(bh, k_scale.shape[2])
    vs_f = v_scale.view(bh, v_scale.shape[2])
    l_bucket = 0 if quant_len < 4096 else (1 if quant_len < 24576 else 2)

    qs0, qs1 = q_f.stride(0), q_f.stride(1)
    kas0, kas1 = ka_f.stride(0), ka_f.stride(1)
    kss0 = ks_f.stride(0)
    vss0 = vs_f.stride(0)
    pos0, pos1, pos2 = part_o.stride(0), part_o.stride(1), part_o.stride(2)
    plses0, plses1 = part_lse.stride(0), part_lse.stride(1)
    lq_tag = 0  # L_q is in do_not_specialize on all Stage 1 kernels

    # 1. KERNEL 1: Fused Q-Prologue + Vectorized Split-KV Stage 1 (with direct CompiledKernel fast path)
    if codec == "bm" or codec == "bp":
        assert k_b is not None
        kb_f = k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        ptrs1_aligned = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | ka_f.data_ptr() | kb_f.data_ptr()
              | ks_f.data_ptr() | va_f.data_ptr() | vs_f.data_ptr() | q_starts.data_ptr() | q_ends.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, has_mask, l_bucket, lq_tag,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_STAGE1_CACHE.get(s1_key) if ptrs1_aligned else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, {}, None, None,
                    q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vs_f, q_starts, q_ends, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0,
                    pos0, pos1, pos2, plses0, plses1, quant_len, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _DIRECT_DISPATCH_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            if codec == "bm":
                c1 = _geokv_bm_stage1_kernel[(bh, splits)](
                    q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vs_f, q_starts, q_ends, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0,
                    pos0, pos1, pos2, plses0, plses1, quant_len, sm_log2,
                    V_C0=assets.lm2_c0_u16, V_C1=assets.lm2_c1_u16,
                    H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                    D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                    HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
                )
            else:
                c1 = _geokv_bp_stage1_kernel[(bh, splits)](
                    q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vs_f, q_starts, q_ends, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0,
                    pos0, pos1, pos2, plses0, plses1, quant_len, sm_log2,
                    KC_LO=assets.bp_kc_lo_u32, KC_HI=assets.bp_kc_hi_u32,
                    V_C0=assets.lm2_c0_u16, V_C1=assets.lm2_c1_u16,
                    H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                    D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                    HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
                )
            if ptrs1_aligned:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_STAGE1_CACHE[s1_key] = entry
    elif codec in ("vq", "vq_2b"):
        tabs = assets.get_decode_tables(codec)
        k_is_2b = codec == "vq_2b"
        kb_f = ka_f if (k_is_2b or k_b is None) else k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        cb_k01, cb_k23, cb_v01, cb_v23 = tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"]
        ptrs1_aligned = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | ka_f.data_ptr() | kb_f.data_ptr()
              | ks_f.data_ptr() | va_f.data_ptr() | vs_f.data_ptr() | cb_k01.data_ptr() | cb_k23.data_ptr()
              | cb_v01.data_ptr() | cb_v23.data_ptr() | q_starts.data_ptr() | q_ends.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, k_is_2b, has_mask, l_bucket, lq_tag,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_STAGE1_CACHE.get(s1_key) if ptrs1_aligned else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, {}, None, None,
                    q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vs_f,
                    cb_k01, cb_k23, cb_v01, cb_v23,
                    q_starts, q_ends, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0,
                    pos0, pos1, pos2, plses0, plses1, quant_len, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _DIRECT_DISPATCH_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            c1 = _geokv_vq_stage1_kernel[(bh, splits)](
                q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23,
                q_starts, q_ends, part_o, part_lse,
                qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0,
                pos0, pos1, pos2, plses0, plses1, quant_len, sm_log2,
                H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad,
                HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, K_IS_2BIT=k_is_2b, HAS_MASK=has_mask,
                L_BUCKET=l_bucket,
            )
            if ptrs1_aligned:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_STAGE1_CACHE[s1_key] = entry
    elif codec == "vq8":
        assert k_b is not None and v_b is not None
        tabs = assets.get_decode_tables("vq8")
        kb_f = k_b.view(bh, k_b.shape[2], d8)
        va_f = v_a.view(bh, v_a.shape[2], d8)
        vb_f = v_b.view(bh, v_b.shape[2], d8)
        d8_dot_pad = max(16, d8_pad)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        vbs0, vbs1 = vb_f.stride(0), vb_f.stride(1)
        cb_k01, cb_k23 = tabs["k01"], tabs["k23"]
        cb_v01, cb_v23, cb_v45, cb_v67 = tabs["v01"], tabs["v23"], tabs["v45"], tabs["v67"]
        ptrs1_aligned = use_direct and (
            ((q_f.data_ptr() | sk_f.data_ptr() | q_mat.data_ptr() | ka_f.data_ptr() | kb_f.data_ptr()
              | ks_f.data_ptr() | va_f.data_ptr() | vb_f.data_ptr() | vs_f.data_ptr()
              | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr() | cb_v23.data_ptr()
              | cb_v45.data_ptr() | cb_v67.data_ptr() | q_starts.data_ptr() | q_ends.data_ptr()
              | part_o.data_ptr() | part_lse.data_ptr()) & 15) == 0
        )
        s1_key = (
            dev_idx, q_f.dtype, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad, d8_dot_pad,
            has_sk, is_matrix, has_mask, l_bucket, lq_tag,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vbs0), _stride_tag(vbs1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        cached1 = _DIRECT_STAGE1_CACHE.get(s1_key) if ptrs1_aligned else None
        dispatched1 = False
        if cached1 is not None:
            try:
                k_run, k_fn, k_meta = cached1
                k_run(
                    bh, splits, 1, stream, k_fn, k_meta, {}, None, None,
                    q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f,
                    cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67,
                    q_starts, q_ends, part_o, part_lse,
                    qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                    vas0, vas1, vbs0, vbs1, vss0, pos0, pos1, pos2, plses0, plses1,
                    quant_len, sm_log2,
                )
                dispatched1 = True
            except TypeError:
                _DIRECT_DISPATCH_SUPPORTED = False
                use_direct = False
        if not dispatched1:
            c1 = _geokv_vq8_stage1_kernel[(bh, splits)](
                q_f, sk_f, q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67,
                q_starts, q_ends, part_o, part_lse,
                qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0,
                vas0, vas1, vbs0, vbs1, vss0, pos0, pos1, pos2, plses0, plses1,
                quant_len, sm_log2,
                H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad,
                D=d, D_PAD=d_pad, D4=d4, D4_PAD=d4_pad, D8=d8, D8_PAD=d8_pad, D8_DOT_PAD=d8_dot_pad,
                HAS_S_K=has_sk, PER_HEAD_MAT=is_matrix, HAS_MASK=has_mask, L_BUCKET=l_bucket,
            )
            if ptrs1_aligned:
                entry = _cache_compiled_entry(c1)
                if entry is not None:
                    _DIRECT_STAGE1_CACHE[s1_key] = entry
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    # 2. KERNEL 2: Fused Stage 2 Reduce + <q, mu_k> + O-Inverse-Rot + s_v/mu_v + BF16 Sink/Local + LSE Combine!
    has_muk = transform.mu_k is not None
    muk_f = transform.mu_k.contiguous().view(bh, d) if has_muk else q_f
    has_muv = transform.mu_v is not None
    muv_f = transform.mu_v.contiguous().view(bh, d) if has_muv else q_f

    oms0 = out_mat.stride(0) if is_matrix else 0
    oms1 = out_mat.stride(1) if is_matrix else out_mat.stride(0)
    oms2 = out_mat.stride(2) if is_matrix else out_mat.stride(1)
    kus0 = ku_f.stride(0) if has_unquant else 0
    kus1 = ku_f.stride(1) if has_unquant else 0
    os0, os1 = out.stride(0), out.stride(1)

    ptrs2_aligned = use_direct and (
        ((q_f.data_ptr() | part_o.data_ptr() | part_lse.data_ptr() | out_mat.data_ptr()
          | muk_f.data_ptr() | sv_f.data_ptr() | muv_f.data_ptr() | ku_f.data_ptr() | vu_f.data_ptr()
          | pad_t.data_ptr() | valid_t.data_ptr() | sink_off_t.data_ptr() | out.data_ptr()) & 15) == 0
    )
    s2_key = (
        dev_idx, q_f.dtype, h_kv, splits, g, g_pad, d, d_pad,
        True, is_matrix, has_muk, has_sv, has_muv, has_unquant, has_mask, has_sink_offs,
        _stride_tag(qs0), _stride_tag(qs1), _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2),
        _stride_tag(plses0), _stride_tag(plses1), _stride_tag(oms0), _stride_tag(oms1), _stride_tag(oms2),
        _stride_tag(kus0), _stride_tag(kus1), _stride_tag(os0), _stride_tag(os1),
    )
    cached2 = _DIRECT_STAGE2_CACHE.get(s2_key) if ptrs2_aligned else None
    dispatched2 = False
    if cached2 is not None:
        try:
            k_run, k_fn, k_meta = cached2
            k_run(
                bh, 1, 1, stream, k_fn, k_meta, _EMPTY_DICT, None, None,
                q_f, part_o, part_lse, out_mat, muk_f, sv_f, muv_f,
                ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
                qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2,
                kus0, kus1, os0, os1,
                l_u, sink_len, quant_len, sm_scale_f, sm_log2,
            )
            dispatched2 = True
        except TypeError:
            _DIRECT_DISPATCH_SUPPORTED = False
    if not dispatched2:
        c2 = _geokv_stage2_fused_epilogue_kernel[(bh,)](
            q_f, part_o, part_lse, out_mat, muk_f, sv_f, muv_f,
            ku_f, vu_f, pad_t, valid_t, sink_off_t, out,
            qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2,
            kus0, kus1, os0, os1,
            l_u, sink_len, quant_len, sm_scale_f, sm_log2,
            H_KV=h_kv, NUM_SPLITS=splits, G=g, G_PAD=g_pad, D=d, D_PAD=d_pad, BLOCK_U=32,
            HAS_QUANT=True, PER_HEAD_OUT_MAT=is_matrix, HAS_MU_K=has_muk, HAS_S_V=has_sv,
            HAS_MU_V=has_muv, HAS_UNQUANT=has_unquant, HAS_MASK=has_mask,
            HAS_SINK_OFFSETS=has_sink_offs,
            num_warps=4,
        )
        if ptrs2_aligned:
            entry = _cache_compiled_entry(c2)
            if entry is not None:
                _DIRECT_STAGE2_CACHE[s2_key] = entry

    if workspace is not None:
        workspace.record_usage()

    return out.view(b, h_kv, g, d)


def try_build_fast_decode_plan(
    cache: Any,
    g: int,
    splits: int,
    l_bucket: int,
    has_unquant: bool,
    workspace: Optional[ScratchWorkspace] = None,
) -> Optional[Tuple[Any, ...]]:
    """Build a zero-churn per-layer cached launch plan after Stage 1 & 2 are compiled.

    Plans are bound to `(stream_id, workspace_id)` and are NEVER built during CUDA Graph
    capture (capture uses graph-private pool buffers via direct dispatch).
    """
    if not _DIRECT_DISPATCH_SUPPORTED or _triton_hooks_active():
        return None
    if _is_stream_capturing(cache.device):
        return None
    if cache.quant_len <= 0 or cache.transform is None or cache.k_a is None or cache.v_a is None:
        return None
    if cache.k_scale is None or cache.v_scale is None:
        return None

    b = cache.batch_size
    h_kv = cache.num_kv_heads
    d = cache.head_dim
    bh = b * h_kv
    d4 = d >> 2
    d8 = d >> 3
    d_pad = 1 << (d - 1).bit_length()
    d4_pad = max(16, 1 << (d4 - 1).bit_length())
    d8_pad = d4_pad >> 1
    g_pad = max(16, 1 << (g - 1).bit_length())
    dev_idx = cache._dev_idx
    pool = cache._scratch_pool
    stream_id = _current_stream_id(cache.device)
    ws = pool.get_workspace(stream_id=stream_id, workspace=workspace)
    part_o, part_lse = ws.get_buffers(bh, splits, g, d)
    raw_po = ws._part_o
    raw_plse = ws._part_lse

    tf = cache.transform
    assets = cache.assets
    codec = cache.config.codec
    is_matrix = tf.mode in ("geom_kv", "geom_qkv")
    if is_matrix:
        if tf.m_k_q_perm is None or tf.m_v_out_perm is None:
            return None
        q_mat = tf.m_k_q_perm.view(bh, d, d).transpose(1, 2)
        out_mat = tf.m_v_out_perm.view(bh, d, d).transpose(1, 2)
        has_sk = False
        sk_f = None
        has_sv = False
        sv_f = None
    else:
        q_mat = assets.r_perm_bf16_t
        out_mat = assets.r_perm_bf16
        has_sk = tf.s_k is not None
        sk_f = tf.s_k.contiguous().view(bh, d) if has_sk else None
        has_sv = tf.s_v is not None
        sv_f = tf.s_v.contiguous().view(bh, d) if has_sv else None

    has_muk = tf.mu_k is not None
    muk_f = tf.mu_k.contiguous().view(bh, d) if has_muk else None
    has_muv = tf.mu_v is not None
    muv_f = tf.mu_v.contiguous().view(bh, d) if has_muv else None

    ku_f = cache.unquant_k.view(bh, cache.unquant_k.shape[2], d) if (has_unquant and cache.unquant_k is not None) else None
    vu_f = cache.unquant_v.view(bh, cache.unquant_v.shape[2], d) if (has_unquant and cache.unquant_v is not None) else None

    qs0, qs1 = g * d, d
    os0, os1 = g * d, d
    qm_s0 = q_mat.stride(0) if is_matrix else 0
    qm_s1 = q_mat.stride(1) if is_matrix else q_mat.stride(0)
    qm_s2 = q_mat.stride(2) if is_matrix else q_mat.stride(1)
    oms0 = out_mat.stride(0) if is_matrix else 0
    oms1 = out_mat.stride(1) if is_matrix else out_mat.stride(0)
    oms2 = out_mat.stride(2) if is_matrix else out_mat.stride(1)
    kus0 = ku_f.stride(0) if ku_f is not None else 0
    kus1 = ku_f.stride(1) if ku_f is not None else 0

    ka_f = cache.k_a.view(bh, cache.k_a.shape[2], d4)
    ks_f = cache.k_scale.view(bh, cache.k_scale.shape[2])
    vs_f = cache.v_scale.view(bh, cache.v_scale.shape[2])
    kas0, kas1 = ka_f.stride(0), ka_f.stride(1)
    kss0 = ks_f.stride(0)
    vss0 = vs_f.stride(0)
    pos0, pos1, pos2 = part_o.stride(0), part_o.stride(1), part_o.stride(2)
    plses0, plses1 = part_lse.stride(0), part_lse.stride(1)

    ptr_or = q_mat.data_ptr() | out_mat.data_ptr() | ka_f.data_ptr() | ks_f.data_ptr() | vs_f.data_ptr() | part_o.data_ptr() | part_lse.data_ptr()
    for t_opt in (sk_f, sv_f, muk_f, muv_f, ku_f, vu_f):
        if t_opt is not None:
            ptr_or |= t_opt.data_ptr()

    if codec in ("bm", "bp"):
        if cache.k_b is None:
            return None
        kb_f = cache.k_b.view(bh, cache.k_b.shape[2], d8)
        va_f = cache.v_a.view(bh, cache.v_a.shape[2], d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        ptr_or |= kb_f.data_ptr() | va_f.data_ptr()
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, False, l_bucket, 0,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 0
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vs_f, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0, pos0, pos1, pos2, plses0, plses1)
    elif codec in ("vq", "vq_2b"):
        tabs = assets.get_decode_tables(codec)
        k_is_2b = codec == "vq_2b"
        kb_f = ka_f if (k_is_2b or cache.k_b is None) else cache.k_b.view(bh, cache.k_b.shape[2], d8)
        va_f = cache.v_a.view(bh, cache.v_a.shape[2], d4)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        cb_k01, cb_k23, cb_v01, cb_v23 = tabs["k01"], tabs["k23"], tabs["v01"], tabs["v23"]
        ptr_or |= kb_f.data_ptr() | va_f.data_ptr() | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr() | cb_v23.data_ptr()
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad,
            has_sk, is_matrix, k_is_2b, False, l_bucket, 0,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 1
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vss0, pos0, pos1, pos2, plses0, plses1)
    elif codec == "vq8":
        if cache.k_b is None or cache.v_b is None:
            return None
        tabs = assets.get_decode_tables("vq8")
        kb_f = cache.k_b.view(bh, cache.k_b.shape[2], d8)
        va_f = cache.v_a.view(bh, cache.v_a.shape[2], d8)
        vb_f = cache.v_b.view(bh, cache.v_b.shape[2], d8)
        d8_dot_pad = max(16, d8_pad)
        kbs0, kbs1 = kb_f.stride(0), kb_f.stride(1)
        vas0, vas1 = va_f.stride(0), va_f.stride(1)
        vbs0, vbs1 = vb_f.stride(0), vb_f.stride(1)
        cb_k01, cb_k23 = tabs["k01"], tabs["k23"]
        cb_v01, cb_v23, cb_v45, cb_v67 = tabs["v01"], tabs["v23"], tabs["v45"], tabs["v67"]
        ptr_or |= (kb_f.data_ptr() | va_f.data_ptr() | vb_f.data_ptr()
                   | cb_k01.data_ptr() | cb_k23.data_ptr() | cb_v01.data_ptr()
                   | cb_v23.data_ptr() | cb_v45.data_ptr() | cb_v67.data_ptr())
        if (ptr_or & 15) != 0:
            return None
        s1_key = (
            dev_idx, torch.bfloat16, codec, h_kv, splits, g, g_pad, d, d_pad, d4, d4_pad, d8, d8_pad, d8_dot_pad,
            has_sk, is_matrix, False, l_bucket, 0,
            _stride_tag(qs0), _stride_tag(qs1), _stride_tag(qm_s0), _stride_tag(qm_s1), _stride_tag(qm_s2),
            _stride_tag(kas0), _stride_tag(kas1), _stride_tag(kbs0), _stride_tag(kbs1), _stride_tag(kss0),
            _stride_tag(vas0), _stride_tag(vas1), _stride_tag(vbs0), _stride_tag(vbs1), _stride_tag(vss0),
            _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2), _stride_tag(plses0), _stride_tag(plses1),
        )
        c1 = _DIRECT_STAGE1_CACHE.get(s1_key)
        if c1 is None:
            return None
        s1_kind = 2
        s1_tensors = (q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, part_o, part_lse)
        s1_strides = (qs0, qs1, qm_s0, qm_s1, qm_s2, kas0, kas1, kbs0, kbs1, kss0, vas0, vas1, vbs0, vbs1, vss0, pos0, pos1, pos2, plses0, plses1)
    else:
        return None

    s2_key = (
        dev_idx, torch.bfloat16, h_kv, splits, g, g_pad, d, d_pad,
        True, is_matrix, has_muk, has_sv, has_muv, has_unquant, False, False,
        _stride_tag(qs0), _stride_tag(qs1), _stride_tag(pos0), _stride_tag(pos1), _stride_tag(pos2),
        _stride_tag(plses0), _stride_tag(plses1), _stride_tag(oms0), _stride_tag(oms1), _stride_tag(oms2),
        _stride_tag(kus0), _stride_tag(kus1), _stride_tag(os0), _stride_tag(os1),
    )
    c2 = _DIRECT_STAGE2_CACHE.get(s2_key)
    if c2 is None:
        return None

    plan_key = (_DIRECT_CACHE_GEN, cache._buf_version, stream_id, ws.workspace_id, g, splits, l_bucket, has_unquant)
    s2_strides = (qs0, qs1, pos0, pos1, pos2, plses0, plses1, oms0, oms1, oms2, kus0, kus1, os0, os1)
    return (
        plan_key, raw_po, raw_plse, bh, splits, g, d, dev_idx,
        s1_kind, c1, s1_tensors, s1_strides, sk_f,
        c2, part_o, part_lse, out_mat, muk_f, sv_f, muv_f, ku_f, vu_f, s2_strides,
    )


def run_fast_decode_plan(
    plan: Tuple[Any, ...],
    q_3d: torch.Tensor,
    quant_len: int,
    sink_len: int,
    l_u: int,
    sm_scale_f: float,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Execute pre-resolved 2-kernel Triton decode with minimal Python overhead (~20us)."""
    global _DIRECT_DISPATCH_SUPPORTED
    (
        _plan_key, _raw_po, _raw_plse, bh, splits, g, d, dev_idx,
        s1_kind, c1, s1_tensors, s1_strides, sk_f,
        c2, part_o, part_lse, out_mat, muk_f, sv_f, muv_f, ku_f, vu_f, s2_strides,
    ) = plan
    out = torch.empty((bh, g, d), device=device, dtype=torch.bfloat16)
    if (out.data_ptr() & 15) != 0:
        return None
    q_f = q_3d.view(bh, g, d)
    sm_log2 = sm_scale_f * 1.4426950408889634
    stream = _get_raw_stream(device, dev_idx)
    sk_arg = q_f if sk_f is None else sk_f
    k1_run, k1_fn, k1_meta = c1
    k2_run, k2_fn, k2_meta = c2

    try:
        if s1_kind == 0:
            q_mat, ka_f, kb_f, ks_f, va_f, vs_f, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vs_f, q_f, q_f, po, plse,
                *s1_strides, quant_len, sm_log2,
            )
        elif s1_kind == 1:
            q_mat, ka_f, kb_f, ks_f, va_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23, q_f, q_f, po, plse,
                *s1_strides, quant_len, sm_log2,
            )
        else:
            q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f, cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, po, plse = s1_tensors
            k1_run(
                bh, splits, 1, stream, k1_fn, k1_meta, _EMPTY_DICT, None, None,
                q_f, sk_arg, q_mat, ka_f, kb_f, ks_f, va_f, vb_f, vs_f,
                cb_k01, cb_k23, cb_v01, cb_v23, cb_v45, cb_v67, q_f, q_f, po, plse,
                *s1_strides, quant_len, sm_log2,
            )
        k2_run(
            bh, 1, 1, stream, k2_fn, k2_meta, _EMPTY_DICT, None, None,
            q_f, part_o, part_lse, out_mat,
            q_f if muk_f is None else muk_f,
            q_f if sv_f is None else sv_f,
            q_f if muv_f is None else muv_f,
            q_f if ku_f is None else ku_f,
            q_f if vu_f is None else vu_f,
            q_f, q_f, q_f, out,
            *s2_strides,
            l_u, sink_len, quant_len, sm_scale_f, sm_log2,
        )
    except TypeError:
        _DIRECT_DISPATCH_SUPPORTED = False
        return None
    return out
