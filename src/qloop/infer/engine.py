"""Shipped Optimized On-Weight Inference Engine for Loop-HSSD v3 / Loop-GDN2 Models.

Supports both `ToyForCausalLM` and `Qwen3.6-35B-A6B-LoopHSSD` Whole Model Packs with:
  * Dynamic test-time pass depth `depth(r: int)` (`r in {1, 2, 3}` -> `40L / 64L / 88L`)
    without reloading weights (usable both as `with engine.depth(r):` and `engine.depth(r)`),
  * **Chunked Prefill** (`prefill_chunk_size = 4096`): streams arbitrarily long prompts
    (`128K - 1M` tokens) chunk-by-chunk through hybrid KV + recurrent states, materializing
    `lm_head` logits **ONLY on the final token** of the prompt,
  * **Quantized `1.0x` SharedKV Cache**: `"native"`, `"fp8"` (`float8_e4m3fn` + `fp16` per-token-head
    scale, ~50% resident full-attn KV VRAM savings), and `"hadamard_int4"` (Block-64 orthogonal
    Walsh-Hadamard packed `uint8` nibbles + `fp16` block scale, ~73% resident full-attn KV VRAM
    savings), while preserving `1.0x` SharedKV across passes `r >= 2`. Note: standard dense
    `update()` currently materializes full dequantized K/V tensors for SDPA compatibility; sparse
    consumers can use `gather_kv(layer_idx, token_indices)` to dequantize only selected tokens,
  * **Causal MoR Early Exit** (`mor_early_exit=True`) & optional **`torch.compile`** decode step
    acceleration (`compile_decode=True`),
  * Live hardware/routing telemetry (`GenerationMetrics`) and `benchmark(...)` across depths.
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import math
import os
import time
import traceback
import types
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from ..debug import require
from ..model._cache_compat import cache_kwarg_name, extract_output_cache
from ..model.experts import physical_layers
from ..model.introspect import find_lm_head, find_text_model
from ..model.loop import LoopController
from ..model.lsa import LSAManager
from ..model.toy import ToyHybridCache
from ..train.stack import Stack
from .hf_custom_modeling import Qwen36LoopHSSDForCausalLM, _DepthContext

if TYPE_CHECKING:
    from ..export_pack import LoadedModelPack

log = logging.getLogger("qloop")

try:
    from transformers.cache_utils import Cache as _HFCacheBase  # type: ignore[import-not-found]
except ImportError:
    _HFCacheBase = object  # type: ignore[assignment,misc]

try:
    from transformers.cache_utils import CacheLayerMixin as _HFCacheLayerBase  # type: ignore[import-not-found]
except ImportError:
    _HFCacheLayerBase = object  # type: ignore[assignment,misc]


def _env_cuda_graphs_enabled() -> bool:
    raw = os.environ.get("QLOOP_W3_CUDA_GRAPHS", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


# ============================================================================ configs & telemetry

@dataclass
class InferenceConfig:
    """Configuration for `OptimizedLoopInferenceEngine`."""

    active_passes: int | None = None
    prefill_chunk_size: int = 4096
    kv_cache_quant: str = "native"            # "native" | "fp8" | "hadamard_int4"
    fp8_kv_cache: bool | None = None          # convenience alias (`True` -> `kv_cache_quant="fp8"`)
    compile_decode: bool = False
    compile_backend: str | None = None        # None -> "inductor" on CUDA, "aot_eager" on CPU/MPS
    compile_mode: str = "default"
    use_cuda_graphs: bool | None = None       # None -> env QLOOP_W3_CUDA_GRAPHS (default False)
    static_cache_max_len: int | None = None
    mor_early_exit: bool = False
    mor_confidence_threshold: float = 0.95
    collect_expert_stats: bool = False        # per-token routing stats (False = sync-free decode, sample once at end)
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 128
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.fp8_kv_cache is True and self.kv_cache_quant == "native":
            self.kv_cache_quant = "fp8"
        elif self.fp8_kv_cache is False and self.kv_cache_quant == "fp8":
            self.kv_cache_quant = "native"
        elif self.fp8_kv_cache is None:
            self.fp8_kv_cache = self.kv_cache_quant == "fp8"
        if self.use_cuda_graphs is None:
            self.use_cuda_graphs = _env_cuda_graphs_enabled()
        else:
            self.use_cuda_graphs = bool(self.use_cuda_graphs)

    def validate(self) -> None:
        require(int(self.prefill_chunk_size) >= 1, "prefill_chunk_size must be >= 1")
        if self.static_cache_max_len is not None:
            require(int(self.static_cache_max_len) >= 1, "static_cache_max_len must be >= 1")
        valid_q = {"native", "bf16", "fp16", "fp32", "fp8", "hadamard_int4"}
        require(
            self.kv_cache_quant in valid_q,
            f"kv_cache_quant must be one of {sorted(valid_q)}, got {self.kv_cache_quant!r}",
        )
        require(float(self.temperature) >= 0.0, "temperature must be >= 0")
        require(0.0 < float(self.top_p) <= 1.0, "top_p must be in (0, 1]")
        require(int(self.top_k) >= 0, "top_k must be >= 0")


@dataclass
class GenerationMetrics:
    """Live throughput, memory, depth & MoE routing telemetry for a generation run."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    peak_vram_mb: float = 0.0
    kv_cache_mb: float = 0.0
    recurrent_state_mb: float = 0.0
    active_passes: int = 1
    mean_active_passes: float = 1.0
    effective_layers: int = 0
    unique_experts_per_tok: float = 0.0
    prefill_chunks: int = 1
    kv_cache_quant: str = "native"
    compiled_decode: bool = False
    cuda_graph_decode: bool = False
    static_cache_max_len: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


@dataclass
class GenerationResult:
    """Output of `OptimizedLoopInferenceEngine.generate`, supporting attribute and dict access."""

    text: str
    token_ids: list[int]
    prompt_token_ids: list[int] = field(default_factory=list)
    finish_reason: str = "length"
    stop_token_id: int | None = None
    logits_last: torch.Tensor | None = None
    metrics: GenerationMetrics = field(default_factory=GenerationMetrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "token_ids": list(self.token_ids),
            "prompt_token_ids": list(self.prompt_token_ids),
            "finish_reason": self.finish_reason,
            "stop_token_id": self.stop_token_id,
            "metrics": self.metrics.to_dict(),
        }

    def keys(self) -> tuple[str, ...]:
        return ("text", "token_ids", "prompt_token_ids", "finish_reason", "stop_token_id", "metrics")

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if hasattr(self.metrics, key):
            return getattr(self.metrics, key)
        raise KeyError(key)


# ============================================================================ FP8 & Block-64 Hadamard INT4 KV cache

_FP8_DTYPE = getattr(torch, "float8_e4m3fn", torch.int8)
_FP8_MAX = 448.0 if hasattr(torch, "float8_e4m3fn") else 127.0


def _largest_pow2_divisor_le_64(dim: int) -> int:
    b = 1
    while b * 2 <= 64 and dim % (b * 2) == 0:
        b *= 2
    return b


def _fwht_pow2(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Sylvester Fast Walsh-Hadamard Transform along last dim (power-of-2 length)."""
    n = x.shape[-1]
    if n <= 1:
        return x
    h = x
    step = 1
    while step < n:
        h = h.reshape(*x.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2)
        step *= 2
    return h.reshape(x.shape) * (1.0 / math.sqrt(float(n)))


class _FP8Slot:
    """FP8 (`float8_e4m3fn`) KV slot with geometric buffer pre-allocation and low-VRAM BF16 dequant."""

    __slots__ = ("_len", "_q_buf", "_s_buf")

    def __init__(self, q_data: torch.Tensor, scale: torch.Tensor, *, length: int | None = None) -> None:
        self._q_buf: torch.Tensor = q_data   # [B, G, cap, D] in float8_e4m3fn
        self._s_buf: torch.Tensor = scale    # [B, G, cap, 1] in float16
        self._len: int = int(q_data.shape[-2]) if length is None else int(length)

    @property
    def q_data(self) -> torch.Tensor:
        return self._q_buf[..., : self._len, :]

    @property
    def scale(self) -> torch.Tensor:
        return self._s_buf[..., : self._len, :]

    @property
    def capacity(self) -> int:
        return int(self._q_buf.shape[-2])

    @staticmethod
    def _quantize_chunk(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        sc = (amax / _FP8_MAX).to(torch.float16)
        sc_safe = sc.float().clamp_min(1e-12)
        q = (xf / sc_safe).clamp(-_FP8_MAX, _FP8_MAX)
        q_t = q.to(_FP8_DTYPE) if hasattr(torch, "float8_e4m3fn") else q.round().to(torch.int8)
        return q_t, sc

    @staticmethod
    def from_float(x: torch.Tensor) -> _FP8Slot:
        q_t, sc = _FP8Slot._quantize_chunk(x)
        return _FP8Slot(q_data=q_t, scale=sc)

    def _ensure_capacity(self, needed: int) -> None:
        cap = int(self._q_buf.shape[-2])
        if needed <= cap:
            return
        new_cap = max(int(needed), max(cap, 1) * 2)
        q_shape = (*self._q_buf.shape[:-2], new_cap, self._q_buf.shape[-1])
        s_shape = (*self._s_buf.shape[:-2], new_cap, self._s_buf.shape[-1])
        new_q = torch.empty(q_shape, dtype=self._q_buf.dtype, device=self._q_buf.device)
        new_s = torch.empty(s_shape, dtype=self._s_buf.dtype, device=self._s_buf.device)
        if self._len > 0:
            new_q[..., : self._len, :].copy_(self._q_buf[..., : self._len, :])
            new_s[..., : self._len, :].copy_(self._s_buf[..., : self._len, :])
        self._q_buf = new_q
        self._s_buf = new_s

    def append(self, x: torch.Tensor) -> None:
        t_add = int(x.shape[-2])
        if t_add <= 0:
            return
        q_t, sc = _FP8Slot._quantize_chunk(x)
        needed = self._len + t_add
        self._ensure_capacity(needed)
        self._q_buf[..., self._len : needed, :].copy_(q_t)
        self._s_buf[..., self._len : needed, :].copy_(sc)
        self._len = needed

    @staticmethod
    def _dequant_pair(q: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if dtype == torch.bfloat16:
            # BF16 shares FP32's exact 8-bit exponent range (zero overflow) while avoiding 2x FP32 temporaries.
            out = q.to(torch.bfloat16)
            s_bf16 = s.to(torch.bfloat16)
            return out * s_bf16 if s_bf16.requires_grad else out.mul_(s_bf16)
        return (q.float() * s.float()).to(dtype)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return self._dequant_pair(self.q_data, self.scale, dtype)

    def dequantize_slice(self, token_indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize ONLY the requested `token_indices` along the sequence dimension (sparse read)."""
        q_live = self.q_data
        s_live = self.scale
        idx = token_indices.to(device=q_live.device, dtype=torch.long)
        q_sel = q_live.index_select(-2, idx)
        s_sel = s_live.index_select(-2, idx)
        return self._dequant_pair(q_sel, s_sel, dtype)

    @property
    def seq_len(self) -> int:
        return int(self._len)

    def nbytes(self) -> int:
        q = self.q_data
        s = self.scale
        return int(q.numel() * q.element_size() + s.numel() * s.element_size())

    def crop(self, max_length: int) -> None:
        m = max(0, int(max_length))
        self._len = min(self._len, m)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        idx = beam_idx.to(device=self._q_buf.device, dtype=torch.long)
        self._q_buf = self._q_buf[..., : self._len, :].index_select(0, idx).contiguous()
        self._s_buf = self._s_buf[..., : self._len, :].index_select(0, idx).contiguous()

    def batch_repeat_interleave(self, repeats: int) -> None:
        r = int(repeats)
        self._q_buf = self._q_buf[..., : self._len, :].repeat_interleave(r, dim=0).contiguous()
        self._s_buf = self._s_buf[..., : self._len, :].repeat_interleave(r, dim=0).contiguous()


class _HadamardINT4Slot:
    """Block-64 Walsh-Hadamard INT4 KV slot with geometric buffer pre-allocation."""

    __slots__ = ("_len", "_p_buf", "_s_buf", "block_sz", "orig_dim")

    def __init__(
        self,
        packed: torch.Tensor,
        scale: torch.Tensor,
        orig_dim: int,
        block_sz: int,
        *,
        length: int | None = None,
    ) -> None:
        self._p_buf: torch.Tensor = packed  # [B, G, cap, n_blocks, block_sz // 2] in uint8
        self._s_buf: torch.Tensor = scale   # [B, G, cap, n_blocks, 1] in float16
        self._len: int = int(packed.shape[2]) if length is None else int(length)
        self.orig_dim: int = int(orig_dim)
        self.block_sz: int = int(block_sz)

    @property
    def packed(self) -> torch.Tensor:
        return self._p_buf[:, :, : self._len, :, :]

    @property
    def scale(self) -> torch.Tensor:
        return self._s_buf[:, :, : self._len, :, :]

    @property
    def capacity(self) -> int:
        return int(self._p_buf.shape[2])

    @staticmethod
    def _quantize_chunk(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        b, g, t, d = x.shape
        bsz = max(2, _largest_pow2_divisor_le_64(d if d % 2 == 0 else d + 1))
        pad = (bsz - (d % bsz)) % bsz
        xf = F.pad(x.float(), (0, pad)) if pad else x.float()
        d_pad = xf.shape[-1]
        nb = d_pad // bsz
        rot = _fwht_pow2(xf.view(b, g, t, nb, bsz))
        amax = rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 7.0).to(torch.float16)
        q_int = (rot / sc.float().clamp_min(1e-12)).round().clamp(-7.0, 7.0).to(torch.int16) + 8
        q_u8 = q_int.to(torch.uint8)
        hi = q_u8[..., 0::2]
        lo = q_u8[..., 1::2]
        pk = (hi << 4) | (lo & 0x0F)
        return pk, sc, d, bsz

    @staticmethod
    def from_float(x: torch.Tensor) -> _HadamardINT4Slot:
        pk, sc, d, bsz = _HadamardINT4Slot._quantize_chunk(x)
        return _HadamardINT4Slot(packed=pk, scale=sc, orig_dim=d, block_sz=bsz)

    def _ensure_capacity(self, needed: int) -> None:
        cap = int(self._p_buf.shape[2])
        if needed <= cap:
            return
        new_cap = max(int(needed), max(cap, 1) * 2)
        p_shape = (
            self._p_buf.shape[0],
            self._p_buf.shape[1],
            new_cap,
            self._p_buf.shape[3],
            self._p_buf.shape[4],
        )
        s_shape = (
            self._s_buf.shape[0],
            self._s_buf.shape[1],
            new_cap,
            self._s_buf.shape[3],
            self._s_buf.shape[4],
        )
        new_p = torch.empty(p_shape, dtype=self._p_buf.dtype, device=self._p_buf.device)
        new_s = torch.empty(s_shape, dtype=self._s_buf.dtype, device=self._s_buf.device)
        if self._len > 0:
            new_p[:, :, : self._len, :, :].copy_(self._p_buf[:, :, : self._len, :, :])
            new_s[:, :, : self._len, :, :].copy_(self._s_buf[:, :, : self._len, :, :])
        self._p_buf = new_p
        self._s_buf = new_s

    def append(self, x: torch.Tensor) -> None:
        t_add = int(x.shape[2])
        if t_add <= 0:
            return
        pk, sc, _, _ = _HadamardINT4Slot._quantize_chunk(x)
        needed = self._len + t_add
        self._ensure_capacity(needed)
        self._p_buf[:, :, self._len : needed, :, :].copy_(pk)
        self._s_buf[:, :, self._len : needed, :, :].copy_(sc)
        self._len = needed

    def _dequantize_parts(self, packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        b, g, t, nb, half_bsz = packed.shape
        hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        lo = (packed & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack([hi, lo], dim=-1).reshape(b, g, t, nb, half_bsz * 2).float()
        rot = unpacked * scale.float()
        rec = _fwht_pow2(rot).reshape(b, g, t, nb * self.block_sz)
        if rec.shape[-1] != self.orig_dim:
            rec = rec[..., : self.orig_dim]
        return rec.to(dtype)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return self._dequantize_parts(self.packed, self.scale, dtype)

    def dequantize_slice(self, token_indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize ONLY the requested `token_indices` along the sequence dimension (sparse read)."""
        pk_live = self.packed
        sc_live = self.scale
        idx = token_indices.to(device=pk_live.device, dtype=torch.long)
        pk_sel = pk_live.index_select(2, idx)
        sc_sel = sc_live.index_select(2, idx)
        return self._dequantize_parts(pk_sel, sc_sel, dtype)

    @property
    def seq_len(self) -> int:
        return int(self._len)

    def nbytes(self) -> int:
        p = self.packed
        s = self.scale
        return int(p.numel() * p.element_size() + s.numel() * s.element_size())

    def crop(self, max_length: int) -> None:
        m = max(0, int(max_length))
        self._len = min(self._len, m)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        idx = beam_idx.to(device=self._p_buf.device, dtype=torch.long)
        self._p_buf = self._p_buf[:, :, : self._len, :, :].index_select(0, idx).contiguous()
        self._s_buf = self._s_buf[:, :, : self._len, :, :].index_select(0, idx).contiguous()

    def batch_repeat_interleave(self, repeats: int) -> None:
        r = int(repeats)
        self._p_buf = self._p_buf[:, :, : self._len, :, :].repeat_interleave(r, dim=0).contiguous()
        self._s_buf = self._s_buf[:, :, : self._len, :, :].repeat_interleave(r, dim=0).contiguous()


class _QuantizedHasPreviousState:
    """Dual-mode `has_previous_state`: truthy property (`HF 5.2-5.5`) and callable `(layer_idx)` (`HF 5.20+`)."""

    def __init__(self, cache: QuantizedHybridCache) -> None:
        self._cache = cache

    def __bool__(self) -> bool:
        return self()

    def __call__(self, layer_idx: int | None = None, state_idx: int = 0) -> bool:
        del state_idx
        c = self._cache
        if layer_idx is not None:
            idx = int(layer_idx)
            if not (0 <= idx < c.num_layers):
                return False
            return c.conv_states[idx] is not None or c.recurrent_states[idx] is not None
        last_lin = c.last_linear_layer
        if isinstance(last_lin, int) and 0 <= last_lin < c.num_layers:
            return c.conv_states[last_lin] is not None or c.recurrent_states[last_lin] is not None
        return any(x is not None for x in c.conv_states) or any(x is not None for x in c.recurrent_states)


class _SingleSlotStateList:
    """Mutable 1-element write-through proxy backed directly by `cache.<attr>[layer_idx]`."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, cache: QuantizedHybridCache, attr: str, layer_idx: int) -> None:
        self._cache = cache
        self._attr = attr
        self._layer_idx = int(layer_idx)

    def _slot_list(self) -> list[Any]:
        return getattr(self._cache, self._attr)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> Any:
        if idx in (0, -1):
            return self._slot_list()[self._layer_idx]
        raise IndexError(f"single-slot state list index out of range: {idx}")

    def __setitem__(self, idx: int, value: Any) -> None:
        if idx not in (0, -1):
            raise IndexError(f"single-slot state list index out of range: {idx}")
        self._slot_list()[self._layer_idx] = value

    def __iter__(self) -> Any:
        yield self[0]

    def __repr__(self) -> str:
        return f"[{self[0]!r}]"

    @staticmethod
    def _item_eq(a: Any, b: Any) -> bool:
        if a is b:
            return True
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and bool(torch.equal(a, b))
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            return False
        return bool(a == b)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _SingleSlotStateList):
            return self._item_eq(self[0], other[0])
        if isinstance(other, list):
            return len(other) == 1 and self._item_eq(self[0], other[0])
        return NotImplemented


class _LayerHasPreviousState:
    """Per-layer dual-mode `has_previous_state` supporting `bool(x)`, `x[0]`, `x.get(0)`, `0 in x`, and `x()`."""

    def __init__(self, cache: QuantizedHybridCache, layer_idx: int) -> None:
        self._cache = cache
        self._layer_idx = int(layer_idx)

    def __bool__(self) -> bool:
        return bool(self._cache.has_previous_state(self._layer_idx))

    def __call__(self, state_idx: int = 0) -> bool:
        return bool(self._cache.has_previous_state(self._layer_idx, state_idx))

    def __getitem__(self, state_idx: int) -> bool:
        idx = int(state_idx)
        if idx != 0:
            raise KeyError(state_idx)
        return bool(self._cache.has_previous_state(self._layer_idx, idx))

    def get(self, state_idx: int = 0, default: Any = False) -> Any:
        if int(state_idx) == 0:
            return bool(self._cache.has_previous_state(self._layer_idx, 0))
        return default

    def __contains__(self, state_idx: object) -> bool:
        return state_idx == 0


class _QuantizedCacheLayer(_HFCacheLayerBase):  # type: ignore[misc]
    """HF 5.24+ `DynamicLayer` / `LinearAttentionLayer`-compatible per-layer view into `QuantizedHybridCache`."""

    is_sliding = False
    record_past = False

    def __init__(self, cache: QuantizedHybridCache, layer_idx: int, layer_type: str) -> None:
        # Bind backing cache attributes BEFORE super().__init__() so `CacheLayerMixin.__init__`'s
        # `self.keys = None; self.values = None; self.is_initialized = False` succeeds cleanly.
        self._cache = cache
        self._layer_idx = int(layer_idx)
        self.layer_type = str(layer_type)
        is_static = bool(getattr(cache, "is_static_hybrid_cache", False))
        want_compileable = True if is_static else bool(getattr(cache, "is_compileable", False))
        want_early_init = False if is_static else (self.layer_type == "full_attention")
        self._is_compileable = want_compileable
        self._supports_early_init = want_early_init
        if _HFCacheLayerBase is not object:
            try:
                super().__init__()
            except (TypeError, ValueError):
                pass
        self._is_compileable = want_compileable
        self._supports_early_init = want_early_init

    @property
    def is_compileable(self) -> bool:
        return bool(getattr(self, "_is_compileable", False))

    @is_compileable.setter
    def is_compileable(self, value: bool) -> None:
        self._is_compileable = bool(value)

    @property
    def supports_early_init(self) -> bool:
        return bool(getattr(self, "_supports_early_init", False))

    @supports_early_init.setter
    def supports_early_init(self, value: bool) -> None:
        self._supports_early_init = bool(value)

    @property
    def is_croppable(self) -> bool:
        return self.layer_type == "full_attention"

    @property
    def is_initialized(self) -> bool:
        if self.layer_type == "full_attention":
            return self._cache._kv_seq_len(self._layer_idx) > 0
        return bool(self._cache.has_previous_state(self._layer_idx))

    @is_initialized.setter
    def is_initialized(self, _value: bool) -> None:
        return None

    def lazy_initialization(
        self,
        key_states: torch.Tensor | None = None,
        value_states: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        del args, kwargs
        if isinstance(key_states, torch.Tensor):
            self._cache._k_dtypes[self._layer_idx] = key_states.dtype
        if isinstance(value_states, torch.Tensor):
            self._cache._v_dtypes[self._layer_idx] = value_states.dtype

    def get_max_length(self) -> int:
        mx = self._cache.get_max_cache_shape(self._layer_idx)
        return -1 if mx is None else int(mx)

    @property
    def keys(self) -> torch.Tensor | None:
        c = self._cache
        idx = self._layer_idx
        if getattr(c, "is_static_hybrid_cache", False):
            return c._get_static_kv_layer_tensor(idx, is_key=True)  # type: ignore[attr-defined]
        if c.mode in ("fp8", "hadamard_int4"):
            sl = c._k_slots[idx]
            return None if sl is None else sl.dequantize(c._k_dtypes[idx])
        return c.key_cache[idx]

    @keys.setter
    def keys(self, val: torch.Tensor | None) -> None:
        c = self._cache
        idx = self._layer_idx
        if getattr(c, "is_static_hybrid_cache", False):
            if val is None:
                return
            c._set_static_kv_layer_tensor(idx, val, is_key=True)  # type: ignore[attr-defined]
            return
        if val is None:
            c._k_slots[idx] = None
            c.key_cache[idx] = None
            return
        c._k_dtypes[idx] = val.dtype
        if c.mode in ("fp8", "hadamard_int4"):
            c._k_slots[idx] = c._encode_slot(val)
        else:
            c.key_cache[idx] = c._encode_slot(val)

    @property
    def values(self) -> torch.Tensor | None:
        c = self._cache
        idx = self._layer_idx
        if getattr(c, "is_static_hybrid_cache", False):
            return c._get_static_kv_layer_tensor(idx, is_key=False)  # type: ignore[attr-defined]
        if c.mode in ("fp8", "hadamard_int4"):
            sl = c._v_slots[idx]
            return None if sl is None else sl.dequantize(c._v_dtypes[idx])
        return c.value_cache[idx]

    @values.setter
    def values(self, val: torch.Tensor | None) -> None:
        c = self._cache
        idx = self._layer_idx
        if getattr(c, "is_static_hybrid_cache", False):
            if val is None:
                return
            c._set_static_kv_layer_tensor(idx, val, is_key=False)  # type: ignore[attr-defined]
            return
        if val is None:
            c._v_slots[idx] = None
            c.value_cache[idx] = None
            return
        c._v_dtypes[idx] = val.dtype
        if c.mode in ("fp8", "hadamard_int4"):
            c._v_slots[idx] = c._encode_slot(val)
        else:
            c.value_cache[idx] = c._encode_slot(val)

    @property
    def conv_states(self) -> _SingleSlotStateList:
        return _SingleSlotStateList(self._cache, "conv_states", self._layer_idx)

    @property
    def recurrent_states(self) -> _SingleSlotStateList:
        return _SingleSlotStateList(self._cache, "recurrent_states", self._layer_idx)

    @property
    def has_previous_state(self) -> _LayerHasPreviousState:
        return _LayerHasPreviousState(self._cache, self._layer_idx)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._cache.update(
            key_states,
            value_states,
            self._layer_idx,
            cache_kwargs=cache_kwargs,
            **extra_kwargs,
        )

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self._cache.update_conv_state(
            conv_states,
            self._layer_idx,
            state_idx=state_idx,
            conv_kernel_size=conv_kernel_size,
            **kwargs,
        )

    def get_conv_state(self, state_idx: int = 0) -> torch.Tensor | None:
        return self._cache.get_conv_state(self._layer_idx, state_idx=state_idx)

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        return self._cache.update_recurrent_state(recurrent_states, self._layer_idx, state_idx=state_idx, **kwargs)

    def get_recurrent_state(self, state_idx: int = 0) -> Any:
        return self._cache.get_recurrent_state(self._layer_idx, state_idx=state_idx)

    def get_seq_length(self, **extra_kwargs: Any) -> int:
        return self._cache.get_seq_length(self._layer_idx, **extra_kwargs)

    def get_max_cache_shape(self) -> int | None:
        return self._cache.get_max_cache_shape(self._layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor | int, **extra_kwargs: Any) -> tuple[int, int]:
        return self._cache.get_mask_sizes(cache_position, self._layer_idx, **extra_kwargs)

    def crop(self, max_length: int) -> None:
        self._cache._crop_layer(self._layer_idx, max_length)

    def reset(self) -> None:
        self._cache._reset_layer(self._layer_idx)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        self._cache._reorder_layer(self._layer_idx, beam_idx)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self._cache._reorder_layer(self._layer_idx, indices)

    def batch_repeat_interleave(self, repeats: int) -> None:
        self._cache._repeat_layer(self._layer_idx, repeats)


class QuantizedHybridCache(_HFCacheBase):  # type: ignore[misc]
    """Hybrid KV + recurrent state cache with FP8 / Block-64 Hadamard INT4 full-attn compression.

    Compatible with both legacy Hugging Face `Cache` APIs (`transformers <= 5.23`) and modern
    `transformers >= 5.24` hybrid `Cache(layers=...)` contracts (`layers[idx]`, `conv_states`,
    `recurrent_states`, `has_previous_state`, `get_seq_length`, `get_max_cache_shape`,
    `get_mask_sizes`, `reorder_cache`, `crop`, `reset`, `batch_repeat_interleave`,
    `batch_select_indices`).

    Preserves `1.0x` SharedKV across Sandwich-Loop passes (`r >= 2` pass zero-length `k[..., :0, :]`
    via `SharedKVView` and read the pass-1 quantized slot directly with zero duplicate KV storage).

    Memory note:
      Resident KV storage is compressed in FP8 (`~50%` of BF16/FP16) or Block-64 Hadamard INT4
      (`~27%` of BF16/FP16). However, standard dense `update()` currently materializes the full
      dequantized `[B, G, T, D]` K/V tensors for the active layer on return so stock PyTorch/HF
      attention implementations work unmodified. Sparse consumers (e.g. D-LSA top-K read paths)
      can call `gather_kv(layer_idx, token_indices)` to dequantize ONLY selected token positions.
    """

    def __init__(self, num_layers: int, layer_types: Sequence[str], mode: str = "fp8") -> None:
        self.mode = mode
        self.num_layers = int(num_layers)
        ltypes = [str(x) for x in layer_types]
        if len(ltypes) < self.num_layers:
            ltypes.extend(["full_attention"] * (self.num_layers - len(ltypes)))
        self.layer_types = ltypes[: self.num_layers]
        self._has_full_attention = "full_attention" in self.layer_types
        self.first_full = self.layer_types.index("full_attention") if self._has_full_attention else 0
        lin_indices = [idx for idx, lt in enumerate(self.layer_types) if lt == "linear_attention"]
        self.last_linear_layer: int | None = lin_indices[-1] if lin_indices else None
        self._k_slots: list[Any] = [None] * self.num_layers
        self._v_slots: list[Any] = [None] * self.num_layers
        self._k_dtypes: list[torch.dtype] = [torch.float32] * self.num_layers
        self._v_dtypes: list[torch.dtype] = [torch.float32] * self.num_layers
        self.key_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.conv_states: list[torch.Tensor | None] = [None] * self.num_layers
        self.recurrent_states: list[Any] = [None] * self.num_layers

        layer_wrappers = [
            _QuantizedCacheLayer(self, i, self.layer_types[i]) for i in range(self.num_layers)
        ]
        if _HFCacheBase is not object:
            inited = False
            # Attempt modern transformers 5.24+ Cache(layers=...) signature first
            try:
                super().__init__(layers=layer_wrappers)
                inited = True
            except (TypeError, ValueError):
                pass
            if not inited:
                try:
                    super().__init__(layers=[])
                    inited = True
                except (TypeError, ValueError):
                    pass
            if not inited:
                try:
                    super().__init__()
                except (TypeError, ValueError):
                    pass
        if getattr(self, "layers", None) is not layer_wrappers:
            self.layers: list[_QuantizedCacheLayer] = layer_wrappers

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * self.num_layers

    def is_recording_past(self, layer_idx: int = 0) -> bool:
        del layer_idx
        return False

    @property
    def has_previous_state(self) -> _QuantizedHasPreviousState:
        return _QuantizedHasPreviousState(self)

    @property
    def is_initialized(self) -> bool:
        if any(self._kv_seq_len(i) > 0 for i in range(self.num_layers)):
            return True
        return any(x is not None for x in self.conv_states) or any(x is not None for x in self.recurrent_states)

    @property
    def seen_tokens(self) -> int:
        return self.get_seq_length()

    def __len__(self) -> int:
        return self.num_layers

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        idx = int(layer_idx)
        return self.layers[idx].keys, self.layers[idx].values

    def _encode_slot(self, x: torch.Tensor) -> Any:
        if self.mode == "fp8":
            return _FP8Slot.from_float(x)
        if self.mode == "hadamard_int4":
            return _HadamardINT4Slot.from_float(x)
        if self.mode == "bf16":
            return x.to(torch.bfloat16)
        if self.mode == "fp16":
            return x.to(torch.float16)
        return x

    def _kv_seq_len(self, layer_idx: int) -> int:
        if not (0 <= layer_idx < self.num_layers):
            return 0
        if self.mode in ("fp8", "hadamard_int4"):
            sl = self._k_slots[layer_idx]
            return 0 if sl is None else int(sl.seq_len)
        kc = self.key_cache[layer_idx]
        return 0 if kc is None else int(kc.shape[-2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new KV tokens (when `T_new > 0`) and return full layer `(K, V)`.

        NOTE: For quantized modes (`"fp8"`, `"hadamard_int4"`), resident cache storage stays
        compressed while `update()` materializes the full `[B, G, T_total, D]` K/V tensors on
        return to satisfy standard dense/SDPA attention callers. Use `gather_kv()` for sparse
        selected-token dequantization without full-sequence materialization.
        """
        del cache_kwargs, extra_kwargs
        out_dt = key_states.dtype
        v_dt = value_states.dtype
        self._k_dtypes[layer_idx] = out_dt
        self._v_dtypes[layer_idx] = v_dt
        t_new = int(key_states.shape[-2])

        if self.mode in ("fp8", "hadamard_int4"):
            ks = self._k_slots[layer_idx]
            vs = self._v_slots[layer_idx]
            if t_new > 0:
                if ks is None:
                    ks = self._encode_slot(key_states)
                    vs = self._encode_slot(value_states)
                    self._k_slots[layer_idx] = ks
                    self._v_slots[layer_idx] = vs
                else:
                    ks.append(key_states)
                    vs.append(value_states)
            require(ks is not None and vs is not None, f"empty quantized KV slot at layer {layer_idx}")
            return ks.dequantize(out_dt), vs.dequantize(v_dt)

        # Native / explicit float dtype storage
        if t_new > 0:
            k_enc = self._encode_slot(key_states)
            v_enc = self._encode_slot(value_states)
            if self.key_cache[layer_idx] is None:
                self.key_cache[layer_idx] = k_enc
                self.value_cache[layer_idx] = v_enc
            else:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k_enc], dim=-2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v_enc], dim=-2)
        kc = self.key_cache[layer_idx]
        vc = self.value_cache[layer_idx]
        require(kc is not None and vc is not None, f"empty KV slot at layer {layer_idx}")
        assert kc is not None and vc is not None
        return kc.to(out_dt), vc.to(v_dt)

    def gather_kv(
        self,
        layer_idx: int,
        token_indices: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse-only read hook: gather & dequantize ONLY `token_indices` without full KV materialization."""
        idx = int(layer_idx)
        k_dt = dtype if dtype is not None else self._k_dtypes[idx]
        v_dt = dtype if dtype is not None else self._v_dtypes[idx]
        if self.mode in ("fp8", "hadamard_int4"):
            ks = self._k_slots[idx]
            vs = self._v_slots[idx]
            require(ks is not None and vs is not None, f"empty quantized KV slot at layer {idx}")
            return ks.dequantize_slice(token_indices, k_dt), vs.dequantize_slice(token_indices, v_dt)
        kc = self.key_cache[idx]
        vc = self.value_cache[idx]
        require(kc is not None and vc is not None, f"empty KV slot at layer {idx}")
        assert kc is not None and vc is not None
        t_idx = token_indices.to(device=kc.device, dtype=torch.long)
        return kc.index_select(-2, t_idx).to(k_dt), vc.index_select(-2, t_idx).to(v_dt)

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Update short-conv state for a linear-attention layer (HF 5.20-5.24+ hybrid contract)."""
        del kwargs
        require(int(state_idx) == 0, f"QuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        prev = self.conv_states[idx]
        if prev is None:
            full_conv = conv_states
            if conv_kernel_size is not None and full_conv.shape[-1] < int(conv_kernel_size):
                full_conv = F.pad(full_conv, (int(conv_kernel_size) - full_conv.shape[-1], 0), value=0)
        else:
            full_conv = torch.cat([prev, conv_states], dim=-1)
        keep_w = int(conv_kernel_size) if conv_kernel_size is not None else full_conv.shape[-1]
        self.conv_states[idx] = full_conv[..., -keep_w:].contiguous()
        return full_conv

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        require(int(state_idx) == 0, f"QuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        return self.conv_states[idx] if 0 <= idx < self.num_layers else None

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        """Update DeltaNet / HSSD recurrent state for a linear-attention layer (HF 5.20-5.24+ hybrid contract)."""
        del kwargs
        require(int(state_idx) == 0, f"QuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        self.recurrent_states[idx] = recurrent_states
        return recurrent_states

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any:
        require(int(state_idx) == 0, f"QuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        return self.recurrent_states[idx] if 0 <= idx < self.num_layers else None

    def get_seq_length(self, layer_idx: int | None = None, **extra_kwargs: Any) -> int:
        del extra_kwargs
        if layer_idx is None:
            if self._has_full_attention:
                seq_l = self._kv_seq_len(self.first_full)
                if seq_l > 0:
                    return seq_l
                for i, lt in enumerate(self.layer_types):
                    if lt == "full_attention":
                        sl = self._kv_seq_len(i)
                        if sl > 0:
                            return sl
            for rs in self.recurrent_states:
                sc = getattr(rs, "step_count", None)
                if isinstance(sc, torch.Tensor) and sc.numel() > 0:
                    return int(sc.max().item())
            return 0

        idx = int(layer_idx)
        if not (0 <= idx < self.num_layers):
            return 0
        sl = self._kv_seq_len(idx)
        if sl > 0:
            return sl
        if self.layer_types[idx] != "full_attention":
            if self._has_full_attention:
                return self._kv_seq_len(self.first_full)
            rs = self.recurrent_states[idx]
            sc = getattr(rs, "step_count", None)
            if isinstance(sc, torch.Tensor) and sc.numel() > 0:
                return int(sc.max().item())
        return 0

    def get_usable_length(self, new_seq_length: int, layer_idx: int | None = None) -> int:
        del new_seq_length
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self, layer_idx: int | None = None) -> int | None:
        del layer_idx
        return None

    def get_mask_sizes(
        self,
        cache_position: torch.Tensor | int,
        layer_idx: int = 0,
        **extra_kwargs: Any,
    ) -> tuple[int, int]:
        """Return `(kv_length, kv_offset)` for HF `create_causal_mask` (`transformers 5.x`)."""
        del extra_kwargs
        if isinstance(cache_position, torch.Tensor):
            q_len = int(cache_position.shape[0]) if cache_position.ndim > 0 else 1
        else:
            q_len = int(cache_position)
        return self.get_seq_length(layer_idx) + q_len, 0

    def _crop_layer(self, layer_idx: int, max_length: int) -> None:
        m = max(0, int(max_length))
        if m == 0:
            self._reset_layer(layer_idx)
            return
        ks = self._k_slots[layer_idx]
        if ks is not None:
            ks.crop(m)
        vs = self._v_slots[layer_idx]
        if vs is not None:
            vs.crop(m)
        kt = self.key_cache[layer_idx]
        if isinstance(kt, torch.Tensor) and kt.shape[-2] > m:
            self.key_cache[layer_idx] = kt[..., :m, :].contiguous()
        vt = self.value_cache[layer_idx]
        if isinstance(vt, torch.Tensor) and vt.shape[-2] > m:
            self.value_cache[layer_idx] = vt[..., :m, :].contiguous()

    def crop(self, max_length: int) -> None:
        """Crop cached KV sequences to at most `max_length` tokens (supports negative relative offsets)."""
        cur = self.get_seq_length()
        target = cur - abs(int(max_length)) if int(max_length) < 0 else int(max_length)
        target = max(0, target)
        if target == 0:
            self.reset()
            return
        if cur <= target:
            return
        for i in range(self.num_layers):
            self._crop_layer(i, target)

    def _reorder_layer(self, i: int, beam_idx: torch.Tensor) -> None:
        ks = self._k_slots[i]
        if ks is not None:
            ks.reorder_cache(beam_idx)
        vs = self._v_slots[i]
        if vs is not None:
            vs.reorder_cache(beam_idx)
        kt = self.key_cache[i]
        if isinstance(kt, torch.Tensor):
            self.key_cache[i] = kt.index_select(0, beam_idx.to(device=kt.device, dtype=torch.long)).contiguous()
        vt = self.value_cache[i]
        if isinstance(vt, torch.Tensor):
            self.value_cache[i] = vt.index_select(0, beam_idx.to(device=vt.device, dtype=torch.long)).contiguous()
        cs = self.conv_states[i]
        if isinstance(cs, torch.Tensor):
            self.conv_states[i] = cs.index_select(0, beam_idx.to(device=cs.device, dtype=torch.long)).contiguous()
        rs = self.recurrent_states[i]
        if rs is not None:
            if hasattr(rs, "reorder_cache") and callable(rs.reorder_cache):
                new_rs = rs.reorder_cache(beam_idx)
                if new_rs is not None:
                    self.recurrent_states[i] = new_rs
            elif isinstance(rs, torch.Tensor):
                self.recurrent_states[i] = rs.index_select(
                    0, beam_idx.to(device=rs.device, dtype=torch.long)
                ).contiguous()
            else:
                self.recurrent_states[i] = torch.index_select(rs, 0, beam_idx)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorder hybrid quantized KV slots, conv states, and recurrent (`HSSDCacheState`/Tensor) states."""
        for i in range(self.num_layers):
            self._reorder_layer(i, beam_idx)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select a subset/permutation of batch entries across all hybrid cache layers (HF 5.x)."""
        self.reorder_cache(indices)  # type: ignore[arg-type]

    def _repeat_layer(self, i: int, repeats: int) -> None:
        r = int(repeats)
        ks = self._k_slots[i]
        if ks is not None:
            ks.batch_repeat_interleave(r)
        vs = self._v_slots[i]
        if vs is not None:
            vs.batch_repeat_interleave(r)
        kt = self.key_cache[i]
        if isinstance(kt, torch.Tensor):
            self.key_cache[i] = kt.repeat_interleave(r, dim=0).contiguous()
        vt = self.value_cache[i]
        if isinstance(vt, torch.Tensor):
            self.value_cache[i] = vt.repeat_interleave(r, dim=0).contiguous()
        cs = self.conv_states[i]
        if isinstance(cs, torch.Tensor):
            self.conv_states[i] = cs.repeat_interleave(r, dim=0).contiguous()
        rs = self.recurrent_states[i]
        if rs is not None:
            if hasattr(rs, "repeat_interleave") and callable(rs.repeat_interleave):
                self.recurrent_states[i] = rs.repeat_interleave(r, dim=0)
            elif isinstance(rs, torch.Tensor):
                self.recurrent_states[i] = rs.repeat_interleave(r, dim=0).contiguous()

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat batch entries `repeats` times across all hybrid cache layers (HF 5.x beam search)."""
        for i in range(self.num_layers):
            self._repeat_layer(i, repeats)

    def _reset_layer(self, i: int) -> None:
        self._k_slots[i] = None
        self._v_slots[i] = None
        self.key_cache[i] = None
        self.value_cache[i] = None
        self.conv_states[i] = None
        self.recurrent_states[i] = None

    def reset(self) -> None:
        """Clear all cached KV slots, conv states, and recurrent states across all layers."""
        for i in range(self.num_layers):
            self._reset_layer(i)

    def kv_bytes(self) -> int:
        seen: set[int] = set()
        if self.mode in ("fp8", "hadamard_int4"):
            return _tensor_tree_bytes((*self._k_slots, *self._v_slots), seen)
        return _tensor_tree_bytes((*self.key_cache, *self.value_cache), seen)

    def recurrent_bytes(self) -> int:
        seen: set[int] = set()
        return _tensor_tree_bytes((*self.conv_states, *self.recurrent_states), seen)


def _tensor_tree_bytes(obj: Any, seen_ptrs: set[int]) -> int:
    """Accumulate unique backing-storage bytes across nested tensors, sequences, dicts, and `HSSDCacheState`."""
    if obj is None:
        return 0
    if isinstance(obj, _FP8Slot):
        tot = 0
        for t in (obj.q_data, obj.scale):
            if t.numel() == 0:
                continue
            ptr = int(t.untyped_storage().data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                tot += int(t.numel() * t.element_size())
        return tot
    if isinstance(obj, _HadamardINT4Slot):
        tot = 0
        for t in (obj.packed, obj.scale):
            if t.numel() == 0:
                continue
            ptr = int(t.untyped_storage().data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                tot += int(t.numel() * t.element_size())
        return tot
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 0:
            return 0
        st = obj.untyped_storage()
        ptr = int(st.data_ptr())
        if ptr in seen_ptrs:
            return 0
        seen_ptrs.add(ptr)
        return int(st.nbytes())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_tree_bytes(x, seen_ptrs) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_tree_bytes(v, seen_ptrs) for v in obj.values())
    if isinstance(obj, nn.Module):
        return 0
    if hasattr(obj, "_iter_tensors") and callable(obj._iter_tensors):
        return sum(_tensor_tree_bytes(t, seen_ptrs) for t in obj._iter_tensors())
    if hasattr(obj, "__dataclass_fields__"):
        return sum(_tensor_tree_bytes(getattr(obj, f), seen_ptrs) for f in obj.__dataclass_fields__)
    if hasattr(obj, "__dict__"):
        return sum(_tensor_tree_bytes(v, seen_ptrs) for v in vars(obj).values())
    if hasattr(obj, "__slots__"):
        return sum(_tensor_tree_bytes(getattr(obj, s), seen_ptrs) for s in obj.__slots__ if hasattr(obj, s))
    return 0


def _measure_any_cache_bytes(cache: Any) -> tuple[int, int]:
    """Return `(kv_bytes, recurrent_bytes)` for `QuantizedHybridCache`, `ToyHybridCache`, or HF `Cache`."""
    if cache is None:
        return 0, 0
    if isinstance(cache, QuantizedHybridCache):
        return cache.kv_bytes(), cache.recurrent_bytes()

    kv_b = 0
    rec_b = 0
    seen_ptrs: set[int] = set()

    for attr in ("key_cache", "value_cache"):
        seq = getattr(cache, attr, None)
        if isinstance(seq, (list, tuple)):
            kv_b += _tensor_tree_bytes(seq, seen_ptrs)
    for attr in ("conv_states", "recurrent_states"):
        seq = getattr(cache, attr, None)
        if isinstance(seq, (list, tuple)):
            rec_b += _tensor_tree_bytes(seq, seen_ptrs)
    layers = getattr(cache, "layers", None)
    if kv_b == 0 and rec_b == 0 and isinstance(layers, (list, tuple, nn.ModuleList)):
        for lyr in layers:
            for attr in ("keys", "values"):
                val = getattr(lyr, attr, None)
                if val is not None:
                    kv_b += _tensor_tree_bytes(val, seen_ptrs)
            for attr in ("conv_states", "recurrent_states"):
                val = getattr(lyr, attr, None)
                if val is not None:
                    rec_b += _tensor_tree_bytes(val, seen_ptrs)
    return kv_b, rec_b


# ============================================================================ Static Hybrid Cache & CUDA Graph Decode


def _index_copy_kv_inplace(dst: torch.Tensor, pos: torch.Tensor, src: torch.Tensor) -> None:
    """In-place `index_copy_(2, pos, src)` supporting `float8_e4m3fn` via zero-copy `uint8` view."""
    if dst.dtype == _FP8_DTYPE and _FP8_DTYPE is not torch.int8:
        dst.view(torch.uint8).index_copy_(2, pos, src.view(torch.uint8))
    else:
        dst.index_copy_(2, pos, src)


def _index_select_kv(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """`index_select(2, idx)` supporting `float8_e4m3fn` via zero-copy `uint8` view."""
    if src.dtype == _FP8_DTYPE and _FP8_DTYPE is not torch.int8:
        return src.view(torch.uint8).index_select(2, idx).view(src.dtype)
    return src.index_select(2, idx)


def _pytorch_static_kv_write_inplace(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    cache_pos: torch.Tensor,
    *,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Graph-safe pure-PyTorch single-token in-place static KV write (native + FP8)."""
    pos_1d = cache_pos.reshape(1).to(device=k_buf.device, dtype=torch.long)
    if k_scale is not None and v_scale is not None:
        kf = k_new.float()
        ks = (kf.abs().amax(dim=-1, keepdim=True) / _FP8_MAX).clamp_min(1e-8)
        kq = (kf / ks).clamp(-_FP8_MAX, _FP8_MAX)
        kq_t = (
            kq.to(k_buf.dtype)
            if hasattr(torch, "float8_e4m3fn") and k_buf.dtype == torch.float8_e4m3fn
            else kq.round().to(k_buf.dtype)
        )
        vf = v_new.float()
        vs = (vf.abs().amax(dim=-1, keepdim=True) / _FP8_MAX).clamp_min(1e-8)
        vq = (vf / vs).clamp(-_FP8_MAX, _FP8_MAX)
        vq_t = (
            vq.to(v_buf.dtype)
            if hasattr(torch, "float8_e4m3fn") and v_buf.dtype == torch.float8_e4m3fn
            else vq.round().to(v_buf.dtype)
        )
        _index_copy_kv_inplace(k_buf, pos_1d, kq_t)
        _index_copy_kv_inplace(v_buf, pos_1d, vq_t)
        k_scale.index_copy_(2, pos_1d, ks.to(k_scale.dtype))
        v_scale.index_copy_(2, pos_1d, vs.to(v_scale.dtype))
    else:
        _index_copy_kv_inplace(k_buf, pos_1d, k_new.to(k_buf.dtype))
        _index_copy_kv_inplace(v_buf, pos_1d, v_new.to(v_buf.dtype))


def _pytorch_static_kv_decode_attention(
    query: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    valid_len: torch.Tensor,
    *,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    scaling: float | None = None,
    mem_idx: torch.Tensor | None = None,
    window: int | None = None,
    sinks: int = 0,
) -> torch.Tensor:
    """Graph-safe pure-PyTorch `T=1` dense static-KV decode attention fallback (`[B, 1, H, D]`)."""
    del mem_idx, window, sinks
    h = int(query.shape[1])
    g = int(k_buf.shape[1])
    max_len = int(k_buf.shape[2])
    if k_scale is not None and v_scale is not None:
        k = _FP8Slot._dequant_pair(k_buf, k_scale, query.dtype)
        v = _FP8Slot._dequant_pair(v_buf, v_scale, query.dtype)
    else:
        k = k_buf if k_buf.dtype == query.dtype else k_buf.to(query.dtype)
        v = v_buf if v_buf.dtype == query.dtype else v_buf.to(query.dtype)
    if h != g:
        k = k.repeat_interleave(h // g, dim=1)
        v = v.repeat_interleave(h // g, dim=1)
    vlen = valid_len.reshape(1).to(device=query.device)
    k_pos = torch.arange(max_len, device=query.device, dtype=vlen.dtype)
    mask = (k_pos < vlen).view(1, 1, 1, max_len)
    o = F.scaled_dot_product_attention(query, k, v, attn_mask=mask, scale=scaling)
    return o.transpose(1, 2)


def _resolve_static_kv_write_fn() -> Callable[..., None]:
    try:
        from ..model.lsa import static_kv_write_inplace  # type: ignore[attr-defined]

        if callable(static_kv_write_inplace):
            return static_kv_write_inplace
    except ImportError:
        pass
    return _pytorch_static_kv_write_inplace


def _resolve_static_kv_decode_attn_fn() -> Callable[..., torch.Tensor]:
    try:
        from ..model.lsa import static_kv_decode_attention  # type: ignore[attr-defined]

        if callable(static_kv_decode_attention):
            return static_kv_decode_attention
    except ImportError:
        pass
    return _pytorch_static_kv_decode_attention


def _resolve_static_lsa_buffer_cls() -> Any | None:
    try:
        from ..model.lsa import StaticLSABucketBuffer  # type: ignore[attr-defined]

        return StaticLSABucketBuffer
    except ImportError:
        return None


def _has_static_kv_decode_attention_kernel() -> bool:
    try:
        from ..model.lsa import static_kv_decode_attention  # type: ignore[attr-defined]

        return callable(static_kv_decode_attention)
    except ImportError:
        return False


def _model_has_lsa_attention(model: nn.Module | None) -> bool:
    if model is None:
        return False
    tm = find_text_model(model)
    cfg = getattr(tm, "config", None)
    return getattr(cfg, "_attn_implementation", None) == "lsa"


def _model_supports_fused_fp8_static_kv(
    model: nn.Module | None,
    *,
    max_cache_len: int | None = None,
) -> bool:
    """Return True iff active `lsa_attention` will handle every full-attn layer on its static-KV fast path."""
    if not _has_static_kv_decode_attention_kernel() or not _model_has_lsa_attention(model):
        return False
    assert model is not None
    tm = find_text_model(model)
    has_lsa_buf_cls = _resolve_static_lsa_buffer_cls() is not None
    for mod in tm.modules():
        ix = getattr(mod, "lsa_indexer", None)
        if ix is None:
            continue
        ix_cfg = getattr(ix, "cfg", None)
        mode = getattr(ix_cfg, "mode", None)
        if mode in ("off", "dense", "distill"):
            continue
        if mode == "sparse":
            per_head = bool(getattr(ix_cfg, "per_head_select", False))
            if not per_head and has_lsa_buf_cls:
                continue
            if max_cache_len is not None:
                res_win_fn = getattr(ix_cfg, "resolved_window", None)
                win = int(res_win_fn()) if callable(res_win_fn) else int(getattr(ix_cfg, "window", 0) or 0)
                if int(max_cache_len) <= win:
                    continue
            return False
        # e.g. `mode == "hybrid"` or unknown modes fall through in `lsa_attention()`
        return False
    return True


def _discover_sparse_lsa_indexers(model: nn.Module | None) -> list[tuple[int, Any]]:
    """Return sorted `(virtual_cache_idx, LSAIndexer)` pairs for active sparse D-LSA layers."""
    if model is None:
        return []
    tm = find_text_model(model)
    layers = getattr(tm, "layers", None)
    if not isinstance(layers, (list, tuple, nn.ModuleList)):
        return []
    found: dict[int, Any] = {}
    for vidx, lyr in enumerate(layers):
        slot = getattr(lyr, "slot", None)
        inner = getattr(lyr, "inner", lyr)
        cidx = int(slot.cache_idx) if slot is not None else int(vidx)
        if cidx in found:
            continue
        attn = getattr(inner, "self_attn", None)
        ix = getattr(attn, "lsa_indexer", None) if attn is not None else None
        if ix is None:
            continue
        ix_cfg = getattr(ix, "cfg", None)
        mode = getattr(ix_cfg, "mode", None)
        per_head = bool(getattr(ix_cfg, "per_head_select", False))
        if mode == "sparse" and not per_head:
            found[cidx] = ix
    return sorted(found.items())


def _copy_tensor_inplace_safe(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst is src:
        return
    if dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr():
        if dst.data_ptr() == src.data_ptr() and dst.stride() == src.stride():
            return
        dst.copy_(src.clone())
        return
    dst.copy_(src)


def _object_state_field_names(obj: Any) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    dc_fields = getattr(obj, "__dataclass_fields__", None)
    if isinstance(dc_fields, dict):
        for fn in dc_fields:
            if fn not in seen and hasattr(obj, fn):
                seen.add(fn)
                names.append(fn)
    if hasattr(obj, "__dict__"):
        for k in vars(obj):
            if k not in seen:
                seen.add(k)
                names.append(k)
    cls_slots = getattr(type(obj), "__slots__", None)
    if isinstance(cls_slots, str):
        cls_slots = (cls_slots,)
    if isinstance(cls_slots, (tuple, list)):
        for s in cls_slots:
            if s not in seen and hasattr(obj, s):
                seen.add(s)
                names.append(s)
    return names


def _can_copy_state_inplace(dst: Any, src: Any, _seen: set[tuple[int, int]] | None = None) -> tuple[bool, bool]:
    """Return `(compatible, has_tensor)` checking whether `src` can be copied in-place into `dst`."""
    if dst is src:
        return True, isinstance(dst, torch.Tensor)
    if dst is None or src is None:
        return (dst is None and src is None), False
    if isinstance(dst, torch.Tensor) or isinstance(src, torch.Tensor):
        if not (isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor)):
            return False, False
        ok = dst.shape == src.shape and dst.dtype == src.dtype and dst.device == src.device
        return ok, ok
    if type(dst) is not type(src):
        return False, False
    if isinstance(dst, (int, float, bool, str, bytes)):
        return True, False
    if _seen is None:
        _seen = set()
    pair = (id(dst), id(src))
    if pair in _seen:
        return True, False
    _seen.add(pair)
    if isinstance(dst, (list, tuple)):
        if len(dst) != len(src):
            return False, False
        any_t = False
        for a, b in zip(dst, src):
            ok, ht = _can_copy_state_inplace(a, b, _seen)
            if not ok:
                return False, False
            any_t = any_t or ht
        return True, any_t
    if isinstance(dst, dict):
        if set(dst.keys()) != set(src.keys()):
            return False, False
        any_t = False
        for k in dst:
            ok, ht = _can_copy_state_inplace(dst[k], src[k], _seen)
            if not ok:
                return False, False
            any_t = any_t or ht
        return True, any_t
    if isinstance(dst, nn.Module):
        return False, False
    fnames = _object_state_field_names(dst)
    if not fnames:
        return False, False
    any_t = False
    for fn in fnames:
        if not hasattr(src, fn):
            return False, False
        a = getattr(dst, fn)
        b = getattr(src, fn)
        # Allow optional scalar/None cache metadata (e.g. `_cached_mid_ring`, `_uniform_step`, `_all_swa_valid`)
        if (a is None or isinstance(a, (int, float, bool, str))) and (
            b is None or isinstance(b, (int, float, bool, str))
        ):
            continue
        ok, ht = _can_copy_state_inplace(a, b, _seen)
        if not ok:
            return False, False
        any_t = any_t or ht
    return True, any_t


def _do_copy_state_inplace(dst: Any, src: Any, _seen: set[tuple[int, int]] | None = None) -> None:
    if dst is src or dst is None or src is None:
        return
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        _copy_tensor_inplace_safe(dst, src)
        return
    if _seen is None:
        _seen = set()
    pair = (id(dst), id(src))
    if pair in _seen:
        return
    _seen.add(pair)
    if isinstance(dst, (list, tuple)):
        for a, b in zip(dst, src):
            _do_copy_state_inplace(a, b, _seen)
        return
    if isinstance(dst, dict):
        for k in dst:
            _do_copy_state_inplace(dst[k], src[k], _seen)
        return
    for fn in _object_state_field_names(dst):
        a = getattr(dst, fn)
        b = getattr(src, fn)
        if (a is None or isinstance(a, (int, float, bool, str))) and (
            b is None or isinstance(b, (int, float, bool, str))
        ):
            if a != b:
                try:
                    setattr(dst, fn, b)
                except (AttributeError, TypeError):
                    pass
        else:
            _do_copy_state_inplace(a, b, _seen)


def _copy_state_inplace(dst: Any, src: Any) -> bool:
    """Copy `src` tensors into `dst` in-place preserving tensor GPU addresses. Returns True if copied."""
    if dst is src:
        return True
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        if dst.shape == src.shape and dst.dtype == src.dtype and dst.device == src.device:
            _copy_tensor_inplace_safe(dst, src)
            return True
        return False
    ok, has_t = _can_copy_state_inplace(dst, src)
    if not ok or not has_t:
        return False
    _do_copy_state_inplace(dst, src)
    return True


def _clone_state_value(
    val: Any,
    *,
    device: torch.device | None = None,
    zero: bool = False,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Deep-clone a tensor or custom recurrent state object onto `device` (optionally zero-initialized)."""
    if val is None or isinstance(val, (int, float, bool, str, bytes)):
        return val
    if _memo is None:
        _memo = {}
    vid = id(val)
    if vid in _memo:
        return _memo[vid]
    if isinstance(val, torch.Tensor):
        dev = val.device if device is None else device
        out = (
            torch.zeros(val.shape, dtype=val.dtype, device=dev)
            if zero
            else val.detach().to(device=dev).clone().contiguous()
        )
        _memo[vid] = out
        return out
    if isinstance(val, list):
        out_l: list[Any] = []
        _memo[vid] = out_l
        for item in val:
            out_l.append(_clone_state_value(item, device=device, zero=zero, _memo=_memo))
        return out_l
    if isinstance(val, tuple):
        out_t = tuple(_clone_state_value(item, device=device, zero=zero, _memo=_memo) for item in val)
        _memo[vid] = out_t
        return out_t
    if isinstance(val, dict):
        out_d: dict[Any, Any] = {}
        _memo[vid] = out_d
        for k, v in val.items():
            out_d[k] = _clone_state_value(v, device=device, zero=zero, _memo=_memo)
        return out_d
    if isinstance(val, nn.Module):
        return val
    fnames = _object_state_field_names(val)
    if not fnames:
        return val
    cls = type(val)
    try:
        dup = cls.__new__(cls)
    except Exception:
        return val
    _memo[vid] = dup
    for fn in fnames:
        fv = getattr(val, fn)
        cloned = _clone_state_value(fv, device=device, zero=zero, _memo=_memo)
        try:
            setattr(dup, fn, cloned)
        except (AttributeError, TypeError):
            pass
    return dup


def _zero_state_inplace(val: Any, _seen: set[int] | None = None) -> None:
    """Zero all tensors inside `val` in-place while preserving tensor object identities/addresses."""
    if val is None or isinstance(val, (int, float, bool, str, bytes, nn.Module)):
        return
    if _seen is None:
        _seen = set()
    vid = id(val)
    if vid in _seen:
        return
    _seen.add(vid)
    if isinstance(val, torch.Tensor):
        val.zero_()
        return
    if isinstance(val, (list, tuple)):
        for item in val:
            _zero_state_inplace(item, _seen)
        return
    if isinstance(val, dict):
        for v in val.values():
            _zero_state_inplace(v, _seen)
        return
    for fn in _object_state_field_names(val):
        _zero_state_inplace(getattr(val, fn), _seen)


class _InPlaceTensorList(list):
    """`list` subclass preserving pre-allocated tensor/state GPU addresses on item assignment.

    Critical for CUDA-Graph capture safety: when HF `Qwen3_5GatedDeltaNet` or `ToyGatedDeltaNet`
    executes `cache.conv_states[i] = new_tensor` or `cache.recurrent_states[i] = new_state`, this
    copies matching tensors IN-PLACE into the pre-allocated slot buffer instead of rebinding the
    list entry to a fresh temporary address.
    """

    def __setitem__(self, idx: Any, value: Any) -> None:
        if isinstance(idx, slice):
            super().__setitem__(idx, value)
            return
        i = int(idx)
        n = len(self)
        if i < 0:
            i += n
        if 0 <= i < n:
            existing = list.__getitem__(self, i)
            if existing is not None and value is not None and _copy_state_inplace(existing, value):
                return
        list.__setitem__(self, i, value)

    def set_raw(self, idx: int, value: Any) -> None:
        """Bind `self[idx]` directly without in-place copy (used for initial allocation/reset)."""
        list.__setitem__(self, int(idx), value)


def _extract_cache_kv_layer(
    src_cache: Any,
    idx: int,
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.dtype, torch.dtype] | None:
    """Extract `(kind, k, v, k_scale, v_scale, k_dtype, v_dtype)` from any supported cache object."""
    if src_cache is None:
        return None
    if isinstance(src_cache, StaticQuantizedHybridCache):
        if 0 <= idx < src_cache.num_layers:
            if src_cache.mode == "fp8" and src_cache.k_fp8[idx] is not None and src_cache.v_fp8[idx] is not None:
                return (
                    "fp8_static",
                    src_cache.k_fp8[idx],  # type: ignore[return-value]
                    src_cache.v_fp8[idx],  # type: ignore[return-value]
                    src_cache.k_scale[idx],
                    src_cache.v_scale[idx],
                    src_cache._k_dtypes[idx],
                    src_cache._v_dtypes[idx],
                )
            if src_cache.key_cache[idx] is not None and src_cache.value_cache[idx] is not None:
                return (
                    "tensor",
                    src_cache.key_cache[idx],  # type: ignore[return-value]
                    src_cache.value_cache[idx],  # type: ignore[return-value]
                    None,
                    None,
                    src_cache._k_dtypes[idx],
                    src_cache._v_dtypes[idx],
                )
        return None
    if isinstance(src_cache, QuantizedHybridCache):
        if 0 <= idx < src_cache.num_layers:
            if src_cache.mode == "fp8":
                ks = src_cache._k_slots[idx]
                vs = src_cache._v_slots[idx]
                if isinstance(ks, _FP8Slot) and isinstance(vs, _FP8Slot) and ks.seq_len > 0:
                    return (
                        "fp8_slot",
                        ks.q_data,
                        vs.q_data,
                        ks.scale,
                        vs.scale,
                        src_cache._k_dtypes[idx],
                        src_cache._v_dtypes[idx],
                    )
                return None
            if src_cache.mode == "hadamard_int4":
                ks = src_cache._k_slots[idx]
                vs = src_cache._v_slots[idx]
                if ks is not None and vs is not None and ks.seq_len > 0:
                    k_dq = ks.dequantize(src_cache._k_dtypes[idx])
                    v_dq = vs.dequantize(src_cache._v_dtypes[idx])
                    return ("tensor", k_dq, v_dq, None, None, k_dq.dtype, v_dq.dtype)
                return None
            kc = src_cache.key_cache[idx]
            vc = src_cache.value_cache[idx]
            if isinstance(kc, torch.Tensor) and isinstance(vc, torch.Tensor) and kc.numel() > 0:
                return ("tensor", kc, vc, None, None, src_cache._k_dtypes[idx], src_cache._v_dtypes[idx])
        return None
    if isinstance(src_cache, (tuple, list)):
        if 0 <= idx < len(src_cache):
            pair = src_cache[idx]
            if (
                isinstance(pair, (tuple, list))
                and len(pair) >= 2
                and isinstance(pair[0], torch.Tensor)
                and isinstance(pair[1], torch.Tensor)
                and pair[0].numel() > 0
            ):
                return ("tensor", pair[0], pair[1], None, None, pair[0].dtype, pair[1].dtype)
        return None
    kc_list = getattr(src_cache, "key_cache", None)
    vc_list = getattr(src_cache, "value_cache", None)
    if (
        isinstance(kc_list, (list, tuple))
        and isinstance(vc_list, (list, tuple))
        and 0 <= idx < len(kc_list)
        and 0 <= idx < len(vc_list)
        and isinstance(kc_list[idx], torch.Tensor)
        and isinstance(vc_list[idx], torch.Tensor)
        and kc_list[idx].numel() > 0
    ):
        k_t = kc_list[idx]
        v_t = vc_list[idx]
        return ("tensor", k_t, v_t, None, None, k_t.dtype, v_t.dtype)
    layers = getattr(src_cache, "layers", None)
    if isinstance(layers, (list, tuple, nn.ModuleList)) and 0 <= idx < len(layers):
        lyr = layers[idx]
        k_t = getattr(lyr, "keys", None)
        v_t = getattr(lyr, "values", None)
        if isinstance(k_t, torch.Tensor) and isinstance(v_t, torch.Tensor) and k_t.numel() > 0:
            return ("tensor", k_t, v_t, None, None, k_t.dtype, v_t.dtype)
    return None


def _unwrap_linear_state_container(val: Any) -> Any | None:
    """Unwrap TF 5.24.1 `dict`-backed (`{0: tensor}` / `{0: None}`) or single-slot list linear-state containers."""
    if val is None:
        return None
    if isinstance(val, Mapping):
        v0 = val.get(0)
        if v0 is not None:
            return v0
        for v in val.values():
            if v is not None:
                return v
        return None
    if isinstance(val, (list, tuple, _SingleSlotStateList)):
        if len(val) > 0 and val[0] is not None:
            return val[0]
        return None
    return val


def _extract_cache_linear_state(src_cache: Any, idx: int, attr_plural: str, attr_single: str) -> Any | None:
    if src_cache is None or isinstance(src_cache, (tuple, list)):
        return None
    top = getattr(src_cache, attr_plural, None)
    if isinstance(top, (list, tuple)) and 0 <= idx < len(top) and top[idx] is not None:
        unwrapped = _unwrap_linear_state_container(top[idx])
        if unwrapped is not None:
            return unwrapped
    layers = getattr(src_cache, "layers", None)
    if isinstance(layers, (list, tuple, nn.ModuleList)) and 0 <= idx < len(layers):
        lyr = layers[idx]
        for attr in (attr_plural, attr_single):
            val = getattr(lyr, attr, None)
            if val is not None:
                unwrapped = _unwrap_linear_state_container(val)
                if unwrapped is not None:
                    return unwrapped
    return None


def _infer_cache_num_layers(src_cache: Any) -> int:
    if isinstance(src_cache, (tuple, list)):
        return len(src_cache)
    nl = getattr(src_cache, "num_layers", None)
    if isinstance(nl, int) and nl > 0:
        return nl
    best = 0
    for attr in ("layers", "layer_types", "key_cache", "value_cache", "conv_states", "recurrent_states"):
        seq = getattr(src_cache, attr, None)
        if isinstance(seq, (list, tuple, nn.ModuleList)):
            best = max(best, len(seq))
    if best == 0 and hasattr(src_cache, "__len__"):
        try:
            best = len(src_cache)
        except Exception:
            pass
    return best


def _quantize_fp8_tensor(x: torch.Tensor, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / _FP8_MAX).clamp_min(1e-8)
    q = (xf / sc).clamp(-_FP8_MAX, _FP8_MAX)
    q_t = (
        q.to(target_dtype)
        if hasattr(torch, "float8_e4m3fn") and target_dtype == torch.float8_e4m3fn
        else q.round().to(target_dtype)
    )
    return q_t, sc


_STATIC_VALID_MODES = frozenset({"native", "bf16", "fp16", "fp32", "fp8"})


class StaticQuantizedHybridCache(QuantizedHybridCache):
    """Fixed-address CUDA-Graph-safe hybrid KV + linear-state cache (native float + FP8 KV + SharedKV 1.0x).

    Maintains pre-allocated `[B, G, max_cache_len, D]` KV buffers, `_InPlaceTensorList` slots for
    `conv_states` and `recurrent_states` (preserving fixed GPU memory addresses across graph replays),
    GPU-resident position counters (`cache_position: int64[1]`, `valid_len: int32[1]`), and optional
    `StaticLSABucketBuffer` slots synchronized incrementally at `block_size` boundaries.
    """

    is_static_hybrid_cache: bool = True

    def __init__(
        self,
        num_layers: int,
        layer_types: Sequence[str],
        *,
        max_cache_len: int,
        batch_size: int = 1,
        mode: str = "native",
        device: torch.device | str | None = None,
        unpadded_decode: bool = True,
        fused_fp8_return: bool = True,
    ) -> None:
        require(
            mode in _STATIC_VALID_MODES,
            f"StaticQuantizedHybridCache mode must be one of {sorted(_STATIC_VALID_MODES)}, got {mode!r}",
        )
        require(int(max_cache_len) >= 1, f"max_cache_len must be >= 1, got {max_cache_len}")
        require(int(batch_size) >= 1, f"batch_size must be >= 1, got {batch_size}")
        self.is_static_hybrid_cache = True
        self._max_cache_len: int = int(max_cache_len)
        self._batch_size: int = int(batch_size)
        self._device: torch.device = torch.device(device) if device is not None else torch.device("cpu")
        self.unpadded_decode: bool = bool(unpadded_decode)
        self.fused_fp8_return: bool = bool(fused_fp8_return)
        self._seq_len_py: int = 0
        self._prefer_own_cache_position: bool = False
        self.k_fp8: list[torch.Tensor | None] = [None] * int(num_layers)
        self.v_fp8: list[torch.Tensor | None] = [None] * int(num_layers)
        self.k_scale: list[torch.Tensor | None] = [None] * int(num_layers)
        self.v_scale: list[torch.Tensor | None] = [None] * int(num_layers)
        self._lsa_slots: dict[int, Any] = {}
        self._lsa_indexers: dict[int, Any] = {}

        super().__init__(num_layers=int(num_layers), layer_types=layer_types, mode=mode)

        self.conv_states = _InPlaceTensorList([None] * self.num_layers)
        self.recurrent_states = _InPlaceTensorList([None] * self.num_layers)
        self.cache_position: torch.Tensor = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self.valid_len: torch.Tensor = torch.zeros((1,), dtype=torch.int32, device=self._device)

        for lyr in self.layers:
            lyr.supports_early_init = False
            lyr.is_compileable = True

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._batch_size = int(value)

    @property
    def max_cache_len(self) -> int:
        return self._max_cache_len

    @max_cache_len.setter
    def max_cache_len(self, value: int) -> None:
        self._max_cache_len = int(value)

    @property
    def device(self) -> torch.device:
        return self._device

    @device.setter
    def device(self, value: torch.device | str) -> None:
        self._device = torch.device(value)

    def _target_float_dtype(self, fallback: torch.dtype) -> torch.dtype:
        if self.mode == "bf16":
            return torch.bfloat16
        if self.mode == "fp16":
            return torch.float16
        if self.mode == "fp32":
            return torch.float32
        return fallback

    def _alloc_kv_layer(
        self,
        layer_idx: int,
        *,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        k_dtype: torch.dtype,
        v_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        idx = int(layer_idx)
        self._k_dtypes[idx] = k_dtype
        self._v_dtypes[idx] = v_dtype
        if self.device != device:
            self.device = device
            self.cache_position = self.cache_position.to(device=device)
            self.valid_len = self.valid_len.to(device=device)
        shape = (int(batch_size), int(num_kv_heads), self.max_cache_len, int(head_dim))
        if self.mode == "fp8":
            self.k_fp8[idx] = torch.zeros(shape, dtype=_FP8_DTYPE, device=device)
            self.v_fp8[idx] = torch.zeros(shape, dtype=_FP8_DTYPE, device=device)
            s_shape = (int(batch_size), int(num_kv_heads), self.max_cache_len, 1)
            self.k_scale[idx] = torch.ones(s_shape, dtype=torch.float32, device=device)
            self.v_scale[idx] = torch.ones(s_shape, dtype=torch.float32, device=device)
            self.key_cache[idx] = None
            self.value_cache[idx] = None
        else:
            k_dt = self._target_float_dtype(k_dtype)
            v_dt = self._target_float_dtype(v_dtype)
            self.key_cache[idx] = torch.zeros(shape, dtype=k_dt, device=device)
            self.value_cache[idx] = torch.zeros(shape, dtype=v_dt, device=device)

    @classmethod
    def from_template_cache(
        cls,
        template_cache: Any,
        *,
        max_cache_len: int,
        mode: str | None = None,
        unpadded_decode: bool = True,
        fused_fp8_return: bool = True,
        num_layers: int | None = None,
        layer_types: Sequence[str] | None = None,
        device: torch.device | str | None = None,
        model: nn.Module | None = None,
    ) -> StaticQuantizedHybridCache:
        """Allocate a `StaticQuantizedHybridCache` whose buffer shapes/dtypes match `template_cache`."""
        n_layers = int(num_layers) if num_layers is not None else _infer_cache_num_layers(template_cache)
        if n_layers <= 0 and model is not None:
            tm = find_text_model(model)
            n_layers = int(getattr(tm.config, "num_hidden_layers", len(getattr(tm, "layers", []))))
        require(n_layers > 0, "cannot infer num_layers for StaticQuantizedHybridCache")

        if layer_types is not None:
            ltypes = [str(x) for x in layer_types]
        elif isinstance(getattr(template_cache, "layer_types", None), (list, tuple)):
            ltypes = [str(x) for x in template_cache.layer_types]
        elif model is not None:
            tm = find_text_model(model)
            ltypes = [str(x) for x in getattr(tm.config, "layer_types", ["full_attention"] * n_layers)]
        else:
            ltypes = []
            for i in range(n_layers):
                has_lin = (
                    _extract_cache_linear_state(template_cache, i, "conv_states", "conv_state") is not None
                    or _extract_cache_linear_state(template_cache, i, "recurrent_states", "recurrent_state") is not None
                )
                ltypes.append("linear_attention" if has_lin else "full_attention")

        resolved_mode = mode
        if resolved_mode is None:
            cand = getattr(template_cache, "mode", None)
            resolved_mode = str(cand) if cand in _STATIC_VALID_MODES else "native"

        # Infer batch_size and device from first populated KV or linear state tensor
        inferred_b = 1
        inferred_dev: torch.device | None = torch.device(device) if device is not None else None
        kv_infos: dict[int, tuple[int, int, int, torch.dtype, torch.dtype, torch.device]] = {}
        for i in range(n_layers):
            info = _extract_cache_kv_layer(template_cache, i)
            if info is not None:
                _kind, k_t, _v_t, _ks, _vs, k_dt, v_dt = info
                b, g, _t, d = int(k_t.shape[0]), int(k_t.shape[1]), int(k_t.shape[2]), int(k_t.shape[3])
                inferred_b = b
                dev_i = k_t.device if inferred_dev is None else inferred_dev
                if inferred_dev is None:
                    inferred_dev = dev_i
                kv_infos[i] = (b, g, d, k_dt, v_dt, dev_i)

        if inferred_dev is None:
            for i in range(n_layers):
                for ap, asg in (("conv_states", "conv_state"), ("recurrent_states", "recurrent_state")):
                    st = _extract_cache_linear_state(template_cache, i, ap, asg)
                    if isinstance(st, torch.Tensor):
                        inferred_dev = st.device
                        if st.ndim >= 1:
                            inferred_b = int(st.shape[0])
                        break
                if inferred_dev is not None:
                    break
        if inferred_dev is None:
            inferred_dev = torch.device("cpu")

        cache = cls(
            num_layers=n_layers,
            layer_types=ltypes,
            max_cache_len=int(max_cache_len),
            batch_size=inferred_b,
            mode=resolved_mode,
            device=inferred_dev,
            unpadded_decode=unpadded_decode,
            fused_fp8_return=fused_fp8_return,
        )

        tpl_last_lin = getattr(template_cache, "last_linear_layer", None)
        if isinstance(tpl_last_lin, int) and 0 <= tpl_last_lin < n_layers:
            cache.last_linear_layer = tpl_last_lin

        for i, (b, g, d, k_dt, v_dt, dev_i) in kv_infos.items():
            cache._alloc_kv_layer(
                i,
                batch_size=b,
                num_kv_heads=g,
                head_dim=d,
                k_dtype=k_dt,
                v_dtype=v_dt,
                device=dev_i,
            )

        for i in range(n_layers):
            cs = _extract_cache_linear_state(template_cache, i, "conv_states", "conv_state")
            if cs is not None:
                cache.conv_states.set_raw(i, _clone_state_value(cs, device=inferred_dev, zero=True))
            rs = _extract_cache_linear_state(template_cache, i, "recurrent_states", "recurrent_state")
            if rs is not None:
                cache.recurrent_states.set_raw(i, _clone_state_value(rs, device=inferred_dev, zero=True))

        if model is not None:
            cache._ensure_lsa_slots(model)

        return cache

    def _ensure_lsa_slots(self, model: nn.Module | None) -> None:
        if model is None:
            return
        buf_cls = _resolve_static_lsa_buffer_cls()
        if buf_cls is None:
            return
        for cidx, ix in _discover_sparse_lsa_indexers(model):
            if not (0 <= cidx < self.num_layers):
                continue
            has_kv = (self.k_fp8[cidx] is not None) if self.mode == "fp8" else (self.key_cache[cidx] is not None)
            if not has_kv:
                continue
            self._lsa_indexers[cidx] = ix
            if cidx not in self._lsa_slots:
                if hasattr(buf_cls, "from_indexer") and callable(buf_cls.from_indexer):
                    self._lsa_slots[cidx] = buf_cls.from_indexer(
                        ix, self.batch_size, self.max_cache_len, device=self.device
                    )
                else:
                    self._lsa_slots[cidx] = buf_cls(
                        ix, self.batch_size, self.max_cache_len, device=self.device
                    )

    @property
    def is_compileable(self) -> bool:
        return True

    def get_max_cache_shape(self, layer_idx: int | None = None) -> int:
        del layer_idx
        return int(self.max_cache_len)

    def get_mask_sizes(
        self,
        cache_position: torch.Tensor | int,
        layer_idx: int = 0,
        **extra_kwargs: Any,
    ) -> tuple[int, int]:
        del cache_position, layer_idx, extra_kwargs
        return int(self.max_cache_len), 0

    def get_seq_length(self, layer_idx: int | None = None, **extra_kwargs: Any) -> int:
        del layer_idx, extra_kwargs
        return int(self._seq_len_py)

    def _kv_seq_len(self, layer_idx: int) -> int:
        if not (0 <= layer_idx < self.num_layers):
            return 0
        allocated = (
            (self.k_fp8[layer_idx] is not None) if self.mode == "fp8" else (self.key_cache[layer_idx] is not None)
        )
        return int(self._seq_len_py) if allocated else 0

    def get_static_kv_buffers(
        self,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Return `(k_buf, v_buf, k_scale, v_scale, valid_len_tensor)` for `lsa_attention()` fast path."""
        idx = int(layer_idx)
        if self.mode == "fp8":
            kb = self.k_fp8[idx]
            vb = self.v_fp8[idx]
            ks = self.k_scale[idx]
            vs = self.v_scale[idx]
            require(
                kb is not None and vb is not None and ks is not None and vs is not None,
                f"empty static FP8 KV buffer at layer {idx}",
            )
            assert kb is not None and vb is not None and ks is not None and vs is not None
            return kb, vb, ks, vs, self.valid_len
        kb = self.key_cache[idx]
        vb = self.value_cache[idx]
        require(kb is not None and vb is not None, f"empty static KV buffer at layer {idx}")
        assert kb is not None and vb is not None
        return kb, vb, None, None, self.valid_len

    def get_static_lsa_slot(self, layer_idx: int) -> Any | None:
        return self._lsa_slots.get(int(layer_idx))

    def _get_static_kv_layer_tensor(self, layer_idx: int, *, is_key: bool) -> torch.Tensor | None:
        idx = int(layer_idx)
        if self.mode == "fp8":
            buf = self.k_fp8[idx] if is_key else self.v_fp8[idx]
            sc = self.k_scale[idx] if is_key else self.v_scale[idx]
            if buf is None or sc is None:
                return None
            dt = self._k_dtypes[idx] if is_key else self._v_dtypes[idx]
            return _FP8Slot._dequant_pair(buf, sc, dt)
        return self.key_cache[idx] if is_key else self.value_cache[idx]

    def _set_static_kv_layer_tensor(self, layer_idx: int, val: torch.Tensor, *, is_key: bool) -> None:
        idx = int(layer_idx)
        t_in = int(val.shape[-2])
        require(t_in <= self.max_cache_len, f"static KV write len {t_in} > max_cache_len {self.max_cache_len}")
        if is_key:
            self._k_dtypes[idx] = val.dtype
        else:
            self._v_dtypes[idx] = val.dtype
        if self.mode == "fp8":
            if self.k_fp8[idx] is None:
                self._alloc_kv_layer(
                    idx,
                    batch_size=int(val.shape[0]),
                    num_kv_heads=int(val.shape[1]),
                    head_dim=int(val.shape[3]),
                    k_dtype=val.dtype,
                    v_dtype=val.dtype,
                    device=val.device,
                )
            q_t, sc = _quantize_fp8_tensor(val, _FP8_DTYPE)
            buf = self.k_fp8[idx] if is_key else self.v_fp8[idx]
            s_buf = self.k_scale[idx] if is_key else self.v_scale[idx]
            assert buf is not None and s_buf is not None
            buf[:, :, :t_in, :].copy_(q_t)
            s_buf[:, :, :t_in, :].copy_(sc.to(s_buf.dtype))
        else:
            if self.key_cache[idx] is None:
                self._alloc_kv_layer(
                    idx,
                    batch_size=int(val.shape[0]),
                    num_kv_heads=int(val.shape[1]),
                    head_dim=int(val.shape[3]),
                    k_dtype=val.dtype,
                    v_dtype=val.dtype,
                    device=val.device,
                )
            buf = self.key_cache[idx] if is_key else self.value_cache[idx]
            assert buf is not None
            buf[:, :, :t_in, :].copy_(val.to(buf.dtype))

    def _return_static_kv(
        self,
        layer_idx: int,
        out_dt: torch.dtype,
        v_dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = int(layer_idx)
        if self.mode == "fp8":
            kb = self.k_fp8[idx]
            vb = self.v_fp8[idx]
            ks = self.k_scale[idx]
            vs = self.v_scale[idx]
            require(
                kb is not None and vb is not None and ks is not None and vs is not None,
                f"empty static FP8 KV buffer at layer {idx}",
            )
            assert kb is not None and vb is not None and ks is not None and vs is not None
            if self.fused_fp8_return:
                return kb, vb
            return _FP8Slot._dequant_pair(kb, ks, out_dt), _FP8Slot._dequant_pair(vb, vs, v_dt)
        kb = self.key_cache[idx]
        vb = self.value_cache[idx]
        require(kb is not None and vb is not None, f"empty static KV buffer at layer {idx}")
        assert kb is not None and vb is not None
        return (kb if kb.dtype == out_dt else kb.to(out_dt)), (vb if vb.dtype == v_dt else vb.to(v_dt))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """In-place static KV write (`T_new==1` graph-safe, `T_new==0` zero-write SharedKV read, `T_new>1` slice)."""
        eff_kw = (
            cache_kwargs
            if cache_kwargs is not None
            else (extra_kwargs.get("kwargs") if isinstance(extra_kwargs.get("kwargs"), dict) else None)
        )
        direct_cpos = extra_kwargs.get("cache_position")
        idx = int(layer_idx)
        out_dt = key_states.dtype
        v_dt = value_states.dtype
        self._k_dtypes[idx] = out_dt
        self._v_dtypes[idx] = v_dt
        t_new = int(key_states.shape[-2])

        if t_new == 0:
            return self._return_static_kv(idx, out_dt, v_dt)

        has_buf = (self.k_fp8[idx] is not None) if self.mode == "fp8" else (self.key_cache[idx] is not None)
        if not has_buf:
            self._alloc_kv_layer(
                idx,
                batch_size=int(key_states.shape[0]),
                num_kv_heads=int(key_states.shape[1]),
                head_dim=int(key_states.shape[3]),
                k_dtype=out_dt,
                v_dtype=v_dt,
                device=key_states.device,
            )

        if self.mode == "fp8":
            k_buf = self.k_fp8[idx]
            v_buf = self.v_fp8[idx]
            k_sc = self.k_scale[idx]
            v_sc = self.v_scale[idx]
            assert k_buf is not None and v_buf is not None and k_sc is not None and v_sc is not None
        else:
            k_buf = self.key_cache[idx]
            v_buf = self.value_cache[idx]
            k_sc = None
            v_sc = None
            assert k_buf is not None and v_buf is not None

        if t_new == 1:
            if self._prefer_own_cache_position:
                pos = self.cache_position
            else:
                kw_pos = (eff_kw or {}).get("cache_position", direct_cpos)
                pos = self.cache_position if kw_pos is None else kw_pos
            write_fn = _resolve_static_kv_write_fn()
            write_fn(key_states, value_states, k_buf, v_buf, pos, k_scale=k_sc, v_scale=v_sc)
            return self._return_static_kv(idx, out_dt, v_dt)

        # t_new > 1: direct non-graph slice write (e.g. prefill / unit test)
        kw_pos = (eff_kw or {}).get("cache_position", direct_cpos)
        if isinstance(kw_pos, torch.Tensor) and kw_pos.numel() == t_new:
            pos_idx = kw_pos.reshape(-1).to(device=k_buf.device, dtype=torch.long)
            if self.mode == "fp8":
                assert k_sc is not None and v_sc is not None
                kq, ks = _quantize_fp8_tensor(key_states, k_buf.dtype)
                vq, vs = _quantize_fp8_tensor(value_states, v_buf.dtype)
                _index_copy_kv_inplace(k_buf, pos_idx, kq)
                _index_copy_kv_inplace(v_buf, pos_idx, vq)
                k_sc.index_copy_(2, pos_idx, ks.to(k_sc.dtype))
                v_sc.index_copy_(2, pos_idx, vs.to(v_sc.dtype))
            else:
                _index_copy_kv_inplace(k_buf, pos_idx, key_states.to(k_buf.dtype))
                _index_copy_kv_inplace(v_buf, pos_idx, value_states.to(v_buf.dtype))
        else:
            start = (
                int(kw_pos.reshape(-1)[0].item())
                if (isinstance(kw_pos, torch.Tensor) and kw_pos.numel() > 0)
                else int(self._seq_len_py)
            )
            end = start + t_new
            require(
                end <= self.max_cache_len,
                f"static KV slice [{start}:{end}] exceeds max_cache_len={self.max_cache_len}",
            )
            if self.mode == "fp8":
                assert k_sc is not None and v_sc is not None
                kq, ks = _quantize_fp8_tensor(key_states, k_buf.dtype)
                vq, vs = _quantize_fp8_tensor(value_states, v_buf.dtype)
                k_buf[:, :, start:end, :].copy_(kq)
                v_buf[:, :, start:end, :].copy_(vq)
                k_sc[:, :, start:end, :].copy_(ks.to(k_sc.dtype))
                v_sc[:, :, start:end, :].copy_(vs.to(v_sc.dtype))
            else:
                k_buf[:, :, start:end, :].copy_(key_states.to(k_buf.dtype))
                v_buf[:, :, start:end, :].copy_(value_states.to(v_buf.dtype))
        return self._return_static_kv(idx, out_dt, v_dt)

    def gather_kv(
        self,
        layer_idx: int,
        token_indices: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = int(layer_idx)
        k_dt = dtype if dtype is not None else self._k_dtypes[idx]
        v_dt = dtype if dtype is not None else self._v_dtypes[idx]
        k_buf, v_buf, k_sc, v_sc, _ = self.get_static_kv_buffers(idx)
        t_idx = token_indices.to(device=k_buf.device, dtype=torch.long)
        if self.mode == "fp8" and k_sc is not None and v_sc is not None:
            kq = _index_select_kv(k_buf, t_idx)
            ks = k_sc.index_select(2, t_idx)
            vq = _index_select_kv(v_buf, t_idx)
            vs = v_sc.index_select(2, t_idx)
            return _FP8Slot._dequant_pair(kq, ks, k_dt), _FP8Slot._dequant_pair(vq, vs, v_dt)
        return _index_select_kv(k_buf, t_idx).to(k_dt), _index_select_kv(v_buf, t_idx).to(v_dt)

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Non-overlapping in-place short-conv rolling state update preserving fixed GPU addresses."""
        del kwargs
        require(int(state_idx) == 0, f"StaticQuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        prev = self.conv_states[idx]
        if prev is None:
            full_conv = conv_states
            if conv_kernel_size is not None and full_conv.shape[-1] < int(conv_kernel_size):
                full_conv = F.pad(full_conv, (int(conv_kernel_size) - full_conv.shape[-1], 0), value=0)
            keep_w = int(conv_kernel_size) if conv_kernel_size is not None else full_conv.shape[-1]
            self.conv_states.set_raw(idx, full_conv[..., -keep_w:].contiguous())
            return full_conv
        # `torch.cat` creates a distinct buffer so copying `full_conv[..., -keep_w:]` into `prev` NEVER overlaps.
        full_conv = torch.cat([prev, conv_states], dim=-1)
        keep_w = int(conv_kernel_size) if conv_kernel_size is not None else prev.shape[-1]
        tail = full_conv[..., -keep_w:]
        if prev.shape == tail.shape and prev.dtype == tail.dtype and prev.device == tail.device:
            prev.copy_(tail)
        else:
            self.conv_states.set_raw(idx, tail.contiguous())
        return full_conv

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> Any:
        del kwargs
        require(int(state_idx) == 0, f"StaticQuantizedHybridCache only supports state_idx=0, got {state_idx}")
        idx = int(layer_idx)
        self.recurrent_states[idx] = recurrent_states
        return self.recurrent_states[idx]

    @torch.no_grad()
    def load_from_cache(
        self,
        src_cache: Any,
        seq_len: int,
        model: nn.Module | None = None,
    ) -> None:
        """Copy prefill KV (`0..seq_len-1`) and linear states from `src_cache` IN-PLACE into fixed buffers."""
        n_copy = int(seq_len)
        require(
            0 <= n_copy <= self.max_cache_len,
            f"seq_len={n_copy} out of range for max_cache_len={self.max_cache_len}",
        )
        for i in range(self.num_layers):
            info = _extract_cache_kv_layer(src_cache, i)
            if info is not None and n_copy > 0:
                kind, k_src, v_src, ks_src, vs_src, k_dt, v_dt = info
                self._k_dtypes[i] = k_dt
                self._v_dtypes[i] = v_dt
                has_buf = (self.k_fp8[i] is not None) if self.mode == "fp8" else (self.key_cache[i] is not None)
                if not has_buf:
                    self._alloc_kv_layer(
                        i,
                        batch_size=int(k_src.shape[0]),
                        num_kv_heads=int(k_src.shape[1]),
                        head_dim=int(k_src.shape[3]),
                        k_dtype=k_dt,
                        v_dtype=v_dt,
                        device=self.device,
                    )
                k_sl = k_src[:, :, :n_copy, :]
                v_sl = v_src[:, :, :n_copy, :]
                if self.mode == "fp8":
                    kb = self.k_fp8[i]
                    vb = self.v_fp8[i]
                    ks = self.k_scale[i]
                    vs = self.v_scale[i]
                    assert kb is not None and vb is not None and ks is not None and vs is not None
                    if kind in ("fp8_slot", "fp8_static") and ks_src is not None and vs_src is not None:
                        # Direct FP8 slot copy: zero dequant/requant round-trip!
                        kb[:, :, :n_copy, :].copy_(k_sl.to(device=kb.device, dtype=kb.dtype))
                        vb[:, :, :n_copy, :].copy_(v_sl.to(device=vb.device, dtype=vb.dtype))
                        ks[:, :, :n_copy, :].copy_(ks_src[:, :, :n_copy, :].to(device=ks.device, dtype=ks.dtype))
                        vs[:, :, :n_copy, :].copy_(vs_src[:, :, :n_copy, :].to(device=vs.device, dtype=vs.dtype))
                    else:
                        kq, ksc = _quantize_fp8_tensor(k_sl.to(device=kb.device), kb.dtype)
                        vq, vsc = _quantize_fp8_tensor(v_sl.to(device=vb.device), vb.dtype)
                        kb[:, :, :n_copy, :].copy_(kq)
                        vb[:, :, :n_copy, :].copy_(vq)
                        ks[:, :, :n_copy, :].copy_(ksc.to(ks.dtype))
                        vs[:, :, :n_copy, :].copy_(vsc.to(vs.dtype))
                else:
                    kb = self.key_cache[i]
                    vb = self.value_cache[i]
                    assert kb is not None and vb is not None
                    if kind in ("fp8_slot", "fp8_static") and ks_src is not None and vs_src is not None:
                        k_dq = _FP8Slot._dequant_pair(
                            k_sl.to(device=kb.device), ks_src[:, :, :n_copy, :].to(device=kb.device), kb.dtype
                        )
                        v_dq = _FP8Slot._dequant_pair(
                            v_sl.to(device=vb.device), vs_src[:, :, :n_copy, :].to(device=vb.device), vb.dtype
                        )
                        kb[:, :, :n_copy, :].copy_(k_dq)
                        vb[:, :, :n_copy, :].copy_(v_dq)
                    else:
                        kb[:, :, :n_copy, :].copy_(k_sl.to(device=kb.device, dtype=kb.dtype))
                        vb[:, :, :n_copy, :].copy_(v_sl.to(device=vb.device, dtype=vb.dtype))

            cs = _extract_cache_linear_state(src_cache, i, "conv_states", "conv_state")
            if cs is not None:
                existing_cs = self.conv_states[i]
                if existing_cs is not None:
                    if isinstance(cs, torch.Tensor) and isinstance(existing_cs, torch.Tensor):
                        self.conv_states[i] = cs.to(device=existing_cs.device, dtype=existing_cs.dtype)
                    else:
                        self.conv_states[i] = cs.to(device=self.device) if isinstance(cs, torch.Tensor) else cs
                else:
                    self.conv_states.set_raw(i, _clone_state_value(cs, device=self.device, zero=False))

            rs = _extract_cache_linear_state(src_cache, i, "recurrent_states", "recurrent_state")
            if rs is not None:
                existing_rs = self.recurrent_states[i]
                if existing_rs is not None:
                    if isinstance(rs, torch.Tensor) and isinstance(existing_rs, torch.Tensor):
                        self.recurrent_states[i] = rs.to(device=existing_rs.device, dtype=existing_rs.dtype)
                    elif isinstance(rs, torch.Tensor):
                        self.recurrent_states[i] = rs.to(device=self.device)
                    else:
                        self.recurrent_states[i] = rs
                else:
                    self.recurrent_states.set_raw(i, _clone_state_value(rs, device=self.device, zero=False))

        self.cache_position.fill_(n_copy)
        self.valid_len.fill_(n_copy + 1)
        self._seq_len_py = n_copy

        if model is not None:
            self._ensure_lsa_slots(model)
        for cidx, lsa_buf in self._lsa_slots.items():
            lsa_buf.reset()
            ix = self._lsa_indexers.get(cidx)
            if ix is not None and n_copy > 0:
                k_buf, _v_buf, k_sc, _v_sc, _ = self.get_static_kv_buffers(cidx)
                lsa_buf.sync_from_static_kv(ix, k_buf, k_sc, n_copy, dequant_dtype=self._k_dtypes[cidx])

    def advance_step(self, delta: int = 1) -> None:
        """Advance GPU-resident position counters and Python mirror with ZERO host sync."""
        d = int(delta)
        self.cache_position.add_(d)
        self.valid_len.add_(d)
        self._seq_len_py += d

    def sync_lsa_if_block_boundary(self, model: nn.Module | None = None) -> None:
        """Incrementally sync newly completed D-LSA blocks ONLY when `self._seq_len_py % block_size == 0`."""
        if not self._lsa_slots:
            if model is not None:
                self._ensure_lsa_slots(model)
            if not self._lsa_slots:
                return
        seq_l = int(self._seq_len_py)
        if seq_l <= 0:
            return
        for cidx, lsa_buf in self._lsa_slots.items():
            ix = self._lsa_indexers.get(cidx)
            if ix is None:
                continue
            bs = int(getattr(getattr(ix, "cfg", None), "block_size", 0) or 0)
            if bs > 0 and (seq_l % bs) == 0:
                k_buf, _v_buf, k_sc, _v_sc, _ = self.get_static_kv_buffers(cidx)
                lsa_buf.sync_from_static_kv(ix, k_buf, k_sc, seq_l, dequant_dtype=self._k_dtypes[cidx])

    def zero_states_for_capture(self) -> None:
        """Zero pre-allocated buffers IN-PLACE and set dummy capture position `t=1, valid_len=2`."""
        for i in range(self.num_layers):
            if self.mode == "fp8":
                if self.k_fp8[i] is not None:
                    self.k_fp8[i].zero_()  # type: ignore[union-attr]
                if self.v_fp8[i] is not None:
                    self.v_fp8[i].zero_()  # type: ignore[union-attr]
                if self.k_scale[i] is not None:
                    self.k_scale[i].fill_(1.0)  # type: ignore[union-attr]
                if self.v_scale[i] is not None:
                    self.v_scale[i].fill_(1.0)  # type: ignore[union-attr]
            else:
                if self.key_cache[i] is not None:
                    self.key_cache[i].zero_()  # type: ignore[union-attr]
                if self.value_cache[i] is not None:
                    self.value_cache[i].zero_()  # type: ignore[union-attr]
            if self.conv_states[i] is not None:
                _zero_state_inplace(self.conv_states[i])
            if self.recurrent_states[i] is not None:
                _zero_state_inplace(self.recurrent_states[i])
        for lsa_buf in self._lsa_slots.values():
            lsa_buf.reset()
        self.cache_position.fill_(1)
        self.valid_len.fill_(2)
        self._seq_len_py = 1

    def reset(self) -> None:
        """Zero all pre-allocated buffers in-place (preserving GPU addresses) and reset counters to 0."""
        self.zero_states_for_capture()
        self.cache_position.zero_()
        self.valid_len.zero_()
        self._seq_len_py = 0

    def kv_bytes(self) -> int:
        seen: set[int] = set()
        if self.mode == "fp8":
            return _tensor_tree_bytes((*self.k_fp8, *self.v_fp8, *self.k_scale, *self.v_scale), seen)
        return _tensor_tree_bytes((*self.key_cache, *self.value_cache), seen)

    def recurrent_bytes(self) -> int:
        seen: set[int] = set()
        return _tensor_tree_bytes((*self.conv_states, *self.recurrent_states), seen)


def choose_static_cache_bucket(needed_len: int, configured_max_len: int | None = None) -> int:
    """Choose static KV cache capacity: explicit `configured_max_len` if `>= needed_len`, else power-of-2 >= 1024."""
    need = max(1, int(needed_len))
    if configured_max_len is not None and int(configured_max_len) >= need:
        return int(configured_max_len)
    return max(1024, 1 << (need - 1).bit_length())


def _toy_experts_graph_safe_forward(
    self: nn.Module,
    x: torch.Tensor,
    top_idx: torch.Tensor,
    top_w: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync CUDA-Graph-safe equivalent of `ToyExperts.forward` (no `.nonzero()` host sync)."""
    n_tok, h = int(x.shape[0]), int(x.shape[1])
    k = int(top_idx.shape[1])
    flat_e = top_idx.reshape(-1)
    w_gu = self.gate_up_proj.index_select(0, flat_e)  # type: ignore[union-attr]
    w_dn = self.down_proj.index_select(0, flat_e)  # type: ignore[union-attr]
    x_rep = x.unsqueeze(1).expand(n_tok, k, h).reshape(n_tok * k, h, 1)
    gu = torch.bmm(w_gu, x_rep).squeeze(-1)
    gate, up = gu.chunk(2, dim=-1)
    act = (F.silu(gate) * up).unsqueeze(-1)
    y = torch.bmm(w_dn, act).squeeze(-1).view(n_tok, k, h)
    return (y * top_w.unsqueeze(-1).to(x.dtype)).sum(dim=1)


@contextlib.contextmanager
def _toy_static_decode_context(
    text_model: nn.Module | None,
    static_cache: StaticQuantizedHybridCache,
    static_position_ids: torch.Tensor | None = None,
    *,
    patch_experts: bool = False,
) -> Iterator[None]:
    """Scoped RoPE / static-KV attention / graph-safe `ToyExperts` bridge for `ToyTextModel`."""
    if text_model is None or type(text_model).__name__ != "ToyTextModel":
        yield
        return

    from ..model import toy as toy_mod

    rot_handle: Any = None
    if static_position_ids is not None:
        rotary = getattr(text_model, "rotary_emb", None)
        if rotary is not None:

            def _rotary_pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                if len(args) >= 2:
                    return (args[0], static_position_ids, *args[2:])
                return None

            rot_handle = rotary.register_forward_pre_hook(_rotary_pre)

    impl = str(getattr(getattr(text_model, "config", None), "_attn_implementation", "eager"))
    orig_attn = toy_mod.TOY_ATTENTION_FUNCTIONS.get(impl)
    patched_attn = False
    should_patch_attn = orig_attn is toy_mod.dense_causal_attention or (
        impl != "lsa" and orig_attn is not None
    )
    if should_patch_attn:
        decode_attn_fn = _resolve_static_kv_decode_attn_fn()

        def _static_toy_attn(
            module: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            scaling: float | None = None,
            dropout: float = 0.0,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, None]:
            del key, value, attention_mask, dropout, kwargs
            lidx = int(getattr(module, "layer_idx", 0))
            k_buf, v_buf, k_sc, v_sc, vlen = static_cache.get_static_kv_buffers(lidx)
            sc = query.shape[-1] ** -0.5 if scaling is None else float(scaling)
            out = decode_attn_fn(
                query,
                k_buf,
                v_buf,
                vlen,
                k_scale=k_sc,
                v_scale=v_sc,
                scaling=sc,
            )
            return out, None

        toy_mod.TOY_ATTENTION_FUNCTIONS[impl] = _static_toy_attn
        patched_attn = True

    patched_experts: list[tuple[nn.Module, bool, Any]] = []
    if patch_experts:
        seen_exp: set[int] = set()
        for mod in text_model.modules():
            if id(mod) in seen_exp:
                continue
            if type(mod).__name__ == "ToyExperts":
                seen_exp.add(id(mod))
                had_inst = "forward" in mod.__dict__
                orig_inst = mod.__dict__.get("forward")
                mod.forward = types.MethodType(_toy_experts_graph_safe_forward, mod)  # type: ignore[method-assign]
                patched_experts.append((mod, had_inst, orig_inst))

    try:
        yield
    finally:
        if rot_handle is not None:
            rot_handle.remove()
        if patched_attn and orig_attn is not None:
            toy_mod.TOY_ATTENTION_FUNCTIONS[impl] = orig_attn
        for mod, had_inst, orig_inst in reversed(patched_experts):
            if had_inst:
                mod.forward = orig_inst  # type: ignore[method-assign]
            else:
                mod.__dict__.pop("forward", None)


@dataclass
class _CapturedGraphSlot:
    key: tuple[int, int, int, str]
    graph: Any
    static_cache: StaticQuantizedHybridCache
    static_input_ids: torch.Tensor
    static_position_ids: torch.Tensor
    static_logits: torch.Tensor
    max_cache_len: int


class CUDAGraphDecodeRunner:
    """Reusable CUDA-Graph `T=1` decode runner keyed by `(depth, batch_size, max_cache_len, kv_mode)`."""

    def __init__(
        self,
        text_model: nn.Module | None = None,
        lm_head: nn.Module | None = None,
        *,
        step_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, StaticQuantizedHybridCache], torch.Tensor]
        | None = None,
        max_graphs: int = 8,
    ) -> None:
        require(
            step_fn is not None or (text_model is not None and lm_head is not None),
            "CUDAGraphDecodeRunner requires either (text_model, lm_head) or step_fn",
        )
        self.text_model = text_model
        self.lm_head = lm_head
        self.step_fn = step_fn
        self.max_graphs = max(1, int(max_graphs))
        self._slots: OrderedDict[tuple[int, int, int, str], _CapturedGraphSlot] = OrderedDict()
        self._failed_keys: set[tuple[int, int, int, str]] = set()
        self.capture_count: int = 0

        self._cache_kw = cache_kwarg_name(text_model) if text_model is not None else "past_key_values"
        self._accepts_position_ids = False
        self._accepts_cache_position = False
        self._accepts_attention_mask = False
        if text_model is not None:
            try:
                sig = inspect.signature(text_model.forward)
                explicit = {
                    n
                    for n, p in sig.parameters.items()
                    if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                }
                has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                self._accepts_position_ids = ("position_ids" in explicit) or has_varkw
                self._accepts_cache_position = ("cache_position" in explicit) or has_varkw
                self._accepts_attention_mask = ("attention_mask" in explicit) or has_varkw
            except (TypeError, ValueError, AttributeError):
                pass

    def clear(self) -> None:
        """Release all captured CUDA Graphs and cached failure records."""
        self._slots.clear()
        self._failed_keys.clear()

    def _default_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        static_cache: StaticQuantizedHybridCache,
    ) -> torch.Tensor:
        assert self.text_model is not None and self.lm_head is not None
        kw: dict[str, Any] = {
            self._cache_kw: static_cache,
            "use_cache": True,
        }
        if self._accepts_attention_mask:
            kw["attention_mask"] = None
        if self._accepts_position_ids:
            kw["position_ids"] = position_ids
        if self._accepts_cache_position:
            kw["cache_position"] = cache_position
        tm_out = self.text_model(input_ids=input_ids, **kw)
        return self.lm_head(tm_out.last_hidden_state[:, -1:, :])

    def _capture_slot(
        self,
        key: tuple[int, int, int, str],
        template_cache: Any,
        *,
        batch_size: int,
        max_cache_len: int,
        kv_mode: str,
        model: nn.Module | None = None,
    ) -> _CapturedGraphSlot | None:
        if not torch.cuda.is_available():
            return None
        dev: torch.device | None = None
        if self.text_model is not None:
            try:
                dev = next(self.text_model.parameters()).device
            except (StopIteration, AttributeError, TypeError):
                dev = None
        if dev is None and model is not None:
            try:
                dev = next(model.parameters()).device
            except (StopIteration, AttributeError, TypeError):
                dev = None
        if dev is None or dev.type != "cuda":
            return None

        fused_fp8 = _model_supports_fused_fp8_static_kv(
            model if model is not None else self.text_model,
            max_cache_len=max_cache_len,
        )
        static_cache = StaticQuantizedHybridCache.from_template_cache(
            template_cache,
            max_cache_len=max_cache_len,
            mode=kv_mode,
            unpadded_decode=True,
            fused_fp8_return=fused_fp8,
            device=dev,
            model=model if model is not None else self.text_model,
        )
        static_input_ids = torch.zeros((batch_size, 1), dtype=torch.int64, device=dev)
        static_position_ids = torch.ones((batch_size, 1), dtype=torch.int64, device=dev)
        fn = self.step_fn if self.step_fn is not None else self._default_step

        tm_for_toy = self.text_model
        if tm_for_toy is None and model is not None:
            try:
                tm_for_toy = find_text_model(model)
            except Exception:
                tm_for_toy = None

        prev_prefer = static_cache._prefer_own_cache_position
        static_cache._prefer_own_cache_position = True
        capture_stream: torch.cuda.Stream | None = None
        try:
            with torch.no_grad(), _toy_static_decode_context(
                tm_for_toy,
                static_cache,
                static_position_ids,
                patch_experts=True,
            ):
                capture_stream = torch.cuda.Stream(device=dev)
                capture_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        static_cache.zero_states_for_capture()
                        static_input_ids.zero_()
                        static_position_ids.fill_(1)
                        _ = fn(static_input_ids, static_position_ids, static_cache.cache_position, static_cache)
                    capture_stream.synchronize()

                    static_cache.zero_states_for_capture()
                    static_input_ids.zero_()
                    static_position_ids.fill_(1)

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream):
                        static_logits = fn(
                            static_input_ids,
                            static_position_ids,
                            static_cache.cache_position,
                            static_cache,
                        )
        except Exception as exc:
            log.warning(
                "CUDAGraphDecodeRunner: capture failed for key=%s (%s: %s); falling back to eager decode\n%s",
                key,
                type(exc).__name__,
                exc,
                traceback.format_exc(),
            )
            self._failed_keys.add(key)
            return None
        finally:
            if capture_stream is not None:
                torch.cuda.current_stream(dev).wait_stream(capture_stream)
            static_cache._prefer_own_cache_position = prev_prefer

        self.capture_count += 1
        return _CapturedGraphSlot(
            key=key,
            graph=graph,
            static_cache=static_cache,
            static_input_ids=static_input_ids,
            static_position_ids=static_position_ids,
            static_logits=static_logits,
            max_cache_len=int(max_cache_len),
        )

    def prepare_prefill(
        self,
        prefill_cache: Any,
        prompt_len: int,
        *,
        depth: int,
        batch_size: int,
        max_cache_len: int,
        kv_mode: str,
        model: nn.Module | None = None,
    ) -> _CapturedGraphSlot | None:
        """Retrieve or capture the graph slot for `(depth, B, max_cache_len, kv_mode)` and load prefill state."""
        if not torch.cuda.is_available() or prefill_cache is None:
            return None
        if kv_mode not in _STATIC_VALID_MODES:
            return None
        key = (int(depth), int(batch_size), int(max_cache_len), str(kv_mode))
        if key in self._failed_keys:
            return None

        slot = self._slots.get(key)
        if slot is not None:
            self._slots.move_to_end(key)
        else:
            slot = self._capture_slot(
                key,
                prefill_cache,
                batch_size=int(batch_size),
                max_cache_len=int(max_cache_len),
                kv_mode=str(kv_mode),
                model=model,
            )
            if slot is None:
                return None
            while len(self._slots) >= self.max_graphs:
                self._slots.popitem(last=False)
            self._slots[key] = slot

        slot.static_cache.load_from_cache(prefill_cache, seq_len=int(prompt_len), model=model)
        return slot

    def replay_step(
        self,
        slot: _CapturedGraphSlot,
        token_ids_2d: torch.Tensor,
        position: int,
        *,
        model: nn.Module | None = None,
    ) -> torch.Tensor:
        """Copy next token & position, replay captured CUDA Graph, advance counters & sync LSA block boundary."""
        require(
            0 <= slot.static_cache._seq_len_py < slot.max_cache_len,
            f"StaticQuantizedHybridCache capacity exceeded: seq_len={slot.static_cache._seq_len_py} "
            f"not in [0, {slot.max_cache_len})",
        )
        tok = token_ids_2d.unsqueeze(-1) if token_ids_2d.ndim == 1 else token_ids_2d
        slot.static_input_ids.copy_(tok, non_blocking=tok.is_cuda)
        slot.static_position_ids.fill_(int(position))
        slot.graph.replay()
        slot.static_cache.advance_step(1)
        slot.static_cache.sync_lsa_if_block_boundary(model)
        return slot.static_logits


# ============================================================================ sampling helpers

def _sample_next_token(
    logits_last: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `[B, 1]` token IDs from `[B, 1, V]` or `[B, V]` logits."""
    scores = logits_last[:, -1, :].float() if logits_last.ndim == 3 else logits_last.float()
    if temperature <= 0.0:
        return scores.argmax(dim=-1, keepdim=True)

    scores = scores / float(temperature)
    vocab = scores.shape[-1]
    if top_k > 0 and top_k < vocab:
        kth = torch.topk(scores, int(top_k), dim=-1).values[..., -1, None]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs_sorted, dim=-1)
        drop_sorted = cumprobs - probs_sorted > float(top_p)
        drop_sorted[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(drop_sorted, float("-inf"))
        scores = torch.empty_like(scores).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


# ============================================================================ Inference Engine

class OptimizedLoopInferenceEngine:
    """Production on-weight inference engine for `Qwen3.6-35B-A6B-LoopHSSD` and `ToyForCausalLM`."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any = None,
        cfg: InferenceConfig | None = None,
        *,
        loop_controller: LoopController | None = None,
        lsa_manager: LSAManager | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else InferenceConfig()
        self.cfg.validate()

        self.outer_model = model
        if isinstance(model, Qwen36LoopHSSDForCausalLM):
            self.backbone = model.backbone
            self.loop_controller = loop_controller or model.loop_controller
            self.lsa_manager = lsa_manager or model.lsa_manager
        else:
            self.backbone = model
            self.loop_controller = loop_controller or self._detect_loop(model)
            self.lsa_manager = lsa_manager

        self.tokenizer = tokenizer
        self.text_model = find_text_model(self.backbone)
        self.text_config = self.text_model.config
        head = find_lm_head(self.backbone, getattr(self.text_config, "vocab_size", None))
        require(head is not None, "model has no lm_head module")
        assert head is not None
        self.lm_head = head

        phys_pairs, _, _ = physical_layers(self.backbone)
        self.num_physical_layers = len(phys_pairs)
        mtype = str(getattr(self.text_config, "model_type", "") or "")
        self._is_toy = mtype.startswith("toy") or type(self.backbone).__name__.startswith("Toy")

        self.backbone.eval()
        self.outer_model.eval()

        if self.cfg.active_passes is not None:
            self.set_active_passes(int(self.cfg.active_passes))

        self._compiled_lm_head: Any = None
        if self.cfg.compile_decode:
            self._ensure_compiled_decode()
        self._cuda_graph_runner: CUDAGraphDecodeRunner | None = None

    def _get_cuda_graph_runner(self) -> CUDAGraphDecodeRunner:
        if self._cuda_graph_runner is None:
            self._cuda_graph_runner = CUDAGraphDecodeRunner(self.text_model, self.lm_head)
        return self._cuda_graph_runner

    def clear_cuda_graphs(self) -> None:
        """Release any captured CUDA Graphs held by this inference engine."""
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.clear()

    @staticmethod
    def _detect_loop(backbone: nn.Module) -> LoopController | None:
        tm = find_text_model(backbone)
        layers = getattr(tm, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            ctl = getattr(layers[0], "_ctl", None)
            if isinstance(ctl, LoopController):
                return ctl
        return None

    # ------------------------------------------------------------------ constructors

    @classmethod
    def from_stack(
        cls,
        stack: Stack | LoadedModelPack,
        cfg: InferenceConfig | None = None,
    ) -> OptimizedLoopInferenceEngine:
        """Construct an `OptimizedLoopInferenceEngine` directly from an in-memory `Stack`."""
        hf_mod = getattr(stack, "hf_model", None)
        model = hf_mod if isinstance(hf_mod, nn.Module) else stack.model
        return cls(
            model=model,
            tokenizer=stack.tokenizer,
            cfg=cfg,
            loop_controller=stack.loop,
            lsa_manager=stack.lsa,
        )

    @classmethod
    def from_pretrained(
        cls,
        pack_dir_or_repo: str | os.PathLike[str],
        cfg: InferenceConfig | None = None,
        *,
        token: str | None = None,
        device: str | torch.device | None = None,
        device_map: str | torch.device | None = None,
        dtype: str | torch.dtype | None = "auto",
        revision: str | None = None,
        local_files_only: bool = False,
        api: Any = None,
    ) -> OptimizedLoopInferenceEngine:
        """Load a Whole Model Pack from disk or Hugging Face Hub into an `OptimizedLoopInferenceEngine`."""
        from ..export_pack import load_whole_model_pack

        icfg = cfg if cfg is not None else InferenceConfig()
        pack = load_whole_model_pack(
            pack_dir_or_repo,
            device=device,
            device_map=device_map,
            dtype=dtype,
            active_passes=icfg.active_passes,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
            api=api,
        )
        return cls.from_stack(pack, cfg=icfg)

    # ------------------------------------------------------------------ dynamic depth control

    @property
    def device(self) -> torch.device:
        return self.text_model.embed_tokens.weight.device

    @property
    def active_passes(self) -> int:
        return 1 if self.loop_controller is None else int(self.loop_controller.active_passes)

    @property
    def max_passes(self) -> int:
        return 1 if self.loop_controller is None else int(self.loop_controller.spec.num_passes)

    @property
    def effective_layers(self) -> int:
        if self.loop_controller is None:
            return self.num_physical_layers
        core_len = int(self.loop_controller.spec.core_len)
        return self.num_physical_layers + (self.active_passes - 1) * core_len

    def set_active_passes(self, r: int) -> None:
        """Switch active core pass count (`r in {1, 2, 3}` -> `40L / 64L / 88L`) with zero weight reload."""
        if isinstance(self.outer_model, Qwen36LoopHSSDForCausalLM):
            self.outer_model.set_active_passes(int(r))
            return
        if self.loop_controller is None:
            require(int(r) == 1, f"model is not Loop-wrapped; cannot set active_passes={r}")
            return
        self.loop_controller.set_active_passes(int(r))

    def depth(self, r: int) -> _DepthContext:
        """Set active depth `r` immediately AND return a `with engine.depth(r):` context manager."""
        prev = self.active_passes
        self.set_active_passes(int(r))
        return _DepthContext(self, prev, int(r))

    # ------------------------------------------------------------------ cache & torch.compile helpers

    def create_cache(self, quant_mode: str | None = None) -> Any:
        """Allocate a fresh hybrid KV + recurrent state cache for prefill + decode."""
        mode = quant_mode or self.cfg.kv_cache_quant
        n_virt = int(getattr(self.text_model.config, "num_hidden_layers", self.num_physical_layers))
        ltypes = list(
            getattr(
                self.text_model.config,
                "layer_types",
                ["full_attention"] * n_virt,
            )
        )
        if mode in ("fp8", "hadamard_int4", "bf16", "fp16"):
            return QuantizedHybridCache(num_layers=n_virt, layer_types=ltypes, mode=mode)
        if self._is_toy:
            return ToyHybridCache(self.text_model.config)
        return None

    def _ensure_compiled_decode(self) -> None:
        if self._compiled_lm_head is not None:
            return
        if not hasattr(torch, "compile"):
            self._compiled_lm_head = self.lm_head
            return
        try:
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                torch._dynamo.config.allow_unspec_int_on_nn_module = True
                torch._dynamo.config.suppress_errors = True
            backend = self.cfg.compile_backend or ("inductor" if self.device.type == "cuda" else "aot_eager")

            def _step_head(h_last: torch.Tensor) -> torch.Tensor:
                return self.lm_head(h_last)

            self._compiled_lm_head = torch.compile(_step_head, backend=backend, mode=self.cfg.compile_mode)
        except Exception:
            self._compiled_lm_head = self.lm_head

    def _project_last_logits(self, h_last: torch.Tensor, *, is_decode: bool) -> torch.Tensor:
        if is_decode and self.cfg.compile_decode:
            self._ensure_compiled_decode()
            return self._compiled_lm_head(h_last)
        return self.lm_head(h_last)

    # ------------------------------------------------------------------ routing & memory telemetry

    def _model_param_bytes(self) -> int:
        seen: set[int] = set()
        tot = 0
        for p in self.backbone.parameters():
            if p.numel() == 0:
                continue
            ptr = int(p.untyped_storage().data_ptr())
            if ptr not in seen:
                seen.add(ptr)
                tot += int(p.numel() * p.element_size())
        return tot

    def _unique_experts_last_step(self) -> float:
        default_k = float(getattr(self.text_config, "num_experts_per_tok", 0) or 0)
        if self.loop_controller is None:
            return default_k
        routing = self.loop_controller.ctx.routing
        if not routing:
            return default_k
        r_max = self.active_passes
        by_phys: dict[int, list[torch.Tensor]] = {}
        for (phys, r), top_idx in routing.items():
            if 1 <= r <= r_max:
                by_phys.setdefault(phys, []).append(top_idx)
        if not by_phys:
            return default_k

        layer_means: list[torch.Tensor] = []
        for idx_list in by_phys.values():
            base_n = idx_list[0].shape[0]
            aligned = [t for t in idx_list if t.shape[0] == base_n]
            cat = torch.cat(aligned, dim=-1)  # [N_tok, R_act * top_k]
            sorted_cat, _ = torch.sort(cat, dim=-1)
            uniq_per_tok = 1 + (sorted_cat[:, 1:] != sorted_cat[:, :-1]).sum(dim=-1).float()
            layer_means.append(uniq_per_tok.mean())
        dev0 = layer_means[0].device
        aligned_means = [m if m.device == dev0 else m.to(dev0) for m in layer_means]
        return float(torch.stack(aligned_means).mean().item())

    # ------------------------------------------------------------------ chunked prefill & causal MoR decode

    def _run_text_model_step(
        self,
        step_ids: torch.Tensor,
        cache: Any,
        *,
        allow_mor_early_exit: bool = False,
    ) -> tuple[Any, Any, int]:
        """Run `text_model` on `step_ids` and return `(tm_out, updated_cache, executed_passes)`."""
        ctl = self.loop_controller
        orig_r = self.active_passes
        executed_r = orig_r
        handles: list[Any] = []

        if (
            allow_mor_early_exit
            and ctl is not None
            and orig_r > 1
            and step_ids.shape[0] == 1
            and step_ids.shape[1] == 1
        ):
            vlayers = getattr(self.text_model, "layers", None)
            if isinstance(vlayers, nn.ModuleList):
                if ctl.adapters.mor_router is not None and ctl.spec.mor:
                    # Causal MoR router decides token depth at pass-1 entry; clamp active_passes right after!
                    for vl in vlayers:
                        slot = getattr(vl, "slot", None)
                        if slot is not None and slot.r == 1 and slot.entry:

                            def _on_p1_entry(_m: nn.Module, _i: Any, _o: Any) -> None:
                                non_zero_r = 1
                                for r_chk in range(2, orig_r + 1):
                                    kp = ctl.ctx.keep.get(r_chk)
                                    if kp is not None and bool((kp > 0).any()):
                                        non_zero_r = r_chk
                                ctl.active_passes = non_zero_r

                            handles.append(vl.register_forward_hook(_on_p1_entry))
                            break
                else:
                    # Confidence-based causal early exit at each core pass exit (1 .. orig_r - 1)
                    thresh = float(self.cfg.mor_confidence_threshold)
                    norm_mod = getattr(self.text_model, "norm", None)
                    for vl in vlayers:
                        slot = getattr(vl, "slot", None)
                        if slot is not None and slot.exit and 1 <= slot.r < orig_r:

                            def _on_pass_exit(
                                _m: nn.Module,
                                _i: Any,
                                out_val: Any,
                                _r: int = int(slot.r),
                            ) -> None:
                                if _r > ctl.active_passes:
                                    return
                                h_cur = out_val[0] if isinstance(out_val, tuple) else out_val
                                h_norm = norm_mod(h_cur) if callable(norm_mod) else h_cur
                                max_p = F.softmax(self.lm_head(h_norm[:, -1:, :]).float(), dim=-1).amax()
                                if float(max_p.item()) >= thresh:
                                    ctl.active_passes = _r

                            handles.append(vl.register_forward_hook(_on_pass_exit))

        try:
            tm_out = self.text_model(
                input_ids=step_ids,
                **{cache_kwarg_name(self.text_model): cache, "use_cache": True},
            )
            executed_r = 1 if ctl is None else int(ctl.active_passes)
        finally:
            for h in handles:
                h.remove()
            if ctl is not None:
                ctl.active_passes = orig_r

        next_cache = extract_output_cache(tm_out)
        if next_cache is None:
            next_cache = cache
        return tm_out, next_cache, executed_r

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Any = None,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, Any, int]:
        """Stream `input_ids [B, T]` in `prefill_chunk_size` chunks; materialize logits ONLY on token `T-1`."""
        require(input_ids.ndim == 2 and input_ids.shape[1] >= 1, "input_ids must have shape [B, T >= 1]")
        ids = input_ids.to(self.device)
        seq_len = int(ids.shape[1])
        csize = max(1, int(chunk_size if chunk_size is not None else self.cfg.prefill_chunk_size))

        if cache is None:
            cache = self.create_cache()
        if self.lsa_manager is not None:
            self.lsa_manager.clear_cache()

        n_chunks = 0
        last_hidden_final: torch.Tensor | None = None
        for start in range(0, seq_len, csize):
            end = min(seq_len, start + csize)
            chunk = ids[:, start:end]
            tm_out, cache, _ = self._run_text_model_step(chunk, cache, allow_mor_early_exit=False)
            n_chunks += 1
            if end == seq_len:
                last_hidden_final = tm_out.last_hidden_state[:, -1:, :]
            del tm_out

        assert last_hidden_final is not None
        logits_last = self._project_last_logits(last_hidden_final, is_decode=False)
        return logits_last, cache, n_chunks

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor, *, depth: int | None = None) -> torch.Tensor:
        """Compute full-sequence logits `[B, T, V]` (convenience helper for eval/logit-equivalence checks)."""
        ids = input_ids.to(self.device)
        if depth is not None:
            prev = self.active_passes
            self.set_active_passes(int(depth))
            try:
                return self.outer_model(input_ids=ids, use_cache=False).logits
            finally:
                self.set_active_passes(prev)
        return self.outer_model(input_ids=ids, use_cache=False).logits

    # ------------------------------------------------------------------ tokenization helpers

    def _encode_prompt(self, prompt: str | Sequence[int] | torch.Tensor) -> torch.Tensor:
        if isinstance(prompt, torch.Tensor):
            ids = prompt.long()
            return ids.unsqueeze(0) if ids.ndim == 1 else ids
        if isinstance(prompt, str):
            require(self.tokenizer is not None, "string prompt passed to generate(), but engine has no tokenizer")
            raw = self.tokenizer.encode(prompt, add_special_tokens=False)
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            return torch.tensor([int(t) for t in raw], dtype=torch.long, device=self.device).unsqueeze(0)
        return torch.tensor([int(t) for t in prompt], dtype=torch.long, device=self.device).unsqueeze(0)

    def _resolve_stop_ids(self, stop_token_ids: Sequence[int] | None) -> set[int]:
        stops: set[int] = {int(t) for t in self.cfg.stop_token_ids}
        if stop_token_ids is not None:
            stops.update(int(t) for t in stop_token_ids)
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            if isinstance(tok_eos, (list, tuple, set)):
                stops.update(int(t) for t in tok_eos)
            else:
                stops.add(int(tok_eos))
        cfg_eos = getattr(self.text_config, "eos_token_id", None)
        if cfg_eos is not None and not stops:
            if isinstance(cfg_eos, (list, tuple, set)):
                stops.update(int(t) for t in cfg_eos)
            else:
                stops.add(int(cfg_eos))
        return stops

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ autoregressive generation

    @torch.no_grad()
    def generate(
        self,
        prompt: str | Sequence[int] | torch.Tensor,
        *,
        max_new_tokens: int | None = None,
        depth: int | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        stop_token_ids: Sequence[int] | None = None,
        prefill_chunk_size: int | None = None,
        seed: int | None = None,
        ignore_eos: bool = False,
        collect_expert_stats: bool | None = None,
    ) -> GenerationResult:
        """Run chunked prefill + optimized autoregressive decode with live telemetry."""
        prev_depth = self.active_passes
        if depth is not None:
            self.set_active_passes(int(depth))

        try:
            prompt_ids_2d = self._encode_prompt(prompt).to(self.device)
            require(prompt_ids_2d.shape[0] == 1, "OptimizedLoopInferenceEngine.generate expects batch_size == 1")
            prompt_len = int(prompt_ids_2d.shape[1])

            n_new = int(self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens)
            temp = float(self.cfg.temperature if temperature is None else temperature)
            tk = int(self.cfg.top_k if top_k is None else top_k)
            tp = float(self.cfg.top_p if top_p is None else top_p)
            stops = set() if ignore_eos else self._resolve_stop_ids(stop_token_ids)
            use_seed = self.cfg.seed if seed is None else seed

            gen_rng: torch.Generator | None = None
            if use_seed is not None and temp > 0.0:
                gen_rng = torch.Generator(device=self.device.type if self.device.type == "cuda" else "cpu")
                gen_rng.manual_seed(int(use_seed))

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            self._sync_device()
            t0 = time.perf_counter()
            logits_last, cache, n_chunks = self.prefill(
                prompt_ids_2d,
                chunk_size=prefill_chunk_size,
            )
            self._sync_device()
            t_prefill_end = time.perf_counter()
            prefill_ms = (t_prefill_end - t0) * 1000.0

            track_experts = bool(
                self.cfg.collect_expert_stats if collect_expert_stats is None else collect_expert_stats
            )
            expert_counts: list[float] = [self._unique_experts_last_step()] if track_experts else []
            pass_counts: list[int] = []
            generated: list[int] = []
            finish_reason = "length"
            hit_stop_id: int | None = None
            cg_slot: _CapturedGraphSlot | None = None

            if n_new > 0:
                nxt_tok = _sample_next_token(
                    logits_last,
                    temperature=temp,
                    top_k=tk,
                    top_p=tp,
                    generator=gen_rng,
                )
                tok_val = int(nxt_tok.item())
                generated.append(tok_val)
                pass_counts.append(self.active_passes)
                if tok_val in stops:
                    finish_reason = "stop"
                    hit_stop_id = tok_val

                if (
                    len(generated) < n_new
                    and finish_reason != "stop"
                    and bool(self.cfg.use_cuda_graphs)
                    and self.device.type == "cuda"
                    and not bool(self.cfg.mor_early_exit)
                    and not track_experts
                    and self.cfg.kv_cache_quant != "hadamard_int4"
                    and n_new > 1
                    and cache is not None
                    and getattr(cache, "_pending_replay", None) is None
                ):
                    needed_len = prompt_len + n_new
                    bucket_len = choose_static_cache_bucket(needed_len, self.cfg.static_cache_max_len)
                    runner = self._get_cuda_graph_runner()
                    cg_slot = runner.prepare_prefill(
                        cache,
                        prompt_len,
                        depth=self.active_passes,
                        batch_size=1,
                        max_cache_len=bucket_len,
                        kv_mode=self.cfg.kv_cache_quant,
                        model=self.backbone,
                    )
                    if cg_slot is not None:
                        cache = cg_slot.static_cache

                decode_step_idx = 0
                while len(generated) < n_new and finish_reason != "stop":
                    if cg_slot is not None:
                        pos = prompt_len + decode_step_idx
                        logits_last = self._get_cuda_graph_runner().replay_step(
                            cg_slot,
                            nxt_tok.to(self.device),
                            pos,
                            model=self.backbone,
                        )
                        exec_r = self.active_passes
                    else:
                        tm_out, cache, exec_r = self._run_text_model_step(
                            nxt_tok.to(self.device),
                            cache,
                            allow_mor_early_exit=bool(self.cfg.mor_early_exit),
                        )
                        h_last = tm_out.last_hidden_state[:, -1:, :]
                        logits_last = self._project_last_logits(h_last, is_decode=True)
                        del tm_out

                    decode_step_idx += 1
                    pass_counts.append(exec_r)
                    if track_experts:
                        expert_counts.append(self._unique_experts_last_step())

                    nxt_tok = _sample_next_token(
                        logits_last,
                        temperature=temp,
                        top_k=tk,
                        top_p=tp,
                        generator=gen_rng,
                    )
                    tok_val = int(nxt_tok.item())
                    generated.append(tok_val)
                    if tok_val in stops:
                        finish_reason = "stop"
                        hit_stop_id = tok_val

            self._sync_device()
            t_end = time.perf_counter()
            decode_ms = (t_end - t_prefill_end) * 1000.0
            total_ms = (t_end - t0) * 1000.0

            # Sample routing stats once outside the timed decode loop when per-token collection is off
            mean_unique_experts = (
                (sum(expert_counts) / len(expert_counts))
                if expert_counts
                else self._unique_experts_last_step()
            )

            kv_b, rec_b = _measure_any_cache_bytes(cache)
            mib = float(1024 * 1024)
            if self.device.type == "cuda":
                peak_mb = float(torch.cuda.max_memory_allocated(self.device)) / mib
            else:
                peak_mb = float(self._model_param_bytes() + kv_b + rec_b) / mib

            prefill_s = max(prefill_ms / 1000.0, 1e-9)
            decode_s = max(decode_ms / 1000.0, 1e-9)
            decode_steps = max(len(generated) - 1, 1) if len(generated) > 1 else len(generated)

            metrics = GenerationMetrics(
                prompt_tokens=prompt_len,
                generated_tokens=len(generated),
                prefill_ms=round(prefill_ms, 3),
                decode_ms=round(decode_ms, 3),
                total_ms=round(total_ms, 3),
                prefill_tok_s=round(prompt_len / prefill_s, 2),
                decode_tok_s=round(decode_steps / decode_s, 2) if generated else 0.0,
                peak_vram_mb=round(peak_mb, 3),
                kv_cache_mb=round(kv_b / mib, 4),
                recurrent_state_mb=round(rec_b / mib, 4),
                active_passes=self.active_passes,
                mean_active_passes=round(
                    sum(pass_counts) / len(pass_counts), 3
                ) if pass_counts else float(self.active_passes),
                effective_layers=self.effective_layers,
                unique_experts_per_tok=round(mean_unique_experts, 3),
                prefill_chunks=n_chunks,
                kv_cache_quant=self.cfg.kv_cache_quant,
                compiled_decode=bool(self.cfg.compile_decode),
                cuda_graph_decode=cg_slot is not None,
                static_cache_max_len=int(cg_slot.max_cache_len) if cg_slot is not None else 0,
            )

            text = ""
            if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
                decode_ids = generated[:-1] if (finish_reason == "stop" and generated) else generated
                tok_len = getattr(self.tokenizer, "vocab_size", None)
                if hasattr(self.tokenizer, "__len__"):
                    tok_len = max(int(tok_len or 0), len(self.tokenizer))
                if isinstance(tok_len, int) and tok_len > 0:
                    decode_ids = [tid for tid in decode_ids if 0 <= tid < tok_len]
                text = str(self.tokenizer.decode(decode_ids, skip_special_tokens=True))

            return GenerationResult(
                text=text,
                token_ids=generated,
                prompt_token_ids=[int(x) for x in prompt_ids_2d[0].tolist()],
                finish_reason=finish_reason,
                stop_token_id=hit_stop_id,
                logits_last=logits_last.detach().cpu(),
                metrics=metrics,
            )
        finally:
            if depth is not None:
                self.set_active_passes(prev_depth)

    # ------------------------------------------------------------------ structured depth benchmark

    @torch.no_grad()
    def benchmark(
        self,
        prompt_len: int = 512,
        gen_len: int = 64,
        depths: Sequence[int] = (1, 2, 3),
    ) -> dict[str, Any]:
        """Benchmark prefill & decode throughput, latency, KV VRAM, and expert diversity across `depths`."""
        require(int(prompt_len) >= 1 and int(gen_len) >= 1, "prompt_len and gen_len must be >= 1")
        vocab = int(getattr(self.text_config, "vocab_size", 256))
        rng = torch.Generator(device="cpu").manual_seed(2026)
        synth_prompt = torch.randint(4, max(8, min(vocab, 250)), (1, int(prompt_len)), generator=rng)

        # Short warmup on depth 1 to stabilize allocator / optional torch.compile cache
        orig_passes = self.active_passes
        try:
            self.set_active_passes(1)
            _ = self.generate(synth_prompt[:, : min(8, int(prompt_len))], max_new_tokens=2, ignore_eos=True)

            per_depth: dict[int, dict[str, Any]] = {}
            for r in depths:
                r_int = int(r)
                if r_int > self.max_passes:
                    continue
                res = self.generate(
                    synth_prompt,
                    max_new_tokens=int(gen_len),
                    depth=r_int,
                    temperature=0.0,
                    ignore_eos=True,
                    collect_expert_stats=self.cfg.collect_expert_stats,
                )
                per_depth[r_int] = res.metrics.to_dict()
        finally:
            self.set_active_passes(orig_passes)

        return {
            **per_depth,
            "depths": per_depth,
            "prompt_len": int(prompt_len),
            "gen_len": int(gen_len),
            "device": str(self.device),
            "kv_cache_quant": self.cfg.kv_cache_quant,
            "prefill_chunk_size": int(self.cfg.prefill_chunk_size),
            "compiled_decode": bool(self.cfg.compile_decode),
        }


__all__ = [
    "CUDAGraphDecodeRunner",
    "GenerationMetrics",
    "GenerationResult",
    "InferenceConfig",
    "OptimizedLoopInferenceEngine",
    "QuantizedHybridCache",
    "StaticQuantizedHybridCache",
    "choose_static_cache_bucket",
]
