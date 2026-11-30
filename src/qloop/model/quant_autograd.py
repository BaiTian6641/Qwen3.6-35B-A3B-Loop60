"""Blackwell FP8 (`float8_e4m3fn`) & NVFP4 (`compressed-tensors` E2M1) transient autograd bridge.

In `transformers>=5`, frozen quantized modules (`FineGrainedFP8` / `FP8Linear` / FP8
`Qwen3_5MoeExperts` and `compressed-tensors` `CompressedLinear` / NVFP4 experts) often dispatch to
inference-only kernels that do not propagate input gradients `dL/dx` (or `dL/d(top_k_weights)`)
during `loss.backward()`.

This module provides:
  * Exact, zero-persistent-VRAM transient dequantization helpers (`dequantize_fp8_tensor`,
    `dequantize_nvfp4_tensor`, `auto_dequant_expert_fn`) that never keep dequantized base weights
    resident in GPU memory.
  * `install_quantized_autograd_bridge(model)`: micro-probes each unique quantized module layout on
    2 synthetic tokens for both `(native_fwd_ok, native_grad_ok)` and wraps any module whose native
    forward or backward is unavailable or drops gradients:
      - When `not (torch.is_grad_enabled() and any_input_requires_grad)`: dispatches to the native
        Blackwell FP8/NVFP4 inference kernel if `native_fwd_ok` (dynamically catching runtime kernel
        `ImportError` / `ModuleNotFoundError` / `NotImplementedError` without crashing), and
        otherwise executes a zero-persistent-VRAM transient `bf16` fallback (`_fallback_linear_nograd`
        / `_fallback_moe_nograd`).
      - When `torch.is_grad_enabled()` and an input tensor requires grad: runs memory-zero custom
        `torch.autograd.Function` primitives that transiently dequantize in `forward` and
        re-dequantize in `backward` (and for fused-3D MoE experts, use a single-sync GPU `sort` +
        `bincount` + chunked-3D dequant dispatch touching ONLY active routed experts while computing
        both `dL/dh` and `dL/d(top_k_weights)`).
"""
from __future__ import annotations

import functools
import gc
import logging
import math
import os
import types
import weakref
from collections import Counter
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

log = logging.getLogger("qloop")

FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if hasattr(torch, name)
)

# IEEE / NVIDIA FP4 E2M1 magnitude table [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] + sign bit 0x08.
NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_E2M1_BOUNDARIES: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_BOUND_CACHE: dict[torch.device, torch.Tensor] = {}

_PACKED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

_LINEAR_FP8_SCALE_ATTRS: tuple[str, ...] = (
    "weight_scale_inv",
    "scale_inv",
    "weight_scale",
    "scale",
    "weight_scales",
)
_MOE_GU_FP8_SCALE_ATTRS: tuple[str, ...] = (
    "gate_up_proj_scale_inv",
    "gate_up_proj_weight_scale_inv",
    "gate_up_proj_scale",
    "gate_up_proj_scales",
    "gate_up_scale_inv",
    "gate_up_scale",
    "weight_scale_inv_up",
    "weight_scale_up",
    "scale_inv_up",
    "scale_up",
    "w13_weight_scale_inv",
    "w13_weight_scale",
)
_MOE_DN_FP8_SCALE_ATTRS: tuple[str, ...] = (
    "down_proj_scale_inv",
    "down_proj_weight_scale_inv",
    "down_proj_scale",
    "down_proj_scales",
    "down_scale_inv",
    "down_scale",
    "weight_scale_inv_down",
    "weight_scale_down",
    "scale_inv_down",
    "scale_down",
    "w2_weight_scale_inv",
    "w2_weight_scale",
)
_MOE_CHUNK_EXPERTS: int = 256
_MOE_ZERO_SYNC_REQUIRE_CUDA: bool = True
_MOE_RECOMP_WEIGHT_MIN_FREE_BYTES: int = 6 * (1024 ** 3)
_MOE_PADDED_BMM_MIN_EXPERTS: int = 4
_MOE_PADDED_BMM_MIN_FILL: float = 0.4
_MOE_PADDED_BMM_MAX_ROWS: int = 32768
_GROUPED_MM_CACHE: dict[tuple[Any, ...], bool] = {}
_GROUPED_MM_ZERO_LEN_CACHE: dict[tuple[Any, ...], bool] = {}
_GROUPED_MM_RUNTIME_WARNED: set[tuple[str, str]] = set()
_W2_TRITON_MOE_DECODE_MAX_TOKENS: int = 256
_W2_TRITON_W8A8_MIN_TOKENS: int = 512
_W2_NVFP4_AUTO_MAX_NTOK: int = 16384
_W2_TRITON_MOE_RUNTIME_WARNED: set[tuple[str, str]] = set()
_W2_CUDA_CC_CACHE: dict[tuple[Any, int], tuple[int, int]] = {}
_HAS_TL_INTERLEAVE: bool = bool(_HAS_TRITON and tl is not None and hasattr(tl, "interleave"))
_TRITON_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e5m2")
    if hasattr(torch, name)
)


def _get_e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _LUT_CACHE.get(device)
    if lut is None:
        with torch.inference_mode(False), torch.no_grad():
            lut = torch.tensor(NVFP4_E2M1_TABLE, dtype=torch.float32, device=device)
        _LUT_CACHE[device] = lut
    return lut


def _get_e2m1_boundaries(device: torch.device) -> torch.Tensor:
    bnd = _BOUND_CACHE.get(device)
    if bnd is None:
        with torch.inference_mode(False), torch.no_grad():
            bnd = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=device)
        _BOUND_CACHE[device] = bnd
    return bnd


def _infer_block_dim(dim_len: int, num_blocks: int, hint: int | None = None) -> int:
    if num_blocks <= 0:
        raise ValueError(f"scale block count must be > 0, got {num_blocks} for dim={dim_len}")
    if hint is not None and hint > 0 and math.ceil(dim_len / hint) == num_blocks:
        return int(hint)
    if num_blocks == 1:
        return dim_len
    if num_blocks == dim_len:
        return 1
    # Standard FineGrainedFP8 block size is 128 (handles non-divisible edge dimensions cleanly)
    if math.ceil(dim_len / 128) == num_blocks:
        return 128
    if dim_len % num_blocks == 0:
        return dim_len // num_blocks
    for cand in (256, 64, 32, 16, 8, 4, 2):
        if math.ceil(dim_len / cand) == num_blocks:
            return cand
    blk = math.ceil(dim_len / num_blocks)
    if math.ceil(dim_len / blk) != num_blocks:
        raise ValueError(f"cannot infer valid block size for dim={dim_len}, scale_blocks={num_blocks}")
    return blk


def _can_infer_block_dim(dim_len: int, num_blocks: int, hint: int | None = None) -> bool:
    try:
        blk = _infer_block_dim(dim_len, num_blocks, hint)
        return math.ceil(dim_len / blk) == num_blocks
    except ValueError:
        return False


def _extract_block_size(mod: nn.Module) -> tuple[int, int] | None:
    for attr in ("weight_block_size", "block_size"):
        val = getattr(mod, attr, None)
        if isinstance(val, (tuple, list)) and len(val) == 2:
            return int(val[0]), int(val[1])
    return None


def _first_tensor_attr(mod: nn.Module, names: tuple[str, ...]) -> tuple[str | None, torch.Tensor | None]:
    for name in names:
        val = getattr(mod, name, None)
        if isinstance(val, torch.Tensor):
            return name, val
    return None, None


def _first_global_scale_attr(
    mod: nn.Module,
    names: tuple[str, ...],
) -> tuple[str | None, torch.Tensor | float | None]:
    for name in names:
        val = getattr(mod, name, None)
        if isinstance(val, torch.Tensor):
            return name, val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return name, float(val)
    return None, None


def _iter_module_named_tensors(mod: nn.Module) -> list[tuple[str, torch.Tensor]]:
    out: list[tuple[str, torch.Tensor]] = []
    seen: set[str] = set()
    for name, param in mod._parameters.items():
        if isinstance(param, torch.Tensor):
            seen.add(name)
            out.append((name, param))
    for name, buf in mod._buffers.items():
        if isinstance(buf, torch.Tensor) and name not in seen:
            seen.add(name)
            out.append((name, buf))
    for name, val in vars(mod).items():
        if not name.startswith("_") and name not in seen and isinstance(val, torch.Tensor):
            seen.add(name)
            out.append((name, val))
    return out


def _module_storage_summary(mod: nn.Module) -> str:
    pnames = sorted(k for k, v in mod._parameters.items() if v is not None)
    bnames = sorted(k for k, v in mod._buffers.items() if v is not None)
    tnames = sorted(
        k
        for k, v in vars(mod).items()
        if not k.startswith("_") and isinstance(v, torch.Tensor)
    )
    return f"parameters={pnames}, buffers={bnames}, tensor_attrs={tnames}"


def _resolve_linear_fp8_scale(mod: nn.Module, weight: torch.Tensor) -> tuple[str | None, torch.Tensor | None]:
    name, s = _first_tensor_attr(mod, _LINEAR_FP8_SCALE_ATTRS)
    if s is not None:
        return name, s

    m, k = int(weight.shape[0]), int(weight.shape[1])
    bsize = _extract_block_size(mod)
    hint0 = bsize[0] if bsize is not None else None
    hint1 = bsize[1] if bsize is not None else None
    b0_def = hint0 if hint0 is not None else 128
    b1_def = hint1 if hint1 is not None else 128
    exp_s0, exp_s1 = math.ceil(m / b0_def), math.ceil(k / b1_def)
    bias_t = getattr(mod, "bias", None)

    best_score = 0
    best_pair: tuple[str | None, torch.Tensor | None] = (None, None)
    for cname, t in _iter_module_named_tensors(mod):
        if t is weight or t is bias_t:
            continue
        clow = cname.lower()
        if "bias" in clow or not t.is_floating_point() or t.dtype in FP8_DTYPES:
            continue
        has_scale = "scale" in clow
        score = 0
        if t.ndim == 2 and tuple(t.shape) == (exp_s0, exp_s1) and (has_scale or (exp_s0, exp_s1) != (m, k)):
            score = 4 if has_scale else 2
        elif has_scale and (
            t.ndim == 0
            or t.numel() == 1
            or (t.ndim == 1 and (int(t.shape[0]) in (m, k) or _can_infer_block_dim(m, int(t.shape[0]), hint0)))
            or (
                t.ndim == 2
                and (
                    (int(t.shape[0]) in (1, m) and int(t.shape[1]) in (1, k))
                    or (
                        _can_infer_block_dim(m, int(t.shape[0]), hint0)
                        and _can_infer_block_dim(k, int(t.shape[1]), hint1)
                    )
                )
            )
        ):
            score = 3
        if score > best_score:
            best_score = score
            best_pair = (cname, t)
    return best_pair


def _resolve_moe_fp8_scale(
    mod: nn.Module,
    weight_3d: torch.Tensor,
    role: str,
) -> tuple[str | None, torch.Tensor | None]:
    attrs = _MOE_GU_FP8_SCALE_ATTRS if role == "gu" else _MOE_DN_FP8_SCALE_ATTRS
    name, s = _first_tensor_attr(mod, attrs)
    if s is not None:
        return name, s

    e_cnt, m, k = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
    bsize = _extract_block_size(mod)
    hint0 = bsize[0] if bsize is not None else None
    hint1 = bsize[1] if bsize is not None else None
    b0_def = hint0 if hint0 is not None else 128
    b1_def = hint1 if hint1 is not None else 128
    exp_s0, exp_s1 = math.ceil(m / b0_def), math.ceil(k / b1_def)

    gu_t = getattr(mod, "gate_up_proj", None)
    dn_t = getattr(mod, "down_proj", None)
    pos_tokens = ("gate_up", "up", "w13", "gu") if role == "gu" else ("down", "dn", "w2")
    neg_tokens = ("down", "w2") if role == "gu" else ("gate_up", "up", "w13")

    best_score = 0
    best_pair: tuple[str | None, torch.Tensor | None] = (None, None)
    for cname, t in _iter_module_named_tensors(mod):
        if t is weight_3d or t is gu_t or t is dn_t:
            continue
        clow = cname.lower()
        if "bias" in clow or not t.is_floating_point() or t.dtype in FP8_DTYPES:
            continue
        if any(tok in clow for tok in neg_tokens):
            continue
        role_match = any(tok in clow for tok in pos_tokens)
        has_scale = "scale" in clow
        score = 0
        if (t.ndim == 3 and tuple(t.shape) == (e_cnt, exp_s0, exp_s1)) or (
            t.ndim == 2 and tuple(t.shape) == (e_cnt * exp_s0, exp_s1)
        ):
            score = 5 if role_match else (4 if has_scale else 2)
        elif has_scale or role_match:
            if t.ndim == 3 and int(t.shape[0]) in (1, e_cnt):
                s0, s1 = int(t.shape[1]), int(t.shape[2])
                if (s0 in (1, m) and s1 in (1, k)) or (
                    _can_infer_block_dim(m, s0, hint0) and _can_infer_block_dim(k, s1, hint1)
                ):
                    score = 3 if role_match else 1
            elif t.ndim == 2 and int(t.shape[0]) % e_cnt == 0:
                s0, s1 = int(t.shape[0]) // e_cnt, int(t.shape[1])
                if (s0 in (1, m) and s1 in (1, k)) or (
                    _can_infer_block_dim(m, s0, hint0) and _can_infer_block_dim(k, s1, hint1)
                ):
                    score = 3 if role_match else 1
            elif role_match and has_scale and (
                t.ndim == 0 or t.numel() == 1 or tuple(t.shape) in ((e_cnt,), (e_cnt, m), (e_cnt, k))
            ):
                score = 2
        if score > best_score:
            best_score = score
            best_pair = (cname, t)
    return best_pair


# ============================================================================ dequantization & quantization helpers


def _fp8_scale_fits_bf16(scale_inv: torch.Tensor | None) -> bool:
    """Return `True` if `scale_inv` can multiply directly in `bfloat16` without overflow/underflow."""
    if scale_inv is None or scale_inv.dtype == torch.bfloat16:
        return True
    if scale_inv.dtype not in (torch.float16, torch.float32):
        return False
    if scale_inv.device.type != "cpu" or scale_inv.numel() == 0:
        return True
    s_abs = scale_inv.detach().abs()
    s_max = float(s_abs.max().item())
    if s_max == 0.0:
        return True
    if not math.isfinite(s_max) or s_max >= 1e30:
        return False
    nz = s_abs > 0
    s_min = float(s_abs[nz].min().item()) if bool(nz.any().item()) else 1.0
    return s_min > 1e-30


def _resolve_triton_fp8_scale(
    weight_shape: tuple[int, ...],
    scale_inv: torch.Tensor | None,
    device: torch.device,
    block_size: tuple[int, int] | None,
) -> tuple[torch.Tensor, int, int, int, int, int, int] | None:
    """Resolve 2D/3D FP8 `scale_inv` to `(s_3d_contig, stride_se, stride_sm, s0, s1, bm, bn)` or `None`."""
    if scale_inv is None or scale_inv.device != device:
        return None
    if scale_inv.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return None

    s = scale_inv
    hint0 = block_size[0] if block_size is not None else None
    hint1 = block_size[1] if block_size is not None else None

    if len(weight_shape) == 2:
        e_cnt, m, k = 1, int(weight_shape[0]), int(weight_shape[1])
        if s.ndim == 0 or s.numel() == 1:
            s_3d = s.reshape(1, 1, 1)
            es, s0, s1, bm, bn = 1, 1, 1, max(m, 1), max(k, 1)
        elif s.ndim == 1:
            if int(s.shape[0]) == m:
                s_3d = s.reshape(1, m, 1)
                es, s0, s1, bm, bn = 1, m, 1, 1, max(k, 1)
            elif int(s.shape[0]) == k:
                s_3d = s.reshape(1, 1, k)
                es, s0, s1, bm, bn = 1, 1, k, max(m, 1), 1
            else:
                s0 = int(s.shape[0])
                b0 = _infer_block_dim(m, s0, hint0)
                if math.ceil(m / b0) != s0:
                    return None
                s_3d = s.reshape(1, s0, 1)
                es, s1, bm, bn = 1, 1, b0, max(k, 1)
        elif s.ndim == 2:
            s0, s1 = int(s.shape[0]), int(s.shape[1])
            if s0 in (1, m) and s1 in (1, k):
                bm = max(m, 1) if s0 == 1 else 1
                bn = max(k, 1) if s1 == 1 else 1
                s_3d = s.reshape(1, s0, s1)
                es = 1
            else:
                b0 = _infer_block_dim(m, s0, hint0)
                b1 = _infer_block_dim(k, s1, hint1)
                if math.ceil(m / b0) != s0 or math.ceil(k / b1) != s1:
                    return None
                s_3d = s.reshape(1, s0, s1)
                es, bm, bn = 1, b0, b1
        else:
            return None
    elif len(weight_shape) == 3:
        e_cnt, m, k = int(weight_shape[0]), int(weight_shape[1]), int(weight_shape[2])
        if (
            s.ndim == 2
            and e_cnt > 1
            and s.shape not in ((e_cnt, m), (e_cnt, k))
            and int(s.shape[0]) % e_cnt == 0
        ):
            sub_s0 = int(s.shape[0]) // e_cnt
            is_flat_3d = (
                (hint0 is not None and math.ceil(m / hint0) == sub_s0)
                or (math.ceil(m / 128) == sub_s0 and math.ceil(m / 128) != int(s.shape[0]))
                or (
                    not _can_infer_block_dim(m, int(s.shape[0]), hint0)
                    and _can_infer_block_dim(m, sub_s0, hint0)
                )
            )
            if is_flat_3d:
                s = s.reshape(e_cnt, sub_s0, int(s.shape[1]))

        if s.ndim == 0 or s.numel() == 1:
            s_3d = s.reshape(1, 1, 1)
            es, s0, s1, bm, bn = 1, 1, 1, max(m, 1), max(k, 1)
        elif s.ndim == 1 and int(s.shape[0]) == e_cnt:
            s_3d = s.reshape(e_cnt, 1, 1)
            es, s0, s1, bm, bn = e_cnt, 1, 1, max(m, 1), max(k, 1)
        elif s.ndim == 2:
            if s.shape == (e_cnt, m):
                s_3d = s.reshape(e_cnt, m, 1)
                es, s0, s1, bm, bn = e_cnt, m, 1, 1, max(k, 1)
            elif s.shape == (e_cnt, k):
                s_3d = s.reshape(e_cnt, 1, k)
                es, s0, s1, bm, bn = e_cnt, 1, k, max(m, 1), 1
            else:
                s0, s1 = int(s.shape[0]), int(s.shape[1])
                b0 = _infer_block_dim(m, s0, hint0)
                b1 = _infer_block_dim(k, s1, hint1)
                if math.ceil(m / b0) != s0 or math.ceil(k / b1) != s1:
                    return None
                s_3d = s.reshape(1, s0, s1)
                es, bm, bn = 1, b0, b1
        elif s.ndim == 3:
            es, s0, s1 = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
            if es not in (1, e_cnt):
                return None
            if s0 in (1, m) and s1 in (1, k):
                bm = max(m, 1) if s0 == 1 else 1
                bn = max(k, 1) if s1 == 1 else 1
                s_3d = s
            else:
                b0 = _infer_block_dim(m, s0, hint0)
                b1 = _infer_block_dim(k, s1, hint1)
                if math.ceil(m / b0) != s0 or math.ceil(k / b1) != s1:
                    return None
                s_3d = s
                bm, bn = b0, b1
        else:
            return None
    else:
        return None

    if bm <= 0 or bn <= 0 or s0 <= 0 or s1 <= 0:
        return None
    s_c = s_3d.contiguous()
    stride_se = 0 if es == 1 else (s0 * s1)
    stride_sm = s1
    return s_c, stride_se, stride_sm, s0, s1, bm, bn


def _maybe_triton_dequant_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor | None,
    dtype: torch.dtype,
    *,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor | None:
    """Single-kernel fused FP8 -> bf16/fp16/fp32 dequant on CUDA (3 B/elem vs 7 B/elem eager)."""
    if (
        not _HAS_TRITON
        or not weight.is_cuda
        or weight.ndim not in (2, 3)
        or weight.dtype not in _TRITON_FP8_DTYPES
        or dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not weight.is_contiguous()
        or scale_inv is None
    ):
        return None

    if weight.numel() == 0:
        return torch.empty(weight.shape, device=weight.device, dtype=dtype)

    if weight.ndim == 2:
        e_cnt, m, k = 1, int(weight.shape[0]), int(weight.shape[1])
    else:
        e_cnt, m, k = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    if e_cnt > 65535:
        return None

    resolved = _resolve_triton_fp8_scale(tuple(int(d) for d in weight.shape), scale_inv, weight.device, block_size)
    if resolved is None:
        return None
    s_c, stride_se, stride_sm, s0, s1, bm, bn = resolved

    block_n = 128 if k >= 128 else (64 if k >= 64 else 32)
    block_m = 32 if m >= 32 else 16
    m_uniform = (s0 == 1) or (bm % block_m == 0)
    n_uniform = (s1 == 1) or (bn % block_n == 0)
    if m_uniform and n_uniform:
        scale_mode = 0
    elif n_uniform:
        scale_mode = 1
    else:
        scale_mode = 2

    cast_scale_bf16 = bool(dtype == torch.bfloat16 and _fp8_scale_fits_bf16(scale_inv))
    out = torch.empty(weight.shape, device=weight.device, dtype=dtype)
    grid = (
        (m + block_m - 1) // block_m,
        (k + block_n - 1) // block_n,
        e_cnt,
    )
    _fp8_dequant_fused_kernel[grid](
        weight,
        s_c,
        out,
        m,
        k,
        m * k,
        k,
        stride_se,
        stride_sm,
        bm,
        bn,
        SCALE_MODE=scale_mode,
        S0_IS_ONE=(s0 == 1),
        S1_IS_ONE=(s1 == 1),
        CAST_SCALE_BF16=cast_scale_bf16,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def dequantize_fp8_tensor(
    weight: torch.Tensor,
    scale_inv: torch.Tensor | None,
    dtype: torch.dtype = torch.bfloat16,
    *,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Transiently dequantize a 2D `[out, in]` or 3D `[E, out, in]` FP8 tensor into `dtype`.

    Supports scalar, per-channel, and 2D block-scaled (`[ceil(out/B0), ceil(in/B1)]`, e.g.
    `[128, 128]` in `Qwen/Qwen3.6-35B-A3B-FP8`) `scale_inv` / `weight_scale` multipliers,
    slicing partial edge blocks cleanly when dimensions are not exact multiples of block size.

    On CUDA, dispatches to a single-pass fused Triton kernel (`3 B/elem` GDDR7 traffic vs
    `7 B/elem` eager). On CPU or exotic non-contiguous layouts, promotes directly to `bfloat16`
    when `dtype == torch.bfloat16` and `scale_inv` fits normal `bf16` range.
    """
    if weight.ndim not in (2, 3):
        raise ValueError(f"dequantize_fp8_tensor expects 2D or 3D weight, got shape {tuple(weight.shape)}")

    fused_out = _maybe_triton_dequant_fp8(weight, scale_inv, dtype, block_size=block_size)
    if fused_out is not None:
        return fused_out

    if dtype == torch.bfloat16 and weight.dtype in FP8_DTYPES and _fp8_scale_fits_bf16(scale_inv):
        work_dtype = torch.bfloat16
    elif dtype == torch.float64:
        work_dtype = torch.float64
    else:
        work_dtype = torch.float32

    w = weight.to(work_dtype)
    if scale_inv is None:
        return w if w.dtype == dtype else w.to(dtype=dtype)

    s = scale_inv.to(device=weight.device, dtype=work_dtype)
    hint0 = block_size[0] if block_size is not None else None
    hint1 = block_size[1] if block_size is not None else None

    if w.ndim == 2:
        m, k = w.shape
        if s.ndim == 0 or s.numel() == 1:
            res = w * s.reshape(())
        elif s.ndim == 1:
            if s.shape[0] == m:
                res = w * s[:, None]
            elif s.shape[0] == k:
                res = w * s[None, :]
            else:
                b0 = _infer_block_dim(m, int(s.shape[0]), hint0)
                res = w * s.repeat_interleave(b0, dim=0)[:m, None]
        elif s.ndim == 2:
            s0, s1 = int(s.shape[0]), int(s.shape[1])
            if s0 in (1, m) and s1 in (1, k):
                res = w * s
            else:
                b0 = _infer_block_dim(m, s0, hint0)
                b1 = _infer_block_dim(k, s1, hint1)
                if math.ceil(m / b0) != s0 or math.ceil(k / b1) != s1:
                    raise ValueError(
                        f"FP8 block scale shape {tuple(s.shape)} incompatible with weight {tuple(w.shape)} "
                        f"and block_size=({b0}, {b1})"
                    )
                if m == s0 * b0 and k == s1 * b1:
                    res = (w.reshape(s0, b0, s1, b1) * s.reshape(s0, 1, s1, 1)).reshape(m, k)
                else:
                    s_exp = s if b0 == 1 else s.repeat_interleave(b0, dim=0)[:m, :]
                    s_exp = s_exp if b1 == 1 else s_exp.repeat_interleave(b1, dim=1)[:, :k]
                    res = w * s_exp
        else:
            raise ValueError(f"unsupported scale_inv shape {tuple(s.shape)} for 2D weight {tuple(w.shape)}")
        return res if res.dtype == dtype else res.to(dtype=dtype)

    e_cnt, m, k = w.shape
    if (
        s.ndim == 2
        and e_cnt > 1
        and s.shape not in ((e_cnt, m), (e_cnt, k))
        and int(s.shape[0]) % e_cnt == 0
    ):
        sub_s0 = int(s.shape[0]) // e_cnt
        is_flat_3d = (
            (hint0 is not None and math.ceil(m / hint0) == sub_s0)
            or (math.ceil(m / 128) == sub_s0 and math.ceil(m / 128) != int(s.shape[0]))
            or (not _can_infer_block_dim(m, int(s.shape[0]), hint0) and _can_infer_block_dim(m, sub_s0, hint0))
        )
        if is_flat_3d:
            s = s.reshape(e_cnt, sub_s0, int(s.shape[1]))

    if s.ndim == 0 or s.numel() == 1:
        res = w * s.reshape(())
    elif s.ndim == 1 and s.shape[0] == e_cnt:
        res = w * s.reshape(e_cnt, 1, 1)
    elif s.ndim == 2:
        if s.shape == (e_cnt, m):
            res = w * s[:, :, None]
        elif s.shape == (e_cnt, k):
            res = w * s[:, None, :]
        else:
            s0, s1 = int(s.shape[0]), int(s.shape[1])
            b0 = _infer_block_dim(m, s0, hint0)
            b1 = _infer_block_dim(k, s1, hint1)
            s_exp = s if b0 == 1 else s.repeat_interleave(b0, dim=0)[:m, :]
            s_exp = s_exp if b1 == 1 else s_exp.repeat_interleave(b1, dim=1)[:, :k]
            res = w * s_exp.unsqueeze(0)
    elif s.ndim == 3:
        es, s0, s1 = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
        if es not in (1, e_cnt):
            raise ValueError(f"3D FP8 scale expert dim {es} != weight expert dim {e_cnt}")
        if s0 in (1, m) and s1 in (1, k):
            res = w * s
        else:
            b0 = _infer_block_dim(m, s0, hint0)
            b1 = _infer_block_dim(k, s1, hint1)
            if math.ceil(m / b0) != s0 or math.ceil(k / b1) != s1:
                raise ValueError(
                    f"3D FP8 block scale shape {tuple(s.shape)} incompatible with weight {tuple(w.shape)} "
                    f"and block_size=({b0}, {b1})"
                )
            if m == s0 * b0 and k == s1 * b1:
                res = (w.reshape(e_cnt, s0, b0, s1, b1) * s.reshape(es, s0, 1, s1, 1)).reshape(e_cnt, m, k)
            else:
                s_exp = s if b0 == 1 else s.repeat_interleave(b0, dim=1)[:, :m, :]
                s_exp = s_exp if b1 == 1 else s_exp.repeat_interleave(b1, dim=2)[:, :, :k]
                res = w * s_exp
    else:
        raise ValueError(f"unsupported scale_inv shape {tuple(s.shape)} for 3D weight {tuple(w.shape)}")
    return res if res.dtype == dtype else res.to(dtype=dtype)


if _HAS_TRITON:

    @triton.jit
    def _fp8_dequant_fused_kernel(
        W_ptr,
        S_ptr,
        Out_ptr,
        M,
        K,
        stride_e,
        stride_m,
        stride_se,
        stride_sm,
        BM,
        BN,
        SCALE_MODE: tl.constexpr,
        S0_IS_ONE: tl.constexpr,
        S1_IS_ONE: tl.constexpr,
        CAST_SCALE_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        e_id = tl.program_id(2).to(tl.int64)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N
        offs_m = m0 + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < K
        mask_2d = mask_m[:, None] & mask_n[None, :]

        w_offs = e_id * stride_e + offs_m[:, None] * stride_m + offs_n[None, :]
        w_f = tl.load(W_ptr + w_offs, mask=mask_2d).to(tl.float32)

        s_e_base = S_ptr + e_id * stride_se
        if SCALE_MODE == 0:
            if S0_IS_ONE:  # noqa: SIM108
                sm_off = 0
            else:
                sm_off = (m0 // BM) * stride_sm
            if S1_IS_ONE:  # noqa: SIM108
                sn_off = 0
            else:
                sn_off = n0 // BN
            sc = tl.load(s_e_base + sm_off + sn_off).to(tl.float32)
        elif SCALE_MODE == 1:
            if S0_IS_ONE:  # noqa: SIM108
                sm_off_1d = tl.zeros([BLOCK_M], dtype=tl.int64)
            else:
                sm_off_1d = (offs_m // BM) * stride_sm
            if S1_IS_ONE:  # noqa: SIM108
                sn_off = 0
            else:
                sn_off = n0 // BN
            sc = tl.load(s_e_base + sm_off_1d + sn_off, mask=mask_m, other=0.0).to(tl.float32)[:, None]
        else:
            if S0_IS_ONE:  # noqa: SIM108
                sm_off_1d = tl.zeros([BLOCK_M], dtype=tl.int64)
            else:
                sm_off_1d = (offs_m // BM) * stride_sm
            if S1_IS_ONE:  # noqa: SIM108
                sn_off_1d = tl.zeros([BLOCK_N], dtype=tl.int64)
            else:
                sn_off_1d = offs_n // BN
            sc = tl.load(
                s_e_base + sm_off_1d[:, None] + sn_off_1d[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)

        if CAST_SCALE_BF16:
            sc = sc.to(tl.bfloat16).to(tl.float32)

        out_ty = Out_ptr.dtype.element_ty
        out_val = (w_f * sc).to(out_ty)
        tl.store(Out_ptr + w_offs, out_val, mask=mask_2d)

    @triton.jit
    def _e2m1_decode_nibble(nibble):
        mag = nibble & 7
        exp_bits = mag >> 1
        mant = (mag & 1).to(tl.float32)
        val = tl.where(
            exp_bits == 0,
            0.5 * mant,
            tl.where(
                exp_bits == 1,
                1.0 + 0.5 * mant,
                tl.where(exp_bits == 2, 2.0 + mant, 4.0 + 2.0 * mant),
            ),
        )
        return tl.where((nibble & 8) != 0, -val, val)

    @triton.jit
    def _nvfp4_dequant_fused_kernel(
        U8_ptr,
        Scale_ptr,
        GS_ptr,
        Out_ptr,
        stride_u_r,
        stride_s_r,
        stride_o_r,
        K_bytes,
        gs_div,
        HAS_GS: tl.constexpr,
        GS_IS_SCALAR: tl.constexpr,
        IS_DIVISOR: tl.constexpr,
        USE_INTERLEAVE: tl.constexpr,
        BYTES_PER_GROUP: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b_blk = tl.program_id(1).to(tl.int64)
        offs_b = b_blk * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
        mask_b = offs_b < K_bytes

        u8 = tl.load(U8_ptr + row * stride_u_r + offs_b, mask=mask_b, other=0)
        lo = u8 & 0x0F
        hi = (u8 >> 4) & 0x0F

        g_idx = offs_b // BYTES_PER_GROUP
        sc = tl.where(
            mask_b,
            tl.load(Scale_ptr + row * stride_s_r + g_idx, mask=mask_b).to(tl.float32),
            0.0,
        )

        # Hoist scalar/per-row `inv_gs = 1.0 / gs` out of per-element division (`v * eff_scale`).
        if HAS_GS:
            if GS_IS_SCALAR:  # noqa: SIM108
                gs = tl.load(GS_ptr).to(tl.float32)
            else:
                gs = tl.load(GS_ptr + (row // gs_div)).to(tl.float32)
            if IS_DIVISOR:
                inv_gs = 1.0 / gs
                eff_scale = sc * inv_gs
            else:
                eff_scale = sc * gs
        else:
            eff_scale = sc

        v_lo = _e2m1_decode_nibble(lo) * eff_scale
        v_hi = _e2m1_decode_nibble(hi) * eff_scale

        out_base = Out_ptr + row * stride_o_r
        out_ty = Out_ptr.dtype.element_ty
        if USE_INTERLEAVE:
            v_pair = tl.interleave(v_lo.to(out_ty), v_hi.to(out_ty))
            offs_out = (2 * b_blk * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES).to(tl.int64)
            mask_out = offs_out < (2 * K_bytes)
            tl.store(out_base + offs_out, v_pair, mask=mask_out)
        else:
            tl.store(out_base + (2 * offs_b), v_lo.to(out_ty), mask=mask_b)
            tl.store(out_base + (2 * offs_b + 1), v_hi.to(out_ty), mask=mask_b)

    @triton.jit
    def _swiglu_bwd_fused_kernel(
        GU_ptr,
        GM_ptr,
        Out_ptr,
        I_dim,
        stride_gu_r,
        stride_gm_r,
        stride_out_r,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        mask = offs < I_dim

        gu_row = GU_ptr + row * stride_gu_r
        gm_row = GM_ptr + row * stride_gm_r
        out_row = Out_ptr + row * stride_out_r

        g = tl.load(gu_row + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_row + I_dim + offs, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(gm_row + offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        d_gate = gm * u * dsilu
        d_up = gm * silu_g

        out_ty = Out_ptr.dtype.element_ty
        tl.store(out_row + offs, d_gate.to(out_ty), mask=mask)
        tl.store(out_row + I_dim + offs, d_up.to(out_ty), mask=mask)

    @triton.jit
    def _nvfp4_grouped_gemm_fwd_kernel(
        X_ptr,
        W_ptr,
        S_ptr,
        GS_ptr,
        Offs_ptr,
        Y_ptr,
        N,
        K,
        K_bytes,
        K_groups,
        stride_xm,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_ym,
        grid_z,
        GS_MODE: tl.constexpr,
        IS_DIVISOR: tl.constexpr,
        USE_INTERLEAVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HALF_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        n0 = pid_n * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < N

        w_e_base = W_ptr + e_id * stride_we
        s_e_base = S_ptr + e_id * stride_se

        if GS_MODE == 1:
            gs_val = tl.load(GS_ptr).to(tl.float32)
            if IS_DIVISOR:  # noqa: SIM108
                gs_fac = 1.0 / gs_val
            else:
                gs_fac = gs_val
        elif GS_MODE == 2:
            gs_val = tl.load(GS_ptr + e_id).to(tl.float32)
            if IS_DIVISOR:  # noqa: SIM108
                gs_fac = 1.0 / gs_val
            else:
                gs_fac = gs_val
        elif GS_MODE == 3:
            gs_vec = tl.load(GS_ptr + e_id * N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            if IS_DIVISOR:  # noqa: SIM108
                gs_fac_n = 1.0 / gs_vec
            else:
                gs_fac_n = gs_vec

        x_ty = X_ptr.dtype.element_ty
        out_ty = Y_ptr.dtype.element_ty
        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)
        offs_b_base = tl.arange(0, HALF_K).to(tl.int64)
        offs_g_base = tl.arange(0, BLOCK_G).to(tl.int64)

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

            for k0 in range(0, K, BLOCK_K):
                offs_b = offs_b_base + (k0 // 2)
                offs_g = offs_g_base + (k0 // 16)
                mask_b = offs_b < K_bytes
                mask_g = offs_g < K_groups
                mask_nb = mask_n[:, None] & mask_b[None, :]
                mask_ng = mask_n[:, None] & mask_g[None, :]

                u8 = tl.load(
                    w_e_base + offs_n[:, None] * stride_wn + offs_b[None, :],
                    mask=mask_nb,
                    other=0,
                )
                sc = tl.where(
                    mask_ng,
                    tl.load(
                        s_e_base + offs_n[:, None] * stride_sn + offs_g[None, :],
                        mask=mask_ng,
                    ).to(tl.float32),
                    0.0,
                )
                if GS_MODE == 0:
                    eff_sc = sc
                elif GS_MODE == 3:
                    eff_sc = sc * gs_fac_n[:, None]
                else:
                    eff_sc = sc * gs_fac

                eff_sc_b = tl.reshape(
                    tl.broadcast_to(eff_sc[:, :, None], [BLOCK_N, BLOCK_G, 8]),
                    [BLOCK_N, HALF_K],
                )
                lo = u8 & 0x0F
                hi = (u8 >> 4) & 0x0F
                v_lo = (_e2m1_decode_nibble(lo) * eff_sc_b).to(x_ty)
                v_hi = (_e2m1_decode_nibble(hi) * eff_sc_b).to(x_ty)

                if USE_INTERLEAVE:
                    offs_k = offs_k_base + k0
                    mask_k = offs_k < K
                    a = tl.load(
                        X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                    w_nk = tl.interleave(v_lo, v_hi)
                    acc += tl.dot(a, tl.trans(w_nk), out_dtype=tl.float32)
                else:
                    offs_k_ev = 2 * offs_b
                    offs_k_od = offs_k_ev + 1
                    a_ev = tl.load(
                        X_ptr + offs_m[:, None] * stride_xm + offs_k_ev[None, :],
                        mask=mask_m[:, None] & mask_b[None, :],
                        other=0.0,
                    )
                    a_od = tl.load(
                        X_ptr + offs_m[:, None] * stride_xm + offs_k_od[None, :],
                        mask=mask_m[:, None] & mask_b[None, :],
                        other=0.0,
                    )
                    acc += tl.dot(a_ev, tl.trans(v_lo), out_dtype=tl.float32)
                    acc += tl.dot(a_od, tl.trans(v_hi), out_dtype=tl.float32)

            tl.store(
                Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
                acc.to(out_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _nvfp4_grouped_gemm_bwd_dx_kernel(
        dY_ptr,
        W_ptr,
        S_ptr,
        GS_ptr,
        Offs_ptr,
        dX_ptr,
        N,
        K,
        K_bytes,
        K_groups,
        stride_dym,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_dxm,
        grid_z,
        GS_MODE: tl.constexpr,
        IS_DIVISOR: tl.constexpr,
        USE_INTERLEAVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HALF_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        k0 = pid_k * BLOCK_K
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        offs_b = (k0 // 2) + tl.arange(0, HALF_K).to(tl.int64)
        offs_g = (k0 // 16) + tl.arange(0, BLOCK_G).to(tl.int64)
        mask_k = offs_k < K
        mask_b = offs_b < K_bytes
        mask_g = offs_g < K_groups

        w_e_base = W_ptr + e_id * stride_we
        s_e_base = S_ptr + e_id * stride_se

        if GS_MODE == 1:
            gs_val = tl.load(GS_ptr).to(tl.float32)
            if IS_DIVISOR:  # noqa: SIM108
                gs_fac = 1.0 / gs_val
            else:
                gs_fac = gs_val
        elif GS_MODE == 2:
            gs_val = tl.load(GS_ptr + e_id).to(tl.float32)
            if IS_DIVISOR:  # noqa: SIM108
                gs_fac = 1.0 / gs_val
            else:
                gs_fac = gs_val

        dy_ty = dY_ptr.dtype.element_ty
        out_ty = dX_ptr.dtype.element_ty
        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64

            if USE_INTERLEAVE:
                acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
                for n0 in range(0, N, BLOCK_N):
                    offs_n = offs_n_base + n0
                    mask_n = offs_n < N
                    mask_nb = mask_n[:, None] & mask_b[None, :]
                    mask_ng = mask_n[:, None] & mask_g[None, :]

                    dy = tl.load(
                        dY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    u8 = tl.load(
                        w_e_base + offs_n[:, None] * stride_wn + offs_b[None, :],
                        mask=mask_nb,
                        other=0,
                    )
                    sc = tl.where(
                        mask_ng,
                        tl.load(
                            s_e_base + offs_n[:, None] * stride_sn + offs_g[None, :],
                            mask=mask_ng,
                        ).to(tl.float32),
                        0.0,
                    )
                    if GS_MODE == 0:
                        eff_sc = sc
                    elif GS_MODE == 3:
                        gs_vec = tl.load(GS_ptr + e_id * N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
                        if IS_DIVISOR:  # noqa: SIM108
                            gs_fac_n = 1.0 / gs_vec
                        else:
                            gs_fac_n = gs_vec
                        eff_sc = sc * gs_fac_n[:, None]
                    else:
                        eff_sc = sc * gs_fac

                    eff_sc_b = tl.reshape(
                        tl.broadcast_to(eff_sc[:, :, None], [BLOCK_N, BLOCK_G, 8]),
                        [BLOCK_N, HALF_K],
                    )
                    lo = u8 & 0x0F
                    hi = (u8 >> 4) & 0x0F
                    v_lo = (_e2m1_decode_nibble(lo) * eff_sc_b).to(dy_ty)
                    v_hi = (_e2m1_decode_nibble(hi) * eff_sc_b).to(dy_ty)
                    w_nk = tl.interleave(v_lo, v_hi)
                    acc += tl.dot(dy, w_nk, out_dtype=tl.float32)

                tl.store(
                    dX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
                    acc.to(out_ty),
                    mask=mask_m[:, None] & mask_k[None, :],
                )
            else:
                acc_lo = tl.zeros([BLOCK_M, HALF_K], dtype=tl.float32)
                acc_hi = tl.zeros([BLOCK_M, HALF_K], dtype=tl.float32)
                for n0 in range(0, N, BLOCK_N):
                    offs_n = offs_n_base + n0
                    mask_n = offs_n < N
                    mask_nb = mask_n[:, None] & mask_b[None, :]
                    mask_ng = mask_n[:, None] & mask_g[None, :]

                    dy = tl.load(
                        dY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    u8 = tl.load(
                        w_e_base + offs_n[:, None] * stride_wn + offs_b[None, :],
                        mask=mask_nb,
                        other=0,
                    )
                    sc = tl.where(
                        mask_ng,
                        tl.load(
                            s_e_base + offs_n[:, None] * stride_sn + offs_g[None, :],
                            mask=mask_ng,
                        ).to(tl.float32),
                        0.0,
                    )
                    if GS_MODE == 0:
                        eff_sc = sc
                    elif GS_MODE == 3:
                        gs_vec = tl.load(GS_ptr + e_id * N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
                        if IS_DIVISOR:  # noqa: SIM108
                            gs_fac_n = 1.0 / gs_vec
                        else:
                            gs_fac_n = gs_vec
                        eff_sc = sc * gs_fac_n[:, None]
                    else:
                        eff_sc = sc * gs_fac

                    eff_sc_b = tl.reshape(
                        tl.broadcast_to(eff_sc[:, :, None], [BLOCK_N, BLOCK_G, 8]),
                        [BLOCK_N, HALF_K],
                    )
                    lo = u8 & 0x0F
                    hi = (u8 >> 4) & 0x0F
                    v_lo = (_e2m1_decode_nibble(lo) * eff_sc_b).to(dy_ty)
                    v_hi = (_e2m1_decode_nibble(hi) * eff_sc_b).to(dy_ty)
                    acc_lo += tl.dot(dy, v_lo, out_dtype=tl.float32)
                    acc_hi += tl.dot(dy, v_hi, out_dtype=tl.float32)

                tl.store(
                    dX_ptr + offs_m[:, None] * stride_dxm + (2 * offs_b)[None, :],
                    acc_lo.to(out_ty),
                    mask=mask_m[:, None] & mask_b[None, :],
                )
                tl.store(
                    dX_ptr + offs_m[:, None] * stride_dxm + (2 * offs_b + 1)[None, :],
                    acc_hi.to(out_ty),
                    mask=mask_m[:, None] & mask_b[None, :],
                )

    @triton.jit
    def _fp8_grouped_gemm_w8a16_fwd_kernel(
        X_ptr,
        W_ptr,
        S_ptr,
        Offs_ptr,
        Y_ptr,
        N,
        K,
        stride_xm,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_ym,
        BM,
        BN,
        grid_z,
        SCALE_MODE: tl.constexpr,
        S0_IS_ONE: tl.constexpr,
        S1_IS_ONE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        n0 = pid_n * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_n = offs_n < N

        w_e_base = W_ptr + e_id * stride_we
        s_e_base = S_ptr + e_id * stride_se
        x_ty = X_ptr.dtype.element_ty
        out_ty = Y_ptr.dtype.element_ty

        if SCALE_MODE == 0:
            if S0_IS_ONE:  # noqa: SIM108
                sn_off = 0
            else:
                sn_off = (n0 // BM) * stride_sn
        elif S0_IS_ONE:
            sn_off_1d = tl.zeros([BLOCK_N], dtype=tl.int64)
        else:
            sn_off_1d = (offs_n // BM) * stride_sn

        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

            for k0 in range(0, K, BLOCK_K):
                offs_k = offs_k_base + k0
                mask_k = offs_k < K
                mask_nk = mask_n[:, None] & mask_k[None, :]

                a = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_f = tl.where(
                    mask_nk,
                    tl.load(
                        w_e_base + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=mask_nk,
                    ).to(tl.float32),
                    0.0,
                )

                if SCALE_MODE == 0:
                    if S1_IS_ONE:  # noqa: SIM108
                        sk_off = 0
                    else:
                        sk_off = k0 // BN
                    sc = tl.load(s_e_base + sn_off + sk_off).to(tl.float32)
                    acc += tl.dot(a, tl.trans(w_f.to(x_ty)), out_dtype=tl.float32) * sc
                elif SCALE_MODE == 1:
                    if S1_IS_ONE:  # noqa: SIM108
                        sk_off = 0
                    else:
                        sk_off = k0 // BN
                    sc = tl.where(
                        mask_n,
                        tl.load(s_e_base + sn_off_1d + sk_off, mask=mask_n).to(tl.float32),
                        0.0,
                    )
                    w_tile = (w_f * sc[:, None]).to(x_ty)
                    acc += tl.dot(a, tl.trans(w_tile), out_dtype=tl.float32)
                else:
                    if S1_IS_ONE:  # noqa: SIM108
                        sk_off_1d = tl.zeros([BLOCK_K], dtype=tl.int64)
                    else:
                        sk_off_1d = offs_k // BN
                    sc = tl.where(
                        mask_nk,
                        tl.load(
                            s_e_base + sn_off_1d[:, None] + sk_off_1d[None, :],
                            mask=mask_nk,
                        ).to(tl.float32),
                        0.0,
                    )
                    w_tile = (w_f * sc).to(x_ty)
                    acc += tl.dot(a, tl.trans(w_tile), out_dtype=tl.float32)

            tl.store(
                Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
                acc.to(out_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _fp8_grouped_gemm_w8a16_bwd_dx_kernel(
        dY_ptr,
        W_ptr,
        S_ptr,
        Offs_ptr,
        dX_ptr,
        N,
        K,
        stride_dym,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_dxm,
        BM,
        BN,
        grid_z,
        SCALE_MODE: tl.constexpr,
        S0_IS_ONE: tl.constexpr,
        S1_IS_ONE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        k0 = pid_k * BLOCK_K
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < K

        w_e_base = W_ptr + e_id * stride_we
        s_e_base = S_ptr + e_id * stride_se
        dy_ty = dY_ptr.dtype.element_ty
        out_ty = dX_ptr.dtype.element_ty

        if SCALE_MODE == 2:
            if S1_IS_ONE:  # noqa: SIM108
                sk_off_1d = tl.zeros([BLOCK_K], dtype=tl.int64)
            else:
                sk_off_1d = offs_k // BN
        elif S1_IS_ONE:
            sk_off = 0
        else:
            sk_off = k0 // BN

        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64
            acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

            for n0 in range(0, N, BLOCK_N):
                offs_n = offs_n_base + n0
                mask_n = offs_n < N
                mask_nk = mask_n[:, None] & mask_k[None, :]

                dy = tl.load(
                    dY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                )
                w_f = tl.where(
                    mask_nk,
                    tl.load(
                        w_e_base + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=mask_nk,
                    ).to(tl.float32),
                    0.0,
                )

                if SCALE_MODE == 0:
                    if S0_IS_ONE:  # noqa: SIM108
                        sn_off = 0
                    else:
                        sn_off = (n0 // BM) * stride_sn
                    sc = tl.load(s_e_base + sn_off + sk_off).to(tl.float32)
                    acc += tl.dot(dy, w_f.to(dy_ty), out_dtype=tl.float32) * sc
                elif SCALE_MODE == 1:
                    if S0_IS_ONE:  # noqa: SIM108
                        sn_off_1d = tl.zeros([BLOCK_N], dtype=tl.int64)
                    else:
                        sn_off_1d = (offs_n // BM) * stride_sn
                    sc = tl.where(
                        mask_n,
                        tl.load(s_e_base + sn_off_1d + sk_off, mask=mask_n).to(tl.float32),
                        0.0,
                    )
                    w_tile = (w_f * sc[:, None]).to(dy_ty)
                    acc += tl.dot(dy, w_tile, out_dtype=tl.float32)
                else:
                    if S0_IS_ONE:  # noqa: SIM108
                        sn_off_1d = tl.zeros([BLOCK_N], dtype=tl.int64)
                    else:
                        sn_off_1d = (offs_n // BM) * stride_sn
                    sc = tl.where(
                        mask_nk,
                        tl.load(
                            s_e_base + sn_off_1d[:, None] + sk_off_1d[None, :],
                            mask=mask_nk,
                        ).to(tl.float32),
                        0.0,
                    )
                    w_tile = (w_f * sc).to(dy_ty)
                    acc += tl.dot(dy, w_tile, out_dtype=tl.float32)

            tl.store(
                dX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
                acc.to(out_ty),
                mask=mask_m[:, None] & mask_k[None, :],
            )

    @triton.jit
    def _quantize_act_fp8_block128_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        M,
        stride_xm,
        stride_qm,
        stride_sb,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k = pid_b * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_m = offs_m < M
        mask_2d = mask_m[:, None]

        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)

        amax = tl.max(tl.abs(x), axis=1)
        amax_safe = tl.maximum(amax, 1e-12)
        scale = tl.where(amax > 0.0, amax_safe / 448.0, 0.0)
        inv_scale = tl.where(amax > 0.0, 448.0 / amax_safe, 0.0)
        q = tl.minimum(tl.maximum(x * inv_scale[:, None], -448.0), 448.0).to(Q_ptr.dtype.element_ty)

        tl.store(Q_ptr + offs_m[:, None] * stride_qm + offs_k[None, :], q, mask=mask_2d)
        tl.store(S_ptr + pid_b * stride_sb + offs_m, scale, mask=mask_m)

    @triton.jit
    def _fp8_grouped_gemm_w8a8_fwd_kernel(
        A_ptr,
        As_ptr,
        W_ptr,
        Ws_ptr,
        Offs_ptr,
        Y_ptr,
        K_blocks,
        stride_am,
        stride_asb,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_ym,
        grid_z,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        n0 = pid_n * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        nb = n0 // 128

        w_e_base = W_ptr + e_id * stride_we
        ws_e_base = Ws_ptr + e_id * stride_se + nb * stride_sn
        out_ty = Y_ptr.dtype.element_ty

        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k_base[None, :]
            w_ptrs = w_e_base + offs_n[:, None] * stride_wn + offs_k_base[None, :]
            as_ptrs = As_ptr + offs_m
            ws_ptr = ws_e_base

            for _ in range(0, K_blocks):
                a_fp8 = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                w_fp8 = tl.load(w_ptrs)
                a_s = tl.load(as_ptrs, mask=mask_m, other=0.0).to(tl.float32)
                w_s = tl.load(ws_ptr).to(tl.float32)
                acc += tl.dot(a_fp8, tl.trans(w_fp8), out_dtype=tl.float32) * (a_s[:, None] * w_s)

                a_ptrs += BLOCK_K
                w_ptrs += BLOCK_K
                as_ptrs += stride_asb
                ws_ptr += 1

            tl.store(
                Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
                acc.to(out_ty),
                mask=mask_m[:, None],
            )

    @triton.jit
    def _fp8_grouped_gemm_w8a8_bwd_dx_kernel(
        dY_ptr,
        dYs_ptr,
        W_ptr,
        Ws_ptr,
        Offs_ptr,
        dX_ptr,
        N_blocks,
        stride_dym,
        stride_dysb,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        stride_dxm,
        grid_z,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        e_id = tl.program_id(1).to(tl.int64)
        pid_z = tl.program_id(2)

        m_end_i32 = tl.load(Offs_ptr + e_id)
        m_start_i32 = tl.load(Offs_ptr + (e_id - 1), mask=e_id > 0, other=0)
        m_e = m_end_i32 - m_start_i32
        if m_e <= 0:
            return

        n_m_tiles = (m_e + BLOCK_M - 1) // BLOCK_M
        if pid_z >= n_m_tiles:
            return

        m_start64 = m_start_i32.to(tl.int64)
        m_end64 = m_end_i32.to(tl.int64)

        k0 = pid_k * BLOCK_K
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        kb = k0 // 128

        w_e_base = W_ptr + e_id * stride_we
        ws_e_base = Ws_ptr + e_id * stride_se + kb
        out_ty = dX_ptr.dtype.element_ty

        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)
        w_n_step = BLOCK_N * stride_wn

        for m_tile in range(pid_z, n_m_tiles, grid_z):
            offs_m = m_start64 + (offs_m_base + m_tile * BLOCK_M)
            mask_m = offs_m < m_end64
            acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

            dy_ptrs = dY_ptr + offs_m[:, None] * stride_dym + offs_n_base[None, :]
            w_ptrs = w_e_base + offs_n_base[:, None] * stride_wn + offs_k[None, :]
            dys_ptrs = dYs_ptr + offs_m
            ws_ptr = ws_e_base

            for _ in range(0, N_blocks):
                dy_fp8 = tl.load(dy_ptrs, mask=mask_m[:, None], other=0.0)
                w_fp8 = tl.load(w_ptrs)
                dy_s = tl.load(dys_ptrs, mask=mask_m, other=0.0).to(tl.float32)
                w_s = tl.load(ws_ptr).to(tl.float32)
                acc += tl.dot(dy_fp8, w_fp8, out_dtype=tl.float32) * (dy_s[:, None] * w_s)

                dy_ptrs += BLOCK_N
                w_ptrs += w_n_step
                dys_ptrs += stride_dysb
                ws_ptr += stride_sn

            tl.store(
                dX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :],
                acc.to(out_ty),
                mask=mask_m[:, None],
            )


def _resolve_triton_nvfp4_gs(
    u8_shape: tuple[int, ...],
    weight_global_scale: torch.Tensor | float | None,
    device: torch.device,
) -> tuple[bool, torch.Tensor, bool, int] | None:
    """Resolve `(has_gs, gs_1d_fp32, gs_is_scalar, gs_div)` for 2D/3D NVFP4 Triton dequant, or `None`."""
    if weight_global_scale is None:
        return False, torch.empty((1,), device=device, dtype=torch.float32), True, 1
    if not isinstance(weight_global_scale, torch.Tensor):
        return True, torch.full((1,), float(weight_global_scale), device=device, dtype=torch.float32), True, 1

    if (
        weight_global_scale.device != device
        and weight_global_scale.device.type == "cpu"
        and weight_global_scale.numel() == 1
    ):
        return (
            True,
            torch.full((1,), float(weight_global_scale.item()), device=device, dtype=torch.float32),
            True,
            1,
        )

    raw_gs = weight_global_scale.to(device=device, dtype=torch.float32)
    if raw_gs.ndim == 0 or raw_gs.numel() == 1:
        return True, raw_gs.reshape(1).contiguous(), True, 1

    if len(u8_shape) == 2:
        n_rows = int(u8_shape[0])
        if tuple(raw_gs.shape) in ((n_rows,), (n_rows, 1)):
            return True, raw_gs.reshape(n_rows).contiguous(), False, 1
        return None

    if len(u8_shape) == 3:
        e_cnt, m_dim = int(u8_shape[0]), int(u8_shape[1])
        n_rows = e_cnt * m_dim
        if tuple(raw_gs.shape) in ((e_cnt,), (e_cnt, 1), (e_cnt, 1, 1)):
            return True, raw_gs.reshape(e_cnt).contiguous(), False, m_dim
        if tuple(raw_gs.shape) in ((e_cnt, m_dim), (e_cnt, m_dim, 1)):
            return True, raw_gs.reshape(n_rows).contiguous(), False, 1
        return None

    return None


def _maybe_triton_dequant_nvfp4(
    u8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor | float | None,
    dtype: torch.dtype,
    group_size: int,
    global_scale_mode: str,
) -> torch.Tensor | None:
    """Single-kernel fused NVFP4 -> bf16/fp16/fp32 dequant on CUDA (zero int64/fp32 intermediates)."""
    if (
        not _HAS_TRITON
        or not u8.is_cuda
        or u8.ndim not in (2, 3)
        or dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or group_size <= 0
        or group_size % 2 != 0
        or weight_scale.device != u8.device
        or weight_scale.dtype not in (*FP8_DTYPES, torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    bytes_per_group = group_size // 2
    k_bytes = int(u8.shape[-1])
    k_unpacked = k_bytes * 2
    if k_bytes == 0 or (k_unpacked % group_size != 0):
        return None
    n_groups = k_unpacked // group_size
    if weight_scale.shape[:-1] != u8.shape[:-1] or int(weight_scale.shape[-1]) != n_groups:
        return None

    u8_c = u8.contiguous()
    s_c = weight_scale.contiguous()
    n_rows = int(u8_c.numel() // k_bytes)
    if n_rows == 0:
        return torch.empty((*u8_c.shape[:-1], k_unpacked), device=u8_c.device, dtype=dtype)

    resolved = _resolve_triton_nvfp4_gs(tuple(int(d) for d in u8_c.shape), weight_global_scale, u8_c.device)
    if resolved is None:
        return None
    has_gs, gs_t, gs_is_scalar, gs_div = resolved

    out = torch.empty((*u8_c.shape[:-1], k_unpacked), device=u8_c.device, dtype=dtype)
    block_bytes = 256 if k_bytes >= 256 else (128 if k_bytes >= 128 else 64)
    grid = (n_rows, (k_bytes + block_bytes - 1) // block_bytes)
    _nvfp4_dequant_fused_kernel[grid](
        u8_c,
        s_c,
        gs_t,
        out,
        k_bytes,
        n_groups,
        k_unpacked,
        k_bytes,
        gs_div,
        HAS_GS=has_gs,
        GS_IS_SCALAR=gs_is_scalar,
        IS_DIVISOR=(global_scale_mode == "divisor"),
        USE_INTERLEAVE=_HAS_TL_INTERLEAVE,
        BYTES_PER_GROUP=bytes_per_group,
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )
    return out


def dequantize_nvfp4_tensor(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor | float | None = None,
    dtype: torch.dtype = torch.bfloat16,
    group_size: int = 16,
    *,
    global_scale_mode: str = "divisor",
) -> torch.Tensor:
    """Transiently unpack & dequantize an NVFP4 (`nvfp4-pack-quantized`) tensor into `dtype`.

    Nibble packing: each `uint8` byte stores two FP4 E2M1 codes (`lo = b & 0x0F` at index `2j`,
    `hi = (b >> 4) & 0x0F` at index `2j + 1`), mapped through `NVFP4_E2M1_TABLE`.

    Global scale convention (`global_scale_mode`):
      * `"divisor"` (default, `compressed-tensors` `weight_global_scale` convention):
        `weight_global_scale` stores the quantization scale `(448 * 6) / amax`, so
        `dequant = fp4_val * (weight_scale.float() * (1.0 / weight_global_scale.float()))`.
      * `"multiplier"` (ModelOpt `weight_scale_2` or pre-inverted runtime scale convention):
        `dequant = fp4_val * (weight_scale.float() * weight_global_scale.float())`.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")
    if global_scale_mode not in ("divisor", "multiplier"):
        raise ValueError(f"global_scale_mode must be 'divisor' or 'multiplier', got {global_scale_mode!r}")

    if weight_packed.dtype == torch.uint8:
        u8 = weight_packed
    elif weight_packed.dtype in _PACKED_INT_DTYPES:
        u8 = weight_packed.contiguous().view(torch.uint8)
    else:
        raise TypeError(f"dequantize_nvfp4_tensor expected packed integer tensor, got {weight_packed.dtype}")

    fused_out = _maybe_triton_dequant_nvfp4(
        u8, weight_scale, weight_global_scale, dtype, group_size, global_scale_mode
    )
    if fused_out is not None:
        return fused_out

    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    k_unpacked = int(u8.shape[-1]) * 2
    unpacked_shape = (*u8.shape[:-1], k_unpacked)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(unpacked_shape)
    lut = _get_e2m1_lut(u8.device)
    fp4_val = lut[nibbles.long()]

    s = weight_scale.to(device=u8.device, dtype=torch.float32)

    # Resolve & validate global scale upfront; hoist into `s` when broadcasting along group dim
    # so eager & fused Triton compute identical `v * (sc * inv_gs)` with 0.0 max abs diff.
    gs_post: torch.Tensor | float | None = None
    if weight_global_scale is not None:
        if (
            isinstance(weight_global_scale, torch.Tensor)
            and weight_global_scale.device != u8.device
            and weight_global_scale.device.type == "cpu"
            and weight_global_scale.numel() == 1
        ):
            gs_val: torch.Tensor | float = float(weight_global_scale.item())
            gs_broadcast_on_s = True
        elif isinstance(weight_global_scale, torch.Tensor):
            gs_t = weight_global_scale.to(device=u8.device, dtype=torch.float32)
            if gs_t.ndim == 0 or gs_t.numel() == 1:
                gs_val = gs_t.reshape(())
                gs_broadcast_on_s = True
            elif fp4_val.ndim == 2:
                if gs_t.ndim == 1 and gs_t.shape[0] == fp4_val.shape[0]:
                    gs_val = gs_t.reshape(fp4_val.shape[0], 1)
                    gs_broadcast_on_s = True
                elif (
                    gs_t.ndim == 2
                    and gs_t.shape[0] in (1, fp4_val.shape[0])
                    and gs_t.shape[1] in (1, fp4_val.shape[1])
                ):
                    gs_val = gs_t
                    gs_broadcast_on_s = gs_t.shape[1] == 1
                else:
                    raise ValueError(
                        f"NVFP4 weight_global_scale shape {tuple(gs_t.shape)} incompatible with 2D unpacked "
                        f"shape {tuple(fp4_val.shape)}"
                    )
            elif fp4_val.ndim == 3:
                if gs_t.ndim == 1 and gs_t.shape[0] == fp4_val.shape[0]:
                    gs_val = gs_t.reshape(fp4_val.shape[0], 1, 1)
                    gs_broadcast_on_s = True
                elif (
                    gs_t.ndim == 2
                    and gs_t.shape[0] in (1, fp4_val.shape[0])
                    and gs_t.shape[1] in (1, fp4_val.shape[1])
                ):
                    gs_val = gs_t.unsqueeze(-1)
                    gs_broadcast_on_s = True
                elif (
                    gs_t.ndim == 3
                    and gs_t.shape[0] in (1, fp4_val.shape[0])
                    and gs_t.shape[1] in (1, fp4_val.shape[1])
                    and gs_t.shape[2] in (1, fp4_val.shape[2])
                ):
                    gs_val = gs_t
                    gs_broadcast_on_s = gs_t.shape[2] == 1
                else:
                    raise ValueError(
                        f"NVFP4 weight_global_scale shape {tuple(gs_t.shape)} incompatible with 3D unpacked "
                        f"shape {tuple(fp4_val.shape)}"
                    )
            else:
                gs_val = gs_t
                gs_broadcast_on_s = False
        else:
            gs_val = float(weight_global_scale)
            gs_broadcast_on_s = True

        can_fold_into_s = gs_broadcast_on_s and (
            (s.ndim == fp4_val.ndim and s.shape[:-1] == fp4_val.shape[:-1])
            or ((s.ndim == 0 or s.numel() == 1) and (not isinstance(gs_val, torch.Tensor) or gs_val.ndim == 0))
        )
        if can_fold_into_s:
            if global_scale_mode == "divisor":
                inv_gs = (1.0 / gs_val) if isinstance(gs_val, torch.Tensor) else (1.0 / float(gs_val))
                s = s * inv_gs
            else:
                s = s * gs_val
        else:
            gs_post = gs_val

    if s.ndim == 0 or s.numel() == 1:
        deq = fp4_val * s.reshape(())
    elif s.shape[:-1] == fp4_val.shape[:-1]:
        n_groups = int(s.shape[-1])
        if n_groups == 1:
            deq = fp4_val * s
        elif n_groups * group_size == k_unpacked:
            deq = (fp4_val.reshape(*s.shape, group_size) * s.unsqueeze(-1)).reshape(fp4_val.shape)
        elif math.ceil(k_unpacked / group_size) == n_groups:
            deq = fp4_val * s.repeat_interleave(group_size, dim=-1)[..., :k_unpacked]
        elif k_unpacked % n_groups == 0:
            eff_gs = k_unpacked // n_groups
            deq = (fp4_val.reshape(*s.shape, eff_gs) * s.unsqueeze(-1)).reshape(fp4_val.shape)
        else:
            raise ValueError(
                f"NVFP4 weight_scale shape {tuple(s.shape)} incompatible with unpacked shape "
                f"{tuple(fp4_val.shape)} (group_size={group_size})"
            )
    elif fp4_val.ndim == 3 and s.ndim == 2 and s.shape == (fp4_val.shape[0], 1):
        deq = fp4_val * s.unsqueeze(-1)
    else:
        raise ValueError(
            f"NVFP4 weight_scale shape {tuple(s.shape)} incompatible with unpacked shape {tuple(fp4_val.shape)}"
        )

    if gs_post is not None:
        deq = deq / gs_post if global_scale_mode == "divisor" else deq * gs_post

    return deq.to(dtype=dtype)


def quantize_fp8_blockwise(
    weight: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D `[M, K]` or 3D `[E, M, K]` float tensor to `float8_e4m3fn` + `scale_inv`."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch build lacks torch.float8_e4m3fn")
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = 448.0
    b0, b1 = int(block_size[0]), int(block_size[1])
    wf = weight.detach().to(torch.float32)

    is_2d = wf.ndim == 2
    if is_2d:
        wf = wf.unsqueeze(0)
    elif wf.ndim != 3:
        raise ValueError(f"quantize_fp8_blockwise expects 2D or 3D tensor, got {tuple(weight.shape)}")

    e_cnt, m, k = wf.shape
    s0, s1 = math.ceil(m / b0), math.ceil(k / b1)
    pad_m, pad_k = s0 * b0 - m, s1 * b1 - k
    w_pad = F.pad(wf, (0, pad_k, 0, pad_m)) if (pad_m or pad_k) else wf
    blocks = w_pad.reshape(e_cnt, s0, b0, s1, b1)
    amax = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-12)
    scale_inv = amax / fp8_max
    q_blocks = (blocks / scale_inv.reshape(e_cnt, s0, 1, s1, 1)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    q_full = q_blocks.reshape(e_cnt, s0 * b0, s1 * b1)[:, :m, :k].contiguous()

    if is_2d:
        return q_full.squeeze(0), scale_inv.squeeze(0).contiguous()
    return q_full, scale_inv.contiguous()


def quantize_nvfp4_tensor(
    weight: torch.Tensor,
    group_size: int = 16,
    *,
    global_scale_mode: str = "divisor",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D `[M, K]` or 3D `[E, M, K]` float tensor to NVFP4 `(packed, scale, global_scale)`."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch build lacks torch.float8_e4m3fn")
    if weight.shape[-1] % 2 != 0:
        raise ValueError(f"NVFP4 inner dimension must be even, got {weight.shape[-1]}")
    if global_scale_mode not in ("divisor", "multiplier"):
        raise ValueError(f"global_scale_mode must be 'divisor' or 'multiplier', got {global_scale_mode!r}")

    wf = weight.detach().to(torch.float32)
    k = int(wf.shape[-1])
    n_groups = math.ceil(k / group_size)
    pad_k = n_groups * group_size - k
    w_pad = F.pad(wf, (0, pad_k)) if pad_k else wf
    grouped = w_pad.reshape(*wf.shape[:-1], n_groups, group_size)

    amax_global = wf.abs().amax().clamp_min(1e-12)
    divisor_gs = (448.0 * 6.0) / amax_global
    grp_amax = grouped.abs().amax(dim=-1)
    w_scale = (grp_amax * divisor_gs / 6.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn)

    eff_block_scale = (w_scale.to(torch.float32) / divisor_gs).unsqueeze(-1)
    normed = torch.where(eff_block_scale > 0, grouped / eff_block_scale, torch.zeros_like(grouped))

    sign = (normed < 0).to(torch.uint8) << 3
    bnd = _get_e2m1_boundaries(wf.device)
    mag_code = torch.bucketize(normed.abs(), bnd).to(torch.uint8)
    nibbles = (sign | mag_code).reshape(*wf.shape[:-1], n_groups * group_size)[..., :k]
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()

    global_scale_out = divisor_gs if global_scale_mode == "divisor" else (1.0 / divisor_gs)
    return packed, w_scale.contiguous(), global_scale_out.to(torch.float32)


# ============================================================================ module classification & introspection


def _classify_quant_module(mod: nn.Module) -> str | None:
    """Return `'linear_fp8' | 'linear_nvfp4' | 'moe_fp8' | 'moe_nvfp4' | None` for `mod` itself."""
    if isinstance(mod, nn.Embedding):
        return None

    # 1) Fused 3D MoE experts: NVFP4 packed
    gu_p = getattr(mod, "gate_up_proj_packed", None)
    dn_p = getattr(mod, "down_proj_packed", None)
    gu_s = getattr(mod, "gate_up_proj_scale", None)
    dn_s = getattr(mod, "down_proj_scale", None)
    if (
        isinstance(gu_p, torch.Tensor)
        and isinstance(dn_p, torch.Tensor)
        and gu_p.ndim == 3
        and dn_p.ndim == 3
        and gu_p.dtype in _PACKED_INT_DTYPES
        and isinstance(gu_s, torch.Tensor)
        and isinstance(dn_s, torch.Tensor)
    ):
        return "moe_nvfp4"

    # 2) Fused 3D MoE experts: FP8 or uint8-in-gate_up_proj
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    if isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor) and gu.ndim == 3 and dn.ndim == 3:
        if gu.dtype in FP8_DTYPES and dn.dtype in FP8_DTYPES:
            return "moe_fp8"
        if gu.dtype in _PACKED_INT_DTYPES and isinstance(gu_s, torch.Tensor) and isinstance(dn_s, torch.Tensor):
            return "moe_nvfp4"

    # 3) 2D Linear: NVFP4 packed (`weight_packed` + `weight_scale`, or uint8 `weight` + `weight_scale`)
    wp = getattr(mod, "weight_packed", None)
    ws = getattr(mod, "weight_scale", None)
    if (
        isinstance(wp, torch.Tensor)
        and wp.ndim == 2
        and wp.dtype in _PACKED_INT_DTYPES
        and isinstance(ws, torch.Tensor)
    ):
        return "linear_nvfp4"

    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 2:
        if w.dtype in FP8_DTYPES:
            return "linear_fp8"
        if w.dtype in _PACKED_INT_DTYPES and isinstance(ws, torch.Tensor):
            return "linear_nvfp4"

    return None


def is_quantized_module(mod: nn.Module) -> bool:
    """Return `True` if `mod` directly holds quantized (`FP8` or `NVFP4`) linear or MoE expert weights."""
    if _classify_quant_module(mod) is not None:
        return True
    if isinstance(mod, nn.ModuleList) and len(mod) > 0:
        return any(is_quantized_module(sub) for sub in mod.modules() if sub is not mod)
    return False


def _extract_raw_quant_config(model: nn.Module) -> dict[str, Any] | None:
    for cfg_owner in (model, getattr(model, "model", None)):
        cfg = getattr(cfg_owner, "config", None)
        if cfg is None:
            continue
        qcfg = getattr(cfg, "quantization_config", None)
        if qcfg is None:
            tcfg = getattr(cfg, "text_config", None)
            qcfg = getattr(tcfg, "quantization_config", None) if tcfg is not None else None
        if qcfg is not None:
            if isinstance(qcfg, dict):
                return dict(qcfg)
            if hasattr(qcfg, "to_dict"):
                return dict(qcfg.to_dict())
            return {k: v for k, v in vars(qcfg).items() if not k.startswith("_")}
    return None


def detect_model_quantization(model: nn.Module) -> dict[str, Any]:
    """Inspect `model` for FP8 / NVFP4 quantized linears, fused MoE experts, and `quantization_config`."""
    seen: set[int] = set()
    counts: Counter[str] = Counter()
    mod_types: Counter[str] = Counter()
    for mod in model.modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        kind = _classify_quant_module(mod)
        if kind is not None:
            counts[kind] += 1
            mod_types[type(mod).__name__] += 1

    qcfg = _extract_raw_quant_config(model)
    qmethod: str | None = None
    qfmt: str | None = None
    if qcfg:
        qmethod = str(qcfg.get("quant_method") or "") or None
        qfmt = str(qcfg.get("format") or qcfg.get("fmt") or "") or None

    has_nvfp4 = (counts["linear_nvfp4"] + counts["moe_nvfp4"]) > 0
    has_fp8 = (counts["linear_fp8"] + counts["moe_fp8"]) > 0
    if qmethod is None:
        if has_nvfp4:
            qmethod = "compressed-tensors"
        elif has_fp8:
            qmethod = "fp8"
    if qfmt is None:
        if has_nvfp4:
            qfmt = "nvfp4-pack-quantized"
        elif has_fp8:
            qfmt = "e4m3"

    is_quant = bool(has_nvfp4 or has_fp8 or qcfg)
    return {
        "is_quantized": is_quant,
        "quant_method": qmethod,
        "format": qfmt,
        "linear_fp8_count": int(counts["linear_fp8"]),
        "linear_nvfp4_count": int(counts["linear_nvfp4"]),
        "moe_fp8_count": int(counts["moe_fp8"]),
        "moe_nvfp4_count": int(counts["moe_nvfp4"]),
        "quantized_module_types": dict(mod_types),
        "has_quantization_config": qcfg is not None,
    }


# ============================================================================ module-level dequantization


def _nvfp4_scale_mode_for_module(mod: nn.Module, gs_attr_name: str | None) -> str:
    calibrated = getattr(mod, "_qloop_nvfp4_scale_mode", None)
    if calibrated in ("divisor", "multiplier"):
        return str(calibrated)
    if gs_attr_name is not None and gs_attr_name.endswith("_scale_2"):
        return "multiplier"
    return "divisor"


def _dequant_linear_weight(
    mod: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
    *,
    nvfp4_mode_override: str | None = None,
) -> torch.Tensor:
    kind = _classify_quant_module(mod)
    if kind == "linear_fp8":
        w = mod.weight
        _, s = _resolve_linear_fp8_scale(mod, w)
        if s is None and not getattr(mod, "_qloop_allow_unscaled_fp8", False):
            raise RuntimeError(
                f"FP8 linear module {type(mod).__name__} has no scale tensor "
                f"({_module_storage_summary(mod)}). Set `_qloop_allow_unscaled_fp8 = True` "
                "only if unscaled float8 is intentional."
            )
        return dequantize_fp8_tensor(w, s, dtype=dtype, block_size=_extract_block_size(mod))

    if kind == "linear_nvfp4":
        wp = getattr(mod, "weight_packed", None)
        if not isinstance(wp, torch.Tensor):
            wp = mod.weight
        ws = mod.weight_scale
        gs_name, gs = _first_global_scale_attr(mod, ("weight_global_scale", "global_scale", "weight_scale_2"))
        gsize = int(getattr(mod, "group_size", None) or 16)
        mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(mod, gs_name)
        return dequantize_nvfp4_tensor(wp, ws, gs, dtype=dtype, group_size=gsize, global_scale_mode=mode)

    w_plain = getattr(mod, "weight", None)
    if isinstance(w_plain, torch.Tensor) and w_plain.ndim == 2:
        return w_plain.to(dtype=dtype)
    raise TypeError(f"cannot dequantize 2D linear weight from module {type(mod).__name__}")


def dequantize_linear_module(
    mod: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    nvfp4_mode_override: str | None = None,
) -> torch.Tensor:
    """Public wrapper around `_dequant_linear_weight` for quantized or plain 2D linear modules."""
    return _dequant_linear_weight(mod, dtype=dtype, nvfp4_mode_override=nvfp4_mode_override)


def _linear_in_out_features(mod: nn.Module) -> tuple[int, int]:
    in_f = getattr(mod, "in_features", None)
    out_f = getattr(mod, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int) and in_f > 0 and out_f > 0:
        return in_f, out_f
    kind = _classify_quant_module(mod)
    if kind == "linear_fp8":
        w = mod.weight
        return int(w.shape[1]), int(w.shape[0])
    if kind == "linear_nvfp4":
        wp = getattr(mod, "weight_packed", None)
        if not isinstance(wp, torch.Tensor):
            wp = mod.weight
        nbytes_last = int(wp.shape[1]) * int(wp.element_size())
        return nbytes_last * 2, int(wp.shape[0])
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 2:
        return int(w.shape[1]), int(w.shape[0])
    raise RuntimeError(f"cannot determine (in_features, out_features) for {type(mod).__name__}")


def _is_expert_pair_transposed(
    experts_mod: nn.Module,
    gu_shape: tuple[int, int],
    dn_shape: tuple[int, int],
) -> bool:
    """Detect whether single-expert `(gate_up, down)` are transposed `[H, 2I]` / `[I, H]`."""
    cfg = getattr(experts_mod, "config", None)
    h_hint = getattr(experts_mod, "hidden_size", None) or getattr(experts_mod, "hidden_dim", None)
    if h_hint is None and cfg is not None:
        h_hint = getattr(cfg, "hidden_size", None)
    i_hint = (
        getattr(experts_mod, "moe_intermediate_size", None)
        or getattr(experts_mod, "intermediate_size", None)
        or getattr(experts_mod, "intermediate_dim", None)
    )
    if i_hint is None and cfg is not None:
        i_hint = getattr(cfg, "moe_intermediate_size", None) or getattr(cfg, "intermediate_size", None)

    # Exact structural check: `[2I, H]` + `[H, I]` and `[H, 2I]` + `[I, H]` are mutually exclusive for all H,I >= 1.
    std_match = gu_shape[1] == dn_shape[0] and gu_shape[0] == 2 * dn_shape[1]
    tr_match = gu_shape[0] == dn_shape[1] and gu_shape[1] == 2 * dn_shape[0]
    if std_match and not tr_match:
        return False
    if tr_match and not std_match:
        return True

    if isinstance(h_hint, int) and isinstance(i_hint, int):
        if gu_shape == (2 * i_hint, h_hint) and dn_shape == (h_hint, i_hint):
            return False
        if gu_shape == (h_hint, 2 * i_hint) and dn_shape == (i_hint, h_hint):
            return True
    if isinstance(h_hint, int):
        if gu_shape[1] == h_hint and dn_shape[0] == h_hint:
            return False
        if gu_shape[0] == h_hint and dn_shape[1] == h_hint:
            return True
    raise ValueError(
        f"cannot orient expert weight shapes gate_up={gu_shape}, down={dn_shape} on {type(experts_mod).__name__}"
    )


def _slice_expert_scale(
    scale: torch.Tensor | float | None,
    e: int,
    num_experts: int,
    *,
    weight_2d_shape: tuple[int, int] | None = None,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor | float | None:
    if scale is None or not isinstance(scale, torch.Tensor):
        return scale
    if scale.ndim == 0 or scale.numel() == 1:
        return scale
    if scale.ndim == 2 and num_experts > 0:
        rows, cols = int(scale.shape[0]), int(scale.shape[1])
        if rows != num_experts and rows % num_experts == 0:
            s0 = rows // num_experts
            return scale[e * s0 : (e + 1) * s0]
        if rows == num_experts and weight_2d_shape is not None:
            m, k = int(weight_2d_shape[0]), int(weight_2d_shape[1])
            if block_size is not None:
                b0, b1 = int(block_size[0]), int(block_size[1])
                if math.ceil(m / b0) == 1 and math.ceil(k / b1) == cols:
                    return scale[e : e + 1]
            if cols != m:
                return scale[e : e + 1]
    if scale.shape[0] == num_experts and scale.ndim in (1, 2, 3):
        return scale[e]
    return scale


def _contiguous_id_slice(expert_ids: list[int]) -> slice | None:
    """Return a zero-copy `slice(e0, e1)` when `expert_ids` is a contiguous ascending range, else `None`."""
    n = len(expert_ids)
    if n == 0:
        return slice(0, 0)
    e0 = int(expert_ids[0])
    if e0 < 0 or int(expert_ids[-1]) - e0 + 1 != n:
        return None
    for i in range(1, n):
        if int(expert_ids[i]) != e0 + i:
            return None
    return slice(e0, e0 + n)


def _select_dim0(t: torch.Tensor, id_slice: slice | None, eids: torch.Tensor | None) -> torch.Tensor:
    if id_slice is not None:
        return t[id_slice]
    assert eids is not None
    return t.index_select(0, eids.to(device=t.device, dtype=torch.long))


def _slice_expert_scale_batch(
    scale: torch.Tensor | float | None,
    expert_ids: torch.Tensor | None,
    num_experts: int,
    *,
    weight_2d_shape: tuple[int, int] | None = None,
    block_size: tuple[int, int] | None = None,
    id_slice: slice | None = None,
) -> torch.Tensor | float | None:
    if scale is None or not isinstance(scale, torch.Tensor):
        return scale
    if scale.ndim == 0 or scale.numel() == 1:
        return scale
    eids = (
        None
        if (id_slice is not None or expert_ids is None)
        else expert_ids.to(device=scale.device, dtype=torch.long)
    )
    if scale.ndim == 2 and num_experts > 0:
        rows, cols = int(scale.shape[0]), int(scale.shape[1])
        if rows != num_experts and rows % num_experts == 0:
            s0 = rows // num_experts
            return _select_dim0(scale.reshape(num_experts, s0, cols), id_slice, eids)
        if rows == num_experts and weight_2d_shape is not None:
            m, k = int(weight_2d_shape[0]), int(weight_2d_shape[1])
            if block_size is not None:
                b0, b1 = int(block_size[0]), int(block_size[1])
                if math.ceil(m / b0) == 1 and math.ceil(k / b1) == cols:
                    return _select_dim0(scale.reshape(num_experts, 1, cols), id_slice, eids)
            if cols != m:
                return _select_dim0(scale.reshape(num_experts, 1, cols), id_slice, eids)
        if rows == num_experts:
            return _select_dim0(scale, id_slice, eids)
        return scale.unsqueeze(0)
    if scale.shape[0] == num_experts and scale.ndim in (1, 3):
        return _select_dim0(scale, id_slice, eids)
    return scale


def _require_moe_fp8_scales(
    experts_mod: nn.Module,
    gu_s: torch.Tensor | None,
    dn_s: torch.Tensor | None,
) -> None:
    if (gu_s is None or dn_s is None) and not getattr(experts_mod, "_qloop_allow_unscaled_fp8", False):
        missing = []
        if gu_s is None:
            missing.append("gate_up_proj")
        if dn_s is None:
            missing.append("down_proj")
        raise RuntimeError(
            f"FP8 experts module {type(experts_mod).__name__} missing scale tensor(s) for {missing} "
            f"({_module_storage_summary(experts_mod)}). Set `_qloop_allow_unscaled_fp8 = True` "
            "only if unscaled float8 is intentional."
        )


def _dequant_single_expert(
    experts_mod: nn.Module,
    e: int,
    dtype: torch.dtype = torch.float32,
    *,
    nvfp4_mode_override: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `(gate_up [2I, H], down [H, I])` in `dtype` for expert `e` without touching other experts."""
    kind = _classify_quant_module(experts_mod)

    if kind == "moe_fp8":
        gu_all = experts_mod.gate_up_proj
        dn_all = experts_mod.down_proj
        n_exp = int(gu_all.shape[0])
        _, gu_s_all = _resolve_moe_fp8_scale(experts_mod, gu_all, role="gu")
        _, dn_s_all = _resolve_moe_fp8_scale(experts_mod, dn_all, role="dn")
        _require_moe_fp8_scales(experts_mod, gu_s_all, dn_s_all)
        bsize = _extract_block_size(experts_mod)
        gu_wshape = (int(gu_all.shape[1]), int(gu_all.shape[2]))
        dn_wshape = (int(dn_all.shape[1]), int(dn_all.shape[2]))
        gu_deq = dequantize_fp8_tensor(
            gu_all[e],
            _slice_expert_scale(gu_s_all, e, n_exp, weight_2d_shape=gu_wshape, block_size=bsize),
            dtype=dtype,
            block_size=bsize,
        )
        dn_deq = dequantize_fp8_tensor(
            dn_all[e],
            _slice_expert_scale(dn_s_all, e, n_exp, weight_2d_shape=dn_wshape, block_size=bsize),
            dtype=dtype,
            block_size=bsize,
        )
        if _is_expert_pair_transposed(
            experts_mod,
            (int(gu_deq.shape[0]), int(gu_deq.shape[1])),
            (int(dn_deq.shape[0]), int(dn_deq.shape[1])),
        ):
            gu_deq = gu_deq.t().contiguous()
            dn_deq = dn_deq.t().contiguous()
        return gu_deq, dn_deq

    if kind == "moe_nvfp4":
        gu_p = getattr(experts_mod, "gate_up_proj_packed", None)
        if not isinstance(gu_p, torch.Tensor):
            gu_p = experts_mod.gate_up_proj
        dn_p = getattr(experts_mod, "down_proj_packed", None)
        if not isinstance(dn_p, torch.Tensor):
            dn_p = experts_mod.down_proj
        n_exp = int(gu_p.shape[0])
        gu_s = experts_mod.gate_up_proj_scale
        dn_s = experts_mod.down_proj_scale
        gu_gs_name, gu_gs = _first_global_scale_attr(
            experts_mod,
            ("gate_up_proj_global_scale", "gate_up_global_scale", "gate_up_proj_scale_2"),
        )
        dn_gs_name, dn_gs = _first_global_scale_attr(
            experts_mod,
            ("down_proj_global_scale", "down_global_scale", "down_proj_scale_2"),
        )
        gsize = int(getattr(experts_mod, "group_size", None) or 16)
        gu_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, gu_gs_name)
        dn_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, dn_gs_name)
        gu_deq = dequantize_nvfp4_tensor(
            gu_p[e],
            _slice_expert_scale(gu_s, e, n_exp),  # type: ignore[arg-type]
            _slice_expert_scale(gu_gs, e, n_exp),
            dtype=dtype,
            group_size=gsize,
            global_scale_mode=gu_mode,
        )
        dn_deq = dequantize_nvfp4_tensor(
            dn_p[e],
            _slice_expert_scale(dn_s, e, n_exp),  # type: ignore[arg-type]
            _slice_expert_scale(dn_gs, e, n_exp),
            dtype=dtype,
            group_size=gsize,
            global_scale_mode=dn_mode,
        )
        if _is_expert_pair_transposed(
            experts_mod,
            (int(gu_deq.shape[0]), int(gu_deq.shape[1])),
            (int(dn_deq.shape[0]), int(dn_deq.shape[1])),
        ):
            gu_deq = gu_deq.t().contiguous()
            dn_deq = dn_deq.t().contiguous()
        return gu_deq, dn_deq

    # ModuleList per-expert layout (`experts_mod[e]` or `experts_mod.experts[e]`)
    mlist: nn.ModuleList | None = None
    if isinstance(experts_mod, nn.ModuleList):
        mlist = experts_mod
    elif isinstance(getattr(experts_mod, "experts", None), nn.ModuleList):
        mlist = experts_mod.experts  # type: ignore[assignment]
    if mlist is not None:
        exp_e = mlist[int(e)]
        if hasattr(exp_e, "gate_proj") and hasattr(exp_e, "up_proj") and hasattr(exp_e, "down_proj"):
            wg = _dequant_linear_weight(exp_e.gate_proj, dtype=dtype)
            wu = _dequant_linear_weight(exp_e.up_proj, dtype=dtype)
            wd = _dequant_linear_weight(exp_e.down_proj, dtype=dtype)
            return torch.cat((wg, wu), dim=0), wd
        if hasattr(exp_e, "gate_up_proj") and hasattr(exp_e, "down_proj"):
            wgu = _dequant_linear_weight(exp_e.gate_up_proj, dtype=dtype)
            wd = _dequant_linear_weight(exp_e.down_proj, dtype=dtype)
            return wgu, wd

    # Plain float fused 3D fallback
    gu_f = getattr(experts_mod, "gate_up_proj", None)
    dn_f = getattr(experts_mod, "down_proj", None)
    if isinstance(gu_f, torch.Tensor) and isinstance(dn_f, torch.Tensor) and gu_f.ndim == 3 and dn_f.ndim == 3:
        gu_e = gu_f[e].to(dtype=dtype)
        dn_e = dn_f[e].to(dtype=dtype)
        if _is_expert_pair_transposed(
            experts_mod,
            (int(gu_e.shape[0]), int(gu_e.shape[1])),
            (int(dn_e.shape[0]), int(dn_e.shape[1])),
        ):
            return gu_e.t().contiguous(), dn_e.t().contiguous()
        return gu_e, dn_e

    raise TypeError(f"unsupported experts module layout on {type(experts_mod).__name__}")


def _num_experts_of(experts_mod: nn.Module) -> int:
    gu_p = getattr(experts_mod, "gate_up_proj_packed", None)
    if isinstance(gu_p, torch.Tensor) and gu_p.ndim == 3:
        return int(gu_p.shape[0])
    gu = getattr(experts_mod, "gate_up_proj", None)
    if isinstance(gu, torch.Tensor) and gu.ndim == 3:
        return int(gu.shape[0])
    if isinstance(experts_mod, nn.ModuleList):
        return len(experts_mod)
    mlist = getattr(experts_mod, "experts", None)
    if isinstance(mlist, nn.ModuleList):
        return len(mlist)
    ne = getattr(experts_mod, "num_experts", None)
    if isinstance(ne, int) and ne > 0:
        return ne
    raise TypeError(f"cannot determine num_experts on {type(experts_mod).__name__}")


def _dequant_experts_chunk(
    experts_mod: nn.Module,
    expert_ids: list[int],
    dtype: torch.dtype = torch.bfloat16,
    *,
    nvfp4_mode_override: str | None = None,
) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor | list[torch.Tensor]]:
    """Batch-dequantize a chunk of `<= _MOE_CHUNK_EXPERTS` active experts `[C, 2I, H]` & `[C, H, I]` in one 3D call."""
    kind = _classify_quant_module(experts_mod)
    id_slice = _contiguous_id_slice(expert_ids)

    if kind == "moe_fp8":
        gu_all = experts_mod.gate_up_proj
        dn_all = experts_mod.down_proj
        n_exp = int(gu_all.shape[0])
        _, gu_s_all = _resolve_moe_fp8_scale(experts_mod, gu_all, role="gu")
        _, dn_s_all = _resolve_moe_fp8_scale(experts_mod, dn_all, role="dn")
        _require_moe_fp8_scales(experts_mod, gu_s_all, dn_s_all)
        bsize = _extract_block_size(experts_mod)
        eids_t = None if id_slice is not None else torch.tensor(expert_ids, device=gu_all.device, dtype=torch.long)
        gu_wshape = (int(gu_all.shape[1]), int(gu_all.shape[2]))
        dn_wshape = (int(dn_all.shape[1]), int(dn_all.shape[2]))
        gu_s_sub = _slice_expert_scale_batch(
            gu_s_all,
            eids_t,
            n_exp,
            weight_2d_shape=gu_wshape,
            block_size=bsize,
            id_slice=id_slice,
        )
        dn_s_sub = _slice_expert_scale_batch(
            dn_s_all,
            eids_t,
            n_exp,
            weight_2d_shape=dn_wshape,
            block_size=bsize,
            id_slice=id_slice,
        )
        try:
            gu_chunk = dequantize_fp8_tensor(
                _select_dim0(gu_all, id_slice, eids_t), gu_s_sub, dtype=dtype, block_size=bsize
            )
            dn_chunk = dequantize_fp8_tensor(
                _select_dim0(dn_all, id_slice, eids_t), dn_s_sub, dtype=dtype, block_size=bsize
            )
            if _is_expert_pair_transposed(
                experts_mod,
                (int(gu_chunk.shape[1]), int(gu_chunk.shape[2])),
                (int(dn_chunk.shape[1]), int(dn_chunk.shape[2])),
            ):
                gu_chunk = gu_chunk.transpose(1, 2).contiguous()
                dn_chunk = dn_chunk.transpose(1, 2).contiguous()
            return gu_chunk, dn_chunk
        except ValueError:
            pass

    elif kind == "moe_nvfp4":
        gu_p = getattr(experts_mod, "gate_up_proj_packed", None)
        if not isinstance(gu_p, torch.Tensor):
            gu_p = experts_mod.gate_up_proj
        dn_p = getattr(experts_mod, "down_proj_packed", None)
        if not isinstance(dn_p, torch.Tensor):
            dn_p = experts_mod.down_proj
        n_exp = int(gu_p.shape[0])
        eids_t = None if id_slice is not None else torch.tensor(expert_ids, device=gu_p.device, dtype=torch.long)
        gu_s = experts_mod.gate_up_proj_scale
        dn_s = experts_mod.down_proj_scale
        gu_gs_name, gu_gs = _first_global_scale_attr(
            experts_mod,
            ("gate_up_proj_global_scale", "gate_up_global_scale", "gate_up_proj_scale_2"),
        )
        dn_gs_name, dn_gs = _first_global_scale_attr(
            experts_mod,
            ("down_proj_global_scale", "down_global_scale", "down_proj_scale_2"),
        )
        gsize = int(getattr(experts_mod, "group_size", None) or 16)
        gu_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, gu_gs_name)
        dn_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, dn_gs_name)
        gu_s_sub = _slice_expert_scale_batch(gu_s, eids_t, n_exp, id_slice=id_slice)
        dn_s_sub = _slice_expert_scale_batch(dn_s, eids_t, n_exp, id_slice=id_slice)
        gu_gs_sub = _slice_expert_scale_batch(gu_gs, eids_t, n_exp, id_slice=id_slice)
        dn_gs_sub = _slice_expert_scale_batch(dn_gs, eids_t, n_exp, id_slice=id_slice)
        try:
            gu_chunk = dequantize_nvfp4_tensor(
                _select_dim0(gu_p, id_slice, eids_t),
                gu_s_sub,  # type: ignore[arg-type]
                gu_gs_sub,
                dtype=dtype,
                group_size=gsize,
                global_scale_mode=gu_mode,
            )
            dn_chunk = dequantize_nvfp4_tensor(
                _select_dim0(dn_p, id_slice, eids_t),
                dn_s_sub,  # type: ignore[arg-type]
                dn_gs_sub,
                dtype=dtype,
                group_size=gsize,
                global_scale_mode=dn_mode,
            )
            if _is_expert_pair_transposed(
                experts_mod,
                (int(gu_chunk.shape[1]), int(gu_chunk.shape[2])),
                (int(dn_chunk.shape[1]), int(dn_chunk.shape[2])),
            ):
                gu_chunk = gu_chunk.transpose(1, 2).contiguous()
                dn_chunk = dn_chunk.transpose(1, 2).contiguous()
            return gu_chunk, dn_chunk
        except ValueError:
            pass

    elif kind is None:
        gu_f = getattr(experts_mod, "gate_up_proj", None)
        dn_f = getattr(experts_mod, "down_proj", None)
        if (
            isinstance(gu_f, torch.Tensor)
            and isinstance(dn_f, torch.Tensor)
            and gu_f.ndim == 3
            and dn_f.ndim == 3
            and gu_f.is_floating_point()
            and dn_f.is_floating_point()
            and gu_f.dtype not in FP8_DTYPES
            and dn_f.dtype not in FP8_DTYPES
        ):
            eids_t = None if id_slice is not None else torch.tensor(expert_ids, device=gu_f.device, dtype=torch.long)
            gu_chunk = _select_dim0(gu_f, id_slice, eids_t).to(dtype=dtype)
            dn_chunk = _select_dim0(dn_f, id_slice, eids_t).to(dtype=dtype)
            if _is_expert_pair_transposed(
                experts_mod,
                (int(gu_chunk.shape[1]), int(gu_chunk.shape[2])),
                (int(dn_chunk.shape[1]), int(dn_chunk.shape[2])),
            ):
                gu_chunk = gu_chunk.transpose(1, 2).contiguous()
                dn_chunk = dn_chunk.transpose(1, 2).contiguous()
            return gu_chunk, dn_chunk

    gu_list: list[torch.Tensor] = []
    dn_list: list[torch.Tensor] = []
    for eid in expert_ids:
        gu_e, dn_e = _dequant_single_expert(
            experts_mod,
            eid,
            dtype=dtype,
            nvfp4_mode_override=nvfp4_mode_override,
        )
        gu_list.append(gu_e)
        dn_list.append(dn_e)
    return gu_list, dn_list


def auto_dequant_expert_fn(experts_mod: nn.Module, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(gate_up [2I, H], down [H, I])` in `torch.float32` for single expert `e`."""
    return _dequant_single_expert(experts_mod, int(e), dtype=torch.float32)


# ============================================================================ zero-persistent-VRAM autograd functions


def _any_tensor_requires_grad(args: Any, kwargs: Any) -> bool:
    for item in args:
        if isinstance(item, torch.Tensor) and item.requires_grad:
            return True
        if isinstance(item, (tuple, list)) and _any_tensor_requires_grad(item, ()):
            return True
    if isinstance(kwargs, dict):
        for item in kwargs.values():
            if isinstance(item, torch.Tensor) and item.requires_grad:
                return True
            if isinstance(item, (tuple, list)) and _any_tensor_requires_grad(item, ()):
                return True
    return False


class _QuantLinearAutogradFn(torch.autograd.Function):
    """Memory-zero 2D quantized Linear autograd: saves NO weights and NO activations for frozen W."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        mod: nn.Module,
    ) -> torch.Tensor:
        ctx.mod = mod
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        b_cast = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
        if _classify_quant_module(mod) is None:
            w_plain = getattr(mod, "weight", None)
            if isinstance(w_plain, torch.Tensor) and w_plain.ndim == 2:
                return F.linear(x, w_plain.to(device=x.device, dtype=x.dtype), b_cast)
        w_deq = _dequant_linear_weight(mod, dtype=x.dtype).to(device=x.device)
        out = F.linear(x, w_deq, b_cast)
        del w_deq
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            if _classify_quant_module(ctx.mod) is None:
                w_plain = getattr(ctx.mod, "weight", None)
                if isinstance(w_plain, torch.Tensor) and w_plain.ndim == 2:
                    grad_x = torch.matmul(grad_out, w_plain.to(device=grad_out.device, dtype=grad_out.dtype))
            if grad_x is None:
                w_deq = _dequant_linear_weight(ctx.mod, dtype=grad_out.dtype).to(device=grad_out.device)
                grad_x = torch.matmul(grad_out, w_deq)
                del w_deq

        grad_bias: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            grad_bias = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0).to(dtype=ctx.bias_dtype)
        return grad_x, grad_bias, None


def _in_backward() -> bool:
    """Return `True` when currently executing inside an autograd backward pass (e.g. checkpoint recompute)."""
    fn = getattr(torch._C, "_current_graph_task_id", None)
    return bool(fn is not None and fn() != -1)


def _is_standard_silu(act_fn: Any) -> bool:
    """Return `True` when `act_fn` is standard SiLU (`None`, `F.silu`, `nn.SiLU`, HF `SiLUActivation`)."""
    if act_fn is None or act_fn is F.silu:
        return True
    if isinstance(act_fn, nn.SiLU):
        return True
    cls_name = type(act_fn).__name__
    if cls_name in ("SiLUActivation", "PyTorchSiLUActivation"):
        return True
    fn_name = getattr(act_fn, "__name__", None)
    return bool(fn_name == "silu" and str(getattr(act_fn, "__module__", "")).startswith("torch"))


def _swiglu_backward_from_gate_up(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_mid: torch.Tensor,
) -> torch.Tensor:
    """Analytic backward of `mid = silu(gate) * up`, returning `cat((d_gate, d_up), dim=-1)`."""
    out_dt = grad_mid.dtype
    if out_dt in (torch.bfloat16, torch.float16) or gate.dtype in (torch.bfloat16, torch.float16):
        gf = gate.float()
        sig_f = torch.sigmoid(gf)
        silu_g = (gf * sig_f).to(out_dt)
        dsilu_f = sig_f * (1.0 + gf * (1.0 - sig_f))
        d_up = grad_mid * silu_g
        d_gate = (grad_mid.float() * up.float() * dsilu_f).to(out_dt)
    else:
        g_dt = gate.to(out_dt)
        u_dt = up.to(out_dt)
        sig = torch.sigmoid(g_dt)
        silu_g = g_dt * sig
        d_up = grad_mid * silu_g
        d_gate = grad_mid * u_dt * (sig * (1.0 + g_dt * (1.0 - sig)))
    return torch.cat((d_gate, d_up), dim=-1)


def _maybe_triton_swiglu_backward(
    gu_out: torch.Tensor,
    grad_mid: torch.Tensor,
) -> torch.Tensor | None:
    """Single-pass CUDA Triton fused SwiGLU backward writing `grad_gu [..., 2I]` directly."""
    if (
        not _HAS_TRITON
        or not gu_out.is_cuda
        or not grad_mid.is_cuda
        or gu_out.device != grad_mid.device
        or gu_out.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or grad_mid.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or gu_out.ndim < 1
        or gu_out.shape[:-1] != grad_mid.shape[:-1]
    ):
        return None
    i_dim = int(grad_mid.shape[-1])
    if int(gu_out.shape[-1]) != 2 * i_dim:
        return None
    if grad_mid.numel() == 0 or i_dim == 0:
        return torch.empty(gu_out.shape, device=grad_mid.device, dtype=grad_mid.dtype)

    n_rows = int(grad_mid.numel() // i_dim)
    gu_c = gu_out.contiguous()
    gm_c = grad_mid.contiguous()
    out = torch.empty(gu_c.shape, device=gm_c.device, dtype=gm_c.dtype)

    block_i = min(1024, max(32, triton.next_power_of_2(i_dim)))
    grid = (n_rows, (i_dim + block_i - 1) // block_i)
    _swiglu_bwd_fused_kernel[grid](
        gu_c,
        gm_c,
        out,
        i_dim,
        2 * i_dim,
        i_dim,
        2 * i_dim,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out


def _swiglu_backward_analytic(gu_out: torch.Tensor, grad_mid: torch.Tensor) -> torch.Tensor:
    """Analytic SwiGLU backward from fused `gu_out` (`[..., 2I]`) and `grad_mid` (`[..., I]`)."""
    fused = _maybe_triton_swiglu_backward(gu_out, grad_mid)
    if fused is not None:
        return fused
    gate, up = gu_out.chunk(2, dim=-1)
    return _swiglu_backward_from_gate_up(gate, up, grad_mid)


def _warn_grouped_mm_fallback_once(where: str, exc: BaseException) -> None:
    """Log a one-time warning when `torch._grouped_mm` raises at runtime so fallback is never silent."""
    key = (where, type(exc).__name__)
    if key in _GROUPED_MM_RUNTIME_WARNED:
        return
    _GROUPED_MM_RUNTIME_WARNED.add(key)
    log.warning(
        "torch._grouped_mm failed at runtime in %s (%s: %s); falling back cleanly.",
        where,
        type(exc).__name__,
        exc,
    )


def _probe_grouped_mm_zero_len(gmm: Any, device: torch.device, dtype: torch.dtype) -> bool:
    """Probe whether `gmm` safely handles empty/zero-length expert groups (`offs = [0, 2, 2, 4]`)."""
    try:
        with torch.inference_mode(False), torch.no_grad():
            a_p = torch.zeros((4, 16), device=device, dtype=dtype)
            b_z = torch.zeros((4, 16, 16), device=device, dtype=dtype)
            offs_z = torch.tensor([0, 2, 2, 4], device=device, dtype=torch.int32)
            yz1 = gmm(a_p, b_z, offs=offs_z)
            yz2 = gmm(a_p, b_z.transpose(1, 2), offs=offs_z)
            return bool(
                isinstance(yz1, torch.Tensor)
                and isinstance(yz2, torch.Tensor)
                and tuple(yz1.shape) == (4, 16)
                and tuple(yz2.shape) == (4, 16)
                and yz1.dtype == dtype
                and yz2.dtype == dtype
            )
    except Exception:
        return False


def _supports_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Probe once per `(fn, device, dtype)` whether `torch._grouped_mm(a_2d, b_3d, offs)` works.

    Also probes zero-length groups (`offs = [0, 2, 2, 4]` on 4 experts) and caches the result
    for `_supports_grouped_mm_zero_len(device, dtype)`.
    """
    gmm = getattr(torch, "_grouped_mm", None)
    if gmm is None or not callable(gmm) or device.type == "meta":
        return False
    cache_key = (gmm, str(device), dtype)
    cached = _GROUPED_MM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ok = False
    try:
        with torch.inference_mode(False), torch.no_grad():
            a_p = torch.zeros((4, 16), device=device, dtype=dtype)
            b_p = torch.zeros((2, 16, 16), device=device, dtype=dtype)
            offs_p = torch.tensor([2, 4], device=device, dtype=torch.int32)
            y1 = gmm(a_p, b_p, offs=offs_p)
            y2 = gmm(a_p, b_p.transpose(1, 2), offs=offs_p)
            ok = (
                isinstance(y1, torch.Tensor)
                and isinstance(y2, torch.Tensor)
                and tuple(y1.shape) == (4, 16)
                and tuple(y2.shape) == (4, 16)
                and y1.dtype == dtype
                and y2.dtype == dtype
            )
    except Exception:
        ok = False
    ok_zero = _probe_grouped_mm_zero_len(gmm, device, dtype) if ok else False
    _GROUPED_MM_CACHE[cache_key] = ok
    _GROUPED_MM_ZERO_LEN_CACHE[cache_key] = ok_zero
    return ok


def _supports_grouped_mm_zero_len(device: torch.device, dtype: torch.dtype) -> bool:
    """Return `True` when `torch._grouped_mm` safely handles empty/zero-length expert groups."""
    if not _supports_grouped_mm(device, dtype):
        return False
    gmm = getattr(torch, "_grouped_mm", None)
    if gmm is None or not callable(gmm) or device.type == "meta":
        return False
    cache_key = (gmm, str(device), dtype)
    cached = _GROUPED_MM_ZERO_LEN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ok_zero = _probe_grouped_mm_zero_len(gmm, device, dtype)
    _GROUPED_MM_ZERO_LEN_CACHE[cache_key] = ok_zero
    return ok_zero


def _should_use_padded_bmm(
    chunk_spans: list[tuple[int, int, int]],
    m_chunk: int,
) -> tuple[bool, int]:
    c_len = len(chunk_spans)
    if c_len < _MOE_PADDED_BMM_MIN_EXPERTS or m_chunk <= 0:
        return False, 0
    max_cnt = max(cnt for _eid, _off, cnt in chunk_spans)
    if max_cnt <= 0:
        return False, 0
    pad_rows = c_len * max_cnt
    if pad_rows > _MOE_PADDED_BMM_MAX_ROWS:
        return False, max_cnt
    return (m_chunk >= _MOE_PADDED_BMM_MIN_FILL * pad_rows), max_cnt


def _build_chunk_pad_positions(
    chunk_spans: list[tuple[int, int, int]],
    m_chunk: int,
    max_cnt: int,
    device: torch.device,
) -> torch.Tensor:
    counts: list[int] = []
    shifts: list[int] = []
    acc = 0
    for g_idx, (_eid, _off, cnt) in enumerate(chunk_spans):
        counts.append(cnt)
        shifts.append(g_idx * max_cnt - acc)
        acc += cnt
    cnts_t = torch.tensor(counts, device=device, dtype=torch.long)
    shift_t = torch.tensor(shifts, device=device, dtype=torch.long)
    return torch.arange(m_chunk, device=device, dtype=torch.long) + torch.repeat_interleave(
        shift_t,
        cnts_t,
        output_size=m_chunk,
    )


def _moe_chunk_forward_silu(
    x_sub: torch.Tensor,
    gu_chunk: torch.Tensor | list[torch.Tensor],
    dn_chunk: torch.Tensor | list[torch.Tensor],
    chunk_spans: list[tuple[int, int, int]],
    c_start: int,
    *,
    need_y: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `(gu_sub [M_c, 2I], y_sub [M_c, H] | None)` via `_grouped_mm`, padded `bmm`, or `linear`."""
    is_3d = (
        isinstance(gu_chunk, torch.Tensor)
        and isinstance(dn_chunk, torch.Tensor)
        and gu_chunk.ndim == 3
        and dn_chunk.ndim == 3
    )
    if is_3d and _supports_grouped_mm(x_sub.device, x_sub.dtype) and int(x_sub.shape[0]) <= 2_147_483_647:
        gmm = getattr(torch, "_grouped_mm", None)
        if gmm is not None:
            try:
                assert isinstance(gu_chunk, torch.Tensor) and isinstance(dn_chunk, torch.Tensor)
                gu_c = gu_chunk.to(device=x_sub.device, dtype=x_sub.dtype)
                offs = torch.tensor(
                    [off + cnt - c_start for _eid, off, cnt in chunk_spans],
                    device=x_sub.device,
                    dtype=torch.int32,
                )
                gu_sub = gmm(x_sub.contiguous(), gu_c.transpose(1, 2), offs=offs)
                if not need_y:
                    return gu_sub, None
                dn_c = dn_chunk.to(device=x_sub.device, dtype=x_sub.dtype)
                gate, up = gu_sub.chunk(2, dim=-1)
                mid_sub = (F.silu(gate) * up).contiguous()
                y_sub = gmm(mid_sub, dn_c.transpose(1, 2), offs=offs)
                return gu_sub, y_sub
            except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
                _warn_grouped_mm_fallback_once("_moe_chunk_forward_silu", exc)

    if is_3d:
        use_bmm, max_cnt = _should_use_padded_bmm(chunk_spans, int(x_sub.shape[0]))
        if use_bmm:
            assert isinstance(gu_chunk, torch.Tensor) and isinstance(dn_chunk, torch.Tensor)
            c_len = len(chunk_spans)
            m_chunk, h_dim = int(x_sub.shape[0]), int(x_sub.shape[1])
            gu_c = gu_chunk.to(device=x_sub.device, dtype=x_sub.dtype)
            two_i = int(gu_c.shape[1])
            pad_pos = _build_chunk_pad_positions(chunk_spans, m_chunk, max_cnt, x_sub.device)
            x_pad = x_sub.new_zeros((c_len * max_cnt, h_dim))
            x_pad.index_copy_(0, pad_pos, x_sub)
            gu_pad = torch.bmm(x_pad.view(c_len, max_cnt, h_dim), gu_c.transpose(1, 2))
            gu_sub = gu_pad.reshape(c_len * max_cnt, two_i).index_select(0, pad_pos)
            del x_pad, gu_pad
            if not need_y:
                return gu_sub, None
            dn_c = dn_chunk.to(device=x_sub.device, dtype=x_sub.dtype)
            gate, up = gu_sub.chunk(2, dim=-1)
            mid_sub = F.silu(gate) * up
            i_dim = int(mid_sub.shape[1])
            mid_pad = mid_sub.new_zeros((c_len * max_cnt, i_dim))
            mid_pad.index_copy_(0, pad_pos, mid_sub)
            y_pad = torch.bmm(mid_pad.view(c_len, max_cnt, i_dim), dn_c.transpose(1, 2))
            y_sub = y_pad.reshape(c_len * max_cnt, h_dim).index_select(0, pad_pos)
            del mid_sub, mid_pad, y_pad
            return gu_sub, y_sub

    gu_parts: list[torch.Tensor] = []
    for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
        rel = off - c_start
        gu_e = gu_chunk[local_i].to(device=x_sub.device, dtype=x_sub.dtype)
        gu_parts.append(F.linear(x_sub[rel : rel + cnt], gu_e))
    gu_sub = gu_parts[0] if len(gu_parts) == 1 else torch.cat(gu_parts, dim=0)
    del gu_parts
    if not need_y:
        return gu_sub, None
    gate, up = gu_sub.chunk(2, dim=-1)
    mid_sub = F.silu(gate) * up
    y_parts: list[torch.Tensor] = []
    for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
        rel = off - c_start
        dn_e = dn_chunk[local_i].to(device=x_sub.device, dtype=x_sub.dtype)
        y_parts.append(F.linear(mid_sub[rel : rel + cnt], dn_e))
    y_sub = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=0)
    del mid_sub, y_parts
    return gu_sub, y_sub


def _moe_chunk_backward_dx(
    gu_sub: torch.Tensor,
    grad_y_sub: torch.Tensor,
    gu_chunk: torch.Tensor | list[torch.Tensor],
    dn_chunk: torch.Tensor | list[torch.Tensor],
    chunk_spans: list[tuple[int, int, int]],
    c_start: int,
) -> torch.Tensor:
    """Analytic chunk backward `dL/dx_sub` via `_grouped_mm`, padded `bmm`, or per-expert `matmul`."""
    is_3d = (
        isinstance(gu_chunk, torch.Tensor)
        and isinstance(dn_chunk, torch.Tensor)
        and gu_chunk.ndim == 3
        and dn_chunk.ndim == 3
    )
    if (
        is_3d
        and _supports_grouped_mm(grad_y_sub.device, grad_y_sub.dtype)
        and int(grad_y_sub.shape[0]) <= 2_147_483_647
    ):
        gmm = getattr(torch, "_grouped_mm", None)
        if gmm is not None:
            try:
                assert isinstance(gu_chunk, torch.Tensor) and isinstance(dn_chunk, torch.Tensor)
                gu_c = gu_chunk.to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
                dn_c = dn_chunk.to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
                offs = torch.tensor(
                    [off + cnt - c_start for _eid, off, cnt in chunk_spans],
                    device=grad_y_sub.device,
                    dtype=torch.int32,
                )
                grad_mid_sub = gmm(grad_y_sub.contiguous(), dn_c, offs=offs)
                grad_gu_sub = _swiglu_backward_analytic(gu_sub, grad_mid_sub)
                grad_x_sub = gmm(grad_gu_sub.contiguous(), gu_c, offs=offs)
                return grad_x_sub
            except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
                _warn_grouped_mm_fallback_once("_moe_chunk_backward_dx", exc)

    if is_3d:
        use_bmm, max_cnt = _should_use_padded_bmm(chunk_spans, int(grad_y_sub.shape[0]))
        if use_bmm:
            assert isinstance(gu_chunk, torch.Tensor) and isinstance(dn_chunk, torch.Tensor)
            c_len = len(chunk_spans)
            m_chunk, h_dim = int(grad_y_sub.shape[0]), int(grad_y_sub.shape[1])
            gu_c = gu_chunk.to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
            dn_c = dn_chunk.to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
            i_dim = int(dn_c.shape[2])
            pad_pos = _build_chunk_pad_positions(chunk_spans, m_chunk, max_cnt, grad_y_sub.device)
            gy_pad = grad_y_sub.new_zeros((c_len * max_cnt, h_dim))
            gy_pad.index_copy_(0, pad_pos, grad_y_sub)
            gm_pad = torch.bmm(gy_pad.view(c_len, max_cnt, h_dim), dn_c)
            grad_mid_sub = gm_pad.reshape(c_len * max_cnt, i_dim).index_select(0, pad_pos)
            del gy_pad, gm_pad
            grad_gu_sub = _swiglu_backward_analytic(gu_sub, grad_mid_sub)
            del grad_mid_sub
            two_i = int(grad_gu_sub.shape[1])
            ggu_pad = grad_gu_sub.new_zeros((c_len * max_cnt, two_i))
            ggu_pad.index_copy_(0, pad_pos, grad_gu_sub)
            del grad_gu_sub
            gx_pad = torch.bmm(ggu_pad.view(c_len, max_cnt, two_i), gu_c)
            grad_x_sub = gx_pad.reshape(c_len * max_cnt, h_dim).index_select(0, pad_pos)
            del ggu_pad, gx_pad
            return grad_x_sub

    gm_parts: list[torch.Tensor] = []
    for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
        rel = off - c_start
        dn_e = dn_chunk[local_i].to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
        gm_parts.append(torch.matmul(grad_y_sub[rel : rel + cnt], dn_e))
    grad_mid_sub = gm_parts[0] if len(gm_parts) == 1 else torch.cat(gm_parts, dim=0)
    del gm_parts
    grad_gu_sub = _swiglu_backward_analytic(gu_sub, grad_mid_sub)
    del grad_mid_sub
    gx_parts: list[torch.Tensor] = []
    for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
        rel = off - c_start
        gu_e = gu_chunk[local_i].to(device=grad_y_sub.device, dtype=grad_y_sub.dtype)
        gx_parts.append(torch.matmul(grad_gu_sub[rel : rel + cnt], gu_e))
    grad_x_sub = gx_parts[0] if len(gx_parts) == 1 else torch.cat(gx_parts, dim=0)
    del grad_gu_sub, gx_parts
    return grad_x_sub


class _QuantSwiGLUExpertFn(torch.autograd.Function):
    """Single-expert transient SwiGLU autograd (analytic backward; saves neither W nor `[M_e, 2I]` mid)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_e: torch.Tensor,
        w_e: torch.Tensor,
        experts_mod: nn.Module,
        expert_idx: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_e.detach(), w_e.detach())
        ctx.experts_mod = experts_mod
        ctx.expert_idx = int(expert_idx)
        gu_e, dn_e = _dequant_single_expert(experts_mod, int(expert_idx), dtype=x_e.dtype)
        gu_e = gu_e.to(device=x_e.device, dtype=x_e.dtype)
        dn_e = dn_e.to(device=x_e.device, dtype=x_e.dtype)
        gate, up = F.linear(x_e, gu_e).chunk(2, dim=-1)
        act_fn = getattr(experts_mod, "act_fn", None) or F.silu
        mid = (F.silu(gate) * up) if _is_standard_silu(act_fn) else (act_fn(gate) * up)
        y_e = F.linear(mid, dn_e)
        out_e = y_e * w_e.unsqueeze(-1).to(device=y_e.device, dtype=y_e.dtype)
        del gu_e, dn_e, gate, up, mid, y_e
        return out_e

    @staticmethod
    def backward(ctx: Any, grad_out_e: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        x_e_saved, w_e_saved = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None

        gu_e, dn_e = _dequant_single_expert(ctx.experts_mod, ctx.expert_idx, dtype=x_e_saved.dtype)
        gu_e = gu_e.to(device=x_e_saved.device, dtype=x_e_saved.dtype)
        dn_e = dn_e.to(device=x_e_saved.device, dtype=x_e_saved.dtype)
        act_fn = getattr(ctx.experts_mod, "act_fn", None) or F.silu
        acc_dt = (
            torch.float64
            if torch.float64 in (x_e_saved.dtype, w_e_saved.dtype)
            else torch.float32
        )

        if _is_standard_silu(act_fn):
            gate, up = F.linear(x_e_saved, gu_e).chunk(2, dim=-1)
            grad_we: torch.Tensor | None = None
            if need_w:
                y_det = F.linear(F.silu(gate) * up, dn_e)
                grad_we = (grad_out_e.to(acc_dt) * y_det.to(acc_dt)).sum(dim=-1).to(w_e_saved.dtype)
                del y_det
            grad_xe: torch.Tensor | None = None
            if need_x:
                grad_y = grad_out_e.to(device=x_e_saved.device, dtype=x_e_saved.dtype) * w_e_saved.unsqueeze(-1).to(
                    device=x_e_saved.device,
                    dtype=x_e_saved.dtype,
                )
                grad_mid = torch.matmul(grad_y, dn_e)
                grad_gu = _swiglu_backward_from_gate_up(gate, up, grad_mid)
                grad_xe = torch.matmul(grad_gu, gu_e).to(x_e_saved.dtype)
                del grad_y, grad_mid, grad_gu
            del gu_e, dn_e, gate, up
            return grad_xe, grad_we, None, None

        # Clean fallback solely for exotic non-SiLU custom activation callables
        grad_xe_fb: torch.Tensor | None = None
        if need_x:
            with torch.enable_grad():
                xe = x_e_saved.detach().requires_grad_(True)
                gate, up = F.linear(xe, gu_e).chunk(2, dim=-1)
                y_e = F.linear(act_fn(gate) * up, dn_e)
                grad_y = grad_out_e.to(y_e.dtype) * w_e_saved.unsqueeze(-1).to(y_e.dtype)
                grad_xe_fb = torch.autograd.grad(y_e, xe, grad_y, retain_graph=False)[0].to(x_e_saved.dtype)
                y_det = y_e.detach()
        else:
            gate, up = F.linear(x_e_saved, gu_e).chunk(2, dim=-1)
            y_det = F.linear(act_fn(gate) * up, dn_e)

        grad_we_fb: torch.Tensor | None = None
        if need_w:
            grad_we_fb = (grad_out_e.to(acc_dt) * y_det.to(acc_dt)).sum(dim=-1).to(w_e_saved.dtype)
        del gu_e, dn_e, gate, up, y_det
        return grad_xe_fb, grad_we_fb, None, None


def _build_moe_dispatch_plan(
    top_k_index: torch.Tensor,
    n_exp: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
    """Single-sync GPU `sort` + `bincount` MoE dispatch plan (`0` `.nonzero()`, `0` `.item()` loops)."""
    k_slots = int(top_k_index.shape[1]) if top_k_index.ndim >= 2 else 1
    flat_idx = top_k_index.reshape(-1).long()
    if flat_idx.numel() == 0 or k_slots <= 0 or n_exp <= 0:
        empty = flat_idx[:0]
        return empty, empty, empty, []

    valid = (flat_idx >= 0) & (flat_idx < n_exp)
    safe_idx = torch.where(valid, flat_idx, flat_idx.new_full((), n_exp))
    sorted_e, perm = safe_idx.sort(dim=0, stable=True)
    counts = torch.bincount(sorted_e, minlength=n_exp + 1)
    counts_cpu: list[int] = counts.tolist()

    active_spans: list[tuple[int, int, int]] = []
    offset = 0
    for eid in range(n_exp):
        cnt = int(counts_cpu[eid])
        if cnt > 0:
            active_spans.append((eid, offset, cnt))
            offset += cnt

    perm_valid = perm[:offset]
    tok_valid = torch.div(perm_valid, k_slots, rounding_mode="floor")
    slot_valid = perm_valid % k_slots
    return perm_valid, tok_valid, slot_valid, active_spans


def _has_stacked_3d_experts(experts_mod: nn.Module) -> bool:
    """Return `True` when `experts_mod` stores weights as stacked 3D `[E, ...]` tensors."""
    kind = _classify_quant_module(experts_mod)
    if kind in ("moe_fp8", "moe_nvfp4"):
        return True
    if kind is None:
        gu = getattr(experts_mod, "gate_up_proj", None)
        dn = getattr(experts_mod, "down_proj", None)
        if (
            isinstance(gu, torch.Tensor)
            and isinstance(dn, torch.Tensor)
            and gu.ndim == 3
            and dn.ndim == 3
            and gu.is_floating_point()
            and dn.is_floating_point()
        ):
            return True
    return False


def _should_retain_recompute_weights(device: torch.device) -> bool:
    """Return `True` if transient single-layer `(gu_w, dn_w)` can be kept across recompute -> backward."""
    if device.type != "cuda":
        return True
    if not torch.cuda.is_available():
        return False
    try:
        free_b, _total_b = torch.cuda.mem_get_info(device)
        cached_free = max(
            0,
            int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
        )
        return (int(free_b) + cached_free) >= _MOE_RECOMP_WEIGHT_MIN_FREE_BYTES
    except Exception:
        return False


# ============================================================================ Wave 2: Triton W4A16/W8A16/W8A8 MoE GEMM


class _W2NVFP4ProjSpec(NamedTuple):
    u8: torch.Tensor
    scale: torch.Tensor
    gs_t: torch.Tensor
    gs_mode: int
    is_divisor: bool
    n_exp: int
    n_dim: int
    k_dim: int
    k_bytes: int
    k_groups: int


class _W2FP8ProjSpec(NamedTuple):
    w: torch.Tensor
    s_c: torch.Tensor
    stride_se: int
    stride_sn: int
    s0: int
    s1: int
    bm: int
    bn: int
    n_exp: int
    n_dim: int
    k_dim: int


class _W2TritonMoESpec(NamedTuple):
    kind: str
    gu: _W2NVFP4ProjSpec | _W2FP8ProjSpec
    dn: _W2NVFP4ProjSpec | _W2FP8ProjSpec
    n_exp: int


def _parse_w2_env_toggle(env_name: str, default: str = "auto") -> str:
    raw = os.environ.get(env_name, default)
    val = str(raw).strip().lower()
    if val in ("0", "false", "off", "no"):
        return "0"
    if val in ("1", "true", "on", "yes"):
        return "1"
    return "auto"


def _get_cuda_cc(device: torch.device) -> tuple[int, int] | None:
    if device.type != "cuda":
        return None
    get_cap = getattr(torch.cuda, "get_device_capability", None)
    if not callable(get_cap):
        return None
    dev_idx = -1 if device.index is None else int(device.index)
    cache_key = (get_cap, dev_idx)
    cached = _W2_CUDA_CC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        major, minor = get_cap(device)
        cc = (int(major), int(minor))
    except Exception:
        return None
    _W2_CUDA_CC_CACHE[cache_key] = cc
    return cc


def _w2_triton_moe_enabled(device: torch.device) -> bool:
    """Return `True` if Wave 2 fused Triton grouped MoE GEMM is enabled for `device`."""
    if _parse_w2_env_toggle("QLOOP_W2_TRITON_MOE", "auto") == "0":
        return False
    return bool(_HAS_TRITON and device.type == "cuda")


def _w2_nvfp4_auto_max_ntok() -> int:
    """Return max routed token-slots (`N_tok`) for NVFP4 `auto` Triton W4A16 dispatch.

    Empirically calibrated on Blackwell `sm_120`: NVFP4 `W4A16` is `5.8x-8.5x` faster than Wave 1
    `_grouped_mm` across decode/RL batches (`N_tok <= 16384`), while giant dense training batches
    (`N_tok > 16384`) run faster via cuBLAS `_grouped_mm`. Override via integer env var
    `QLOOP_W2_NVFP4_MAX_NTOK`, or force `W4A16` at all sizes with `QLOOP_W2_TRITON_MOE=1`.
    """
    raw = os.environ.get("QLOOP_W2_NVFP4_MAX_NTOK")
    if raw is None:
        return _W2_NVFP4_AUTO_MAX_NTOK
    val = str(raw).strip()
    if not val:
        return _W2_NVFP4_AUTO_MAX_NTOK
    try:
        return max(0, int(val))
    except ValueError:
        return _W2_NVFP4_AUTO_MAX_NTOK


def _w2_nvfp4_exceeds_auto_crossover(spec: _W2TritonMoESpec, n_total: int) -> bool:
    """Return `True` when `auto` mode should hand large NVFP4 batches to Wave 1 `_grouped_mm`."""
    return (
        spec.kind == "moe_nvfp4"
        and _parse_w2_env_toggle("QLOOP_W2_TRITON_MOE", "auto") == "auto"
        and n_total > _w2_nvfp4_auto_max_ntok()
    )


def _w2_triton_w8a8_eligible(
    device: torch.device,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    n_tok: int,
    n_dim: int,
    k_dim: int,
    s0: int,
    s1: int,
    bm: int,
    bn: int,
    *,
    force_w8a16: bool = False,
    force_w8a8: bool = False,
) -> bool:
    """Return `True` if blockwise `[128, 128]` W8A8 FP8 Tensor-Core GEMM should run."""
    if force_w8a16:
        return False
    if x_dtype != torch.bfloat16:
        return False
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    if fp8_e4m3 is None or w_dtype != fp8_e4m3:
        return False
    if bm != 128 or bn != 128:
        return False
    if n_dim <= 0 or k_dim <= 0 or (n_dim % 128 != 0) or (k_dim % 128 != 0):
        return False
    if s0 != (n_dim // 128) or s1 != (k_dim // 128):
        return False
    mode = "1" if force_w8a8 else _parse_w2_env_toggle("QLOOP_W2_TRITON_W8A8", "auto")
    if mode == "0":
        return False
    if mode == "auto" and n_tok < _W2_TRITON_W8A8_MIN_TOKENS:
        return False
    cc = _get_cuda_cc(device)
    return bool(cc is not None and cc >= (8, 9))


def _warn_triton_moe_fallback_once(where: str, exc: BaseException) -> None:
    """Log a one-time warning when a Wave 2 Triton MoE kernel fails at runtime."""
    key = (where, type(exc).__name__)
    if key in _W2_TRITON_MOE_RUNTIME_WARNED:
        return
    _W2_TRITON_MOE_RUNTIME_WARNED.add(key)
    log.warning(
        "Wave 2 Triton grouped MoE kernel failed in %s (%s: %s); falling back cleanly.",
        where,
        type(exc).__name__,
        exc,
    )


def _w2_triton_moe_launch_cfg(
    n_tok: int,
    n_exp: int,
    *,
    w8a8: bool = False,
    is_bwd: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Return `(block_m, block_n, block_k, grid_z, num_warps, num_stages)` sized for `sm_120` (<=99 KB SMEM)."""
    e_safe = max(int(n_exp), 1)
    m_safe = max(int(n_tok), 1)
    if w8a8:
        block_m = 64
        block_n = 128 if is_bwd else 64
        block_k = 64 if is_bwd else 128
        max_m_tiles = (m_safe + block_m - 1) // block_m
        est_z = (2 * m_safe + e_safe * block_m - 1) // (e_safe * block_m)
        grid_z = min(max_m_tiles, max(2, est_z), 32)
        return block_m, block_n, block_k, grid_z, 4, 2

    if m_safe <= _W2_TRITON_MOE_DECODE_MAX_TOKENS:
        block_m, block_n, block_k = 16, 64, 64
        max_m_tiles = (m_safe + block_m - 1) // block_m
        est_z = (2 * m_safe) // (e_safe * block_m)
        grid_z = min(max_m_tiles, max(1, est_z), 16)
        return block_m, block_n, block_k, grid_z, 4, 2

    block_m, block_n, block_k = 64, 64, 64
    max_m_tiles = (m_safe + block_m - 1) // block_m
    est_z = (2 * m_safe + e_safe * block_m - 1) // (e_safe * block_m)
    grid_z = min(max_m_tiles, max(2, est_z), 32)
    return block_m, block_n, block_k, grid_z, 4, 2


def _resolve_w2_nvfp4_proj(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | float | None,
    device: torch.device,
    *,
    group_size: int = 16,
    global_scale_mode: str = "divisor",
) -> _W2NVFP4ProjSpec | None:
    """Validate & resolve a 3D `[E, N, K//2]` NVFP4 expert projection for Wave 2 Triton GEMM."""
    if group_size != 16 or global_scale_mode not in ("divisor", "multiplier"):
        return None
    if not isinstance(w_packed, torch.Tensor) or w_packed.ndim != 3 or w_packed.device != device:
        return None
    if not w_packed.is_contiguous():
        return None
    if w_packed.dtype == torch.uint8:
        u8 = w_packed
    elif w_packed.dtype in _PACKED_INT_DTYPES:
        u8 = w_packed.view(torch.uint8)
    else:
        return None

    e_cnt, n_dim, k_bytes = int(u8.shape[0]), int(u8.shape[1]), int(u8.shape[2])
    k_dim = k_bytes * 2
    if e_cnt <= 0 or e_cnt > 65535 or n_dim <= 0 or k_dim <= 0:
        return None
    if (k_dim % 16 != 0) or (n_dim % 2 != 0):
        return None
    k_groups = k_dim // 16

    if (
        not isinstance(w_scale, torch.Tensor)
        or w_scale.device != device
        or not w_scale.is_contiguous()
        or w_scale.dtype not in (*_TRITON_FP8_DTYPES, torch.bfloat16, torch.float16, torch.float32)
        or tuple(int(d) for d in w_scale.shape) != (e_cnt, n_dim, k_groups)
    ):
        return None

    resolved = _resolve_triton_nvfp4_gs((e_cnt, n_dim, k_bytes), w_global_scale, device)
    if resolved is None:
        return None
    has_gs, gs_t, gs_is_scalar, gs_div = resolved
    if not has_gs:
        gs_mode = 0
    elif gs_is_scalar:
        gs_mode = 1
    elif gs_div == n_dim:
        gs_mode = 2
    elif gs_div == 1:
        gs_mode = 3
    else:
        return None

    return _W2NVFP4ProjSpec(
        u8=u8,
        scale=w_scale,
        gs_t=gs_t,
        gs_mode=gs_mode,
        is_divisor=(global_scale_mode == "divisor"),
        n_exp=e_cnt,
        n_dim=n_dim,
        k_dim=k_dim,
        k_bytes=k_bytes,
        k_groups=k_groups,
    )


def _resolve_w2_fp8_proj(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor | None,
    device: torch.device,
    *,
    block_size: tuple[int, int] | None = None,
) -> _W2FP8ProjSpec | None:
    """Validate & resolve a 3D `[E, N, K]` FP8 expert projection for Wave 2 Triton GEMM."""
    if (
        not isinstance(w_fp8, torch.Tensor)
        or w_fp8.ndim != 3
        or w_fp8.device != device
        or not w_fp8.is_contiguous()
        or w_fp8.dtype not in _TRITON_FP8_DTYPES
        or scale_inv is None
    ):
        return None
    e_cnt, n_dim, k_dim = int(w_fp8.shape[0]), int(w_fp8.shape[1]), int(w_fp8.shape[2])
    if e_cnt <= 0 or e_cnt > 65535 or n_dim <= 0 or k_dim <= 0:
        return None
    resolved = _resolve_triton_fp8_scale((e_cnt, n_dim, k_dim), scale_inv, device, block_size)
    if resolved is None:
        return None
    s_c, stride_se, stride_sn, s0, s1, bm, bn = resolved
    return _W2FP8ProjSpec(
        w=w_fp8,
        s_c=s_c,
        stride_se=stride_se,
        stride_sn=stride_sn,
        s0=s0,
        s1=s1,
        bm=bm,
        bn=bn,
        n_exp=e_cnt,
        n_dim=n_dim,
        k_dim=k_dim,
    )


def _resolve_w2_triton_moe_spec(
    experts_mod: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    h_dim: int,
    *,
    nvfp4_mode_override: str | None = None,
    require_cuda_triton: bool = True,
) -> _W2TritonMoESpec | None:
    """Resolve fused 3D `moe_nvfp4` or `moe_fp8` module into a Wave 2 Triton MoE spec, or `None`."""
    if require_cuda_triton and not _w2_triton_moe_enabled(device):
        return None
    if dtype not in (torch.bfloat16, torch.float16):
        return None

    kind = _classify_quant_module(experts_mod)
    if kind == "moe_nvfp4":
        gu_p = getattr(experts_mod, "gate_up_proj_packed", None)
        if not isinstance(gu_p, torch.Tensor):
            gu_p = getattr(experts_mod, "gate_up_proj", None)
        dn_p = getattr(experts_mod, "down_proj_packed", None)
        if not isinstance(dn_p, torch.Tensor):
            dn_p = getattr(experts_mod, "down_proj", None)
        gu_s = getattr(experts_mod, "gate_up_proj_scale", None)
        dn_s = getattr(experts_mod, "down_proj_scale", None)
        if not (
            isinstance(gu_p, torch.Tensor)
            and isinstance(dn_p, torch.Tensor)
            and isinstance(gu_s, torch.Tensor)
            and isinstance(dn_s, torch.Tensor)
        ):
            return None
        gsize = int(getattr(experts_mod, "group_size", None) or 16)
        gu_gs_name, gu_gs = _first_global_scale_attr(
            experts_mod,
            ("gate_up_proj_global_scale", "gate_up_global_scale", "gate_up_proj_scale_2"),
        )
        dn_gs_name, dn_gs = _first_global_scale_attr(
            experts_mod,
            ("down_proj_global_scale", "down_global_scale", "down_proj_scale_2"),
        )
        gu_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, gu_gs_name)
        dn_mode = nvfp4_mode_override or _nvfp4_scale_mode_for_module(experts_mod, dn_gs_name)

        gu_spec = _resolve_w2_nvfp4_proj(
            gu_p, gu_s, gu_gs, device, group_size=gsize, global_scale_mode=gu_mode
        )
        dn_spec = _resolve_w2_nvfp4_proj(
            dn_p, dn_s, dn_gs, device, group_size=gsize, global_scale_mode=dn_mode
        )
        if gu_spec is None or dn_spec is None or gu_spec.n_exp != dn_spec.n_exp:
            return None
        try:
            if _is_expert_pair_transposed(
                experts_mod,
                (gu_spec.n_dim, gu_spec.k_dim),
                (dn_spec.n_dim, dn_spec.k_dim),
            ):
                return None
        except ValueError:
            return None
        if gu_spec.k_dim != h_dim or dn_spec.n_dim != h_dim or gu_spec.n_dim != 2 * dn_spec.k_dim:
            return None
        return _W2TritonMoESpec(kind="moe_nvfp4", gu=gu_spec, dn=dn_spec, n_exp=gu_spec.n_exp)

    if kind == "moe_fp8":
        gu_all = getattr(experts_mod, "gate_up_proj", None)
        dn_all = getattr(experts_mod, "down_proj", None)
        if not (isinstance(gu_all, torch.Tensor) and isinstance(dn_all, torch.Tensor)):
            return None
        if gu_all.ndim != 3 or dn_all.ndim != 3:
            return None
        try:
            if _is_expert_pair_transposed(
                experts_mod,
                (int(gu_all.shape[1]), int(gu_all.shape[2])),
                (int(dn_all.shape[1]), int(dn_all.shape[2])),
            ):
                return None
        except ValueError:
            return None
        _, gu_s_all = _resolve_moe_fp8_scale(experts_mod, gu_all, role="gu")
        _, dn_s_all = _resolve_moe_fp8_scale(experts_mod, dn_all, role="dn")
        _require_moe_fp8_scales(experts_mod, gu_s_all, dn_s_all)
        bsize = _extract_block_size(experts_mod)

        gu_spec_fp8 = _resolve_w2_fp8_proj(gu_all, gu_s_all, device, block_size=bsize)
        dn_spec_fp8 = _resolve_w2_fp8_proj(dn_all, dn_s_all, device, block_size=bsize)
        if gu_spec_fp8 is None or dn_spec_fp8 is None or gu_spec_fp8.n_exp != dn_spec_fp8.n_exp:
            return None
        if gu_spec_fp8.k_dim != h_dim or dn_spec_fp8.n_dim != h_dim or gu_spec_fp8.n_dim != 2 * dn_spec_fp8.k_dim:
            return None
        return _W2TritonMoESpec(kind="moe_fp8", gu=gu_spec_fp8, dn=dn_spec_fp8, n_exp=gu_spec_fp8.n_exp)

    return None


def _w2_validate_gemm_io(
    x: torch.Tensor,
    offs: torch.Tensor,
    n_exp: int,
    expected_in_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype not in (torch.bfloat16, torch.float16)
        or int(x.shape[1]) != expected_in_dim
        or offs.ndim != 1
        or int(offs.shape[0]) != n_exp
        or offs.dtype != torch.int32
        or offs.device != x.device
    ):
        return None
    n_tok = int(x.shape[0])
    if n_tok > 2_000_000_000:
        return None
    return x.contiguous(), offs.contiguous(), n_tok


def _w2_nvfp4_proj_fwd(
    x: torch.Tensor,
    proj: _W2NVFP4ProjSpec,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    """Launch fused Triton W4A16 NVFP4 grouped GEMM forward `Y = X @ W^T`."""
    io = _w2_validate_gemm_io(x, offs, proj.n_exp, proj.k_dim)
    if io is None:
        return None
    x_c, offs_c, n_tok = io
    if n_tok == 0:
        return torch.empty((0, proj.n_dim), device=x_c.device, dtype=x_c.dtype)

    block_m, block_n, block_k, grid_z, num_warps, num_stages = _w2_triton_moe_launch_cfg(n_tok, proj.n_exp)
    out = torch.empty((n_tok, proj.n_dim), device=x_c.device, dtype=x_c.dtype)
    grid = ((proj.n_dim + block_n - 1) // block_n, proj.n_exp, grid_z)
    oom_exc = getattr(torch.cuda, "OutOfMemoryError", MemoryError)
    try:
        _nvfp4_grouped_gemm_fwd_kernel[grid](
            x_c,
            proj.u8,
            proj.scale,
            proj.gs_t,
            offs_c,
            out,
            proj.n_dim,
            proj.k_dim,
            proj.k_bytes,
            proj.k_groups,
            proj.k_dim,
            proj.n_dim * proj.k_bytes,
            proj.k_bytes,
            proj.n_dim * proj.k_groups,
            proj.k_groups,
            proj.n_dim,
            grid_z,
            GS_MODE=proj.gs_mode,
            IS_DIVISOR=proj.is_divisor,
            USE_INTERLEAVE=_HAS_TL_INTERLEAVE,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            HALF_K=block_k // 2,
            BLOCK_G=block_k // 16,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out
    except oom_exc:
        raise
    except Exception as exc:
        _warn_triton_moe_fallback_once("_w2_nvfp4_proj_fwd", exc)
        return None


def _w2_nvfp4_proj_bwd_dx(
    dy: torch.Tensor,
    proj: _W2NVFP4ProjSpec,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    """Launch fused Triton W4A16 NVFP4 grouped GEMM backward `dX = dY @ W`."""
    io = _w2_validate_gemm_io(dy, offs, proj.n_exp, proj.n_dim)
    if io is None:
        return None
    dy_c, offs_c, n_tok = io
    if n_tok == 0:
        return torch.empty((0, proj.k_dim), device=dy_c.device, dtype=dy_c.dtype)

    block_m, block_n, block_k, grid_z, num_warps, num_stages = _w2_triton_moe_launch_cfg(
        n_tok, proj.n_exp, is_bwd=True
    )
    out = torch.empty((n_tok, proj.k_dim), device=dy_c.device, dtype=dy_c.dtype)
    grid = ((proj.k_dim + block_k - 1) // block_k, proj.n_exp, grid_z)
    oom_exc = getattr(torch.cuda, "OutOfMemoryError", MemoryError)
    try:
        _nvfp4_grouped_gemm_bwd_dx_kernel[grid](
            dy_c,
            proj.u8,
            proj.scale,
            proj.gs_t,
            offs_c,
            out,
            proj.n_dim,
            proj.k_dim,
            proj.k_bytes,
            proj.k_groups,
            proj.n_dim,
            proj.n_dim * proj.k_bytes,
            proj.k_bytes,
            proj.n_dim * proj.k_groups,
            proj.k_groups,
            proj.k_dim,
            grid_z,
            GS_MODE=proj.gs_mode,
            IS_DIVISOR=proj.is_divisor,
            USE_INTERLEAVE=_HAS_TL_INTERLEAVE,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            HALF_K=block_k // 2,
            BLOCK_G=block_k // 16,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out
    except oom_exc:
        raise
    except Exception as exc:
        _warn_triton_moe_fallback_once("_w2_nvfp4_proj_bwd_dx", exc)
        return None


def _quantize_act_fp8_block128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Dynamic per-token-per-128-block FP8 (`float8_e4m3fn`) quantization returning `(q [M, D], s [D//128, M])`."""
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    if (
        not _HAS_TRITON
        or fp8_e4m3 is None
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    m_dim, d_dim = int(x.shape[0]), int(x.shape[1])
    if d_dim <= 0 or (d_dim % 128 != 0):
        return None
    n_blocks = d_dim // 128
    if m_dim == 0:
        return (
            torch.empty((0, d_dim), device=x.device, dtype=fp8_e4m3),
            torch.empty((n_blocks, 0), device=x.device, dtype=torch.float32),
        )
    x_c = x.contiguous()
    q_out = torch.empty((m_dim, d_dim), device=x_c.device, dtype=fp8_e4m3)
    s_out = torch.empty((n_blocks, m_dim), device=x_c.device, dtype=torch.float32)
    block_m = 32
    grid = ((m_dim + block_m - 1) // block_m, n_blocks)
    oom_exc = getattr(torch.cuda, "OutOfMemoryError", MemoryError)
    try:
        _quantize_act_fp8_block128_kernel[grid](
            x_c,
            q_out,
            s_out,
            m_dim,
            d_dim,
            d_dim,
            m_dim,
            BLOCK_M=block_m,
            BLOCK_K=128,
            num_warps=4,
        )
        return q_out, s_out
    except oom_exc:
        raise
    except Exception as exc:
        _warn_triton_moe_fallback_once("_quantize_act_fp8_block128", exc)
        return None


def _w2_fp8_proj_fwd(
    x: torch.Tensor,
    proj: _W2FP8ProjSpec,
    offs: torch.Tensor,
    *,
    force_w8a16: bool = False,
    force_w8a8: bool = False,
) -> torch.Tensor | None:
    """Launch fused Triton FP8 (`W8A8` blockwise `[128,128]` or `W8A16`) grouped GEMM forward `Y = X @ W^T`."""
    io = _w2_validate_gemm_io(x, offs, proj.n_exp, proj.k_dim)
    if io is None:
        return None
    x_c, offs_c, n_tok = io
    if n_tok == 0:
        return torch.empty((0, proj.n_dim), device=x_c.device, dtype=x_c.dtype)

    oom_exc = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

    # Tier 1: Blockwise [128, 128] W8A8 FP8 Tensor-Core GEMM for high-M training/prefill on sm >= 89
    if _w2_triton_w8a8_eligible(
        x_c.device,
        x_c.dtype,
        proj.w.dtype,
        n_tok,
        proj.n_dim,
        proj.k_dim,
        proj.s0,
        proj.s1,
        proj.bm,
        proj.bn,
        force_w8a16=force_w8a16,
        force_w8a8=force_w8a8,
    ):
        q_pair = _quantize_act_fp8_block128(x_c)
        if q_pair is not None:
            a_fp8, a_s = q_pair
            bm_8, bn_8, bk_8, gz_8, nw_8, ns_8 = _w2_triton_moe_launch_cfg(
                n_tok, proj.n_exp, w8a8=True, is_bwd=False
            )
            out_8 = torch.empty((n_tok, proj.n_dim), device=x_c.device, dtype=x_c.dtype)
            grid_8 = (proj.n_dim // bn_8, proj.n_exp, gz_8)
            try:
                _fp8_grouped_gemm_w8a8_fwd_kernel[grid_8](
                    a_fp8,
                    a_s,
                    proj.w,
                    proj.s_c,
                    offs_c,
                    out_8,
                    proj.k_dim // 128,
                    proj.k_dim,
                    n_tok,
                    proj.n_dim * proj.k_dim,
                    proj.k_dim,
                    proj.stride_se,
                    proj.stride_sn,
                    proj.n_dim,
                    gz_8,
                    BLOCK_M=bm_8,
                    BLOCK_N=bn_8,
                    BLOCK_K=bk_8,
                    num_warps=nw_8,
                    num_stages=ns_8,
                )
                return out_8
            except oom_exc:
                raise
            except Exception as exc:
                _warn_triton_moe_fallback_once("_w2_fp8_proj_fwd_w8a8", exc)

    # Tier 2: Exact W8A16 FP8 grouped GEMM (decode fast path & arbitrary scale layouts)
    block_m, block_n, block_k, grid_z, num_warps, num_stages = _w2_triton_moe_launch_cfg(n_tok, proj.n_exp)
    n_uniform = (proj.s0 == 1) or (proj.bm % block_n == 0)
    k_uniform = (proj.s1 == 1) or (proj.bn % block_k == 0)
    if n_uniform and k_uniform:
        scale_mode = 0
    elif k_uniform:
        scale_mode = 1
    else:
        scale_mode = 2

    out = torch.empty((n_tok, proj.n_dim), device=x_c.device, dtype=x_c.dtype)
    grid = ((proj.n_dim + block_n - 1) // block_n, proj.n_exp, grid_z)
    try:
        _fp8_grouped_gemm_w8a16_fwd_kernel[grid](
            x_c,
            proj.w,
            proj.s_c,
            offs_c,
            out,
            proj.n_dim,
            proj.k_dim,
            proj.k_dim,
            proj.n_dim * proj.k_dim,
            proj.k_dim,
            proj.stride_se,
            proj.stride_sn,
            proj.n_dim,
            proj.bm,
            proj.bn,
            grid_z,
            SCALE_MODE=scale_mode,
            S0_IS_ONE=(proj.s0 == 1),
            S1_IS_ONE=(proj.s1 == 1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out
    except oom_exc:
        raise
    except Exception as exc:
        _warn_triton_moe_fallback_once("_w2_fp8_proj_fwd_w8a16", exc)
        return None


def _w2_fp8_proj_bwd_dx(
    dy: torch.Tensor,
    proj: _W2FP8ProjSpec,
    offs: torch.Tensor,
    *,
    force_w8a16: bool = False,
    force_w8a8: bool = False,
) -> torch.Tensor | None:
    """Launch fused Triton FP8 (`W8A8` blockwise `[128,128]` or `W8A16`) grouped GEMM backward `dX = dY @ W`."""
    io = _w2_validate_gemm_io(dy, offs, proj.n_exp, proj.n_dim)
    if io is None:
        return None
    dy_c, offs_c, n_tok = io
    if n_tok == 0:
        return torch.empty((0, proj.k_dim), device=dy_c.device, dtype=dy_c.dtype)

    oom_exc = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

    # Tier 1: Blockwise [128, 128] W8A8 FP8 Tensor-Core backward `dX = dY @ W`
    if _w2_triton_w8a8_eligible(
        dy_c.device,
        dy_c.dtype,
        proj.w.dtype,
        n_tok,
        proj.n_dim,
        proj.k_dim,
        proj.s0,
        proj.s1,
        proj.bm,
        proj.bn,
        force_w8a16=force_w8a16,
        force_w8a8=force_w8a8,
    ):
        q_pair = _quantize_act_fp8_block128(dy_c)
        if q_pair is not None:
            dy_fp8, dy_s = q_pair
            bm_8, bn_8, bk_8, gz_8, nw_8, ns_8 = _w2_triton_moe_launch_cfg(
                n_tok, proj.n_exp, w8a8=True, is_bwd=True
            )
            out_8 = torch.empty((n_tok, proj.k_dim), device=dy_c.device, dtype=dy_c.dtype)
            grid_8 = (proj.k_dim // bk_8, proj.n_exp, gz_8)
            try:
                _fp8_grouped_gemm_w8a8_bwd_dx_kernel[grid_8](
                    dy_fp8,
                    dy_s,
                    proj.w,
                    proj.s_c,
                    offs_c,
                    out_8,
                    proj.n_dim // 128,
                    proj.n_dim,
                    n_tok,
                    proj.n_dim * proj.k_dim,
                    proj.k_dim,
                    proj.stride_se,
                    proj.stride_sn,
                    proj.k_dim,
                    gz_8,
                    BLOCK_M=bm_8,
                    BLOCK_N=bn_8,
                    BLOCK_K=bk_8,
                    num_warps=nw_8,
                    num_stages=ns_8,
                )
                return out_8
            except oom_exc:
                raise
            except Exception as exc:
                _warn_triton_moe_fallback_once("_w2_fp8_proj_bwd_dx_w8a8", exc)

    # Tier 2: Exact W8A16 FP8 grouped GEMM backward `dX = dY @ W`
    block_m, block_n, block_k, grid_z, num_warps, num_stages = _w2_triton_moe_launch_cfg(
        n_tok, proj.n_exp, is_bwd=True
    )
    n_uniform = (proj.s0 == 1) or (proj.bm % block_n == 0)
    k_uniform = (proj.s1 == 1) or (proj.bn % block_k == 0)
    if n_uniform and k_uniform:
        scale_mode = 0
    elif k_uniform:
        scale_mode = 1
    else:
        scale_mode = 2

    out = torch.empty((n_tok, proj.k_dim), device=dy_c.device, dtype=dy_c.dtype)
    grid = ((proj.k_dim + block_k - 1) // block_k, proj.n_exp, grid_z)
    try:
        _fp8_grouped_gemm_w8a16_bwd_dx_kernel[grid](
            dy_c,
            proj.w,
            proj.s_c,
            offs_c,
            out,
            proj.n_dim,
            proj.k_dim,
            proj.n_dim,
            proj.n_dim * proj.k_dim,
            proj.k_dim,
            proj.stride_se,
            proj.stride_sn,
            proj.k_dim,
            proj.bm,
            proj.bn,
            grid_z,
            SCALE_MODE=scale_mode,
            S0_IS_ONE=(proj.s0 == 1),
            S1_IS_ONE=(proj.s1 == 1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out
    except oom_exc:
        raise
    except Exception as exc:
        _warn_triton_moe_fallback_once("_w2_fp8_proj_bwd_dx_w8a16", exc)
        return None


def _nvfp4_grouped_gemm_fwd(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | float | None,
    offs: torch.Tensor,
    *,
    group_size: int = 16,
    global_scale_mode: str = "divisor",
) -> torch.Tensor | None:
    """Standalone fused Triton W4A16 NVFP4 grouped GEMM forward `Y = X @ W^T`, or `None` if unsupported."""
    if not _w2_triton_moe_enabled(x.device):
        return None
    proj = _resolve_w2_nvfp4_proj(
        w_packed, w_scale, w_global_scale, x.device, group_size=group_size, global_scale_mode=global_scale_mode
    )
    if proj is None:
        return None
    return _w2_nvfp4_proj_fwd(x, proj, offs)


def _nvfp4_grouped_gemm_bwd_dx(
    dy: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | float | None,
    offs: torch.Tensor,
    *,
    group_size: int = 16,
    global_scale_mode: str = "divisor",
) -> torch.Tensor | None:
    """Standalone fused Triton W4A16 NVFP4 grouped GEMM backward `dX = dY @ W`, or `None` if unsupported."""
    if not _w2_triton_moe_enabled(dy.device):
        return None
    proj = _resolve_w2_nvfp4_proj(
        w_packed, w_scale, w_global_scale, dy.device, group_size=group_size, global_scale_mode=global_scale_mode
    )
    if proj is None:
        return None
    return _w2_nvfp4_proj_bwd_dx(dy, proj, offs)


def _fp8_grouped_gemm_fwd(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor | None,
    offs: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    force_w8a16: bool = False,
    force_w8a8: bool = False,
) -> torch.Tensor | None:
    """Standalone fused Triton FP8 (`W8A8`/`W8A16`) grouped GEMM forward `Y = X @ W^T`, or `None` if unsupported."""
    if not _w2_triton_moe_enabled(x.device):
        return None
    proj = _resolve_w2_fp8_proj(w_fp8, scale_inv, x.device, block_size=block_size)
    if proj is None:
        return None
    return _w2_fp8_proj_fwd(x, proj, offs, force_w8a16=force_w8a16, force_w8a8=force_w8a8)


def _fp8_grouped_gemm_bwd_dx(
    dy: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor | None,
    offs: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    force_w8a16: bool = False,
    force_w8a8: bool = False,
) -> torch.Tensor | None:
    """Standalone fused Triton FP8 (`W8A8`/`W8A16`) grouped GEMM backward `dX = dY @ W`, or `None` if unsupported."""
    if not _w2_triton_moe_enabled(dy.device):
        return None
    proj = _resolve_w2_fp8_proj(w_fp8, scale_inv, dy.device, block_size=block_size)
    if proj is None:
        return None
    return _w2_fp8_proj_bwd_dx(dy, proj, offs, force_w8a16=force_w8a16, force_w8a8=force_w8a8)


def _w2_triton_proj_fwd(
    x: torch.Tensor,
    proj: _W2NVFP4ProjSpec | _W2FP8ProjSpec,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    if isinstance(proj, _W2NVFP4ProjSpec):
        return _w2_nvfp4_proj_fwd(x, proj, offs)
    return _w2_fp8_proj_fwd(x, proj, offs)


def _w2_triton_proj_bwd_dx(
    dy: torch.Tensor,
    proj: _W2NVFP4ProjSpec | _W2FP8ProjSpec,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    if isinstance(proj, _W2NVFP4ProjSpec):
        return _w2_nvfp4_proj_bwd_dx(dy, proj, offs)
    return _w2_fp8_proj_bwd_dx(dy, proj, offs)


def _resolve_w2_triton_moe_dispatch(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    experts_mod: nn.Module,
    n_exp: int,
    c_step: int,
    is_std_silu: bool,
    *,
    chunk_experts: int | None = None,
    nvfp4_mode_override: str | None = None,
) -> _W2TritonMoESpec | None:
    """Return a `_W2TritonMoESpec` when Wave 2 fused Triton grouped MoE dispatch can run, else `None`."""
    if not is_std_silu or n_exp <= 0 or n_exp > 65535:
        return None
    if chunk_experts is not None and n_exp > c_step:
        return None
    n_total = int(top_k_index.numel())
    k_slots = int(top_k_index.shape[1]) if top_k_index.ndim >= 2 else 1
    if n_total <= 0 or n_total > 2_000_000_000 or k_slots <= 0:
        return None
    if flat_hidden.ndim != 2:
        return None
    spec = _resolve_w2_triton_moe_spec(
        experts_mod,
        flat_hidden.device,
        flat_hidden.dtype,
        int(flat_hidden.shape[1]),
        nvfp4_mode_override=nvfp4_mode_override,
        require_cuda_triton=True,
    )
    if spec is None or spec.n_exp != n_exp:
        return None
    if _w2_nvfp4_exceeds_auto_crossover(spec, n_total):
        return None
    return spec


def _maybe_w2_triton_moe_backward_dx(
    experts_mod: nn.Module,
    gu_all: torch.Tensor,
    grad_y_all: torch.Tensor,
    offs: torch.Tensor,
    *,
    nvfp4_mode_override: str | None = None,
) -> torch.Tensor | None:
    """Run fused Wave 2 Triton MoE `dX` backward (`dY @ W_dn -> SwiGLU_bwd -> dGU @ W_gu`) with 0 BF16 weight writes."""
    if grad_y_all.ndim != 2 or gu_all.ndim != 2:
        return None
    spec = _resolve_w2_triton_moe_spec(
        experts_mod,
        grad_y_all.device,
        grad_y_all.dtype,
        int(grad_y_all.shape[1]),
        nvfp4_mode_override=nvfp4_mode_override,
        require_cuda_triton=True,
    )
    if spec is None or int(offs.shape[0]) != spec.n_exp:
        return None
    if _w2_nvfp4_exceeds_auto_crossover(spec, int(grad_y_all.shape[0])):
        return None
    grad_mid = _w2_triton_proj_bwd_dx(grad_y_all, spec.dn, offs)
    if grad_mid is None:
        return None
    grad_gu = _swiglu_backward_analytic(gu_all, grad_mid)
    del grad_mid
    grad_x = _w2_triton_proj_bwd_dx(grad_gu, spec.gu, offs)
    del grad_gu
    return grad_x


def _can_use_zero_sync_moe(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    experts_mod: nn.Module,
    n_exp: int,
    c_step: int,
    is_std_silu: bool,
) -> bool:
    """Return `True` when single-chunk zero-sync GPU `offs` `_grouped_mm` dispatch can run."""
    if not is_std_silu or n_exp <= 0 or n_exp > c_step:
        return False
    if _MOE_ZERO_SYNC_REQUIRE_CUDA and not flat_hidden.is_cuda:
        return False
    n_total = int(top_k_index.numel())
    k_slots = int(top_k_index.shape[1]) if top_k_index.ndim >= 2 else 1
    if n_total <= 0 or n_total > 2_147_483_647 or k_slots <= 0:
        return False
    if not _has_stacked_3d_experts(experts_mod):
        return False
    return _supports_grouped_mm_zero_len(flat_hidden.device, flat_hidden.dtype)


def _build_moe_dispatch_plan_zero_sync(
    top_k_index: torch.Tensor,
    n_exp: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync GPU-resident MoE dispatch plan (`0` `.tolist()`, `0` H2D copies, `0` Python loops).

    Out-of-range sentinel expert indices (`< 0` or `>= n_exp`) are routed to expert `0` so
    `offs[-1] == N` holds for `torch._grouped_mm`, while `valid_sorted` zeroes their forward
    routing weights and backward `(grad_w, grad_y)` contributions exactly.
    """
    if n_exp <= 0:
        raise ValueError(f"n_exp must be > 0, got {n_exp}")
    k_slots = int(top_k_index.shape[1]) if top_k_index.ndim >= 2 else 1
    flat_idx = top_k_index.reshape(-1).to(device=device, dtype=torch.long)
    valid = (flat_idx >= 0) & (flat_idx < n_exp)
    safe_idx = torch.where(valid, flat_idx, flat_idx.new_zeros(()))
    sorted_e, perm = safe_idx.sort(dim=0, stable=True)
    valid_sorted = valid.index_select(0, perm)
    tok_sorted = torch.div(perm, k_slots, rounding_mode="floor")
    slot_sorted = perm % k_slots
    counts = torch.zeros((n_exp,), device=device, dtype=torch.int32)
    counts.scatter_add_(0, sorted_e, torch.ones_like(sorted_e, dtype=torch.int32))
    offs = counts.cumsum(0).to(torch.int32)
    return perm, tok_sorted, slot_sorted, valid_sorted, offs


def _moe_zero_sync_backward_dx(
    gu_all: torch.Tensor,
    grad_y: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync single-chunk analytic `dL/dx` backward using GPU-resident `offs`."""
    gmm = getattr(torch, "_grouped_mm", None)
    if gmm is not None:
        try:
            grad_mid = gmm(grad_y.contiguous(), dn_w, offs=offs)
            grad_gu = _swiglu_backward_analytic(gu_all, grad_mid)
            del grad_mid
            return gmm(grad_gu.contiguous(), gu_w, offs=offs)
        except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
            _warn_grouped_mm_fallback_once("_moe_zero_sync_backward_dx", exc)

    # Safe fallback if `_grouped_mm` raises unexpectedly during backward
    offs_list = [int(v) for v in offs.tolist()]
    active_spans: list[tuple[int, int, int]] = []
    prev = 0
    for eid, end_off in enumerate(offs_list):
        cnt = end_off - prev
        if cnt > 0:
            active_spans.append((eid, prev, cnt))
        prev = end_off
    if not active_spans:
        return torch.zeros_like(grad_y)
    gm_parts: list[torch.Tensor] = []
    for eid, off, cnt in active_spans:
        gm_parts.append(torch.matmul(grad_y[off : off + cnt], dn_w[eid]))
    grad_mid = gm_parts[0] if len(gm_parts) == 1 else torch.cat(gm_parts, dim=0)
    del gm_parts
    grad_gu = _swiglu_backward_analytic(gu_all, grad_mid)
    del grad_mid
    gx_parts: list[torch.Tensor] = []
    for eid, off, cnt in active_spans:
        gx_parts.append(torch.matmul(grad_gu[off : off + cnt], gu_w[eid]))
    return gx_parts[0] if len(gx_parts) == 1 else torch.cat(gx_parts, dim=0)


def _moe_routed_forward_impl(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    experts_mod: nn.Module,
    *,
    chunk_experts: int | None = None,
    nvfp4_mode_override: str | None = None,
    capture_recompute_cache: bool = False,
) -> tuple[torch.Tensor, tuple[Any, ...] | None]:
    out = torch.zeros_like(flat_hidden)
    if flat_hidden.numel() == 0 or top_k_index.numel() == 0:
        return out, None

    n_exp = _num_experts_of(experts_mod)
    act_fn = getattr(experts_mod, "act_fn", None) or F.silu
    is_std_silu = _is_standard_silu(act_fn)
    do_cache = bool(capture_recompute_cache and is_std_silu)
    c_step = max(1, int(_MOE_CHUNK_EXPERTS if chunk_experts is None else chunk_experts))

    # Wave 2 Fused Triton W4A16 (NVFP4) / W8A16+W8A8 (FP8) Grouped MoE GEMM:
    # 0 full-expert BF16 weight materialization, 0 host syncs, idle experts exit immediately (0 bytes read).
    w2_spec = _resolve_w2_triton_moe_dispatch(
        flat_hidden,
        top_k_index,
        experts_mod,
        n_exp,
        c_step,
        is_std_silu,
        chunk_experts=chunk_experts,
        nvfp4_mode_override=nvfp4_mode_override,
    )
    if w2_spec is not None:
        perm, tok_sorted, _slot_sorted, valid_sorted, offs = _build_moe_dispatch_plan_zero_sync(
            top_k_index, n_exp, flat_hidden.device
        )
        flat_w = top_k_weights.reshape(-1)
        w_raw = flat_w.index_select(0, perm.to(device=flat_w.device)).to(device=flat_hidden.device)
        w_sorted = torch.where(valid_sorted, w_raw, w_raw.new_zeros(()))
        del w_raw
        x_sorted = flat_hidden.index_select(0, tok_sorted).contiguous()
        gu_all_w2 = _w2_triton_proj_fwd(x_sorted, w2_spec.gu, offs)
        del x_sorted
        y_all_w2: torch.Tensor | None = None
        if gu_all_w2 is not None:
            gate, up = gu_all_w2.chunk(2, dim=-1)
            mid_all = (F.silu(gate) * up).contiguous()
            del gate, up
            y_all_w2 = _w2_triton_proj_fwd(mid_all, w2_spec.dn, offs)
            del mid_all
        if gu_all_w2 is not None and y_all_w2 is not None:
            contrib = (y_all_w2 * w_sorted.unsqueeze(-1).to(y_all_w2.dtype)).contiguous()
            out.index_add_(0, tok_sorted, contrib)
            del contrib
            if do_cache:
                cache_w2 = (
                    None,
                    gu_all_w2.detach(),
                    y_all_w2.detach(),
                    perm.detach(),
                    tok_sorted.detach(),
                    w_sorted.detach(),
                    None,
                    None,
                    offs.detach(),
                    valid_sorted.detach(),
                )
                del gu_all_w2, y_all_w2
                return out, cache_w2
            del gu_all_w2, y_all_w2
            return out, None
        del gu_all_w2, y_all_w2

    # Zero-Sync Single-Chunk GPU `offs` Path (`B1` + `B5` + `B2`):
    # 0 `counts.tolist()` GPU->CPU syncs, 0 H2D `offs` copies, 0 `active_spans` Python loops.
    if _can_use_zero_sync_moe(flat_hidden, top_k_index, experts_mod, n_exp, c_step, is_std_silu):
        gmm = getattr(torch, "_grouped_mm", None)
        if gmm is not None:
            gu_w_raw, dn_w_raw = _dequant_experts_chunk(
                experts_mod,
                list(range(n_exp)),
                dtype=flat_hidden.dtype,
                nvfp4_mode_override=nvfp4_mode_override,
            )
            if (
                isinstance(gu_w_raw, torch.Tensor)
                and isinstance(dn_w_raw, torch.Tensor)
                and gu_w_raw.ndim == 3
                and dn_w_raw.ndim == 3
            ):
                gu_w = gu_w_raw.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                dn_w = dn_w_raw.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                del gu_w_raw, dn_w_raw
                perm, tok_sorted, _slot_sorted, valid_sorted, offs = _build_moe_dispatch_plan_zero_sync(
                    top_k_index, n_exp, flat_hidden.device
                )
                flat_w = top_k_weights.reshape(-1)
                w_raw = flat_w.index_select(0, perm.to(device=flat_w.device)).to(device=flat_hidden.device)
                w_sorted = torch.where(valid_sorted, w_raw, w_raw.new_zeros(()))
                del w_raw
                x_sorted = flat_hidden.index_select(0, tok_sorted).contiguous()
                try:
                    gu_all_zs = gmm(x_sorted, gu_w.transpose(1, 2), offs=offs)
                    del x_sorted
                    gate, up = gu_all_zs.chunk(2, dim=-1)
                    mid_all = (F.silu(gate) * up).contiguous()
                    del gate, up
                    y_all_zs = gmm(mid_all, dn_w.transpose(1, 2), offs=offs)
                    del mid_all
                except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
                    _warn_grouped_mm_fallback_once("_moe_routed_forward_impl_zero_sync", exc)
                    del gu_w, dn_w
                else:
                    contrib = (y_all_zs * w_sorted.unsqueeze(-1).to(y_all_zs.dtype)).contiguous()
                    out.index_add_(0, tok_sorted, contrib)
                    del contrib
                    if do_cache:
                        retain_w = _should_retain_recompute_weights(flat_hidden.device)
                        cache_zs = (
                            gu_w.detach() if retain_w else None,
                            gu_all_zs.detach(),
                            y_all_zs.detach(),
                            perm.detach(),
                            tok_sorted.detach(),
                            w_sorted.detach(),
                            None,
                            dn_w.detach() if retain_w else None,
                            offs.detach(),
                            valid_sorted.detach(),
                        )
                        del gu_w, dn_w, gu_all_zs, y_all_zs
                        return out, cache_zs
                    del gu_w, dn_w, gu_all_zs, y_all_zs
                    return out, None
            else:
                del gu_w_raw, dn_w_raw

    perm_valid, tok_valid, slot_valid, active_spans = _build_moe_dispatch_plan(top_k_index, n_exp)

    if not active_spans:
        if do_cache:
            empty_x = flat_hidden[:0].detach()
            empty_w = top_k_weights.reshape(-1)[:0].detach()
            return out, (
                None,
                empty_x,
                empty_x,
                perm_valid.detach(),
                tok_valid.detach(),
                empty_w,
                [],
                None,
                None,
                None,
            )
        return out, None

    tok_valid_dev = tok_valid.to(device=flat_hidden.device)
    w_sorted = top_k_weights[tok_valid, slot_valid].to(device=flat_hidden.device)

    total_routed = int(tok_valid_dev.shape[0])
    h_dim = int(flat_hidden.shape[1])
    gu_all: torch.Tensor | None = None
    y_all: torch.Tensor | None = (
        torch.empty((total_routed, h_dim), dtype=flat_hidden.dtype, device=flat_hidden.device)
        if do_cache
        else None
    )
    single_chunk_keep_w = bool(
        do_cache
        and is_std_silu
        and n_exp <= c_step
        and len(active_spans) <= c_step
        and _should_retain_recompute_weights(flat_hidden.device)
    )
    saved_gu_w: torch.Tensor | list[torch.Tensor] | None = None
    saved_dn_w: torch.Tensor | list[torch.Tensor] | None = None

    for c0 in range(0, len(active_spans), c_step):
        chunk_spans = active_spans[c0 : c0 + c_step]
        c_start = chunk_spans[0][1]
        c_end = chunk_spans[-1][1] + chunk_spans[-1][2]
        chunk_eids = [eid for eid, _, _ in chunk_spans]
        gu_chunk, dn_chunk = _dequant_experts_chunk(
            experts_mod,
            chunk_eids,
            dtype=flat_hidden.dtype,
            nvfp4_mode_override=nvfp4_mode_override,
        )

        if is_std_silu:
            tok_sub = tok_valid_dev[c_start:c_end]
            x_sub = flat_hidden.index_select(0, tok_sub)
            w_sub = w_sorted[c_start:c_end]
            gu_sub, y_sub = _moe_chunk_forward_silu(
                x_sub,
                gu_chunk,
                dn_chunk,
                chunk_spans,
                c_start,
                need_y=True,
            )
            del x_sub
            assert y_sub is not None
            if do_cache:
                if gu_all is None:
                    gu_all = torch.empty(
                        (total_routed, int(gu_sub.shape[1])),
                        dtype=flat_hidden.dtype,
                        device=flat_hidden.device,
                    )
                gu_all[c_start:c_end] = gu_sub
                assert y_all is not None
                y_all[c_start:c_end] = y_sub
                if single_chunk_keep_w:
                    saved_gu_w = (
                        gu_chunk.detach()
                        if isinstance(gu_chunk, torch.Tensor)
                        else [t.detach() for t in gu_chunk]
                    )
                    saved_dn_w = (
                        dn_chunk.detach()
                        if isinstance(dn_chunk, torch.Tensor)
                        else [t.detach() for t in dn_chunk]
                    )
            contrib = (y_sub * w_sub.unsqueeze(-1).to(y_sub.dtype)).contiguous()
            out.index_add_(0, tok_sub, contrib)
            del gu_sub, y_sub, contrib
        else:
            for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
                tok_e = tok_valid_dev[off : off + cnt]
                x_e = flat_hidden.index_select(0, tok_e)
                w_e = w_sorted[off : off + cnt]
                gu_e = gu_chunk[local_i].to(device=x_e.device, dtype=x_e.dtype)
                dn_e = dn_chunk[local_i].to(device=x_e.device, dtype=x_e.dtype)
                gate, up = F.linear(x_e, gu_e).chunk(2, dim=-1)
                y_e = F.linear(act_fn(gate) * up, dn_e)
                contrib = y_e * w_e.unsqueeze(-1).to(y_e.dtype)
                out.index_add_(0, tok_e, contrib)
                del x_e, gate, up, y_e, contrib
        del gu_chunk, dn_chunk

    if do_cache and gu_all is not None and y_all is not None:
        cache = (
            saved_gu_w,
            gu_all.detach(),
            y_all.detach(),
            perm_valid.detach(),
            tok_valid_dev.detach(),
            w_sorted.detach(),
            active_spans,
            saved_dn_w,
            None,
            None,
        )
        return out, cache
    return out, None


def _moe_routed_forward_chunked(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    experts_mod: nn.Module,
    *,
    chunk_experts: int | None = None,
    nvfp4_mode_override: str | None = None,
) -> torch.Tensor:
    out, _ = _moe_routed_forward_impl(
        flat_hidden,
        top_k_index,
        top_k_weights,
        experts_mod,
        chunk_experts=chunk_experts,
        nvfp4_mode_override=nvfp4_mode_override,
        capture_recompute_cache=False,
    )
    return out


class _QuantMoERoutedAutogradFn(torch.autograd.Function):
    """Zero-sync single-chunk (`E <= 256`) & chunked-3D MoE autograd (`_grouped_mm` + analytic SwiGLU).

    When invoked during single-layer checkpoint backward recomputation (`_in_backward() == True`),
    caches routing + forward activations (and transient single-layer `(gu_w, dn_w)` weights when
    single-chunk and free CUDA VRAM >= 6 GiB, or CPU) on a 0-byte saved-tensor carrier + `ctx`
    so the immediately-following `.backward()` skips redundant host syncs, forward GEMMs, and
    the 3rd full weight dequant pass (`-33%` dequant traffic), freeing all transient tensors in
    `finally:` as soon as that single layer's backward completes. Outside backward recomputation
    (`_in_backward() == False`), saves zero extra activation or weight memory across layers.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        flat_hidden: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        experts_mod: nn.Module,
    ) -> torch.Tensor:
        ctx.experts_mod = experts_mod
        carrier = torch.empty((0,), dtype=torch.uint8)
        in_bwd = _in_backward()
        out, cache = _moe_routed_forward_impl(
            flat_hidden,
            top_k_index,
            top_k_weights,
            experts_mod,
            capture_recompute_cache=in_bwd,
        )
        if cache is not None:
            carrier._qloop_moe_recomp = cache  # type: ignore[attr-defined]
            ctx._qloop_moe_recomp = cache
        else:
            ctx._qloop_moe_recomp = None
        ctx.save_for_backward(flat_hidden.detach(), top_k_index.detach(), top_k_weights.detach(), carrier)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        flat_hidden, top_k_index, top_k_weights, carrier = ctx.saved_tensors
        recomp_cache: tuple[Any, ...] | None = getattr(ctx, "_qloop_moe_recomp", None)
        if recomp_cache is None:
            recomp_cache = getattr(carrier, "_qloop_moe_recomp", None)
        ctx._qloop_moe_recomp = None
        if hasattr(carrier, "__dict__"):
            carrier.__dict__.pop("_qloop_moe_recomp", None)

        saved_gu_w: torch.Tensor | list[torch.Tensor] | None = None
        saved_dn_w: torch.Tensor | list[torch.Tensor] | None = None
        gu_all: torch.Tensor | None = None
        y_all: torch.Tensor | None = None
        gu_chunk: torch.Tensor | list[torch.Tensor] | None = None
        dn_chunk: torch.Tensor | list[torch.Tensor] | None = None

        try:
            need_h = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[2])
            if not (need_h or need_w):
                return None, None, None, None

            grad_h = torch.zeros_like(flat_hidden) if need_h else None
            grad_w = (
                torch.zeros(top_k_weights.shape, dtype=top_k_weights.dtype, device=top_k_weights.device)
                if need_w
                else None
            )
            if flat_hidden.numel() == 0 or top_k_index.numel() == 0:
                return grad_h, None, grad_w, None

            experts_mod = ctx.experts_mod
            acc_dt = (
                torch.float64
                if torch.float64 in (flat_hidden.dtype, top_k_weights.dtype)
                else torch.float32
            )
            c_step = max(1, int(_MOE_CHUNK_EXPERTS))
            w_dot_step = 16384

            # Fast path A: inside single-layer checkpoint recomputation (`recomp_cache` populated in forward)
            if recomp_cache is not None:
                (
                    saved_gu_w,
                    gu_all,
                    y_all,
                    perm_valid,
                    tok_valid_dev,
                    w_sorted,
                    active_spans,
                    saved_dn_w,
                    offs,
                    valid_sorted,
                ) = recomp_cache
                recomp_cache = None
                if not need_h:
                    saved_gu_w = None
                    saved_dn_w = None

                # Sub-path A1: Zero-Sync Single-Chunk GPU `offs` recompute backward
                if active_spans is None:
                    assert gu_all is not None and y_all is not None and offs is not None
                    go_all = grad_out.index_select(0, tok_valid_dev)
                    flat_grad_w = grad_w.view(-1) if grad_w is not None else None
                    perm_valid_w = perm_valid.to(device=top_k_weights.device) if flat_grad_w is not None else None
                    if flat_grad_w is not None and perm_valid_w is not None:
                        n_total = int(tok_valid_dev.shape[0])
                        for r0 in range(0, n_total, w_dot_step):
                            r1 = min(n_total, r0 + w_dot_step)
                            gw_r = (go_all[r0:r1].to(acc_dt) * y_all[r0:r1].to(acc_dt)).sum(dim=-1)
                            if valid_sorted is not None:
                                gw_r = torch.where(valid_sorted[r0:r1], gw_r, gw_r.new_zeros(()))
                            flat_grad_w.index_copy_(
                                0,
                                perm_valid_w[r0:r1],
                                gw_r.to(device=top_k_weights.device, dtype=top_k_weights.dtype),
                            )
                            del gw_r
                    y_all = None

                    if need_h and grad_h is not None:
                        grad_y_all = (
                            go_all.to(dtype=flat_hidden.dtype)
                            * w_sorted.unsqueeze(-1).to(dtype=flat_hidden.dtype)
                        )
                        grad_x_all: torch.Tensor | None = None
                        if saved_gu_w is None and saved_dn_w is None:
                            grad_x_all = _maybe_w2_triton_moe_backward_dx(
                                experts_mod, gu_all, grad_y_all, offs
                            )
                        if grad_x_all is None:
                            if isinstance(saved_gu_w, torch.Tensor) and isinstance(saved_dn_w, torch.Tensor):
                                gu_chunk = saved_gu_w
                                dn_chunk = saved_dn_w
                                saved_gu_w = None
                                saved_dn_w = None
                            else:
                                n_exp_zs = _num_experts_of(experts_mod)
                                gu_chunk, dn_chunk = _dequant_experts_chunk(
                                    experts_mod, list(range(n_exp_zs)), dtype=flat_hidden.dtype
                                )
                            assert isinstance(gu_chunk, torch.Tensor) and isinstance(dn_chunk, torch.Tensor)
                            gu_w_b = gu_chunk.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                            dn_w_b = dn_chunk.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                            gu_chunk = None
                            dn_chunk = None
                            grad_x_all = _moe_zero_sync_backward_dx(gu_all, grad_y_all, gu_w_b, dn_w_b, offs)
                            del gu_w_b, dn_w_b
                        del grad_y_all
                        grad_h.index_add_(
                            0,
                            tok_valid_dev,
                            grad_x_all.contiguous().to(dtype=flat_hidden.dtype),
                        )
                        del grad_x_all
                    del go_all
                    return grad_h, None, grad_w, None

                # Sub-path A2: Chunked active-spans recompute backward (reuses single-chunk weights if retained)
                if not active_spans:
                    return grad_h, None, grad_w, None
                assert gu_all is not None and y_all is not None
                flat_grad_w = grad_w.view(-1) if grad_w is not None else None
                perm_valid_w = perm_valid.to(device=top_k_weights.device) if flat_grad_w is not None else None
                single_chunk_reused = (
                    len(active_spans) <= c_step
                    and saved_gu_w is not None
                    and saved_dn_w is not None
                )
                for c0 in range(0, len(active_spans), c_step):
                    chunk_spans = active_spans[c0 : c0 + c_step]
                    c_start = chunk_spans[0][1]
                    c_end = chunk_spans[-1][1] + chunk_spans[-1][2]
                    tok_sub = tok_valid_dev[c_start:c_end]
                    go_sub = grad_out.index_select(0, tok_sub)
                    if flat_grad_w is not None and perm_valid_w is not None:
                        n_sub = c_end - c_start
                        for r0 in range(0, n_sub, w_dot_step):
                            r1 = min(n_sub, r0 + w_dot_step)
                            gw_r = (
                                (go_sub[r0:r1].to(acc_dt) * y_all[c_start + r0 : c_start + r1].to(acc_dt))
                                .sum(dim=-1)
                                .to(device=top_k_weights.device, dtype=top_k_weights.dtype)
                            )
                            flat_grad_w.index_copy_(0, perm_valid_w[c_start + r0 : c_start + r1], gw_r)
                            del gw_r
                    if need_h and grad_h is not None:
                        grad_y_sub = go_sub.to(dtype=flat_hidden.dtype) * w_sorted[c_start:c_end].unsqueeze(-1).to(
                            dtype=flat_hidden.dtype
                        )
                        if single_chunk_reused and saved_gu_w is not None and saved_dn_w is not None:
                            gu_chunk = saved_gu_w
                            dn_chunk = saved_dn_w
                            saved_gu_w = None
                            saved_dn_w = None
                        else:
                            chunk_eids = [eid for eid, _, _ in chunk_spans]
                            gu_chunk, dn_chunk = _dequant_experts_chunk(
                                experts_mod, chunk_eids, dtype=flat_hidden.dtype
                            )
                        grad_x_sub = _moe_chunk_backward_dx(
                            gu_all[c_start:c_end],
                            grad_y_sub,
                            gu_chunk,
                            dn_chunk,
                            chunk_spans,
                            c_start,
                        )
                        grad_h.index_add_(
                            0,
                            tok_sub,
                            grad_x_sub.contiguous().to(dtype=flat_hidden.dtype),
                        )
                        gu_chunk = None
                        dn_chunk = None
                        del grad_x_sub, grad_y_sub
                    del go_sub
                return grad_h, None, grad_w, None

            # Fast path B: uncheckpointed backward (0 extra forward activation memory saved across layers)
            n_exp = _num_experts_of(experts_mod)
            act_fn = getattr(experts_mod, "act_fn", None) or F.silu
            is_std_silu = _is_standard_silu(act_fn)
            flat_grad_w = grad_w.view(-1) if grad_w is not None else None

            # Wave 2 Fused Triton W4A16 (NVFP4) / W8A16+W8A8 (FP8) uncheckpointed backward
            w2_spec_b = _resolve_w2_triton_moe_dispatch(
                flat_hidden,
                top_k_index,
                experts_mod,
                n_exp,
                c_step,
                is_std_silu,
            )
            if w2_spec_b is not None:
                perm_u, tok_u, _slot_u, valid_u, offs_u = _build_moe_dispatch_plan_zero_sync(
                    top_k_index, n_exp, flat_hidden.device
                )
                flat_w = top_k_weights.reshape(-1)
                w_raw = flat_w.index_select(0, perm_u.to(device=flat_w.device)).to(
                    device=flat_hidden.device
                )
                w_u = torch.where(valid_u, w_raw, w_raw.new_zeros(()))
                del w_raw
                x_u = flat_hidden.index_select(0, tok_u).contiguous()
                gu_all = _w2_triton_proj_fwd(x_u, w2_spec_b.gu, offs_u)
                del x_u
                w2_ok = gu_all is not None
                if w2_ok and flat_grad_w is not None:
                    assert gu_all is not None
                    gate, up = gu_all.chunk(2, dim=-1)
                    mid_u = (F.silu(gate) * up).contiguous()
                    del gate, up
                    y_all = _w2_triton_proj_fwd(mid_u, w2_spec_b.dn, offs_u)
                    del mid_u
                    w2_ok = y_all is not None
                go_u_w2: torch.Tensor | None = grad_out.index_select(0, tok_u) if w2_ok else None
                grad_x_u_w2: torch.Tensor | None = None
                if w2_ok and need_h and grad_h is not None:
                    assert gu_all is not None and go_u_w2 is not None
                    grad_y_u = (
                        go_u_w2.to(dtype=flat_hidden.dtype)
                        * w_u.unsqueeze(-1).to(dtype=flat_hidden.dtype)
                    )
                    grad_mid_u = _w2_triton_proj_bwd_dx(grad_y_u, w2_spec_b.dn, offs_u)
                    del grad_y_u
                    if grad_mid_u is not None:
                        grad_gu_u = _swiglu_backward_analytic(gu_all, grad_mid_u)
                        del grad_mid_u
                        grad_x_u_w2 = _w2_triton_proj_bwd_dx(grad_gu_u, w2_spec_b.gu, offs_u)
                        del grad_gu_u
                    w2_ok = grad_x_u_w2 is not None
                if w2_ok:
                    if flat_grad_w is not None and y_all is not None and go_u_w2 is not None:
                        perm_u_w = perm_u.to(device=top_k_weights.device)
                        n_total = int(tok_u.shape[0])
                        for r0 in range(0, n_total, w_dot_step):
                            r1 = min(n_total, r0 + w_dot_step)
                            gw_r = (go_u_w2[r0:r1].to(acc_dt) * y_all[r0:r1].to(acc_dt)).sum(dim=-1)
                            gw_r = torch.where(valid_u[r0:r1], gw_r, gw_r.new_zeros(()))
                            flat_grad_w.index_copy_(
                                0,
                                perm_u_w[r0:r1],
                                gw_r.to(device=top_k_weights.device, dtype=top_k_weights.dtype),
                            )
                            del gw_r
                    y_all = None
                    if need_h and grad_h is not None and grad_x_u_w2 is not None:
                        grad_h.index_add_(
                            0,
                            tok_u,
                            grad_x_u_w2.contiguous().to(dtype=flat_hidden.dtype),
                        )
                        del grad_x_u_w2
                    del go_u_w2
                    gu_all = None
                    return grad_h, None, grad_w, None
                del go_u_w2, grad_x_u_w2
                gu_all = None
                y_all = None

            # Zero-Sync Single-Chunk GPU `offs` uncheckpointed backward
            if _can_use_zero_sync_moe(flat_hidden, top_k_index, experts_mod, n_exp, c_step, is_std_silu):
                gmm = getattr(torch, "_grouped_mm", None)
                if gmm is not None:
                    gu_chunk, dn_chunk = _dequant_experts_chunk(
                        experts_mod, list(range(n_exp)), dtype=flat_hidden.dtype
                    )
                    if (
                        isinstance(gu_chunk, torch.Tensor)
                        and isinstance(dn_chunk, torch.Tensor)
                        and gu_chunk.ndim == 3
                        and dn_chunk.ndim == 3
                    ):
                        gu_w_u = gu_chunk.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                        dn_w_u = dn_chunk.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
                        gu_chunk = None
                        dn_chunk = None
                        perm_u, tok_u, _slot_u, valid_u, offs_u = _build_moe_dispatch_plan_zero_sync(
                            top_k_index, n_exp, flat_hidden.device
                        )
                        flat_w = top_k_weights.reshape(-1)
                        w_raw = flat_w.index_select(0, perm_u.to(device=flat_w.device)).to(
                            device=flat_hidden.device
                        )
                        w_u = torch.where(valid_u, w_raw, w_raw.new_zeros(()))
                        del w_raw
                        x_u = flat_hidden.index_select(0, tok_u).contiguous()
                        try:
                            gu_all = gmm(x_u, gu_w_u.transpose(1, 2), offs=offs_u)
                            del x_u
                            if flat_grad_w is not None:
                                gate, up = gu_all.chunk(2, dim=-1)
                                mid_u = (F.silu(gate) * up).contiguous()
                                del gate, up
                                y_all = gmm(mid_u, dn_w_u.transpose(1, 2), offs=offs_u)
                                del mid_u
                        except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
                            _warn_grouped_mm_fallback_once("_QuantMoERoutedAutogradFn_zero_sync_bwd", exc)
                            del gu_w_u, dn_w_u
                            gu_all = None
                            y_all = None
                        else:
                            go_u = grad_out.index_select(0, tok_u)
                            if flat_grad_w is not None and y_all is not None:
                                perm_u_w = perm_u.to(device=top_k_weights.device)
                                n_total = int(tok_u.shape[0])
                                for r0 in range(0, n_total, w_dot_step):
                                    r1 = min(n_total, r0 + w_dot_step)
                                    gw_r = (go_u[r0:r1].to(acc_dt) * y_all[r0:r1].to(acc_dt)).sum(dim=-1)
                                    gw_r = torch.where(valid_u[r0:r1], gw_r, gw_r.new_zeros(()))
                                    flat_grad_w.index_copy_(
                                        0,
                                        perm_u_w[r0:r1],
                                        gw_r.to(device=top_k_weights.device, dtype=top_k_weights.dtype),
                                    )
                                    del gw_r
                            y_all = None
                            if need_h and grad_h is not None:
                                grad_y_u = (
                                    go_u.to(dtype=flat_hidden.dtype)
                                    * w_u.unsqueeze(-1).to(dtype=flat_hidden.dtype)
                                )
                                grad_x_u = _moe_zero_sync_backward_dx(gu_all, grad_y_u, gu_w_u, dn_w_u, offs_u)
                                grad_h.index_add_(
                                    0,
                                    tok_u,
                                    grad_x_u.contiguous().to(dtype=flat_hidden.dtype),
                                )
                                del grad_y_u, grad_x_u
                            del gu_w_u, dn_w_u, go_u
                            return grad_h, None, grad_w, None
                    else:
                        gu_chunk = None
                        dn_chunk = None

            perm_valid, tok_valid, slot_valid, active_spans = _build_moe_dispatch_plan(top_k_index, n_exp)
            if not active_spans:
                return grad_h, None, grad_w, None

            tok_valid_dev = tok_valid.to(device=flat_hidden.device)
            w_sorted = top_k_weights[tok_valid, slot_valid].to(device=flat_hidden.device)
            perm_valid_w = perm_valid.to(device=top_k_weights.device) if flat_grad_w is not None else None

            if is_std_silu:
                for c0 in range(0, len(active_spans), c_step):
                    chunk_spans = active_spans[c0 : c0 + c_step]
                    c_start = chunk_spans[0][1]
                    c_end = chunk_spans[-1][1] + chunk_spans[-1][2]
                    tok_sub = tok_valid_dev[c_start:c_end]
                    x_sub = flat_hidden.index_select(0, tok_sub)
                    go_sub = grad_out.index_select(0, tok_sub)
                    chunk_eids = [eid for eid, _, _ in chunk_spans]
                    gu_chunk, dn_chunk = _dequant_experts_chunk(experts_mod, chunk_eids, dtype=flat_hidden.dtype)
                    gu_sub, y_sub = _moe_chunk_forward_silu(
                        x_sub,
                        gu_chunk,
                        dn_chunk,
                        chunk_spans,
                        c_start,
                        need_y=(flat_grad_w is not None),
                    )
                    del x_sub
                    if flat_grad_w is not None and perm_valid_w is not None:
                        assert y_sub is not None
                        n_sub = c_end - c_start
                        for r0 in range(0, n_sub, w_dot_step):
                            r1 = min(n_sub, r0 + w_dot_step)
                            gw_r = (
                                (go_sub[r0:r1].to(acc_dt) * y_sub[r0:r1].to(acc_dt))
                                .sum(dim=-1)
                                .to(device=top_k_weights.device, dtype=top_k_weights.dtype)
                            )
                            flat_grad_w.index_copy_(0, perm_valid_w[c_start + r0 : c_start + r1], gw_r)
                            del gw_r
                    del y_sub

                    if need_h and grad_h is not None:
                        grad_y_sub = go_sub.to(dtype=flat_hidden.dtype) * w_sorted[c_start:c_end].unsqueeze(-1).to(
                            dtype=flat_hidden.dtype
                        )
                        grad_x_sub = _moe_chunk_backward_dx(
                            gu_sub,
                            grad_y_sub,
                            gu_chunk,
                            dn_chunk,
                            chunk_spans,
                            c_start,
                        )
                        grad_h.index_add_(
                            0,
                            tok_sub,
                            grad_x_sub.contiguous().to(dtype=flat_hidden.dtype),
                        )
                        del grad_x_sub, grad_y_sub
                    gu_chunk = None
                    dn_chunk = None
                    del gu_sub, go_sub
                return grad_h, None, grad_w, None

            # Exotic custom `act_fn` fallback
            for c0 in range(0, len(active_spans), c_step):
                chunk_spans = active_spans[c0 : c0 + c_step]
                chunk_eids = [eid for eid, _, _ in chunk_spans]
                gu_chunk, dn_chunk = _dequant_experts_chunk(experts_mod, chunk_eids, dtype=flat_hidden.dtype)
                for local_i, (_eid, off, cnt) in enumerate(chunk_spans):
                    tok_e = tok_valid_dev[off : off + cnt]
                    x_saved = flat_hidden.index_select(0, tok_e)
                    w_saved = w_sorted[off : off + cnt]
                    go_e = grad_out.index_select(0, tok_e)
                    gu_e = gu_chunk[local_i].to(device=x_saved.device, dtype=x_saved.dtype)
                    dn_e = dn_chunk[local_i].to(device=x_saved.device, dtype=x_saved.dtype)

                    if need_h and grad_h is not None:
                        with torch.enable_grad():
                            xe = x_saved.detach().requires_grad_(True)
                            gate, up = F.linear(xe, gu_e).chunk(2, dim=-1)
                            y_e = F.linear(act_fn(gate) * up, dn_e)
                            grad_y = go_e.to(y_e.dtype) * w_saved.unsqueeze(-1).to(y_e.dtype)
                            grad_xe = torch.autograd.grad(y_e, xe, grad_y, retain_graph=False)[0].to(
                                flat_hidden.dtype
                            )
                            y_det = y_e.detach()
                        grad_h.index_add_(0, tok_e, grad_xe)
                    else:
                        gate, up = F.linear(x_saved, gu_e).chunk(2, dim=-1)
                        y_det = F.linear(act_fn(gate) * up, dn_e)

                    if flat_grad_w is not None and perm_valid_w is not None:
                        grad_we = (go_e.to(acc_dt) * y_det.to(acc_dt)).sum(dim=-1).to(
                            device=top_k_weights.device,
                            dtype=top_k_weights.dtype,
                        )
                        flat_grad_w.index_copy_(0, perm_valid_w[off : off + cnt], grad_we)
                    del x_saved, go_e, gate, up, y_det
                gu_chunk = None
                dn_chunk = None

            return grad_h, None, grad_w, None
        finally:
            ctx._qloop_moe_recomp = None
            if hasattr(carrier, "__dict__"):
                carrier.__dict__.pop("_qloop_moe_recomp", None)
            recomp_cache = None
            saved_gu_w = None
            saved_dn_w = None
            gu_chunk = None
            dn_chunk = None
            gu_all = None
            y_all = None


# ============================================================================ bridge micro-probing & installation


def _first_module_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    for val in vars(mod).values():
        if isinstance(val, torch.Tensor):
            return val.device
    return torch.device("cpu")


def _infer_activation_dtype(model: nn.Module, device: torch.device) -> torch.dtype:
    for mod in model.modules():
        if (
            isinstance(mod, nn.Embedding)
            and mod.weight.is_floating_point()
            and mod.weight.dtype not in FP8_DTYPES
        ):
            return mod.weight.dtype
    for p in model.parameters():
        if p.is_floating_point() and p.dtype not in FP8_DTYPES and p.ndim == 1:
            return p.dtype
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def _parse_moe_forward_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(hidden_states, top_k_index, top_k_weights)` across HF>=5 & fallback MoE signatures."""
    pos_tensors = [a for a in args if isinstance(a, torch.Tensor)]
    hidden = pos_tensors[0] if pos_tensors else None
    if hidden is None:
        for k in ("hidden_states", "x", "input"):
            if isinstance(kwargs.get(k), torch.Tensor):
                hidden = kwargs[k]
                break
    if hidden is None:
        raise TypeError("MoE experts forward received no hidden_states Tensor")

    rem_tensors = pos_tensors[1:]
    for k, v in kwargs.items():
        if k in ("hidden_states", "x", "input"):
            continue
        if isinstance(v, torch.Tensor):
            rem_tensors.append(v)

    top_idx: torch.Tensor | None = None
    top_w: torch.Tensor | None = None
    for k in ("top_k_index", "selected_experts", "router_indices", "top_idx"):
        v = kwargs.get(k)
        if isinstance(v, torch.Tensor):
            top_idx = v
            break
    for k in ("top_k_weights", "routing_weights", "router_scores", "top_w"):
        v = kwargs.get(k)
        if isinstance(v, torch.Tensor):
            top_w = v
            break

    for t in rem_tensors:
        if top_idx is None and not t.is_floating_point() and not t.is_complex():
            top_idx = t
        elif top_w is None and t.is_floating_point():
            top_w = t

    if top_idx is None or top_w is None:
        raise TypeError(
            f"could not resolve (top_k_index, top_k_weights) from MoE args={[type(a).__name__ for a in args]} "
            f"kwargs={sorted(kwargs)}"
        )
    return hidden, top_idx, top_w


def _moe_dims_for_probe(experts_mod: nn.Module) -> tuple[int, int]:
    """Return `(num_experts, hidden_size)` for a fused-3D quantized `experts_mod`."""
    kind = _classify_quant_module(experts_mod)
    if kind == "moe_nvfp4":
        gu = getattr(experts_mod, "gate_up_proj_packed", None)
        if not isinstance(gu, torch.Tensor):
            gu = experts_mod.gate_up_proj
        dn = getattr(experts_mod, "down_proj_packed", None)
        if not isinstance(dn, torch.Tensor):
            dn = experts_mod.down_proj
        n_exp = int(gu.shape[0])
        gu_shape = (int(gu.shape[1]), int(gu.shape[2]) * int(gu.element_size()) * 2)
        dn_shape = (int(dn.shape[1]), int(dn.shape[2]) * int(dn.element_size()) * 2)
    else:
        gu = experts_mod.gate_up_proj
        dn = experts_mod.down_proj
        n_exp = int(gu.shape[0])
        gu_shape = (int(gu.shape[1]), int(gu.shape[2]))
        dn_shape = (int(dn.shape[1]), int(dn.shape[2]))
    try:
        is_tr = _is_expert_pair_transposed(experts_mod, gu_shape, dn_shape)
        return n_exp, (gu_shape[0] if is_tr else gu_shape[1])
    except ValueError:
        g0, _ = _dequant_single_expert(experts_mod, 0, dtype=torch.float32)
        return n_exp, int(g0.shape[1])


def _calibrate_nvfp4_linear_scale_mode(
    mod: nn.Module,
    orig_forward: Any,
    x_probe: torch.Tensor,
    *,
    native_fwd_ok: bool = True,
) -> None:
    if getattr(mod, "_qloop_nvfp4_scale_mode", None) is not None:
        return
    gs_name, gs = _first_global_scale_attr(mod, ("weight_global_scale", "global_scale", "weight_scale_2"))
    if gs is None:
        return
    default_mode = _nvfp4_scale_mode_for_module(mod, gs_name)
    if native_fwd_ok:
        try:
            with torch.no_grad():
                y_nat_raw = orig_forward(x_probe.detach())
                y_nat = (y_nat_raw[0] if isinstance(y_nat_raw, (tuple, list)) else y_nat_raw).float()
                bias = getattr(mod, "bias", None)
                b_f = bias.to(device=x_probe.device, dtype=torch.float32) if isinstance(bias, torch.Tensor) else None
                xf = x_probe.detach().float()
                w_div = _dequant_linear_weight(mod, dtype=torch.float32, nvfp4_mode_override="divisor")
                w_mul = _dequant_linear_weight(mod, dtype=torch.float32, nvfp4_mode_override="multiplier")
                err_div = float((y_nat - F.linear(xf, w_div, b_f)).abs().max().item())
                err_mul = float((y_nat - F.linear(xf, w_mul, b_f)).abs().max().item())
                if math.isfinite(err_div) and math.isfinite(err_mul):
                    if err_mul < 0.1 * err_div:
                        mod._qloop_nvfp4_scale_mode = "multiplier"  # type: ignore[attr-defined]
                        return
                    if err_div < 0.1 * err_mul:
                        mod._qloop_nvfp4_scale_mode = "divisor"  # type: ignore[attr-defined]
                        return
        except Exception:
            pass
    mod._qloop_nvfp4_scale_mode = default_mode  # type: ignore[attr-defined]


def _calibrate_nvfp4_moe_scale_mode(
    mod: nn.Module,
    orig_forward: Any,
    h_probe: torch.Tensor,
    idx_probe: torch.Tensor,
    w_probe: torch.Tensor,
    *,
    native_fwd_ok: bool = True,
) -> None:
    if getattr(mod, "_qloop_nvfp4_scale_mode", None) is not None:
        return
    gs_name, gs = _first_global_scale_attr(
        mod,
        ("gate_up_proj_global_scale", "gate_up_global_scale", "gate_up_proj_scale_2"),
    )
    if gs is None:
        return
    default_mode = _nvfp4_scale_mode_for_module(mod, gs_name)
    if native_fwd_ok:
        try:
            with torch.no_grad():
                y_nat_raw = orig_forward(h_probe.detach(), idx_probe, w_probe.detach())
                y_nat = (y_nat_raw[0] if isinstance(y_nat_raw, (tuple, list)) else y_nat_raw).float()
                flat_h = h_probe.detach().float().reshape(-1, h_probe.shape[-1])
                idx_2d = idx_probe.reshape(flat_h.shape[0], -1).long()
                w_2d = w_probe.detach().float().reshape(flat_h.shape[0], -1)
                errs: dict[str, float] = {}
                for mode in ("divisor", "multiplier"):
                    out_m = _moe_routed_forward_chunked(
                        flat_h,
                        idx_2d,
                        w_2d,
                        mod,
                        nvfp4_mode_override=mode,
                    ).reshape_as(y_nat)
                    errs[mode] = float((y_nat - out_m).abs().max().item())
                if math.isfinite(errs["divisor"]) and math.isfinite(errs["multiplier"]):
                    if errs["multiplier"] < 0.1 * errs["divisor"]:
                        mod._qloop_nvfp4_scale_mode = "multiplier"  # type: ignore[attr-defined]
                        return
                    if errs["divisor"] < 0.1 * errs["multiplier"]:
                        mod._qloop_nvfp4_scale_mode = "divisor"  # type: ignore[attr-defined]
                        return
        except Exception:
            pass
    mod._qloop_nvfp4_scale_mode = default_mode  # type: ignore[attr-defined]


def _micro_probe_linear(mod: nn.Module, act_dtype: torch.dtype) -> tuple[bool, bool]:
    """Return `(native_fwd_ok, native_grad_ok)` for `mod.forward` on 2 synthetic tokens."""
    dev = _first_module_device(mod)
    if dev.type == "meta":
        return False, False
    in_f, _ = _linear_in_out_features(mod)
    orig_forward = getattr(mod, "_qloop_orig_forward", mod.forward)
    idx = torch.arange(2 * in_f, device=dev, dtype=torch.float32).reshape(2, in_f)
    x_base = (torch.sin(idx * 0.37 + 0.13) * 0.5).to(dtype=act_dtype)

    native_fwd_ok = False
    try:
        with torch.no_grad():
            yp_fwd = orig_forward(x_base.detach().clone())
            y_fwd = yp_fwd[0] if isinstance(yp_fwd, (tuple, list)) else yp_fwd
            native_fwd_ok = bool(isinstance(y_fwd, torch.Tensor) and torch.isfinite(y_fwd).all())
    except Exception:
        native_fwd_ok = False

    if _classify_quant_module(mod) == "linear_nvfp4":
        _calibrate_nvfp4_linear_scale_mode(mod, orig_forward, x_base, native_fwd_ok=native_fwd_ok)

    if not native_fwd_ok:
        return False, False

    try:
        with torch.enable_grad():
            xp = x_base.detach().clone().requires_grad_(True)
            yp = orig_forward(xp)
            y_main = yp[0] if isinstance(yp, (tuple, list)) else yp
            if not isinstance(y_main, torch.Tensor) or not y_main.requires_grad:
                return True, False
            weights = torch.linspace(0.5, 1.5, steps=max(1, y_main.numel()), device=dev, dtype=torch.float32)
            loss = (y_main.float().reshape(-1) * weights).mean()
            loss.backward()
            gx = xp.grad
            grad_ok = bool(
                gx is not None
                and torch.isfinite(gx).all()
                and float(gx.float().abs().max().item()) > 0.0
            )
            return True, grad_ok
    except Exception:
        return True, False


def _micro_probe_moe_experts(mod: nn.Module, act_dtype: torch.dtype) -> tuple[bool, bool]:
    """Return `(native_fwd_ok, native_grad_ok)` for `mod.forward` (`h.grad` & `top_w.grad`) on 2 tokens."""
    dev = _first_module_device(mod)
    if dev.type == "meta":
        return False, False
    n_exp, hidden = _moe_dims_for_probe(mod)
    orig_forward = getattr(mod, "_qloop_orig_forward", mod.forward)
    idx = torch.arange(2 * hidden, device=dev, dtype=torch.float32).reshape(2, hidden)
    h_base = (torch.sin(idx * 0.29 + 0.17) * 0.5).to(dtype=act_dtype)
    k = min(2, max(1, n_exp))
    if k == 1:
        top_idx = torch.zeros((2, 1), device=dev, dtype=torch.long)
        w_base = torch.ones((2, 1), device=dev, dtype=torch.float32)
    else:
        top_idx = torch.tensor([[0, 1 % n_exp], [1 % n_exp, 2 % n_exp]], device=dev, dtype=torch.long)
        w_base = torch.tensor([[0.6, 0.4], [0.7, 0.3]], device=dev, dtype=torch.float32)

    native_fwd_ok = False
    try:
        with torch.no_grad():
            yp_fwd = orig_forward(h_base.detach().clone(), top_idx, w_base.detach().clone())
            y_fwd = yp_fwd[0] if isinstance(yp_fwd, (tuple, list)) else yp_fwd
            native_fwd_ok = bool(isinstance(y_fwd, torch.Tensor) and torch.isfinite(y_fwd).all())
    except Exception:
        native_fwd_ok = False

    if _classify_quant_module(mod) == "moe_nvfp4":
        _calibrate_nvfp4_moe_scale_mode(mod, orig_forward, h_base, top_idx, w_base, native_fwd_ok=native_fwd_ok)

    if not native_fwd_ok:
        return False, False

    try:
        with torch.enable_grad():
            hp = h_base.detach().clone().requires_grad_(True)
            wp = w_base.detach().clone().requires_grad_(True)
            yp = orig_forward(hp, top_idx, wp)
            y_main = yp[0] if isinstance(yp, (tuple, list)) else yp
            if not isinstance(y_main, torch.Tensor) or not y_main.requires_grad:
                return True, False
            weights = torch.linspace(0.5, 1.5, steps=max(1, y_main.numel()), device=dev, dtype=torch.float32)
            loss = (y_main.float().reshape(-1) * weights).mean()
            loss.backward()
            gh, gw = hp.grad, wp.grad
            grad_ok = bool(
                gh is not None
                and gw is not None
                and torch.isfinite(gh).all()
                and torch.isfinite(gw).all()
                and float(gh.float().abs().max().item()) > 0.0
                and float(gw.float().abs().max().item()) > 0.0
            )
            return True, grad_ok
    except Exception:
        return True, False


def _fallback_linear_nograd(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Zero-persistent-VRAM transient dequantization `no_grad` fallback in `x.dtype` (`bf16` on GPU)."""
    x = args[0] if args else next(v for v in kwargs.values() if isinstance(v, torch.Tensor))
    bias = getattr(mod, "bias", None)
    if not isinstance(bias, torch.Tensor):
        bias = None
    with torch.no_grad():
        w_deq = _dequant_linear_weight(mod, dtype=x.dtype).to(device=x.device)
        b_cast = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
        out = F.linear(x, w_deq, b_cast)
        del w_deq
        return out


def _fallback_moe_nograd(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Single-sync sorted + chunked-3D transient dequantization `no_grad` fallback in `hidden.dtype`."""
    hidden, top_idx, top_w = _parse_moe_forward_args(args, kwargs)
    orig_shape = hidden.shape
    with torch.no_grad():
        flat_h = hidden.reshape(-1, orig_shape[-1])
        idx_2d = top_idx.reshape(flat_h.shape[0], -1).long()
        w_2d = top_w.reshape(flat_h.shape[0], -1)
        flat_out = _moe_routed_forward_chunked(flat_h, idx_2d, w_2d, mod)
        return flat_out.reshape(orig_shape)


def _quant_config_targets_nvfp4(model: nn.Module) -> bool:
    """Return `True` if `model`'s `quantization_config` targets 4-bit float (`NVFP4`)."""
    qcfg = _extract_raw_quant_config(model)
    if not qcfg:
        for sub in model.modules():
            cfg = getattr(sub, "config", None)
            sub_qcfg = getattr(cfg, "quantization_config", None) if cfg is not None else None
            if sub_qcfg is not None:
                if isinstance(sub_qcfg, dict):
                    qcfg = dict(sub_qcfg)
                elif hasattr(sub_qcfg, "to_dict"):
                    qcfg = dict(sub_qcfg.to_dict())
                else:
                    qcfg = {k: v for k, v in vars(sub_qcfg).items() if not k.startswith("_")}
                break
    if not qcfg:
        return False

    for fkey in ("format", "fmt", "quant_algo"):
        fval = qcfg.get(fkey)
        if fval is not None and "nvfp4" in str(fval).lower():
            return True

    cgroups = qcfg.get("config_groups")
    if isinstance(cgroups, dict):
        for grp in cgroups.values():
            gfmt = grp.get("format") if isinstance(grp, dict) else getattr(grp, "format", None)
            if gfmt is not None and "nvfp4" in str(gfmt).lower():
                return True
            weights = grp.get("weights") if isinstance(grp, dict) else getattr(grp, "weights", None)
            if weights is not None:
                nbits = weights.get("num_bits") if isinstance(weights, dict) else getattr(weights, "num_bits", None)
                wtype = weights.get("type") if isinstance(weights, dict) else getattr(weights, "type", None)
                if nbits == 4 and str(wtype or "").lower() == "float":
                    return True
    return False


def _quantize_nvfp4_per_expert_3d(
    weight_3d: torch.Tensor,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[C, M, K]` float tensor with independent per-expert divisor global scales `[C]`."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch build lacks torch.float8_e4m3fn")
    if weight_3d.ndim != 3:
        raise ValueError(f"_quantize_nvfp4_per_expert_3d expects 3D tensor, got {tuple(weight_3d.shape)}")
    if weight_3d.shape[-1] % 2 != 0:
        raise ValueError(f"NVFP4 inner dimension must be even, got {weight_3d.shape[-1]}")
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")

    with torch.no_grad():
        c_total, m_dim, k_dim = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
        n_groups = math.ceil(k_dim / group_size)
        pad_k = n_groups * group_size - k_dim
        dev = weight_3d.device

        # Cap single-slice fp32 workspace strictly below ~192 MiB regardless of (M, K, C).
        row_elems = max(1, m_dim * (n_groups * group_size))
        max_sub_c = max(1, min(c_total, (192 * 1024 * 1024) // (row_elems * 4)))

        packed_out = torch.empty((c_total, m_dim, k_dim // 2), dtype=torch.uint8, device=dev)
        scale_out = torch.empty((c_total, m_dim, n_groups), dtype=torch.float8_e4m3fn, device=dev)
        gs_out = torch.empty((c_total,), dtype=torch.float32, device=dev)
        bnd = _get_e2m1_boundaries(dev)

        for s0 in range(0, c_total, max_sub_c):
            s1 = min(c_total, s0 + max_sub_c)
            sub_c = s1 - s0
            wf = weight_3d[s0:s1].detach().to(dtype=torch.float32).contiguous()
            amax_per_exp = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12)
            divisor_gs = (448.0 * 6.0) / amax_per_exp
            gs_out[s0:s1].copy_(divisor_gs)

            if pad_k:
                w_pad = F.pad(wf, (0, pad_k))
                del wf
            else:
                w_pad = wf
            grouped = w_pad.view(sub_c, m_dim, n_groups, group_size)

            gs_3d = divisor_gs.view(sub_c, 1, 1)
            grp_amax = grouped.abs().amax(dim=-1)
            w_scale = (grp_amax * gs_3d / 6.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
            scale_out[s0:s1].copy_(w_scale)
            del grp_amax

            eff_block_scale = (w_scale.to(torch.float32) / gs_3d).unsqueeze(-1)
            safe_scale = torch.where(eff_block_scale > 0, eff_block_scale, torch.ones_like(eff_block_scale))
            grouped.div_(safe_scale)
            grouped.masked_fill_(eff_block_scale <= 0, 0.0)
            del eff_block_scale, safe_scale, w_scale

            sign = (grouped < 0).to(torch.uint8) << 3
            mag_code = torch.bucketize(grouped.abs(), bnd).to(torch.uint8)
            del grouped, w_pad
            nibbles = (sign | mag_code).view(sub_c, m_dim, n_groups * group_size)[..., :k_dim]
            del sign, mag_code
            packed_out[s0:s1].copy_(nibbles[..., 0::2] | (nibbles[..., 1::2] << 4))
            del nibbles

        return packed_out, scale_out, gs_out


def _remove_module_tensor_attr(mod: nn.Module, name: str) -> None:
    if hasattr(mod, name):
        try:
            delattr(mod, name)
        except Exception:
            pass
    if name in mod._parameters:
        try:
            del mod._parameters[name]
        except Exception:
            mod._parameters.pop(name, None)
    if name in mod._buffers:
        try:
            del mod._buffers[name]
        except Exception:
            mod._buffers.pop(name, None)
    if name in mod.__dict__:
        mod.__dict__.pop(name, None)


def _register_repacked_tensor(mod: nn.Module, name: str, tensor: torch.Tensor) -> None:
    _remove_module_tensor_attr(mod, name)
    try:
        param = nn.Parameter(tensor, requires_grad=False)
        setattr(mod, name, param)
        got = getattr(mod, name, None)
        if not isinstance(got, torch.Tensor) or tuple(got.shape) != tuple(tensor.shape):
            raise TypeError(f"Parameter registration readback mismatch on {type(mod).__name__}.{name}")
    except Exception:
        _remove_module_tensor_attr(mod, name)
        mod.register_buffer(name, tensor)


def repack_decompressed_nvfp4_moe_experts(
    model: nn.Module,
    *,
    group_size: int = 16,
    expert_batch: int = 64,
    force: bool = False,
) -> dict[str, Any]:
    """Repack HF5 on-the-fly decompressed float 3D MoE experts back into compact `moe_nvfp4`.

    Processes one MoE module at a time in chunks of `expert_batch` experts (`< 250 MiB` transient
    `fp32` workspace), preserving lossless split-`gate` / `up` per-expert `weight_global_scale`s
    (`gate_up_proj_global_scale` `[E, 2I]`, `down_proj_global_scale` `[E]`).
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")
    step = max(1, int(expert_batch))

    if not force and not _quant_config_targets_nvfp4(model):
        return {
            "repacked_moe_modules": 0,
            "bytes_before": 0,
            "bytes_after": 0,
            "freed_bytes": 0,
        }

    candidates: list[nn.Module] = []
    seen: set[int] = set()
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
    for mod in model.modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        if _classify_quant_module(mod) is not None:
            continue
        gu = getattr(mod, "gate_up_proj", None)
        dn = getattr(mod, "down_proj", None)
        if (
            isinstance(gu, torch.Tensor)
            and isinstance(dn, torch.Tensor)
            and gu.ndim == 3
            and dn.ndim == 3
            and gu.dtype in float_dtypes
            and dn.dtype in float_dtypes
            and gu.device.type != "meta"
            and dn.device.type != "meta"
        ):
            candidates.append(mod)

    if not candidates:
        return {
            "repacked_moe_modules": 0,
            "bytes_before": 0,
            "bytes_after": 0,
            "freed_bytes": 0,
        }

    repacked_count = 0
    bytes_before = 0
    bytes_after = 0

    with torch.no_grad():
        for mod in candidates:
            gu = getattr(mod, "gate_up_proj", None)
            dn = getattr(mod, "down_proj", None)
            if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor)):
                continue
            if int(gu.shape[0]) != int(dn.shape[0]) or int(gu.shape[0]) <= 0:
                continue

            is_tr = _is_expert_pair_transposed(
                mod,
                (int(gu.shape[1]), int(gu.shape[2])),
                (int(dn.shape[1]), int(dn.shape[2])),
            )
            n_exp = int(gu.shape[0])
            if is_tr:
                h_dim, two_i = int(gu.shape[1]), int(gu.shape[2])
                inter_dim, dn_h = int(dn.shape[1]), int(dn.shape[2])
            else:
                two_i, h_dim = int(gu.shape[1]), int(gu.shape[2])
                dn_h, inter_dim = int(dn.shape[1]), int(dn.shape[2])

            if two_i != 2 * inter_dim or dn_h != h_dim or (h_dim % 2 != 0) or (inter_dim % 2 != 0):
                log.warning(
                    "Skipping NVFP4 MoE repack on %s due to incompatible shapes gate_up=%s down=%s",
                    type(mod).__name__,
                    tuple(gu.shape),
                    tuple(dn.shape),
                )
                continue

            mod_before = int(gu.numel() * gu.element_size() + dn.numel() * dn.element_size())
            gu_dev, dn_dev = gu.device, dn.device

            gu_packed = torch.empty((n_exp, two_i, h_dim // 2), dtype=torch.uint8, device=gu_dev)
            gu_scale = torch.empty(
                (n_exp, two_i, math.ceil(h_dim / group_size)),
                dtype=torch.float8_e4m3fn,
                device=gu_dev,
            )
            gu_global_scale = torch.empty((n_exp, two_i), dtype=torch.float32, device=gu_dev)

            for c0 in range(0, n_exp, step):
                c1 = min(n_exp, c0 + step)
                gu_view = gu[c0:c1].transpose(1, 2) if is_tr else gu[c0:c1]
                gp, gs, ggs = _quantize_nvfp4_per_expert_3d(gu_view[:, :inter_dim, :], group_size=group_size)
                gu_packed[c0:c1, :inter_dim, :].copy_(gp)
                gu_scale[c0:c1, :inter_dim, :].copy_(gs)
                gu_global_scale[c0:c1, :inter_dim].copy_(ggs.unsqueeze(1).expand(-1, inter_dim))
                del gp, gs, ggs

                up, us, ugs = _quantize_nvfp4_per_expert_3d(gu_view[:, inter_dim:, :], group_size=group_size)
                gu_packed[c0:c1, inter_dim:, :].copy_(up)
                gu_scale[c0:c1, inter_dim:, :].copy_(us)
                gu_global_scale[c0:c1, inter_dim:].copy_(ugs.unsqueeze(1).expand(-1, inter_dim))
                del up, us, ugs, gu_view

            _remove_module_tensor_attr(mod, "gate_up_proj")
            del gu

            dn_packed = torch.empty((n_exp, h_dim, inter_dim // 2), dtype=torch.uint8, device=dn_dev)
            dn_scale = torch.empty(
                (n_exp, h_dim, math.ceil(inter_dim / group_size)),
                dtype=torch.float8_e4m3fn,
                device=dn_dev,
            )
            dn_global_scale = torch.empty((n_exp,), dtype=torch.float32, device=dn_dev)

            for c0 in range(0, n_exp, step):
                c1 = min(n_exp, c0 + step)
                dn_view = dn[c0:c1].transpose(1, 2) if is_tr else dn[c0:c1]
                dp, ds, dgs = _quantize_nvfp4_per_expert_3d(dn_view, group_size=group_size)
                dn_packed[c0:c1].copy_(dp)
                dn_scale[c0:c1].copy_(ds)
                dn_global_scale[c0:c1].copy_(dgs)
                del dp, ds, dgs, dn_view

            _remove_module_tensor_attr(mod, "down_proj")
            del dn

            mod_after = sum(
                int(t.numel() * t.element_size())
                for t in (gu_packed, gu_scale, gu_global_scale, dn_packed, dn_scale, dn_global_scale)
            )
            _register_repacked_tensor(mod, "gate_up_proj_packed", gu_packed)
            _register_repacked_tensor(mod, "gate_up_proj_scale", gu_scale)
            _register_repacked_tensor(mod, "gate_up_proj_global_scale", gu_global_scale)
            _register_repacked_tensor(mod, "down_proj_packed", dn_packed)
            _register_repacked_tensor(mod, "down_proj_scale", dn_scale)
            _register_repacked_tensor(mod, "down_proj_global_scale", dn_global_scale)
            mod.group_size = int(group_size)  # type: ignore[attr-defined]
            mod._qloop_nvfp4_scale_mode = "divisor"  # type: ignore[attr-defined]

            del gu_packed, gu_scale, gu_global_scale, dn_packed, dn_scale, dn_global_scale
            bytes_before += mod_before
            bytes_after += mod_after
            repacked_count += 1

    if repacked_count > 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gib_before = bytes_before / (1024.0**3)
        gib_after = bytes_after / (1024.0**3)
        gib_freed = max(0.0, gib_before - gib_after)
        log.info(
            "repacked %d decompressed 3D MoE expert module(s) back to NVFP4: "
            "%.2f GiB -> %.2f GiB (freed %.2f GiB)",
            repacked_count,
            gib_before,
            gib_after,
            gib_freed,
        )

    return {
        "repacked_moe_modules": int(repacked_count),
        "bytes_before": int(bytes_before),
        "bytes_after": int(bytes_after),
        "freed_bytes": int(max(0, bytes_before - bytes_after)),
    }


def _bind_method_preserving_meta(fn: Any, orig_forward: Any, mod: nn.Module) -> Any:
    if isinstance(orig_forward, types.MethodType):
        fn = functools.wraps(orig_forward.__func__)(fn)
    else:
        for attr in ("__name__", "__qualname__", "__doc__", "__module__"):
            if hasattr(orig_forward, attr):
                try:
                    setattr(fn, attr, getattr(orig_forward, attr))
                except Exception:
                    pass
    return types.MethodType(fn, mod)


def _wrap_quantized_linear(
    mod: nn.Module,
    *,
    native_fwd_ok: bool = True,
    warned_classes: set[str] | None = None,
) -> None:
    if getattr(mod, "_qloop_quant_bridge_installed", False):
        return
    in_f, out_f = _linear_in_out_features(mod)
    if not isinstance(getattr(mod, "in_features", None), int):
        mod.in_features = in_f  # type: ignore[attr-defined]
    if not isinstance(getattr(mod, "out_features", None), int):
        mod.out_features = out_f  # type: ignore[attr-defined]

    had_inst_fwd = "forward" in mod.__dict__
    orig_inst_fwd = mod.__dict__.get("forward")
    orig_forward = mod.forward
    warn_set = warned_classes if warned_classes is not None else set()
    mod._qloop_native_fwd_ok = bool(native_fwd_ok)  # type: ignore[attr-defined]

    def bridged_linear_forward(_self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if _classify_quant_module(_self) is None:
            w_plain = getattr(_self, "weight", None)
            if isinstance(w_plain, torch.Tensor) and w_plain.ndim == 2:
                x_in = args[0] if args else next(v for v in kwargs.values() if isinstance(v, torch.Tensor))
                b_plain = getattr(_self, "bias", None)
                b_cast = (
                    b_plain.to(device=x_in.device, dtype=x_in.dtype)
                    if isinstance(b_plain, torch.Tensor)
                    else None
                )
                return F.linear(x_in, w_plain.to(device=x_in.device, dtype=x_in.dtype), b_cast)
        if not (torch.is_grad_enabled() and _any_tensor_requires_grad(args, kwargs)):
            if getattr(_self, "_qloop_native_fwd_ok", False):
                try:
                    return orig_forward(*args, **kwargs)
                except (ImportError, ModuleNotFoundError, NotImplementedError) as exc:
                    _self._qloop_native_fwd_ok = False  # type: ignore[attr-defined]
                    cls_name = type(_self).__name__
                    if cls_name not in warn_set:
                        warn_set.add(cls_name)
                        log.warning(
                            "Native quantized linear kernel failed at runtime on %s (%s: %s); "
                            "switching to transient PyTorch fallback.",
                            cls_name,
                            type(exc).__name__,
                            exc,
                        )
            return _fallback_linear_nograd(_self, args, kwargs)
        x = args[0] if args else next(v for v in kwargs.values() if isinstance(v, torch.Tensor))
        bias = getattr(_self, "bias", None)
        if not isinstance(bias, torch.Tensor):
            bias = None
        return _QuantLinearAutogradFn.apply(x, bias, _self)

    mod._qloop_had_inst_forward = had_inst_fwd  # type: ignore[attr-defined]
    mod._qloop_orig_inst_forward = orig_inst_fwd  # type: ignore[attr-defined]
    mod._qloop_orig_forward = orig_forward  # type: ignore[attr-defined]
    mod._qloop_quant_bridge_installed = True  # type: ignore[attr-defined]
    mod.forward = _bind_method_preserving_meta(bridged_linear_forward, orig_forward, mod)  # type: ignore[method-assign]


def _wrap_quantized_moe_experts(
    mod: nn.Module,
    *,
    native_fwd_ok: bool = True,
    warned_classes: set[str] | None = None,
) -> None:
    if getattr(mod, "_qloop_quant_bridge_installed", False):
        return
    had_inst_fwd = "forward" in mod.__dict__
    orig_inst_fwd = mod.__dict__.get("forward")
    orig_forward = mod.forward
    warn_set = warned_classes if warned_classes is not None else set()
    mod._qloop_native_fwd_ok = bool(native_fwd_ok)  # type: ignore[attr-defined]

    def bridged_moe_forward(_self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if _classify_quant_module(_self) is None:
            if not (torch.is_grad_enabled() and _any_tensor_requires_grad(args, kwargs)):
                return _fallback_moe_nograd(_self, args, kwargs)
            hidden_d, top_idx_d, top_w_d = _parse_moe_forward_args(args, kwargs)
            orig_shape_d = hidden_d.shape
            flat_h_d = hidden_d.reshape(-1, orig_shape_d[-1])
            idx_2d_d = top_idx_d.reshape(flat_h_d.shape[0], -1).long()
            w_2d_d = top_w_d.reshape(flat_h_d.shape[0], -1)
            return _QuantMoERoutedAutogradFn.apply(flat_h_d, idx_2d_d, w_2d_d, _self).reshape(orig_shape_d)
        if not (torch.is_grad_enabled() and _any_tensor_requires_grad(args, kwargs)):
            if getattr(_self, "_qloop_native_fwd_ok", False):
                try:
                    return orig_forward(*args, **kwargs)
                except (ImportError, ModuleNotFoundError, NotImplementedError) as exc:
                    _self._qloop_native_fwd_ok = False  # type: ignore[attr-defined]
                    cls_name = type(_self).__name__
                    if cls_name not in warn_set:
                        warn_set.add(cls_name)
                        log.warning(
                            "Native quantized MoE kernel failed at runtime on %s (%s: %s); "
                            "switching to transient PyTorch fallback.",
                            cls_name,
                            type(exc).__name__,
                            exc,
                        )
            return _fallback_moe_nograd(_self, args, kwargs)
        hidden, top_idx, top_w = _parse_moe_forward_args(args, kwargs)
        orig_shape = hidden.shape
        flat_h = hidden.reshape(-1, orig_shape[-1])
        idx_2d = top_idx.reshape(flat_h.shape[0], -1).long()
        w_2d = top_w.reshape(flat_h.shape[0], -1)
        flat_out = _QuantMoERoutedAutogradFn.apply(flat_h, idx_2d, w_2d, _self)
        return flat_out.reshape(orig_shape)

    mod._qloop_had_inst_forward = had_inst_fwd  # type: ignore[attr-defined]
    mod._qloop_orig_inst_forward = orig_inst_fwd  # type: ignore[attr-defined]
    mod._qloop_orig_forward = orig_forward  # type: ignore[attr-defined]
    mod._qloop_quant_bridge_installed = True  # type: ignore[attr-defined]
    mod.forward = _bind_method_preserving_meta(bridged_moe_forward, orig_forward, mod)  # type: ignore[method-assign]


def unwrap_quantized_autograd_bridge(model: nn.Module) -> int:
    """Restore pre-bridge `.forward` descriptor/instance bindings on bridged modules."""
    restored = 0
    seen: set[int] = set()
    for mod in model.modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        if not getattr(mod, "_qloop_quant_bridge_installed", False):
            continue
        if getattr(mod, "_qloop_had_inst_forward", False):
            mod.forward = mod._qloop_orig_inst_forward  # type: ignore[method-assign,attr-defined]
        else:
            mod.__dict__.pop("forward", None)
        for attr in (
            "_qloop_quant_bridge_installed",
            "_qloop_orig_forward",
            "_qloop_orig_inst_forward",
            "_qloop_had_inst_forward",
            "_qloop_native_fwd_ok",
            "_qloop_probed_device",
        ):
            mod.__dict__.pop(attr, None)
        restored += 1
    return restored


def _layout_probe_key(mod: nn.Module, kind: str, dev: torch.device) -> tuple[Any, ...]:
    if getattr(mod, "_qloop_quant_bridge_installed", False):
        inst_fwd = vars(mod).get("_qloop_orig_inst_forward")
    else:
        inst_fwd = vars(mod).get("forward")
    if isinstance(inst_fwd, types.MethodType):
        inst_fwd = inst_fwd.__func__
    if kind == "linear_fp8":
        sname, s = _resolve_linear_fp8_scale(mod, mod.weight)
        return (kind, type(mod), inst_fwd, mod.weight.dtype, sname, None if s is None else s.ndim, str(dev))
    if kind == "linear_nvfp4":
        wp = getattr(mod, "weight_packed", None)
        if not isinstance(wp, torch.Tensor):
            wp = mod.weight
        gs_name, _ = _first_global_scale_attr(mod, ("weight_global_scale", "global_scale", "weight_scale_2"))
        return (kind, type(mod), inst_fwd, wp.dtype, gs_name, str(dev))
    if kind == "moe_fp8":
        sname, gu_s = _resolve_moe_fp8_scale(mod, mod.gate_up_proj, role="gu")
        return (kind, type(mod), inst_fwd, mod.gate_up_proj.dtype, sname, None if gu_s is None else gu_s.ndim, str(dev))
    gu_p = getattr(mod, "gate_up_proj_packed", None)
    if not isinstance(gu_p, torch.Tensor):
        gu_p = mod.gate_up_proj
    gs_name, _ = _first_global_scale_attr(
        mod,
        ("gate_up_proj_global_scale", "gate_up_global_scale", "gate_up_proj_scale_2"),
    )
    return (kind, type(mod), inst_fwd, gu_p.dtype, gs_name, str(dev))


def install_quantized_autograd_bridge(model: nn.Module) -> dict[str, Any]:
    """Micro-probe quantized linear & MoE modules and install transient `dL/dx` + `no_grad` bridges.

    Idempotent: already-bridged modules are counted and skipped without double-wrapping.
    Native inference kernels execute at full Blackwell speed under `no_grad()` when `native_fwd_ok`;
    otherwise modules transparently fall back to transient `bf16` Tensor Core execution.
    """
    qmeta = detect_model_quantization(model)
    seen: set[int] = set()
    probe_cache: dict[tuple[Any, ...], tuple[bool, bool]] = {}
    scale_mode_cache: dict[tuple[Any, ...], str] = {}
    warned_classes: set[str] = set()

    bridged_linear = 0
    bridged_moe = 0
    native_fwd_ok_count = 0
    native_grad_ok = 0
    already_bridged = 0

    for mod in model.modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        kind = _classify_quant_module(mod)
        if kind is None:
            continue

        if kind in ("linear_fp8", "linear_nvfp4"):
            in_f, out_f = _linear_in_out_features(mod)
            if not isinstance(getattr(mod, "in_features", None), int):
                mod.in_features = in_f  # type: ignore[attr-defined]
            if not isinstance(getattr(mod, "out_features", None), int):
                mod.out_features = out_f  # type: ignore[attr-defined]
            for t_attr in ("weight", "weight_packed"):
                t_val = getattr(mod, t_attr, None)
                if isinstance(t_val, torch.Tensor):
                    try:
                        object.__setattr__(t_val, "_qloop_quant_owner_ref", weakref.ref(mod))
                    except Exception:
                        pass

        dev = _first_module_device(mod)
        if getattr(mod, "_qloop_quant_bridge_installed", False):
            already_bridged += 1
            if getattr(mod, "_qloop_probed_device", str(dev)) != str(dev):
                act_dtype = _infer_activation_dtype(model, dev)
                pkey = _layout_probe_key(mod, kind, dev)
                if pkey not in probe_cache:
                    if kind in ("linear_fp8", "linear_nvfp4"):
                        probe_cache[pkey] = _micro_probe_linear(mod, act_dtype)
                    else:
                        probe_cache[pkey] = _micro_probe_moe_experts(mod, act_dtype)
                fwd_ok, _ = probe_cache[pkey]
                mod._qloop_native_fwd_ok = bool(fwd_ok)  # type: ignore[attr-defined]
                mod._qloop_probed_device = str(dev)  # type: ignore[attr-defined]
            if getattr(mod, "_qloop_native_fwd_ok", False):
                native_fwd_ok_count += 1
            continue

        act_dtype = _infer_activation_dtype(model, dev)
        pkey = _layout_probe_key(mod, kind, dev)

        if pkey not in probe_cache:
            if kind in ("linear_fp8", "linear_nvfp4"):
                probe_cache[pkey] = _micro_probe_linear(mod, act_dtype)
            else:
                probe_cache[pkey] = _micro_probe_moe_experts(mod, act_dtype)
            cal_mode = getattr(mod, "_qloop_nvfp4_scale_mode", None)
            if isinstance(cal_mode, str):
                scale_mode_cache[pkey] = cal_mode
        elif pkey in scale_mode_cache and getattr(mod, "_qloop_nvfp4_scale_mode", None) is None:
            mod._qloop_nvfp4_scale_mode = scale_mode_cache[pkey]  # type: ignore[attr-defined]

        fwd_ok, grad_ok = probe_cache[pkey]
        mod._qloop_native_fwd_ok = bool(fwd_ok)  # type: ignore[attr-defined]
        mod._qloop_probed_device = str(dev)  # type: ignore[attr-defined]
        if fwd_ok:
            native_fwd_ok_count += 1
        if grad_ok:
            native_grad_ok += 1
            continue

        if kind in ("linear_fp8", "linear_nvfp4"):
            _wrap_quantized_linear(mod, native_fwd_ok=fwd_ok, warned_classes=warned_classes)
            bridged_linear += 1
        else:
            _wrap_quantized_moe_experts(mod, native_fwd_ok=fwd_ok, warned_classes=warned_classes)
            bridged_moe += 1

    total_quant = (
        qmeta["linear_fp8_count"]
        + qmeta["linear_nvfp4_count"]
        + qmeta["moe_fp8_count"]
        + qmeta["moe_nvfp4_count"]
    )
    return {
        **qmeta,
        "total_quantized_modules": int(total_quant),
        "bridged_linear_count": int(bridged_linear),
        "bridged_moe_count": int(bridged_moe),
        "bridged_total": int(bridged_linear + bridged_moe + already_bridged),
        "already_bridged_count": int(already_bridged),
        "native_fwd_ok_count": int(native_fwd_ok_count),
        "native_grad_ok_count": int(native_grad_ok),
        "probed_layouts": len(probe_cache),
    }


__all__ = [
    "FP8_DTYPES",
    "NVFP4_E2M1_TABLE",
    "auto_dequant_expert_fn",
    "dequantize_fp8_tensor",
    "dequantize_linear_module",
    "dequantize_nvfp4_tensor",
    "detect_model_quantization",
    "install_quantized_autograd_bridge",
    "is_quantized_module",
    "quantize_fp8_blockwise",
    "quantize_nvfp4_tensor",
    "repack_decompressed_nvfp4_moe_experts",
    "unwrap_quantized_autograd_bridge",
]
