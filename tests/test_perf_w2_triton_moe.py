"""Wave 2.1 + Wave 2.2 verification suite for Pure-Triton Blackwell `sm_120` Grouped MoE GEMM.

Covers:
  1. Env toggles (`QLOOP_W2_TRITON_MOE`, `QLOOP_W2_TRITON_W8A8`), `sm_89`/`sm_120` capability checks,
     and SMEM-budget-safe launch configs (`<= 99 KB` on `sm_120`, decode `BLOCK_M=16`, train `BLOCK_M=64`).
  2. NVFP4 (`W4A16`) & FP8 (`W8A16`/`W8A8`) projection/module resolvers & layout guards
     (transposed weights, `group_size != 16`, non-contiguous tensors, odd `N`, `K % 16 != 0`, unsupported dtype).
  3. Full CPU autograd integration (forward, checkpoint recompute Sub-path A1 with `saved_gu_w=None,
     saved_dn_w=None`, uncheckpointed Fast path B, `no_grad` decode, sentinels, empty experts,
     non-standard `act_fn`, zero `_dequant_experts_chunk` calls, zero host syncs, zero tensor leaks,
     and one-time runtime fallback warning).
  4. Static Triton AST audit verifying all 7 `@triton.jit` kernels exist, use `tl.int64` pointer math,
     and avoid unsupported `in (...)` comparisons.
  5. Live CUDA/Triton parity tests (`@pytest.mark.skipif(not torch.cuda.is_available(), ...)`) for:
       - W2.1 NVFP4 `W4A16` fwd + bwd `dX` + end-to-end `_QuantMoERoutedAutogradFn` (decode `B=1` & `B=8`
         sparse `E=256`, training `N_tok=2048` unbalanced, `"divisor"` & `"multiplier"`, scalar/per-expert/per-row `gs`)
       - W2.2 FP8 `W8A16` fwd + bwd `dX` + end-to-end MoE across `[128,128]`, `[16,16]`, per-row, per-expert, scalar
       - W2.2 FP8 blockwise `[128,128]` `W8A8` dynamic quantizer + fwd + bwd `dX` + end-to-end MoE (`sm >= 89`)
"""
from __future__ import annotations

import ast
import gc
import logging
import math
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

import qloop.model.quant_autograd as qa
from qloop.model.quant_autograd import (
    _W2_NVFP4_AUTO_MAX_NTOK,
    _fp8_grouped_gemm_bwd_dx,
    _fp8_grouped_gemm_fwd,
    _maybe_w2_triton_moe_backward_dx,
    _nvfp4_grouped_gemm_bwd_dx,
    _nvfp4_grouped_gemm_fwd,
    _quantize_act_fp8_block128,
    _resolve_w2_fp8_proj,
    _resolve_w2_nvfp4_proj,
    _resolve_w2_triton_moe_dispatch,
    _resolve_w2_triton_moe_spec,
    _w2_nvfp4_auto_max_ntok,
    _w2_triton_moe_enabled,
    _w2_triton_moe_launch_cfg,
    _w2_triton_w8a8_eligible,
    dequantize_fp8_tensor,
    dequantize_nvfp4_tensor,
    install_quantized_autograd_bridge,
    quantize_fp8_blockwise,
    quantize_nvfp4_tensor,
)

# ==============================================================================
# Shared test fixtures & helpers
# ==============================================================================


class _ZeroHostSyncGuard(TorchDispatchMode):
    """Fail if any host-synchronizing ATen op runs during zero-sync Wave 2 MoE dispatch."""

    _FORBIDDEN = frozenset(
        {
            "aten._local_scalar_dense.default",
            "aten.item.default",
            "aten.nonzero.default",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        name = str(func)
        if name in self._FORBIDDEN:
            self.violations.append(name)
        return func(*args, **(kwargs or {}))


class _MockFP8Experts(nn.Module):
    def __init__(
        self,
        gu_f32: torch.Tensor,
        dn_f32: torch.Tensor,
        *,
        block_size: tuple[int, int] | None = (128, 128),
        scale_kind: str = "block",
        transposed: bool = False,
        act_fn: Any = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(gu_f32.shape[0])
        self.hidden_size = int(gu_f32.shape[2])
        self.moe_intermediate_size = int(dn_f32.shape[2])
        self.act_fn = act_fn if act_fn is not None else F.silu
        if block_size is not None:
            self.weight_block_size = list(block_size)

        gu_src = gu_f32.transpose(1, 2).contiguous() if transposed else gu_f32.contiguous()
        dn_src = dn_f32.transpose(1, 2).contiguous() if transposed else dn_f32.contiguous()

        if scale_kind == "block":
            assert block_size is not None
            gu_q, gu_s = quantize_fp8_blockwise(gu_src, block_size=block_size)
            dn_q, dn_s = quantize_fp8_blockwise(dn_src, block_size=block_size)
        elif scale_kind == "flat_2d":
            assert block_size is not None
            gu_q, gu_s_3d = quantize_fp8_blockwise(gu_src, block_size=block_size)
            dn_q, dn_s_3d = quantize_fp8_blockwise(dn_src, block_size=block_size)
            gu_s = gu_s_3d.reshape(gu_s_3d.shape[0] * gu_s_3d.shape[1], gu_s_3d.shape[2]).contiguous()
            dn_s = dn_s_3d.reshape(dn_s_3d.shape[0] * dn_s_3d.shape[1], dn_s_3d.shape[2]).contiguous()
        elif scale_kind == "per_row":
            gu_s = (gu_src.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).to(torch.float32)
            dn_s = (dn_src.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).to(torch.float32)
            gu_q = (gu_src / gu_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            dn_q = (dn_src / dn_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        elif scale_kind == "per_expert":
            gu_s = (gu_src.abs().amax(dim=(1, 2)) / 448.0).clamp_min(1e-6).to(torch.float32)
            dn_s = (dn_src.abs().amax(dim=(1, 2)) / 448.0).clamp_min(1e-6).to(torch.float32)
            gu_q = (gu_src / gu_s[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            dn_q = (dn_src / dn_s[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        elif scale_kind == "scalar":
            gu_s = (gu_src.abs().amax() / 448.0).clamp_min(1e-6).to(torch.float32)
            dn_s = (dn_src.abs().amax() / 448.0).clamp_min(1e-6).to(torch.float32)
            gu_q = (gu_src / gu_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            dn_q = (dn_src / dn_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        else:
            raise ValueError(f"unknown scale_kind={scale_kind!r}")

        self.register_buffer("gate_up_proj", gu_q)
        self.register_buffer("gate_up_proj_scale_inv", gu_s)
        self.register_buffer("down_proj", dn_q)
        self.register_buffer("down_proj_scale_inv", dn_s)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Simulate inference-only native kernel dropping gradients
        with torch.no_grad():
            return qa._moe_routed_forward_chunked(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                top_k_index.reshape(-1, top_k_index.shape[-1]).long(),
                top_k_weights.reshape(-1, top_k_weights.shape[-1]),
                self,
            ).reshape(hidden_states.shape)


class _MockNVFP4Experts(nn.Module):
    def __init__(
        self,
        gu_f32: torch.Tensor,
        dn_f32: torch.Tensor,
        *,
        group_size: int = 16,
        gs_kind: str = "scalar",
        scale_mode: str = "divisor",
        scale_dtype: torch.dtype = torch.float8_e4m3fn,
        transposed: bool = False,
        act_fn: Any = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(gu_f32.shape[0])
        self.hidden_size = int(gu_f32.shape[2])
        self.moe_intermediate_size = int(dn_f32.shape[2])
        self.group_size = group_size
        self.act_fn = act_fn if act_fn is not None else F.silu
        self._qloop_nvfp4_scale_mode = scale_mode

        gu_src = gu_f32.transpose(1, 2).contiguous() if transposed else gu_f32.contiguous()
        dn_src = dn_f32.transpose(1, 2).contiguous() if transposed else dn_f32.contiguous()

        gu_p, gu_s, gu_gs_base = quantize_nvfp4_tensor(gu_src, group_size=group_size)
        dn_p, dn_s, dn_gs_base = quantize_nvfp4_tensor(dn_src, group_size=group_size)
        gu_s = gu_s.to(scale_dtype).contiguous()
        dn_s = dn_s.to(scale_dtype).contiguous()

        e_cnt = int(gu_p.shape[0])
        g_gen = torch.Generator().manual_seed(919)

        def _make_gs(base: torch.Tensor, n_dim: int) -> torch.Tensor | None:
            if gs_kind == "none":
                return None
            if gs_kind == "scalar":
                val = base.float()
            elif gs_kind == "per_expert":
                val = (
                    (torch.rand(e_cnt, 1, 1, generator=g_gen) * 1.5 + 0.5).to(
                        device=base.device, dtype=torch.float32
                    )
                    * base.float()
                )
            elif gs_kind == "per_row":
                val = (
                    (torch.rand(e_cnt, n_dim, 1, generator=g_gen) * 1.5 + 0.5).to(
                        device=base.device, dtype=torch.float32
                    )
                    * base.float()
                )
            else:
                raise ValueError(f"unknown gs_kind={gs_kind!r}")
            return (1.0 / val) if scale_mode == "multiplier" else val

        self.register_buffer("gate_up_proj_packed", gu_p.contiguous())
        self.register_buffer("gate_up_proj_scale", gu_s)
        self.register_buffer("down_proj_packed", dn_p.contiguous())
        self.register_buffer("down_proj_scale", dn_s)

        gu_gs = _make_gs(gu_gs_base, int(gu_p.shape[1]))
        dn_gs = _make_gs(dn_gs_base, int(dn_p.shape[1]))
        if gu_gs is not None:
            self.register_buffer("gate_up_proj_global_scale", gu_gs)
        if dn_gs is not None:
            self.register_buffer("down_proj_global_scale", dn_gs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            return qa._moe_routed_forward_chunked(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                top_k_index.reshape(-1, top_k_index.shape[-1]).long(),
                top_k_weights.reshape(-1, top_k_weights.shape[-1]),
                self,
            ).reshape(hidden_states.shape)


def _reference_moe_autograd(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    experts_mod: nn.Module,
) -> torch.Tensor:
    n_exp = qa._num_experts_of(experts_mod)
    act_fn = getattr(experts_mod, "act_fn", None) or F.silu
    out = torch.zeros_like(flat_hidden)
    n_tok, k_slots = int(top_k_index.shape[0]), int(top_k_index.shape[1])
    for e in range(n_exp):
        gu_e, dn_e = qa._dequant_single_expert(experts_mod, e, dtype=flat_hidden.dtype)
        gu_e = gu_e.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
        dn_e = dn_e.to(device=flat_hidden.device, dtype=flat_hidden.dtype)
        for t in range(n_tok):
            for s in range(k_slots):
                if int(top_k_index[t, s].item()) == e:
                    g, u = F.linear(flat_hidden[t : t + 1], gu_e).chunk(2, dim=-1)
                    y = F.linear(act_fn(g) * u, dn_e)
                    out[t : t + 1] = out[t : t + 1] + y * top_k_weights[t, s].to(y.dtype)
    return out


def _ref_grouped_gemm_fwd(x: torch.Tensor, w_deq: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Reference `Y = X @ W^T` over grouped `offs` (`int32[E]`)."""
    out = torch.empty((int(x.shape[0]), int(w_deq.shape[1])), device=x.device, dtype=x.dtype)
    offs_l = [int(v) for v in offs.tolist()]
    prev = 0
    for e, end in enumerate(offs_l):
        if end > prev:
            out[prev:end] = F.linear(x[prev:end], w_deq[e].to(dtype=x.dtype))
        prev = end
    return out


def _ref_grouped_gemm_bwd_dx(dy: torch.Tensor, w_deq: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Reference `dX = dY @ W` over grouped `offs` (`int32[E]`)."""
    out = torch.empty((int(dy.shape[0]), int(w_deq.shape[2])), device=dy.device, dtype=dy.dtype)
    offs_l = [int(v) for v in offs.tolist()]
    prev = 0
    for e, end in enumerate(offs_l):
        if end > prev:
            out[prev:end] = torch.matmul(dy[prev:end], w_deq[e].to(dtype=dy.dtype))
        prev = end
    return out


def _dequant_spec_proj(proj: qa._W2NVFP4ProjSpec | qa._W2FP8ProjSpec, dtype: torch.dtype) -> torch.Tensor:
    """Exact CPU/GPU reference weight dequantization directly from a resolved Wave 2 projection spec."""
    if isinstance(proj, qa._W2NVFP4ProjSpec):
        if proj.gs_mode == 0:
            gs_arg: torch.Tensor | None = None
        elif proj.gs_mode == 1:
            gs_arg = proj.gs_t.reshape(())
        elif proj.gs_mode == 2:
            gs_arg = proj.gs_t.reshape(proj.n_exp, 1, 1)
        else:
            gs_arg = proj.gs_t.reshape(proj.n_exp, proj.n_dim, 1)
        mode = "divisor" if proj.is_divisor else "multiplier"
        return dequantize_nvfp4_tensor(
            proj.u8,
            proj.scale,
            gs_arg,
            dtype=dtype,
            group_size=16,
            global_scale_mode=mode,
        )
    return dequantize_fp8_tensor(proj.w, proj.s_c, dtype=dtype, block_size=(proj.bm, proj.bn))


def _make_cpu_mock_w2_kernels(
    call_log: list[tuple[str, str, tuple[int, ...]]],
) -> tuple[Any, Any]:
    """Build pure-PyTorch mock Wave 2 projection launchers (zero `.tolist()` syncs via masked gather)."""

    def _run_grouped(
        a: torch.Tensor,
        w_3d: torch.Tensor,
        offs: torch.Tensor,
        *,
        transpose_w: bool,
    ) -> torch.Tensor:
        # Compute grouped GEMM without `.tolist()` or `.item()` so `_ZeroHostSyncGuard` stays 100% clean!
        n_tok = int(a.shape[0])
        if n_tok == 0:
            out_dim = int(w_3d.shape[1] if transpose_w else w_3d.shape[2])
            return torch.empty((0, out_dim), device=a.device, dtype=a.dtype)
        # Map each row index r in [0, n_tok) to its expert e = sum(offs <= r)
        row_ids = torch.arange(n_tok, device=a.device, dtype=torch.int32)
        e_per_row = (offs.unsqueeze(0) <= row_ids.unsqueeze(1)).sum(dim=1).long()
        w_per_row = w_3d.index_select(0, e_per_row)  # [M, N, K]
        if transpose_w:
            # a [M, 1, K] @ w^T [M, K, N] -> [M, N]
            return torch.bmm(a.unsqueeze(1), w_per_row.transpose(1, 2)).squeeze(1)
        # a [M, 1, N] @ w [M, N, K] -> [M, K]
        return torch.bmm(a.unsqueeze(1), w_per_row).squeeze(1)

    def _mock_fwd(x: torch.Tensor, proj: qa._W2NVFP4ProjSpec | qa._W2FP8ProjSpec, offs: torch.Tensor) -> torch.Tensor:
        kind = "nvfp4" if isinstance(proj, qa._W2NVFP4ProjSpec) else "fp8"
        call_log.append(("fwd", kind, tuple(x.shape)))
        w_deq = _dequant_spec_proj(proj, dtype=x.dtype)
        return _run_grouped(x, w_deq, offs, transpose_w=True)

    def _mock_bwd(
        dy: torch.Tensor, proj: qa._W2NVFP4ProjSpec | qa._W2FP8ProjSpec, offs: torch.Tensor
    ) -> torch.Tensor:
        kind = "nvfp4" if isinstance(proj, qa._W2NVFP4ProjSpec) else "fp8"
        call_log.append(("bwd_dx", kind, tuple(dy.shape)))
        w_deq = _dequant_spec_proj(proj, dtype=dy.dtype)
        return _run_grouped(dy, w_deq, offs, transpose_w=False)

    return _mock_fwd, _mock_bwd


# ==============================================================================
# 1. CPU Tests: Env Toggles, Capability Probes, Launch Configs & SMEM Budget
# ==============================================================================


def test_w2_env_toggles_and_w8a8_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = torch.device("cpu")
    cuda0 = torch.device("cuda:0")
    fp8_e4m3 = torch.float8_e4m3fn
    fp8_e5m2 = torch.float8_e5m2

    # CPU is always disabled regardless of toggle
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "1")
    assert _w2_triton_moe_enabled(cpu) is False

    # Simulate Triton available on CUDA
    monkeypatch.setattr(qa, "_HAS_TRITON", True)
    monkeypatch.delenv("QLOOP_W2_TRITON_MOE", raising=False)
    assert _w2_triton_moe_enabled(cuda0) is True
    for off_val in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("QLOOP_W2_TRITON_MOE", off_val)
        assert _w2_triton_moe_enabled(cuda0) is False
    for on_val in ("1", "true", "ON", "yes", "auto", "unknown_fallback_auto"):
        monkeypatch.setenv("QLOOP_W2_TRITON_MOE", on_val)
        assert _w2_triton_moe_enabled(cuda0) is True

    # W8A8 capability, threshold, shape, dtype, and override checks
    monkeypatch.delenv("QLOOP_W2_TRITON_W8A8", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    # Eligible on sm_120, bf16, e4m3fn, [128,128], N%128==0, K%128==0, N_tok >= 512
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 512, 1024, 2048, 8, 16, 128, 128) is True
    # Below N_tok=512 threshold -> auto selects W8A16
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 256, 1024, 2048, 8, 16, 128, 128) is False
    # `QLOOP_W2_TRITON_W8A8=1` forces W8A8 even for smaller N_tok
    monkeypatch.setenv("QLOOP_W2_TRITON_W8A8", "1")
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 64, 1024, 2048, 8, 16, 128, 128) is True
    # `force_w8a16=True` always wins
    assert (
        _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128, force_w8a16=True)
        is False
    )
    # `QLOOP_W2_TRITON_W8A8=0` disables W8A8 -> exact W8A16
    monkeypatch.setenv("QLOOP_W2_TRITON_W8A8", "0")
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128) is False

    # Rejected cases even when `auto` & N_tok=2048
    monkeypatch.setenv("QLOOP_W2_TRITON_W8A8", "auto")
    assert _w2_triton_w8a8_eligible(cuda0, torch.float16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128) is False
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e5m2, 2048, 1024, 2048, 8, 16, 128, 128) is False
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 16, 32, 64, 64) is False
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1000, 2048, 8, 16, 128, 128) is False
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 192, 8, 2, 128, 128) is False
    assert _w2_triton_w8a8_eligible(cpu, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128) is False

    # Pre-Ada sm_80 does not run FP8 W8A8 Tensor-Core GEMM
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 0))
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128) is False
    # Ada sm_89 is eligible
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    assert _w2_triton_w8a8_eligible(cuda0, torch.bfloat16, fp8_e4m3, 2048, 1024, 2048, 8, 16, 128, 128) is True


def test_w2_launch_configs_and_sm120_smem_budget() -> None:
    max_sm120_smem = 101_376  # GB202 / RTX PRO 6000 Blackwell Server Edition opt-in limit

    # Decode B=1 (N_tok=8, E=256) -> BLOCK_M=16, grid_z=1, num_stages=2
    bm, bn, bk, gz, nw, ns = _w2_triton_moe_launch_cfg(8, 256)
    assert (bm, bn, bk, gz, nw, ns) == (16, 64, 64, 1, 4, 2)
    assert (bm * bk * 2 + bn * bk * 1) * ns + (bn * bk * 2) <= max_sm120_smem

    # Decode B=32 (N_tok=256, E=256) -> BLOCK_M=16, grid_z=1
    bm, bn, bk, gz, nw, ns = _w2_triton_moe_launch_cfg(256, 256)
    assert (bm, bn, bk, gz, nw, ns) == (16, 64, 64, 1, 4, 2)

    # Training unbalanced (N_tok=2048, E=256) -> BLOCK_M=64, grid_z=2, num_stages=2
    bm, bn, bk, gz, nw, ns = _w2_triton_moe_launch_cfg(2048, 256)
    assert (bm, bn, bk, nw, ns) == (64, 64, 64, 4, 2)
    assert gz == 2
    assert (bm * bk * 2 + bn * bk * 1) * ns + (bn * bk * 2) <= max_sm120_smem

    # Large training batch (N_tok=32768, E=256) -> BLOCK_M=64, grid_z=4
    bm, bn, bk, gz, nw, ns = _w2_triton_moe_launch_cfg(32768, 256)
    assert (bm, bn, bk, gz, nw, ns) == (64, 64, 64, 4, 4, 2)

    # W8A8 forward & backward SMEM <= 32 KB << 99 KB
    bm_f, bn_f, bk_f, gz_f, nw_f, ns_f = _w2_triton_moe_launch_cfg(16384, 256, w8a8=True, is_bwd=False)
    assert (bm_f, bn_f, bk_f, nw_f, ns_f) == (64, 64, 128, 4, 2)
    assert gz_f >= 2
    assert (bm_f * bk_f * 1 + bn_f * bk_f * 1) * ns_f == 32_768 <= max_sm120_smem

    bm_b, bn_b, bk_b, gz_b, nw_b, ns_b = _w2_triton_moe_launch_cfg(16384, 256, w8a8=True, is_bwd=True)
    assert (bm_b, bn_b, bk_b, nw_b, ns_b) == (64, 128, 64, 4, 2)
    assert gz_b >= 2
    assert (bm_b * bn_b * 1 + bn_b * bk_b * 1) * ns_b == 32_768 <= max_sm120_smem


def test_w2_nvfp4_auto_crossover_threshold_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(111)
    n_exp, h_dim, i_dim = 4, 32, 16
    gu = torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)

    nvfp4_mod = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind="scalar", scale_mode="divisor")
    fp8_mod = _MockFP8Experts(gu, dn, block_size=(16, 16), scale_kind="block")

    monkeypatch.setattr(qa, "_w2_triton_moe_enabled", lambda _dev: True)
    bwd_calls: list[tuple[str, tuple[int, ...]]] = []

    def _spy_bwd_dx(
        dy: torch.Tensor,
        proj: qa._W2NVFP4ProjSpec | qa._W2FP8ProjSpec,
        _offs: torch.Tensor,
    ) -> torch.Tensor:
        kind = "nvfp4" if isinstance(proj, qa._W2NVFP4ProjSpec) else "fp8"
        bwd_calls.append((kind, tuple(dy.shape)))
        return torch.zeros((int(dy.shape[0]), proj.k_dim), device=dy.device, dtype=dy.dtype)

    monkeypatch.setattr(qa, "_w2_triton_proj_bwd_dx", _spy_bwd_dx)

    x_stub = torch.zeros((1, h_dim), dtype=torch.bfloat16)
    gu_stub = torch.zeros((1, 2 * i_dim), dtype=torch.bfloat16)
    gy_stub = torch.zeros((1, h_dim), dtype=torch.bfloat16)

    def _fwd_spec(mod: nn.Module, n_total: int) -> qa._W2TritonMoESpec | None:
        top_idx = torch.zeros((n_total, 1), dtype=torch.long)
        return _resolve_w2_triton_moe_dispatch(x_stub, top_idx, mod, n_exp, 256, True)

    def _bwd_out(mod: nn.Module, n_total: int) -> torch.Tensor | None:
        bwd_calls.clear()
        offs = torch.tensor([n_total] * n_exp, dtype=torch.int32)
        return _maybe_w2_triton_moe_backward_dx(
            mod,
            gu_stub.expand(n_total, 2 * i_dim),
            gy_stub.expand(n_total, h_dim),
            offs,
        )

    # 1) Default `auto` threshold is 16384: NVFP4 allowed for n_total <= 16384, returns None for n_total > 16384
    monkeypatch.delenv("QLOOP_W2_TRITON_MOE", raising=False)
    monkeypatch.delenv("QLOOP_W2_NVFP4_MAX_NTOK", raising=False)
    assert _W2_NVFP4_AUTO_MAX_NTOK == 16384
    assert _w2_nvfp4_auto_max_ntok() == 16384

    for mode_val in (None, "auto"):
        if mode_val is None:
            monkeypatch.delenv("QLOOP_W2_TRITON_MOE", raising=False)
        else:
            monkeypatch.setenv("QLOOP_W2_TRITON_MOE", mode_val)

        spec_ok = _fwd_spec(nvfp4_mod, 16384)
        assert spec_ok is not None and spec_ok.kind == "moe_nvfp4"
        dx_ok = _bwd_out(nvfp4_mod, 16384)
        assert dx_ok is not None and dx_ok.shape == (16384, h_dim)
        assert [c[0] for c in bwd_calls] == ["nvfp4", "nvfp4"]

        for giant_ntok in (16385, 131072):
            assert _fwd_spec(nvfp4_mod, giant_ntok) is None
            assert _bwd_out(nvfp4_mod, giant_ntok) is None
            assert bwd_calls == []

    # 2) `QLOOP_W2_TRITON_MOE=1` overrides crossover and allows NVFP4 for n_total > 16384
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "1")
    for giant_ntok in (16385, 131072):
        spec_forced = _fwd_spec(nvfp4_mod, giant_ntok)
        assert spec_forced is not None and spec_forced.kind == "moe_nvfp4"
        dx_forced = _bwd_out(nvfp4_mod, giant_ntok)
        assert dx_forced is not None and dx_forced.shape == (giant_ntok, h_dim)
        assert [c[0] for c in bwd_calls] == ["nvfp4", "nvfp4"]

    # 3) `QLOOP_W2_NVFP4_MAX_NTOK` customizes threshold cleanly (with invalid/empty fallback to 16384)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "auto")
    monkeypatch.setenv("QLOOP_W2_NVFP4_MAX_NTOK", "64")
    assert _w2_nvfp4_auto_max_ntok() == 64
    spec_c_ok = _fwd_spec(nvfp4_mod, 64)
    assert spec_c_ok is not None and spec_c_ok.kind == "moe_nvfp4"
    dx_c_ok = _bwd_out(nvfp4_mod, 64)
    assert dx_c_ok is not None and dx_c_ok.shape == (64, h_dim)
    assert _fwd_spec(nvfp4_mod, 65) is None
    assert _bwd_out(nvfp4_mod, 65) is None
    assert bwd_calls == []

    monkeypatch.setenv("QLOOP_W2_NVFP4_MAX_NTOK", "0")
    assert _w2_nvfp4_auto_max_ntok() == 0
    assert _fwd_spec(nvfp4_mod, 1) is None
    assert _bwd_out(nvfp4_mod, 1) is None

    for bad_val in ("", "not_an_int"):
        monkeypatch.setenv("QLOOP_W2_NVFP4_MAX_NTOK", bad_val)
        assert _w2_nvfp4_auto_max_ntok() == 16384

    # 4) `moe_fp8` stays enabled in `auto` even when n_total > 16384 (and ignores NVFP4 threshold)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "auto")
    for max_ntok_env in (None, "64"):
        if max_ntok_env is None:
            monkeypatch.delenv("QLOOP_W2_NVFP4_MAX_NTOK", raising=False)
        else:
            monkeypatch.setenv("QLOOP_W2_NVFP4_MAX_NTOK", max_ntok_env)
        for giant_ntok in (16385, 131072):
            spec_fp8 = _fwd_spec(fp8_mod, giant_ntok)
            assert spec_fp8 is not None and spec_fp8.kind == "moe_fp8"
            dx_fp8 = _bwd_out(fp8_mod, giant_ntok)
            assert dx_fp8 is not None and dx_fp8.shape == (giant_ntok, h_dim)
            assert [c[0] for c in bwd_calls] == ["fp8", "fp8"]

    # 5) End-to-end autograd fwd+bwd consistency (checkpointed & uncheckpointed) across crossover
    install_quantized_autograd_bridge(nvfp4_mod)
    install_quantized_autograd_bridge(fp8_mod)
    w2_calls: list[tuple[str, str, tuple[int, ...]]] = []
    mock_fwd, mock_bwd = _make_cpu_mock_w2_kernels(w2_calls)
    monkeypatch.setattr(qa, "_w2_triton_proj_fwd", mock_fwd)
    monkeypatch.setattr(qa, "_w2_triton_proj_bwd_dx", mock_bwd)
    monkeypatch.setenv("QLOOP_W2_NVFP4_MAX_NTOK", "8")

    top_idx = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 2, 3], [2, 0, 3, -1]], dtype=torch.long)  # n_total=16
    x_base = (torch.randn(4, h_dim) * 0.5).to(torch.bfloat16)
    w_base = torch.rand(4, 4, dtype=torch.float32) * 0.4 + 0.1

    # Reference NVFP4 gradients
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    _reference_moe_autograd(x_ref, top_idx, w_ref, nvfp4_mod).float().sum().backward()

    # NVFP4 + auto with n_total=16 > 8: both fwd & bwd bypass Wave 2 cleanly (0 Wave 2 calls)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "auto")
    for use_ck in (False, True):
        w2_calls.clear()
        x_a = x_base.detach().clone().requires_grad_(True)
        w_a = w_base.detach().clone().requires_grad_(True)
        out_a = (
            checkpoint(lambda hx, wx: nvfp4_mod(hx, top_idx, wx), x_a, w_a, use_reentrant=False)
            if use_ck
            else nvfp4_mod(x_a, top_idx, w_a)
        )
        out_a.float().sum().backward()
        assert w2_calls == []
        assert x_a.grad is not None and w_a.grad is not None
        torch.testing.assert_close(x_a.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)  # type: ignore[union-attr]
        torch.testing.assert_close(w_a.grad, w_ref.grad, atol=3e-2, rtol=3e-2)  # type: ignore[union-attr]

    # NVFP4 + QLOOP_W2_TRITON_MOE=1 overrides crossover (uses Wave 2 for both fwd & bwd)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "1")
    w2_calls.clear()
    x_f = x_base.detach().clone().requires_grad_(True)
    w_f = w_base.detach().clone().requires_grad_(True)
    checkpoint(lambda hx, wx: nvfp4_mod(hx, top_idx, wx), x_f, w_f, use_reentrant=False).float().sum().backward()
    assert len(w2_calls) == 6
    assert all(c[1] == "nvfp4" for c in w2_calls)

    # FP8 + auto ignores NVFP4 crossover (stays on Wave 2 for both fwd & bwd)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "auto")
    w2_calls.clear()
    x_fp8 = x_base.detach().clone().requires_grad_(True)
    w_fp8 = w_base.detach().clone().requires_grad_(True)
    checkpoint(lambda hx, wx: fp8_mod(hx, top_idx, wx), x_fp8, w_fp8, use_reentrant=False).float().sum().backward()
    assert len(w2_calls) == 6
    assert all(c[1] == "fp8" for c in w2_calls)


# ==============================================================================
# 2. CPU Tests: Scale/Layout Resolvers & Unsupported Layout Guards
# ==============================================================================


def test_w2_nvfp4_resolver_and_layout_guards() -> None:
    torch.manual_seed(101)
    cpu = torch.device("cpu")
    e_cnt, h_dim, i_dim = 8, 64, 32
    gu = torch.randn(e_cnt, 2 * i_dim, h_dim) * 0.4
    dn = torch.randn(e_cnt, h_dim, i_dim) * 0.4

    # All valid global scale modes & layouts resolve cleanly
    for mode in ("divisor", "multiplier"):
        for gs_kind, exp_gs_mode in (("none", 0), ("scalar", 1), ("per_expert", 2), ("per_row", 3)):
            mod = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind=gs_kind, scale_mode=mode)
            spec = _resolve_w2_triton_moe_spec(mod, cpu, torch.bfloat16, h_dim, require_cuda_triton=False)
            assert spec is not None and spec.kind == "moe_nvfp4" and spec.n_exp == e_cnt
            assert isinstance(spec.gu, qa._W2NVFP4ProjSpec) and isinstance(spec.dn, qa._W2NVFP4ProjSpec)
            assert spec.gu.gs_mode == exp_gs_mode
            assert spec.dn.gs_mode == exp_gs_mode
            assert spec.gu.is_divisor == (mode == "divisor")

    # Supported fp16 activation dtype; unsupported fp32/fp64 cleanly return None
    mod_ok = _MockNVFP4Experts(gu, dn, group_size=16)
    assert _resolve_w2_triton_moe_spec(mod_ok, cpu, torch.float16, h_dim, require_cuda_triton=False) is not None
    assert _resolve_w2_triton_moe_spec(mod_ok, cpu, torch.float32, h_dim, require_cuda_triton=False) is None
    assert _resolve_w2_triton_moe_spec(mod_ok, cpu, torch.float64, h_dim, require_cuda_triton=False) is None

    # Guard: transposed expert pair -> None
    mod_tr = _MockNVFP4Experts(gu, dn, group_size=16, transposed=True)
    assert _resolve_w2_triton_moe_spec(mod_tr, cpu, torch.bfloat16, h_dim, require_cuda_triton=False) is None

    # Guard: group_size != 16 -> None
    mod_g32 = _MockNVFP4Experts(gu, dn, group_size=32)
    assert _resolve_w2_triton_moe_spec(mod_g32, cpu, torch.bfloat16, h_dim, require_cuda_triton=False) is None

    # Guard: non-contiguous packed weight or scale -> None
    p_nc = torch.randint(0, 256, (e_cnt, 32, 64), dtype=torch.uint8).transpose(1, 2)
    s_ok = torch.ones((e_cnt, 64, 4), dtype=torch.float8_e4m3fn)
    assert _resolve_w2_nvfp4_proj(p_nc, s_ok, None, cpu) is None
    p_ok = torch.randint(0, 256, (e_cnt, 64, 32), dtype=torch.uint8)
    s_nc = torch.ones((e_cnt, 4, 64), dtype=torch.float8_e4m3fn).transpose(1, 2)
    assert _resolve_w2_nvfp4_proj(p_ok, s_nc, None, cpu) is None

    # Guard: odd N or K not divisible by group_size=16 -> None
    p_odd_n = torch.randint(0, 256, (e_cnt, 15, 16), dtype=torch.uint8)
    s_odd_n = torch.ones((e_cnt, 15, 2), dtype=torch.float8_e4m3fn)
    assert _resolve_w2_nvfp4_proj(p_odd_n, s_odd_n, None, cpu) is None

    p_bad_k = torch.randint(0, 256, (e_cnt, 16, 12), dtype=torch.uint8)  # K=24, not divisible by 16
    s_bad_k = torch.ones((e_cnt, 16, 2), dtype=torch.float8_e4m3fn)
    assert _resolve_w2_nvfp4_proj(p_bad_k, s_bad_k, None, cpu) is None

    # Guard: mismatched H -> None
    assert _resolve_w2_triton_moe_spec(mod_ok, cpu, torch.bfloat16, h_dim + 16, require_cuda_triton=False) is None

    # Guard: standalone functions return None on CPU
    offs = torch.arange(1, e_cnt + 1, dtype=torch.int32)
    x_cpu = torch.randn(e_cnt, h_dim, dtype=torch.bfloat16)
    assert _nvfp4_grouped_gemm_fwd(x_cpu, mod_ok.gate_up_proj_packed, mod_ok.gate_up_proj_scale, None, offs) is None
    assert (
        _nvfp4_grouped_gemm_bwd_dx(
            torch.randn(e_cnt, 2 * i_dim, dtype=torch.bfloat16),
            mod_ok.gate_up_proj_packed,
            mod_ok.gate_up_proj_scale,
            None,
            offs,
        )
        is None
    )


def test_w2_fp8_resolver_and_layout_guards() -> None:
    torch.manual_seed(102)
    cpu = torch.device("cpu")
    e_cnt, h_dim, i_dim = 4, 256, 128
    gu = torch.randn(e_cnt, 2 * i_dim, h_dim) * 0.4
    dn = torch.randn(e_cnt, h_dim, i_dim) * 0.4

    for scale_kind, bsize in (
        ("block", (128, 128)),
        ("flat_2d", (128, 128)),
        ("block", (16, 16)),
        ("per_row", None),
        ("per_expert", None),
        ("scalar", None),
    ):
        mod = _MockFP8Experts(gu, dn, block_size=bsize, scale_kind=scale_kind)
        spec = _resolve_w2_triton_moe_spec(mod, cpu, torch.bfloat16, h_dim, require_cuda_triton=False)
        assert spec is not None and spec.kind == "moe_fp8" and spec.n_exp == e_cnt
        assert isinstance(spec.gu, qa._W2FP8ProjSpec) and isinstance(spec.dn, qa._W2FP8ProjSpec)
        if scale_kind in ("block", "flat_2d") and bsize == (128, 128):
            assert (spec.gu.bm, spec.gu.bn, spec.gu.s0, spec.gu.s1) == (128, 128, 2, 2)
            assert (spec.dn.bm, spec.dn.bn, spec.dn.s0, spec.dn.s1) == (128, 128, 2, 1)

    # Transposed FP8 -> None
    mod_tr = _MockFP8Experts(gu, dn, block_size=(128, 128), transposed=True)
    assert _resolve_w2_triton_moe_spec(mod_tr, cpu, torch.bfloat16, h_dim, require_cuda_triton=False) is None

    # Non-contiguous FP8 -> None
    w_nc = torch.zeros((4, 128, 256), dtype=torch.float8_e4m3fn).transpose(1, 2)
    s_ok = torch.ones((4, 2, 1), dtype=torch.float32)
    assert _resolve_w2_fp8_proj(w_nc, s_ok, cpu, block_size=(128, 128)) is None

    # Missing FP8 scales raises RuntimeError unless `_qloop_allow_unscaled_fp8=True`
    mod_nos = _MockFP8Experts(gu, dn, block_size=(128, 128))
    del mod_nos._buffers["gate_up_proj_scale_inv"]
    with pytest.raises(RuntimeError, match="missing scale tensor"):
        _resolve_w2_triton_moe_spec(mod_nos, cpu, torch.bfloat16, h_dim, require_cuda_triton=False)
    mod_nos._qloop_allow_unscaled_fp8 = True
    assert _resolve_w2_triton_moe_spec(mod_nos, cpu, torch.bfloat16, h_dim, require_cuda_triton=False) is None

    # Standalone FP8 / quantizer return None on CPU
    mod_ok = _MockFP8Experts(gu, dn, block_size=(128, 128))
    offs = torch.arange(1, e_cnt + 1, dtype=torch.int32)
    x_cpu = torch.randn(e_cnt, h_dim, dtype=torch.bfloat16)
    assert _quantize_act_fp8_block128(x_cpu) is None
    assert _fp8_grouped_gemm_fwd(x_cpu, mod_ok.gate_up_proj, mod_ok.gate_up_proj_scale_inv, offs) is None
    assert (
        _fp8_grouped_gemm_bwd_dx(
            torch.randn(e_cnt, 2 * i_dim, dtype=torch.bfloat16),
            mod_ok.gate_up_proj,
            mod_ok.gate_up_proj_scale_inv,
            offs,
        )
        is None
    )


# ==============================================================================
# 3. CPU Tests: End-to-End Wave 2 Autograd, Recompute, Zero-Sync & Fallback
# ==============================================================================


@pytest.mark.parametrize("scheme", ["nvfp4_divisor", "nvfp4_multiplier", "nvfp4_per_row", "fp8_b128", "fp8_per_row"])
@pytest.mark.parametrize("routing_case", ["decode_b1", "empty_and_sentinels", "all_sentinels"])
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_w2_triton_moe_autograd_integration_zero_dequant_zero_sync(
    scheme: str,
    routing_case: str,
    use_checkpoint: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(202)
    n_exp, h_dim, i_dim = 16, 64, 32
    gu = torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)

    if scheme == "nvfp4_divisor":
        qmoe: nn.Module = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind="per_expert", scale_mode="divisor")
    elif scheme == "nvfp4_multiplier":
        qmoe = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind="scalar", scale_mode="multiplier")
    elif scheme == "nvfp4_per_row":
        qmoe = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind="per_row", scale_mode="divisor")
    elif scheme == "fp8_b128":
        qmoe = _MockFP8Experts(gu, dn, block_size=(16, 16), scale_kind="block")
    else:
        qmoe = _MockFP8Experts(gu, dn, block_size=None, scale_kind="per_row")
    install_quantized_autograd_bridge(qmoe)

    if routing_case == "decode_b1":
        n_tok, top_k = 1, 4
        top_idx = torch.tensor([[2, 7, 11, 14]], dtype=torch.long)
    elif routing_case == "empty_and_sentinels":
        n_tok, top_k = 12, 4
        pool = torch.tensor([1, 2, 5, 6, 8, 12, 14], dtype=torch.long)
        top_idx = pool[torch.arange(n_tok * top_k) % len(pool)].reshape(n_tok, top_k)
        top_idx[0] = torch.tensor([5, 5, -1, n_exp + 2], dtype=torch.long)
        top_idx[4] = torch.tensor([-1, -1, -1, -1], dtype=torch.long)
    else:
        n_tok, top_k = 6, 4
        top_idx = torch.full((n_tok, top_k), -1, dtype=torch.long)

    x_base = (torch.randn(n_tok, h_dim) * 0.6).to(torch.bfloat16)
    w_base = (torch.rand(n_tok, top_k, dtype=torch.float32) * 0.5 + 0.1)
    loss_w = torch.linspace(-0.7, 0.8, steps=n_tok * h_dim, dtype=torch.float32).reshape(n_tok, h_dim)

    # Naive exact reference
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    out_ref = _reference_moe_autograd(x_ref, top_idx, w_ref, qmoe)
    if out_ref.requires_grad:
        (out_ref.float() * loss_w).sum().backward()
    else:
        x_ref.grad = torch.zeros_like(x_ref)
        w_ref.grad = torch.zeros_like(w_ref)

    # Enable Wave 2 path on CPU via mock fused kernels; forbid `_dequant_experts_chunk` & host syncs!
    w2_calls: list[tuple[str, str, tuple[int, ...]]] = []
    mock_fwd, mock_bwd = _make_cpu_mock_w2_kernels(w2_calls)
    monkeypatch.setattr(qa, "_w2_triton_moe_enabled", lambda _dev: True)
    monkeypatch.setattr(qa, "_w2_triton_proj_fwd", mock_fwd)
    monkeypatch.setattr(qa, "_w2_triton_proj_bwd_dx", mock_bwd)

    def _forbid_deq(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_dequant_experts_chunk MUST NOT be called on Wave 2 fused Triton MoE path")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() host sync is forbidden on Wave 2 fused Triton MoE path")

    cached_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    saved_w_entries: list[tuple[Any, Any]] = []
    orig_fwd_impl = qa._moe_routed_forward_impl

    def _spy_fwd_impl(*a: Any, **kw: Any) -> Any:
        out_t, cache_t = orig_fwd_impl(*a, **kw)
        if cache_t is not None:
            saved_w_entries.append((cache_t[0], cache_t[7]))
            for item in cache_t:
                if isinstance(item, torch.Tensor) and item.numel() > 0:
                    cached_refs.append(weakref.ref(item))
        return out_t, cache_t

    monkeypatch.setattr(qa, "_dequant_experts_chunk", _forbid_deq)
    monkeypatch.setattr(qa, "_moe_routed_forward_impl", _spy_fwd_impl)

    x_w2 = x_base.detach().clone().requires_grad_(True)
    w_w2 = w_base.detach().clone().requires_grad_(True)

    with monkeypatch.context() as mp:
        mp.setattr(qa, "_fp8_scale_fits_bf16", lambda _s: True)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            if use_checkpoint:
                out_w2 = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_w2, w_w2, use_reentrant=False)
            else:
                out_w2 = qmoe(x_w2, top_idx, w_w2)
            loss = (out_w2.float() * loss_w).sum()
            loss.backward()

    assert guard.violations == [], f"Unexpected host-sync ATen ops: {guard.violations}"

    # Verify exact kernel call counts:
    # Uncheckpointed: fwd(2) + bwd_recompute_fwd(2) + bwd_dx(2) = 6 calls
    # Checkpointed:   fwd(2) + recompute_fwd(2) + bwd_dx(2) = 6 calls (recompute cache reuses gu_all & y_all!)
    assert len(w2_calls) == 6
    assert [c[0] for c in w2_calls] == ["fwd", "fwd", "fwd", "fwd", "bwd_dx", "bwd_dx"]

    if use_checkpoint:
        # Recompute cache MUST store `saved_gu_w = None, saved_dn_w = None` (0 transient weight VRAM!)
        assert saved_w_entries == [(None, None)]
        gc.collect()
        assert sum(1 for r in cached_refs if r() is not None) == 0

    assert x_w2.grad is not None and w_w2.grad is not None
    assert x_ref.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(out_w2.float(), out_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x_w2.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(w_w2.grad, w_ref.grad, atol=3e-2, rtol=3e-2)

    if routing_case == "all_sentinels":
        assert torch.all(out_w2 == 0.0)
        assert torch.all(x_w2.grad == 0.0)
        assert torch.all(w_w2.grad == 0.0)


def test_w2_requires_grad_variants_custom_act_and_env_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(205)
    n_exp, h_dim, i_dim = 8, 64, 32
    gu = torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)

    qmoe = _MockNVFP4Experts(gu, dn, group_size=16)
    install_quantized_autograd_bridge(qmoe)

    top_idx = torch.tensor([[0, 3], [2, 7], [5, -1], [1, 6]], dtype=torch.long)
    x_base = (torch.randn(4, h_dim) * 0.5).to(torch.bfloat16)
    w_base = (torch.rand(4, 2, dtype=torch.float32) * 0.4 + 0.2)

    w2_calls: list[tuple[str, str, tuple[int, ...]]] = []
    mock_fwd, mock_bwd = _make_cpu_mock_w2_kernels(w2_calls)
    monkeypatch.setattr(qa, "_w2_triton_moe_enabled", lambda _dev: True)
    monkeypatch.setattr(qa, "_w2_triton_proj_fwd", mock_fwd)
    monkeypatch.setattr(qa, "_w2_triton_proj_bwd_dx", mock_bwd)

    # 1) `x` requires grad only, `w` frozen -> backward skips y_all recompute (only 1 fwd + 2 bwd_dx!)
    x1 = x_base.detach().clone().requires_grad_(True)
    w1 = w_base.detach().clone().requires_grad_(False)
    y1 = qmoe(x1, top_idx, w1)
    y1.float().sum().backward()
    assert [c[0] for c in w2_calls] == ["fwd", "fwd", "fwd", "bwd_dx", "bwd_dx"]
    assert x1.grad is not None and w1.grad is None

    # 2) `w` requires grad only, `x` frozen -> backward skips bwd_dx (only 2 fwd in bwd!)
    w2_calls.clear()
    x2 = x_base.detach().clone().requires_grad_(False)
    w2 = w_base.detach().clone().requires_grad_(True)
    y2 = qmoe(x2, top_idx, w2)
    y2.float().sum().backward()
    assert [c[0] for c in w2_calls] == ["fwd", "fwd", "fwd", "fwd"]
    assert x2.grad is None and w2.grad is not None

    # 3) `no_grad` decode path invokes fused forward (2 fwd calls, 0 dequant!)
    w2_calls.clear()
    with torch.no_grad():
        y_ng = qa._moe_routed_forward_chunked(x_base, top_idx, w_base, qmoe)
    assert [c[0] for c in w2_calls] == ["fwd", "fwd"]
    torch.testing.assert_close(y_ng.float(), y1.detach().float(), atol=1e-4, rtol=1e-4)

    # 4) Non-standard `act_fn=F.gelu` skips Wave 2 cleanly and matches reference
    qmoe_gelu = _MockNVFP4Experts(gu, dn, group_size=16, act_fn=F.gelu)
    install_quantized_autograd_bridge(qmoe_gelu)
    w2_calls.clear()
    xg = x_base.detach().clone().requires_grad_(True)
    wg = w_base.detach().clone().requires_grad_(True)
    yg = qmoe_gelu(xg, top_idx, wg)
    yg.float().sum().backward()
    assert w2_calls == []
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    y_ref = _reference_moe_autograd(x_ref, top_idx, w_ref, qmoe_gelu)
    y_ref.float().sum().backward()
    torch.testing.assert_close(yg.float(), y_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(xg.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)  # type: ignore[union-attr]

    # 5) `QLOOP_W2_TRITON_MOE=0` disables Wave 2 even on CUDA+Triton
    monkeypatch.setattr(qa, "_w2_triton_moe_enabled", _w2_triton_moe_enabled)
    monkeypatch.setattr(qa, "_HAS_TRITON", True)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "0")
    assert qa._w2_triton_moe_enabled(torch.device("cuda:0")) is False


def test_w2_runtime_fallback_warns_once_and_preserves_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch.manual_seed(209)
    n_exp, h_dim, i_dim = 6, 64, 32
    gu = torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)
    qmoe = _MockNVFP4Experts(gu, dn, group_size=16)
    install_quantized_autograd_bridge(qmoe)

    top_idx = torch.tensor([[0, 2], [3, 5], [1, 4], [2, 0]], dtype=torch.long)
    x_base = (torch.randn(4, h_dim) * 0.5).to(torch.bfloat16)
    w_base = (torch.rand(4, 2, dtype=torch.float32) * 0.4 + 0.1)

    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    y_ref = _reference_moe_autograd(x_ref, top_idx, w_ref, qmoe)
    y_ref.float().sum().backward()

    # Clear warning set and verify `_warn_triton_moe_fallback_once` logs exactly once per `(where, exc_type)`
    monkeypatch.setattr(qa, "_W2_TRITON_MOE_RUNTIME_WARNED", set())
    caplog.set_level(logging.WARNING, logger="qloop")
    qa._warn_triton_moe_fallback_once("unit_test_kernel", RuntimeError("simulated ptxas fail"))
    qa._warn_triton_moe_fallback_once("unit_test_kernel", RuntimeError("simulated ptxas fail 2"))
    warn_msgs = [r.getMessage() for r in caplog.records if "unit_test_kernel" in r.getMessage()]
    assert len(warn_msgs) == 1

    # Simulate Wave 2 runtime failure mid-pass (fwd returns None on dn; bwd_dx returns None on gu)
    monkeypatch.setattr(qa, "_w2_triton_moe_enabled", lambda _dev: True)
    mock_fwd_ok, mock_bwd_ok = _make_cpu_mock_w2_kernels([])
    fail_state = {"fwd_n": 0, "bwd_n": 0}

    def _flaky_fwd(x: torch.Tensor, proj: Any, offs: torch.Tensor) -> torch.Tensor | None:
        fail_state["fwd_n"] += 1
        if fail_state["fwd_n"] == 2:
            qa._warn_triton_moe_fallback_once("flaky_fwd", RuntimeError("boom fwd"))
            return None
        return mock_fwd_ok(x, proj, offs)

    def _flaky_bwd(dy: torch.Tensor, proj: Any, offs: torch.Tensor) -> torch.Tensor | None:
        fail_state["bwd_n"] += 1
        if fail_state["bwd_n"] == 2:
            qa._warn_triton_moe_fallback_once("flaky_bwd", RuntimeError("boom bwd"))
            return None
        return mock_bwd_ok(dy, proj, offs)

    monkeypatch.setattr(qa, "_w2_triton_proj_fwd", _flaky_fwd)
    monkeypatch.setattr(qa, "_w2_triton_proj_bwd_dx", _flaky_bwd)

    # Both uncheckpointed and checkpointed paths must fall back cleanly to Wave 1 with exact parity!
    for use_ck in (False, True):
        fail_state["fwd_n"] = 0
        fail_state["bwd_n"] = 0
        x_t = x_base.detach().clone().requires_grad_(True)
        w_t = w_base.detach().clone().requires_grad_(True)
        if use_ck:
            y_t = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_t, w_t, use_reentrant=False)
        else:
            y_t = qmoe(x_t, top_idx, w_t)
        y_t.float().sum().backward()
        assert x_t.grad is not None and w_t.grad is not None
        torch.testing.assert_close(y_t.float(), y_ref.float(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(x_t.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)  # type: ignore[union-attr]
        torch.testing.assert_close(w_t.grad, w_ref.grad, atol=3e-2, rtol=3e-2)  # type: ignore[union-attr]


# ==============================================================================
# 4. CPU Static Audit: All 7 Wave 2 Triton Kernels Syntax, `tl.int64` & Safety
# ==============================================================================


def test_w2_triton_kernels_static_ast_int64_and_syntax_audit() -> None:
    src_path = Path(qa.__file__)
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    expected_kernels = {
        "_nvfp4_grouped_gemm_fwd_kernel",
        "_nvfp4_grouped_gemm_bwd_dx_kernel",
        "_fp8_grouped_gemm_w8a16_fwd_kernel",
        "_fp8_grouped_gemm_w8a16_bwd_dx_kernel",
        "_quantize_act_fp8_block128_kernel",
        "_fp8_grouped_gemm_w8a8_fwd_kernel",
        "_fp8_grouped_gemm_w8a8_bwd_dx_kernel",
    }

    found: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_kernels:
            assert any("jit" in ast.dump(d) for d in node.decorator_list), f"{node.name} missing @triton.jit"
            found[node.name] = node

    assert set(found.keys()) == expected_kernels

    for name, fn_node in found.items():
        segment = ast.get_source_segment(src_text, fn_node) or ""
        # Every Wave 2 kernel MUST use `tl.int64` for large 3D tensor pointer offsets (zero int32 overflow!)
        assert "tl.int64" in segment, f"{name} must use tl.int64 for pointer indexing"
        # Every grouped GEMM kernel MUST skip idle experts (`m_e <= 0`) immediately!
        if name != "_quantize_act_fp8_block128_kernel":
            assert "if m_e <= 0:" in segment, f"{name} must early-return on idle experts (m_e <= 0)"
            assert "tl.dot(" in segment, f"{name} must invoke tl.dot"
            assert "out_dtype=tl.float32" in segment, f"{name} must accumulate in tl.float32"
        # Avoid `in (...)` Compare ops inside `@triton.jit` (unsupported in some Triton AST visitors)
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Compare):
                for op in sub.ops:
                    assert not isinstance(op, (ast.In, ast.NotIn)), (
                        f"{name} uses unsupported `in`/`not in` inside @triton.jit at line {sub.lineno}"
                    )


# ==============================================================================
# 5. Live CUDA / Triton Parity Tests (Blackwell `sm_120` Ready)
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2 Triton NVFP4 kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_mode", ["divisor", "multiplier"])
@pytest.mark.parametrize("gs_kind", ["none", "scalar", "per_expert", "per_row"])
def test_cuda_w2_nvfp4_grouped_gemm_fwd_bwd_parity(
    dtype: torch.dtype,
    scale_mode: str,
    gs_kind: str,
) -> None:
    torch.manual_seed(501)
    dev = torch.device("cuda")
    e_cnt, n_dim, k_dim = 16, 128, 96  # k_dim=96 tests non-multiple-of-64 K tile masking (divisible by 16)
    w_f32 = (torch.randn(e_cnt, n_dim, k_dim, device=dev) / math.sqrt(k_dim)).float()
    w_p, w_s, gs_base = quantize_nvfp4_tensor(w_f32, group_size=16)
    w_p = w_p.contiguous()
    w_s = w_s.to(torch.float8_e4m3fn).contiguous()

    if gs_kind == "none":
        gs: torch.Tensor | None = None
    elif gs_kind == "scalar":
        gs = (1.0 / gs_base) if scale_mode == "multiplier" else gs_base
    elif gs_kind == "per_expert":
        raw = (torch.rand(e_cnt, 1, 1, device=dev) * 1.2 + 0.6) * gs_base
        gs = (1.0 / raw) if scale_mode == "multiplier" else raw
    else:
        raw = (torch.rand(e_cnt, n_dim, 1, device=dev) * 1.2 + 0.6) * gs_base
        gs = (1.0 / raw) if scale_mode == "multiplier" else raw

    w_deq = dequantize_nvfp4_tensor(w_p, w_s, gs, dtype=dtype, group_size=16, global_scale_mode=scale_mode)

    # Test both decode regime (N_tok <= 256, sparse empty experts) and training regime (N_tok > 256, unbalanced)
    for counts_list in (
        [0, 3, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 0, 0],  # N_tok=8 decode
        [0, 180, 0, 17, 320, 0, 64, 1, 0, 200, 0, 0, 95, 0, 147, 0],  # N_tok=1024 unbalanced training
    ):
        offs = torch.tensor(counts_list, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
        m_tot = int(offs[-1].item())
        x = (torch.randn(m_tot, k_dim, device=dev) * 0.5).to(dtype)
        dy = (torch.randn(m_tot, n_dim, device=dev) * 0.5).to(dtype)

        y_tri = _nvfp4_grouped_gemm_fwd(x, w_p, w_s, gs, offs, group_size=16, global_scale_mode=scale_mode)
        assert y_tri is not None
        y_ref = _ref_grouped_gemm_fwd(x, w_deq, offs)
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=tol, rtol=tol)

        dx_tri = _nvfp4_grouped_gemm_bwd_dx(dy, w_p, w_s, gs, offs, group_size=16, global_scale_mode=scale_mode)
        assert dx_tri is not None
        dx_ref = _ref_grouped_gemm_bwd_dx(dy, w_deq, offs)
        torch.testing.assert_close(dx_tri.float(), dx_ref.float(), atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2 Triton NVFP4 MoE autograd")
@pytest.mark.parametrize("regime", ["decode_e256_b1", "decode_e256_b8", "train_unbalanced_2048"])
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_cuda_w2_nvfp4_moe_autograd_e2e_parity_and_zero_sync(
    regime: str,
    use_checkpoint: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(505)
    dev = torch.device("cuda")
    if regime == "decode_e256_b1":
        n_exp, h_dim, i_dim, n_tok, top_k = 256, 256, 128, 1, 8
    elif regime == "decode_e256_b8":
        n_exp, h_dim, i_dim, n_tok, top_k = 256, 256, 128, 8, 8
    else:
        n_exp, h_dim, i_dim, n_tok, top_k = 32, 256, 128, 256, 8  # 2048 routed token-slots

    gu = (torch.randn(n_exp, 2 * i_dim, h_dim, device=dev) / math.sqrt(h_dim)).float()
    dn = (torch.randn(n_exp, h_dim, i_dim, device=dev) / math.sqrt(i_dim)).float()
    qmoe = _MockNVFP4Experts(gu, dn, group_size=16, gs_kind="per_expert", scale_mode="divisor").to(dev)
    install_quantized_autograd_bridge(qmoe)

    if regime == "train_unbalanced_2048":
        # Strongly skewed zipfian routing + sentinels + empty experts
        hot = torch.tensor([1, 1, 1, 2, 2, 7, 15, 29], device=dev, dtype=torch.long)
        top_idx = hot[torch.randint(0, len(hot), (n_tok, top_k), device=dev)]
        top_idx[0, -1] = -1
        top_idx[3, :] = -1
    else:
        top_idx = torch.randint(0, n_exp, (n_tok, top_k), device=dev, dtype=torch.long)

    x_base = (torch.randn(n_tok, h_dim, device=dev) * 0.5).to(torch.bfloat16)
    w_base = (torch.rand(n_tok, top_k, device=dev, dtype=torch.float32) * 0.4 + 0.1)
    loss_w = torch.randn(n_tok, h_dim, device=dev, dtype=torch.float32) * 0.3

    # Wave 1 baseline (`QLOOP_W2_TRITON_MOE=0`)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "0")
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    y_ref = qmoe(x_ref, top_idx, w_ref)
    (y_ref.float() * loss_w).sum().backward()

    # Wave 2 fused Triton (`QLOOP_W2_TRITON_MOE=1`) with forbidden dequant & host syncs!
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "1")
    monkeypatch.setattr(qa, "_W2_TRITON_MOE_RUNTIME_WARNED", set())
    x_w2 = x_base.detach().clone().requires_grad_(True)
    w_w2 = w_base.detach().clone().requires_grad_(True)

    # Warm both forward and backward Triton JIT compilation once outside zero-sync guard
    x_warm = x_base.detach().clone().requires_grad_(True)
    w_warm = w_base.detach().clone().requires_grad_(True)
    if use_checkpoint:
        y_warm = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_warm, w_warm, use_reentrant=False)
    else:
        y_warm = qmoe(x_warm, top_idx, w_warm)
    (y_warm.float() * loss_w).sum().backward()
    del x_warm, w_warm, y_warm
    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )

    def _forbid_deq(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_dequant_experts_chunk called during Wave 2 CUDA Triton NVFP4 MoE!")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() host sync called during Wave 2 CUDA Triton NVFP4 MoE!")

    with monkeypatch.context() as mp:
        mp.setattr(qa, "_dequant_experts_chunk", _forbid_deq)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            if use_checkpoint:
                y_w2 = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_w2, w_w2, use_reentrant=False)
            else:
                y_w2 = qmoe(x_w2, top_idx, w_w2)
            (y_w2.float() * loss_w).sum().backward()

    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )
    assert guard.violations == [], f"Host-sync ATen ops detected: {guard.violations}"
    assert x_w2.grad is not None and w_w2.grad is not None
    assert x_ref.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(y_w2.float(), y_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x_w2.grad.float(), x_ref.grad.float(), atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(w_w2.grad, w_ref.grad, atol=4e-2, rtol=4e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2 Triton FP8 W8A16 kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_kind", ["b128", "b128_nondiv", "b16", "per_row", "per_expert", "scalar"])
def test_cuda_w2_fp8_w8a16_grouped_gemm_fwd_bwd_parity(
    dtype: torch.dtype,
    scale_kind: str,
) -> None:
    torch.manual_seed(601)
    dev = torch.device("cuda")
    if scale_kind == "b128_nondiv":
        e_cnt, n_dim, k_dim = 8, 140, 160
        bsize: tuple[int, int] | None = (128, 128)
    elif scale_kind == "b16":
        e_cnt, n_dim, k_dim = 8, 96, 80
        bsize = (16, 16)
    else:
        e_cnt, n_dim, k_dim = 16, 256, 256
        bsize = (128, 128) if scale_kind == "b128" else None

    w_f32 = (torch.randn(e_cnt, n_dim, k_dim, device=dev) / math.sqrt(k_dim)).float()
    if scale_kind in ("b128", "b128_nondiv", "b16"):
        assert bsize is not None
        w_q, w_s = quantize_fp8_blockwise(w_f32, block_size=bsize)
    elif scale_kind == "per_row":
        w_s = (w_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).to(torch.float32)
        w_q = (w_f32 / w_s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    elif scale_kind == "per_expert":
        w_s = (w_f32.abs().amax(dim=(1, 2)) / 448.0).clamp_min(1e-6).to(torch.float32)
        w_q = (w_f32 / w_s[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        w_s = (w_f32.abs().amax() / 448.0).clamp_min(1e-6).to(torch.float32)
        w_q = (w_f32 / w_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    w_deq = dequantize_fp8_tensor(w_q, w_s, dtype=dtype, block_size=bsize)

    # Decode (sparse) & training (unbalanced)
    counts_decode = [0] * e_cnt
    counts_decode[1] = 3
    counts_decode[e_cnt - 2] = 5
    counts_train = [0 if i % 3 == 0 else (40 * ((i % 4) + 1)) for i in range(e_cnt)]
    counts_train[1] = 260

    for counts_list in (counts_decode, counts_train):
        offs = torch.tensor(counts_list, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
        m_tot = int(offs[-1].item())
        x = (torch.randn(m_tot, k_dim, device=dev) * 0.5).to(dtype)
        dy = (torch.randn(m_tot, n_dim, device=dev) * 0.5).to(dtype)

        y_tri = _fp8_grouped_gemm_fwd(x, w_q, w_s, offs, block_size=bsize, force_w8a16=True)
        assert y_tri is not None
        y_ref = _ref_grouped_gemm_fwd(x, w_deq, offs)
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=tol, rtol=tol)

        dx_tri = _fp8_grouped_gemm_bwd_dx(dy, w_q, w_s, offs, block_size=bsize, force_w8a16=True)
        assert dx_tri is not None
        dx_ref = _ref_grouped_gemm_bwd_dx(dy, w_deq, offs)
        torch.testing.assert_close(dx_tri.float(), dx_ref.float(), atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2 Triton FP8 W8A8 kernels")
def test_cuda_w2_fp8_w8a8_block128_quantizer_gemm_and_e2e_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cuda")
    if torch.cuda.get_device_capability(dev) < (8, 9):
        pytest.skip("FP8 W8A8 Tensor-Core GEMM requires sm >= 89 (Ada/Hopper/Blackwell)")

    torch.manual_seed(701)
    monkeypatch.setattr(qa, "_W2_TRITON_MOE_RUNTIME_WARNED", set())

    # 1) Dynamic per-token-per-128-block FP8 activation quantizer parity (incl. all-zero & non-multiple-of-32 rows)
    x_q = (torch.randn(137, 512, device=dev) * 1.5).to(torch.bfloat16)
    x_q[0] = 0.0
    x_q[17, 128:256] = 0.0
    x_q[42] = 1e-18
    q_pair = _quantize_act_fp8_block128(x_q)
    assert q_pair is not None
    q_fp8, s_t = q_pair
    assert q_fp8.shape == (137, 512) and q_fp8.dtype == torch.float8_e4m3fn
    assert s_t.shape == (4, 137) and s_t.dtype == torch.float32
    assert torch.isfinite(s_t).all()
    deq_act = (q_fp8.float().view(137, 4, 128) * s_t.t().unsqueeze(-1)).reshape(137, 512)
    assert torch.all(deq_act[0] == 0.0)
    assert torch.all(deq_act[17, 128:256] == 0.0)
    cos_q = F.cosine_similarity(deq_act.flatten(), x_q.float().flatten(), dim=0)
    assert float(cos_q.item()) > 0.998

    # 2) Standalone W8A8 blockwise [128, 128] fwd & bwd dX parity on Qwen3.6-like dimensions
    e_cnt, n_dim, k_dim = 16, 1024, 512
    w_f32 = (torch.randn(e_cnt, n_dim, k_dim, device=dev) / math.sqrt(k_dim)).float()
    w_q, w_s = quantize_fp8_blockwise(w_f32, block_size=(128, 128))
    w_deq = dequantize_fp8_tensor(w_q, w_s, dtype=torch.bfloat16, block_size=(128, 128))
    w_deq_f32 = dequantize_fp8_tensor(w_q, w_s, dtype=torch.float32, block_size=(128, 128))

    counts = [0, 192, 0, 65, 256, 13, 0, 140, 0, 96, 128, 0, 74, 60, 0, 0]  # N_tok=1024
    offs = torch.tensor(counts, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
    m_tot = int(offs[-1].item())
    x_bf16 = (torch.randn(m_tot, k_dim, device=dev) * 0.6).to(torch.bfloat16)
    dy_bf16 = (torch.randn(m_tot, n_dim, device=dev) * 0.6).to(torch.bfloat16)

    y_w8a8 = _fp8_grouped_gemm_fwd(x_bf16, w_q, w_s, offs, block_size=(128, 128), force_w8a8=True)
    assert y_w8a8 is not None
    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )
    x_q_pair = _quantize_act_fp8_block128(x_bf16)
    assert x_q_pair is not None
    xq_f, xs_f = x_q_pair
    x_deq_f32 = (xq_f.float().view(m_tot, k_dim // 128, 128) * xs_f.t().unsqueeze(-1)).reshape(m_tot, k_dim)
    y_w8a8_exact = _ref_grouped_gemm_fwd(x_deq_f32, w_deq_f32, offs)
    torch.testing.assert_close(y_w8a8.float(), y_w8a8_exact.float(), atol=2e-2, rtol=2e-2)
    y_ref = _ref_grouped_gemm_fwd(x_bf16, w_deq, offs)
    cos_fwd = F.cosine_similarity(y_w8a8.float().flatten(), y_ref.float().flatten(), dim=0)
    assert float(cos_fwd.item()) > 0.997
    assert float((y_w8a8.float() - y_ref.float()).abs().mean().item()) < 2.5e-2
    # Across 1,048,576 elements (4.8σ tail), FP8 E4M3 quantization noise vs BF16 reaches ~0.08-0.10.
    torch.testing.assert_close(y_w8a8.float(), y_ref.float(), atol=1.5e-1, rtol=1.5e-1)

    dx_w8a8 = _fp8_grouped_gemm_bwd_dx(dy_bf16, w_q, w_s, offs, block_size=(128, 128), force_w8a8=True)
    assert dx_w8a8 is not None
    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )
    dy_q_pair = _quantize_act_fp8_block128(dy_bf16)
    assert dy_q_pair is not None
    dyq_b, dys_b = dy_q_pair
    dy_deq_f32 = (dyq_b.float().view(m_tot, n_dim // 128, 128) * dys_b.t().unsqueeze(-1)).reshape(m_tot, n_dim)
    dx_w8a8_exact = _ref_grouped_gemm_bwd_dx(dy_deq_f32, w_deq_f32, offs)
    torch.testing.assert_close(dx_w8a8.float(), dx_w8a8_exact.float(), atol=2e-2, rtol=2e-2)
    dx_ref = _ref_grouped_gemm_bwd_dx(dy_bf16, w_deq, offs)
    cos_bwd = F.cosine_similarity(dx_w8a8.float().flatten(), dx_ref.float().flatten(), dim=0)
    assert float(cos_bwd.item()) > 0.997
    assert float((dx_w8a8.float() - dx_ref.float()).abs().mean().item()) < 3e-2
    # Contraction dim N=2K amplifies std(dX) by sqrt(2) (~0.85), so 4.8σ FP8 E4M3 tail reaches ~0.11-0.14.
    torch.testing.assert_close(dx_w8a8.float(), dx_ref.float(), atol=2e-1, rtol=2e-1)

    # 3) End-to-end `_QuantMoERoutedAutogradFn` (checkpointed) on `[128, 128]` FP8 MoE with `W8A8=auto` & `N_tok=1024`
    e_moe, h_dim, i_dim = 16, 512, 256
    gu = (torch.randn(e_moe, 2 * i_dim, h_dim, device=dev) / math.sqrt(h_dim)).float()
    dn = (torch.randn(e_moe, h_dim, i_dim, device=dev) / math.sqrt(i_dim)).float()
    qmoe = _MockFP8Experts(gu, dn, block_size=(128, 128), scale_kind="block").to(dev)
    install_quantized_autograd_bridge(qmoe)

    n_tok, top_k = 128, 8  # 1024 routed slots >= 512 -> triggers W8A8 auto
    top_idx = torch.randint(0, e_moe, (n_tok, top_k), device=dev, dtype=torch.long)
    top_idx[0, 0] = -1
    x_e2e = (torch.randn(n_tok, h_dim, device=dev) * 0.5).to(torch.bfloat16)
    w_e2e = (torch.rand(n_tok, top_k, device=dev, dtype=torch.float32) * 0.4 + 0.1)
    loss_w = torch.randn(n_tok, h_dim, device=dev, dtype=torch.float32) * 0.2

    # Reference via exact W8A16 (`QLOOP_W2_TRITON_W8A8=0`)
    monkeypatch.setenv("QLOOP_W2_TRITON_MOE", "1")
    monkeypatch.setenv("QLOOP_W2_TRITON_W8A8", "0")
    x_16 = x_e2e.detach().clone().requires_grad_(True)
    w_16 = w_e2e.detach().clone().requires_grad_(True)
    y_16 = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_16, w_16, use_reentrant=False)
    (y_16.float() * loss_w).sum().backward()

    # W8A8 (`QLOOP_W2_TRITON_W8A8=auto`), forbidding `_dequant_experts_chunk` and host syncs
    monkeypatch.setenv("QLOOP_W2_TRITON_W8A8", "auto")
    x_8 = x_e2e.detach().clone().requires_grad_(True)
    w_8 = w_e2e.detach().clone().requires_grad_(True)
    # Warm both forward and backward W8A8 Triton JIT compilation once outside zero-sync guard
    x_warm = x_e2e.detach().clone().requires_grad_(True)
    w_warm = w_e2e.detach().clone().requires_grad_(True)
    y_warm = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_warm, w_warm, use_reentrant=False)
    (y_warm.float() * loss_w).sum().backward()
    del x_warm, w_warm, y_warm
    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            qa,
            "_dequant_experts_chunk",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("dequant forbidden")),
        )
        mp.setattr(
            torch.Tensor,
            "tolist",
            lambda _self: (_ for _ in ()).throw(AssertionError("tolist forbidden")),
        )
        with _ZeroHostSyncGuard() as guard:
            y_8 = checkpoint(lambda hx, wx: qmoe(hx, top_idx, wx), x_8, w_8, use_reentrant=False)
            (y_8.float() * loss_w).sum().backward()

    assert not qa._W2_TRITON_MOE_RUNTIME_WARNED, (
        f"Unexpected Wave 2 fallback: {qa._W2_TRITON_MOE_RUNTIME_WARNED}"
    )
    assert guard.violations == []
    assert x_8.grad is not None and w_8.grad is not None
    assert x_16.grad is not None and w_16.grad is not None
    assert float(F.cosine_similarity(y_8.float().flatten(), y_16.float().flatten(), dim=0).item()) > 0.996
    assert float(F.cosine_similarity(x_8.grad.float().flatten(), x_16.grad.float().flatten(), dim=0).item()) > 0.995
    assert float(F.cosine_similarity(w_8.grad.float().flatten(), w_16.grad.float().flatten(), dim=0).item()) > 0.995
