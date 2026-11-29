"""Unit, parity, zero-sync, and zero-leak tests for Wave 1.3 + 1.5 (`quant_autograd.py` & `lsa.py`).

Covers:
  1. Zero-sync single-chunk `E <= 256` GPU `offs` MoE dispatch (`B1` + `B5`):
     - `_MOE_CHUNK_EXPERTS == 256` default + `_supports_grouped_mm` / `_supports_grouped_mm_zero_len`
       probing (both zero-len-capable and strict non-empty-only `_grouped_mm` backends).
     - Full forward + backward (`grad_h`, `grad_w`) numerical parity against naive autograd reference
       and CPU chunked fallback across FP8, transposed FP8, NVFP4, and float64 (`gradcheck`),
       covering normal routing, empty experts (leading/middle/trailing), out-of-range sentinel IDs
       (`< 0` and `>= n_exp`), duplicate slots, all-sentinel tokens, and all-sentinel batches.
     - Zero host-sync ATen ops (`_local_scalar_dense`, `item`, `nonzero`, `masked_select`) and zero
       `Tensor.tolist()` calls during both forward and backward, plus clean multi-chunk fallback
       when `n_exp > c_step`.
  2. Single-pass recompute weight reuse (`B2`):
     - Retains transient single-layer `(gu_w, dn_w)` during `_in_backward() == True` when single-chunk
       and free CUDA memory >= 6 GiB (or CPU), cutting backward dequant calls from 2 -> 1 (`-33%` total).
     - Bit-exact gradient parity vs uncheckpointed baseline across both zero-sync and chunked paths
       (`use_reentrant=False` and `use_reentrant=True`).
     - Zero leaked tensors after `.backward()`, on exception inside `.backward()` (`finally:` cleanup),
       on `need_h=False`, and on partial `autograd.grad`.
     - Low-VRAM CUDA headroom guard (`< 6 GiB` skips weight retention cleanly).
  3. Runtime `_grouped_mm` fallback warning (`B6`):
     - Logs a one-time `WARNING` via `qloop` logger when `_grouped_mm` raises at runtime (never silent)
       and falls back cleanly with finite, accurate outputs and gradients.
  4. Fused FP8 `[128,128]` & blockwise/per-row/per-tensor dequant (`B3`) and NVFP4 coalesced /
     hoisted `inv_gs` dequant (`B4`):
     - Scale descriptor resolution (`_resolve_triton_fp8_scale`) and exact `0.0` max abs diff parity
       on `bf16` and `fp32` across 2D/3D blockwise, per-row, per-col, per-expert, scalar, and
       non-contiguous layouts; NVFP4 `"divisor"` & `"multiplier"` modes with scalar/per-row/per-expert
       global scales (`0.0` diff on `bf16`/`fp32`), plus CUDA Triton kernel parity when CUDA is available.
  5. Fused SwiGLU backward (`B7`):
     - `_swiglu_backward_analytic` matches `torch.autograd.grad(F.silu(gate) * up, ...)` across
       `fp64`, `fp32`, `bf16`, `fp16`, 2D/3D/empty shapes, and saturation regimes `[-50, +50]`
       (plus CUDA Triton parity when CUDA is available).
  6. Deferred `lsa.py` `record_stats` host syncs:
     - Zero host-sync ops (`.item()`, `int(tensor)`, `float(tensor)`, `nonzero`) during
       `_build_sparse_mem_table`, `_sparse_chunk`, and full `lsa_attention` forward when
       `record_stats=True`.
     - `idx.last_stats["keys_per_query"]` stored as detached 0-D tensor during forward, while
       `LSAManager.stats()` lazily returns exact Python `float`s matching analytical key counts.
"""
from __future__ import annotations

import gc
import logging
import math
import weakref
from typing import Any, ClassVar

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from qloop.model import quant_autograd as qa
from qloop.model.lsa import (
    _DENSE_FN,
    LSAConfig,
    LSAIndexer,
    _build_sparse_mem_table,
    install_lsa,
    lsa_attention,
)
from qloop.model.quant_autograd import (
    _maybe_triton_dequant_fp8,
    _maybe_triton_dequant_nvfp4,
    _maybe_triton_swiglu_backward,
    _resolve_triton_fp8_scale,
    _swiglu_backward_analytic,
    dequantize_fp8_tensor,
    dequantize_nvfp4_tensor,
    install_quantized_autograd_bridge,
    quantize_fp8_blockwise,
    quantize_nvfp4_tensor,
)
from qloop.model.toy import build_toy, dense_causal_attention


class _ZeroHostSyncGuard(TorchDispatchMode):
    """Fail if any ATen op triggers a GPU->CPU scalar sync or dynamic-shape nonzero."""

    FORBIDDEN_OPS: ClassVar[set[str]] = {
        "_local_scalar_dense",
        "item",
        "nonzero",
        "masked_select",
    }

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        op_name = getattr(getattr(func, "_schema", None), "name", str(func))
        short = op_name.split("::")[-1].split(".")[0]
        if short in self.FORBIDDEN_OPS:
            self.violations.append(op_name)
        return func(*args, **(kwargs or {}))


_ORIG_TOLIST = torch.Tensor.tolist


def _make_zero_len_mock_gmm(
    call_log: list[tuple[tuple[int, ...], tuple[int, ...], list[int]]] | None = None,
) -> Any:
    """Mock `torch._grouped_mm` supporting zero-length expert groups (`offs` with repeated entries)."""

    def _mock_gmm(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        assert bias is None
        assert mat_a.ndim == 2 and mat_b.ndim == 3
        assert mat_a.dtype == mat_b.dtype
        assert offs is not None and offs.ndim == 1 and offs.dtype == torch.int32
        assert offs.device == mat_a.device
        assert int(offs.shape[0]) == int(mat_b.shape[0])
        # Read offs outside TorchDispatchMode/monkeypatch so mock's CPU loop isn't counted as a caller sync.
        with torch.utils._python_dispatch._disable_current_modes():
            offs_list = [int(v) for v in _ORIG_TOLIST(offs)]
        if call_log is not None:
            call_log.append((tuple(mat_a.shape), tuple(mat_b.shape), offs_list))
        m_total = int(mat_a.shape[0])
        n_out = int(mat_b.shape[2])
        out = mat_a.new_empty((m_total, n_out))
        prev = 0
        for g_i, end_off in enumerate(offs_list):
            assert end_off >= prev, f"offs must be non-decreasing, got {offs_list}"
            if end_off > prev:
                out[prev:end_off] = torch.matmul(mat_a[prev:end_off], mat_b[g_i])
            prev = end_off
        assert prev == m_total, f"offs[-1]={prev} != M={m_total}"
        return out if out_dtype is None else out.to(out_dtype)

    return _mock_gmm


class _MockFP8Experts(nn.Module):
    def __init__(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        *,
        block_size: tuple[int, int] = (16, 16),
        transposed: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(gate_up.shape[0])
        self.intermediate_size = int(down.shape[2])
        self.hidden_size = int(down.shape[1])
        self.block_size = tuple(block_size)
        gu_src = gate_up.detach().transpose(1, 2).contiguous() if transposed else gate_up.detach()
        dn_src = down.detach().transpose(1, 2).contiguous() if transposed else down.detach()
        gu_q, gu_s = quantize_fp8_blockwise(gu_src, block_size=block_size)
        dn_q, dn_s = quantize_fp8_blockwise(dn_src, block_size=block_size)
        self.gate_up_proj = nn.Parameter(gu_q, requires_grad=False)
        self.down_proj = nn.Parameter(dn_q, requires_grad=False)
        self.register_buffer("gate_up_proj_scale_inv", gu_s)
        self.register_buffer("down_proj_scale_inv", dn_s)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return qa._moe_routed_forward_chunked(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            top_k_index.reshape(-1, top_k_index.shape[-1]).long(),
            top_k_weights.reshape(-1, top_k_weights.shape[-1]),
            self,
        ).reshape_as(hidden_states)


class _MockNVFP4Experts(nn.Module):
    def __init__(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        *,
        group_size: int = 16,
    ) -> None:
        super().__init__()
        self.num_experts = int(gate_up.shape[0])
        self.intermediate_size = int(down.shape[2])
        self.hidden_size = int(down.shape[1])
        self.group_size = int(group_size)
        gu_p, gu_s, gu_gs = quantize_nvfp4_tensor(gate_up.detach(), group_size=group_size)
        dn_p, dn_s, dn_gs = quantize_nvfp4_tensor(down.detach(), group_size=group_size)
        self.register_buffer("gate_up_proj_packed", gu_p)
        self.register_buffer("gate_up_proj_scale", gu_s)
        self.register_buffer("gate_up_proj_global_scale", gu_gs)
        self.register_buffer("down_proj_packed", dn_p)
        self.register_buffer("down_proj_scale", dn_s)
        self.register_buffer("down_proj_global_scale", dn_gs)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return qa._moe_routed_forward_chunked(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            top_k_index.reshape(-1, top_k_index.shape[-1]).long(),
            top_k_weights.reshape(-1, top_k_weights.shape[-1]),
            self,
        ).reshape_as(hidden_states)


class _PlainFloatExperts(nn.Module):
    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        super().__init__()
        self.num_experts = int(gate_up.shape[0])
        self.intermediate_size = int(down.shape[2])
        self.hidden_size = int(down.shape[1])
        self.gate_up_proj = nn.Parameter(gate_up.detach().clone(), requires_grad=False)
        self.down_proj = nn.Parameter(down.detach().clone(), requires_grad=False)


def _reference_moe_autograd(
    flat_hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    experts_mod: nn.Module,
) -> torch.Tensor:
    n_tok, h_dim = int(flat_hidden.shape[0]), int(flat_hidden.shape[1])
    k_slots = int(top_k_index.shape[1])
    n_exp = qa._num_experts_of(experts_mod)
    deq_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for eid in sorted({int(e) for e in top_k_index.reshape(-1).tolist() if 0 <= int(e) < n_exp}):
        gu_e, dn_e = qa._dequant_single_expert(experts_mod, eid, dtype=flat_hidden.dtype)
        deq_map[eid] = (gu_e.to(flat_hidden.dtype), dn_e.to(flat_hidden.dtype))
    rows: list[torch.Tensor] = []
    for t in range(n_tok):
        acc = torch.zeros((h_dim,), dtype=flat_hidden.dtype, device=flat_hidden.device)
        for s in range(k_slots):
            eid = int(top_k_index[t, s].item())
            if 0 <= eid < n_exp:
                gu_e, dn_e = deq_map[eid]
                gate, up = F.linear(flat_hidden[t : t + 1], gu_e).chunk(2, dim=-1)
                ye = F.linear(F.silu(gate) * up, dn_e).squeeze(0)
                acc = acc + ye * top_k_weights[t, s].to(ye.dtype)
        rows.append(acc)
    return torch.stack(rows, dim=0)


# ==============================================================================
# 1. Zero-sync GPU `offs` MoE dispatch + `_supports_grouped_mm_zero_len`
# ==============================================================================


def test_moe_chunk_256_and_grouped_mm_zero_len_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    assert qa._MOE_CHUNK_EXPERTS == 256
    cpu = torch.device("cpu")

    # Case A: zero-len-capable `_grouped_mm` -> both probes return True & cache cleanly
    calls: list[tuple[tuple[int, ...], tuple[int, ...], list[int]]] = []
    monkeypatch.setattr(torch, "_grouped_mm", _make_zero_len_mock_gmm(calls), raising=False)
    assert qa._supports_grouped_mm(cpu, torch.bfloat16) is True
    assert qa._supports_grouped_mm_zero_len(cpu, torch.bfloat16) is True
    n_probe = len(calls)
    assert n_probe == 4  # 2 standard + 2 zero-len ([0, 2, 2, 4] on 4 experts)
    assert any(c[2] == [0, 2, 2, 4] and c[1] == (4, 16, 16) for c in calls)
    # Cached on second call -> 0 additional probe invocations
    assert qa._supports_grouped_mm(cpu, torch.bfloat16) is True
    assert qa._supports_grouped_mm_zero_len(cpu, torch.bfloat16) is True
    assert len(calls) == n_probe

    # Case B: strict non-empty-only `_grouped_mm` -> standard True, zero_len False
    def _strict_non_empty_gmm(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert offs is not None
        vals = [int(v) for v in offs.tolist()]
        prev = 0
        for end in vals:
            if end <= prev:
                raise RuntimeError("zero-length group unsupported")
            prev = end
        return torch.zeros((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)

    monkeypatch.setattr(torch, "_grouped_mm", _strict_non_empty_gmm, raising=False)
    assert qa._supports_grouped_mm(cpu, torch.float32) is True
    assert qa._supports_grouped_mm_zero_len(cpu, torch.float32) is False

    # Case C: broken `_grouped_mm` -> both False
    monkeypatch.setattr(
        torch,
        "_grouped_mm",
        lambda *_a, **_kw: (_ for _ in ()).throw(NotImplementedError("no gmm")),
        raising=False,
    )
    assert qa._supports_grouped_mm(cpu, torch.float32) is False
    assert qa._supports_grouped_mm_zero_len(cpu, torch.float32) is False


@pytest.mark.parametrize("scheme", ["fp8", "fp8_transposed", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("routing_case", ["normal", "empty_and_sentinels", "all_sentinels"])
def test_zero_sync_moe_gpu_offs_fwd_bwd_parity_and_zero_host_syncs(
    scheme: str,
    dtype: torch.dtype,
    routing_case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(301)
    n_exp, h_dim, inter_dim = 16, 32, 16
    n_tok, top_k = 20, 4
    gu = torch.randn(n_exp, 2 * inter_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, inter_dim) / math.sqrt(inter_dim)
    if scheme == "fp8":
        qmoe: nn.Module = _MockFP8Experts(gu, dn, block_size=(16, 16), transposed=False)
    elif scheme == "fp8_transposed":
        qmoe = _MockFP8Experts(gu, dn, block_size=(16, 16), transposed=True)
    else:
        qmoe = _MockNVFP4Experts(gu, dn, group_size=16)
    install_quantized_autograd_bridge(qmoe)

    if routing_case == "normal":
        top_idx = (torch.arange(n_tok * top_k, dtype=torch.long) % n_exp).reshape(n_tok, top_k)
    elif routing_case == "empty_and_sentinels":
        # Leading expert 0 empty, middle experts (3, 4, 9, 10) empty, trailing expert 15 empty,
        # plus negative sentinel `-1`, upper-OOB sentinel `n_exp + 3`, duplicates, and an all-`-1` token!
        active_pool = torch.tensor([1, 2, 5, 6, 7, 8, 11, 12, 13, 14], dtype=torch.long)
        top_idx = active_pool[torch.arange(n_tok * top_k) % len(active_pool)].reshape(n_tok, top_k)
        top_idx[0] = torch.tensor([5, 5, -1, n_exp + 3], dtype=torch.long)
        top_idx[3] = torch.tensor([-1, -1, -1, -1], dtype=torch.long)
        top_idx[9] = torch.tensor([14, -2, 7, 7], dtype=torch.long)
    else:
        top_idx = torch.full((n_tok, top_k), -1, dtype=torch.long)

    x_base = (torch.randn(n_tok, h_dim) * 0.6).to(dtype)
    w_base = (torch.rand(n_tok, top_k, dtype=torch.float32) * 0.5 + 0.1)
    loss_w = torch.linspace(-0.7, 0.8, steps=n_tok * h_dim, dtype=torch.float32).reshape(n_tok, h_dim)

    # 1) CPU chunked fallback baseline (`_MOE_ZERO_SYNC_REQUIRE_CUDA = True`)
    x_fb = x_base.detach().clone().requires_grad_(True)
    w_fb = w_base.detach().clone().requires_grad_(True)
    out_fb = qmoe(x_fb, top_idx, w_fb)
    (out_fb.float() * loss_w).sum().backward()

    # 2) Naive autograd reference
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    out_ref = _reference_moe_autograd(x_ref, top_idx, w_ref, qmoe)
    if out_ref.requires_grad:
        (out_ref.float() * loss_w).sum().backward()
    else:
        x_ref.grad = torch.zeros_like(x_ref)
        w_ref.grad = torch.zeros_like(w_ref)

    # 3) Zero-sync single-chunk GPU `offs` path
    gmm_calls: list[tuple[tuple[int, ...], tuple[int, ...], list[int]]] = []
    monkeypatch.setattr(torch, "_grouped_mm", _make_zero_len_mock_gmm(gmm_calls), raising=False)
    monkeypatch.setattr(qa, "_MOE_ZERO_SYNC_REQUIRE_CUDA", False)
    # Warm probe once so probe calls are excluded from sync guard below
    assert qa._supports_grouped_mm_zero_len(torch.device("cpu"), dtype) is True
    gmm_calls.clear()

    deq_eids: list[list[int]] = []
    orig_deq = qa._dequant_experts_chunk

    def _spy_deq(mod: nn.Module, eids: list[int], *a: Any, **kw: Any) -> Any:
        deq_eids.append(list(eids))
        return orig_deq(mod, eids, *a, **kw)

    monkeypatch.setattr(qa, "_dequant_experts_chunk", _spy_deq)

    x_zs = x_base.detach().clone().requires_grad_(True)
    w_zs = w_base.detach().clone().requires_grad_(True)

    # Forbid host sync ATen ops AND `Tensor.tolist()` across BOTH forward and backward!
    # (`_fp8_scale_fits_bf16` already short-circuits without `.item()` on CUDA; mirror that on CPU.)
    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() host sync is forbidden in zero-sync MoE path")

    with monkeypatch.context() as mp:
        mp.setattr(qa, "_fp8_scale_fits_bf16", lambda _s: True)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            out_zs = qmoe(x_zs, top_idx, w_zs)
            loss_zs = (out_zs.float() * loss_w).sum()
            loss_zs.backward()

    assert guard.violations == [], f"Unexpected host-sync ATen ops: {guard.violations}"
    # 1 full contiguous dequant in forward + 1 in uncheckpointed backward = 2 calls, each `range(n_exp)`
    assert deq_eids == [list(range(n_exp)), list(range(n_exp))]
    # Forward: 2 gmm calls (gu, dn); Backward: 4 gmm calls (gu, dn for grad_w + dn, gu for grad_x)
    assert len(gmm_calls) == 6
    assert all(len(c[2]) == n_exp and c[2][-1] == n_tok * top_k for c in gmm_calls)

    # Exact parity vs naive autograd reference AND CPU fallback
    assert x_zs.grad is not None and x_ref.grad is not None and x_fb.grad is not None
    assert w_zs.grad is not None and w_ref.grad is not None and w_fb.grad is not None
    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(out_zs.float(), out_ref.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(x_zs.grad.float(), x_ref.grad.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(w_zs.grad, w_ref.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(out_zs.float(), out_fb.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(x_zs.grad.float(), x_fb.grad.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(w_zs.grad, w_fb.grad, atol=tol, rtol=tol)

    if routing_case == "empty_and_sentinels":
        assert float(w_zs.grad[0, 2].abs().item()) == 0.0
        assert float(w_zs.grad[0, 3].abs().item()) == 0.0
        assert torch.all(w_zs.grad[3] == 0.0)
        assert float(w_zs.grad[9, 1].abs().item()) == 0.0
    elif routing_case == "all_sentinels":
        assert torch.all(out_zs == 0.0)
        assert torch.all(x_zs.grad == 0.0)
        assert torch.all(w_zs.grad == 0.0)


def test_zero_sync_moe_gradcheck_and_multichunk_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(305)
    gu = torch.randn(6, 16, 12, dtype=torch.float64) * 0.25
    dn = torch.randn(6, 12, 8, dtype=torch.float64) * 0.25
    exp_mod = _PlainFloatExperts(gu, dn)

    # Empty experts (0, 3, 5) + sentinel (-1, 99) + duplicates
    idx = torch.tensor(
        [[1, 2], [4, -1], [2, 2], [-1, 99], [1, 4]],
        dtype=torch.long,
    )
    x_gc = torch.randn(5, 12, dtype=torch.float64, requires_grad=True)
    w_gc = torch.rand(5, 2, dtype=torch.float64, requires_grad=True)

    monkeypatch.setattr(torch, "_grouped_mm", _make_zero_len_mock_gmm(), raising=False)
    monkeypatch.setattr(qa, "_MOE_ZERO_SYNC_REQUIRE_CUDA", False)
    assert torch.autograd.gradcheck(
        lambda x_in, w_in: qa._QuantMoERoutedAutogradFn.apply(x_in, idx, w_in, exp_mod),
        (x_gc, w_gc),
        eps=1e-6,
        atol=1e-8,
        rtol=1e-6,
    )

    # When `n_exp > c_step`, cleanly falls back to multi-chunk path with exact parity
    monkeypatch.setattr(qa, "_MOE_CHUNK_EXPERTS", 2)
    x_mc = x_gc.detach().clone().requires_grad_(True)
    w_mc = w_gc.detach().clone().requires_grad_(True)
    y_mc = qa._QuantMoERoutedAutogradFn.apply(x_mc, idx, w_mc, exp_mod)
    y_mc.sum().backward()

    x_ref = x_gc.detach().clone().requires_grad_(True)
    w_ref = w_gc.detach().clone().requires_grad_(True)
    y_ref = _reference_moe_autograd(x_ref, idx, w_ref, exp_mod)
    y_ref.sum().backward()
    torch.testing.assert_close(y_mc, y_ref, atol=1e-12, rtol=1e-12)
    assert x_mc.grad is not None and x_ref.grad is not None
    assert w_mc.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(x_mc.grad, x_ref.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(w_mc.grad, w_ref.grad, atol=1e-12, rtol=1e-12)


# ==============================================================================
# 2. Single-pass recompute weight reuse (`B2`) & zero-leak cleanup
# ==============================================================================


@pytest.mark.parametrize("path_mode", ["zero_sync", "chunked"])
@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_recompute_weight_reuse_skips_third_dequant_bit_exact_and_zero_leaks(
    path_mode: str,
    use_reentrant: bool,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(404)
    n_exp, h_dim, inter_dim = 10, 32, 16
    gu = torch.randn(n_exp, 2 * inter_dim, h_dim) / math.sqrt(h_dim)
    dn = torch.randn(n_exp, h_dim, inter_dim) / math.sqrt(inter_dim)
    qmoe = _MockFP8Experts(gu, dn, block_size=(16, 16))
    install_quantized_autograd_bridge(qmoe)

    if path_mode == "zero_sync":
        monkeypatch.setattr(torch, "_grouped_mm", _make_zero_len_mock_gmm(), raising=False)
        monkeypatch.setattr(qa, "_MOE_ZERO_SYNC_REQUIRE_CUDA", False)
    else:
        monkeypatch.setattr(qa, "_supports_grouped_mm", lambda _d, _dt: False)

    pre_lin = nn.Linear(h_dim, h_dim, bias=False).to(dtype)
    router_lin = nn.Linear(h_dim, n_exp, bias=False).to(torch.float32)
    post_lin = nn.Linear(h_dim, h_dim, bias=False).to(dtype)
    fixed_idx = torch.tensor([[1, 3], [2, 7], [1, 5], [4, 8], [3, -1], [0, 6]], dtype=torch.long)

    def _block(x: torch.Tensor) -> torch.Tensor:
        h = pre_lin(x)
        scores = torch.softmax(router_lin(h.float()), dim=-1)
        top_w = scores.gather(-1, fixed_idx.clamp_min(0))
        moe_out = qmoe(h, fixed_idx, top_w)
        return post_lin(moe_out * torch.sigmoid(h))

    x_ref = (torch.randn(6, h_dim) * 0.6).to(dtype).detach().requires_grad_(True)
    loss_w = torch.linspace(-0.5, 0.7, steps=6 * h_dim, dtype=torch.float32).reshape(6, h_dim)
    y_ref = _block(x_ref)
    (y_ref.float() * loss_w).sum().backward()
    ref_x_grad = x_ref.grad.detach().clone()  # type: ignore[union-attr]
    ref_pre_grad = pre_lin.weight.grad.detach().clone()  # type: ignore[union-attr]
    ref_rtr_grad = router_lin.weight.grad.detach().clone()  # type: ignore[union-attr]

    # Spy on dequant calls & weakrefs to ALL cached tensors (including retained gu_w, dn_w!)
    deq_in_bwd: list[bool] = []
    cached_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    orig_deq = qa._dequant_experts_chunk
    orig_fwd_impl = qa._moe_routed_forward_impl

    def _spy_deq(*args: Any, **kwargs: Any) -> Any:
        deq_in_bwd.append(qa._in_backward())
        return orig_deq(*args, **kwargs)

    def _spy_fwd_impl(*args: Any, **kwargs: Any) -> Any:
        out_t, cache_t = orig_fwd_impl(*args, **kwargs)
        if cache_t is not None:
            for item in cache_t:
                if isinstance(item, torch.Tensor) and item.numel() > 0:
                    cached_refs.append(weakref.ref(item))
                elif isinstance(item, list):
                    for sub in item:
                        if isinstance(sub, torch.Tensor) and sub.numel() > 0:
                            cached_refs.append(weakref.ref(sub))
        return out_t, cache_t

    monkeypatch.setattr(qa, "_dequant_experts_chunk", _spy_deq)
    monkeypatch.setattr(qa, "_moe_routed_forward_impl", _spy_fwd_impl)

    pre_lin.zero_grad(set_to_none=True)
    router_lin.zero_grad(set_to_none=True)
    post_lin.zero_grad(set_to_none=True)
    x_ck = x_ref.detach().clone().requires_grad_(True)
    y_ck = checkpoint(_block, x_ck, use_reentrant=use_reentrant)
    assert len(cached_refs) == 0  # Nothing cached during forward!

    (y_ck.float() * loss_w).sum().backward()

    # Single-pass recompute weight reuse: ONLY 1 dequant during `_in_backward() == True` (not 2!)
    assert len(cached_refs) > 0
    assert deq_in_bwd.count(False) == 1
    assert deq_in_bwd.count(True) == 1

    # Bit-exact parity on bf16, exact fp32 parity
    assert torch.equal(y_ck, y_ref)
    assert x_ck.grad is not None
    if dtype == torch.bfloat16:
        assert torch.equal(x_ck.grad, ref_x_grad)
        assert torch.equal(pre_lin.weight.grad, ref_pre_grad)  # type: ignore[arg-type]
        assert torch.equal(router_lin.weight.grad, ref_rtr_grad)  # type: ignore[arg-type]
    else:
        torch.testing.assert_close(x_ck.grad, ref_x_grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(pre_lin.weight.grad, ref_pre_grad, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]
        torch.testing.assert_close(router_lin.weight.grad, ref_rtr_grad, atol=1e-6, rtol=1e-6)  # type: ignore[arg-type]

    # Zero leaked tensors (including transient gu_w, dn_w!) immediately after backward
    gc.collect()
    assert sum(1 for r in cached_refs if r() is not None) == 0

    # Exception inside backward still releases transient gu_w & dn_w via `finally:` (0 leaks!)
    cached_refs.clear()
    with monkeypatch.context() as mp:
        target_fn = "_moe_zero_sync_backward_dx" if path_mode == "zero_sync" else "_moe_chunk_backward_dx"
        mp.setattr(qa, target_fn, lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected bwd failure")))
        x_err = x_ref.detach().clone().requires_grad_(True)
        y_err = checkpoint(_block, x_err, use_reentrant=False)
        with pytest.raises(RuntimeError, match="injected bwd failure"):
            (y_err.float() * loss_w).sum().backward()
        del x_err, y_err
    gc.collect()
    assert sum(1 for r in cached_refs if r() is not None) == 0


def test_recompute_weight_reuse_respects_6gib_cuda_headroom_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    assert qa._should_retain_recompute_weights(torch.device("cpu")) is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    # 8 GiB free >= 6 GiB threshold -> True
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (8 * (1024 ** 3), 96 * (1024 ** 3)))
    assert qa._should_retain_recompute_weights(torch.device("cuda:0")) is True

    # 4 GiB free < 6 GiB threshold -> False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (4 * (1024 ** 3), 96 * (1024 ** 3)))
    assert qa._should_retain_recompute_weights(torch.device("cuda:0")) is False

    # 4 GiB driver free + 3 GiB PyTorch allocator cached free = 7 GiB >= 6 GiB -> True
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 5 * (1024 ** 3))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 2 * (1024 ** 3))
    assert qa._should_retain_recompute_weights(torch.device("cuda:0")) is True


# ==============================================================================
# 3. Runtime `_grouped_mm` fallback warning (`B6`)
# ==============================================================================


def test_grouped_mm_runtime_failure_logs_warning_once_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch.manual_seed(409)
    qa._GROUPED_MM_RUNTIME_WARNED.clear()
    gu = torch.randn(4, 20, 14) * 0.2  # non-multiple-of-8 dims
    dn = torch.randn(4, 14, 10) * 0.2
    qmoe = _MockFP8Experts(gu, dn, block_size=(16, 16))
    install_quantized_autograd_bridge(qmoe)

    def _odd_stride_failing_gmm(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mat_a.shape[-1] % 8 != 0 or mat_b.shape[-2] % 8 != 0:
            raise RuntimeError("unaligned stride 14")
        assert offs is not None
        return torch.zeros((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)

    monkeypatch.setattr(torch, "_grouped_mm", _odd_stride_failing_gmm, raising=False)
    monkeypatch.setattr(qa, "_MOE_ZERO_SYNC_REQUIRE_CUDA", False)

    x = torch.randn(6, 14, dtype=torch.bfloat16, requires_grad=True)
    idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]], dtype=torch.long)
    w = torch.softmax(torch.randn(6, 2), dim=-1).detach().requires_grad_(True)

    with caplog.at_level(logging.WARNING, logger="qloop"):
        out1 = qmoe(x, idx, w)
        out1.float().pow(2).mean().backward()
        # Run a second step to verify the warning is one-time (not spammed!)
        x2 = x.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        out2 = qmoe(x2, idx, w2)
        out2.float().pow(2).mean().backward()

    warnings = [r.message for r in caplog.records if "torch._grouped_mm failed at runtime" in r.message]
    assert len(warnings) >= 1
    # Each distinct `(where, exc_type)` logs strictly once across repeated steps
    assert len(warnings) == len(set(warnings))
    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.float().norm()) > 0.0
    assert w.grad is not None and torch.isfinite(w.grad).all() and float(w.grad.norm()) > 0.0


# ==============================================================================
# 4. FP8 `[128,128]` & NVFP4 dequantization parity (`B3` + `B4`)
# ==============================================================================


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fp8_dequant_scale_resolver_and_reference_parity(dtype: torch.dtype) -> None:
    g = torch.Generator().manual_seed(501)
    cpu = torch.device("cpu")

    # 2D [128, 128] non-divisible blockwise
    w2 = torch.randn(260, 140, generator=g) * 0.5
    q2, s2 = quantize_fp8_blockwise(w2, block_size=(128, 128))
    res2 = _resolve_triton_fp8_scale((260, 140), s2, cpu, (128, 128))
    assert res2 is not None and res2[3:] == (3, 2, 128, 128)
    s2_exp = s2.repeat_interleave(128, dim=0)[:260].repeat_interleave(128, dim=1)[:, :140]
    ref2 = (q2.to(dtype) * s2_exp.to(dtype)) if dtype == torch.bfloat16 else (q2.float() * s2_exp.float())
    got2 = dequantize_fp8_tensor(q2, s2, dtype=dtype, block_size=(128, 128))
    assert float((got2 - ref2).abs().max().item()) == 0.0

    # 3D [128, 128] exact & flat-2D scale layouts
    w3 = torch.randn(4, 256, 256, generator=g) * 0.4
    q3, s3 = quantize_fp8_blockwise(w3, block_size=(128, 128))
    res3 = _resolve_triton_fp8_scale((4, 256, 256), s3, cpu, (128, 128))
    assert res3 is not None and res3[1] == 4 and res3[3:] == (2, 2, 128, 128)
    res3_flat = _resolve_triton_fp8_scale((4, 256, 256), s3.reshape(8, 2), cpu, (128, 128))
    assert res3_flat is not None and res3_flat[3:] == (2, 2, 128, 128)
    got3 = dequantize_fp8_tensor(q3, s3, dtype=dtype, block_size=(128, 128))
    got3_flat = dequantize_fp8_tensor(q3, s3.reshape(8, 2), dtype=dtype, block_size=(128, 128))
    assert float((got3 - got3_flat).abs().max().item()) == 0.0

    # Per-row, per-col, per-expert, scalar scales
    s_row2 = (torch.rand(260, generator=g) + 0.1).to(torch.float32)
    assert _resolve_triton_fp8_scale((260, 140), s_row2, cpu, None) is not None
    got_r2 = dequantize_fp8_tensor(q2, s_row2, dtype=dtype)
    ref_r2 = (q2.to(dtype) * s_row2.to(dtype)[:, None]) if dtype == torch.bfloat16 else (q2.float() * s_row2[:, None])
    assert float((got_r2 - ref_r2).abs().max().item()) == 0.0

    s_exp3 = (torch.rand(4, generator=g) + 0.1).to(torch.float32)
    assert _resolve_triton_fp8_scale((4, 256, 256), s_exp3, cpu, None) is not None
    got_e3 = dequantize_fp8_tensor(q3, s_exp3, dtype=dtype)
    ref_e3 = (
        (q3.to(dtype) * s_exp3.to(dtype).view(4, 1, 1))
        if dtype == torch.bfloat16
        else (q3.float() * s_exp3.view(4, 1, 1))
    )
    assert float((got_e3 - ref_e3).abs().max().item()) == 0.0

    s_sc = torch.tensor(0.375, dtype=torch.float32)
    got_sc = dequantize_fp8_tensor(q2, s_sc, dtype=dtype)
    ref_sc = (q2.to(dtype) * s_sc.to(dtype)) if dtype == torch.bfloat16 else (q2.float() * s_sc)
    assert float((got_sc - ref_sc).abs().max().item()) == 0.0

    # Non-contiguous tensor falls back cleanly with 0.0 diff
    q2_nc = q2.t()
    got_nc = dequantize_fp8_tensor(q2_nc, s_sc, dtype=dtype)
    assert float((got_nc - ref_sc.t()).abs().max().item()) == 0.0
    assert _maybe_triton_dequant_fp8(q2, s2, dtype, block_size=(128, 128)) is None  # CPU returns None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["divisor", "multiplier"])
@pytest.mark.parametrize("gs_kind", ["2d_scalar", "2d_per_row", "3d_per_expert", "3d_per_row"])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_nvfp4_dequant_hoisted_inv_gs_exact_parity(
    dtype: torch.dtype,
    mode: str,
    gs_kind: str,
    scale_dtype: torch.dtype,
) -> None:
    g = torch.Generator().manual_seed(601)
    if gs_kind.startswith("2d"):
        lo = torch.randint(0, 16, (32, 48), generator=g)
        hi = torch.randint(0, 16, (32, 48), generator=g)
        ws = (torch.rand(32, 6, generator=g) + 0.25).to(scale_dtype)
        gs = (
            torch.tensor(2.35, dtype=torch.float32)
            if gs_kind == "2d_scalar"
            else (torch.rand(32, 1, generator=g) + 0.5).to(torch.float32)
        )
    else:
        lo = torch.randint(0, 16, (4, 16, 32), generator=g)
        hi = torch.randint(0, 16, (4, 16, 32), generator=g)
        ws = (torch.rand(4, 16, 4, generator=g) + 0.25).to(scale_dtype)
        gs = (
            (torch.rand(4, 1, 1, generator=g) + 0.5).to(torch.float32)
            if gs_kind == "3d_per_expert"
            else (torch.rand(4, 16, 1, generator=g) + 0.5).to(torch.float32)
        )
    packed = ((lo.to(torch.uint8) & 0xF) | ((hi.to(torch.uint8) & 0xF) << 4)).contiguous()

    got = dequantize_nvfp4_tensor(packed, ws, gs, dtype=dtype, group_size=16, global_scale_mode=mode)

    # Explicit hoisted reference matching `v * (sc * inv_gs)` / `v * (sc * gs)`
    lut = torch.tensor(qa.NVFP4_E2M1_TABLE, dtype=torch.float32)
    nib = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    fp4 = lut[nib.long()]
    eff_s = ws.float() * ((1.0 / gs) if mode == "divisor" else gs)
    ref = (fp4.reshape(*ws.shape, 16) * eff_s.unsqueeze(-1)).reshape(fp4.shape).to(dtype)
    assert float((got - ref).abs().max().item()) == 0.0

    # Cross-check divisor(gs) == multiplier(1.0 / gs) with exact 0.0 diff!
    if mode == "divisor":
        got_inv_mul = dequantize_nvfp4_tensor(
            packed, ws, 1.0 / gs, dtype=dtype, group_size=16, global_scale_mode="multiplier"
        )
        assert float((got - got_inv_mul).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton FP8/NVFP4/SwiGLU kernels")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_triton_fp8_nvfp4_swiglu_exact_parity(dtype: torch.dtype) -> None:
    g = torch.Generator().manual_seed(707)
    # 1) Fused Triton FP8 [128,128] 3D + 2D + per-row + scalar
    w3 = torch.randn(4, 260, 140, generator=g) * 0.5
    q3, s3 = quantize_fp8_blockwise(w3, block_size=(128, 128))
    tri_fp8 = _maybe_triton_dequant_fp8(q3.cuda(), s3.cuda(), dtype, block_size=(128, 128))
    assert tri_fp8 is not None
    ref_fp8 = dequantize_fp8_tensor(q3, s3, dtype=dtype, block_size=(128, 128)).cuda()
    assert float((tri_fp8 - ref_fp8).abs().max().item()) == 0.0

    # 2) Coalesced + hoisted-inv_gs Triton NVFP4 (divisor & multiplier)
    lo = torch.randint(0, 16, (4, 32, 64), generator=g)
    hi = torch.randint(0, 16, (4, 32, 64), generator=g)
    packed = ((lo.to(torch.uint8) & 0xF) | ((hi.to(torch.uint8) & 0xF) << 4)).contiguous()
    ws = (torch.rand(4, 32, 8, generator=g) + 0.25).to(torch.float8_e4m3fn)
    gs = (torch.rand(4, 32, 1, generator=g) + 0.5).to(torch.float32)
    for mode in ("divisor", "multiplier"):
        tri_nv = _maybe_triton_dequant_nvfp4(packed.cuda(), ws.cuda(), gs.cuda(), dtype, 16, mode)
        assert tri_nv is not None
        ref_nv = dequantize_nvfp4_tensor(packed, ws, gs, dtype=dtype, group_size=16, global_scale_mode=mode).cuda()
        if dtype == torch.bfloat16:
            assert float((tri_nv - ref_nv).abs().max().item()) == 0.0
        else:
            # FP32 allows 1-ULP (~9.5e-7) rounding difference between hoisted `*(1/gs)` and `/gs`.
            assert float((tri_nv - ref_nv).abs().max().item()) <= 1e-5

    # 3) Fused Triton SwiGLU backward
    gu = (torch.randn(128, 256, generator=g) * 2.0).to(device="cuda", dtype=dtype)
    gm = torch.randn(128, 128, generator=g).to(device="cuda", dtype=dtype)
    tri_sw = _maybe_triton_swiglu_backward(gu, gm)
    assert tri_sw is not None
    g_ref, u_ref = gu.float().chunk(2, dim=-1)
    g_ref = g_ref.detach().requires_grad_(True)
    u_ref = u_ref.detach().requires_grad_(True)
    dg, du = torch.autograd.grad(F.silu(g_ref) * u_ref, (g_ref, u_ref), gm.float())
    ref_sw = torch.cat((dg, du), dim=-1).to(dtype)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(tri_sw, ref_sw, atol=tol, rtol=tol)


# ==============================================================================
# 5. Analytic SwiGLU backward (`B7`)
# ==============================================================================


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
def test_swiglu_backward_analytic_matches_autograd_across_regimes(dtype: torch.dtype) -> None:
    torch.manual_seed(808)
    # Cover extreme saturation [-50, +50] and non-power-of-2 I=75
    gate = (torch.linspace(-50.0, 50.0, steps=48 * 75).reshape(48, 75) + 0.1 * torch.randn(48, 75)).to(dtype)
    up = (torch.randn(48, 75) * 1.2).to(dtype)
    gu_out = torch.cat((gate, up), dim=-1)
    grad_mid = (torch.randn(48, 75) * 0.7).to(dtype)

    got = _swiglu_backward_analytic(gu_out, grad_mid)
    assert got.dtype == dtype and tuple(got.shape) == (48, 150)
    assert torch.isfinite(got).all()

    g64 = gate.double().detach().requires_grad_(True)
    u64 = up.double().detach().requires_grad_(True)
    dg64, du64 = torch.autograd.grad(F.silu(g64) * u64, (g64, u64), grad_mid.double())
    ref64 = torch.cat((dg64, du64), dim=-1)

    max_err = float((got.double() - ref64).abs().max().item())
    if dtype == torch.float64:
        assert max_err < 1e-12
    elif dtype == torch.float32:
        assert max_err < 5e-5
    elif dtype == torch.float16:
        assert max_err < 5e-2
    else:
        assert max_err < 0.25

    # 3D shape & empty 0-row edge case
    got_3d = _swiglu_backward_analytic(gu_out.view(3, 16, 150), grad_mid.view(3, 16, 75))
    assert torch.equal(got_3d.reshape(48, 150), got)
    got_empty = _swiglu_backward_analytic(gu_out[:0], grad_mid[:0])
    assert tuple(got_empty.shape) == (0, 150) and got_empty.dtype == dtype
    assert _maybe_triton_swiglu_backward(gu_out, grad_mid) is None  # CPU returns None


# ==============================================================================
# 6. `lsa.py` deferred `record_stats` zero-sync forward & exact `LSAManager.stats()`
# ==============================================================================


def test_lsa_build_sparse_mem_table_and_attention_record_stats_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(909)
    cfg = LSAConfig(
        mode="sparse",
        index_dim=16,
        rotary_dim=4,
        pool=2,
        block_size=16,
        avg_bucket_keys=4,
        max_bucket_keys=8,
        num_select=2,
        window=16,
        sinks=4,
        query_chunk=16,
        distill_weight=0.0,
    )
    b, hq, g_kv, t_len, dh = 1, 8, 2, 80, 16
    ix = LSAIndexer(hq, g_kv, dh, cfg, layer_id=0)
    q = torch.randn(b, hq, t_len, dh)
    k = torch.randn(b, g_kv, t_len, dh)
    v = torch.randn(b, g_kv, t_len, dh)
    qpos = torch.arange(t_len)
    with torch.no_grad():
        index = ix.build(k)
        qz = ix.query_latent(q, pass_idx=1)
    assert index is not None

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() must not be called during LSA forward record_stats")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() must not be called during LSA forward record_stats")

    # 1) `_build_sparse_mem_table` with `index=None` AND `index!=None`: ZERO host syncs!
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard_none:
            _build_sparse_mem_table(
                qz, qpos, None, ix, tk=t_len, q_base_pos=0, cur_pass=1, record_tail_len=16, record_stats=True
            )
    assert guard_none.violations == [], f"Sync ops in _build_sparse_mem_table(index=None): {guard_none.violations}"
    kpq_none_t = ix.last_stats["keys_per_query"]
    assert isinstance(kpq_none_t, torch.Tensor) and kpq_none_t.ndim == 0 and not kpq_none_t.requires_grad
    # For tail queries 64..79 with w=16, sinks=4: each query sees 16 window + 4 sink = 20.0 keys!
    assert float(kpq_none_t.item()) == pytest.approx(20.0, abs=1e-5)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard_idx:
            mem_signed = _build_sparse_mem_table(
                qz, qpos, index, ix, tk=t_len, q_base_pos=0, cur_pass=1, record_tail_len=16, record_stats=True
            )
    assert guard_idx.violations == [], f"Sync ops in _build_sparse_mem_table(index): {guard_idx.violations}"
    kpq_idx_t = ix.last_stats["keys_per_query"]
    assert isinstance(kpq_idx_t, torch.Tensor) and kpq_idx_t.ndim == 0 and not kpq_idx_t.requires_grad
    expected_kpq = 20.0 + float((mem_signed[:, :, -16:, :] >= 0).sum().item()) / float(b * g_kv * 16)
    assert float(kpq_idx_t.item()) == pytest.approx(expected_kpq, abs=1e-5)

    # 2) Full `lsa_attention` (sparse mode, multi-chunk `_sparse_chunk` with `record_stats=True`): ZERO syncs!
    mod = nn.Module()
    mod.lsa_indexer = ix  # type: ignore[assignment]
    ix.last_stats.clear()
    saved_dense = _DENSE_FN[0]
    _DENSE_FN[0] = dense_causal_attention
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_item)
            mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
            with _ZeroHostSyncGuard() as guard_attn:
                out_attn, _ = lsa_attention(mod, q, k, v)
    finally:
        _DENSE_FN[0] = saved_dense

    assert guard_attn.violations == [], f"Sync ops in lsa_attention sparse forward: {guard_attn.violations}"
    assert out_attn.shape == (b, t_len, hq, dh) and torch.isfinite(out_attn).all()
    kpq_attn_t = ix.last_stats["keys_per_query"]
    assert isinstance(kpq_attn_t, torch.Tensor) and kpq_attn_t.ndim == 0 and not kpq_attn_t.requires_grad
    assert float(kpq_attn_t.item()) == pytest.approx(expected_kpq, abs=1e-5)


def test_lsa_manager_stats_returns_exact_python_floats_after_zero_sync_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(911)
    model = build_toy(
        seed=42,
        num_hidden_layers=4,
        full_attention_interval=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    mgr = install_lsa(
        model,
        LSAConfig(
            mode="sparse",
            index_dim=8,
            rotary_dim=2,
            pool=2,
            block_size=8,
            avg_bucket_keys=4,
            max_bucket_keys=4,
            num_select=2,
            window=8,
            sinks=2,
            query_chunk=8,
            distill_weight=0.0,
            recall_check_every=0,
        ),
    )
    ids = torch.randint(0, 64, (1, 32), generator=torch.Generator().manual_seed(13))

    from qloop.model import lsa as lsa_mod
    from qloop.model import toy as toy_mod

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() must not be called during forward")

    lsa_sync_violations: list[str] = []
    orig_lsa_attn = toy_mod.TOY_ATTENTION_FUNCTIONS[lsa_mod.LSA_IMPL_NAME]

    def _guarded_lsa_attn(*args: Any, **kwargs: Any) -> Any:
        with _ZeroHostSyncGuard() as g:
            res = orig_lsa_attn(*args, **kwargs)
        lsa_sync_violations.extend(g.violations)
        return res

    with torch.no_grad(), monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setitem(toy_mod.TOY_ATTENTION_FUNCTIONS, lsa_mod.LSA_IMPL_NAME, _guarded_lsa_attn)
        out = model(ids)
    assert lsa_sync_violations == [], f"Unexpected host-sync ops in LSA forward: {lsa_sync_violations}"
    assert torch.isfinite(out.logits).all()

    # Inside each layer indexer, `keys_per_query` is stored lazily as a detached 0-D tensor
    assert len(mgr.indexers) >= 2
    for ix in mgr.indexers.values():
        kpq = ix.last_stats["keys_per_query"]
        assert isinstance(kpq, torch.Tensor) and kpq.ndim == 0 and not kpq.requires_grad

    # `LSAManager.stats()` converts lazily to exact Python `float`s!
    st = mgr.stats()
    assert len(st) > 2
    kpq_keys = [k for k in st if "keys_per_query" in k]
    assert len(kpq_keys) >= 2 * len(mgr.indexers)
    for k, v in st.items():
        assert type(v) is float, f"Expected Python float for {k}, got {type(v)}"
        assert math.isfinite(v)
    for lid, ix in mgr.indexers.items():
        kpq_val = ix.last_stats["keys_per_query"]
        assert isinstance(kpq_val, torch.Tensor)
        assert st[f"lsa/keys_per_query/L{lid}"] == pytest.approx(float(kpq_val.item()), abs=1e-6)
        assert 0.0 < st[f"lsa/keys_per_query/L{lid}"] <= 32.0
