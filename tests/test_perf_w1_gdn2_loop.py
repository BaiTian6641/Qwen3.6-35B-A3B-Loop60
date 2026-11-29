"""Wave 1.2 + Wave 1.4 verification tests: GDN-2 fused gates/no-double-ckpt + LoopController optimizations."""
from __future__ import annotations

import ast
import copy
import re
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from qloop.config import load_config
from qloop.model import gdn2 as gdn2_mod
from qloop.model import loop as loop_mod
from qloop.model.gdn2 import (
    GDN2Adapter,
    GDN2Config,
    _GDN2GateEpilogueFn,
    asymmetric_tanh_bound,
    install_gdn2,
    logistic_shift,
    recurrent_gdn2,
)
from qloop.model.loop import LoopSpec, apply_loop
from qloop.model.lsa import install_lsa
from qloop.model.toy import build_toy

ROOT = Path(__file__).resolve().parent.parent
QWEN_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
TOY_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(16)]
TOY_SPEC = {
    "prelude_end": 4,
    "core_end": 12,
    "num_passes": 2,
    "target_virtual_layers": 24,
    "kv_share": True,
    "bridge_mode": "subspace",
    "bridge_rank": 8,
    "bridge_up_std": 0.05,
    "bridge_init": [0.05, 0.25, 0.70],
    "attn_adapter_rank": 4,
    "per_pass_router": True,
    "router_adapter_rank": 4,
    "gate_mode": "softplus_floor",
    "gate_floor_start": 0.05,
    "gate_floor_end": 0.02,
    "gate_init": -1.0,
    "capture_pass_hiddens": True,
}


def _ids(b: int = 2, t: int = 12, seed: int = 17, vocab: int = 97) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, t), generator=g)


def _naive_compute_gates_ref(
    ad: GDN2Adapter,
    x_in: torch.Tensor,
    g_base: torch.Tensor,
    beta_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unfused FP32/FP64 reference matching the original 4-GEMM `GDN2Adapter.compute_gates` formula."""
    bsz, seq_len, _ = x_in.shape
    hv, dk, dv = ad.num_v_heads, ad.head_k_dim, ad.head_v_dim
    acc_dt = torch.float64 if x_in.dtype == torch.float64 else torch.float32
    xf = x_in.to(acc_dt)
    b_down = None if ad.down.bias is None else ad.down.bias.to(acc_dt)
    h = F.silu(F.linear(xf, ad.down.weight.to(acc_dt), b_down))
    cap_g = float(ad.cfg.gate_logit_cap)

    b_e = None if ad.erase_up.bias is None else ad.erase_up.bias.to(acc_dt)
    b_w = None if ad.write_up.bias is None else ad.write_up.bias.to(acc_dt)
    b_d = None if ad.decay_up.bias is None else ad.decay_up.bias.to(acc_dt)
    d_erase = (cap_g * torch.tanh(F.linear(h, ad.erase_up.weight.to(acc_dt), b_e))).view(bsz, seq_len, hv, dk)
    d_write = (cap_g * torch.tanh(F.linear(h, ad.write_up.weight.to(acc_dt), b_w))).view(bsz, seq_len, hv, dv)
    d_raw = F.linear(h, ad.decay_up.weight.to(acc_dt), b_d).view(bsz, seq_len, hv, dk)

    if ad.cfg.decay_log_min is not None or ad.cfg.decay_log_max is not None:
        cap_min = float(ad.cfg.decay_log_min) if ad.cfg.decay_log_min is not None else -float(ad.cfg.decay_log_cap)
        cap_max = float(ad.cfg.decay_log_max) if ad.cfg.decay_log_max is not None else float(ad.cfg.decay_log_cap)
        d_decay = asymmetric_tanh_bound(d_raw, cap_min, cap_max)
    else:
        d_decay = float(ad.cfg.decay_log_cap) * torch.tanh(d_raw)

    beta_f = beta_base.to(acc_dt).clamp(0.0, 1.0).unsqueeze(-1)
    b_gate = logistic_shift(beta_f, d_erase)
    b_scale = ad.neg_eigval_scale()
    if b_scale is not None:
        b_gate = b_gate * b_scale.to(dtype=acc_dt, device=b_gate.device).view(1, 1, hv, 1)
    w_gate = logistic_shift(beta_f, d_write)
    g_vec = g_base.to(acc_dt).clamp(max=0.0).unsqueeze(-1) * d_decay.exp()
    return g_vec, b_gate, w_gate


# ==============================================================================
# 1. GDN-2 Fused compute_gates(), _GDN2GateEpilogueFn, GVA & No-Double-Ckpt
# ==============================================================================


@pytest.mark.parametrize("use_asym", [False, True])
@pytest.mark.parametrize("neg_boost", [0.0, 0.5])
@pytest.mark.parametrize("dk_dv", [(8, 8), (8, 12)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gdn2_fused_compute_gates_fwd_bwd_and_state_dict_parity(
    use_asym: bool,
    neg_boost: float,
    dk_dv: tuple[int, int],
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused 2-GEMM `compute_gates` preserves exact `state_dict` keys and matches naive FP32/FP64 fwd+bwd."""
    torch.manual_seed(101 + int(use_asym) + int(neg_boost > 0) * 10)
    bsz, seq_len, hs, hv = 2, 11, 24, 4
    dk, dv = dk_dv
    cfg = GDN2Config(
        rank=8,
        gate_logit_cap=6.0,
        decay_log_cap=1.5,
        decay_log_min=-3.0 if use_asym else None,
        decay_log_max=0.5 if use_asym else None,
        neg_eigval_max_boost=neg_boost,
    )
    ad_fused = GDN2Adapter(hs, hv, dk, dv, cfg, layer_id=0).to(dtype=dtype)
    with torch.no_grad():
        for p in ad_fused.parameters():
            p.copy_(0.25 * torch.randn_like(p))
    ad_ref = copy.deepcopy(ad_fused)

    expected_keys = {"down.weight", "erase_up.weight", "write_up.weight", "decay_up.weight"}
    if neg_boost > 0.0:
        expected_keys.add("neg_gamma_raw")
    assert set(ad_fused.state_dict().keys()) == expected_keys

    x0 = torch.randn(bsz, seq_len, hs, dtype=dtype)
    g0 = torch.randn(bsz, seq_len, hv, dtype=dtype) * 0.4 - 0.15  # spans negative & positive (clamp test)
    beta0 = torch.rand(bsz, seq_len, hv, dtype=dtype) * 1.2 - 0.1  # spans <0, (0,1), >1

    xf, gf, bf = (t.clone().requires_grad_(True) for t in (x0, g0, beta0))
    xr, gr, br = (t.clone().requires_grad_(True) for t in (x0, g0, beta0))

    # Count F.linear invocations inside compute_gates: must be exactly 2 (down + 1 fused cat up GEMM)!
    linear_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_linear = F.linear

    def _counting_linear(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        linear_calls.append((tuple(inp.shape), tuple(weight.shape)))
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(F, "linear", _counting_linear)
    gv_f, bg_f, wg_f = ad_fused.compute_gates(xf, gf, bf)
    monkeypatch.undo()
    assert len(linear_calls) == 2, f"expected 2 GEMMs (down + fused 3x up), got {len(linear_calls)}: {linear_calls}"
    assert linear_calls[1][1] == (hv * (2 * dk + dv), ad_fused.eff_rank)

    gv_r, bg_r, wg_r = _naive_compute_gates_ref(ad_ref, xr, gr, br)

    tol = 1e-11 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(gv_f, gv_r, rtol=tol, atol=tol)
    torch.testing.assert_close(bg_f, bg_r, rtol=tol, atol=tol)
    torch.testing.assert_close(wg_f, wg_r, rtol=tol, atol=tol)

    w_g = torch.randn_like(gv_r)
    w_b = torch.randn_like(bg_r)
    w_w = torch.randn_like(wg_r)
    ((gv_f * w_g).sum() + (bg_f * w_b).sum() + (wg_f * w_w).sum()).backward()
    ((gv_r * w_g).sum() + (bg_r * w_b).sum() + (wg_r * w_w).sum()).backward()

    for nm, tf, tr in zip(("x_in", "g_base", "beta_base"), (xf, gf, bf), (xr, gr, br)):
        assert tf.grad is not None and tr.grad is not None, nm
        torch.testing.assert_close(tf.grad, tr.grad, rtol=tol, atol=tol, msg=f"input grad mismatch on {nm}")

    for (pn, pf), (_, pr) in zip(ad_fused.named_parameters(), ad_ref.named_parameters()):
        assert pf.grad is not None and pr.grad is not None, pn
        torch.testing.assert_close(pf.grad, pr.grad, rtol=tol, atol=tol, msg=f"param grad mismatch on {pn}")


def test_gdn2_compute_gates_supports_optional_biases() -> None:
    torch.manual_seed(7)
    bsz, seq_len, hs, hv, dk = 2, 5, 16, 4, 8
    cfg = GDN2Config(rank=4, decay_log_min=-3.0, decay_log_max=0.5)
    ad = GDN2Adapter(hs, hv, dk, dk, cfg, layer_id=0)
    ad.down.bias = nn.Parameter(torch.randn(ad.eff_rank) * 0.1)
    ad.erase_up.bias = nn.Parameter(torch.randn(hv * dk) * 0.1)
    ad.decay_up.bias = nn.Parameter(torch.randn(hv * dk) * 0.1)  # leave write_up.bias = None (mixed!)
    with torch.no_grad():
        for p in ad.parameters():
            p.copy_(0.2 * torch.randn_like(p))
    ad_ref = copy.deepcopy(ad)

    x = torch.randn(bsz, seq_len, hs, requires_grad=True)
    g = -0.1 - 0.3 * torch.rand(bsz, seq_len, hv)
    beta = 0.1 + 0.8 * torch.rand(bsz, seq_len, hv)
    xr = x.detach().clone().requires_grad_(True)

    o_f = ad.compute_gates(x, g, beta)
    o_r = _naive_compute_gates_ref(ad_ref, xr, g, beta)
    for a, b in zip(o_f, o_r):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    weights = [torch.randn_like(t) for t in o_r]
    sum((a * w).sum() for a, w in zip(o_f, weights)).backward()
    sum((b * w).sum() for b, w in zip(o_r, weights)).backward()
    assert x.grad is not None and xr.grad is not None
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)
    for (pn, pf), (_, pr) in zip(ad.named_parameters(), ad_ref.named_parameters()):
        assert pf.grad is not None and pr.grad is not None, pn
        torch.testing.assert_close(pf.grad, pr.grad, rtol=1e-5, atol=1e-5, msg=pn)


@pytest.mark.parametrize("use_asym", [False, True])
@pytest.mark.parametrize("has_b_scale", [False, True])
def test_gdn2_gate_epilogue_fn_analytic_backward_gradcheck_and_edge_cases(
    use_asym: bool,
    has_b_scale: bool,
) -> None:
    """Finite-difference `gradcheck` on `_GDN2GateEpilogueFn` (exact analytic backward used by Triton bwd)."""
    torch.manual_seed(33 + int(use_asym) + 2 * int(has_b_scale))
    bsz, seq_len, hv, dk = 1, 3, 2, 5  # non-power-of-2 DK
    raw = (torch.randn(bsz, seq_len, 3, hv, dk, dtype=torch.float64) * 0.7).detach().requires_grad_(True)
    g_base = (-0.15 - 0.35 * torch.rand(bsz, seq_len, hv, dtype=torch.float64)).detach().requires_grad_(True)
    beta_base = (0.15 + 0.70 * torch.rand(bsz, seq_len, hv, dtype=torch.float64)).detach().requires_grad_(True)
    b_scale = (0.6 + 0.8 * torch.rand(hv, dtype=torch.float64)).detach().requires_grad_(True) if has_b_scale else None

    cap_g, cap_min, cap_max = 6.0, -3.0, (0.5 if use_asym else 1.5)
    if has_b_scale:
        assert torch.autograd.gradcheck(
            lambda r, gb, bt, bs: _GDN2GateEpilogueFn.apply(
                r, gb, bt, bs, cap_g, cap_min, cap_max, use_asym, torch.float64
            ),
            (raw, g_base, beta_base, b_scale),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda r, gb, bt: _GDN2GateEpilogueFn.apply(
                r, gb, bt, None, cap_g, cap_min, cap_max, use_asym, torch.float64
            ),
            (raw, g_base, beta_base),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )

    # Boundary & partial-None cotangent checks (g_base > 0 => exact 0 grad; beta_base in {0, 1} => finite)
    raw_e = torch.tensor(
        [[[[[0.0, 4.0, -4.0, 20.0, -20.0]], [[0.0, -3.0, 3.0, -20.0, 20.0]], [[0.0, 2.0, -2.0, 20.0, -20.0]]]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    gb_e = torch.tensor([[[0.5]]], dtype=torch.float64, requires_grad=True)  # positive => clamped to 0
    bt_e = torch.tensor([[[0.0]]], dtype=torch.float64, requires_grad=True)  # exact boundary beta=0
    gv, bg, wg = _GDN2GateEpilogueFn.apply(raw_e, gb_e, bt_e, None, cap_g, cap_min, cap_max, use_asym, torch.float64)
    assert torch.equal(gv.detach(), torch.zeros_like(gv))
    assert torch.equal(bg.detach(), torch.zeros_like(bg))
    assert torch.equal(wg.detach(), torch.zeros_like(wg))
    # Backward through only b_gate (dg_vec=None, dw_gate=None)
    bg.sum().backward()
    assert raw_e.grad is not None and torch.isfinite(raw_e.grad).all()
    assert gb_e.grad is not None and float(gb_e.grad.abs().max()) == 0.0
    assert bt_e.grad is not None and torch.isfinite(bt_e.grad).all()


def test_gdn2_new_triton_kernels_use_int64_indexing() -> None:
    """Every `@triton.jit` kernel in `gdn2.py` (incl. gate epilogue fwd/bwd) must use `tl.int64` indexing."""
    src = (ROOT / "src" / "qloop" / "model" / "gdn2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    kernels: dict[str, bool] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("triton.jit" in d for d in decs):
                body = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                kernels[node.name] = "tl.int64" in body
    assert "_gdn2_gate_epilogue_fwd_kernel" in kernels
    assert "_gdn2_gate_epilogue_bwd_kernel" in kernels
    assert all(kernels.values()), f"Triton kernels missing tl.int64 indexing: {kernels}"


def test_gdn2_telemetry_guard_skips_no_grad_and_frozen_adapter() -> None:
    """`no_grad()` decode/prefill and frozen-adapter training must skip all optional stat reduction kernels."""
    torch.manual_seed(5)
    ad = GDN2Adapter(16, 4, 8, 8, GDN2Config(rank=4, decay_log_min=-3.0, decay_log_max=0.5), layer_id=0)
    with torch.no_grad():
        for p in ad.parameters():
            p.copy_(0.2 * torch.randn_like(p))
    x = torch.randn(1, 8, 16)
    g = -0.1 - 0.2 * torch.rand(1, 8, 4)
    beta = 0.2 + 0.6 * torch.rand(1, 8, 4)

    # 1) no_grad T=1 decode & T=8 prefill -> zero pending stats!
    ad.train()
    with torch.no_grad():
        ad.compute_gates(x[:, :1], g[:, :1], beta[:, :1])
        assert not ad._pending_stat_tensors
        ad.compute_gates(x, g, beta)
        assert not ad._pending_stat_tensors

    # 2) Frozen adapter (Stage U1: train_gdn2=false) with grad enabled -> zero pending stats!
    for p in ad.parameters():
        p.requires_grad_(False)
    ad.compute_gates(x, g, beta)
    assert not ad._pending_stat_tensors

    # 3) Trainable adapter in train() with grad enabled -> populates detached pending stat tensors
    for p in ad.parameters():
        p.requires_grad_(True)
    ad.compute_gates(x, g, beta)
    assert set(ad._pending_stat_tensors.keys()) == {"erase_write_l1", "decay_spread", "decay_horizon_mult_max"}
    assert all(not t.requires_grad for t in ad._pending_stat_tensors.values())
    st = ad.last_stats
    assert st["erase_write_l1"] > 0.0 and st["decay_spread"] > 0.0 and st["decay_horizon_mult_max"] > 1.0


def test_run_fla_gdn2_native_gva_skip_and_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_run_fla_gdn2` avoids redundant `repeat_interleave` when `fused_recurrent_gdn2` supports GVA natively,
    and safely falls back to `repeat_interleave` if `fla` expects matched heads.
    """
    torch.manual_seed(19)
    bsz, hq, hk, hv, dk, dv = 1, 2, 2, 4, 8, 8
    q = torch.randn(bsz, 1, hq, dk)
    k = torch.randn(bsz, 1, hk, dk)
    v = torch.randn(bsz, 1, hv, dv)
    g = -0.05 - 0.2 * torch.rand(bsz, 1, hv, dk)
    b = 0.1 + 0.8 * torch.rand(bsz, 1, hv, dk)
    w = 0.1 + 0.8 * torch.rand(bsz, 1, hv, dv)
    s0 = 0.2 * torch.randn(bsz, hv, dk, dv)
    ref_o, ref_s = recurrent_gdn2(q, k, v, g, b, w, backend="pytorch", initial_state=s0, output_final_state=True)

    seen_heads: list[tuple[int, int]] = []

    def _gva_rec(*, q, k, v, g, b, w, scale=None, initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False):
        seen_heads.append((int(q.shape[2]), int(k.shape[2])))
        return recurrent_gdn2(
            q, k, v, g, b, w, backend="pytorch", initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, scale=scale,
        )

    _gva_rec._supports_gva = True  # type: ignore[attr-defined]
    monkeypatch.setattr(gdn2_mod, "_is_fla_eligible_tensor", lambda _t: True)
    monkeypatch.setattr(gdn2_mod, "_get_fla_gdn2_ops", lambda: (_gva_rec, _gva_rec))
    monkeypatch.setattr(gdn2_mod, "_FLA_GDN2_GVA_SUPPORT", {})

    with torch.no_grad():
        o_gva, s_gva = recurrent_gdn2(
            q, k, v, g, b, w, backend="fla_gdn2", initial_state=s0, output_final_state=True
        )
    assert seen_heads == [(hq, hk)], f"expected native GVA heads {(hq, hk)} without repeat_interleave, got {seen_heads}"
    torch.testing.assert_close(o_gva, ref_o, rtol=1e-5, atol=1e-5)
    assert s_gva is not None and ref_s is not None
    torch.testing.assert_close(s_gva, ref_s, rtol=1e-5, atol=1e-5)

    # Safe fallback: op advertises GVA but rejects mismatched heads -> caches False and retries expanded
    fb_heads: list[tuple[int, int]] = []

    def _strict_rec(*, q, k, v, g, b, w, scale=None, initial_state=None, output_final_state=False,
                    use_qk_l2norm_in_kernel=False):
        fb_heads.append((int(q.shape[2]), int(k.shape[2])))
        if q.shape[2] != v.shape[2]:
            raise AssertionError("head count mismatch")
        return recurrent_gdn2(
            q, k, v, g, b, w, backend="pytorch", initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, scale=scale,
        )

    _strict_rec._supports_gva = True  # type: ignore[attr-defined]
    monkeypatch.setattr(gdn2_mod, "_get_fla_gdn2_ops", lambda: (_strict_rec, _strict_rec))
    monkeypatch.setattr(gdn2_mod, "_FLA_GDN2_GVA_SUPPORT", {})

    with torch.no_grad():
        o_fb1, _ = recurrent_gdn2(q, k, v, g, b, w, backend="fla_gdn2", initial_state=s0, output_final_state=True)
        o_fb2, _ = recurrent_gdn2(q, k, v, g, b, w, backend="fla_gdn2", initial_state=s0, output_final_state=True)
    assert fb_heads == [(hq, hk), (hv, hv), (hv, hv)]
    torch.testing.assert_close(o_fb1, ref_o, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_fb2, ref_o, rtol=1e-5, atol=1e-5)


def test_gdn2_disables_segment_checkpointing_when_fla_seg0_or_ckpt_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fla_segment_len=0` or `checkpoint_segments=False` must NEVER invoke `torch.utils.checkpoint.checkpoint`."""
    torch.manual_seed(23)
    bsz, seq_len, hs, hv, dk, dv = 1, 64, 12, 2, 4, 4
    ckpt_calls = 0
    orig_ckpt = gdn2_mod.checkpoint

    def _spy_ckpt(*args: Any, **kwargs: Any) -> Any:
        nonlocal ckpt_calls
        ckpt_calls += 1
        return orig_ckpt(*args, **kwargs)

    def _fake_fla(*, q, k, v, g, b, w, scale=None, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False):
        return recurrent_gdn2(
            q, k, v, g, b, w, backend="pytorch", initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, scale=scale,
        )

    monkeypatch.setattr(gdn2_mod, "checkpoint", _spy_ckpt)
    monkeypatch.setattr(gdn2_mod, "_is_fla_eligible_tensor", lambda _t: True)
    monkeypatch.setattr(gdn2_mod, "_get_fla_gdn2_ops", lambda: (_fake_fla, _fake_fla))

    x = torch.randn(bsz, seq_len, hs, requires_grad=True)
    q = torch.randn(bsz, seq_len, hv, dk, requires_grad=True)
    k = torch.randn(bsz, seq_len, hv, dk, requires_grad=True)
    v = torch.randn(bsz, seq_len, hv, dv, requires_grad=True)
    gb = -0.1 - 0.2 * torch.rand(bsz, seq_len, hv)
    bt = 0.2 + 0.6 * torch.rand(bsz, seq_len, hv)
    dummy_attn = nn.Module()
    dummy_attn.train()

    def _never(*_a: Any, **_kw: Any):
        raise AssertionError("orig_fn should not be called")

    # 1) fla_segment_len=0 -> single-shot, 0 checkpoint calls
    ad0 = GDN2Adapter(
        hs, hv, dk, dv, GDN2Config(rank=4, fla_segment_len=0, checkpoint_segments=True, backend="fla_gdn2"), 0
    )
    with torch.no_grad():
        ad0.erase_up.weight.normal_(0, 0.1)
    w0 = gdn2_mod._make_rule_wrapper(dummy_attn, ad0, [x], _never, recurrent_only=False)
    o0, _ = w0(q, k, v, gb, bt)
    o0.sum().backward()
    assert ckpt_calls == 0

    # 2) checkpoint_segments=False (even with fla_segment_len=64 & direct _run_adapter_fla_segmented!) -> 0 ckpt calls
    ad_nockpt = GDN2Adapter(
        hs, hv, dk, dv, GDN2Config(rank=4, fla_segment_len=64, checkpoint_segments=False, backend="fla_gdn2"), 0
    )
    with torch.no_grad():
        ad_nockpt.erase_up.weight.normal_(0, 0.1)
    w_nc = gdn2_mod._make_rule_wrapper(dummy_attn, ad_nockpt, [x], _never, recurrent_only=False)
    o1, _ = w_nc(q, k, v, gb, bt)
    o1.sum().backward()
    assert ckpt_calls == 0

    o2, _ = gdn2_mod._run_adapter_fla_segmented(
        ad_nockpt,
        "fla_gdn2",
        x,
        q,
        k,
        v,
        gb,
        bt,
        seg_len=16,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        scale=None,
    )
    o2.sum().backward()
    assert ckpt_calls == 0


# ==============================================================================
# 2. LoopController Auto Frozen-Prefix no_grad(), Stride Ckpt & Batched Coda
# ==============================================================================


def _build_frozen_d1_stage_u1_toy(*, checkpoint: bool = True, checkpoint_every: int = 1, checkpoint_coda: bool = True):
    model = build_toy()
    gdn2 = install_gdn2(
        model,
        {
            "rank": 4,
            "chunk_size": 8,
            "segment_chunks": 2,
            "checkpoint_segments": False,
            "fla_segment_len": 0,
            "backend": "pytorch",
        },
    )
    lsa = install_lsa(
        model,
        {
            "mode": "sparse",
            "index_dim": 8,
            "index_on": "nope",
            "rotary_dim": 4,
            "pool": 2,
            "block_size": 8,
            "avg_bucket_keys": 2,
            "max_bucket_keys": 4,
            "num_select": 2,
            "window": 8,
            "sinks": 2,
            "query_chunk": 8,
        },
    )
    with torch.no_grad():
        for ad in gdn2.adapters.values():
            ad.erase_up.weight.normal_(0, 0.05)
            ad.write_up.weight.normal_(0, 0.05)
            ad.decay_up.weight.normal_(0, 0.05)
    ctl = apply_loop(
        model,
        {
            **TOY_SPEC,
            "checkpoint": checkpoint,
            "checkpoint_every": checkpoint_every,
            "checkpoint_coda": checkpoint_coda,
        },
    )
    with torch.no_grad():
        if ctl.adapters.pass_attn is not None:
            for pdict in ctl.adapters.pass_attn.layers.values():
                for proj in pdict.values():
                    proj.up.normal_(0, 0.05)
        if ctl.adapters.pass_router is not None:
            ctl.adapters.pass_router.up.normal_(0, 0.05)
            ctl.adapters.pass_router.bias.normal_(0, 0.05)
    # Freeze 100% of d=1 (base + gdn2 + lsa); keep ONLY loop_adapters trainable
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ctl.trainable_parameters():
        p.requires_grad_(True)
    return model, ctl, gdn2, lsa


def test_loop_prefix_frozen_no_grad_bit_exact_outputs_context_and_grads(monkeypatch: pytest.MonkeyPatch) -> None:
    """`prefix_frozen=True` bypasses checkpointing on Prelude+Pass1 and matches standard path bit-exactly."""
    torch.manual_seed(42)
    m_fast, ctl_fast, _, _ = _build_frozen_d1_stage_u1_toy(checkpoint=True)
    torch.manual_seed(42)
    m_std, ctl_std, _, _ = _build_frozen_d1_stage_u1_toy(checkpoint=True)

    ids = _ids(b=2, t=20, seed=55)
    m_fast.train()
    m_std.train()

    # Spy on loop_mod.checkpoint to verify Prelude + Pass 1 (vidx < 12) are NEVER checkpointed!
    ckpt_vidxs: list[int] = []
    orig_ckpt = loop_mod.checkpoint

    def _spy_ckpt(fn: Any, *args: Any, **kwargs: Any) -> Any:
        # Record active slot vidx from stack frame if inside VirtualLayer.forward
        import inspect as _insp

        for fr in _insp.stack()[1:4]:
            s_obj = fr.frame.f_locals.get("s")
            if isinstance(s_obj, loop_mod.Slot):
                ckpt_vidxs.append(s_obj.vidx)
                break
        return orig_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(loop_mod, "checkpoint", _spy_ckpt)
    out_fast = m_fast(ids, labels=ids)
    assert ctl_fast.ctx.prefix_frozen is True
    assert all(v >= ctl_fast.spec.prelude_end + ctl_fast.spec.core_len for v in ckpt_vidxs), (
        f"Prelude/Pass1 slots must bypass checkpoint when prefix_frozen=True, saw vidxs={ckpt_vidxs}"
    )
    out_fast.loss.backward()
    monkeypatch.undo()

    # Standard path: force prefix_frozen=False (checkpoint=True on all slots)
    monkeypatch.setattr(ctl_std, "_compute_prefix_frozen", lambda *_a, **_kw: False)
    out_std = m_std(ids, labels=ids)
    assert ctl_std.ctx.prefix_frozen is False
    out_std.loss.backward()

    # Bit-exact outputs and Pass-1 context artifacts!
    assert torch.equal(out_fast.logits.detach(), out_std.logits.detach())
    assert ctl_fast.ctx.anchor is not None and ctl_std.ctx.anchor is not None
    assert torch.equal(ctl_fast.ctx.anchor, ctl_std.ctx.anchor)
    assert torch.equal(ctl_fast.ctx.start[1], ctl_std.ctx.start[1])
    assert torch.equal(ctl_fast.ctx.pass_raw_h[1], ctl_std.ctx.pass_raw_h[1])
    assert torch.equal(ctl_fast.ctx.pass_exit_h[1], ctl_std.ctx.pass_exit_h[1])
    assert set(ctl_fast.ctx.kv_stash.keys()) == set(ctl_std.ctx.kv_stash.keys())
    for k_kv in ctl_fast.ctx.kv_stash:
        assert torch.equal(ctl_fast.ctx.kv_stash[k_kv], ctl_std.ctx.kv_stash[k_kv])
    assert set(ctl_fast.ctx.routing.keys()) == set(ctl_std.ctx.routing.keys())
    for k_rt in ctl_fast.ctx.routing:
        assert torch.equal(ctl_fast.ctx.routing[k_rt], ctl_std.ctx.routing[k_rt])

    # Identical loop_adapters gradients!
    for (n1, p1), (n2, p2) in zip(
        ctl_fast.adapters.named_parameters(),
        ctl_std.adapters.named_parameters(),
    ):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, n1
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-6, atol=1e-6, msg=f"grad mismatch on {n1}")


def test_loop_prefix_frozen_auto_detection_disables_for_any_trainable_prefix_dep() -> None:
    """Verify every condition in `_compute_prefix_frozen` (hidden_states, layers[:core_end], mor, d1_lora, engram)."""
    torch.manual_seed(9)
    model = build_toy()
    ctl = apply_loop(model, {**TOY_SPEC, "mor": True, "checkpoint": True})
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ctl.trainable_parameters():
        p.requires_grad_(True)
    ids = _ids(b=1, t=8)
    model.train()

    # 1) mor_router is trainable -> prefix_frozen MUST be False
    model(ids)
    assert ctl.ctx.prefix_frozen is False

    # Freeze mor_router -> now prefix_frozen MUST be True
    assert ctl.adapters.mor_router is not None
    for p in ctl.adapters.mor_router.parameters():
        p.requires_grad_(False)
    model(ids)
    assert ctl.ctx.prefix_frozen is True

    # 2) embed_tokens trainable (hidden_states.requires_grad=True) -> False
    model.model.embed_tokens.weight.requires_grad_(True)
    model(ids)
    assert ctl.ctx.prefix_frozen is False
    model.model.embed_tokens.weight.requires_grad_(False)

    # 3) Prelude or Core layer param trainable -> False
    ctl._orig["layers"][2].input_layernorm.weight.requires_grad_(True)
    model(ids)
    assert ctl.ctx.prefix_frozen is False
    ctl._orig["layers"][2].input_layernorm.weight.requires_grad_(False)

    ctl._orig["layers"][7].self_attn.q_proj.weight.requires_grad_(True)
    model(ids)
    assert ctl.ctx.prefix_frozen is False
    ctl._orig["layers"][7].self_attn.q_proj.weight.requires_grad_(False)

    # 4) Coda-only param trainable -> prefix_frozen STAYS True and Coda still gets gradients!
    coda_p = ctl._orig["layers"][13].input_layernorm.weight
    coda_p.requires_grad_(True)
    out = model(ids, labels=ids)
    assert ctl.ctx.prefix_frozen is True
    out.loss.backward()
    assert coda_p.grad is not None and float(coda_p.grad.abs().sum()) > 0.0
    coda_p.requires_grad_(False)
    coda_p.grad = None

    # 5) text_model.d1_lora / text_model.engram / text_model.expert_deltas trainable -> False; frozen -> True
    for attr in ("d1_lora", "engram", "expert_deltas"):
        dummy = nn.Linear(4, 4)
        setattr(model.model, attr, dummy)
        try:
            dummy.weight.requires_grad_(True)
            model(ids)
            assert ctl.ctx.prefix_frozen is False, f"{attr} trainable must disable prefix_frozen"
            for p in dummy.parameters():
                p.requires_grad_(False)
            model(ids)
            assert ctl.ctx.prefix_frozen is True, f"{attr} frozen must keep prefix_frozen=True"
        finally:
            delattr(model.model, attr)


def test_loop_selective_stride_checkpointing_and_coda_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """`checkpoint_every=2` + `checkpoint_coda=False` checkpoint exact slots and match uncheckpointed grads `< 1e-5`."""
    # Validation checks
    assert LoopSpec().checkpoint_every == 1
    assert LoopSpec().checkpoint_coda is True
    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="checkpoint_every"):
            LoopSpec(checkpoint_every=bad)  # type: ignore[arg-type]

    torch.manual_seed(77)
    m_ref, ctl_ref, _, _ = _build_frozen_d1_stage_u1_toy(checkpoint=False)
    torch.manual_seed(77)
    m_str, ctl_str, _, _ = _build_frozen_d1_stage_u1_toy(
        checkpoint=True, checkpoint_every=2, checkpoint_coda=False
    )

    ids = _ids(b=2, t=12, seed=61)
    m_ref.train()
    m_str.train()

    layer_ckpt_slots: list[tuple[int, int]] = []
    bridge_ckpts = 0
    coda_aux_ckpts = 0
    orig_ckpt = loop_mod.checkpoint

    def _spy_ckpt(fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_ckpts, coda_aux_ckpts
        import inspect as _insp

        for fr in _insp.stack()[1:4]:
            if fr.function == "forward_coda_from_core":
                coda_aux_ckpts += 1
                break
            s_obj = fr.frame.f_locals.get("s")
            if isinstance(s_obj, loop_mod.Slot):
                if getattr(fn, "__name__", "") == "run":
                    layer_ckpt_slots.append((s_obj.r, s_obj.phys))
                else:
                    bridge_ckpts += 1
                break
        return orig_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(loop_mod, "checkpoint", _spy_ckpt)
    out_str = m_str(ids, labels=ids)
    # Core is [4, 12), so Pass 2 with checkpoint_every=2 checkpoints strictly phys in {4, 6, 8, 10}; Coda=0!
    assert bridge_ckpts == 1
    assert layer_ckpt_slots == [(2, 4), (2, 6), (2, 8), (2, 10)]
    h_dir_str = ctl_str.forward_coda_from_core(ctl_str.ctx.pass_raw_h[2])
    assert coda_aux_ckpts == 0, "checkpoint_coda=False must disable checkpointing in forward_coda_from_core"
    loss_str = out_str.loss + 0.25 * h_dir_str.pow(2).mean()
    loss_str.backward()

    # Now flip checkpoint_coda=True and confirm forward_coda_from_core checkpoints all 4 coda layers
    ctl_str.spec.checkpoint_coda = True
    coda_aux_ckpts = 0
    _ = ctl_str.forward_coda_from_core(ctl_str.ctx.pass_raw_h[2].detach().requires_grad_(True))
    assert coda_aux_ckpts == 4
    monkeypatch.undo()

    # Uncheckpointed reference
    out_ref = m_ref(ids, labels=ids)
    h_dir_ref = ctl_ref.forward_coda_from_core(ctl_ref.ctx.pass_raw_h[2])
    (out_ref.loss + 0.25 * h_dir_ref.pow(2).mean()).backward()

    torch.testing.assert_close(out_str.logits.detach(), out_ref.logits.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_dir_str.detach(), h_dir_ref.detach(), rtol=1e-5, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(ctl_str.adapters.named_parameters(), ctl_ref.adapters.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-5, msg=f"stride ckpt grad mismatch on {n1}")


@pytest.mark.parametrize("bsz", [1, 2])
@pytest.mark.parametrize("mult", [2, 3])
def test_forward_coda_from_core_batched_multiples_fwd_bwd_and_masks(bsz: int, mult: int) -> None:
    """Batched `[k*B, T, H]` `forward_coda_from_core` repeats cached batch args (2D/4D/M-RoPE) and matches serial."""
    torch.manual_seed(88 + bsz * 10 + mult)
    model = build_toy()
    ctl = apply_loop(model, {**TOY_SPEC, "checkpoint": False})
    model.train()

    seq_len = 10
    ids = _ids(b=bsz, t=seq_len, seed=91)
    tm = model.model
    h0 = tm.embed_tokens(ids)
    # Distinct per-row position_ids and HF-style per-layer-type attention_mask + 1D cache_position
    pos_ids = torch.arange(seq_len)[None].expand(bsz, -1).clone()
    if bsz > 1:
        pos_ids[1] = pos_ids[1] + 3
    pos_emb = tm.rotary_emb(h0, pos_ids)
    cache_pos = torch.arange(seq_len)
    lin_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
    full_mask = torch.zeros(bsz, 1, seq_len, seq_len, dtype=torch.float32)
    if bsz > 1:
        full_mask[1] = -0.0

    seen_args: dict[int, dict[str, Any]] = {}
    hooks = []
    for phys in range(12, 16):
        def _rec(_m: nn.Module, _a: tuple[Any, ...], kw: dict[str, Any], p: int = phys) -> None:
            seen_args[p] = {
                "attention_mask": kw.get("attention_mask"),
                "position_ids": kw.get("position_ids"),
                "position_embeddings": kw.get("position_embeddings"),
                "cache_position": kw.get("cache_position"),
            }
        hooks.append(ctl._orig["layers"][phys].register_forward_pre_hook(_rec, with_kwargs=True))

    try:
        h = h0
        for vlayer in tm.layers:
            am = full_mask if vlayer.layer_type == "full_attention" else lin_mask
            h = vlayer(
                h,
                position_embeddings=pos_emb,
                attention_mask=am,
                position_ids=pos_ids,
                cache_position=cache_pos,
            )

        # Build `mult` distinct core hidden states `[h_exit_2, h_raw_2, ...]` each of shape [B, T, H]
        chunks_serial = [
            ctl.ctx.pass_exit_h[2].detach().clone().requires_grad_(True),
            ctl.ctx.pass_raw_h[2].detach().clone().requires_grad_(True),
        ]
        while len(chunks_serial) < mult:
            chunks_serial.append((ctl.ctx.pass_exit_h[1].detach() * 0.7).clone().requires_grad_(True))
        chunks_batched = [c.detach().clone().requires_grad_(True) for c in chunks_serial]

        seen_args.clear()
        h_batched = ctl.forward_coda_from_core(torch.cat(chunks_batched, dim=0))
        assert tuple(h_batched.shape) == (mult * bsz, seq_len, model.config.hidden_size)

        # Verify repeated tensor shapes & tiling order ([s0, s1, s0, s1], NOT interleaved!) + 1D cache_position intact
        for phys in range(12, 16):
            rec = seen_args[phys]
            assert tuple(rec["cache_position"].shape) == (seq_len,)
            assert torch.equal(rec["position_ids"], pos_ids.repeat(mult, 1))
            cos_got, sin_got = rec["position_embeddings"]
            assert torch.equal(cos_got, pos_emb[0].repeat(mult, 1, 1))
            assert torch.equal(sin_got, pos_emb[1].repeat(mult, 1, 1))
            if TOY_TYPES[phys] == "full_attention":
                assert torch.equal(rec["attention_mask"], full_mask.repeat(mult, 1, 1, 1))
            else:
                assert torch.equal(rec["attention_mask"], lin_mask.repeat(mult, 1))

        # Serial reference
        serial_outs = [ctl.forward_coda_from_core(c) for c in chunks_serial]
        h_serial_cat = torch.cat(serial_outs, dim=0)
        torch.testing.assert_close(h_batched, h_serial_cat, rtol=1e-5, atol=1e-5)

        # Backward parity wrt every input chunk
        w_loss = torch.randn_like(h_batched)
        (h_batched * w_loss).sum().backward()
        (h_serial_cat * w_loss).sum().backward()
        for idx_c, (cb, cs) in enumerate(zip(chunks_batched, chunks_serial)):
            assert cb.grad is not None and cs.grad is not None
            torch.testing.assert_close(cb.grad, cs.grad, rtol=1e-5, atol=1e-5, msg=f"chunk {idx_c} grad mismatch")

        # Also verify 3D M-RoPE position_ids [3, B, T] repeats along dim-1 cleanly
        mrope_pos = torch.arange(3 * bsz * seq_len).reshape(3, bsz, seq_len)
        rep = loop_mod._repeat_coda_arg(mrope_pos, bsz, mult, key="position_ids")
        assert tuple(rep.shape) == (3, mult * bsz, seq_len)
        assert torch.equal(rep, mrope_pos.repeat(1, mult, 1))
    finally:
        for hk in hooks:
            hk.remove()
        ctl.release_graph(clear_routing=True)


# ==============================================================================
# 3. Stage U1 Config Validation (`configs/stages/s2_v4_opt_ab_loop_unlock.yaml`)
# ==============================================================================


def test_stage_u1_yaml_wave1_tuning_fields_and_token_budget() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s2_v4_opt_ab_loop_unlock.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE)
    assert "96 GB GDDR7 ECC" in raw
    assert "opus46" not in raw.lower()

    cfg = load_config(str(cfg_path))
    assert cfg.gdn2.fla_segment_len == 0
    assert cfg.gdn2.checkpoint_segments is False
    assert cfg.loop.checkpoint_every == 2
    assert cfg.loop.checkpoint_coda is False
    assert cfg.train.micro_batch == 2
    assert cfg.train.grad_accum == 4
    assert cfg.train.prefetch_batches == 16
    assert cfg.data.seq_len == 16384
    assert cfg.train.micro_batch * cfg.train.grad_accum * cfg.data.seq_len == 131_072

    gdn2_cfg = GDN2Config.from_dict(dict(cfg.gdn2))
    gdn2_cfg.validate()
    assert gdn2_cfg.fla_segment_len == 0
    assert gdn2_cfg.checkpoint_segments is False

    loop_spec = LoopSpec.from_dict(dict(cfg.loop))
    assert loop_spec.validate(QWEN_TYPES) == []
    assert loop_spec.checkpoint_every == 2
    assert loop_spec.checkpoint_coda is False
