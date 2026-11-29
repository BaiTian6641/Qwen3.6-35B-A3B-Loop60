"""Wave 1.1 + Wave 1.5 optimization & parity tests:
  (a) Apple CCE fast path in `token_logprobs` & in-place `_ChunkedTokenLogprob` fallback
      (values, grads, `temperature != 1.0`, `softcap`, `ignore_index=-100`, arbitrary shapes);
  (b) Stage U1 per-row `ce_d1` surprisal normalization (`micro_batch=2, grad_accum=4` ==
      `micro_batch=1, grad_accum=8` to `< 1e-5`), fused `ce_d2 + direct_h2` single
      `token_logprobs` call, and deferred GPU->CPU scalar syncs + non-finite detection;
  (c) `_AsyncBatchPrefetcher` fast snapshot determinism (zero `deepcopy` per row, exact
      checkpoint resume parity, default queue depth 16, pre-stacked `mb > 1`, startup
      before `quick_eval()` with cleanup on error) and shared `Decontaminator` built once;
  (d) `adapt_nemotron` `reasoning="off"` fast-reject before message parsing, holdout split
      drop accounting without 50x eval distortion, and `eval_text_provider` ARC/KernelBench
      boilerplate stripping.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import qloop.data.formats as fmt_mod
import qloop.data.mixture as mix_mod
import qloop.train.loss as loss_mod
import qloop.train.trainer as trainer_mod
from qloop.config import Cfg
from qloop.data import Decontaminator, DropCounter, ToyTokenizer, build_train_stream
from qloop.data.formats import RowDrop, arc_task_prompt, normalize_row
from qloop.data.mixture import eval_text_provider, make_source_factory
from qloop.data.registry import get_spec
from qloop.train.loss import (
    _can_use_cce_token_logprobs,
    _token_logprobs_cce,
    lm_loss,
    token_logprobs,
)
from qloop.train.trainer import LMTrainer, _AsyncBatchPrefetcher, _StepScalarAccumulator

# ============================================================================
# (a) token_logprobs: Apple CCE fast path & in-place fallback parity
# ============================================================================


@pytest.mark.parametrize("temperature,softcap", [(1.0, None), (0.7, None), (1.3, 2.5), (0.7, 2.5)])
def test_token_logprobs_inplace_fallback_exact_parity_and_ignore_index(
    temperature: float, softcap: float | None
) -> None:
    g = torch.Generator().manual_seed(101)
    b, t, h_dim, v = 2, 7, 8, 19
    hid = torch.randn(b, t, h_dim, generator=g, dtype=torch.float64)
    w = torch.randn(v, h_dim, generator=g, dtype=torch.float64) * 0.5
    y = torch.randint(0, v, (b, t), generator=g)
    y[0, 1] = -100
    y[0, 5] = -100
    y[1, 0] = -100
    coef = torch.randn(b, t, generator=g, dtype=torch.float64)

    h1 = hid.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    lp = token_logprobs(h1, w1, y, chunk_size=3, temperature=temperature, softcap=softcap, ignore_index=-100)
    assert lp.shape == y.shape
    (lp * coef).sum().backward()

    # Exact naive reference (ignored positions -> 0 with 0 grad)
    h2 = hid.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    logits = h2 @ w2.t()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    lsm = F.log_softmax(logits / temperature, dim=-1)
    valid = y != -100
    safe_y = torch.where(valid, y, torch.zeros_like(y))
    ref_raw = lsm.gather(-1, safe_y[..., None]).squeeze(-1)
    ref = torch.where(valid, ref_raw, torch.zeros_like(ref_raw))
    (ref * coef).sum().backward()

    torch.testing.assert_close(lp.detach(), ref.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-10, atol=1e-12)
    # Ignored positions have exact 0 logprob and exact 0 hidden gradient
    assert torch.equal(lp[~valid].detach(), torch.zeros_like(lp[~valid]))
    assert torch.equal(h1.grad[~valid], torch.zeros_like(h1.grad[~valid]))

    # Independent finite-difference gradcheck with mixed valid + ignore_index
    hs = hid[:1, :4].clone().requires_grad_(True)
    ws = w.clone().requires_grad_(True)
    ys = y[:1, :4].clone()
    assert torch.autograd.gradcheck(
        lambda a, b_w: token_logprobs(
            a, b_w, ys, chunk_size=2, temperature=temperature, softcap=softcap, ignore_index=-100
        ),
        (hs, ws),
    )


def test_token_logprobs_arbitrary_shapes_empty_and_all_ignored() -> None:
    g = torch.Generator().manual_seed(202)
    w = torch.randn(17, 6, generator=g, dtype=torch.float32)

    # 3D [2, 3, 4, 6] arbitrary leading dims
    h4 = torch.randn(2, 3, 4, 6, generator=g, dtype=torch.float32, requires_grad=True)
    y4 = torch.randint(0, 17, (2, 3, 4), generator=g)
    lp4 = token_logprobs(h4, w, y4, chunk_size=5, temperature=0.8)
    assert lp4.shape == (2, 3, 4)
    ref4 = F.log_softmax((h4.detach() @ w.t()) / 0.8, dim=-1).gather(-1, y4[..., None]).squeeze(-1)
    torch.testing.assert_close(lp4.detach(), ref4, rtol=1e-5, atol=1e-5)

    # All ignored -> zero logprobs & zero grads, no NaN
    h_ign = torch.randn(2, 5, 6, generator=g, dtype=torch.float32, requires_grad=True)
    w_ign = w.clone().requires_grad_(True)
    y_ign = torch.full((2, 5), -100, dtype=torch.long)
    lp_ign = token_logprobs(h_ign, w_ign, y_ign, chunk_size=3, temperature=0.7)
    lp_ign.sum().backward()
    assert torch.equal(lp_ign.detach(), torch.zeros(2, 5))
    assert h_ign.grad is not None and float(h_ign.grad.abs().max()) == 0.0
    assert w_ign.grad is not None and float(w_ign.grad.abs().max()) == 0.0

    # Empty [0, 6] tensor -> empty [0] output without error
    h_empty = torch.empty(0, 6, dtype=torch.float32, requires_grad=True)
    y_empty = torch.empty(0, dtype=torch.long)
    lp_empty = token_logprobs(h_empty, w, y_empty)
    assert lp_empty.shape == (0,)


def test_token_logprobs_cce_fast_path_dispatch_guards_and_grad_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_linear_cross_entropy(
        e: torch.Tensor,
        c: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> torch.Tensor:
        calls.append(
            {
                "e_shape": tuple(e.shape),
                "e_dtype": e.dtype,
                "c_shape": tuple(c.shape),
                "c_dtype": c.dtype,
                "targets_shape": tuple(targets.shape),
                "ignore_index": ignore_index,
                "reduction": reduction,
            }
        )
        logits = F.linear(e, c).float()
        return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)

    fake_mod = types.SimpleNamespace(linear_cross_entropy=_fake_linear_cross_entropy)
    monkeypatch.setitem(sys.modules, "cut_cross_entropy", fake_mod)

    # Guard checks on CPU tensors: must NOT dispatch to CCE on CPU, fp32, softcap, or empty
    h_cpu_bf16 = torch.randn(4, 8, dtype=torch.bfloat16)
    w_cpu_bf16 = torch.randn(16, 8, dtype=torch.bfloat16)
    assert _can_use_cce_token_logprobs(h_cpu_bf16, w_cpu_bf16, softcap=None) is False
    assert _can_use_cce_token_logprobs(torch.empty(0, 8, dtype=torch.bfloat16), w_cpu_bf16, softcap=None) is False
    assert _can_use_cce_token_logprobs(torch.randn(4, 8, dtype=torch.float32), w_cpu_bf16, softcap=None) is False
    assert _can_use_cce_token_logprobs(h_cpu_bf16, w_cpu_bf16, softcap=30.0) is False

    # Verify `_token_logprobs_cce` + `token_logprobs` dispatch exact parity for temp=1.0 and temp=0.75 + ignore_index
    g = torch.Generator().manual_seed(303)
    hid = torch.randn(2, 5, 8, generator=g, dtype=torch.float32)
    w = torch.randn(23, 8, generator=g, dtype=torch.float32) * 0.4
    y = torch.randint(0, 23, (2, 5), generator=g)
    y[0, 2] = -100
    y[1, 4] = -100
    coef = torch.randn(2, 5, generator=g, dtype=torch.float32)

    # Direct `_token_logprobs_cce` parity (fp32 inputs via fake CCE -> exact to 1e-5!)
    for temp in (1.0, 0.75):
        calls.clear()
        h_cce = hid.reshape(-1, 8).clone().requires_grad_(True)
        w_cce = w.clone().requires_grad_(True)
        lp_cce = _token_logprobs_cce(h_cce, w_cce, y.reshape(-1), temperature=temp, ignore_index=-100).view_as(y)
        (lp_cce * coef).sum().backward()
        assert len(calls) == 1
        assert calls[0]["reduction"] == "none"
        assert calls[0]["ignore_index"] == -100

        h_ref = hid.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        lp_ref = token_logprobs(h_ref, w_ref, y, chunk_size=4, temperature=temp, softcap=None, ignore_index=-100)
        (lp_ref * coef).sum().backward()

        torch.testing.assert_close(lp_cce.detach(), lp_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h_cce.grad.view_as(hid), h_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w_cce.grad, w_ref.grad, rtol=1e-5, atol=1e-5)

    # End-to-end routing via `token_logprobs`: dispatches to CCE when guard returns True, falls back on softcap!
    monkeypatch.setattr(loss_mod, "_can_use_cce_token_logprobs", lambda _h, _w, sc: sc is None)
    calls.clear()
    h_bf16 = hid.to(torch.bfloat16).clone().requires_grad_(True)
    w_bf16 = w.to(torch.bfloat16).clone().requires_grad_(True)
    lp_routed = token_logprobs(h_bf16, w_bf16, y, temperature=0.8, softcap=None, ignore_index=-100)
    assert len(calls) == 1 and lp_routed.shape == y.shape and lp_routed.dtype == torch.float32
    (lp_routed * coef).sum().backward()
    assert h_bf16.grad is not None and w_bf16.grad is not None
    assert torch.equal(h_bf16.grad[y == -100], torch.zeros_like(h_bf16.grad[y == -100]))

    # With softcap != None, guard returns False -> falls back to chunked path (0 new CCE calls)
    calls.clear()
    lp_sc = token_logprobs(hid.to(torch.bfloat16), w.to(torch.bfloat16), y, temperature=0.8, softcap=2.5)
    assert len(calls) == 0 and lp_sc.shape == y.shape


# ============================================================================
# (b) Per-row ce_d1 surprisal parity & fused ce_d2 + direct_h2_coda parity
# ============================================================================


def _stage_u1_toy_cfg(*, micro_batch: int = 1, grad_accum: int = 1, direct_w: float = 0.25) -> dict[str, Any]:
    return {
        "seed": 11,
        "stage": "u1_perf_test",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 11}},
        "loop": {
            "enabled": True,
            "prelude_end": 4,
            "core_end": 12,
            "num_passes": 2,
            "target_virtual_layers": 24,
            "kv_share": True,
            "bridge_init": [0.05, 0.25, 0.70],
            "bridge_rank": 8,
            "bridge_mode": "subspace",
            "bridge_up_std": 0.05,
            "bridge_drop_raw_h_prev": True,
            "bridge_rms_preserve": True,
            "gate_mode": "softplus_floor",
            "gate_floor_start": 0.05,
            "gate_floor_end": 0.02,
            "gate_floor_anneal_frac": 0.50,
            "gate_init": -2.0,
            "capture_pass_hiddens": True,
            "attn_adapter_rank": 4,
            "step_embedding": True,
            "per_pass_router": True,
            "router_adapter_rank": 4,
            "mor": False,
            "checkpoint": False,
            "train_pass_probs": [0.0, 1.0],
        },
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": {"enabled": False},
        "train": {
            "steps": 2,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "log_every": 1,
            "ckpt_every": 99,
            "eval_every": 0,
            "keep_last": 1,
            "train_loop_adapters": True,
            "train_hssd": False,
            "train_gdn2": False,
            "train_lsa": False,
            "trainable": [],
            "allowed_groups": ["loop_adapters"],
            "direct_h2_coda_weight": direct_w,
            "surprisal_weight_from_d1": True,
            "surprisal_clamp": [0.25, 4.0],
            "aux_weights": {"loop_aux": 0.0},
            "optim": {
                "lr": 1e-3,
                "weight_decay": 0.01,
                "warmup_steps": 1,
                "fused": False,
                "max_grad_norm": 1.0,
                "impl": "builtin",
            },
        },
        "data": {"seq_len": 24, "sources": [{"name": "toy_text", "weight": 1.0}]},
        "eval_quick": {"n_batches": 0},
        "_meta_": {"config_path": "inline"},
    }


def test_per_row_surprisal_weights_unequal_masks_and_mb2_accum4_matches_mb1_accum8(tmp_path: Path) -> None:
    # 1. Direct unit check of `_per_row_surprisal_weights` with unequal valid token counts and 10x CE scale gap!
    valid = torch.tensor(
        [
            [True, True, False, True, False, True],
            [True, False, True, True, True, True],
        ]
    )
    ce_row0 = torch.tensor([0.2, 0.4, 1.0, 2.4])  # mean = 1.0
    ce_row1 = torch.tensor([5.0, 10.0, 15.0, 20.0, 50.0])  # mean = 20.0 (20x larger!)
    ce_cat = torch.cat([ce_row0, ce_row1])
    idx = valid.reshape(-1).nonzero(as_tuple=True)[0]
    w_batched, _ = LMTrainer._per_row_surprisal_weights(ce_cat, valid, idx, (0.25, 4.0))
    w_r0, _ = LMTrainer._per_row_surprisal_weights(
        ce_row0, valid[:1], valid[:1].reshape(-1).nonzero(as_tuple=True)[0], (0.25, 4.0)
    )
    w_r1, _ = LMTrainer._per_row_surprisal_weights(
        ce_row1, valid[1:], valid[1:].reshape(-1).nonzero(as_tuple=True)[0], (0.25, 4.0)
    )
    torch.testing.assert_close(w_batched, torch.cat([w_r0, w_r1]), rtol=1e-6, atol=1e-6)
    # Confirm flattened microbatch mean would have disagreed massively (> 3x)
    w_flat_bad = (ce_cat / ce_cat.mean().clamp_min(1e-6)).clamp(0.25, 4.0)
    assert float((w_batched - w_flat_bad).abs().max()) > 1.5

    # 2. Full Stage U1 microstep accumulation parity: `micro_batch=2, grad_accum=4` == `micro_batch=1, grad_accum=8`!
    tr1 = LMTrainer(Cfg(_stage_u1_toy_cfg(micro_batch=1, grad_accum=8, direct_w=0.25)), str(tmp_path / "mb1"))
    tr2 = LMTrainer(Cfg(_stage_u1_toy_cfg(micro_batch=2, grad_accum=4, direct_w=0.25)), str(tmp_path / "mb2"))

    # Construct 8 samples with dramatically different per-row surprisal scales (easy vs hard targets)
    g = torch.Generator().manual_seed(77)
    vocab = tr1.stack.lm_head_weight.shape[0]
    all_ids = torch.randint(0, vocab, (8, 20), generator=g)
    all_labels = all_ids.clone()
    with torch.no_grad():
        tr1.stack.loop.set_active_passes(1)
        h_d1 = tr1.stack.hidden(all_ids)
        logits_d1 = h_d1 @ tr1.stack.lm_head_weight.t()
        easy_y = logits_d1[:, :-1].argmax(dim=-1)
        hard_y = logits_d1[:, :-1].argmin(dim=-1)
    # Make even rows super easy (low CE) and odd rows super hard (high CE) so cross-row mean would diverge strongly!
    for r in range(8):
        if r % 2 == 0:
            all_labels[r, 1:] = easy_y[r]
        else:
            all_labels[r, 1:] = hard_y[r]
        # Mask the same number of prompt tokens on every row (4 masked, 15 valid)
        all_labels[r, :5] = -100

    for tr in (tr1, tr2):
        tr.stack.model.train()
        tr.stack.loop.set_active_passes(2)
        tr.opt.zero_grad(set_to_none=True)

    # Run mb=1, grad_accum=8
    losses1: dict[str, float] = {}
    metrics1: dict[str, float] = {}
    acc1 = _StepScalarAccumulator()
    for k in range(8):
        b = {"input_ids": all_ids[k : k + 1], "labels": all_labels[k : k + 1]}
        tr1._run_lm_microstep(
            b,
            accum=8,
            aux_w={"loop_aux": 0.0},
            impl="chunked",
            depth=2,
            direct_h2_coda_w=0.25,
            surprisal_on=True,
            surprisal_clamp=(0.25, 4.0),
            losses=losses1,
            step_metrics=metrics1,
            scalar_acc=acc1,
        )
    ntok1 = acc1.flush_into(losses1, metrics1)

    # Run mb=2, grad_accum=4
    losses2: dict[str, float] = {}
    metrics2: dict[str, float] = {}
    acc2 = _StepScalarAccumulator()
    for k in range(4):
        b = {"input_ids": all_ids[2 * k : 2 * k + 2], "labels": all_labels[2 * k : 2 * k + 2]}
        tr2._run_lm_microstep(
            b,
            accum=4,
            aux_w={"loop_aux": 0.0},
            impl="chunked",
            depth=2,
            direct_h2_coda_w=0.25,
            surprisal_on=True,
            surprisal_clamp=(0.25, 4.0),
            losses=losses2,
            step_metrics=metrics2,
            scalar_acc=acc2,
        )
    ntok2 = acc2.flush_into(losses2, metrics2)

    assert ntok1 == ntok2 == 8 * 15
    assert abs(losses1["lm"] - losses2["lm"]) < 1e-5
    assert abs(losses1["direct_h2_coda"] - losses2["direct_h2_coda"]) < 1e-5
    assert abs(metrics1["train/surprisal_w_max"] - metrics2["train/surprisal_w_max"]) < 1e-5
    assert abs(metrics1["train/surprisal_ce_d1"] - metrics2["train/surprisal_ce_d1"]) < 1e-5

    checked_grads = 0
    for name, p1 in tr1.stack.named_trainable.items():
        p2 = tr2.stack.named_trainable[name]
        assert (p1.grad is None) == (p2.grad is None), name
        if p1.grad is not None and p2.grad is not None:
            checked_grads += 1
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-5, atol=1e-5)
    assert checked_grads > 0


def test_fused_ce_d2_direct_h2_single_call_and_exact_parity_plus_nonfinite_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr_fused = LMTrainer(Cfg(_stage_u1_toy_cfg(micro_batch=2, grad_accum=1, direct_w=0.3)), str(tmp_path / "fused"))
    tr_ref = LMTrainer(Cfg(_stage_u1_toy_cfg(micro_batch=2, grad_accum=1, direct_w=0.3)), str(tmp_path / "ref"))

    g = torch.Generator().manual_seed(91)
    vocab = tr_fused.stack.lm_head_weight.shape[0]
    ids = torch.randint(0, vocab, (2, 18), generator=g)
    labels = ids.clone()
    labels[0, :4] = -100
    labels[1, :6] = -100
    batch = {"input_ids": ids, "labels": labels}
    n_valid = int((labels[:, 1:] != -100).sum())

    # Spy on `token_logprobs` and `lm_loss` inside `trainer.py`
    lp_calls: list[tuple[int, bool]] = []
    lm_calls: list[int] = []
    orig_lp = trainer_mod.token_logprobs
    orig_lm = trainer_mod.lm_loss

    def _spy_lp(h, w, y, *args, **kwargs):
        lp_calls.append((int(h.shape[0]), torch.is_grad_enabled()))
        return orig_lp(h, w, y, *args, **kwargs)

    def _spy_lm(*args, **kwargs):
        lm_calls.append(1)
        return orig_lm(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "token_logprobs", _spy_lp)
    monkeypatch.setattr(trainer_mod, "lm_loss", _spy_lm)

    tr_fused.stack.model.train()
    tr_fused.stack.loop.set_active_passes(2)
    tr_fused.opt.zero_grad(set_to_none=True)
    losses_f: dict[str, float] = {}
    metrics_f: dict[str, float] = {}
    ntok_f = tr_fused._run_lm_microstep(
        batch,
        accum=1,
        aux_w={"loop_aux": 0.0},
        impl="chunked",
        depth=2,
        direct_h2_coda_w=0.3,
        surprisal_on=True,
        surprisal_clamp=(0.25, 4.0),
        losses=losses_f,
        step_metrics=metrics_f,
    )
    assert ntok_f == n_valid
    # Exactly 0 lm_loss calls and 2 token_logprobs calls: d1 (no_grad, N) + fused [d2, dir] (grad, 2*N)!
    assert lm_calls == []
    assert lp_calls == [(n_valid, False), (2 * n_valid, True)]

    # Explicit unfused reference using separate `_surprisal_weighted_ce` + `lm_loss(h_direct)`
    monkeypatch.setattr(trainer_mod, "token_logprobs", orig_lp)
    monkeypatch.setattr(trainer_mod, "lm_loss", orig_lm)
    st_r = tr_ref.stack
    st_r.model.train()
    st_r.loop.set_active_passes(2)
    tr_ref.opt.zero_grad(set_to_none=True)
    h_r = st_r.hidden(batch["input_ids"])
    _ = st_r.aux_losses()
    loss_d2_r, _, w_max_r, ce_d1_r = tr_ref._surprisal_weighted_ce(h_r, batch, clamp=(0.25, 4.0), chunk_size=4096)
    h_dir_r = st_r.loop.forward_coda_from_core(st_r.loop.ctx.pass_raw_h[2])
    loss_dir_r, _ = lm_loss(h_dir_r, st_r.lm_head_weight, batch["labels"], impl="chunked")
    (loss_d2_r + 0.3 * loss_dir_r).backward()
    st_r.loop.release_graph()

    assert losses_f["lm"] == pytest.approx(float(loss_d2_r.detach()), rel=1e-6, abs=1e-6)
    assert losses_f["direct_h2_coda"] == pytest.approx(float(loss_dir_r.detach()), rel=1e-6, abs=1e-6)
    assert metrics_f["train/surprisal_w_max"] == pytest.approx(w_max_r, rel=1e-6, abs=1e-6)
    assert metrics_f["train/surprisal_ce_d1"] == pytest.approx(ce_d1_r, rel=1e-6, abs=1e-6)
    for name, pf in tr_fused.stack.named_trainable.items():
        pr = tr_ref.stack.named_trainable[name]
        if pf.grad is not None or pr.grad is not None:
            torch.testing.assert_close(pf.grad, pr.grad, rtol=1e-6, atol=1e-6)

    # Non-finite loss check with deferred accumulator still detects NaN cleanly
    acc_nan = _StepScalarAccumulator()
    acc_nan.add_loss("lm", torch.tensor(1.5), 0.5)
    acc_nan.add_loss("lm", torch.tensor(float("nan")), 0.5)
    out_l: dict[str, float] = {}
    out_m: dict[str, float] = {}
    acc_nan.flush_into(out_l, out_m)
    assert not torch.isfinite(torch.tensor(out_l["lm"]))


# ============================================================================
# (c) Prefetcher fast snapshot determinism, startup before quick_eval & shared decontam
# ============================================================================


def test_prefetcher_fast_snapshot_zero_deepcopy_exact_resume_and_early_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = ToyTokenizer()
    dcfg = {
        "seq_len": 64,
        "respect_doc_boundaries": True,
        "dedupe": True,
        "log_every": 0,
        "sources": [
            {"name": "toy_cot", "weight": 0.6, "toy_rows": 200},
            {"name": "toy_text", "weight": 0.4, "toy_rows": 50},
        ],
    }
    stream_pf = build_train_stream(dcfg, tok, seed=29)
    stream_ref = build_train_stream(dcfg, tok, seed=29)

    # Spy on `copy.deepcopy` in trainer module during prefetching & consumption -> MUST BE ZERO!
    deepcopy_calls = 0
    orig_deepcopy = trainer_mod.copy.deepcopy

    def _spy_deepcopy(obj: Any, memo: Any = None) -> Any:
        nonlocal deepcopy_calls
        deepcopy_calls += 1
        return orig_deepcopy(obj, memo)

    monkeypatch.setattr(trainer_mod.copy, "deepcopy", _spy_deepcopy)

    pf = _AsyncBatchPrefetcher(stream_pf, maxsize=16, pin_memory=False, batch_size=2, pass_pos=True)
    try:
        got_rows: list[dict[str, torch.Tensor]] = []
        # Consume 4 pre-stacked microbatches of size 2 (= 8 items) + 1 individual item (= 9 items)
        for _ in range(4):
            batch, is_prestacked = pf.next_batch(2)
            assert is_prestacked is True
            assert batch["input_ids"].shape == (2, 64)
            assert batch["labels"].shape == (2, 64)
            assert batch["position_ids"].shape == (2, 64)
            for i in range(2):
                got_rows.append(
                    {
                        "input_ids": batch["input_ids"][i],
                        "labels": batch["labels"][i],
                        "position_ids": batch["position_ids"][i],
                    }
                )
        extra_item = pf.next_item()
        got_rows.append(
            {
                "input_ids": extra_item["input_ids"],
                "labels": extra_item["labels"],
                "position_ids": extra_item["position_ids"],
            }
        )
        # Zero copy.deepcopy calls during background worker snapshots & consumption!
        assert deepcopy_calls == 0

        ref_rows = [next(stream_ref) for _ in range(9)]
        for g_r, r_r in zip(got_rows, ref_rows):
            assert torch.equal(g_r["input_ids"], r_r["input_ids"])
            assert torch.equal(g_r["labels"], r_r["labels"])
            assert torch.equal(g_r["position_ids"], r_r["position_ids"])

        # Materialized state_dict MUST be bit-identical to reference stream at item 9!
        sd_pf = pf.state_dict()
        sd_ref = stream_ref.state_dict()
        assert json.loads(json.dumps(sd_pf)) == json.loads(json.dumps(sd_ref))
    finally:
        pf.close()

    # Resume a fresh TrainStream from `sd_pf` -> next 12 rows bit-exact!
    resumed = build_train_stream(dcfg, tok, seed=29)
    resumed.load_state_dict(json.loads(json.dumps(sd_pf)))
    for _ in range(12):
        r_exp = next(stream_ref)
        r_got = next(resumed)
        assert torch.equal(r_got["input_ids"], r_exp["input_ids"])
        assert torch.equal(r_got["labels"], r_exp["labels"])
        assert torch.equal(r_got["doc_ids"], r_exp["doc_ids"])

    # Verify default prefetch_batches == 16 and prefetcher starts BEFORE step-0 quick_eval()
    cfg = _stage_u1_toy_cfg(micro_batch=2, grad_accum=1, direct_w=0.0)
    cfg["train"]["steps"] = 1
    cfg["train"]["eval_every"] = 1
    cfg["eval_quick"] = {"n_batches": 1, "depths": [1]}
    tr = LMTrainer(Cfg(cfg), str(tmp_path / "early_pf"))

    seen_during_eval: list[tuple[bool, int]] = []
    orig_eval = tr.quick_eval

    def _spy_eval() -> dict[str, float]:
        pf_cur = tr._prefetcher
        seen_during_eval.append(
            (pf_cur is not None and pf_cur._thread.is_alive(), pf_cur._q.maxsize if pf_cur is not None else -1)
        )
        return orig_eval()

    monkeypatch.setattr(tr, "quick_eval", _spy_eval)
    tr.train()
    # First call is step-0 quick_eval: prefetcher MUST ALREADY BE ALIVE with maxsize=16!
    assert seen_during_eval[0] == (True, 16)
    assert tr._prefetcher is None

    # Verify prefetcher is cleanly stopped even if step-0 quick_eval() raises!
    tr_err = LMTrainer(Cfg(cfg), str(tmp_path / "early_pf_err"))
    captured_pf: list[_AsyncBatchPrefetcher] = []

    def _boom_eval() -> dict[str, float]:
        assert tr_err._prefetcher is not None and tr_err._prefetcher._thread.is_alive()
        captured_pf.append(tr_err._prefetcher)
        raise RuntimeError("eval boom")

    monkeypatch.setattr(tr_err, "quick_eval", _boom_eval)
    with pytest.raises(RuntimeError, match="eval boom"):
        tr_err.train()
    assert len(captured_pf) == 1
    assert captured_pf[0]._closed is True
    assert not captured_pf[0]._thread.is_alive()


def test_shared_decontaminator_built_once_across_train_eval_and_ood(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel_leak = "unique benchmark contamination sentinel phrase with more than eight distinct words here"
    build_calls: list[list[str]] = []
    orig_from_providers = Decontaminator.from_providers

    def _spy_from_providers(providers, *args, **kwargs):
        build_calls.append(sorted(providers.keys()))
        return orig_from_providers(providers, *args, **kwargs)

    monkeypatch.setattr(
        Decontaminator,
        "from_providers",
        classmethod(lambda _cls, *a, **kw: _spy_from_providers(*a, **kw)),
    )
    monkeypatch.setattr(
        mix_mod,
        "default_eval_providers",
        lambda groups, **_kw: {g: (lambda: [sentinel_leak]) for g in groups},
    )

    cfg = {
        "seed": 5,
        "stage": "shared_decontam_test",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 5}},
        "loop": {"enabled": False},
        "train": {"steps": 1, "trainable": [r"input_layernorm"], "optim": {"lr": 1e-3}},
        "data": {
            "seq_len": 64,
            "sources": [{"name": "toy_text", "weight": 1.0, "toy_rows": 40}],
            "decontaminate": {"enabled": True, "groups": ["mock_eval"], "ngram": 8},
        },
        "eval_quick": {
            "n_batches": 2,
            "depths": [1],
            "ood_sources": [{"name": "toy_cot", "weight": 1.0, "toy_rows": 40}],
        },
    }
    tr = LMTrainer(cfg, str(tmp_path / "shared_dc"))
    stream = tr._build_stream()
    eval_batches = tr._eval_set()
    ood_batches = tr._ood_eval_set()

    # Decontaminator index MUST be built EXACTLY ONCE across train + eval + ood!
    assert build_calls == [["mock_eval"]]
    assert stream.decontam is not None
    assert stream.decontam.is_contaminated(sentinel_leak) == (True, "mock_eval")
    assert len(eval_batches) == 2 and len(ood_batches) == 2


# ============================================================================
# (d) Nemotron reasoning="off" fast-reject, holdout drop accounting & boilerplate strip
# ============================================================================


def test_nemotron_reasoning_off_fast_reject_before_message_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_spec("nemotron_post")
    assert spec.require_reasoning is True

    norm_calls = 0
    orig_norm_msg = fmt_mod._norm_message

    def _spy_norm_msg(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm_msg(*args, **kwargs)

    monkeypatch.setattr(fmt_mod, "_norm_message", _spy_norm_msg)

    # Even with an unparsed/invalid `input`, reasoning="off" must fast-reject BEFORE parsing messages!
    for flag in ("off", "OFF", " off "):
        bad_row = {"input": "NOT_A_LIST_SHOULD_NEVER_BE_PARSED", "reasoning": flag}
        with pytest.raises(RowDrop) as exc_info:
            normalize_row(bad_row, spec, idx=42)
        assert exc_info.value.reason == "reasoning_empty"
    assert norm_calls == 0

    # When `require_reasoning=False`, reasoning="off" is NOT dropped and parses normally
    spec_no_req = spec.with_overrides(require_reasoning=False)
    valid_off = {
        "input": [{"role": "user", "content": "Hello"}],
        "output": "Hi there",
        "reasoning": "off",
    }
    (ex_off,) = normalize_row(valid_off, spec_no_req, idx=7)
    assert norm_calls == 2
    assert ex_off.messages[-1]["content"] == "Hi there"

    # When reasoning="on", normal parsing proceeds
    valid_on = {
        "input": [{"role": "user", "content": "2+2?"}],
        "output": "<think>\nAdd 2 and 2.\n</think>\n\n4",
        "reasoning": "on",
    }
    (ex_on,) = normalize_row(valid_on, spec, idx=8)
    assert ex_on.messages[-1]["reasoning"] == "Add 2 and 2."


def test_holdout_drop_accounting_prevents_50x_eval_distortion_and_preserves_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_spec("nemotron_post")
    rows: list[dict[str, Any]] = []
    for i in range(600):
        if i % 2 == 0:
            # 50% fast-rejected via adapt_nemotron RowDrop("reasoning_empty")
            rows.append(
                {
                    "id": f"nem-{i}",
                    "input": [{"role": "user", "content": f"Question number {i} payload"}],
                    "output": f"Direct answer {i}",
                    "reasoning": "off",
                }
            )
        elif i % 10 == 1:
            # 10% fail validate_example("reasoning_empty") after parsing
            rows.append(
                {
                    "id": f"nem-{i}",
                    "input": [{"role": "user", "content": f"Question number {i} payload"}],
                    "output": f"No think block answer {i}",
                    "reasoning": "on",
                }
            )
        else:
            # 40% valid
            rows.append(
                {
                    "id": f"nem-{i}",
                    "input": [{"role": "user", "content": f"Question number {i} payload"}],
                    "output": f"<think>\nStep for {i}.\n</think>\n\nFinal {i}",
                    "reasoning": "on",
                }
            )

    monkeypatch.setattr(mix_mod, "raw_rows", lambda *_a, **_kw: iter(rows))

    d_all, d_train, d_eval = DropCounter(), DropCounter(), DropCounter()
    ex_all = list(make_source_factory(spec, 0, d_all, split_role="all")(0))
    ex_train = list(
        make_source_factory(spec, 0, d_train, split_role="train", holdout_mod=50, holdout_eval_buckets=1)(0)
    )
    ex_eval = list(
        make_source_factory(spec, 0, d_eval, split_role="eval", holdout_mod=50, holdout_eval_buckets=1)(0)
    )

    # Exact disjoint partition of valid rows
    ids_all = {e.row_index for e in ex_all}
    ids_train = {e.row_index for e in ex_train}
    ids_eval = {e.row_index for e in ex_eval}
    assert ids_train & ids_eval == set()
    assert ids_train | ids_eval == ids_all
    assert len(ids_eval) > 0 and len(ids_train) > 0

    # Drop accounting: train + eval drops sum EXACTLY to all drops (zero 50x distortion in eval!)
    s_all = d_all.summary()[spec.name]
    s_train = d_train.summary()[spec.name]
    s_eval = d_eval.summary()[spec.name]
    assert s_train["kept"] + s_eval["kept"] == s_all["kept"] == 240
    assert s_train["reasoning_empty"] + s_eval["reasoning_empty"] == s_all["reasoning_empty"] == 360
    # Eval drop-to-kept ratio is realistic (not 50x inflated like 360:5!)
    assert s_eval["reasoning_empty"] < 5 * max(1, s_eval["kept"])

    # 2% format errors under 2% eval holdout MUST NOT falsely trip DropCounter._check_budget!
    fmt_rows: list[dict[str, Any]] = []
    for i in range(1000):
        if i % 50 == 0:  # 2% malformed
            fmt_rows.append({"id": f"bad-{i}", "input": "broken", "output": "x", "reasoning": "on"})
        else:
            fmt_rows.append(
                {
                    "id": f"ok-{i}",
                    "input": [{"role": "user", "content": f"Prompt {i} unique text"}],
                    "output": f"<think>\nTrace {i}.\n</think>\n\nAns {i}",
                    "reasoning": "on",
                }
            )
    monkeypatch.setattr(mix_mod, "raw_rows", lambda *_a, **_kw: iter(fmt_rows))
    d_fmt_eval = DropCounter(min_rows_for_budget=10, max_format_error_frac=0.5)
    eval_kept = list(
        make_source_factory(spec, 0, d_fmt_eval, split_role="eval", holdout_mod=50, holdout_eval_buckets=1)(0)
    )
    assert len(eval_kept) > 0


def test_eval_text_provider_strips_arc_and_kernelbench_boilerplate(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. ARC-AGI-2: static 23-word instruction header stripped, actual evaluation grids protected!
    eval_task = {
        "task_id": "eval_001",
        "train": [
            {
                "input": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 0]],
                "output": [[0, 9, 8, 7, 6], [5, 4, 3, 2, 1]],
            },
            {
                "input": [[2, 4, 6, 8, 1], [3, 5, 7, 9, 2]],
                "output": [[2, 9, 7, 5, 3], [1, 8, 6, 4, 2]],
            },
        ],
        "test": [{"input": [[1, 3, 5, 7, 9], [2, 4, 6, 8, 0]]}],
    }
    monkeypatch.setattr(mix_mod, "arc_task_rows", lambda *_a, **_kw: [eval_task])
    arc_texts = list(eval_text_provider(get_spec("arc_agi2_eval"))())
    assert len(arc_texts) == 1
    assert arc_texts[0].startswith("Example 1 input:")
    assert "Find the common transformation rule" not in arc_texts[0]

    dec_arc = Decontaminator(n=13)
    dec_arc.add_texts("arc_agi_2", arc_texts)
    legit_train_task = {
        "train": [
            {"input": [[1, 0, 1], [0, 1, 0]], "output": [[0, 1, 0], [1, 0, 1]]},
        ],
        "test": [{"input": [[1, 1, 0]]}],
    }
    legit_prompt = arc_task_prompt(legit_train_task, legit_train_task["test"][0]["input"])
    assert dec_arc.is_contaminated(legit_prompt) == (False, None)
    leaked_prompt = arc_task_prompt(eval_task, eval_task["test"][0]["input"])
    assert dec_arc.is_contaminated(leaked_prompt) == (True, "arc_agi_2")

    # 2. KernelBench: leading `#` and docstring license headers stripped, actual PyTorch model protected!
    kb_row = {
        "code": (
            "# Copyright 2024 PyTorch Contributors\n"
            "# Licensed under the Apache License, Version 2.0 (the 'License'); you may not use this file\n"
            "# except in compliance with the License. You may obtain a copy of the License at\n"
            "# http://www.apache.org/licenses/LICENSE-2.0\n"
            '"""SPDX-License-Identifier: Apache-2.0\n'
            'Permission is hereby granted under the Apache License Version 2.0 to redistribute this module."""\n'
            "import torch\n"
            "import torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def forward(self, alpha_tensor, beta_tensor, gamma_tensor):\n"
            "        fused_product = torch.matmul(alpha_tensor, beta_tensor.transpose(-1, -2))\n"
            "        return torch.nn.functional.gelu(fused_product + gamma_tensor)\n"
        )
    }
    monkeypatch.setattr(mix_mod, "raw_rows", lambda *_a, **_kw: iter([kb_row]))
    kb_texts = list(eval_text_provider(get_spec("kernelbench_eval"))())
    assert len(kb_texts) == 1
    assert kb_texts[0].startswith("import torch")
    assert "Apache License" not in kb_texts[0]

    dec_kb = Decontaminator(n=13)
    dec_kb.add_texts("kernelbench", kb_texts)
    sirsi_apache_code = (
        "# Licensed under the Apache License, Version 2.0 (the 'License'); you may not use this file "
        "except in compliance with the License. You may obtain a copy of the License at "
        "http://www.apache.org/licenses/LICENSE-2.0\n"
        "def solve_graph_shortest_path(adj, src): return {src: 0}\n"
    )
    assert dec_kb.is_contaminated(sirsi_apache_code) == (False, None)
    leaked_kb_code = (
        "class Model(nn.Module):\n"
        "    def forward(self, alpha_tensor, beta_tensor, gamma_tensor):\n"
        "        fused_product = torch.matmul(alpha_tensor, beta_tensor.transpose(-1, -2))\n"
        "        return torch.nn.functional.gelu(fused_product + gamma_tensor)\n"
    )
    assert dec_kb.is_contaminated(leaked_kb_code) == (True, "kernelbench")
