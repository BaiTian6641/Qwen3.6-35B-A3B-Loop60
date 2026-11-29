"""Unit and integration tests for Stage U1: Frozen-`d=1` Option A+B Loop-Gate Unlock."""
from __future__ import annotations

import gc
import json
import math
import re
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from qloop.config import Cfg, load_config
from qloop.model.gdn2 import GDN2Config
from qloop.model.hssd import HSSDConfig
from qloop.model.loop import LoopSpec, apply_loop, build_schedule
from qloop.model.lsa import LSAConfig
from qloop.model.toy import build_toy
from qloop.train.bptt import BPTTConfig, SegmentedKVBPTTRunner
from qloop.train.loss import token_logprobs
from qloop.train.optim import DEFAULT_OPTIM_CFG, build_param_groups
from qloop.train.trainer import LMTrainer

ROOT = Path(__file__).resolve().parent.parent
QWEN_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
TOY_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(16)]
TOY_SPEC = {"prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24}


def _ids(b: int = 2, t: int = 12, seed: int = 13, vocab: int = 97) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, t), generator=g)


def _toy_stage_u1_cfg(
    steps: int = 4,
    *,
    checkpoint: bool = False,
    direct_w: float = 0.25,
    direct_min_w: float = 0.0,
    surprisal: bool = True,
    gate_mode: str = "softplus_floor",
    gate_init: float = -3.0,
    gate_floor_start: float | None = 0.05,
    gate_floor_end: float | None = 0.02,
    bptt_enabled: bool = False,
    seq_len: int = 32,
) -> dict[str, Any]:
    loop_cfg: dict[str, Any] = {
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
        "bridge_anchor_max_start": 0.25,
        "bridge_anchor_max_end": 0.20,
        "bridge_anchor_anneal_frac": 0.60,
        "bridge_anchor_aux_weight": 0.10,
        "gate_mode": gate_mode,
        "gate_floor_start": gate_floor_start,
        "gate_floor_end": gate_floor_end,
        "gate_floor_anneal_frac": 0.50,
        "gate_init": gate_init,
        "capture_pass_hiddens": True,
        "attn_adapter_rank": 4,
        "step_embedding": True,
        "per_pass_router": True,
        "router_adapter_rank": 4,
        "mor": False,
        "checkpoint": checkpoint,
        "train_pass_probs": [0.0, 1.0],
    }
    return {
        "seed": 7,
        "stage": "s2_v4_opt_ab_loop_unlock_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": loop_cfg,
        "gdn2": {
            "enabled": True,
            "rank": 4,
            "chunk_size": 16,
            "segment_chunks": 2,
            "qed_enabled": False,
            "neg_eigval_max_boost": 0.0,
            "backend": "pytorch",
        },
        "hssd": {"enabled": False},
        "lsa": {
            "enabled": True,
            "mode": "sparse",
            "num_query_passes": 1,
            "index_dim": 8,
            "index_on": "nope",
            "rotary_dim": 4,
            "pool": 2,
            "block_size": 16,
            "avg_bucket_keys": 4,
            "max_bucket_keys": 8,
            "num_select": 2,
            "window": 16,
            "sinks": 2,
            "query_chunk": 16,
        },
        "bptt": {
            "enabled": bptt_enabled,
            "seg_len": max(8, seq_len // 2),
            "replay_k": 4,
            "offload_u_to_cpu": False,
        },
        "experts": {"enabled": False},
        "train": {
            "steps": steps,
            "micro_batch": 1,
            "grad_accum": 1,
            "log_every": 1,
            "ckpt_every": steps + 10,
            "eval_every": 0,
            "keep_last": 1,
            "sha256_frozen_experts": True,
            "train_loop_adapters": True,
            "train_hssd": False,
            "train_gdn2": False,
            "train_lsa": False,
            "trainable": [],
            "allowed_groups": ["loop_adapters"],
            "direct_h2_coda_weight": direct_w,
            "direct_h2_coda_min_weight": direct_min_w,
            "surprisal_weight_from_d1": surprisal,
            "surprisal_clamp": [0.25, 4.0],
            "aux_weights": {"loop_aux": 1.0, "lsa_kl": 0.0},
            "optim": {
                "lr": 2e-3,
                "weight_decay": 0.01,
                "warmup_steps": 1,
                "fused": False,
                "max_grad_norm": 1.0,
                "impl": "builtin",
            },
        },
        "data": {"seq_len": seq_len, "sources": [{"name": "toy_cot", "weight": 1.0}]},
        "eval_quick": {"n_batches": 1, "depths": [1, 2]},
        "_meta_": {"config_path": "inline"},
    }


# ==============================================================================
# 1. Gate Modes (`sigmoid` & `softplus_floor`), Dead-Zone Elimination, Annealing
# ==============================================================================


def test_loop_spec_gate_mode_and_floor_validation() -> None:
    with pytest.raises(ValueError, match="gate_mode"):
        LoopSpec(gate_mode="invalid_mode")
    with pytest.raises(ValueError, match="gate_mode"):
        LoopSpec.from_dict({**TOY_SPEC, "gate_mode": "relu"})
    with pytest.raises(ValueError, match="gate_floor_anneal_frac"):
        LoopSpec.from_dict({**TOY_SPEC, "gate_floor_anneal_frac": 0.0}).validate(TOY_TYPES)
    with pytest.raises(ValueError, match="gate_floor_start"):
        LoopSpec.from_dict({**TOY_SPEC, "gate_floor_start": -0.05}).validate(TOY_TYPES)
    with pytest.raises(ValueError, match="gate_floor_end"):
        LoopSpec.from_dict({**TOY_SPEC, "gate_floor_end": 1.5}).validate(TOY_TYPES)

    # Defaults are strictly backward-compatible
    default_spec = LoopSpec.from_dict(TOY_SPEC)
    assert default_spec.gate_mode == "raw"
    assert default_spec.gate_floor_start is None
    assert default_spec.gate_floor_end is None
    assert default_spec.gate_floor_anneal_frac == 0.5
    assert default_spec.capture_pass_hiddens is False


@pytest.mark.parametrize("gate_mode", ["sigmoid", "softplus_floor"])
def test_smooth_gate_modes_eliminate_hard_zero_deadzone_and_respect_bounds(gate_mode: str) -> None:
    ids = _ids()
    # Baseline contrast: raw + gate_clamp=[0, 1] creates a hard-0 dead-zone for negative pre-gates
    m_raw = build_toy()
    ctl_raw = apply_loop(m_raw, {**TOY_SPEC, "gate_mode": "raw", "gate_clamp": [0.0, 1.0]})
    with torch.no_grad():
        ctl_raw.adapters.gates.fill_(-2.5)
    m_raw.train()
    m_raw(ids, labels=ids).loss.backward()
    assert ctl_raw.adapters.gates.grad is not None
    assert float(ctl_raw.adapters.gates.grad.abs().max()) == 0.0, "raw clamp(0,1) should exhibit hard-0 dead-zone"

    # Smooth modes: strictly non-zero gradient for negative pre-gate values and bounded in [lo, hi]
    model = build_toy()
    spec = LoopSpec.from_dict({
        **TOY_SPEC,
        "gate_mode": gate_mode,
        "gate_clamp": [0.0, 0.8],
        "gate_floor_start": 0.10,
        "gate_floor_end": 0.02,
        "gate_floor_anneal_frac": 0.50,
        "gate_init": -4.0,
    })
    assert spec.validate(TOY_TYPES) == []
    ctl = apply_loop(model, spec)
    assert not hasattr(ctl.adapters.gates, "_qloop_project"), "smooth pre-gate logit must not be hard-projected"

    # Eval/init default uses gate_floor_end (0.02); set_step cosine-anneals 0.10 -> 0.02 over 50% of steps
    assert ctl._gate_floor == pytest.approx(0.02)
    ctl.set_step(0, 100)
    assert ctl._gate_floor == pytest.approx(0.10)
    ctl.set_step(25, 100)
    assert ctl._gate_floor == pytest.approx(0.06)
    ctl.set_step(50, 100)
    assert ctl._gate_floor == pytest.approx(0.02)
    ctl.set_step(100, 100)
    assert ctl._gate_floor == pytest.approx(0.02)

    # Check bounds across extreme pre-gate values [-40, +40] at step 0 (lo=0.10, hi=0.80)
    ctl.set_step(0, 100)
    with torch.no_grad():
        d = ctl.adapters.gates.shape[1]
        ctl.adapters.gates[0].copy_(torch.linspace(-40.0, 40.0, d))
    eff = ctl.effective_gate(2).detach()
    assert float(eff.min()) >= 0.10 - 1e-6
    assert float(eff.max()) <= 0.80 + 1e-6
    st = ctl.stats()
    assert st["loop/gate_floor"] == pytest.approx(0.10)
    assert st["loop/gate_abs_mean_p2"] == pytest.approx(float(eff.abs().mean()), rel=1e-6)
    assert st["loop/gate_min_p2"] == pytest.approx(float(eff.min()), rel=1e-6)
    assert st["loop/gate_max_p2"] == pytest.approx(float(eff.max()), rel=1e-6)

    # Negative pre-gate (-3.5): strictly non-zero gradient on every channel (no dead-zone!)
    with torch.no_grad():
        ctl.adapters.gates.fill_(-3.5)
    model.zero_grad(set_to_none=True)
    model.train()
    loss = model(ids, labels=ids).loss
    loss.backward()
    g = ctl.adapters.gates.grad
    assert g is not None and torch.isfinite(g).all()
    assert bool((g.abs() > 0.0).all()), f"{gate_mode} had zero-grad channel at gate=-3.5"

    # Floor annealing actually changes effective_gate and forward logits smoothly
    with torch.no_grad():
        ctl.adapters.gates.fill_(-8.0)
        ctl.set_step(0, 100)
        eff_start = float(ctl.effective_gate(2).mean())
        out_start = model(ids).logits.clone()
        ctl.set_step(50, 100)
        eff_end = float(ctl.effective_gate(2).mean())
        out_end = model(ids).logits.clone()
    assert eff_start == pytest.approx(0.10, abs=1e-3)
    assert eff_end == pytest.approx(0.02, abs=1e-3)
    assert eff_start > eff_end
    assert not torch.equal(out_start, out_end)


# ==============================================================================
# 2. capture_pass_hiddens, forward_coda_from_core & release_graph Memory Safety
# ==============================================================================


def test_capture_pass_hiddens_coda_parity_and_release_graph() -> None:
    model = build_toy()
    ctl = apply_loop(
        model,
        {
            **TOY_SPEC,
            "capture_pass_hiddens": True,
            "gate_mode": "softplus_floor",
            "gate_floor_start": 0.05,
            "gate_floor_end": 0.02,
            "gate_init": -2.0,
        },
    )
    ids = _ids()
    model.eval()
    with torch.no_grad():
        ctl.set_active_passes(1)
        h_d1_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state.clone()

        ctl.set_active_passes(2)
        h_d2_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state.clone()
        assert 1 in ctl.ctx.pass_exit_h and 2 in ctl.ctx.pass_raw_h and 2 in ctl.ctx.pass_exit_h
        assert set(ctl.ctx.coda_call_args.keys()) == set(range(12, 16))

        # Re-running coda from captured pass_exit_h[1] matches full d=1 output identically
        h_d1_from_coda = ctl.forward_coda_from_core(ctl.ctx.pass_exit_h[1])
        torch.testing.assert_close(h_d1_from_coda, h_d1_ref, rtol=1e-6, atol=1e-6)

        # Re-running coda from captured pass_exit_h[2] matches full d=2 output identically
        h_d2_from_coda = ctl.forward_coda_from_core(ctl.ctx.pass_exit_h[2])
        torch.testing.assert_close(h_d2_from_coda, h_d2_ref, rtol=1e-6, atol=1e-6)

        # pass_raw_h[2] differs from pass_exit_h[2] because alpha_2 < 1
        assert not torch.equal(ctl.ctx.pass_raw_h[2], ctl.ctx.pass_exit_h[2])

    # Standalone forward_coda_from_core works even after release_graph() clears coda_call_args
    raw_copy = ctl.ctx.pass_exit_h[1].detach().clone()
    raw_ref = weakref.ref(ctl.ctx.pass_raw_h[2])
    ctl.release_graph(clear_routing=True)
    assert not ctl.ctx.pass_raw_h
    assert not ctl.ctx.pass_exit_h
    assert not ctl.ctx.coda_call_args
    gc.collect()
    assert raw_ref() is None, "release_graph() must drop all live references to pass_raw_h"

    with torch.no_grad():
        h_standalone = ctl.forward_coda_from_core(raw_copy)
        torch.testing.assert_close(h_standalone, h_d1_ref, rtol=1e-6, atol=1e-6)


def test_forward_coda_from_core_preserves_hf_per_layer_type_attention_masks() -> None:
    """HF Qwen3_5MoeTextModel passes distinct attention_mask tensors to linear vs full coda layers."""
    model = build_toy()
    ctl = apply_loop(model, {**TOY_SPEC, "capture_pass_hiddens": True})
    seen_masks: dict[int, torch.Tensor | None] = {}
    hooks = []
    for phys in range(12, 16):
        def _pre(_mod: nn.Module, _args: tuple[Any, ...], kw: dict[str, Any], p: int = phys) -> None:
            seen_masks[p] = kw.get("attention_mask")
        hooks.append(ctl._orig["layers"][phys].register_forward_pre_hook(_pre, with_kwargs=True))

    lin_mask = torch.ones(2, 8, dtype=torch.bool)
    full_mask = torch.zeros(2, 1, 8, 8, dtype=torch.float32)
    ids = _ids(b=2, t=8, seed=71)
    try:
        # Simulate HF text_model forward passing per-layer-type attention_mask to VirtualLayers
        tm = model.model
        h = tm.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1])[None].expand(ids.shape[0], -1)
        pos_emb = tm.rotary_emb(h, pos_ids)
        for vlayer in tm.layers:
            am = full_mask if vlayer.layer_type == "full_attention" else lin_mask
            h = vlayer(h, position_embeddings=pos_emb, attention_mask=am, position_ids=pos_ids)
        seen_masks.clear()
        with torch.no_grad():
            _ = ctl.forward_coda_from_core(ctl.ctx.pass_exit_h[1])
        for phys in range(12, 16):
            expected = full_mask if TOY_TYPES[phys] == "full_attention" else lin_mask
            assert seen_masks[phys] is not None and torch.equal(seen_masks[phys], expected)
    finally:
        for h_reg in hooks:
            h_reg.remove()
        ctl.release_graph(clear_routing=True)


def test_forward_coda_from_core_slices_cached_4d_and_2d_attention_masks() -> None:
    """Uncached forward_coda_from_core must slice cached [B,1,T_q,T_past+T_q] / [B,T_past+T_q] masks to T_q."""
    model = build_toy()
    ctl = apply_loop(model, {**TOY_SPEC, "capture_pass_hiddens": True})
    seen_masks: dict[int, torch.Tensor | None] = {}
    hooks = []
    for phys in range(12, 16):
        def _pre(_mod: nn.Module, _args: tuple[Any, ...], kw: dict[str, Any], p: int = phys) -> None:
            seen_masks[p] = kw.get("attention_mask")
        hooks.append(ctl._orig["layers"][phys].register_forward_pre_hook(_pre, with_kwargs=True))

    bsz, t_past, t_q = 2, 12, 8
    lin_mask_cached = torch.arange(bsz * (t_past + t_q)).reshape(bsz, t_past + t_q)
    full_mask_cached = torch.arange(bsz * t_q * (t_past + t_q), dtype=torch.float32).reshape(
        bsz, 1, t_q, t_past + t_q
    )
    ids = _ids(b=bsz, t=t_q, seed=73)
    try:
        tm = model.model
        h = tm.embed_tokens(ids)
        pos_ids = torch.arange(t_past, t_past + t_q)[None].expand(bsz, -1)
        pos_emb = tm.rotary_emb(h, pos_ids)
        for vlayer in tm.layers:
            am = full_mask_cached if vlayer.layer_type == "full_attention" else lin_mask_cached
            h = vlayer(h, position_embeddings=pos_emb, attention_mask=am, position_ids=pos_ids)
        seen_masks.clear()
        with torch.no_grad():
            _ = ctl.forward_coda_from_core(ctl.ctx.pass_exit_h[1])
        for phys in range(12, 16):
            got = seen_masks[phys]
            assert got is not None
            if TOY_TYPES[phys] == "full_attention":
                assert tuple(got.shape) == (bsz, 1, t_q, t_q)
                assert torch.equal(got, full_mask_cached[..., -t_q:])
            else:
                assert tuple(got.shape) == (bsz, t_q)
                assert torch.equal(got, lin_mask_cached[..., -t_q:])
    finally:
        for h_reg in hooks:
            h_reg.remove()
        ctl.release_graph(clear_routing=True)


def test_forward_coda_from_core_clears_coda_hssd_pending_aux_no_leak(tmp_path: Path) -> None:
    """When HSSD is active on coda linear layers, forward_coda_from_core must not leak _pending_aux tensors."""
    cfg = _toy_stage_u1_cfg(steps=1, checkpoint=True, direct_w=0.25, surprisal=True)
    cfg["gdn2"]["enabled"] = False
    cfg["hssd"] = {
        "enabled": True,
        "rank": 4,
        "chunk_size": 8,
        "budget_weight": 0.1,
    }
    tr = LMTrainer(Cfg(cfg), str(tmp_path / "hssd_u1"))
    st = tr.stack
    assert st.loop is not None and st.hssd is not None
    st.loop.set_active_passes(2)
    st.model.train()
    ids = _ids(b=1, t=16, seed=83)
    batch = {"input_ids": ids, "labels": ids}
    losses: dict[str, float] = {}
    step_metrics: dict[str, float] = {}
    tr.opt.zero_grad(set_to_none=True)
    tr._run_lm_microstep(
        batch,
        accum=1,
        aux_w={"loop_aux": 1.0, "hssd_budget": 1.0, "lsa_kl": 0.0},
        impl="chunked",
        depth=2,
        direct_h2_coda_w=0.25,
        surprisal_on=True,
        losses=losses,
        step_metrics=step_metrics,
    )
    leftover = {k: len(ad._pending_aux) for k, ad in st.hssd.adapters.items() if ad._pending_aux}
    assert not leftover, f"leaked coda hssd_adapter._pending_aux tensors: {leftover}"
    assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h


# ==============================================================================
# 3. direct_h2_coda_weight (>10x Gradient Unlock) & 100% Frozen d=1 Parity
# ==============================================================================


@pytest.mark.parametrize("checkpoint", [False, True])
def test_direct_h2_coda_boosts_pass2_adapter_grads_over_10x_and_keeps_d1_frozen(
    tmp_path: Path, checkpoint: bool
) -> None:
    """At |alpha_2| = 0.015, direct_h2_coda_weight=0.25 must boost bridge & pass_attn grad norms >10x."""
    def _measure_grads(direct_w: float) -> dict[str, float]:
        cfg = _toy_stage_u1_cfg(
            steps=1,
            checkpoint=checkpoint,
            direct_w=direct_w,
            surprisal=False,
            gate_mode="raw",
            gate_init=0.015,
            gate_floor_start=None,
            gate_floor_end=None,
        )
        run_dir = str(tmp_path / f"grad_ckpt{int(checkpoint)}_w{direct_w}")
        tr = LMTrainer(Cfg(cfg), run_dir)
        st = tr.stack
        assert st.loop is not None
        # Verify 100% of d=1 parameters are frozen
        assert all(name.startswith("loop_adapters.") for name in st.named_trainable)
        with torch.no_grad():
            st.loop.adapters.gates.fill_(0.015)
            # Non-zero pass_attn.up so pass_attn.down also sees live gradients
            if st.loop.adapters.pass_attn is not None:
                for pdict in st.loop.adapters.pass_attn.layers.values():
                    for proj in pdict.values():
                        proj.up.fill_(0.02)
        st.model.train()
        st.loop.set_active_passes(2)
        ids = _ids(b=1, t=24, seed=5)
        batch = {"input_ids": ids, "labels": ids}
        losses: dict[str, float] = {}
        step_metrics: dict[str, float] = {}
        tr.opt.zero_grad(set_to_none=True)
        tr._run_lm_microstep(
            batch,
            accum=1,
            aux_w={"loop_aux": 0.0, "lsa_kl": 0.0},
            impl="chunked",
            depth=2,
            direct_h2_coda_w=direct_w,
            surprisal_on=False,
            losses=losses,
            step_metrics=step_metrics,
        )
        # Confirm zero grads on any d=1 parameter
        for name, p in st.named_all.items():
            if not name.startswith("loop_adapters."):
                assert not p.requires_grad and p.grad is None, f"frozen d=1 param got grad: {name}"
        assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h

        def _group_norm(prefix: str) -> float:
            sq = 0.0
            for nm, p in st.named_trainable.items():
                if nm.startswith(prefix) and p.grad is not None:
                    sq += float(p.grad.detach().float().pow(2).sum())
            return math.sqrt(sq)

        return {
            "bridge": _group_norm("loop_adapters.bridge."),
            "pass_attn": _group_norm("loop_adapters.pass_attn."),
            "pass_router": _group_norm("loop_adapters.pass_router."),
        }

    g0 = _measure_grads(0.0)
    g_u1_25 = _measure_grads(0.25)
    g_u1_50 = _measure_grads(0.50)
    assert g0["bridge"] > 0.0 and g0["pass_attn"] > 0.0
    assert g_u1_25["bridge"] / g0["bridge"] > 5.0
    assert g_u1_25["pass_attn"] / g0["pass_attn"] > 5.0
    assert g_u1_50["bridge"] / g0["bridge"] > 10.0, (
        f"bridge grad boost too small: {g_u1_50['bridge']} vs {g0['bridge']}"
    )
    assert g_u1_50["pass_attn"] / g0["pass_attn"] > 10.0, (
        f"pass_attn grad boost too small: {g_u1_50['pass_attn']} vs {g0['pass_attn']}"
    )
    if g0["pass_router"] > 0.0:
        assert g_u1_50["pass_router"] / g0["pass_router"] > 10.0


def test_stage_u1_e2e_trainer_frozen_d1_bit_exact_and_cosine_logging(tmp_path: Path) -> None:
    cfg = _toy_stage_u1_cfg(
        steps=4,
        checkpoint=True,
        direct_w=0.25,
        direct_min_w=0.05,
        surprisal=True,
        gate_mode="softplus_floor",
        gate_init=-3.0,
        gate_floor_start=0.05,
        gate_floor_end=0.02,
    )
    run_dir = tmp_path / "u1_e2e"
    tr = LMTrainer(Cfg(cfg), str(run_dir))
    st = tr.stack
    assert st.loop is not None
    assert all(n.startswith("loop_adapters.") for n in st.named_trainable)

    # Snapshot every frozen d=1 param and exact d=1 logits before training
    frozen_before = {n: p.detach().clone() for n, p in st.named_all.items() if not n.startswith("loop_adapters.")}
    trainable_before = {n: p.detach().clone() for n, p in st.named_trainable.items()}
    probe_ids = _ids(b=1, t=20, seed=19)
    st.model.eval()
    with torch.no_grad():
        st.loop.set_active_passes(1)
        d1_logits_before = st.model(probe_ids).logits.clone()
    st.model.train()

    res = tr.train()
    assert res["step"] == 4
    # Zero graph leaks immediately after training
    assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h and not st.loop.ctx.coda_call_args

    # 100% of d=1 weights unchanged (0.0 delta) and d=1 output is bit-exact!
    for n, ref_p in frozen_before.items():
        assert torch.equal(st.named_all[n].detach(), ref_p), f"frozen d=1 param mutated: {n}"
    st.model.eval()
    with torch.no_grad():
        st.loop.set_active_passes(1)
        d1_logits_after = st.model(probe_ids).logits.clone()
    assert torch.equal(d1_logits_before, d1_logits_after), "40L d=1 logits must remain bit-exact"

    # Loop adapters genuinely learned
    changed = [n for n, ref_p in trainable_before.items() if not torch.equal(st.named_trainable[n].detach(), ref_p)]
    assert "loop_adapters.gates" in changed
    assert any(n.startswith("loop_adapters.bridge.") for n in changed)

    # Check logged metrics across steps: direct_h2_coda cosine decay + surprisal metrics
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    step_recs = [r for r in records if "loss/lm" in r]
    assert len(step_recs) == 4
    for r in step_recs:
        assert math.isfinite(r["loss/direct_h2_coda"])
        assert math.isfinite(r["train/direct_h2_coda_w"])
        assert math.isfinite(r["train/surprisal_w_max"]) and 0.25 <= r["train/surprisal_w_max"] <= 4.0
        assert math.isfinite(r["train/surprisal_ce_d1"]) and r["train/surprisal_ce_d1"] > 0.0
        assert "loop/gate_floor" in r
    # Cosine weight decreases monotonically from step 1 (step_idx=0 -> 0.25) toward min_weight (0.05)
    assert step_recs[0]["train/direct_h2_coda_w"] == pytest.approx(0.25)
    assert step_recs[-1]["train/direct_h2_coda_w"] < step_recs[0]["train/direct_h2_coda_w"]


# ==============================================================================
# 4. surprisal_weight_from_d1: Hard-Token Upweighting & Zero Grad Leak
# ==============================================================================


def test_surprisal_weight_from_d1_upweights_hard_tokens_without_grad_leak(tmp_path: Path) -> None:
    cfg = _toy_stage_u1_cfg(
        steps=1,
        checkpoint=False,
        direct_w=0.0,
        surprisal=True,
        gate_mode="softplus_floor",
        gate_init=-1.0,
        gate_floor_start=0.05,
        gate_floor_end=0.02,
    )
    tr = LMTrainer(Cfg(cfg), str(tmp_path / "surprisal"))
    st = tr.stack
    assert st.loop is not None
    st.loop.set_active_passes(2)
    st.model.train()

    ids = _ids(b=1, t=16, seed=31)
    # Build labels where the first half are easy (d=1 argmax predictions) and second half are hard (d=1 argmin)!
    with torch.no_grad():
        st.loop.set_active_passes(1)
        h_d1_ref = st.hidden(ids)
        logits_d1 = h_d1_ref @ st.lm_head_weight.t()
        easy_targets = logits_d1[:, :-1].argmax(dim=-1)
        hard_targets = logits_d1[:, :-1].argmin(dim=-1)
    labels = ids.clone()
    mid = (ids.shape[1] - 1) // 2
    labels[:, 1 : 1 + mid] = easy_targets[:, :mid]
    labels[:, 1 + mid :] = hard_targets[:, mid:]
    batch = {"input_ids": ids, "labels": labels}

    st.loop.set_active_passes(2)
    h2 = st.hidden(ids)
    # Verify pass_exit_h[1] does not get gradients leaked through w_tok
    h_p1 = st.loop.ctx.pass_exit_h[1]
    h_p1_leaf = h_p1.detach().clone().requires_grad_(True)
    st.loop.ctx.pass_exit_h[1] = h_p1_leaf

    h2_probe = h2.detach().clone().requires_grad_(True)
    loss_w, ntok, w_max, ce_d1_val = tr._surprisal_weighted_ce(h2_probe, batch, clamp=(0.25, 4.0), chunk_size=8)
    assert int(ntok) == ids.shape[1] - 1
    assert ce_d1_val > 0.0
    assert 0.25 <= w_max <= 4.0

    # Exact parity against explicit reference formula
    with torch.no_grad():
        yv = labels[:, 1:].reshape(-1)
        ce_d1_ref = -token_logprobs(h_d1_ref[:, :-1].reshape(-1, h_d1_ref.shape[-1]), st.lm_head_weight, yv)
        w_ref = (ce_d1_ref / ce_d1_ref.mean().clamp_min(1e-6)).clamp(0.25, 4.0)
        assert float(w_ref[mid:].mean()) > float(w_ref[:mid].mean()), "hard tokens must receive higher weight than easy"
        assert w_max == pytest.approx(float(w_ref.max()), rel=1e-5)

    loss_w.backward()
    assert h_p1_leaf.grad is None, "surprisal weights must be detached (zero grad into pass_exit_h[1])"
    assert h2_probe.grad is not None and torch.isfinite(h2_probe.grad).all()

    # Compare unweighted vs surprisal-weighted per-token gradient magnitudes on easy vs hard positions
    h2_unw = h2.detach().clone().requires_grad_(True)
    ce_unw = -token_logprobs(
        h2_unw[:, :-1].reshape(-1, h2_unw.shape[-1]), st.lm_head_weight, labels[:, 1:].reshape(-1)
    ).mean()
    ce_unw.backward()
    assert h2_unw.grad is not None
    ratio_easy = float(h2_probe.grad[0, :mid].norm() / h2_unw.grad[0, :mid].norm().clamp_min(1e-12))
    ratio_hard = float(h2_probe.grad[0, mid:-1].norm() / h2_unw.grad[0, mid:-1].norm().clamp_min(1e-12))
    assert ratio_hard > ratio_easy * 1.25, (
        f"surprisal weighting must amplify hard-token gradients vs easy tokens ({ratio_hard:.3f} vs {ratio_easy:.3f})"
    )

    # Zero retained autograd tensors after release_graph()
    raw_ref = weakref.ref(st.loop.ctx.pass_raw_h[2])
    st.loop.release_graph(clear_routing=True)
    del h2, h_p1, h_p1_leaf
    gc.collect()
    assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h
    assert raw_ref() is None


def test_bptt_microstep_supports_stage_u1_controls(tmp_path: Path) -> None:
    cfg = _toy_stage_u1_cfg(
        steps=2,
        checkpoint=False,
        direct_w=0.25,
        surprisal=True,
        bptt_enabled=True,
        seq_len=24,
    )
    tr = LMTrainer(Cfg(cfg), str(tmp_path / "bptt_u1"))
    st = tr.stack
    assert st.loop is not None
    st.loop.set_active_passes(2)
    bptt_runner = SegmentedKVBPTTRunner(st.model, cfg=BPTTConfig.from_dict(cfg["bptt"]))
    ids = _ids(b=1, t=24, seed=41)
    batch = {"input_ids": ids, "labels": ids}
    step_metrics: dict[str, float] = {}
    tr.opt.zero_grad(set_to_none=True)
    tr.opt.set_boundary(True)
    out = tr._run_bptt_microstep(
        bptt_runner,
        batch,
        accum=1,
        aux_w={"loop_aux": 1.0, "lsa_kl": 0.0},
        direct_h2_coda_w=0.25,
        surprisal_on=True,
        surprisal_clamp=(0.25, 4.0),
        step_metrics=step_metrics,
    )
    assert math.isfinite(out["lm"]) and math.isfinite(out["direct_h2_coda"])
    assert out["total"] == pytest.approx(out["lm"] + 0.25 * out["direct_h2_coda"] + out["aux"], rel=1e-4)
    assert step_metrics["train/direct_h2_coda_w"] == pytest.approx(0.25)
    assert 0.25 <= step_metrics["train/surprisal_w_max"] <= 4.0
    assert step_metrics["train/surprisal_ce_d1"] > 0.0
    assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h


def test_bptt_checkpoint_true_3segment_stage_u1_replay_intact(tmp_path: Path) -> None:
    """3-segment BPTT (seg_len=8, seq_len=24) with checkpoint=True and Stage U1 must not hit CheckpointError."""
    cfg = _toy_stage_u1_cfg(
        steps=2,
        checkpoint=True,
        direct_w=0.25,
        surprisal=True,
        bptt_enabled=True,
        seq_len=24,
    )
    cfg["bptt"]["seg_len"] = 8
    cfg["bptt"]["replay_enabled"] = True
    cfg["bptt"]["replay_k"] = 4
    tr = LMTrainer(Cfg(cfg), str(tmp_path / "bptt_u1_ckpt"))
    st = tr.stack
    assert st.loop is not None
    st.loop.set_active_passes(2)
    st.model.train()
    bptt_runner = SegmentedKVBPTTRunner(st.model, cfg=BPTTConfig.from_dict(cfg["bptt"]))
    ids = _ids(b=1, t=24, seed=107)
    batch = {"input_ids": ids, "labels": ids}
    step_metrics: dict[str, float] = {}
    tr.opt.zero_grad(set_to_none=True)
    tr.opt.set_boundary(True)
    out = tr._run_bptt_microstep(
        bptt_runner,
        batch,
        accum=1,
        aux_w={"loop_aux": 1.0, "lsa_kl": 0.0},
        direct_h2_coda_w=0.25,
        surprisal_on=True,
        surprisal_clamp=(0.25, 4.0),
        step_metrics=step_metrics,
    )
    assert out["bptt_segments"] == pytest.approx(3.0)
    assert out["bptt_replayed_tokens"] > 0.0
    assert math.isfinite(out["lm"]) and math.isfinite(out["direct_h2_coda"])
    assert step_metrics["train/direct_h2_coda_w"] == pytest.approx(0.25)
    assert 0.25 <= step_metrics["train/surprisal_w_max"] <= 4.0
    assert step_metrics["train/surprisal_ce_d1"] > 0.0
    assert st.loop._in_aux_coda is False
    assert not st.loop.ctx.pass_raw_h and not st.loop.ctx.pass_exit_h and not st.loop.ctx.coda_call_args
    assert st.loop.adapters.gates.grad is not None and float(st.loop.adapters.gates.grad.abs().sum()) > 0.0
    assert st.loop.adapters.bridge.downs[0].weight.grad is not None
    assert float(st.loop.adapters.bridge.downs[0].weight.grad.abs().sum()) > 0.0


# ==============================================================================
# 5. build_param_groups() no_decay_patterns
# ==============================================================================


def test_build_param_groups_no_decay_patterns_protects_gates_gamma_and_s_null_raw() -> None:
    assert DEFAULT_OPTIM_CFG["no_decay_patterns"] == [
        r"loop_adapters\.gates$",
        r"\.gamma$",
        r"\.s_null_raw$",
    ]
    named_params = [
        # 2D parameter [R-1, D] that previously got weight_decay=0.01 via p.dim() >= 2!
        ("loop_adapters.gates", nn.Parameter(torch.zeros(1, 32))),
        ("model.loop_adapters.gates", nn.Parameter(torch.zeros(2, 32))),
        # Engram scalar/vector gates (test both 1D/0D and 2D with decay_1d=True)
        ("engram.anchors.15.gamma", nn.Parameter(torch.zeros(2))),
        ("engram.anchors.15.s_null_raw", nn.Parameter(torch.tensor(0.0))),
        # Normal 2D weights MUST retain weight_decay=0.01
        ("loop_adapters.bridge.downs.0.weight", nn.Parameter(torch.randn(8, 32))),
        ("model.layers.0.self_attn.o_proj.weight", nn.Parameter(torch.randn(32, 32))),
    ]
    for decay_1d in (False, True):
        groups = build_param_groups(
            named_params,
            {"lr": 1e-4, "weight_decay": 0.01, "decay_1d": decay_1d, "apollo": {"enabled": False}},
        )
        by_name = {n: g for g in groups for n in g["names"]}
        assert by_name["loop_adapters.gates"]["weight_decay"] == 0.0
        assert by_name["model.loop_adapters.gates"]["weight_decay"] == 0.0
        assert by_name["engram.anchors.15.gamma"]["weight_decay"] == 0.0
        assert by_name["engram.anchors.15.s_null_raw"]["weight_decay"] == 0.0
        assert by_name["loop_adapters.bridge.downs.0.weight"]["weight_decay"] == pytest.approx(0.01)
        assert by_name["model.layers.0.self_attn.o_proj.weight"]["weight_decay"] == pytest.approx(0.01)

    # Custom YAML override works
    custom = build_param_groups(
        named_params,
        {
            "lr": 1e-4,
            "weight_decay": 0.01,
            "no_decay_patterns": [r"bridge\.downs"],
            "apollo": {"enabled": False},
        },
    )
    by_custom = {n: g for g in custom for n in g["names"]}
    assert by_custom["loop_adapters.bridge.downs.0.weight"]["weight_decay"] == 0.0
    assert by_custom["loop_adapters.gates"]["weight_decay"] == pytest.approx(0.01)


# ==============================================================================
# 6. Production Stage Config (`configs/stages/s2_v4_opt_ab_loop_unlock.yaml`)
# ==============================================================================


def test_s2_v4_opt_ab_loop_unlock_config_loads_validates_and_enforces_policies() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s2_v4_opt_ab_loop_unlock.yaml"
    assert cfg_path.is_file()
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw_text, flags=re.IGNORECASE), "must use 96 GB GDDR7 ECC, never HBM"
    assert "96 GB GDDR7 ECC" in raw_text
    assert "opus46" not in raw_text.lower(), "must have 0% opus46_* references"

    cfg = load_config(str(cfg_path))
    assert cfg.stage == "s2_v4_opt_ab_loop_unlock"
    assert cfg.stage_type == "lm"
    assert cfg.model.name == "unsloth/Qwen3.6-35B-A3B-NVFP4"
    assert cfg.model.yarn_target_len == 1048576

    # Loop spec validation
    loop_spec = LoopSpec.from_dict(dict(cfg.loop))
    assert cfg.loop.enabled is True
    assert loop_spec.num_passes == 2
    assert loop_spec.virtual_layers(40) == 64
    assert loop_spec.validate(QWEN_TYPES) == []
    assert len(build_schedule(loop_spec, QWEN_TYPES)) == 64
    assert loop_spec.gate_mode == "softplus_floor"
    assert loop_spec.gate_floor_start == pytest.approx(0.05)
    assert loop_spec.gate_floor_end == pytest.approx(0.02)
    assert loop_spec.gate_init == pytest.approx(-2.0)
    assert loop_spec.capture_pass_hiddens is True
    assert list(loop_spec.bridge_init) == pytest.approx([0.05, 0.80, 0.15])
    assert loop_spec.bridge_anchor_max_start == pytest.approx(0.80)
    assert loop_spec.bridge_anchor_max_end == pytest.approx(0.40)
    assert loop_spec.bridge_anchor_aux_weight == pytest.approx(0.05)
    assert loop_spec.train_pass_probs == [0.0, 1.0]

    # Companion subsystems validate cleanly
    GDN2Config.from_dict(dict(cfg.gdn2)).validate()
    HSSDConfig.from_dict(dict(cfg.hssd)).validate()
    LSAConfig.from_dict(dict(cfg.lsa)).validate()
    assert cfg.gdn2.enabled is True
    assert cfg.hssd.enabled is False
    assert cfg.lsa.enabled is True

    # 100% frozen d=1 policy + Stage U1 training controls
    assert list(cfg.train.trainable) == []
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_hssd is False
    assert cfg.train.train_loop_adapters is True
    assert cfg.train.sha256_frozen_experts is True
    assert cfg.train.direct_h2_coda_weight == pytest.approx(0.20)
    assert cfg.train.surprisal_weight_from_d1 is False
    assert list(cfg.train.surprisal_clamp) == [0.25, 4.0]
    assert cfg.train.init_from in ("runs/s3_opt_a_block_attn_calib", "runs/s4_opt_a_d1_rl_v2")
    assert r"loop_adapters\.gates$" in list(cfg.train.optim.no_decay_patterns)

    # 0% opus46_* clean-room reasoning-heavy data mix summing to 1.0
    sources = list(cfg.data.sources)
    names = [s["name"] for s in sources]
    assert names and not any("opus46" in nm.lower() for nm in names)
    assert sum(float(s["weight"]) for s in sources) == pytest.approx(1.0)
    assert cfg.data.decontaminate.enabled is True
    assert list(cfg.eval_quick.depths) == [1, 2]
