"""Regression tests for `sha256_frozen_experts` and `Stack.restore_checkpoint` with carried `shared_expert` weights."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from qloop.config import Cfg
from qloop.model.loop import _is_expert_param_path, apply_loop, sha256_frozen_experts
from qloop.model.toy import build_toy
from qloop.train.checkpoint import CheckpointManager
from qloop.train.stack import build_stack
from qloop.train.trainer import LMTrainer

TOY_LOOP_CFG: dict[str, Any] = {
    "enabled": True,
    "prelude_end": 4,
    "core_end": 12,
    "num_passes": 2,
    "target_virtual_layers": 24,
    "kv_share": True,
    "bridge_rank": 8,
    "gate_mode": "softplus_floor",
    "gate_floor_start": 0.05,
    "gate_floor_end": 0.02,
    "gate_init": -2.0,
    "capture_pass_hiddens": True,
    "attn_adapter_rank": 4,
    "step_embedding": True,
    "per_pass_router": True,
    "router_adapter_rank": 4,
    "mor": False,
    "checkpoint": False,
}


def _prior_calib_cfg() -> dict[str, Any]:
    """Prior stage (like `s3_opt_a_block_attn_calib`) that legitimately trains `shared_expert.*`."""
    return {
        "seed": 7,
        "stage": "prior_calib_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": {"enabled": False},
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": {"enabled": False},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [r"shared_expert\."],
            "allowed_groups": ["shared_expert"],
        },
    }


def _downstream_frozen_cfg(*, init_from: str | None = None, steps: int = 2) -> dict[str, Any]:
    """Downstream stage (like Stage U1 `s2_v4_opt_ab_loop_unlock`) that freezes `shared_expert` and routed `experts`."""
    train_cfg: dict[str, Any] = {
        "steps": steps,
        "micro_batch": 1,
        "grad_accum": 1,
        "log_every": 1,
        "ckpt_every": steps + 10,
        "eval_every": 0,
        "keep_last": 1,
        "sha256_frozen_experts": True,
        "train_loop_adapters": True,
        "trainable": [],
        "allowed_groups": ["loop_adapters"],
        "optim": {
            "lr": 1e-3,
            "weight_decay": 0.0,
            "warmup_steps": 1,
            "fused": False,
            "max_grad_norm": 1.0,
            "impl": "builtin",
        },
    }
    if init_from is not None:
        train_cfg["init_from"] = init_from
    return {
        "seed": 7,
        "stage": "downstream_stage_u1_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(TOY_LOOP_CFG),
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": {"enabled": False},
        "train": train_cfg,
        "data": {"seq_len": 24, "sources": [{"name": "toy_cot", "weight": 1.0}]},
        "eval_quick": {"n_batches": 1, "depths": [1, 2]},
        "_meta_": {"config_path": "inline"},
    }


def test_is_expert_param_path_and_sha256_include_shared_flag() -> None:
    routed_paths = [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.12.mlp.experts.0.down_proj.weight",
        "model.layers.3.mlp.experts_0.weight",
    ]
    shared_paths = [
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.12.mlp.shared_experts.down_proj.weight",
        "model.layers.3.mlp.shared_expert_0.up_proj.weight",
    ]
    non_expert_paths = [
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.0.mlp.experts_gate.weight",
        "model.layers.0.mlp.experts.expert_deltas.0.weight",
        "expert_deltas.L0.gate_up.0",
        "model.layers.0.self_attn.q_proj.weight",
    ]

    for path in routed_paths:
        assert _is_expert_param_path(path) is True
        assert _is_expert_param_path(path, include_shared=True) is True
        assert _is_expert_param_path(path, include_shared=False) is True

    for path in shared_paths:
        assert _is_expert_param_path(path) is True
        assert _is_expert_param_path(path, include_shared=True) is True
        assert _is_expert_param_path(path, include_shared=False) is False

    for path in non_expert_paths:
        assert _is_expert_param_path(path) is False
        assert _is_expert_param_path(path, include_shared=True) is False
        assert _is_expert_param_path(path, include_shared=False) is False

    model = build_toy(seed=11)
    for p in model.parameters():
        p.requires_grad_(False)

    sha_all_0 = sha256_frozen_experts(model)
    sha_routed_0 = sha256_frozen_experts(model, include_shared=False)
    assert sha_all_0 == sha256_frozen_experts(model, include_shared=True)
    assert sha_all_0 != sha_routed_0

    # Loop-wrapping invariance holds for both include_shared=True and include_shared=False
    ctl = apply_loop(model, {"prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24})
    assert sha256_frozen_experts(model) == sha_all_0
    assert sha256_frozen_experts(model, include_shared=False) == sha_routed_0

    # Mutating shared_expert changes full digest ONLY, leaving routed-only digest intact
    sh_w = model.model.layers[0].inner.mlp.shared_expert.gate_proj.weight
    with torch.no_grad():
        orig_sh = sh_w[0, 0].item()
        sh_w[0, 0] = orig_sh + 0.125
    assert sha256_frozen_experts(model) != sha_all_0
    assert sha256_frozen_experts(model, include_shared=False) == sha_routed_0
    with torch.no_grad():
        sh_w[0, 0] = orig_sh
    assert sha256_frozen_experts(model) == sha_all_0

    # Mutating routed experts changes BOTH full and routed-only digests
    rt_w = model.model.layers[1].inner.mlp.experts.gate_up_proj
    with torch.no_grad():
        orig_rt = rt_w[0, 0, 0].item()
        rt_w[0, 0, 0] = orig_rt + 0.125
    assert sha256_frozen_experts(model) != sha_all_0
    assert sha256_frozen_experts(model, include_shared=False) != sha_routed_0
    with torch.no_grad():
        rt_w[0, 0, 0] = orig_rt
    assert sha256_frozen_experts(model) == sha_all_0
    assert sha256_frozen_experts(model, include_shared=False) == sha_routed_0

    ctl.unwrap()
    assert sha256_frozen_experts(model) == sha_all_0
    assert sha256_frozen_experts(model, include_shared=False) == sha_routed_0


def test_restore_prior_shared_expert_refreshes_baseline_and_blocks_in_stage_mutations() -> None:
    # 1. Prior stage legitimately trains shared_expert while keeping routed experts frozen
    prior = build_stack(_prior_calib_cfg())
    assert prior.frozen_experts_sha256 is not None
    assert prior.frozen_routed_experts_sha256 is not None
    shared_keys = [k for k in prior.named_trainable if ".shared_expert." in k]
    assert shared_keys, "prior stage must have trainable shared_expert parameters"

    with torch.no_grad():
        for k in shared_keys:
            prior.named_trainable[k].add_(0.25)
    prior.verify_frozen_experts()
    saved = prior.checkpoint_params()
    assert all(k in saved for k in shared_keys)
    assert not any(_is_expert_param_path(k, include_shared=False) for k in saved)

    # 2. Downstream stage freezes shared_expert (trainable: [], sha256_frozen_experts: true)
    downstream = build_stack(_downstream_frozen_cfg())
    assert downstream.frozen_experts_sha256 is not None
    assert downstream.frozen_routed_experts_sha256 is not None
    sha_before = downstream.frozen_experts_sha256
    routed_before = downstream.frozen_routed_experts_sha256
    assert not any(".shared_expert." in k for k in downstream.named_trainable)

    counts = downstream.restore_checkpoint(saved, strict=False, prior_stack_meta=prior.describe())
    assert counts["carried"] == len(shared_keys)

    # Baseline digest refreshed to include restored shared_expert; routed baseline unchanged
    sha_refreshed = downstream.frozen_experts_sha256
    assert sha_refreshed != sha_before
    assert sha_refreshed == sha256_frozen_experts(downstream.model)
    assert downstream.load_info["frozen_experts_sha256"] == sha_refreshed
    assert downstream.frozen_routed_experts_sha256 == routed_before
    assert downstream.load_info["frozen_routed_experts_sha256"] == routed_before
    assert downstream.verify_frozen_experts() == sha_refreshed

    # Carried shared_expert weights were actually restored and remain frozen
    for k in shared_keys:
        assert k in downstream.carried_params
        assert not downstream.carried_params[k].requires_grad
        assert torch.equal(downstream.carried_params[k], saved[k])

    # Same-stage strict=True resume carrying the restored shared_expert weights also succeeds
    downstream_ckpt = downstream.checkpoint_params()
    resumed = build_stack(_downstream_frozen_cfg())
    resumed.restore_checkpoint(downstream_ckpt, strict=True, prior_stack_meta=downstream.describe())
    assert resumed.frozen_experts_sha256 == sha_refreshed
    assert resumed.frozen_routed_experts_sha256 == routed_before
    assert resumed.verify_frozen_experts() == sha_refreshed

    # 3. Subsequent in-stage mutation to shared_expert STILL triggers AssertionError
    sh_param = downstream.carried_params[shared_keys[0]]
    with torch.no_grad():
        orig_sh = sh_param.view(-1)[0].item()
        sh_param.view(-1)[0] = orig_sh + 1e-4
    with pytest.raises(AssertionError, match="frozen MoE expert parameters mutated"):
        downstream.verify_frozen_experts()
    with torch.no_grad():
        sh_param.view(-1)[0] = orig_sh
    assert downstream.verify_frozen_experts() == sha_refreshed

    # 4. Subsequent in-stage mutation to routed experts STILL triggers AssertionError
    routed_key = next(k for k in downstream.named_all if _is_expert_param_path(k, include_shared=False))
    rt_param = downstream.named_all[routed_key]
    with torch.no_grad():
        orig_rt = rt_param.view(-1)[0].item()
        rt_param.view(-1)[0] = orig_rt + 1e-4
    with pytest.raises(AssertionError, match=r"frozen.*MoE expert parameters mutated"):
        downstream.verify_frozen_experts()
    with torch.no_grad():
        rt_param.view(-1)[0] = orig_rt
    assert downstream.verify_frozen_experts() == sha_refreshed


def test_corrupted_checkpoint_mutating_routed_expert_fails_immediately() -> None:
    downstream = build_stack(_downstream_frozen_cfg())
    routed_key = next(k for k in downstream.named_all if _is_expert_param_path(k, include_shared=False))
    shared_key = next(
        k
        for k in downstream.named_all
        if _is_expert_param_path(k, include_shared=True) and not _is_expert_param_path(k, include_shared=False)
    )

    corrupted_routed_only = {routed_key: downstream.named_all[routed_key].detach().clone() + 0.5}
    with pytest.raises(AssertionError, match="frozen routed MoE expert parameters mutated"):
        downstream.restore_checkpoint(corrupted_routed_only, strict=False)

    # Even when paired with a legitimate carried shared_expert key, routed mutation MUST fail!
    downstream2 = build_stack(_downstream_frozen_cfg())
    corrupted_mixed = {
        shared_key: downstream2.named_all[shared_key].detach().clone() + 0.25,
        routed_key: downstream2.named_all[routed_key].detach().clone() + 0.5,
    }
    with pytest.raises(AssertionError, match="frozen routed MoE expert parameters mutated"):
        downstream2.restore_checkpoint(corrupted_mixed, strict=False)


def test_lmtrainer_warm_start_from_shared_expert_checkpoint_and_fold_deltas(tmp_path: Path) -> None:
    # 1. Save prior-stage checkpoint with modified shared_expert.*
    prior = build_stack(_prior_calib_cfg())
    shared_keys = [k for k in prior.named_trainable if ".shared_expert." in k]
    with torch.no_grad():
        for k in shared_keys:
            prior.named_trainable[k].add_(0.15)
    prior_saved = prior.checkpoint_params()

    prior_dir = tmp_path / "prior_calib"
    CheckpointManager(str(prior_dir), keep_last=1).save(
        step=300,
        params=prior_saved,
        optim_state=None,
        state={"stage": "s3_opt_a_block_attn_calib", "stack": prior.describe()},
    )

    # 2. Run downstream Stage-U1 LMTrainer warm-starting from prior_calib
    u1_dir = tmp_path / "stage_u1"
    tr = LMTrainer(Cfg(_downstream_frozen_cfg(init_from=str(prior_dir), steps=2)), str(u1_dir))
    res = tr.train()
    assert res["step"] == 2
    assert tr.stack.verify_frozen_experts() == tr.stack.frozen_experts_sha256
    for k in shared_keys:
        assert torch.equal(tr.stack.carried_params[k], prior_saved[k])

    # 3. Verify folding prior-stage hot-expert deltas refreshes BOTH full and routed SHA baselines
    delta_cfg = _prior_calib_cfg()
    delta_cfg["train"] = {
        "sha256_frozen_experts": True,
        "trainable": [],
        "train_expert_deltas": True,
    }
    hot_map_path = tmp_path / "hot_map.json"
    hot_map_path.write_text('{"0": [0]}', encoding="utf-8")
    delta_cfg["experts"] = {"enabled": True, "hot_map_path": str(hot_map_path), "rank": 0}
    src_delta = build_stack(delta_cfg)
    with torch.no_grad():
        for p in src_delta.named_trainable.values():
            p.fill_(0.05)
    delta_saved = src_delta.checkpoint_params()

    dst = build_stack(_downstream_frozen_cfg())
    routed_before = dst.frozen_routed_experts_sha256
    counts = dst.restore_checkpoint(delta_saved, strict=False, prior_stack_meta=src_delta.describe())
    assert counts["folded_experts"] == 1
    assert dst.frozen_routed_experts_sha256 != routed_before
    assert dst.frozen_routed_experts_sha256 == sha256_frozen_experts(dst.model, include_shared=False)
    assert dst.load_info["frozen_routed_experts_sha256"] == dst.frozen_routed_experts_sha256
    assert dst.verify_frozen_experts() == dst.frozen_experts_sha256

    # Mutating a routed expert after folding STILL raises AssertionError
    routed_key = next(k for k in dst.named_all if _is_expert_param_path(k, include_shared=False))
    with torch.no_grad():
        dst.named_all[routed_key].view(-1)[0] += 1e-4
    with pytest.raises(AssertionError, match=r"frozen.*MoE expert parameters mutated"):
        dst.verify_frozen_experts()
