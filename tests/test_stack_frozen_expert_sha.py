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


def test_hot_map_layer_range_and_explicit_layers_filtering(tmp_path: Path) -> None:
    import json

    from qloop.model.experts import scan_router_affinity
    from qloop.train.stack import _hot_map

    # 1. Filtering on `hot_map_path` (including dropping empty layers after filtering)
    raw_map = {
        "0": [0, 1],
        "4": [2],
        "5": [],
        "8": [3, 4],
        "11": [5],
        "12": [6],
        "15": [7],
    }
    hm_path = tmp_path / "hot.json"
    hm_path.write_text(json.dumps(raw_map), encoding="utf-8")

    # Default (no filter keys): 100% unchanged
    assert _hot_map({"hot_map_path": str(hm_path)}) == {int(k): v for k, v in raw_map.items()}

    # `[layer_min, layer_max)` half-open interval (matches Python `range(prelude_end, core_end)`)
    assert _hot_map({"hot_map_path": str(hm_path), "layer_min": 4, "layer_max": 12}) == {
        4: [2],
        8: [3, 4],
        11: [5],
    }
    assert _hot_map({"hot_map_path": str(hm_path), "layer_min": 12}) == {12: [6], 15: [7]}
    assert _hot_map({"hot_map_path": str(hm_path), "layer_max": 5}) == {0: [0, 1], 4: [2]}

    # Explicit `layers` list + combined intersection with `[layer_min, layer_max)`
    assert _hot_map({"hot_map_path": str(hm_path), "layers": [0, 5, 8, 12]}) == {
        0: [0, 1],
        8: [3, 4],
        12: [6],
    }
    assert _hot_map(
        {"hot_map_path": str(hm_path), "layer_min": 4, "layer_max": 12, "layers": [0, 5, 8, 12]}
    ) == {8: [3, 4]}

    # 2. Filtering on `stats_path` (`ExpertStats.from_json`)
    toy = build_toy(seed=7)
    ids = torch.randint(0, 97, (2, 10), generator=torch.Generator().manual_seed(1))
    stats = scan_router_affinity(toy, [ids])
    stats_path = tmp_path / "stats.json"
    stats.to_json(str(stats_path))

    full_from_stats = _hot_map({"stats_path": str(stats_path), "per_layer_k": 2})
    assert set(full_from_stats) == set(range(16))
    core_from_stats = _hot_map(
        {"stats_path": str(stats_path), "per_layer_k": 2, "layer_min": 4, "layer_max": 12}
    )
    assert set(core_from_stats) == set(range(4, 12))
    for lyr in range(4, 12):
        assert core_from_stats[lyr] == full_from_stats[lyr]
    explicit_from_stats = _hot_map({"stats_path": str(stats_path), "per_layer_k": 2, "layers": [2, 7, 14]})
    assert set(explicit_from_stats) == {2, 7, 14}

    # 3. Clean validation on bad bounds / types
    for bad_cfg in (
        {"hot_map_path": str(hm_path), "layer_min": -1},
        {"hot_map_path": str(hm_path), "layer_max": 0},
        {"hot_map_path": str(hm_path), "layer_min": 12, "layer_max": 12},
        {"hot_map_path": str(hm_path), "layer_min": 14, "layer_max": 12},
        {"hot_map_path": str(hm_path), "layer_min": True},
        {"hot_map_path": str(hm_path), "layer_max": False},
        {"hot_map_path": str(hm_path), "layers": []},
        {"hot_map_path": str(hm_path), "layers": [-1, 4]},
        {"hot_map_path": str(hm_path), "layers": "4"},
        {"hot_map_path": str(hm_path), "layers": [True]},
    ):
        with pytest.raises(AssertionError):
            _hot_map(bad_cfg)


def test_u6_stack_experts_engram_loop_restores_prior_ckpt_without_expert_deltas(tmp_path: Path) -> None:
    """Stage U6 (`experts + engram + loop`) restores cleanly from Stage U5 checkpoint lacking `expert_deltas`."""
    import json

    hm_path = tmp_path / "u6_hot_map.json"
    hm_path.write_text(
        json.dumps({"0": [0, 1], "5": [0, 2], "9": [1, 3], "14": [4]}),
        encoding="utf-8",
    )

    engram_cfg: dict[str, Any] = {
        "enabled": True,
        "anchor_layers": [7, 11],
        "num_passes": 2,
        "coda_start": 12,
        "num_experts": 4,
        "top_k": 2,
        "moe_intermediate_size": 16,
        "shared_intermediate_size": 16,
        "tier1a_buckets": 64,
        "tier1b_buckets": 128,
        "tier1_dim": 16,
        "gamma_init": 0.0,
        "module_drop_prob": 0.0,
        "elastic_training": False,
    }
    loop_cfg = dict(TOY_LOOP_CFG, checkpoint=True, checkpoint_every=1)

    # 1. Prior Stage U5 stack: `loop + engram` (NO `experts`)
    u5_cfg: dict[str, Any] = {
        "seed": 7,
        "stage": "u5_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(loop_cfg),
        "engram": dict(engram_cfg),
        "experts": {"enabled": False},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_engram": True,
            "allowed_groups": ["loop_adapters", "engram"],
        },
    }
    u5 = build_stack(u5_cfg)
    assert u5.loop is not None and u5.engram is not None and u5.deltas is None
    with torch.no_grad():
        g = torch.Generator().manual_seed(77)
        for p in u5.named_trainable.values():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1)
        for anc_lyr in (7, 11):
            u5.engram.bank.anchor(anc_lyr).gamma.fill_(0.2)
    u5_saved = u5.checkpoint_params()
    assert not any("expert_deltas" in k for k in u5_saved)
    u5_routed_sha = sha256_frozen_experts(u5.model, include_shared=False)

    probe_ids = torch.randint(4, 90, (2, 10), generator=torch.Generator().manual_seed(3))
    u5.model.eval()
    with torch.no_grad():
        u5_logits = u5.model(probe_ids).logits.detach().clone()

    # 2. Downstream Stage U6 stack: `loop + engram + experts (core-filtered [4, 12))`
    u6_cfg: dict[str, Any] = {
        "seed": 7,
        "stage": "u6_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(loop_cfg),
        "engram": dict(engram_cfg),
        "experts": {
            "enabled": True,
            "hot_map_path": str(hm_path),
            "layer_min": 4,
            "layer_max": 12,
            "rank": 4,
        },
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_engram": True,
            "train_expert_deltas": True,
            "allowed_groups": ["expert_deltas", "loop_adapters", "engram"],
        },
    }
    u6 = build_stack(u6_cfg)
    assert u6.loop is not None and u6.engram is not None and u6.deltas is not None
    assert u6.hot_map == {5: [0, 2], 9: [1, 3]}
    assert sha256_frozen_experts(u6.model, include_shared=False) == u5_routed_sha

    counts = u6.restore_checkpoint(u5_saved, strict=False, prior_stack_meta=u5.describe())
    assert counts["trainable"] > 0
    assert counts["folded_experts"] == 0
    assert u6.verify_frozen_experts() == u6.frozen_experts_sha256
    assert sha256_frozen_experts(u6.model, include_shared=False) == u5_routed_sha

    # Step-0 exact bit-identity vs restored Stage U5 logits (`HotExpertDeltas` B matrices stay exact 0)
    u6.model.eval()
    with torch.no_grad():
        u6_step0_logits = u6.model(probe_ids).logits.detach().clone()
    assert torch.equal(u6_step0_logits, u5_logits)

    # Grad-enabled checkpointed forward+backward+step updates deltas/engram/loop while keeping frozen experts intact
    u6.model.train()
    opt = torch.optim.SGD(list(u6.named_trainable.values()), lr=1e-2)
    out = u6.model(input_ids=probe_ids, labels=probe_ids)
    out.loss.backward()
    assert not u6.deltas._ckpt_route_stack
    for anc_lyr in (7, 11):
        assert not u6.engram.bank.anchor(anc_lyr)._ckpt_route_stack
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in u6.deltas.parameters())
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert u6.verify_frozen_experts() == u6.frozen_experts_sha256
    assert sha256_frozen_experts(u6.model, include_shared=False) == u5_routed_sha
