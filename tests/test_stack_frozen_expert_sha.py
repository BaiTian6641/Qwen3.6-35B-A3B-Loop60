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


class _ToyNVFP4FusedExperts(torch.nn.Module):
    """Real buffer-backed NVFP4 fused experts (`uint8` packed + `float8_e4m3fn` group-16 scales)."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, *, group_size: int = 16) -> None:
        super().__init__()
        from qloop.model.quant_autograd import quantize_nvfp4_tensor

        self.num_experts = int(gate_up.shape[0])
        self.intermediate_size = int(down.shape[2])
        self.hidden_size = int(down.shape[1])
        self.group_size = int(group_size)
        self.global_scale_mode = "divisor"

        gu_p, gu_s, gu_gs = quantize_nvfp4_tensor(
            gate_up.detach(),
            group_size=self.group_size,
            global_scale_mode=self.global_scale_mode,
        )
        dn_p, dn_s, dn_gs = quantize_nvfp4_tensor(
            down.detach(),
            group_size=self.group_size,
            global_scale_mode=self.global_scale_mode,
        )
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
        import torch.nn.functional as F

        from qloop.model.quant_autograd import dequantize_nvfp4_tensor

        out = torch.zeros_like(hidden_states)
        for e in torch.unique(top_k_index).tolist():
            eid = int(e)
            tok, slot = (top_k_index == eid).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            gu = dequantize_nvfp4_tensor(
                self.gate_up_proj_packed[eid],
                self.gate_up_proj_scale[eid],
                self.gate_up_proj_global_scale,
                dtype=hidden_states.dtype,
                group_size=self.group_size,
                global_scale_mode=self.global_scale_mode,
            )
            dn = dequantize_nvfp4_tensor(
                self.down_proj_packed[eid],
                self.down_proj_scale[eid],
                self.down_proj_global_scale,
                dtype=hidden_states.dtype,
                group_size=self.group_size,
                global_scale_mode=self.global_scale_mode,
            )
            gate, up = F.linear(hidden_states[tok], gu).chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * up, dn)
            out.index_add_(0, tok, y * top_k_weights[tok, slot, None].to(hidden_states.dtype))
        return out


def _quantize_toy_experts_nvfp4(model: torch.nn.Module) -> None:
    for layer in model.model.layers:
        inner = getattr(layer, "inner", layer)
        exp = inner.mlp.experts
        inner.mlp.experts = _ToyNVFP4FusedExperts(exp.gate_up_proj, exp.down_proj, group_size=16)


@pytest.mark.parametrize(("rank", "alpha", "expected_scale"), [(8, 16.0, 2.0), (0, None, 1.0)])
def test_quantized_nvfp4_hot_expert_deltas_auto_attach_restore_and_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rank: int,
    alpha: float | None,
    expected_scale: float,
) -> None:
    """Quantized NVFP4 checkpoints auto-attach `HotExpertDeltas` across restore, `_load_arm_stack`, and Hub."""
    import json
    import logging

    import yaml

    import qloop.train.stack as stack_mod
    from qloop.eval.generate import _has_mounted_hot_deltas
    from qloop.eval.sprint2_audit import _load_arm_stack
    from qloop.hub import HubSyncManager, load_qloop_from_hub

    orig_load_model = stack_mod.load_model

    def _load_nvfp4_toy(mcfg: dict[str, Any]):
        model, tok, info = orig_load_model(mcfg)
        _quantize_toy_experts_nvfp4(model)
        return model, tok, info

    monkeypatch.setattr(stack_mod, "load_model", _load_nvfp4_toy)
    monkeypatch.setattr(logging.getLogger("qloop"), "propagate", True)

    expected_hot = {4: [0, 1, 2, 3], 6: [0, 2, 4, 6], 9: [1, 3, 5, 7], 11: [0, 5, 7]}
    n_hot = sum(len(v) for v in expected_hot.values())
    hm_path = tmp_path / f"hot_r{rank}.json"
    hm_path.write_text(json.dumps({str(k): v for k, v in expected_hot.items()}), encoding="utf-8")

    experts_cfg: dict[str, Any] = {"enabled": True, "hot_map_path": str(hm_path), "rank": rank}
    if alpha is not None:
        experts_cfg["alpha"] = alpha

    train_stack_cfg: dict[str, Any] = {
        "seed": 7,
        "stage": f"s6a_nvfp4_r{rank}",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(TOY_LOOP_CFG),
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": experts_cfg,
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_expert_deltas": True,
            "allowed_groups": ["loop_adapters", "expert_deltas"],
        },
    }

    # 1. Build trained NVFP4 stack (`per_pass_router=True` + non-zero `loop_adapters` + non-zero `HotExpertDeltas`)
    trained = build_stack(train_stack_cfg)
    assert trained.loop is not None and trained.deltas is not None
    assert trained.deltas.rank == rank
    assert trained.deltas.scale == pytest.approx(expected_scale)
    assert _has_mounted_hot_deltas(trained.model) is True
    sha_all_ref = trained.verify_frozen_experts()
    sha_routed_ref = sha256_frozen_experts(trained.model, include_shared=False)

    probe_ids = torch.randint(4, 90, (2, 10), generator=torch.Generator().manual_seed(13))
    gen = torch.Generator().manual_seed(41 + rank)
    with torch.no_grad():
        for name, p in trained.named_trainable.items():
            if name.startswith("loop_adapters."):
                p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.4)
        trained.loop.adapters.gates.fill_(0.35)

    # Capture unmodified (zero-delta) loop-only baseline logits at d=1 and d=2
    trained.model.eval()
    with torch.no_grad():
        trained.loop.set_active_passes(1)
        base_loop_d1 = trained.model(probe_ids).logits.detach().clone()
        trained.loop.set_active_passes(2)
        base_loop_d2 = trained.model(probe_ids).logits.detach().clone()

    # Now set strong non-zero hot-expert deltas so outputs move substantially at BOTH d=1 and d=2
    with torch.no_grad():
        for p in trained.deltas.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.35)

    with torch.no_grad():
        trained.loop.set_active_passes(1)
        trained_d1 = trained.model(probe_ids).logits.detach().clone()
        trained.loop.set_active_passes(2)
        trained_d2 = trained.model(probe_ids).logits.detach().clone()

    assert not torch.allclose(trained_d1, base_loop_d1, atol=1e-3)
    assert not torch.allclose(trained_d2, base_loop_d2, atol=1e-3)
    assert not torch.allclose(trained_d1, trained_d2, atol=1e-3)
    assert trained.verify_frozen_experts() == sha_all_ref
    assert sha256_frozen_experts(trained.model, include_shared=False) == sha_routed_ref

    trained_saved = trained.checkpoint_params()
    ed_keys = sorted(k for k in trained_saved if "expert_deltas.deltas." in k)
    assert ed_keys, "checkpoint must contain expert_deltas keys"
    ckpt_dir = tmp_path / f"s6a_nvfp4_ckpt_r{rank}"
    CheckpointManager(str(ckpt_dir), keep_last=1).save(
        step=100,
        params=trained_saved,
        optim_state=None,
        state={"stage": f"s6a_nvfp4_r{rank}", "stack": trained.describe()},
    )

    # 2. Path A: Direct `Stack.restore_checkpoint(..., strict=False)` with `experts.enabled = False`
    eval_cfg = {
        **train_stack_cfg,
        "experts": {"enabled": False},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": False,
            "train_expert_deltas": False,
        },
    }
    restored = build_stack(eval_cfg)
    assert restored.deltas is None
    assert _has_mounted_hot_deltas(restored.model) is False

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="qloop"):
        counts = restored.restore_checkpoint(
            trained_saved,
            strict=False,
            prior_stack_meta=trained.describe(),
        )
    assert not any("skipping fold of expert" in rec.message for rec in caplog.records)
    assert counts["folded_experts"] == 0
    assert counts["attached_experts"] == n_hot
    assert counts["passthrough"] == 0

    assert restored.deltas is not None and restored.deltas.attached
    assert restored.hot_map == expected_hot
    assert restored.deltas.rank == rank
    assert restored.deltas.scale == pytest.approx(expected_scale)
    assert all(not p.requires_grad for p in restored.deltas.parameters())
    assert _has_mounted_hot_deltas(restored.model) is True
    assert restored.verify_frozen_experts() == sha_all_ref
    assert sha256_frozen_experts(restored.model, include_shared=False) == sha_routed_ref

    desc = restored.describe()
    assert desc["hot_experts"] == {str(k): v for k, v in expected_hot.items()}
    assert desc["expert_delta_scale"] == pytest.approx(expected_scale)

    restored.model.eval()
    with torch.no_grad():
        restored.loop.set_active_passes(1)
        got_d1 = restored.model(probe_ids).logits.detach().clone()
        restored.loop.set_active_passes(2)
        got_d2 = restored.model(probe_ids).logits.detach().clone()
    torch.testing.assert_close(got_d1, trained_d1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_d2, trained_d2, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(got_d1, base_loop_d1, atol=1e-3)
    assert not torch.allclose(got_d2, base_loop_d2, atol=1e-3)

    # Re-save preserves all carried expert_deltas keys cleanly and idempotent re-restore works
    resaved = restored.checkpoint_params()
    for k in ed_keys:
        assert k in resaved
        assert torch.equal(resaved[k].cpu(), trained_saved[k].cpu())
    counts_again = restored.restore_checkpoint(resaved, strict=False, prior_stack_meta=restored.describe())
    assert counts_again["attached_experts"] == 0
    assert counts_again["folded_experts"] == 0
    assert counts_again["passthrough"] == 0
    with torch.no_grad():
        restored.loop.set_active_passes(2)
        torch.testing.assert_close(restored.model(probe_ids).logits, trained_d2, rtol=1e-6, atol=1e-6)

    # 3. Path B: `sprint2_audit._load_arm_stack(...)` (forces `cfg_dict["experts"]["enabled"] = False`)
    yaml_path = tmp_path / f"s6a_nvfp4_r{rank}.yaml"
    yaml_path.write_text(yaml.safe_dump(train_stack_cfg, sort_keys=False), encoding="utf-8")
    eval_stack, _label = _load_arm_stack(
        {"name": f"s6a_nvfp4_r{rank}", "config": str(yaml_path), "checkpoint": str(ckpt_dir)}
    )
    assert eval_stack.deltas is not None and eval_stack.deltas.attached
    assert eval_stack.hot_map == expected_hot
    assert eval_stack.deltas.rank == rank
    assert eval_stack.deltas.scale == pytest.approx(expected_scale)
    assert _has_mounted_hot_deltas(eval_stack.model) is True
    assert sha256_frozen_experts(eval_stack.model, include_shared=False) == sha_routed_ref
    with torch.no_grad():
        eval_stack.loop.set_active_passes(1)
        arm_d1 = eval_stack.model(probe_ids).logits.detach().clone()
        eval_stack.loop.set_active_passes(2)
        arm_d2 = eval_stack.model(probe_ids).logits.detach().clone()
    torch.testing.assert_close(arm_d1, trained_d1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(arm_d2, trained_d2, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(arm_d2, base_loop_d2, atol=1e-3)
    arm_resaved = eval_stack.checkpoint_params()
    assert all(k in arm_resaved for k in ed_keys)

    # 4. Path C: `hub.load_qloop_from_hub(...)` (also forces `raw_cfg["experts"] = {"enabled": False}`)
    class _MemHubApi:
        def __init__(self) -> None:
            self.files: dict[tuple[str, str], bytes] = {}

        def create_repo(self, *args: Any, **kwargs: Any) -> None:
            return None

        def list_repo_files(self, repo_id: str, repo_type: str = "model") -> list[str]:
            return sorted(p for (rid, p) in self.files if rid == repo_id)

        def commit_bundle(self, repo_id: str, additions: list[tuple[str, str | bytes]], commit_message: str) -> str:
            for repo_path, src in additions:
                if isinstance(src, (bytes, bytearray)):
                    self.files[(repo_id, repo_path)] = bytes(src)
                else:
                    self.files[(repo_id, repo_path)] = Path(src).read_bytes()
            return "deadbeef0001"

        def download_file(self, repo_id: str, path_in_repo: str, dst_path: str) -> bool:
            key = (repo_id, path_in_repo)
            if key not in self.files:
                return False
            Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
            Path(dst_path).write_bytes(self.files[key])
            return True

    hub_api = _MemHubApi()
    repo_id = "org/toy-nvfp4-esft"
    hub = HubSyncManager(repo_id=repo_id, private=False, api=hub_api)
    step_dir = ckpt_dir / "checkpoints" / "step_0000100"
    hub.push_checkpoint(
        stage_name=f"s6a_nvfp4_r{rank}",
        ckpt_dir=str(step_dir),
        completed=True,
        target_steps=100,
        config_dict=train_stack_cfg,
    )
    hub_stack = load_qloop_from_hub(repo_id, stage_name=f"s6a_nvfp4_r{rank}", strict=False, api=hub_api)
    assert hub_stack.deltas is not None and hub_stack.deltas.attached
    assert hub_stack.hot_map == expected_hot
    assert hub_stack.deltas.rank == rank
    assert hub_stack.deltas.scale == pytest.approx(expected_scale)
    assert _has_mounted_hot_deltas(hub_stack.model) is True
    assert sha256_frozen_experts(hub_stack.model, include_shared=False) == sha_routed_ref
    with torch.no_grad():
        hub_stack.loop.set_active_passes(1)
        hub_d1 = hub_stack.model(probe_ids).logits.detach().clone()
        hub_stack.loop.set_active_passes(2)
        hub_d2 = hub_stack.model(probe_ids).logits.detach().clone()
    torch.testing.assert_close(hub_d1, trained_d1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(hub_d2, trained_d2, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("rank", "alpha"), [(8, 16.0), (0, None)])
def test_float_base_hot_expert_deltas_still_fold_without_attaching(
    tmp_path: Path,
    rank: int,
    alpha: float | None,
) -> None:
    """Float base models continue to fold `expert_deltas` zero-overhead in-place (`deltas` stays `None`)."""
    import json

    from qloop.eval.generate import _has_mounted_hot_deltas

    hot = {4: [0, 2], 9: [1, 5]}
    n_hot = sum(len(v) for v in hot.values())
    hm_path = tmp_path / f"float_hot_r{rank}.json"
    hm_path.write_text(json.dumps({str(k): v for k, v in hot.items()}), encoding="utf-8")

    experts_cfg: dict[str, Any] = {"enabled": True, "hot_map_path": str(hm_path), "rank": rank}
    if alpha is not None:
        experts_cfg["alpha"] = alpha

    base_cfg: dict[str, Any] = {
        "seed": 7,
        "stage": f"float_esft_r{rank}",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(TOY_LOOP_CFG),
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": experts_cfg,
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_expert_deltas": True,
            "allowed_groups": ["loop_adapters", "expert_deltas"],
        },
    }
    trained = build_stack(base_cfg)
    assert trained.loop is not None and trained.deltas is not None
    gen = torch.Generator().manual_seed(73 + rank)
    with torch.no_grad():
        for p in trained.named_trainable.values():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.25)
        trained.loop.adapters.gates.fill_(0.3)

    probe_ids = torch.randint(4, 90, (2, 10), generator=torch.Generator().manual_seed(19))
    trained.model.eval()
    with torch.no_grad():
        trained.loop.set_active_passes(1)
        ref_d1 = trained.model(probe_ids).logits.detach().clone()
        trained.loop.set_active_passes(2)
        ref_d2 = trained.model(probe_ids).logits.detach().clone()

    saved = trained.checkpoint_params()
    folded_stack = build_stack(
        {
            **base_cfg,
            "experts": {"enabled": False},
            "train": {
                "sha256_frozen_experts": True,
                "trainable": [],
                "train_loop_adapters": False,
                "train_expert_deltas": False,
            },
        }
    )
    routed_before = folded_stack.frozen_routed_experts_sha256
    counts = folded_stack.restore_checkpoint(saved, strict=False, prior_stack_meta=trained.describe())
    assert counts["folded_experts"] == n_hot
    assert counts["attached_experts"] == 0
    assert folded_stack.deltas is None
    assert _has_mounted_hot_deltas(folded_stack.model) is False
    assert folded_stack.frozen_routed_experts_sha256 != routed_before
    assert folded_stack.verify_frozen_experts() == folded_stack.frozen_experts_sha256

    folded_stack.model.eval()
    with torch.no_grad():
        folded_stack.loop.set_active_passes(1)
        got_d1 = folded_stack.model(probe_ids).logits.detach().clone()
        folded_stack.loop.set_active_passes(2)
        got_d2 = folded_stack.model(probe_ids).logits.detach().clone()
    torch.testing.assert_close(got_d1, ref_d1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_d2, ref_d2, rtol=1e-5, atol=1e-5)


def test_restore_checkpoint_expert_deltas_error_atomicity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed `expert_deltas` restores leave zero leaked hooks, `deltas is None`, and unpolluted `passthrough`."""
    import json

    import qloop.train.stack as stack_mod
    from qloop.eval.generate import _has_mounted_hot_deltas
    from qloop.model.experts import physical_layers

    def _hook_snapshot(model: torch.nn.Module, text_model: torch.nn.Module) -> dict[str, Any]:
        phys, _, _ = physical_layers(model)
        return {
            "tm_pre": len(text_model._forward_pre_hooks),
            "gate_fwd": {idx: len(lyr.mlp.gate._forward_hooks) for idx, lyr in phys},
            "mlp_pre": {idx: len(lyr.mlp._forward_pre_hooks) for idx, lyr in phys},
            "mlp_fwd": {idx: len(lyr.mlp._forward_hooks) for idx, lyr in phys},
        }

    hot = {4: [0, 2], 9: [1]}
    n_hot = sum(len(v) for v in hot.values())
    hm_path = tmp_path / "atomicity_hot.json"
    hm_path.write_text(json.dumps({str(k): v for k, v in hot.items()}), encoding="utf-8")

    train_cfg: dict[str, Any] = {
        "seed": 7,
        "stage": "atomicity_esft",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 7}},
        "loop": dict(TOY_LOOP_CFG),
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": {"enabled": True, "hot_map_path": str(hm_path), "rank": 8, "alpha": 16.0},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_expert_deltas": True,
            "allowed_groups": ["loop_adapters", "expert_deltas"],
        },
    }
    eval_cfg: dict[str, Any] = {
        **train_cfg,
        "experts": {"enabled": False},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": False,
            "train_expert_deltas": False,
        },
    }

    # 1. Float base model: partial expert_deltas must raise and NOT attach or mutate base experts
    float_trained = build_stack(train_cfg)
    with torch.no_grad():
        g_fl = torch.Generator().manual_seed(101)
        for p in float_trained.named_trainable.values():
            p.add_(torch.randn(p.shape, generator=g_fl, dtype=p.dtype) * 0.2)
    float_good = float_trained.checkpoint_params()
    float_meta = float_trained.describe()

    float_dst = build_stack(eval_cfg)
    float_sha_before = float_dst.verify_frozen_experts()
    float_hooks_before = _hook_snapshot(float_dst.model, float_dst.parts.text_model)
    sentinel = torch.tensor([1.0, 2.0])
    float_dst.passthrough_tensors["unrelated.sentinel"] = sentinel

    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        float_dst.restore_checkpoint(
            {"model.expert_deltas.deltas.L4.gate_up_B.0": torch.randn(32, 8)},
            strict=False,
        )
    assert float_dst.deltas is None
    assert not hasattr(float_dst.parts.text_model, "expert_deltas")
    assert _has_mounted_hot_deltas(float_dst.model) is False
    assert _hook_snapshot(float_dst.model, float_dst.parts.text_model) == float_hooks_before
    assert list(float_dst.passthrough_tensors.keys()) == ["unrelated.sentinel"]
    assert float_dst.verify_frozen_experts() == float_sha_before

    # Subsequent valid restore on the same float stack folds cleanly without attaching
    fl_counts = float_dst.restore_checkpoint(float_good, strict=False, prior_stack_meta=float_meta)
    assert fl_counts["folded_experts"] == n_hot
    assert fl_counts["attached_experts"] == 0
    assert float_dst.deltas is None

    # 2. Quantized NVFP4 stack: partial, duplicate, mixed-rank, and shape-mismatch restores roll back cleanly
    orig_load_model = stack_mod.load_model

    def _load_nvfp4_toy(mcfg: dict[str, Any]):
        model, tok, info = orig_load_model(mcfg)
        _quantize_toy_experts_nvfp4(model)
        return model, tok, info

    monkeypatch.setattr(stack_mod, "load_model", _load_nvfp4_toy)

    q_trained = build_stack(train_cfg)
    gen = torch.Generator().manual_seed(202)
    with torch.no_grad():
        for p in q_trained.named_trainable.values():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.25)
        q_trained.loop.adapters.gates.fill_(0.3)
    q_good = q_trained.checkpoint_params()
    q_meta = q_trained.describe()
    probe_ids = torch.randint(4, 90, (2, 10), generator=torch.Generator().manual_seed(23))
    q_trained.model.eval()
    with torch.no_grad():
        q_trained.loop.set_active_passes(1)
        ref_d1 = q_trained.model(probe_ids).logits.detach().clone()
        q_trained.loop.set_active_passes(2)
        ref_d2 = q_trained.model(probe_ids).logits.detach().clone()

    q_dst = build_stack(eval_cfg)
    q_sha_before = q_dst.verify_frozen_experts()
    q_hooks_before = _hook_snapshot(q_dst.model, q_dst.parts.text_model)
    q_dst.passthrough_tensors["unrelated.sentinel"] = sentinel

    # (a) Partial low-rank (`gate_up_B` without `gate_up_A`, and `gate_up_A` without `gate_up_B`)
    bad_partial_b = {k: v for k, v in q_good.items() if not k.endswith("L4.gate_up_A.0")}
    bad_partial_a = {k: v for k, v in q_good.items() if not k.endswith("L4.gate_up_B.0")}
    # (b) Partial full-rank (`gate_up` without `down`)
    bad_partial_full = {"model.expert_deltas.deltas.L4.gate_up.0": torch.randn(32, 32)}
    # (c) Duplicate `(layer, expert, part)` with distinct prefix
    bad_dup = {**q_good, "expert_deltas.deltas.L4.gate_up_A.0": torch.randn(8, 32)}
    # (d) Mixed ranks (add rank-4 entry alongside rank-8)
    bad_mixed = {
        **q_good,
        "model.expert_deltas.deltas.L6.gate_up_A.0": torch.randn(4, 32),
        "model.expert_deltas.deltas.L6.gate_up_B.0": torch.randn(32, 4),
        "model.expert_deltas.deltas.L6.down_A.0": torch.randn(4, 16),
        "model.expert_deltas.deltas.L6.down_B.0": torch.randn(32, 4),
    }
    # (e) Shape mismatch on a complete rank-8 checkpoint (wrong hidden dim)
    bad_shape = dict(q_good)
    bad_key = next(k for k in q_good if k.endswith("L4.gate_up_A.0"))
    bad_shape[bad_key] = torch.randn(8, 99)

    for payload, exc_cls, match in (
        (bad_partial_b, ValueError, "incomplete expert_deltas"),
        (bad_partial_a, ValueError, "incomplete expert_deltas"),
        (bad_partial_full, ValueError, "incomplete expert_deltas"),
        (bad_dup, ValueError, "duplicate expert_deltas key"),
        (bad_mixed, ValueError, "mixed expert_deltas ranks"),
        (bad_shape, RuntimeError, "shape mismatch"),
    ):
        with pytest.raises(exc_cls, match=match):
            q_dst.restore_checkpoint(payload, strict=False, prior_stack_meta=q_meta)
        assert q_dst.deltas is None
        assert not hasattr(q_dst.parts.text_model, "expert_deltas")
        assert _has_mounted_hot_deltas(q_dst.model) is False
        assert _hook_snapshot(q_dst.model, q_dst.parts.text_model) == q_hooks_before
        assert list(q_dst.passthrough_tensors.keys()) == ["unrelated.sentinel"]
        assert q_dst.verify_frozen_experts() == q_sha_before

    # After all failed restores, a valid restore on the EXACT SAME Stack succeeds cleanly!
    ok_counts = q_dst.restore_checkpoint(q_good, strict=False, prior_stack_meta=q_meta)
    assert ok_counts["folded_experts"] == 0
    assert ok_counts["attached_experts"] == n_hot
    assert ok_counts["passthrough"] == 1
    assert list(q_dst.passthrough_tensors.keys()) == ["unrelated.sentinel"]
    assert q_dst.deltas is not None and q_dst.deltas.attached
    assert q_dst.hot_map == hot
    assert q_dst.deltas.rank == 8
    assert q_dst.deltas.scale == pytest.approx(2.0)
    assert _has_mounted_hot_deltas(q_dst.model) is True
    assert q_dst.verify_frozen_experts() == q_sha_before
    q_dst.model.eval()
    with torch.no_grad():
        q_dst.loop.set_active_passes(1)
        torch.testing.assert_close(q_dst.model(probe_ids).logits, ref_d1, rtol=1e-6, atol=1e-6)
        q_dst.loop.set_active_passes(2)
        torch.testing.assert_close(q_dst.model(probe_ids).logits, ref_d2, rtol=1e-6, atol=1e-6)
