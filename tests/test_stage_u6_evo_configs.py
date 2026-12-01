"""Offline validation and end-to-end checkpoint-carry tests for Stage U6 (`Qwen3.6-35B-A3B-Loop64-Evo`).

Covers:
  1. Production YAML hygiene & schema validation for both Phase 6A (`s6a_fuse_a_evo_esft_sft.yaml`) and
     Phase 6B (`s6b_fuse_a_evo_esft_guard_rl.yaml`): explicit `96 GB GDDR7 ECC`, ZERO forbidden memory-type
     acronyms, ZERO `opus46_*` sources, exact data/task weights summing to 1.0, full 14-group Nov-2026
     13-gram decontamination, partial ESFT core hot-expert unfreeze (`192 / 10,240 = 1.88%`), `GUARD Soft-HURT`,
     and `sha256_frozen_experts: true`.
  2. End-to-end toy `build_stack` + `CheckpointManager` carry pipeline (`Stage U1 -> Phase 6A -> Phase 6B`)
     under full activation checkpointing (`checkpoint=True, checkpoint_every=1, checkpoint_coda=True`):
     Step-0 `torch.equal` bit-identity, `sha256_frozen_experts` invariance, `expert_deltas`-only vs
     `[expert_deltas, loop_adapters]` trainability, `resolve_slap_target_params`, and differential `lr_mult`
     via `build_param_groups`.
  3. End-to-end `GRPOTrainer` Phase 6B `init_from` warm-start from a Phase 6A checkpoint with
     `kl_ref_mode="init_weights"`, surgical SI-RSI SLAP over `[expert_deltas, loop_adapters]`, and
     intact `sha256_frozen_experts`.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from qloop.config import load_config
from qloop.data.mixture import resolve_source_spec
from qloop.data.registry import eval_specs_for_group
from qloop.debug import setup_run
from qloop.eval.generate import _has_mounted_hot_deltas
from qloop.model.experts import param_group_of, scan_router_affinity
from qloop.model.gdn2 import GDN2Config
from qloop.model.hssd import HSSDConfig
from qloop.model.loop import LoopSpec, build_schedule, sha256_frozen_experts
from qloop.model.lsa import LSAConfig
from qloop.train.checkpoint import CheckpointManager
from qloop.train.optim import FusedStepOptimizer, WarmupCosine, build_param_groups
from qloop.train.rl import GRPOTrainer, _Seq
from qloop.train.sirsi import SIRSIConfig, resolve_slap_target_params
from qloop.train.stack import build_stack

ROOT = Path(__file__).resolve().parents[1]
QWEN_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
FORBIDDEN_MEM_RE = re.compile(r"\b" + "H" + "BM" + r"\b", flags=re.IGNORECASE)

EXPECTED_DECONTAM_GROUPS = [
    "aime_2026",
    "hmmt_2026",
    "apex_math",
    "gpqa",
    "hle",
    "livecodebench",
    "terminal_bench",
    "hfe",
    "human_presence",
    "mmlu_pro",
    "frames",
    "browsecomp",
    "arc_agi_2",
    "kernelbench",
]


def _assert_common_u6_architecture(cfg: Any, s5_cfg: Any) -> None:
    assert cfg.model.name == "unsloth/Qwen3.6-35B-A3B-NVFP4"
    assert int(cfg.model.yarn_target_len) == 1048576

    # Loop / GDN-2 / HSSD / D-LSA / BPTT / D1-LoRA / Engram alignment with Stage U5
    assert cfg.loop.to_dict() == s5_cfg.loop.to_dict()
    assert cfg.loop.enabled is True
    assert int(cfg.loop.prelude_end) == 12
    assert int(cfg.loop.core_end) == 36
    assert int(cfg.loop.num_passes) == 2
    assert int(cfg.loop.target_virtual_layers) == 64
    assert cfg.loop.kv_share is True
    assert cfg.loop.checkpoint is True
    assert int(cfg.loop.checkpoint_every) == 1
    assert cfg.loop.checkpoint_coda is True
    assert list(cfg.loop.train_pass_probs) == [0.0, 1.0]

    loop_spec = LoopSpec.from_dict(cfg.loop.to_dict())
    assert loop_spec.validate(QWEN_TYPES) == []
    assert len(build_schedule(loop_spec, QWEN_TYPES)) == 64

    assert cfg.gdn2.to_dict() == s5_cfg.gdn2.to_dict()
    GDN2Config.from_dict(cfg.gdn2.to_dict()).validate()
    assert cfg.gdn2.enabled is True
    assert cfg.gdn2.qed_enabled is False
    assert float(cfg.gdn2.neg_eigval_max_boost) == pytest.approx(0.0)

    assert cfg.hssd.enabled is False
    HSSDConfig.from_dict(cfg.hssd.to_dict()).validate()

    assert cfg.lsa.to_dict() == s5_cfg.lsa.to_dict()
    LSAConfig.from_dict(cfg.lsa.to_dict()).validate()
    assert cfg.lsa.enabled is True
    assert cfg.lsa.mode == "sparse"
    assert int(cfg.lsa.num_query_passes) == 1

    assert cfg.bptt.enabled is False
    assert cfg.d1_lora.enabled is False
    assert cfg.engram.enabled is False

    # Partial ESFT core hot-expert unfreeze: [12, 36) x 8 = 192 / 10,240 (1.88%)
    assert cfg.experts.enabled is True
    assert cfg.experts.stats_path == "runs/s0_probe/esft_stats.json"
    assert cfg.experts.by == "affinity"
    assert cfg.experts.per_pass == "union"
    assert int(cfg.experts.per_layer_k) == 8
    assert int(cfg.experts.layer_min) == 12
    assert int(cfg.experts.layer_max) == 36
    assert int(cfg.experts.rank) == 64
    assert int(cfg.experts.alpha) == 128
    n_selected = (int(cfg.experts.layer_max) - int(cfg.experts.layer_min)) * int(cfg.experts.per_layer_k)
    assert n_selected == 192
    assert n_selected / (40 * 256) == pytest.approx(0.01875)

    assert cfg.train.sha256_frozen_experts is True
    assert int(cfg.eval_quick.n_batches) == 8
    assert list(cfg.eval_quick.depths) == [1, 2]


def test_stage_u6_s6a_esft_sft_config_hygiene_and_schema() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s6a_fuse_a_evo_esft_sft.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert not FORBIDDEN_MEM_RE.search(raw), "forbidden memory-type string in s6a_fuse_a_evo_esft_sft.yaml"
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s6a_fuse_a_evo_esft_sft.yaml"
    assert "96 GB GDDR7 ECC" in raw
    assert "NVIDIA RTX PRO 6000 Blackwell" in raw
    assert "sm_120" in raw

    cfg = load_config(str(cfg_path))
    s5_cfg = load_config(str(ROOT / "configs" / "stages" / "s5_fuse_a_engram_guard_g4.yaml"))

    assert cfg.stage == "s6a_fuse_a_evo_esft_sft"
    assert cfg.stage_type == "lm"
    assert cfg.run.name == "s6a_fuse_a_evo_esft_sft"
    _assert_common_u6_architecture(cfg, s5_cfg)

    # Phase 6A trainability: strictly `expert_deltas` only
    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert int(cfg.train.steps) == 100
    assert int(cfg.train.micro_batch) == 1
    assert int(cfg.train.grad_accum) == 8
    assert int(cfg.train.prefetch_batches) == 16
    assert int(cfg.train.log_every) == 5
    assert int(cfg.train.ckpt_every) == 50
    assert int(cfg.train.eval_every) == 50
    assert list(cfg.train.trainable) == []
    assert cfg.train.train_expert_deltas is True
    assert cfg.train.train_loop_adapters is False
    assert cfg.train.train_hssd is False
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_d1_lora is False
    assert cfg.train.train_engram is False
    assert list(cfg.train.allowed_groups) == ["expert_deltas"]
    assert dict(cfg.train.aux_weights) == {}

    assert float(cfg.train.optim.lr) == pytest.approx(1.0e-4)
    assert float(cfg.train.optim.weight_decay) == pytest.approx(0.01)
    assert int(cfg.train.optim.warmup_steps) == 15
    assert cfg.train.optim.fused is False
    assert float(cfg.train.optim.max_grad_norm) == pytest.approx(1.0)
    assert dict(cfg.train.optim.lr_mult) == {"expert_deltas": pytest.approx(1.0)}

    # Clean-room data mixture + 14-group Nov-2026 13-gram decontamination
    assert int(cfg.data.seq_len) == 8192
    assert cfg.data.respect_doc_boundaries is True
    assert int(cfg.data.holdout_mod) == 100
    assert int(cfg.data.holdout_eval_buckets) == 2

    sources = list(cfg.data.sources)
    src_weights = {s["name"]: float(s["weight"]) for s in sources}
    assert src_weights == {
        "openthoughts3": pytest.approx(0.35),
        "nemotron_post": pytest.approx(0.25),
        "loop64_fable_sirsi": pytest.approx(0.20),
        "aya_human_zh_en": pytest.approx(0.15),
        "finepdfs_mix": pytest.approx(0.05),
    }
    assert math.isclose(sum(src_weights.values()), 1.0, abs_tol=1e-9)
    assert not any("opus46" in name.lower() for name in src_weights)
    for src in sources:
        spec = resolve_source_spec(dict(src))
        assert spec.role in ("sft", "pretrain")
        assert "opus46" not in spec.hf_id.lower()

    assert len(EXPECTED_DECONTAM_GROUPS) == 14
    assert cfg.data.decontaminate.enabled is True
    assert int(cfg.data.decontaminate.ngram) == 13
    assert cfg.data.decontaminate.on_missing == "warn"
    assert list(cfg.data.decontaminate.groups) == EXPECTED_DECONTAM_GROUPS
    for group in EXPECTED_DECONTAM_GROUPS:
        assert eval_specs_for_group(group), f"missing eval specs for decontamination group {group!r}"


def test_stage_u6_s6b_evo_guard_rl_config_hygiene_and_schema() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s6b_fuse_a_evo_esft_guard_rl.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert not FORBIDDEN_MEM_RE.search(raw), "forbidden memory-type string in s6b_fuse_a_evo_esft_guard_rl.yaml"
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s6b_fuse_a_evo_esft_guard_rl.yaml"
    assert "96 GB GDDR7 ECC" in raw
    assert "NVIDIA RTX PRO 6000 Blackwell" in raw
    assert "sm_120" in raw

    cfg = load_config(str(cfg_path))
    s5_cfg = load_config(str(ROOT / "configs" / "stages" / "s5_fuse_a_engram_guard_g4.yaml"))
    s4_cfg = load_config(str(ROOT / "configs" / "stages" / "s4_fuse_a_d2_rl_v2.yaml"))

    assert cfg.stage == "s6b_fuse_a_evo_esft_guard_rl"
    assert cfg.stage_type == "rl"
    assert cfg.run.name == "s6b_fuse_a_evo_esft_guard_rl"
    _assert_common_u6_architecture(cfg, s5_cfg)

    # Phase 6B trainability: joint `expert_deltas` + `loop_adapters` with differential LRs
    assert cfg.train.init_from == "runs/s6a_fuse_a_evo_esft_sft"
    assert int(cfg.train.steps) == 45
    assert int(cfg.train.ckpt_every) == 5
    assert list(cfg.train.trainable) == []
    assert cfg.train.train_expert_deltas is True
    assert cfg.train.train_loop_adapters is True
    assert cfg.train.train_hssd is False
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_d1_lora is False
    assert cfg.train.train_engram is False
    assert list(cfg.train.allowed_groups) == ["expert_deltas", "loop_adapters"]
    assert float(cfg.train.aux_weights.loop_aux) == pytest.approx(1.0)
    assert float(cfg.train.aux_weights.lsa_kl) == pytest.approx(0.0)

    assert float(cfg.train.optim.lr) == pytest.approx(2.0e-5)
    assert float(cfg.train.optim.weight_decay) == pytest.approx(0.01)
    assert int(cfg.train.optim.warmup_steps) == 5
    assert cfg.train.optim.fused is False
    assert float(cfg.train.optim.max_grad_norm) == pytest.approx(0.5)
    assert float(cfg.train.optim.max_grad_norm_per_param) == pytest.approx(0.5)
    assert list(cfg.train.optim.no_decay_patterns) == [
        r"loop_adapters\.gates$",
        r"\.gamma$",
        r"\.s_null_raw$",
    ]
    assert dict(cfg.train.optim.lr_mult) == {
        "expert_deltas": pytest.approx(2.0),
        "loop_adapters": pytest.approx(0.5),
    }

    # RL geometry, GSPO + Dr. GRPO, KL anchor, overlong, SI-RSI, and GUARD Soft-HURT gate
    assert cfg.rl.enable_thinking is False
    tasks = list(cfg.rl.tasks)
    assert len(tasks) == 2
    assert math.isclose(sum(float(t["weight"]) for t in tasks), 1.0, abs_tol=1e-9)
    by_task = {t["name"]: t for t in tasks}
    assert set(by_task) == {"dapo_math", "supergpqa"}
    assert by_task["dapo_math"]["source"] == "hf"
    assert by_task["dapo_math"]["hf_id"] == "BytedTsinghua-SIA/DAPO-Math-17k"
    assert by_task["dapo_math"]["split"] == "train"
    assert by_task["dapo_math"]["prompt_field"] == "prompt"
    assert by_task["dapo_math"]["answer_field"] == "reward_model.ground_truth"
    assert by_task["dapo_math"]["verifier"] == "scorer:math"
    assert float(by_task["dapo_math"]["weight"]) == pytest.approx(0.55)
    assert by_task["supergpqa"]["source"] == "registry"
    assert by_task["supergpqa"]["verifier"] == "scorer:mcq"
    assert float(by_task["supergpqa"]["weight"]) == pytest.approx(0.45)

    assert int(cfg.rl.group_size) == 4
    assert int(cfg.rl.prompts_per_step) == 4
    assert cfg.rl.unpadded_batched_decode is True
    assert cfg.rl.use_cuda_graphs is True
    assert int(cfg.rl.max_new_tokens) == 2048
    assert float(cfg.rl.temperature) == pytest.approx(1.0)
    assert float(cfg.rl.top_p) == pytest.approx(1.0)
    assert int(cfg.rl.micro_batch_seqs) == 1
    assert int(cfg.rl.logprob_chunk_size) == 512
    assert float(cfg.rl.clip_low) == pytest.approx(0.2)
    assert float(cfg.rl.clip_high) == pytest.approx(0.28)
    assert cfg.rl.adv_norm == "mean"
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.record_rollout_logprobs is True
    assert int(cfg.rl.ppo_epochs) == 1
    assert float(cfg.rl.kl_coef) == pytest.approx(0.01)
    assert cfg.rl.kl_ref_mode == "init_weights"
    assert int(cfg.rl.rollout_depth) == 2
    assert float(cfg.rl.entropy_floor_frac) == pytest.approx(0.6)
    assert float(cfg.rl.temperature_max) == pytest.approx(1.3)
    assert cfg.rl.overlong.to_dict() == s4_cfg.rl.overlong.to_dict()
    assert int(cfg.rl.verifier_workers) == 8
    assert dict(cfg.rl.teacher) == {}

    # SI-RSI matches s4_fuse_a_d2_rl_v2 except slap_target_groups = [expert_deltas, loop_adapters]
    s4_sirsi = s4_cfg.rl.sirsi.to_dict()
    s6b_sirsi = cfg.rl.sirsi.to_dict()
    assert s6b_sirsi["slap_target_groups"] == ["expert_deltas", "loop_adapters"]
    assert {k: v for k, v in s6b_sirsi.items() if k != "slap_target_groups"} == {
        k: v for k, v in s4_sirsi.items() if k != "slap_target_groups"
    }
    parsed_sirsi = SIRSIConfig.from_dict(s6b_sirsi)
    assert parsed_sirsi.enabled is True
    assert list(parsed_sirsi.slap_target_groups) == ["expert_deltas", "loop_adapters"]

    # GUARD Soft-HURT gate
    assert cfg.rl.gate.mode == "soft_hurt"
    assert cfg.rl.gate.eval_at_step_0 is True
    assert float(cfg.rl.gate.lambda_hurt) == pytest.approx(2.0)
    assert float(cfg.rl.gate.max_hurt_frac) == pytest.approx(0.05)
    assert float(cfg.rl.gate.max_bench_drop) == pytest.approx(0.025)
    assert int(cfg.rl.gate.every) == 15
    assert int(cfg.rl.gate.depth) == 2
    assert float(cfg.rl.gate.min_delta) == pytest.approx(0.0)
    assert float(cfg.rl.gate.max_len_growth) == pytest.approx(1.5)
    assert cfg.rl.gate.rollback is True
    benches = list(cfg.rl.gate.benchmarks)
    assert [b["name"] for b in benches] == ["aime_2026", "gpqa_diamond"]
    assert math.isclose(sum(float(b["weight"]) for b in benches), 1.0, abs_tol=1e-9)
    assert int(benches[0]["limit"]) == 30 and int(benches[0]["max_new_tokens"]) == 2048
    assert int(benches[1]["limit"]) == 50 and int(benches[1]["max_new_tokens"]) == 1024


def _base_toy_arch() -> dict[str, Any]:
    return {
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 2026}},
        "loop": {
            "enabled": True,
            "prelude_end": 4,
            "core_end": 12,
            "num_passes": 2,
            "target_virtual_layers": 24,
            "kv_share": True,
            "bridge_init": [0.05, 0.80, 0.15],
            "bridge_rank": 8,
            "bridge_mode": "subspace",
            "bridge_up_std": 0.01,
            "bridge_drop_raw_h_prev": True,
            "bridge_rms_preserve": True,
            "bridge_anchor_max_start": 0.40,
            "bridge_anchor_max_end": 0.40,
            "bridge_anchor_anneal_frac": 0.60,
            "bridge_anchor_aux_weight": 0.05,
            "gate_mode": "softplus_floor",
            "gate_floor_start": 0.02,
            "gate_floor_end": 0.02,
            "gate_floor_anneal_frac": 0.50,
            "gate_init": -2.0,
            "capture_pass_hiddens": False,
            "attn_adapter_rank": 4,
            "step_embedding": True,
            "per_pass_router": True,
            "router_adapter_rank": 4,
            "router_repel_init": 0.0,
            "router_diversity_weight": 0.0,
            "mor": False,
            "write_mask": True,
            "checkpoint": True,
            "checkpoint_every": 1,
            "checkpoint_coda": True,
            "train_pass_probs": [0.0, 1.0],
        },
        "gdn2": {
            "enabled": True,
            "rank": 4,
            "chunk_size": 16,
            "checkpoint_segments": False,
            "fla_segment_len": 0,
            "decay_log_min": -3.0,
            "decay_log_max": 0.5,
            "qed_enabled": False,
            "neg_eigval_max_boost": 0.0,
            "backend": "pytorch",
        },
        "hssd": {"enabled": False},
        "lsa": {
            "enabled": True,
            "mode": "sparse",
            "compact_active_slots": True,
            "max_selected_keys": 32,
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
            "search": "flat",
            "temperature": 0.1,
            "query_chunk": 16,
        },
        "d1_lora": {"enabled": False},
        "engram": {"enabled": False},
    }


def test_stage_u6_toy_stack_carry_u1_to_s6a_to_s6b_e2e(tmp_path: Path) -> None:
    """End-to-end `Stage U1 -> s6a -> s6b` checkpoint carry, bit-identity, SLAP targeting, and `lr_mult`."""
    torch.manual_seed(2026)
    probe_ids = torch.randint(4, 90, (2, 12), generator=torch.Generator().manual_seed(17))
    s6b_prod_cfg = load_config(str(ROOT / "configs" / "stages" / "s6b_fuse_a_evo_esft_guard_rl.yaml"))

    # ------------------------------------------------------------------ 1. Stage U1-like stack
    u1_cfg: dict[str, Any] = {
        **_base_toy_arch(),
        "stage": "s2_v4_opt_ab_loop_unlock_v2_toy",
        "experts": {"enabled": False},
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_gdn2": False,
            "train_lsa": False,
            "train_hssd": False,
            "allowed_groups": ["loop_adapters"],
        },
    }
    st_u1 = build_stack(u1_cfg)
    assert st_u1.loop is not None and st_u1.gdn2 is not None and st_u1.lsa is not None and st_u1.deltas is None
    assert not _has_mounted_hot_deltas(st_u1.model)
    assert st_u1.named_trainable and all(param_group_of(n) == "loop_adapters" for n in st_u1.named_trainable)

    # Perturb Stage U1 loop_adapters so restoring them measurably alters d=2 logits
    with torch.no_grad():
        for idx, k in enumerate(sorted(st_u1.named_trainable)):
            st_u1.named_trainable[k].add_(0.04 * ((idx % 4) + 1))

    u1_sha_all = st_u1.verify_frozen_experts()
    u1_sha_routed = sha256_frozen_experts(st_u1.model, include_shared=False)

    st_u1.model.eval()
    with torch.no_grad():
        st_u1.loop.set_active_passes(1)
        u1_logits_d1 = st_u1.model(input_ids=probe_ids).logits.detach().clone()
        st_u1.loop.set_active_passes(2)
        u1_logits_d2 = st_u1.model(input_ids=probe_ids).logits.detach().clone()
    assert not torch.equal(u1_logits_d1, u1_logits_d2)

    # Scan router affinity on the looped Stage U1 model to create a faithful esft_stats.json
    st_u1.loop.set_active_passes(2)
    stats = scan_router_affinity(st_u1.model, [probe_ids])
    stats_path = tmp_path / "esft_stats.json"
    stats.to_json(str(stats_path))

    u1_dir = tmp_path / "runs" / "s2_v4_opt_ab_loop_unlock_v2"
    u1_saved = st_u1.checkpoint_params()
    assert any(n.startswith("loop_adapters.") for n in u1_saved)
    assert not any("expert_deltas" in n for n in u1_saved)
    CheckpointManager(str(u1_dir), keep_last=1).save(
        step=300,
        params=u1_saved,
        optim_state=None,
        state={"stage": "s2_v4_opt_ab_loop_unlock_v2", "stack": st_u1.describe()},
    )

    # ------------------------------------------------------------------ 2. Phase 6A (`s6a`) stack
    toy_experts_cfg: dict[str, Any] = {
        "enabled": True,
        "stats_path": str(stats_path),
        "by": "affinity",
        "per_pass": "union",
        "per_layer_k": 2,
        "layer_min": 4,
        "layer_max": 12,
        "rank": 4,
        "alpha": 8,
    }
    s6a_cfg: dict[str, Any] = {
        **_base_toy_arch(),
        "stage": "s6a_fuse_a_evo_esft_sft_toy",
        "experts": dict(toy_experts_cfg),
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_expert_deltas": True,
            "train_loop_adapters": False,
            "train_hssd": False,
            "train_gdn2": False,
            "train_lsa": False,
            "train_d1_lora": False,
            "train_engram": False,
            "allowed_groups": ["expert_deltas"],
        },
    }
    st_s6a = build_stack(s6a_cfg)
    assert st_s6a.loop is not None and st_s6a.deltas is not None
    assert st_s6a.hot_map is not None
    expected_hot = stats.select_hot(per_layer_k=2, by="affinity", per_pass="union", layers=range(4, 12))
    assert st_s6a.hot_map == expected_hot
    assert set(st_s6a.hot_map) == set(range(4, 12))
    assert all(2 <= len(v) <= 4 for v in st_s6a.hot_map.values())
    assert st_s6a.deltas.scale == pytest.approx(2.0)
    assert _has_mounted_hot_deltas(st_s6a.model) is True

    # Restore Stage U1 checkpoint with strict=False
    ck_u1 = CheckpointManager(str(u1_dir), keep_last=0).load()
    assert ck_u1 is not None
    u1_meta = (ck_u1.get("state") or {}).get("stack") or {}
    counts_s6a = st_s6a.restore_checkpoint(ck_u1["params"], strict=False, prior_stack_meta=u1_meta)
    assert counts_s6a["trainable"] == 0
    assert counts_s6a["carried"] == len(u1_saved)
    assert counts_s6a["folded_experts"] == 0

    # Frozen expert SHA-256 intact and ONLY `expert_deltas` trainable
    assert st_s6a.verify_frozen_experts() == u1_sha_all
    assert sha256_frozen_experts(st_s6a.model, include_shared=False) == u1_sha_routed
    assert st_s6a.named_trainable
    assert {param_group_of(n) for n in st_s6a.named_trainable} == {"expert_deltas"}
    assert [n for n, p in st_s6a.named_all.items() if p.requires_grad and param_group_of(n) != "expert_deltas"] == []

    # Step-0 bit-exact output identity at both d=1 and d=2
    st_s6a.model.eval()
    with torch.no_grad():
        st_s6a.loop.set_active_passes(1)
        assert torch.equal(st_s6a.model(input_ids=probe_ids).logits, u1_logits_d1)
        st_s6a.loop.set_active_passes(2)
        assert torch.equal(st_s6a.model(input_ids=probe_ids).logits, u1_logits_d2)

    # 1 forward + backward + optimizer step under full activation checkpointing (`every=1, coda=True`)
    st_s6a.model.train()
    st_s6a.loop.set_active_passes(2)
    s6a_before = {n: p.detach().clone() for n, p in st_s6a.named_trainable.items()}
    s6a_groups = build_param_groups(
        st_s6a.named_trainable.items(),
        {"lr": 5e-2, "weight_decay": 0.01, "fused": False, "impl": "builtin", "lr_mult": {"expert_deltas": 1.0}},
    )
    opt_s6a = FusedStepOptimizer(s6a_groups, schedule=WarmupCosine(total_steps=4, warmup_steps=1), fused=False)
    opt_s6a.set_boundary(True)
    out_s6a = st_s6a.model(input_ids=probe_ids, labels=probe_ids)
    assert torch.isfinite(out_s6a.loss)
    out_s6a.loss.backward()
    assert not st_s6a.deltas._ckpt_route_stack
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in st_s6a.named_trainable.values())
    assert all(p.grad is None for n, p in st_s6a.named_all.items() if n not in st_s6a.named_trainable)
    opt_s6a.step()
    opt_s6a.zero_grad()

    assert any(not torch.equal(p, s6a_before[n]) for n, p in st_s6a.named_trainable.items())
    assert st_s6a.verify_frozen_experts() == u1_sha_all
    assert sha256_frozen_experts(st_s6a.model, include_shared=False) == u1_sha_routed

    st_s6a.model.eval()
    with torch.no_grad():
        st_s6a.loop.set_active_passes(1)
        s6a_logits_d1 = st_s6a.model(input_ids=probe_ids).logits.detach().clone()
        st_s6a.loop.set_active_passes(2)
        s6a_logits_d2 = st_s6a.model(input_ids=probe_ids).logits.detach().clone()
    assert not torch.equal(s6a_logits_d2, u1_logits_d2)

    s6a_dir = tmp_path / "runs" / "s6a_fuse_a_evo_esft_sft"
    s6a_saved = st_s6a.checkpoint_params()
    assert any(param_group_of(k) == "expert_deltas" for k in s6a_saved)
    assert any(param_group_of(k) == "loop_adapters" for k in s6a_saved)
    CheckpointManager(str(s6a_dir), keep_last=1).save(
        step=100,
        params=s6a_saved,
        optim_state=None,
        state={"stage": "s6a_fuse_a_evo_esft_sft", "stack": st_s6a.describe()},
    )

    # ------------------------------------------------------------------ 3. Phase 6B (`s6b`) stack
    s6b_cfg: dict[str, Any] = {
        **_base_toy_arch(),
        "stage": "s6b_fuse_a_evo_esft_guard_rl_toy",
        "experts": dict(toy_experts_cfg),
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_expert_deltas": True,
            "train_loop_adapters": True,
            "train_hssd": False,
            "train_gdn2": False,
            "train_lsa": False,
            "train_d1_lora": False,
            "train_engram": False,
            "allowed_groups": ["expert_deltas", "loop_adapters"],
        },
    }
    st_s6b = build_stack(s6b_cfg)
    assert st_s6b.loop is not None and st_s6b.deltas is not None
    assert _has_mounted_hot_deltas(st_s6b.model) is True

    ck_s6a = CheckpointManager(str(s6a_dir), keep_last=0).load()
    assert ck_s6a is not None
    s6a_meta = (ck_s6a.get("state") or {}).get("stack") or {}
    counts_s6b = st_s6b.restore_checkpoint(ck_s6a["params"], strict=False, prior_stack_meta=s6a_meta)
    assert counts_s6b["trainable"] == len(st_s6b.named_trainable)
    assert counts_s6b["folded_experts"] == 0
    assert st_s6b.verify_frozen_experts() == u1_sha_all
    assert sha256_frozen_experts(st_s6b.model, include_shared=False) == u1_sha_routed

    # Restored Phase 6B matches trained Phase 6A bit-exact at d=1 and d=2
    st_s6b.model.eval()
    with torch.no_grad():
        st_s6b.loop.set_active_passes(1)
        assert torch.equal(st_s6b.model(input_ids=probe_ids).logits, s6a_logits_d1)
        st_s6b.loop.set_active_passes(2)
        assert torch.equal(st_s6b.model(input_ids=probe_ids).logits, s6a_logits_d2)

    # BOTH `expert_deltas` and `loop_adapters` are trainable, and ONLY those two groups
    tr_groups = {param_group_of(n) for n in st_s6b.named_trainable}
    assert tr_groups == {"expert_deltas", "loop_adapters"}
    expert_names = [n for n in st_s6b.named_trainable if param_group_of(n) == "expert_deltas"]
    loop_names = [n for n in st_s6b.named_trainable if param_group_of(n) == "loop_adapters"]
    assert expert_names and loop_names
    assert [
        n
        for n, p in st_s6b.named_all.items()
        if p.requires_grad and param_group_of(n) not in ("expert_deltas", "loop_adapters")
    ] == []

    # Surgical SLAP target resolution matches BOTH groups
    slap_params = resolve_slap_target_params(st_s6b.named_trainable, ["expert_deltas", "loop_adapters"])
    assert slap_params is not None
    slap_ids = {id(p) for p in slap_params}
    assert slap_ids == {id(p) for p in st_s6b.named_trainable.values()}
    assert {id(st_s6b.named_trainable[n]) for n in expert_names} <= slap_ids
    assert {id(st_s6b.named_trainable[n]) for n in loop_names} <= slap_ids

    # Production `s6b` optim config assigns distinct `lr_mult` (`2.0` vs `0.5`) and gate no-decay
    prod_groups = build_param_groups(st_s6b.named_trainable.items(), s6b_prod_cfg.train.optim)
    by_name = {nm: g for g in prod_groups for nm in g["names"]}
    assert set(by_name) == set(st_s6b.named_trainable)
    for n in expert_names:
        assert by_name[n]["lr_mult"] == pytest.approx(2.0)
        assert by_name[n]["lr"] == pytest.approx(4.0e-5)
        assert by_name[n]["weight_decay"] == pytest.approx(0.01)
    for n in loop_names:
        assert by_name[n]["lr_mult"] == pytest.approx(0.5)
        assert by_name[n]["lr"] == pytest.approx(1.0e-5)
    assert by_name["loop_adapters.gates"]["weight_decay"] == pytest.approx(0.0)
    assert any(
        by_name[n]["weight_decay"] == pytest.approx(0.01) for n in loop_names if n != "loop_adapters.gates"
    )

    # 1 joint forward + backward + optimizer step under full activation checkpointing
    st_s6b.model.train()
    st_s6b.loop.set_active_passes(2)
    opt_s6b = FusedStepOptimizer(prod_groups, schedule=WarmupCosine(total_steps=10, warmup_steps=1), fused=False)
    opt_s6b.set_boundary(True)
    out_s6b = st_s6b.model(input_ids=probe_ids, labels=probe_ids)
    assert torch.isfinite(out_s6b.loss)
    out_s6b.loss.backward()
    assert not st_s6b.deltas._ckpt_route_stack
    assert any(
        st_s6b.named_trainable[n].grad is not None
        and float(st_s6b.named_trainable[n].grad.abs().max().item()) > 0.0
        for n in expert_names
    )
    assert any(
        st_s6b.named_trainable[n].grad is not None
        and float(st_s6b.named_trainable[n].grad.abs().max().item()) > 0.0
        for n in loop_names
    )
    opt_s6b.step()
    opt_s6b.zero_grad()
    assert st_s6b.verify_frozen_experts() == u1_sha_all
    assert sha256_frozen_experts(st_s6b.model, include_shared=False) == u1_sha_routed

    # ------------------------------------------------------------------ 4. Phase 6B `GRPOTrainer` smoke update
    rl_dir = str(tmp_path / "runs" / "s6b_fuse_a_evo_esft_guard_rl")
    setup_run(rl_dir, level=1)
    rl_cfg: dict[str, Any] = {
        **_base_toy_arch(),
        "seed": 2026,
        "stage": "s6b_fuse_a_evo_esft_guard_rl_toy",
        "experts": dict(toy_experts_cfg),
        "train": {
            "init_from": str(s6a_dir),
            "resume": False,
            "steps": 2,
            "ckpt_every": 10,
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_expert_deltas": True,
            "train_loop_adapters": True,
            "train_hssd": False,
            "train_gdn2": False,
            "train_lsa": False,
            "train_d1_lora": False,
            "train_engram": False,
            "allowed_groups": ["expert_deltas", "loop_adapters"],
            "aux_weights": {"loop_aux": 1.0, "lsa_kl": 0.0},
            "optim": {
                "lr": 2.0e-5,
                "weight_decay": 0.01,
                "warmup_steps": 1,
                "fused": False,
                "impl": "builtin",
                "max_grad_norm": 0.5,
                "max_grad_norm_per_param": 0.5,
                "no_decay_patterns": [r"loop_adapters\.gates$", r"\.gamma$", r"\.s_null_raw$"],
                "lr_mult": {"expert_deltas": 2.0, "loop_adapters": 0.5},
            },
        },
        "rl": {
            "enable_thinking": False,
            "tasks": [
                {
                    "source": "inline",
                    "name": "m",
                    "verifier": "scorer:math",
                    "items": [{"id": "q0", "prompt": "Compute 3+4.", "answer": "7"}],
                }
            ],
            "group_size": 4,
            "prompts_per_step": 1,
            "unpadded_batched_decode": True,
            "use_cuda_graphs": True,
            "max_new_tokens": 8,
            "temperature": 1.0,
            "top_p": 1.0,
            "micro_batch_seqs": 1,
            "logprob_chunk_size": 64,
            "clip_low": 0.2,
            "clip_high": 0.28,
            "adv_norm": "mean",
            "is_mode": "gspo",
            "record_rollout_logprobs": True,
            "ppo_epochs": 1,
            "kl_coef": 0.01,
            "kl_ref_mode": "init_weights",
            "rollout_depth": 2,
            "overlong": {"enabled": False},
            "sirsi": {
                "enabled": True,
                "slap_weight": 0.02,
                "slap_eps": 0.02,
                "slap_max_seqs_per_step": 2,
                "slap_target_groups": ["expert_deltas", "loop_adapters"],
                "failure_ledger": False,
            },
            "gate": {},
        },
    }
    tr = GRPOTrainer(rl_cfg, rl_dir)
    try:
        tr._resume()
        assert tr.ref is not None
        assert set(tr.ref) == set(tr.stack.named_trainable)
        assert tr._slap_target_params is not None
        assert {id(p) for p in tr._slap_target_params} == {id(p) for p in tr.stack.named_trainable.values()}
        seqs = [
            _Seq([10, 11, 20, 21, 22, 23], 2, 0.8, "pg"),
            _Seq([10, 11, 30, 31, 32, 33], 2, -0.8, "pg"),
            _Seq([10, 11, 40, 41, 42, 43], 2, -1.0, "slap_neg", span_mask=[False, True, True, True]),
        ]
        st_upd = tr.update(seqs)
        assert math.isfinite(st_upd["loss/pg"])
        assert math.isfinite(st_upd["loss/kl"])
        assert math.isfinite(st_upd["loss/slap_neg"])
        assert tr.stack.deltas is not None and not tr.stack.deltas._ckpt_route_stack
        assert tr.stack.verify_frozen_experts() == u1_sha_all
        assert sha256_frozen_experts(tr.stack.model, include_shared=False) == u1_sha_routed
    finally:
        tr.pool.shutdown(wait=False)
