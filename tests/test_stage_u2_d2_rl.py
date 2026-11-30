"""Unit and integration tests for Stage U2 (`d=2`-only verifiable RL with zero-VRAM frozen-`d=1` KL)."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from qloop.config import load_config
from qloop.debug import setup_run
from qloop.eval.generate import GenOut
from qloop.model.gdn2 import GDN2Config
from qloop.model.hssd import HSSDConfig
from qloop.model.loop import LoopSpec, build_schedule
from qloop.model.lsa import LSAConfig
from qloop.train.checkpoint import CheckpointManager
from qloop.train.optim import build_param_groups
from qloop.train.rl import GRPOTrainer, _Seq, load_rl_tasks, verify
from qloop.train.sirsi import SIRSIConfig

ROOT = Path(__file__).resolve().parents[1]
QWEN_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]


def _u2_toy_cfg(
    *,
    loop_enabled: bool = True,
    gate_mode: str = "softplus_floor",
    gate_init: float = -3.0,
    gate_floor_start: float | None = 0.02,
    gate_floor_end: float | None = 0.02,
    kl_coef: float = 0.02,
    kl_ref_mode: str | None = "d1_frozen",
    rollout_depth: int | None = 2,
    train_pass_probs: list[float] | None = None,
    checkpoint: bool = True,
    steps: int = 2,
    tasks: list[dict[str, Any]] | None = None,
    allowed_groups: list[str] | None = None,
    trainable: list[str] | None = None,
) -> dict[str, Any]:
    loop_cfg: dict[str, Any] = (
        {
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
            "bridge_anchor_max_start": 0.20,
            "bridge_anchor_max_end": 0.20,
            "bridge_anchor_anneal_frac": 0.60,
            "bridge_anchor_aux_weight": 0.10,
            "gate_mode": gate_mode,
            "gate_floor_start": gate_floor_start,
            "gate_floor_end": gate_floor_end,
            "gate_floor_anneal_frac": 0.50,
            "gate_init": gate_init,
            "capture_pass_hiddens": False,
            "attn_adapter_rank": 4,
            "step_embedding": True,
            "per_pass_router": True,
            "router_adapter_rank": 4,
            "mor": False,
            "write_mask": True,
            "checkpoint": checkpoint,
            "train_pass_probs": train_pass_probs if train_pass_probs is not None else [0.0, 1.0],
        }
        if loop_enabled
        else {"enabled": False}
    )

    rl_cfg: dict[str, Any] = {
        "enable_thinking": False,
        "tasks": tasks
        or [
            {
                "source": "inline",
                "name": "m",
                "verifier": "scorer:math",
                "items": [{"id": "q0", "prompt": "Compute 3+4.", "answer": "7"}],
            }
        ],
        "group_size": 4,
        "prompts_per_step": 1,
        "max_new_tokens": 8,
        "temperature": 1.0,
        "top_p": 1.0,
        "micro_batch_seqs": 2,
        "logprob_chunk_size": 64,
        "clip_low": 0.2,
        "clip_high": 0.28,
        "adv_norm": "mean",
        "is_mode": "gspo",
        "record_rollout_logprobs": True,
        "ppo_epochs": 1,
        "kl_coef": kl_coef,
        "overlong": {"enabled": False},
        "sirsi": {"enabled": False},
        "gate": {},
    }
    if kl_ref_mode is not None:
        rl_cfg["kl_ref_mode"] = kl_ref_mode
    if rollout_depth is not None:
        rl_cfg["rollout_depth"] = rollout_depth

    train_cfg: dict[str, Any] = {
        "steps": steps,
        "ckpt_every": steps + 10,
        "sha256_frozen_experts": True,
        "train_loop_adapters": loop_enabled,
        "train_hssd": False,
        "train_gdn2": False,
        "train_lsa": False,
        "trainable": trainable if trainable is not None else ([] if loop_enabled else [r"mlp\.gate\.weight$"]),
        "aux_weights": {"loop_aux": 1.0, "lsa_kl": 0.0},
        "optim": {
            "lr": 5e-3,
            "weight_decay": 0.01,
            "warmup_steps": 1,
            "fused": False,
            "max_grad_norm": 0.5,
            "impl": "builtin",
            "no_decay_patterns": [r"loop_adapters\.gates$"],
            "lr_mult": {"loop_adapters": 1.0},
        },
    }
    if allowed_groups is not None:
        train_cfg["allowed_groups"] = allowed_groups
    elif loop_enabled:
        train_cfg["allowed_groups"] = ["loop_adapters"]

    return {
        "seed": 7,
        "stage": "s4_fuse_a_d2_rl_toy",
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
        "experts": {"enabled": False},
        "train": train_cfg,
        "rl": rl_cfg,
    }


def test_d1_frozen_kl_zero_vram_zero_at_gate0_and_positive_when_diverged(tmp_path: Path) -> None:
    # 1. Backward compatibility: default kl_ref_mode ("init_weights") clones trainables into trainer.ref
    rd_init = str(tmp_path / "init_weights_ref")
    setup_run(rd_init, level=1)
    tr_init = GRPOTrainer(
        _u2_toy_cfg(gate_mode="raw", gate_init=0.0, gate_floor_start=None, gate_floor_end=None, kl_ref_mode=None),
        rd_init,
    )
    try:
        assert tr_init._kl_ref_mode == "init_weights"
        assert tr_init.ref is not None
        assert set(tr_init.ref) == set(tr_init.stack.named_trainable)
    finally:
        tr_init.pool.shutdown(wait=False)

    # 2. Zero-VRAM d1_frozen mode: trainer.ref is None (0 cloned tensors)
    rd_d1 = str(tmp_path / "d1_frozen_ref")
    setup_run(rd_d1, level=1)
    tr = GRPOTrainer(
        _u2_toy_cfg(
            gate_mode="raw",
            gate_init=0.0,
            gate_floor_start=None,
            gate_floor_end=None,
            kl_coef=0.02,
            kl_ref_mode="d1_frozen",
            rollout_depth=2,
            checkpoint=True,
        ),
        rd_d1,
    )
    try:
        assert tr._kl_ref_mode == "d1_frozen"
        assert tr.ref is None, "d1_frozen KL mode must allocate 0 cloned tensors (trainer.ref is None)"
        assert tr.stack.loop is not None
        assert tr.stack.loop.active_passes == 2

        seqs = [
            _Seq([10, 11, 20, 21, 22, 23], 2, 0.5, "pg"),
            _Seq([10, 11, 30, 31, 32, 33], 2, -0.5, "pg"),
        ]
        # With gate=0, d=2 matches d=1 bit-for-bit => KL == 0
        with torch.no_grad():
            tr.stack.loop.adapters.gates.zero_()
            ids, _, _ = tr._batch(seqs)
            lp_d2 = tr._logprobs(ids)
            lp_d1 = tr._ref_logprobs(ids)
            torch.testing.assert_close(lp_d2, lp_d1, atol=1e-6, rtol=1e-6)
        assert tr.stack.loop.active_passes == 2

        # update() with gate=0 reports loss/kl == 0
        st_zero = tr.update(seqs)
        assert st_zero["loss/kl"] == pytest.approx(0.0, abs=1e-6)
        assert tr.stack.loop.active_passes == 2

        # Perturb d=2 gate away from 0 => d=2 diverges from frozen d=1 => strictly positive finite KL
        with torch.no_grad():
            tr.stack.loop.adapters.gates.fill_(0.5)
        st_div = tr.update(seqs)
        assert math.isfinite(st_div["loss/kl"])
        assert st_div["loss/kl"] > 0.0, f"expected strictly positive KL when d=2 diverges from d=1, got {st_div}"
        assert tr.ref is None
        assert tr.stack.loop.active_passes == 2
    finally:
        tr.pool.shutdown(wait=False)


def test_d1_frozen_ref_logprobs_restores_active_passes_and_drains_aux_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = str(tmp_path / "d1_restore")
    setup_run(rd, level=1)
    tr = GRPOTrainer(_u2_toy_cfg(kl_coef=0.02, kl_ref_mode="d1_frozen", rollout_depth=2), rd)
    try:
        assert tr.stack.loop is not None
        assert tr.stack.loop.active_passes == 2

        seen_passes: list[int] = []
        aux_calls = {"n": 0}
        orig_aux = tr.stack.aux_losses

        def _failing_logprobs(_ids: torch.Tensor) -> torch.Tensor:
            assert tr.stack.loop is not None
            seen_passes.append(tr.stack.loop.active_passes)
            raise RuntimeError("boom in _logprobs")

        def _counting_aux() -> dict[str, torch.Tensor]:
            aux_calls["n"] += 1
            return orig_aux()

        monkeypatch.setattr(tr, "_logprobs", _failing_logprobs)
        monkeypatch.setattr(tr.stack, "aux_losses", _counting_aux)

        ids = torch.tensor([[10, 11, 20, 21]], dtype=torch.long)
        with pytest.raises(RuntimeError, match="boom in _logprobs"):
            tr._ref_logprobs(ids)

        assert seen_passes == [1], "d1_frozen _ref_logprobs must temporarily switch active_passes to 1"
        assert tr.stack.loop.active_passes == 2, "active_passes must be restored to 2 even when _logprobs raises"
        assert aux_calls["n"] >= 1, "stack.aux_losses() must be called in finally to drop no-grad aux terms"
    finally:
        tr.pool.shutdown(wait=False)


def test_d1_frozen_update_leaves_d1_weights_bit_exact_while_updating_loop_adapters(tmp_path: Path) -> None:
    rd = str(tmp_path / "d1_bit_exact")
    setup_run(rd, level=1)
    tr = GRPOTrainer(
        _u2_toy_cfg(
            gate_mode="softplus_floor",
            gate_init=-2.0,
            gate_floor_start=0.02,
            gate_floor_end=0.02,
            kl_coef=0.02,
            kl_ref_mode="d1_frozen",
            rollout_depth=2,
            checkpoint=True,
        ),
        rd,
    )
    try:
        assert tr.ref is None
        assert tr.stack.loop is not None
        assert tr.stack.named_trainable
        assert all(n.startswith("loop_adapters.") for n in tr.stack.named_trainable)

        frozen_before = {
            n: p.detach().clone()
            for n, p in tr.stack.named_all.items()
            if not n.startswith("loop_adapters.")
        }
        loop_before = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}
        assert frozen_before, "expected frozen d=1 parameters"

        probe_ids = torch.tensor([[10, 11, 20, 21, 22, 23]], dtype=torch.long)
        tr.stack.model.eval()
        with torch.no_grad():
            tr.stack.loop.set_active_passes(1)
            d1_logits_before = tr.stack.model(probe_ids).logits.detach().clone()
            tr.stack.loop.set_active_passes(2)

        seqs = [
            _Seq([10, 11, 20, 21, 22, 23], 2, 0.8, "pg"),
            _Seq([10, 11, 30, 31, 32, 33], 2, -0.8, "pg"),
        ]
        st = tr.update(seqs)
        assert math.isfinite(st["loss/pg"])
        assert math.isfinite(st["loss/kl"]) and st["loss/kl"] > 0.0
        assert st["optim/optim/stepped_params"] > 0
        assert tr.stack.loop.active_passes == 2
        tr.stack.verify_frozen_experts()

        # 1. Every d=1 (non-loop_adapters) weight is bit-exact unchanged
        for name, before in frozen_before.items():
            assert torch.equal(before, tr.stack.named_all[name]), f"frozen d=1 param mutated: {name}"

        # 2. Forward output at d=1 is bit-exact unchanged
        tr.stack.model.eval()
        with torch.no_grad():
            tr.stack.loop.set_active_passes(1)
            d1_logits_after = tr.stack.model(probe_ids).logits.detach().clone()
            tr.stack.loop.set_active_passes(2)
        assert torch.equal(d1_logits_before, d1_logits_after), "d=1 forward logits drifted after d=2 RL update"

        # 3. loop_adapters weights actually updated and stayed finite
        moved = [n for n, p in tr.stack.named_trainable.items() if not torch.equal(loop_before[n], p)]
        assert moved, "expected loop_adapters parameters to update"
        assert all(torch.isfinite(p).all() for p in tr.stack.named_trainable.values())
    finally:
        tr.pool.shutdown(wait=False)


def test_kl_ref_mode_and_rollout_depth_validation_and_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Invalid kl_ref_mode raises clearly
    with pytest.raises(AssertionError, match=r"rl\.kl_ref_mode"):
        GRPOTrainer(_u2_toy_cfg(kl_ref_mode="bogus_mode"), str(tmp_path / "bad_kl_mode"))

    # 2. kl_ref_mode="d1_frozen" without LoopController raises clearly
    with pytest.raises(AssertionError, match=r"d1_frozen.*LoopController"):
        GRPOTrainer(
            _u2_toy_cfg(loop_enabled=False, kl_coef=0.02, kl_ref_mode="d1_frozen", rollout_depth=None),
            str(tmp_path / "d1_no_loop"),
        )

    # 3. Invalid rollout_depth values raise clearly
    for bad_depth in (0, 3, True):
        with pytest.raises(AssertionError, match=r"rl\.rollout_depth"):
            GRPOTrainer(
                _u2_toy_cfg(kl_ref_mode="d1_frozen", rollout_depth=bad_depth),  # type: ignore[arg-type]
                str(tmp_path / f"bad_depth_{bad_depth}"),
            )

    with pytest.raises(AssertionError, match=r"rl\.rollout_depth"):
        GRPOTrainer(
            _u2_toy_cfg(loop_enabled=False, kl_coef=0.0, kl_ref_mode="init_weights", rollout_depth=2),
            str(tmp_path / "depth2_no_loop"),
        )

    # 4. rollout_depth=2 pins rollout(), update(), and train() even when train_pass_probs=[1.0, 0.0]
    rd_pin = str(tmp_path / "pin_d2")
    setup_run(rd_pin, level=1)
    tr = GRPOTrainer(
        _u2_toy_cfg(
            kl_coef=0.02,
            kl_ref_mode="d1_frozen",
            rollout_depth=2,
            train_pass_probs=[1.0, 0.0],
            steps=2,
        ),
        rd_pin,
    )
    try:
        assert tr.stack.loop is not None
        assert tr.stack.loop.active_passes == 2

        gen_depths: list[int] = []
        fake_outs = [
            [
                GenOut("\\boxed{7}", [20, 21, 22], logprobs=[-1.0, -1.0, -1.0]),
                GenOut("\\boxed{7}", [20, 21, 22], logprobs=[-1.0, -1.0, -1.0]),
                GenOut("\\boxed{9}", [30, 31, 32], logprobs=[-1.0, -1.0, -1.0]),
                GenOut("\\boxed{9}", [30, 31, 32], logprobs=[-1.0, -1.0, -1.0]),
            ]
        ]

        def _fake_generate(prompts: list[Any], **kwargs: Any) -> list[list[GenOut]]:
            assert tr.stack.loop is not None
            gen_depths.append(tr.stack.loop.active_passes)
            return fake_outs

        monkeypatch.setattr(tr.gen, "encode_prompt", lambda prompt, **kw: [10, 11])
        monkeypatch.setattr(tr.gen, "generate", _fake_generate)

        # Force active_passes=1 -> rollout() must re-pin to 2
        tr.stack.loop.set_active_passes(1)
        seqs, _ = tr.rollout()
        assert gen_depths == [2]
        assert tr.stack.loop.active_passes == 2

        # Force active_passes=1 -> update() must re-pin to 2 while referencing d=1 for KL
        logprob_depths: list[int] = []
        orig_lp = tr._logprobs

        def _recording_lp(ids: torch.Tensor) -> torch.Tensor:
            assert tr.stack.loop is not None
            logprob_depths.append(tr.stack.loop.active_passes)
            return orig_lp(ids)

        monkeypatch.setattr(tr, "_logprobs", _recording_lp)
        tr.stack.loop.set_active_passes(1)
        tr.update(seqs)
        assert 2 in logprob_depths and 1 in logprob_depths
        assert logprob_depths[0] == 2
        assert tr.stack.loop.active_passes == 2

        # Full train() must strictly run at depth=2 despite train_pass_probs=[1.0, 0.0]
        step_depths: list[int] = []
        tr.train(on_step=lambda _step, info: step_depths.append(int(info["depth"])))
        assert step_depths == [2, 2]
        assert all(d == 2 for d in gen_depths)
    finally:
        tr.pool.shutdown(wait=False)

    # 5. rollout_depth=None preserves existing depth-sampling behavior
    rd_unpinned = str(tmp_path / "unpinned")
    setup_run(rd_unpinned, level=1)
    tr_un = GRPOTrainer(
        _u2_toy_cfg(
            kl_coef=0.0,
            kl_ref_mode="init_weights",
            rollout_depth=None,
            train_pass_probs=[1.0, 0.0],
            steps=1,
        ),
        rd_unpinned,
    )
    try:
        monkeypatch.setattr(tr_un.gen, "encode_prompt", lambda prompt, **kw: [10, 11])
        monkeypatch.setattr(
            tr_un.gen,
            "generate",
            lambda prompts, **kw: [[GenOut("\\boxed{7}", [20, 21], logprobs=[-1.0, -1.0]) for _ in range(4)]],
        )
        seen_unpinned: list[int] = []
        tr_un.train(on_step=lambda _step, info: seen_unpinned.append(int(info["depth"])))
        assert seen_unpinned == [1]
    finally:
        tr_un.pool.shutdown(wait=False)


def test_registry_supergpqa_task_loader_and_mcq_verifier() -> None:
    offline_rows = [
        {
            "uuid": "sg-1",
            "question": "Which orbital has three radial nodes in a hydrogenic atom?",
            "options": ["1s", "2s", "3s", "4s", "2p", "3p", "4p", "3d", "4d", "5d"],
            "answer": "4s",
            "answer_letter": "D",
            "discipline": "Chemistry",
            "field": "Physical Chemistry",
        },
        {
            "uuid": "sg-2",
            "question": "Select option ten.",
            "options": [f"Choice {i}" for i in range(10)],
            "answer": "Choice 9",
        },
    ]
    groups = load_rl_tasks(
        {
            "tasks": [
                {
                    "source": "registry",
                    "name": "supergpqa",
                    "verifier": "scorer:mcq",
                    "weight": 0.40,
                    "offline_items": offline_rows,
                }
            ]
        },
        seed=0,
    )
    assert len(groups) == 1
    name, weight, tasks = groups[0]
    assert name == "supergpqa"
    assert weight == pytest.approx(0.40)
    assert len(tasks) == 2

    t0, t1 = tasks
    assert t0.task_id == "sg-1"
    assert isinstance(t0.prompt, list) and t0.prompt[0]["role"] == "user"
    content0 = t0.prompt[0]["content"]
    assert "D) 4s" in content0 and "J) 5d" in content0 and "Answer: X" in content0
    assert t0.item["answer"] == "D"
    assert len(t0.item["choices"]) == 10
    assert verify(t0, "Reasoning...\nAnswer: D")[0] == 1.0
    assert verify(t0, "Reasoning...\nAnswer: A")[0] == 0.0

    assert t1.task_id == "sg-2"
    assert t1.item["answer"] == "J"
    assert verify(t1, "Final conclusion:\nAnswer: J")[0] == 1.0
    assert verify(t1, "Final conclusion:\nAnswer: B")[0] == 0.0


def test_s4_fuse_a_d2_rl_config_fields_and_hygiene() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s4_fuse_a_d2_rl.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE), "forbidden HBM reference in s4_fuse_a_d2_rl.yaml"
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s4_fuse_a_d2_rl.yaml"
    assert "96 GB GDDR7 ECC" in raw

    cfg = load_config(str(cfg_path))
    assert cfg.stage == "s4_fuse_a_d2_rl"
    assert cfg.stage_type == "rl"
    assert cfg.run.name == "s4_fuse_a_d2_rl"

    # Architecture matches Stage U1 v2@300 64L (d=2) + pruned GDN-2 + sparse 1.0x D-LSA
    assert cfg.loop.enabled is True
    assert int(cfg.loop.prelude_end) == 12
    assert int(cfg.loop.core_end) == 36
    assert int(cfg.loop.num_passes) == 2
    assert int(cfg.loop.target_virtual_layers) == 64
    assert cfg.loop.kv_share is True
    assert list(cfg.loop.bridge_init) == [0.05, 0.80, 0.15]
    assert float(cfg.loop.bridge_anchor_max_start) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_max_end) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_aux_weight) == pytest.approx(0.05)
    assert cfg.loop.gate_mode == "softplus_floor"
    assert float(cfg.loop.gate_floor_start) == pytest.approx(0.02)
    assert float(cfg.loop.gate_floor_end) == pytest.approx(0.02)
    assert float(cfg.loop.gate_init) == pytest.approx(-2.0)
    assert cfg.loop.checkpoint is True
    assert int(cfg.loop.checkpoint_every) == 2
    assert cfg.loop.checkpoint_coda is False
    loop_spec = LoopSpec.from_dict(cfg.loop.to_dict())
    assert loop_spec.validate(QWEN_TYPES) == []
    assert len(build_schedule(loop_spec, QWEN_TYPES)) == 64

    GDN2Config.from_dict(cfg.gdn2.to_dict()).validate()
    HSSDConfig.from_dict(cfg.hssd.to_dict()).validate()
    LSAConfig.from_dict(cfg.lsa.to_dict()).validate()
    assert cfg.gdn2.enabled is True
    assert cfg.gdn2.checkpoint_segments is False
    assert int(cfg.gdn2.fla_segment_len) == 0
    assert cfg.gdn2.qed_enabled is False
    assert float(cfg.gdn2.neg_eigval_max_boost) == pytest.approx(0.0)
    assert cfg.hssd.enabled is False
    assert cfg.lsa.enabled is True
    assert cfg.lsa.mode == "sparse"
    assert int(cfg.lsa.num_query_passes) == 1
    assert cfg.experts.enabled is False

    # Trainability: frozen d=1 + loop_adapters-only + gate no-decay exemption + 2e-5 LR
    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert int(cfg.train.steps) == 30
    assert int(cfg.train.ckpt_every) == 5
    assert cfg.train.sha256_frozen_experts is True
    assert cfg.train.train_loop_adapters is True
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_hssd is False
    assert list(cfg.train.trainable) == []
    assert list(cfg.train.allowed_groups) == ["loop_adapters"]
    assert float(cfg.train.optim.lr) == pytest.approx(2.0e-5)
    assert int(cfg.train.optim.warmup_steps) == 5
    assert float(cfg.train.optim.max_grad_norm) == pytest.approx(0.5)
    assert any(r"loop_adapters\.gates$" in str(p) for p in cfg.train.optim.no_decay_patterns)

    # Confirm optimizer param groups exempt loop_adapters.gates from weight decay and keep exact 2e-5 LR
    dummy_params = [
        ("loop_adapters.gates", torch.nn.Parameter(torch.zeros(1, 32))),
        ("loop_adapters.bridge.ups.0.weight", torch.nn.Parameter(torch.zeros(32, 16))),
    ]
    groups = build_param_groups(dummy_params, cfg.train.optim)
    by_name = {nm: g for g in groups for nm in g["names"]}
    assert by_name["loop_adapters.gates"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["loop_adapters.gates"]["lr"] == pytest.approx(2.0e-5)
    assert by_name["loop_adapters.bridge.ups.0.weight"]["lr"] == pytest.approx(2.0e-5)
    assert by_name["loop_adapters.bridge.ups.0.weight"]["weight_decay"] == pytest.approx(0.01)

    # RL settings (Wave 3.3 CUDAGraph batched rollouts)
    assert cfg.rl.enable_thinking is False
    assert cfg.rl.adv_norm == "mean"
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.record_rollout_logprobs is True
    assert int(cfg.rl.ppo_epochs) == 1
    assert float(cfg.rl.kl_coef) == pytest.approx(0.02)
    assert cfg.rl.kl_ref_mode == "d1_frozen"
    assert int(cfg.rl.rollout_depth) == 2
    assert int(cfg.rl.group_size) == 8
    assert int(cfg.rl.prompts_per_step) == 4
    assert cfg.rl.unpadded_batched_decode is True
    assert cfg.rl.use_cuda_graphs is True
    assert int(cfg.rl.max_new_tokens) == 2048

    # Mixed Math + Science verifiable tasks (60% DAPO-Math-17k + 40% SuperGPQA)
    tasks = list(cfg.rl.tasks)
    assert len(tasks) == 2
    assert sum(float(t["weight"]) for t in tasks) == pytest.approx(1.0)
    by_task = {t["name"]: t for t in tasks}
    assert set(by_task) == {"dapo_math", "supergpqa"}
    assert by_task["dapo_math"]["source"] == "hf"
    assert by_task["dapo_math"]["hf_id"] == "BytedTsinghua-SIA/DAPO-Math-17k"
    assert by_task["dapo_math"]["verifier"] == "scorer:math"
    assert float(by_task["dapo_math"]["weight"]) == pytest.approx(0.60)
    assert by_task["supergpqa"]["source"] == "registry"
    assert by_task["supergpqa"]["name"] == "supergpqa"
    assert by_task["supergpqa"]["verifier"] == "scorer:mcq"
    assert float(by_task["supergpqa"]["weight"]) == pytest.approx(0.40)
    assert list(cfg.rl.sirsi.slap_target_groups) == ["loop_adapters"]

    # GUARD G1-G3 soft_hurt gate at depth 2
    assert cfg.rl.gate.mode == "soft_hurt"
    assert int(cfg.rl.gate.every) == 15
    assert int(cfg.rl.gate.depth) == 2
    assert cfg.rl.gate.eval_at_step_0 is True
    assert float(cfg.rl.gate.lambda_hurt) == pytest.approx(2.0)
    assert float(cfg.rl.gate.max_hurt_frac) == pytest.approx(0.05)
    assert float(cfg.rl.gate.max_bench_drop) == pytest.approx(0.025)
    assert cfg.rl.gate.rollback is True
    bench_names = [b["name"] for b in cfg.rl.gate.benchmarks]
    assert bench_names == ["aime_2026", "gpqa_diamond"]


def test_d1_frozen_resume_preserves_zero_vram_ref_and_sirsi_loop_adapter_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = str(tmp_path / "u2_resume")
    setup_run(rd, level=1)
    cfg = _u2_toy_cfg(kl_coef=0.02, kl_ref_mode="d1_frozen", rollout_depth=2, steps=1)
    cfg["train"]["ckpt_every"] = 1
    cfg["rl"]["sirsi"] = {
        "enabled": True,
        "slap_weight": 0.1,
        "slap_target_groups": ["loop_adapters"],
        "failure_ledger": False,
    }
    fake_outs = [
        [
            GenOut("\\boxed{7}", [20, 21, 22], logprobs=[-1.0, -1.0, -1.0]),
            GenOut("\\boxed{7}", [20, 21, 22], logprobs=[-1.0, -1.0, -1.0]),
            GenOut("\\boxed{9}", [30, 31, 32], logprobs=[-1.0, -1.0, -1.0]),
            GenOut("\\boxed{9}", [30, 31, 32], logprobs=[-1.0, -1.0, -1.0]),
        ]
    ]

    tr1 = GRPOTrainer(cfg, rd)
    try:
        assert tr1.ref is None
        assert tr1._slap_target_params is not None and len(tr1._slap_target_params) == len(tr1.stack.named_trainable)
        monkeypatch.setattr(tr1.gen, "encode_prompt", lambda prompt, **kw: [10, 11])
        monkeypatch.setattr(tr1.gen, "generate", lambda prompts, **kw: fake_outs)
        res1 = tr1.train()
        assert res1["step"] == 1
        assert tr1.ref is None
    finally:
        tr1.pool.shutdown(wait=False)

    cfg2 = dict(cfg)
    cfg2["train"] = {**cfg["train"], "steps": 2}
    tr2 = GRPOTrainer(cfg2, rd)
    try:
        assert tr2.ref is None
        monkeypatch.setattr(tr2.gen, "encode_prompt", lambda prompt, **kw: [10, 11])
        monkeypatch.setattr(tr2.gen, "generate", lambda prompts, **kw: fake_outs)
        res2 = tr2.train()
        assert res2["step"] == 2
        assert tr2.ref is None
        assert tr2.stack.loop is not None and tr2.stack.loop.active_passes == 2
        assert math.isfinite(res2["last"]["loss/kl"]) and res2["last"]["loss/kl"] > 0.0
    finally:
        tr2.pool.shutdown(wait=False)


def test_s4_fuse_a_d2_rl_v2_config_fields_and_hygiene() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s4_fuse_a_d2_rl_v2.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE), "forbidden HBM reference in s4_fuse_a_d2_rl_v2.yaml"
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s4_fuse_a_d2_rl_v2.yaml"
    assert "96 GB GDDR7 ECC" in raw

    cfg = load_config(str(cfg_path))
    assert cfg.stage == "s4_fuse_a_d2_rl_v2"
    assert cfg.stage_type == "rl"
    assert cfg.run.name == "s4_fuse_a_d2_rl_v2"

    # Architecture matches Stage U1 v2@300 64L (d=2) + pruned GDN-2 + sparse 1.0x D-LSA
    assert cfg.loop.enabled is True
    assert int(cfg.loop.prelude_end) == 12
    assert int(cfg.loop.core_end) == 36
    assert int(cfg.loop.num_passes) == 2
    assert int(cfg.loop.target_virtual_layers) == 64
    assert cfg.loop.kv_share is True
    assert list(cfg.loop.bridge_init) == [0.05, 0.80, 0.15]
    assert float(cfg.loop.bridge_anchor_max_start) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_max_end) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_aux_weight) == pytest.approx(0.05)
    assert cfg.loop.gate_mode == "softplus_floor"
    assert float(cfg.loop.gate_floor_start) == pytest.approx(0.02)
    assert float(cfg.loop.gate_floor_end) == pytest.approx(0.02)
    assert float(cfg.loop.gate_init) == pytest.approx(-2.0)
    assert cfg.loop.checkpoint is True
    assert int(cfg.loop.checkpoint_every) == 2
    assert cfg.loop.checkpoint_coda is False
    loop_spec = LoopSpec.from_dict(cfg.loop.to_dict())
    assert loop_spec.validate(QWEN_TYPES) == []
    assert len(build_schedule(loop_spec, QWEN_TYPES)) == 64

    GDN2Config.from_dict(cfg.gdn2.to_dict()).validate()
    HSSDConfig.from_dict(cfg.hssd.to_dict()).validate()
    LSAConfig.from_dict(cfg.lsa.to_dict()).validate()
    assert cfg.gdn2.enabled is True
    assert cfg.gdn2.checkpoint_segments is False
    assert int(cfg.gdn2.fla_segment_len) == 0
    assert cfg.gdn2.qed_enabled is False
    assert float(cfg.gdn2.neg_eigval_max_boost) == pytest.approx(0.0)
    assert cfg.hssd.enabled is False
    assert cfg.lsa.enabled is True
    assert cfg.lsa.mode == "sparse"
    assert int(cfg.lsa.num_query_passes) == 1
    assert cfg.experts.enabled is False

    # Trainability: frozen d=1 + loop_adapters-only + gate no-decay exemption + 2e-5 LR
    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert int(cfg.train.steps) == 30
    assert int(cfg.train.ckpt_every) == 5
    assert cfg.train.sha256_frozen_experts is True
    assert cfg.train.train_loop_adapters is True
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_hssd is False
    assert list(cfg.train.trainable) == []
    assert list(cfg.train.allowed_groups) == ["loop_adapters"]
    assert float(cfg.train.aux_weights.loop_aux) == pytest.approx(1.0)
    assert float(cfg.train.optim.lr) == pytest.approx(2.0e-5)
    assert int(cfg.train.optim.warmup_steps) == 5
    assert float(cfg.train.optim.max_grad_norm) == pytest.approx(0.5)
    assert any(r"loop_adapters\.gates$" in str(p) for p in cfg.train.optim.no_decay_patterns)

    dummy_params = [
        ("loop_adapters.gates", torch.nn.Parameter(torch.zeros(1, 32))),
        ("loop_adapters.bridge.ups.0.weight", torch.nn.Parameter(torch.zeros(32, 16))),
    ]
    groups = build_param_groups(dummy_params, cfg.train.optim)
    by_name = {nm: g for g in groups for nm in g["names"]}
    assert by_name["loop_adapters.gates"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["loop_adapters.gates"]["lr"] == pytest.approx(2.0e-5)
    assert by_name["loop_adapters.bridge.ups.0.weight"]["lr"] == pytest.approx(2.0e-5)
    assert by_name["loop_adapters.bridge.ups.0.weight"]["weight_decay"] == pytest.approx(0.01)

    # Stage U2 v2 RL fixes (init_weights KL anchor + gentler SLAP + W3.3 CUDAGraph rollouts)
    assert cfg.rl.enable_thinking is False
    assert cfg.rl.adv_norm == "mean"
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.record_rollout_logprobs is True
    assert int(cfg.rl.ppo_epochs) == 1
    assert cfg.rl.kl_ref_mode == "init_weights"
    assert float(cfg.rl.kl_coef) == pytest.approx(0.01)
    assert int(cfg.rl.rollout_depth) == 2
    assert int(cfg.rl.group_size) == 8
    assert int(cfg.rl.prompts_per_step) == 4
    assert int(cfg.rl.micro_batch_seqs) == 1
    assert cfg.rl.unpadded_batched_decode is True
    assert cfg.rl.use_cuda_graphs is True
    assert int(cfg.rl.max_new_tokens) == 2048

    sirsi_cfg = SIRSIConfig.from_dict(cfg.rl.sirsi.to_dict())
    assert sirsi_cfg.enabled is True
    assert sirsi_cfg.slap_weight == pytest.approx(0.02)
    assert sirsi_cfg.slap_eps == pytest.approx(0.02)
    assert sirsi_cfg.slap_max_seqs_per_step == 2
    assert list(cfg.rl.sirsi.slap_target_groups) == ["loop_adapters"]

    # Mixed Math + Science verifiable tasks (60% DAPO-Math-17k + 40% SuperGPQA), 0% opus46
    tasks = list(cfg.rl.tasks)
    assert len(tasks) == 2
    assert sum(float(t["weight"]) for t in tasks) == pytest.approx(1.0)
    by_task = {t["name"]: t for t in tasks}
    assert set(by_task) == {"dapo_math", "supergpqa"}
    assert by_task["dapo_math"]["source"] == "hf"
    assert by_task["dapo_math"]["hf_id"] == "BytedTsinghua-SIA/DAPO-Math-17k"
    assert by_task["dapo_math"]["verifier"] == "scorer:math"
    assert float(by_task["dapo_math"]["weight"]) == pytest.approx(0.60)
    assert by_task["supergpqa"]["source"] == "registry"
    assert by_task["supergpqa"]["name"] == "supergpqa"
    assert by_task["supergpqa"]["verifier"] == "scorer:mcq"
    assert float(by_task["supergpqa"]["weight"]) == pytest.approx(0.40)

    # GUARD G1-G3 soft_hurt gate at depth 2
    assert cfg.rl.gate.mode == "soft_hurt"
    assert int(cfg.rl.gate.every) == 15
    assert int(cfg.rl.gate.depth) == 2
    assert cfg.rl.gate.eval_at_step_0 is True
    assert float(cfg.rl.gate.lambda_hurt) == pytest.approx(2.0)
    assert float(cfg.rl.gate.max_hurt_frac) == pytest.approx(0.05)
    assert float(cfg.rl.gate.max_bench_drop) == pytest.approx(0.025)
    assert cfg.rl.gate.rollback is True
    assert [b["name"] for b in cfg.rl.gate.benchmarks] == ["aime_2026", "gpqa_diamond"]

    # Confirm Round 1 ablation config remains untouched
    v1_cfg = load_config(str(ROOT / "configs" / "stages" / "s4_fuse_a_d2_rl.yaml"))
    assert v1_cfg.stage == "s4_fuse_a_d2_rl"
    assert v1_cfg.rl.kl_ref_mode == "d1_frozen"
    assert float(v1_cfg.rl.kl_coef) == pytest.approx(0.02)
    assert float(v1_cfg.rl.sirsi.slap_weight) == pytest.approx(0.1)


def test_rl_update_aux_loss_microbatch_invariant(tmp_path: Path) -> None:
    pg_seqs = [
        _Seq([10, 11, 20, 21, 22, 23], 2, 0.8, "pg"),
        _Seq([10, 11, 30, 31, 32, 33], 2, -0.8, "pg"),
        _Seq([10, 11, 40, 41, 42, 43], 2, 0.4, "pg"),
        _Seq([10, 11, 50, 51, 52, 53], 2, -0.4, "pg"),
    ]
    slap_seqs = [
        _Seq([10, 11, 60, 61, 62, 63], 2, -1.0, "slap_neg", span_mask=[False, True, True, True]),
        _Seq([10, 11, 70, 71, 72, 73], 2, -1.0, "slap_neg", span_mask=[True, True, False, False]),
    ]

    def _run_update(
        tag: str,
        mb: int,
        *,
        include_slap: bool,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        rd = str(tmp_path / tag)
        setup_run(rd, level=1)
        cfg = _u2_toy_cfg(
            kl_coef=0.01,
            kl_ref_mode="init_weights",
            rollout_depth=2,
            checkpoint=False,
        )
        cfg["rl"]["micro_batch_seqs"] = mb
        cfg["loop"]["bridge_init"] = [0.05, 0.80, 0.15]
        cfg["loop"]["bridge_anchor_max_start"] = 0.40
        cfg["loop"]["bridge_anchor_max_end"] = 0.40
        cfg["loop"]["bridge_anchor_aux_weight"] = 0.5
        cfg["train"]["aux_weights"] = {"loop_aux": 1.0, "lsa_kl": 0.0}
        # Keep AdamW Lipschitz constant lr/eps = 1 so ~1e-6 fp32 batch-summation grad rounding stays <1e-5 in deltas
        cfg["train"]["optim"]["eps"] = 1e-3
        cfg["train"]["optim"]["lr"] = 1e-3
        if include_slap:
            cfg["rl"]["sirsi"] = {
                "enabled": True,
                "slap_weight": 0.02,
                "slap_eps": 0.02,
                "slap_max_seqs_per_step": 2,
                "slap_target_groups": ["loop_adapters"],
                "failure_ledger": False,
            }

        tr = GRPOTrainer(cfg, rd)
        try:
            assert tr.ref is not None
            # Perturb ref slightly so KL is also non-zero alongside PG + loop_aux
            with torch.no_grad():
                tr.ref["loop_adapters.gates"].add_(-0.25)

            before = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}
            captured_grads: dict[str, torch.Tensor] = {}
            orig_step = tr.opt.step

            def _capturing_step() -> dict[str, float]:
                for n, p in tr.stack.named_trainable.items():
                    if p.grad is not None:
                        captured_grads[n] = p.grad.detach().clone()
                return orig_step()

            tr.opt.step = _capturing_step  # type: ignore[method-assign]
            seqs = (slap_seqs + pg_seqs) if include_slap else list(pg_seqs)
            stats = tr.update(seqs)
            deltas = {n: (p.detach() - before[n]).clone() for n, p in tr.stack.named_trainable.items()}
            return stats, captured_grads, deltas
        finally:
            tr.pool.shutdown(wait=False)

    st_mb1, grads_mb1, deltas_mb1 = _run_update("pg_mb1", mb=1, include_slap=False)
    st_mb4, grads_mb4, deltas_mb4 = _run_update("pg_mb4", mb=4, include_slap=False)

    assert st_mb1["loss/loop_aux"] > 1e-2, f"expected non-trivial loop_aux, got {st_mb1['loss/loop_aux']}"
    assert st_mb1["loss/loop_aux"] == pytest.approx(st_mb4["loss/loop_aux"], abs=1e-5, rel=1e-5)
    assert st_mb1["loss/pg"] == pytest.approx(st_mb4["loss/pg"], abs=1e-5, rel=1e-5)
    assert st_mb1["loss/kl"] == pytest.approx(st_mb4["loss/kl"], abs=1e-5, rel=1e-5)
    assert set(grads_mb1) == set(grads_mb4) and grads_mb1
    bridge_grad_names = [n for n in grads_mb1 if "bridge.mix_logits" in n]
    assert bridge_grad_names, f"expected bridge.mix_logits grad to verify loop_aux scaling, got {sorted(grads_mb1)}"
    assert any(float(grads_mb1[n].abs().max().item()) > 1e-3 for n in bridge_grad_names)
    assert any(float(deltas_mb1[n].abs().max().item()) > 1e-4 for n in bridge_grad_names)
    for n in grads_mb1:
        torch.testing.assert_close(grads_mb1[n], grads_mb4[n], atol=1e-5, rtol=1e-5)
    for n in deltas_mb1:
        torch.testing.assert_close(deltas_mb1[n], deltas_mb4[n], atol=1e-5, rtol=1e-5)
    assert any(float(d.abs().max().item()) > 0.0 for d in deltas_mb1.values())

    # Also verify surgical slap_neg chunks (skipped from aux accumulation) do not dilute aux_scale
    st_slap_mb1, grads_slap_mb1, deltas_slap_mb1 = _run_update("slap_mb1", mb=1, include_slap=True)
    st_slap_mb4, grads_slap_mb4, deltas_slap_mb4 = _run_update("slap_mb4", mb=4, include_slap=True)
    assert st_slap_mb1["loss/loop_aux"] == pytest.approx(st_mb4["loss/loop_aux"], abs=1e-5, rel=1e-5)
    assert st_slap_mb1["loss/loop_aux"] == pytest.approx(st_slap_mb4["loss/loop_aux"], abs=1e-5, rel=1e-5)
    assert st_slap_mb1["loss/slap_neg"] == pytest.approx(st_slap_mb4["loss/slap_neg"], abs=1e-5, rel=1e-5)
    for n in grads_slap_mb1:
        torch.testing.assert_close(grads_slap_mb1[n], grads_slap_mb4[n], atol=1e-5, rtol=1e-5)
    for n in deltas_slap_mb1:
        torch.testing.assert_close(deltas_slap_mb1[n], deltas_slap_mb4[n], atol=1e-5, rtol=1e-5)


def test_rl_kl_ref_init_weights_preserves_param_data_ptr_and_restores_trained_weights(tmp_path: Path) -> None:
    # 1. Create a Stage U1 source checkpoint with distinct loop_adapters weights
    u1_dir = str(tmp_path / "u1_init")
    setup_run(u1_dir, level=1)
    tr_src = GRPOTrainer(_u2_toy_cfg(kl_coef=0.0, kl_ref_mode="init_weights", rollout_depth=2), u1_dir)
    try:
        assert tr_src.stack.loop is not None
        with torch.no_grad():
            tr_src.stack.loop.adapters.gates.fill_(-1.25)
            if tr_src.stack.loop.adapters.bridge.rank > 0:
                tr_src.stack.loop.adapters.bridge.ups[0].weight.fill_(0.03)
        expected_loaded = {n: p.detach().clone() for n, p in tr_src.stack.named_trainable.items()}
        CheckpointManager(u1_dir, keep_last=1).save(
            1,
            tr_src.stack.checkpoint_params(),
            None,
            {"stack": tr_src.stack.describe()},
        )
    finally:
        tr_src.pool.shutdown(wait=False)

    # 2. Initialize GRPOTrainer with kl_ref_mode="init_weights" + kl_coef=0.01 from init_from checkpoint
    u2_dir = str(tmp_path / "u2_v2")
    setup_run(u2_dir, level=1)
    cfg = _u2_toy_cfg(kl_coef=0.01, kl_ref_mode="init_weights", rollout_depth=2, checkpoint=True)
    cfg["train"]["init_from"] = u1_dir
    tr = GRPOTrainer(cfg, u2_dir)
    try:
        tr._resume()
        assert tr._kl_ref_mode == "init_weights"
        assert tr.ref is not None
        assert set(tr.ref) == set(tr.stack.named_trainable)

        ptrs_before = {n: p.data_ptr() for n, p in tr.stack.named_trainable.items()}
        ref_ptrs = {n: t.data_ptr() for n, t in tr.ref.items()}
        ref_before = {n: t.detach().clone() for n, t in tr.ref.items()}
        for n, p in tr.stack.named_trainable.items():
            assert torch.equal(p, expected_loaded[n]), f"param {n} did not load from init_from"
            assert torch.equal(tr.ref[n], expected_loaded[n]), f"self.ref[{n}] not initialized from loaded weights"
            assert ref_ptrs[n] != ptrs_before[n], f"self.ref[{n}] must own separate storage from param"

        seqs = [
            _Seq([10, 11, 20, 21, 22, 23], 2, 0.8, "pg"),
            _Seq([10, 11, 30, 31, 32, 33], 2, -0.8, "pg"),
        ]

        # Step 1: initial weights match self.ref => KL == 0, then optimizer moves trained params away from self.ref
        st1 = tr.update(seqs)
        assert math.isfinite(st1["loss/pg"])
        assert st1["loss/kl"] == pytest.approx(0.0, abs=1e-6)
        for n, p in tr.stack.named_trainable.items():
            assert p.data_ptr() == ptrs_before[n], f"step 1 mutated data_ptr for {n}"
            assert tr.ref[n].data_ptr() == ref_ptrs[n], f"step 1 mutated ref data_ptr for {n}"
            assert torch.equal(tr.ref[n], ref_before[n]), f"step 1 mutated self.ref[{n}]"
        after_step1 = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}
        moved_step1 = [n for n, p in tr.stack.named_trainable.items() if not torch.equal(p, tr.ref[n])]
        assert moved_step1, "expected step 1 to move trained params away from self.ref"

        # Step 2: trained params != self.ref => _ref_logprobs swaps to self.ref and restores trained weights cleanly
        st2 = tr.update(seqs)
        assert math.isfinite(st2["loss/kl"]) and st2["loss/kl"] > 0.0
        for n, p in tr.stack.named_trainable.items():
            assert p.data_ptr() == ptrs_before[n], f"step 2 mutated data_ptr for {n}"
            assert tr.ref[n].data_ptr() == ref_ptrs[n], f"step 2 mutated ref data_ptr for {n}"
            assert torch.equal(tr.ref[n], ref_before[n]), f"step 2 mutated self.ref[{n}]"
        moved_vs_ref = [n for n, p in tr.stack.named_trainable.items() if not torch.equal(p, tr.ref[n])]
        moved_vs_step1 = [n for n, p in tr.stack.named_trainable.items() if not torch.equal(p, after_step1[n])]
        assert moved_vs_ref, "trained params must stay diverged from self.ref after step 2"
        assert moved_vs_step1, "trained params must be restored and updated on step 2"
        tr.stack.verify_frozen_experts()
    finally:
        tr.pool.shutdown(wait=False)
