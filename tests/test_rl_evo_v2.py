"""Comprehensive offline CPU tests for Evo-RSI v2 GRPOTrainer & Runner Integration (Stage U7)."""
from __future__ import annotations

import json
import re
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch

from qloop.config import load_config
from qloop.env.agent_harness import (
    HarnessTask,
    build_builtin_harness_tasks,
    format_hashlines,
    get_builtin_gold_files,
)
from qloop.eval.generate import Generator, GenOut
from qloop.eval.hfe_suite import check_hfe_eval_overlap
from qloop.eval.runners import _deterministic_fp32_matmul_ctx, run_benchmark
from qloop.eval.testing import ByteTokenizer, ScriptedLM
from qloop.train.guard_playbook import GuardPlaybookConfig
from qloop.train.rl import GRPOTrainer, RLTask, TaskSampler, _Seq, load_rl_tasks
from qloop.train.sirsi import REGRET_NEWLY_HURT, SIRSIConfig

ROOT = Path(__file__).resolve().parent.parent


def _evo_toy_cfg(
    *,
    steps: int = 1,
    tasks: list[dict[str, Any]] | None = None,
    gate: dict[str, Any] | None = None,
    sirsi: dict[str, Any] | None = None,
    guard_playbook: dict[str, Any] | None = None,
    group_size: int = 2,
    harness_group_size: int = 2,
    hfe_samples_per_variant: int = 2,
    prompts_per_step: int = 1,
    is_mode: str = "gspo",
    kl_coef: float = 0.05,
    fused: bool = False,
    lr: float = 1e-2,
    reservoir_per_source: int = 64,
) -> dict[str, Any]:
    return {
        "seed": 0,
        "stage": "evo-v2-test",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": True, "prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24},
        "train": {
            "steps": steps,
            "ckpt_every": 10,
            "train_loop_adapters": True,
            "trainable": [r"mlp\.gate\.weight$", r"input_layernorm\.weight$"],
            "optim": {
                "lr": lr,
                "fused": fused,
                "max_grad_norm": 0.5,
                "warmup_steps": 0,
                "apollo": {"min_dim": 64},
            },
        },
        "rl": {
            "tasks": tasks
            or [
                {
                    "source": "inline",
                    "name": "math_inline",
                    "verifier": "scorer:math",
                    "items": [{"id": "m0", "prompt": "Compute 6 * 7.", "answer": "42"}],
                }
            ],
            "group_size": group_size,
            "harness_group_size": harness_group_size,
            "hfe_samples_per_variant": hfe_samples_per_variant,
            "prompts_per_step": prompts_per_step,
            "harness_max_new_tokens_per_turn": 64,
            "max_new_tokens": 32,
            "temperature": 1.0,
            "micro_batch_seqs": 2,
            "ppo_epochs": 1,
            "is_mode": is_mode,
            "adv_norm": "mean",
            "kl_coef": kl_coef,
            "kl_ref_mode": "init_weights",
            "record_rollout_logprobs": True,
            "reservoir_per_source": reservoir_per_source,
            "overlong": {"enabled": False},
            "teacher": {},
            "sirsi": sirsi
            if sirsi is not None
            else {
                "enabled": True,
                "slap_weight": 0.1,
                "slap_eps": 1e-4,
                "slap_max_seqs_per_step": 2,
                "anti_slop_weight": 0.05,
                "failure_ledger": False,
                "regret_enabled": True,
                "atomic_checks_enabled": True,
                "hurt_replay_prob": 0.0,
                "pinned_replay_prob": 0.0,
            },
            "guard_playbook": guard_playbook or {},
            "gate": gate or {},
        },
    }


def _fake_bench_summary(name: str, item_scores: dict[str, float], mean_len: float = 100.0) -> dict[str, Any]:
    mean_sc = sum(item_scores.values()) / max(len(item_scores), 1)
    return {
        "benchmark": name,
        "depths": {
            "2": {
                "n_items": len(item_scores),
                "mean_score": mean_sc,
                "mean_completion_tokens": mean_len,
                "item_scores": dict(item_scores),
            }
        },
    }


# ============================================================================ 1. Deterministic FP32 Matmul Context


def test_deterministic_fp32_matmul_ctx_and_run_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mock CUDA availability and verify TF32 flags toggle & restore on exit and exception.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    orig_mm = torch.backends.cuda.matmul.allow_tf32
    orig_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        # Disabled -> no-op
        with _deterministic_fp32_matmul_ctx(False):
            assert torch.backends.cuda.matmul.allow_tf32 is True
            assert torch.backends.cudnn.allow_tf32 is True

        # Enabled -> disables both inside context and restores cleanly
        with _deterministic_fp32_matmul_ctx(True):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        # Restores even if an exception is raised inside the block
        with pytest.raises(RuntimeError, match="boom"), _deterministic_fp32_matmul_ctx(True):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
            raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        # Verify run_benchmark wraps generation inside _deterministic_fp32_matmul_ctx
        observed_flags: list[tuple[bool, bool]] = []
        base_gen = Generator(ScriptedLM.from_text(r"\boxed{42}"), ByteTokenizer())

        class _SpyGen:
            def __init__(self, inner: Any) -> None:
                self.inner = inner
                self.loop_controller = inner.loop_controller
                self.batch_size = inner.batch_size

            def generate(self, prompts: list[Any], **kw: Any) -> list[list[GenOut]]:
                observed_flags.append(
                    (
                        bool(torch.backends.cuda.matmul.allow_tf32),
                        bool(torch.backends.cudnn.allow_tf32),
                    )
                )
                return self.inner.generate(prompts, **kw)

        rows = [{"problem_idx": 1, "problem": "6*7?", "answer": "42"}]
        run_benchmark(
            "aime_2026",
            _SpyGen(base_gen),
            depths=[1],
            max_new_tokens=16,
            out_dir=str(tmp_path / "det_on"),
            offline_items=rows,
            deterministic_fp32_matmul=True,
        )
        assert observed_flags == [(False, False)]
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        observed_flags.clear()
        run_benchmark(
            "aime_2026",
            _SpyGen(base_gen),
            depths=[1],
            max_new_tokens=16,
            out_dir=str(tmp_path / "det_off"),
            offline_items=rows,
            deterministic_fp32_matmul=False,
        )
        assert observed_flags == [(True, True)]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_mm
        torch.backends.cudnn.allow_tf32 = orig_cd


# ============================================================================ 2. LEGO-RL Multi-Turn action_mask


@pytest.mark.parametrize("is_mode", ["gspo", "token", "cispo"])
def test_lego_rl_action_mask_ignores_observation_tokens_in_loss_and_grads(
    tmp_path: Path,
    is_mode: str,
) -> None:
    cfg = _evo_toy_cfg(steps=1, is_mode=is_mode, kl_coef=0.1, fused=False)
    tr = GRPOTrainer(cfg, str(tmp_path / f"mask_{is_mode}"))
    try:
        # Prompt: 3 tokens; Completion: 6 tokens (2 assistant, 2 observation, 2 assistant)
        # Active tokens = 4 out of 6 completion tokens.
        s1 = _Seq(
            ids=[1, 2, 3, 10, 11, 50, 51, 12, 13],
            n_prompt=3,
            adv=1.0,
            kind="pg",
            action_mask=[1, 1, 0, 0, 1, 1],
            rollout_logprobs=[-1.0, -1.0, 0.0, 0.0, -1.0, -1.0],
        )
        s2 = _Seq(
            ids=[1, 2, 3, 14, 15, 52, 53, 16, 17],
            n_prompt=3,
            adv=-1.0,
            kind="pg",
            action_mask=[1, 1, 0, 0, 1, 1],
            rollout_logprobs=[-1.2, -1.2, 0.0, 0.0, -1.2, -1.2],
        )

        # 1. Verify _batch sets exact 0.0 on prompt & observation tokens and 1.0 on assistant tokens.
        _ids, mask, _adv = tr._batch([s1, s2])
        assert mask.shape == (2, 9)
        expected_row = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        assert mask[0].tolist() == expected_row
        assert mask[1].tolist() == expected_row

        # Length mismatch must raise AssertionError cleanly via require().
        bad = _Seq(ids=[1, 2, 3, 4, 5], n_prompt=2, adv=1.0, kind="pg", action_mask=[1, 0])
        with pytest.raises(AssertionError, match="action_mask"):
            tr._batch([bad])

        # 2. Verify perturbing rollout_logprobs ONLY at observation positions (action_mask == 0)
        # yields bit-exact identical PG loss, KL loss, IS ratios, and updated weights!
        init_params = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}
        init_opt = tr.opt.state_dict()

        st_a = tr.update([s1, s2])
        params_a = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}
        assert any(not torch.equal(params_a[n], init_params[n]) for n in init_params)

        # Restore exact initial weights & optimizer state, then put extreme values at obs positions!
        with torch.no_grad():
            for n, p in tr.stack.named_trainable.items():
                p.copy_(init_params[n])
        tr.opt.load_state_dict(init_opt)

        s1_pert = _Seq(
            ids=list(s1.ids),
            n_prompt=s1.n_prompt,
            adv=s1.adv,
            kind="pg",
            action_mask=list(s1.action_mask or []),
            rollout_logprobs=[-1.0, -1.0, -19.5, 19.5, -1.0, -1.0],
        )
        s2_pert = _Seq(
            ids=list(s2.ids),
            n_prompt=s2.n_prompt,
            adv=s2.adv,
            kind="pg",
            action_mask=list(s2.action_mask or []),
            rollout_logprobs=[-1.2, -1.2, 18.0, -18.0, -1.2, -1.2],
        )
        st_b = tr.update([s1_pert, s2_pert])
        params_b = {n: p.detach().clone() for n, p in tr.stack.named_trainable.items()}

        assert st_a["loss/pg"] == pytest.approx(st_b["loss/pg"], abs=1e-6)
        assert st_a["loss/kl"] == pytest.approx(st_b["loss/kl"], abs=1e-6)
        assert st_a["rl/is_ratio_mean"] == pytest.approx(st_b["rl/is_ratio_mean"], abs=1e-6)
        assert st_a["rl/is_ratio_max"] == pytest.approx(st_b["rl/is_ratio_max"], abs=1e-6)
        for n in init_params:
            assert torch.allclose(params_a[n], params_b[n], atol=1e-6)
    finally:
        tr.pool.shutdown(wait=False)


# ============================================================================ 3. Clean-Room RL Task Sources


def test_hf_streaming_template_filter_and_harness_hfe_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeStreamingDS:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = list(rows)
            self.shuffle_kwargs: dict[str, Any] | None = None

        def shuffle(self, **kw: Any) -> _FakeStreamingDS:
            self.shuffle_kwargs = dict(kw)
            calls.append({"op": "shuffle", **kw})
            return self

        def __iter__(self) -> Any:
            return iter(self._rows)

    fake_rows = [
        {
            "id": f"r{i}",
            "question": f"What is capital #{i}?",
            "answer": f"City{i}",
            "lang": "en" if i % 2 == 0 else "fr",
        }
        for i in range(20)
    ]

    def _fake_load_dataset(hf_id: str, config: Any = None, **kw: Any) -> _FakeStreamingDS:
        calls.append({"op": "load", "hf_id": hf_id, "config": config, **kw})
        return _FakeStreamingDS(fake_rows)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fake_load_dataset))

    groups = load_rl_tasks(
        {
            "tasks": [
                {
                    "source": "hf",
                    "name": "world_stream",
                    "hf_id": "TIGER-Lab/WebInstruct-verified",
                    "split": "train",
                    "streaming": True,
                    "max_rows": 4,
                    "prompt_field": "question",
                    "answer_field": "answer",
                    "filter_field": "lang",
                    "filter_values": ["en"],
                    "prompt_template": "Q: {prompt}\nFinal line: Answer: <answer>",
                    "verifier": "scorer:hle",
                    "weight": 0.25,
                },
                {
                    "source": "harness",
                    "name": "harness_tri",
                    "builtin_split": "train",
                    "modes": ["oh_my_pi", "codex", "deepseek_dsh"],
                    "max_turns": 3,
                    "weight": 0.50,
                },
                {
                    "source": "hfe_consistency",
                    "name": "hfe_cons",
                    "n_families": 6,
                    "verifier": "hfe_family",
                    "weight": 0.25,
                },
            ]
        },
        seed=42,
    )
    assert len(groups) == 3

    # 1. Streaming HF source with filter + prompt_template
    g_hf_name, g_hf_w, g_hf_tasks = groups[0]
    assert g_hf_name == "world_stream" and g_hf_w == pytest.approx(0.25)
    assert len(g_hf_tasks) == 4
    assert all(t.task_id in {"r0", "r2", "r4", "r6"} for t in g_hf_tasks)
    assert g_hf_tasks[0].prompt.startswith("Q: What is capital #0?\nFinal line:")
    load_call = next(c for c in calls if c["op"] == "load")
    shuf_call = next(c for c in calls if c["op"] == "shuffle")
    assert load_call["streaming"] is True
    assert shuf_call["buffer_size"] == 4

    # 2. Tri-harness source
    g_h_name, g_h_w, g_h_tasks = groups[1]
    assert g_h_name == "harness_tri" and g_h_w == pytest.approx(0.50)
    assert len(g_h_tasks) == 72
    modes_seen = {t.item["harness_mode"] for t in g_h_tasks}
    assert modes_seen == {"oh_my_pi", "codex", "deepseek_dsh"}
    assert all(t.verifier == f"harness:{t.item['harness_mode']}" for t in g_h_tasks)
    assert all(
        isinstance(t.item["harness_task"], HarnessTask) and t.item["harness_task"].max_turns == 3
        for t in g_h_tasks
    )

    # 3. Disjoint HFE consistency family source
    g_f_name, g_f_w, g_f_tasks = groups[2]
    assert g_f_name == "hfe_cons" and g_f_w == pytest.approx(0.25)
    assert len(g_f_tasks) == 6
    flat_hfe_items: list[dict[str, Any]] = []
    for t in g_f_tasks:
        assert t.verifier == "hfe_family"
        assert t.task_id.startswith("hfe_cons::")
        assert len(t.item["variants"]) == 4
        flat_hfe_items.extend(t.item["variants"])
    ov = check_hfe_eval_overlap(flat_hfe_items)
    assert ov["clean"] is True and ov["exact_overlap_count"] == 0 and ov["ngram_overlap_count"] == 0


# ======================================================================== 4. Vitter Algorithm R Stratified Reservoir


def test_task_sampler_vitter_algorithm_r_stratified_reservoir_and_resume() -> None:
    domains = ["math", "world", "harness", "hfe"]
    groups = [
        (dom, 1.0, [RLTask(f"{dom}_{i}", f"p_{i}", "regex", {"pattern": "x"}, dom) for i in range(60)])
        for dom in domains
    ]
    cap = 16
    s = TaskSampler(groups, seed=11, reservoir_per_source=cap)

    # Insert 60 distinct tasks into "math", only 3 tasks into each of the other 3 domains.
    for t in groups[0][2]:
        s.record_pinned(t)
    for dom_idx in (1, 2, 3):
        for t in groups[dom_idx][2][:3]:
            s.record_pinned(t)

    # Exact cap enforcement and seen_passed counters
    assert len(s.reservoirs["math"]) == cap
    assert s.seen_passed["math"] == 60
    assert all(len(s.reservoirs[d]) == 3 and s.seen_passed[d] == 3 for d in ("world", "harness", "hfe"))
    # Vitter Algorithm R must replace some initial items so late items (>= cap) are represented
    math_indices = [int(t.task_id.split("_")[1]) for t in s.reservoirs["math"]]
    assert any(idx >= cap for idx in math_indices)
    assert len(set(math_indices)) == cap
    # Backward-compatible pinned_anchor_pool union
    assert len(s.pinned_anchor_pool) == cap + 9
    assert len(s._pinned_ids) == cap + 9

    # Re-inserting an already-present task must be a deduplicated no-op
    before_seen = s.seen_passed["math"]
    s.record_pinned(s.reservoirs["math"][0])
    assert s.seen_passed["math"] == before_seen

    # Stratified uniform domain replay: despite math having 16 vs 3 tasks, each domain gets ~25% of draws!
    draws = s.next(800, hurt_prob=0.0, pinned_prob=1.0)
    counts = Counter(t.source for t in draws)
    for dom in domains:
        frac = counts[dom] / 800.0
        assert 0.18 <= frac <= 0.32, f"expected ~0.25 stratified draw for {dom}, got {frac:.3f}"

    # Exact state_dict / load_state_dict round-trip
    sd = s.state_dict()
    next_ref = [t.task_id for t in s.next(12, hurt_prob=0.0, pinned_prob=1.0)]
    s2 = TaskSampler(groups, seed=99, reservoir_per_source=cap)
    s2.load_state_dict(sd)
    assert s2.seen_passed == s.seen_passed
    assert {k: [t.task_id for t in v] for k, v in s2.reservoirs.items()} == {
        k: [t.task_id for t in v] for k, v in s.reservoirs.items()
    }
    assert [t.task_id for t in s2.next(12, hurt_prob=0.0, pinned_prob=1.0)] == next_ref

    # Legacy checkpoint (without "reservoirs" key) loads cleanly into reservoirs
    legacy_sd = {k: v for k, v in sd.items() if k not in ("reservoirs", "seen_passed", "reservoir_rng")}
    s3 = TaskSampler(groups, seed=11, reservoir_per_source=cap)
    s3.load_state_dict(legacy_sd)
    assert len(s3.pinned_anchor_pool) == len(s.pinned_anchor_pool)
    assert set(s3.reservoirs.keys()) == set(domains)


# ======================================================================== 5. Multi-Turn Harness Rollout in GRPOTrainer


def test_grpo_multi_turn_harness_rollout_and_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_tasks = build_builtin_harness_tasks("train", seed=0, modes=("oh_my_pi",))
    ht = train_tasks[0]
    ht.max_turns = 2
    gold_files = get_builtin_gold_files(ht.task_id)
    target_rel, gold_content = next(iter(gold_files.items()))
    orig_lines = ht.files[target_rel].splitlines()
    start_anchor = format_hashlines(ht.files[target_rel]).splitlines()[0].split(" | ", 1)[0]
    end_anchor = format_hashlines(ht.files[target_rel]).splitlines()[-1].split(" | ", 1)[0]
    fix_call = (
        "<tool_call>"
        + json.dumps(
            {
                "name": "hashline_edit",
                "arguments": {
                    "path": target_rel,
                    "start_anchor": start_anchor,
                    "end_anchor": end_anchor,
                    "new_content": gold_content,
                },
            }
        )
        + "</tool_call>"
    )
    finish_call = '<tool_call>{"name": "finish", "arguments": {"summary": "fixed root cause"}}</tool_call>'

    cfg = _evo_toy_cfg(
        steps=1,
        tasks=[
            {
                "source": "harness",
                "name": "harness_tri",
                "builtin_split": "train",
                "modes": ["oh_my_pi"],
                "max_turns": 2,
                "max_tasks": 1,
            }
        ],
        harness_group_size=2,
        prompts_per_step=1,
    )
    tr = GRPOTrainer(cfg, str(tmp_path / "harness_rl"))
    try:
        # Force the exact task `ht` in sampler
        tr.sampler.groups[0][2][0] = RLTask(
            ht.task_id,
            ht.description,
            "harness:oh_my_pi",
            {"harness_task": ht, "harness_mode": "oh_my_pi"},
            "harness_tri",
        )
        tok = tr.stack.tokenizer

        # Episode 0: Turn 1 applies gold fix, Turn 2 finishes -> reward=1.0, multi-turn mask has 1s and 0s!
        # Episode 1: Turn 1 outputs plain text (no edit) -> reward=0.0
        turn_scripts = [
            fix_call,
            finish_call,
            "I am unsure how to fix this bug.",
        ]
        call_idx = {"n": 0}

        def _fake_generate(prompts: list[Any], **kw: Any) -> list[list[GenOut]]:
            txt = turn_scripts[min(call_idx["n"], len(turn_scripts) - 1)]
            call_idx["n"] += 1
            tids = tok.encode(txt)
            lps = [-0.5] * len(tids) if kw.get("return_logprobs") else None
            return [[GenOut(txt, tids, logprobs=lps, finish_reason="stop", prompt_tokens=10)]]

        monkeypatch.setattr(tr.gen, "generate", _fake_generate)

        seqs, rstats = tr.rollout()
        assert len(orig_lines) >= 1
        assert rstats["harness/pass_rate"] == pytest.approx(0.5)
        assert rstats["harness/strict_score_mean"] > 0.5
        assert rstats["harness/mean_turns"] == pytest.approx(1.5)
        pg_seqs = [s for s in seqs if s.kind == "pg"]
        assert len(pg_seqs) == 2
        # Episode 0 had 2 turns -> observation tokens between turn 1 & turn 2 MUST be masked 0!
        ep0 = pg_seqs[0]
        assert ep0.action_mask is not None
        assert len(ep0.action_mask) == len(ep0.ids) - ep0.n_prompt
        assert 0 in ep0.action_mask and 1 in ep0.action_mask
        assert ep0.rollout_logprobs is not None and len(ep0.rollout_logprobs) == len(ep0.action_mask)
        assert ep0.adv > 0.0 and pg_seqs[1].adv < 0.0

        # End-to-end GSPO + KL update on multi-turn action_mask sequences
        ustats = tr.update(seqs)
        assert torch.isfinite(torch.tensor(ustats["loss/pg"]))
        assert torch.isfinite(torch.tensor(ustats["loss/kl"]))
        assert ustats["optim/optim/stepped_params"] > 0

        # Empty completion_action_mask episode must be skipped cleanly without crashing
        empty_scripts = [
            (fix_call, tok.encode(fix_call)),
            (finish_call, tok.encode(finish_call)),
            ("", []),
        ]
        e_idx = {"n": 0}

        def _fake_gen_empty(prompts: list[Any], **kw: Any) -> list[list[GenOut]]:
            txt, tids = empty_scripts[min(e_idx["n"], len(empty_scripts) - 1)]
            e_idx["n"] += 1
            lps = [-0.5] * len(tids) if kw.get("return_logprobs") else None
            return [[GenOut(txt, tids, logprobs=lps, finish_reason="stop", prompt_tokens=10)]]

        monkeypatch.setattr(tr.gen, "generate", _fake_gen_empty)
        seqs_empty, _ = tr.rollout()
        pg_empty = [s for s in seqs_empty if s.kind == "pg"]
        assert len(pg_empty) == 1 and any(pg_empty[0].action_mask or [])
    finally:
        tr.pool.shutdown(wait=False)


# ======================================================================== 6. Family-Coupled HFE family_pass^4 Rollout


def test_grpo_hfe_family_coupled_rollout_advantages_and_regret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _evo_toy_cfg(
        steps=1,
        tasks=[{"source": "hfe_consistency", "name": "hfe_cons", "n_families": 2, "verifier": "hfe_family"}],
        hfe_samples_per_variant=2,
        prompts_per_step=1,
    )
    tr = GRPOTrainer(cfg, str(tmp_path / "hfe_rl"))
    try:
        fam_task = tr.sampler.groups[0][2][0]
        variants = fam_task.item["variants"]
        assert len(variants) == 4
        # Pin sampler to always draw fam_task for deterministic scenario testing
        monkeypatch.setattr(tr.sampler, "next", lambda k, **kw: [fam_task])
        monkeypatch.setattr(tr.gen, "encode_prompt", lambda prompt, **kw: [1, 2, 3])

        gen_calls: list[tuple[int, int]] = []

        def _make_gen(plan: list[list[bool]]) -> Any:
            def _fn(prompts: list[Any], **kw: Any) -> list[list[GenOut]]:
                gen_calls.append((len(prompts), int(kw.get("n", 1))))
                out: list[list[GenOut]] = []
                for v_idx, flags in enumerate(plan):
                    ans = str(variants[v_idx]["answer"])
                    row: list[GenOut] = []
                    for s_idx, ok in enumerate(flags):
                        txt = f"Answer: {ans}" if ok else "Answer: WRONG_XYZ_999999"
                        tids = [20 + v_idx, 30 + s_idx, 40]
                        lps = [-0.4, -0.4, -0.4] if kw.get("return_logprobs") else None
                        row.append(GenOut(txt, tids, logprobs=lps, finish_reason="stop", prompt_tokens=3))
                    out.append(row)
                return out

            return _fn

        # Case 1: All 4 variants x 2 samples fail -> 0 PG seqs, family_pass_4=0.0
        gen_calls.clear()
        monkeypatch.setattr(tr.gen, "generate", _make_gen([[False, False]] * 4))
        seqs1, st1 = tr.rollout()
        assert gen_calls == [(4, 2)], "all 4 variants x k_v=2 must execute in ONE batched generate call"
        assert [s for s in seqs1 if s.kind == "pg"] == []
        assert st1["hfe/family_pass_4"] == 0.0
        assert st1["hfe/item_pass_rate"] == 0.0

        # Case 2: 3/4 slip (variant 3 fails) -> strong negative slip penalty on variant 3, positive on 0..2
        monkeypatch.setattr(tr.gen, "generate", _make_gen([[True, True], [True, True], [True, True], [False, False]]))
        seqs2, st2 = tr.rollout()
        pg2 = [s for s in seqs2 if s.kind == "pg"]
        assert len(pg2) == 8
        assert st2["hfe/family_pass_4"] == 0.0
        assert st2["hfe/item_pass_rate"] == pytest.approx(0.75)
        assert pg2[0].adv > 0.0 and pg2[6].adv == pytest.approx(-0.35) and pg2[7].adv == pytest.approx(-0.35)

        # Case 3: Partial within-variant ([True, False] on v0, [True, True] on v1..3) -> within-variant centering
        monkeypatch.setattr(tr.gen, "generate", _make_gen([[True, False], [True, True], [True, True], [True, True]]))
        seqs3, _st3 = tr.rollout()
        pg3 = [s for s in seqs3 if s.kind == "pg"]
        assert len(pg3) == 8
        assert pg3[0].adv > pg3[1].adv  # passing sample beats failing sample within v0

        # Case 4: Full 4/4 family_pass^4 -> +0.35 bonus on all 8 samples & pins family into reservoir!
        monkeypatch.setattr(tr.gen, "generate", _make_gen([[True, True]] * 4))
        seqs4, st4 = tr.rollout()
        pg4 = [s for s in seqs4 if s.kind == "pg"]
        assert len(pg4) == 8
        assert all(s.adv == pytest.approx(0.35) for s in pg4)
        assert st4["hfe/family_pass_4"] == 1.0
        assert st4["hfe/item_pass_rate"] == 1.0
        assert tr.regret_tracker.states[fam_task.task_id].ever_passed is True
        assert fam_task.task_id in tr.sampler._pinned_ids

        # Case 5: Slip after 4/4 mastery -> REGRET_NEWLY_HURT (not masked as pass!)
        monkeypatch.setattr(tr.gen, "generate", _make_gen([[True, True], [True, True], [True, True], [False, False]]))
        seqs5, st5 = tr.rollout()
        assert st5["regret/newly_hurt"] == 1.0
        assert all(s.regret_kind == REGRET_NEWLY_HURT for s in seqs5 if s.kind == "pg")

        # Update runs cleanly on HFE PG sequences
        u_st = tr.update(seqs4)
        assert torch.isfinite(torch.tensor(u_st["loss/pg"]))
        assert u_st["optim/optim/stepped_params"] > 0
    finally:
        tr.pool.shutdown(wait=False)


# ======================================================================== 7. Full GUARD Gate, LR Cooldown & Playbook


def test_gate_soft_hurt_zero_tie_break_and_rollback_lr_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_cfg = {
        "mode": "soft_hurt",
        "eval_at_step_0": True,
        "deterministic_fp32_matmul": True,
        "allow_zero_soft_hurt_on_gain": True,
        "rollback_lr_decay": 0.75,
        "rollback_lr_floor": 0.25,
        "lambda_hurt": 2.0,
        "max_hurt_frac": 0.05,
        "max_bench_drop": 0.15,
        "every": 1,
        "depth": 2,
        "max_len_growth": 1.5,
        "rollback": True,
        "benchmarks": [
            {"name": "bench_a", "weight": 0.5},
            {"name": "bench_b", "weight": 0.5},
        ],
    }
    run_dir = str(tmp_path / "gate_cooldown")
    tr = GRPOTrainer(_evo_toy_cfg(steps=5, gate=gate_cfg, lr=1e-2, fused=False), run_dir)
    try:
        base_a = {f"a{i}": (1.0 if i < 6 else 0.0) for i in range(10)}
        base_b = {f"b{i}": (1.0 if i < 6 else 0.0) for i in range(10)}

        # Scenario 0: baseline -> promoted (mult=1.0)
        # Scenario 1: 2 helped + 1 hurt -> soft_hurt=0.0, score=0.65 > 0.60, hurt_frac=0.05 -> PROMOTED via tie-break!
        # Scenario 2: 4 helped + 2 hurt -> soft_hurt=0.0, score > best, BUT hurt_frac=0.10 > 0.05 -> ROLLED BACK (0.75)
        # Scenario 3: 0 helped + 2 hurt -> rolled back -> mult=0.5625
        # Scenario 4: clean +1 gain -> promoted -> mult recovers smoothly to 0.75!
        scenarios = [
            {"bench_a": base_a, "bench_b": base_b},
            {"bench_a": {**base_a, "a0": 0.0, "a6": 1.0, "a7": 1.0}, "bench_b": base_b},
            {
                "bench_a": {**base_a, "a0": 0.0, "a1": 0.0, "a2": 0.0, "a6": 1.0, "a7": 1.0, "a8": 1.0, "a9": 1.0},
                "bench_b": {**base_b, "b6": 1.0, "b7": 1.0},
            },
            {"bench_a": {**base_a, "a0": 0.0, "a1": 0.0, "a2": 0.0}, "bench_b": base_b},
            {"bench_a": {**base_a, "a0": 0.0, "a6": 1.0, "a7": 1.0, "a8": 1.0}, "bench_b": base_b},
        ]
        det_flags_seen: list[bool] = []
        idx_box = {"i": 0}

        def _fake_rb(name: str, gen: Any, **kw: Any) -> dict[str, Any]:
            det_flags_seen.append(bool(kw.get("deterministic_fp32_matmul", False)))
            return _fake_bench_summary(name, scenarios[idx_box["i"]][name], mean_len=100.0)

        monkeypatch.setattr("qloop.eval.runners.run_benchmark", _fake_rb)

        first_param_name = next(iter(tr.opt.entries))
        base_lr0 = tr.opt.current_lr(first_param_name)
        assert base_lr0 > 0.0
        orig_adamw_lrs = (
            [float(pg["lr"]) for pg in tr.opt._torch_adamw.param_groups]
            if tr.opt._torch_adamw is not None
            else []
        )

        # Step 0 baseline
        g0 = tr.gate()
        assert g0["gate/decision"] == "promoted"
        assert g0["gate/rollback_lr_mult"] == pytest.approx(1.0)
        assert det_flags_seen == [True, True]

        # Step 1: exact Soft-HURT == 0.0 tie-break promotes when net score improves!
        tr.step = 1
        idx_box["i"] = 1
        g1 = tr.gate()
        assert g1["gate/soft_hurt"] == pytest.approx(0.0)
        assert g1["gate/score"] == pytest.approx(0.65)
        assert g1["gate/decision"] == "promoted"
        assert g1["gate/rollback_lr_mult"] == pytest.approx(1.0)

        # Step 2: rollback #1 -> mult=0.75, opt LR scaled cleanly by 0.75
        tr.step = 2
        idx_box["i"] = 2
        g2 = tr.gate()
        assert g2["gate/decision"].startswith("rolled back to")
        assert g2["gate/rollback_lr_mult"] == pytest.approx(0.75)
        assert tr.opt.current_lr(first_param_name) == pytest.approx(base_lr0 * 0.75)
        if tr.opt._torch_adamw is not None:
            assert [float(pg["lr"]) for pg in tr.opt._torch_adamw.param_groups] == pytest.approx(
                [lr0 * 0.75 for lr0 in orig_adamw_lrs]
            )

        # Step 3: rollback #2 -> mult=0.5625
        tr.step = 3
        idx_box["i"] = 3
        g3 = tr.gate()
        assert g3["gate/decision"].startswith("rolled back to")
        assert g3["gate/rollback_lr_mult"] == pytest.approx(0.5625)
        assert tr.opt.current_lr(first_param_name) == pytest.approx(base_lr0 * 0.5625)

        # Persist cooled-down mult and verify _resume() restores it cleanly!
        tr._save_ckpt()
        tr_resumed = GRPOTrainer(_evo_toy_cfg(steps=5, gate=gate_cfg, lr=1e-2, fused=False), run_dir)
        try:
            tr_resumed._resume()
            assert tr_resumed._rollback_lr_mult == pytest.approx(0.5625)
            assert tr_resumed.opt.current_lr(first_param_name) == pytest.approx(base_lr0 * 0.5625)
        finally:
            tr_resumed.pool.shutdown(wait=False)

        # Step 4: non-baseline promotion recovers mult smoothly from 0.5625 -> 0.75
        tr.step = 4
        idx_box["i"] = 4
        g4 = tr.gate()
        assert g4["gate/decision"] == "promoted"
        assert g4["gate/rollback_lr_mult"] == pytest.approx(0.75)
        assert tr.opt.current_lr(first_param_name) == pytest.approx(base_lr0 * 0.75)

        # Verify floor clamp (0.25) after many consecutive rollbacks
        for k in range(8):
            tr.step = 5 + k
            idx_box["i"] = 2
            gk = tr.gate()
            assert gk["gate/rollback_lr_mult"] >= 0.25 - 1e-12
        assert tr._rollback_lr_mult == pytest.approx(0.25)
    finally:
        tr.pool.shutdown(wait=False)


def test_gate_agent_harness_eval_and_live_guard_playbook_outer_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_eval_token = "SECRET_HELD_OUT_HARNESS_PROMPT_XYZ987"
    run_dir = str(tmp_path / "gate_harness_pb")
    gate_cfg = {
        "mode": "soft_hurt",
        "eval_at_step_0": True,
        "deterministic_fp32_matmul": True,
        "every": 1,
        "depth": 2,
        "rollback": True,
        "benchmarks": [
            {"name": "agent_harness_eval", "limit": 2, "max_new_tokens": 64, "weight": 1.0},
        ],
    }
    gp_cfg = {
        "enabled": True,
        "max_chars": 600,
        "beta_hurt": 3.5,
        "gamma_help": 1.5,
        "max_repair_hurt": 2,
        "rejection_ledger_max": 20,
    }
    tr = GRPOTrainer(_evo_toy_cfg(steps=2, gate=gate_cfg, guard_playbook=gp_cfg), run_dir)
    try:
        assert tr.guard_playbook is not None
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        orig_mm = torch.backends.cuda.matmul.allow_tf32
        orig_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        seen_eval_calls: list[dict[str, Any]] = []

        def _fake_eval_harness(gen: Any, tasks: list[Any], **kw: Any) -> dict[str, Any]:
            seen_eval_calls.append(
                {
                    "n_tasks": len(tasks),
                    "depth": kw.get("depth"),
                    "playbook_text": kw.get("playbook_text"),
                    "tf32_mm": bool(torch.backends.cuda.matmul.allow_tf32),
                    "tf32_cd": bool(torch.backends.cudnn.allow_tf32),
                }
            )
            items = [
                {
                    "task_id": t.task_id,
                    "harness_mode": t.harness_mode,
                    "reward": 1.0 if i == 0 else 0.0,
                    "strict_score": 1.0 if i == 0 else 0.25,
                    "turns_used": 2,
                    "meta": {"prompt_secret_not_leaked": secret_eval_token},
                }
                for i, t in enumerate(tasks)
            ]
            return {
                "n_tasks": len(items),
                "pass_rate": 0.5,
                "mean_reward": 0.5,
                "mean_strict_score": 0.625,
                "mean_turns": 2.0,
                "mean_completion_tokens": 24.0,
                "items": items,
                "results": [],
            }

        monkeypatch.setattr("qloop.env.agent_harness.evaluate_harness_benchmark", _fake_eval_harness)

        try:
            # Step 0 gate runs agent_harness_eval inside TF32-off context and writes depth_2.jsonl
            g0 = tr.gate()
            assert g0["gate/decision"] == "promoted"
            assert g0["gate/agent_harness_eval"] == pytest.approx(0.5)
            assert seen_eval_calls[0]["n_tasks"] == 2
            assert seen_eval_calls[0]["depth"] == 2
            assert seen_eval_calls[0]["tf32_mm"] is False and seen_eval_calls[0]["tf32_cd"] is False
            assert seen_eval_calls[0]["playbook_text"] is None
            jpath = Path(run_dir) / "gate" / "step_0000000" / "agent_harness_eval" / "depth_2.jsonl"
            assert jpath.exists()
            lines = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 2

            # Simulate harness training rollout updating harness per-check obedience stats
            tr_h_tasks = build_builtin_harness_tasks("train", seed=0, modes=("oh_my_pi",))
            tr_ht = tr_h_tasks[0]
            tr_ht.max_turns = 1
            h_rl_task = RLTask(
                tr_ht.task_id,
                tr_ht.description,
                "harness:oh_my_pi",
                {"harness_task": tr_ht, "harness_mode": "oh_my_pi"},
                "harness_tri",
            )
            monkeypatch.setattr(tr.sampler, "next", lambda k, **kw: [h_rl_task])
            monkeypatch.setattr(tr.gen, "encode_prompt", lambda prompt, **kw: [1, 2, 3])
            monkeypatch.setattr(
                tr.gen,
                "generate",
                lambda prompts, **kw: [
                    [GenOut("plain text without tool call", [10, 11], finish_reason="stop", prompt_tokens=3)]
                    for _ in prompts
                ],
            )
            _, rstats = tr.rollout()
            assert "guard/playbook_chars" in rstats and "guard/n_rules" in rstats and "guard/n_pinned" in rstats
            assert any(k.startswith("harness:") for k in tr._curr_check_obey)

            # Step 1 gate proposes & commits compact O(1) harness playbook rule without leaking held-out text
            tr.step = 1
            g1 = tr.gate()
            assert g1["guard/n_rules"] >= 1.0
            assert 0.0 < g1["guard/playbook_chars"] <= 600.0
            rendered = tr.guard_playbook.render(domain="harness")
            assert len(rendered) <= 600
            assert secret_eval_token not in rendered
            assert tr_ht.title not in rendered

            # Next gate injects active harness playbook_text into evaluate_harness_benchmark
            tr.step = 2
            tr.gate()
            assert seen_eval_calls[-1]["playbook_text"] is not None
            assert "[harness]" in seen_eval_calls[-1]["playbook_text"]

            # Checkpoint round-trip persists guard_playbook rules + check obedience state
            tr._save_ckpt()
            tr2 = GRPOTrainer(_evo_toy_cfg(steps=2, gate=gate_cfg, guard_playbook=gp_cfg), run_dir)
            try:
                tr2._resume()
                assert tr2.guard_playbook is not None
                assert len(tr2.guard_playbook.rules) == len(tr.guard_playbook.rules)
                assert tr2.guard_playbook.render() == tr.guard_playbook.render()
                assert tr2._prev_check_obey == tr._prev_check_obey
            finally:
                tr2.pool.shutdown(wait=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_mm
            torch.backends.cudnn.allow_tf32 = orig_cd
    finally:
        tr.pool.shutdown(wait=False)


# ============================================================================ 8. Stage U7 Config Validation & Hygiene


def test_s7_evo_rsi_v2_guard_harness_config_and_hygiene() -> None:
    cfg_path = ROOT / "configs" / "stages" / "s7_evo_rsi_v2_guard_harness.yaml"
    assert cfg_path.exists()
    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE)
    assert "opus46" not in raw.lower()

    cfg = load_config(str(cfg_path))
    assert cfg.stage == "s7_evo_rsi_v2_guard_harness"
    assert cfg.stage_type == "rl"
    assert cfg.run.name == "s7_evo_rsi_v2_guard_harness"
    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert int(cfg.train.steps) == 32
    assert int(cfg.train.ckpt_every) == 8
    assert cfg.train.sha256_frozen_experts is True
    assert float(cfg.train.optim.lr) == pytest.approx(4.0e-6)
    assert float(cfg.train.optim.lr_mult.expert_deltas) == pytest.approx(2.0)
    assert float(cfg.train.optim.lr_mult.loop_adapters) == pytest.approx(0.25)
    assert int(cfg.train.optim.warmup_steps) == 4
    assert float(cfg.rl.kl_coef) == pytest.approx(0.05)
    assert cfg.rl.kl_ref_mode == "init_weights"
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.adv_norm == "mean"
    assert int(cfg.rl.group_size) == 8
    assert int(cfg.rl.harness_group_size) == 4
    assert int(cfg.rl.hfe_samples_per_variant) == 2
    assert int(cfg.rl.prompts_per_step) == 4
    assert int(cfg.rl.harness_max_new_tokens_per_turn) == 512
    assert int(cfg.rl.max_new_tokens) == 2048

    # Clean-room 4-domain task mixture weights sum to 1.0
    tasks = list(cfg.rl.tasks)
    assert [t["name"] for t in tasks] == [
        "harness_tri",
        "dapo_math",
        "supergpqa",
        "webinstruct_world",
        "hotpot_world",
        "hfe_consistency",
    ]
    assert sum(float(t["weight"]) for t in tasks) == pytest.approx(1.0)
    assert tasks[0]["source"] == "harness" and tasks[0]["builtin_split"] == "train"
    assert tasks[3]["streaming"] is True and tasks[4]["streaming"] is True
    assert tasks[5]["source"] == "hfe_consistency" and int(tasks[5]["n_families"]) == 120

    # SIRSI + GUARD playbook + Gate config validation
    SIRSIConfig.from_dict(dict(cfg.rl.sirsi))
    gp_dict = {k: v for k, v in dict(cfg.rl.guard_playbook).items() if k != "enabled"}
    assert cfg.rl.guard_playbook.enabled is True
    gp = GuardPlaybookConfig.from_dict(gp_dict)
    assert gp.max_chars == 2400

    gate = cfg.rl.gate
    assert gate.mode == "soft_hurt"
    assert gate.eval_at_step_0 is True
    assert gate.deterministic_fp32_matmul is True
    assert gate.allow_zero_soft_hurt_on_gain is True
    assert float(gate.rollback_lr_decay) == pytest.approx(0.75)
    assert float(gate.rollback_lr_floor) == pytest.approx(0.25)
    assert float(gate.lambda_hurt) == pytest.approx(2.0)
    assert float(gate.max_hurt_frac) == pytest.approx(0.05)
    assert float(gate.max_bench_drop) == pytest.approx(0.03)
    assert int(gate.every) == 8 and int(gate.depth) == 2
    assert float(gate.max_len_growth) == pytest.approx(1.35)
    benches = list(gate.benchmarks)
    assert [b["name"] for b in benches] == [
        "aime_2026",
        "gpqa_diamond",
        "hfe_floor_eval",
        "agent_harness_eval",
    ]
    assert sum(float(b["weight"]) for b in benches) == pytest.approx(1.0)

    # Hygiene across all touched source & config files
    for rel in (
        "src/qloop/train/rl.py",
        "src/qloop/eval/runners.py",
        "configs/stages/s7_evo_rsi_v2_guard_harness.yaml",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert not re.search(r"\bHBM\b", txt, flags=re.IGNORECASE), f"forbidden HBM in {rel}"
        assert "opus46" not in txt.lower(), f"forbidden opus46 in {rel}"
