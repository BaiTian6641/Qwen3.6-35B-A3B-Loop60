"""Unit tests for cross-VM `checkpoint_sha` equivalence and small-sample eval stats."""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import pytest

from qloop.eval.generate import GenOut
from qloop.eval.runners import (
    checkpoint_sha_equivalent,
    paired_mcnemar_summary,
    run_benchmark,
    summarize_records,
    wilson_ci95,
)
from qloop.eval.sprint2_audit import (
    build_smoke_cpu_stack,
    build_sprint2_run_identity,
    save_cached_json,
    verify_or_load_cached_json,
)
from qloop.eval.testing import build_toy_generator

_LOOP_SPEC = {"prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24}
_AIME_ITEMS = [
    {"problem_idx": 1, "problem": "What is 6*7?", "answer": "42"},
    {"problem_idx": 2, "problem": "What is 40+2?", "answer": "42"},
    {"problem_idx": 3, "problem": "What is 3+4?", "answer": "7"},
]


class _CountingGenerator:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[int, Any]] = []
        self.loop_controller = inner.loop_controller
        self.batch_size = inner.batch_size

    def generate(self, prompts: list[Any], **kw: Any) -> Any:
        self.calls.append((len(prompts), kw.get("depth")))
        return self.inner.generate(prompts, **kw)


class _StubModelLessGenerator:
    """Generator without `.model`, producing `stub:` or `path:`-only checkpoint SHAs."""

    def __init__(self, tag: str, response: str = r"\boxed{42}") -> None:
        self.tag = tag
        self.response = response
        self.loop_controller = None
        self.batch_size = 1

    def generate(self, prompts: list[Any], *, n: int = 1, **_: Any) -> list[list[GenOut]]:
        return [
            [GenOut(text=self.response, token_ids=[1, 2], finish_reason="stop", prompt_tokens=4) for _ in range(n)]
            for _ in prompts
        ]


class _FakeLoopController:
    def __init__(self, active_passes: int = 2) -> None:
        self.active_passes = active_passes


class _DepthSensitiveGenerator:
    """Deterministic multi-depth generator whose correctness varies cleanly by (item, depth)."""

    def __init__(self, depth_correct_items: dict[int, set[int]], answers: dict[int, str]) -> None:
        self.depth_correct_items = depth_correct_items
        self.answers = answers
        self.loop_controller = _FakeLoopController(active_passes=2)
        self.batch_size = 4
        self.tag = "depth-sensitive-stub"

    def _prompt_text(self, prompt: Any) -> str:
        if isinstance(prompt, list):
            return " ".join(str(m.get("content", "")) for m in prompt)
        return str(prompt)

    def generate(self, prompts: list[Any], *, n: int = 1, depth: int | None = None, **_: Any) -> list[list[GenOut]]:
        d = int(depth) if depth is not None else 1
        correct_set = self.depth_correct_items.get(d, set())
        out: list[list[GenOut]] = []
        for p in prompts:
            txt = self._prompt_text(p)
            matched_idx = None
            for idx in self.answers:
                if f"ITEM_{idx}:" in txt:
                    matched_idx = idx
                    break
            assert matched_idx is not None, f"Unrecognized prompt: {txt!r}"
            ans = self.answers[matched_idx] if matched_idx in correct_set else "999"
            sample = GenOut(text=rf"\boxed{{{ans}}}", token_ids=[1, 2, 3], finish_reason="stop", prompt_tokens=8)
            out.append([sample for _ in range(n)])
        return out


# ==============================================================================
# 1. Cross-VM `checkpoint_sha` Equivalence
# ==============================================================================


def test_checkpoint_sha_equivalent_rules() -> None:
    # Exact equality always passes
    assert checkpoint_sha_equivalent("path:aaa|weights:w1", "path:aaa|weights:w1") is True
    assert checkpoint_sha_equivalent("path:aaa", "path:aaa") is True
    assert checkpoint_sha_equivalent("stub:abc", "stub:abc") is True
    assert checkpoint_sha_equivalent("explicit-sha", "explicit-sha") is True
    assert checkpoint_sha_equivalent(None, None) is True

    # Different path/ref prefix with identical valid `weights:` token -> equivalent
    assert checkpoint_sha_equivalent("path:aaa|weights:deadbeef", "path:bbb|weights:deadbeef") is True
    assert checkpoint_sha_equivalent("ref:aaa|weights:deadbeef", "path:bbb|weights:deadbeef") is True
    assert checkpoint_sha_equivalent("weights:deadbeef", "path:bbb|weights:deadbeef") is True

    # Different weights digest at same OR different path -> NOT equivalent
    assert checkpoint_sha_equivalent("path:aaa|weights:deadbeef", "path:aaa|weights:cafebabe") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:deadbeef", "path:bbb|weights:cafebabe") is False

    # Strict fallback for `path:`-only, `stub:`, `ref:`, or explicit opaque SHAs
    assert checkpoint_sha_equivalent("path:aaa", "path:bbb") is False
    assert checkpoint_sha_equivalent("stub:aaa", "stub:bbb") is False
    assert checkpoint_sha_equivalent("ref:aaa", "ref:bbb") is False
    assert checkpoint_sha_equivalent("sha-v1", "sha-v2") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:deadbeef", "path:aaa") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:deadbeef", "stub:deadbeef") is False

    # Empty, whitespace-only, or multiple distinct `weights:` tokens -> rejected
    assert checkpoint_sha_equivalent("path:aaa|weights:", "path:bbb|weights:") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:   ", "path:bbb|weights:   ") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:111|weights:222", "path:bbb|weights:111") is False
    assert checkpoint_sha_equivalent("path:aaa|weights:111|weights:", "path:bbb|weights:111") is False
    assert checkpoint_sha_equivalent(None, "path:aaa|weights:111") is False
    assert checkpoint_sha_equivalent(123, "path:aaa|weights:111") is False


def test_run_benchmark_cross_vm_moved_symlink_and_dir_resumes_seamlessly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    vm1_dir = tmp_path / "vm1_hf_cache" / "ckpt_step_100"
    vm1_dir.mkdir(parents=True)
    (vm1_dir / "trainable.pt").write_bytes(b"weights-v1")

    vm2_real_dir = tmp_path / "vm2_hf_cache" / "snapshots" / "abc123"
    vm2_real_dir.mkdir(parents=True)
    (vm2_real_dir / "trainable.pt").write_bytes(b"weights-v1")
    vm2_symlink = tmp_path / "vm2_symlink_ckpt"
    os.symlink(vm2_real_dir, vm2_symlink)

    out_dir = str(tmp_path / "eval_out")
    gen_vm1 = _CountingGenerator(build_toy_generator(seed=7, loop_spec=_LOOP_SPEC))
    s1 = run_benchmark(
        "aime_2026",
        gen_vm1,
        limit=2,
        depths=[1, 2],
        max_new_tokens=4,
        out_dir=out_dir,
        offline_items=_AIME_ITEMS,
        model_id="qwen36-loop64-s2",
        checkpoint_path=str(vm1_dir),
    )
    sha1 = s1["run_identity"]["checkpoint_sha"]
    assert sha1.startswith("path:") and "|weights:" in sha1
    assert sum(n for n, _ in gen_vm1.calls) == 4  # 2 items x 2 depths

    # Simulate VM rollover: fresh generator with identical weights loaded from moved symlink path
    gen_vm2 = _CountingGenerator(build_toy_generator(seed=7, loop_spec=_LOOP_SPEC))
    with caplog.at_level(logging.INFO, logger="qloop"):
        s2 = run_benchmark(
            "aime_2026",
            gen_vm2,
            limit=3,
            depths=[1, 2],
            max_new_tokens=4,
            out_dir=out_dir,
            offline_items=_AIME_ITEMS,
            model_id="qwen36-loop64-s2",
            checkpoint_path=str(vm2_symlink),
        )
    sha2 = s2["run_identity"]["checkpoint_sha"]
    assert sha2.startswith("path:") and "|weights:" in sha2
    assert sha1 != sha2  # path digest changed across VM symlink/dir relocation
    assert checkpoint_sha_equivalent(sha1, sha2) is True

    # Items 1 & 2 were reused from cache; only item 3 ran at each depth
    assert sum(n for n, _ in gen_vm2.calls) == 2
    assert s2["depths"]["1"]["n_items"] == 3
    assert s2["depths"]["2"]["n_items"] == 3
    assert any("matching weights digest" in rec.message for rec in caplog.records)


def test_run_benchmark_different_weights_and_non_weight_shas_still_raise(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    ckpt_a.mkdir()
    ckpt_b.mkdir()
    (ckpt_a / "trainable.pt").write_bytes(b"weights-a")
    (ckpt_b / "trainable.pt").write_bytes(b"weights-b")

    out_dir = str(tmp_path / "eval_weights")
    gen_a = build_toy_generator(seed=10, loop_spec=_LOOP_SPEC)
    run_benchmark(
        "aime_2026",
        gen_a,
        limit=1,
        depths=[1, 2],
        max_new_tokens=4,
        out_dir=out_dir,
        offline_items=_AIME_ITEMS,
        model_id="qwen36-loop64-s2",
        checkpoint_path=str(ckpt_a),
    )

    gen_b = build_toy_generator(seed=11, loop_spec=_LOOP_SPEC)
    # Different weights at SAME path -> MUST raise
    with pytest.raises(ValueError, match="identity mismatch"):
        run_benchmark(
            "aime_2026",
            gen_b,
            limit=2,
            depths=[1, 2],
            max_new_tokens=4,
            out_dir=out_dir,
            offline_items=_AIME_ITEMS,
            model_id="qwen36-loop64-s2",
            checkpoint_path=str(ckpt_a),
        )

    # Different weights at DIFFERENT path -> MUST raise
    with pytest.raises(ValueError, match="identity mismatch"):
        run_benchmark(
            "aime_2026",
            gen_b,
            limit=2,
            depths=[1, 2],
            max_new_tokens=4,
            out_dir=out_dir,
            offline_items=_AIME_ITEMS,
            model_id="qwen36-loop64-s2",
            checkpoint_path=str(ckpt_b),
        )

    # `path:`-only SHA (model-less stub with checkpoint_path) -> moved path MUST raise
    out_path_only = str(tmp_path / "eval_path_only")
    stub = _StubModelLessGenerator(tag="stub-v1")
    s_po = run_benchmark(
        "aime_2026",
        stub,
        limit=1,
        max_new_tokens=8,
        out_dir=out_path_only,
        offline_items=_AIME_ITEMS,
        model_id="stub-model",
        checkpoint_path=str(ckpt_a),
    )
    assert s_po["run_identity"]["checkpoint_sha"].startswith("path:")
    assert "weights:" not in s_po["run_identity"]["checkpoint_sha"]
    with pytest.raises(ValueError, match="identity mismatch"):
        run_benchmark(
            "aime_2026",
            stub,
            limit=2,
            max_new_tokens=8,
            out_dir=out_path_only,
            offline_items=_AIME_ITEMS,
            model_id="stub-model",
            checkpoint_path=str(ckpt_b),
        )

    # `stub:` SHA without `weights:` -> different stub MUST raise
    out_stub_only = str(tmp_path / "eval_stub_only")
    s_st = run_benchmark(
        "aime_2026",
        _StubModelLessGenerator(tag="stub-v1"),
        limit=1,
        max_new_tokens=8,
        out_dir=out_stub_only,
        offline_items=_AIME_ITEMS,
        model_id="stub-model",
    )
    assert s_st["run_identity"]["checkpoint_sha"].startswith("stub:")
    with pytest.raises(ValueError, match="identity mismatch"):
        run_benchmark(
            "aime_2026",
            _StubModelLessGenerator(tag="stub-v2"),
            limit=2,
            max_new_tokens=8,
            out_dir=out_stub_only,
            offline_items=_AIME_ITEMS,
            model_id="stub-model",
        )


def test_sprint2_audit_verify_or_load_cached_json_cross_vm_and_strict_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    st_vm1 = build_smoke_cpu_stack(seed=3, num_passes=2, trained_perturbation=True)
    st_vm2 = build_smoke_cpu_stack(seed=3, num_passes=2, trained_perturbation=True)
    st_diff = build_smoke_cpu_stack(seed=99, num_passes=2, trained_perturbation=True)

    ckpt_vm1 = tmp_path / "vm1_ckpt"
    ckpt_vm1.mkdir()
    (ckpt_vm1 / "trainable.pt").write_bytes(b"weights-v1")

    ckpt_vm2_real = tmp_path / "vm2_real_ckpt"
    ckpt_vm2_real.mkdir()
    (ckpt_vm2_real / "trainable.pt").write_bytes(b"weights-v1")
    ckpt_vm2_link = tmp_path / "vm2_ckpt_link"
    os.symlink(ckpt_vm2_real, ckpt_vm2_link)

    id_vm1 = build_sprint2_run_identity(
        st_vm1["model"],
        arm_name="looped_d2",
        dataset_sha256="abcd" * 16,
        config_payload={"repeats": 3},
        checkpoint_path=str(ckpt_vm1),
        loop=st_vm1["loop"],
    )
    id_vm2 = build_sprint2_run_identity(
        st_vm2["model"],
        arm_name="looped_d2",
        dataset_sha256="abcd" * 16,
        config_payload={"repeats": 3},
        checkpoint_path=str(ckpt_vm2_link),
        loop=st_vm2["loop"],
    )
    assert id_vm1["checkpoint_sha"] != id_vm2["checkpoint_sha"]
    assert "|weights:" in id_vm1["checkpoint_sha"] and "|weights:" in id_vm2["checkpoint_sha"]
    assert checkpoint_sha_equivalent(id_vm1["checkpoint_sha"], id_vm2["checkpoint_sha"]) is True

    cache_file = tmp_path / "sweep_cache.json"
    save_cached_json(cache_file, {"metric": 2.718}, id_vm1)

    # Moved symlink/directory with identical weights loads seamlessly and logs INFO
    with caplog.at_level(logging.INFO, logger="qloop"):
        loaded = verify_or_load_cached_json(cache_file, id_vm2)
    assert loaded is not None and loaded["metric"] == pytest.approx(2.718)
    assert any("matching weights digest" in rec.message for rec in caplog.records)

    # Different weights at SAME path -> MUST raise ValueError("identity mismatch")
    id_diff_same_path = build_sprint2_run_identity(
        st_diff["model"],
        arm_name="looped_d2",
        dataset_sha256="abcd" * 16,
        config_payload={"repeats": 3},
        checkpoint_path=str(ckpt_vm1),
        loop=st_diff["loop"],
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_or_load_cached_json(cache_file, id_diff_same_path)

    # Different weights at DIFFERENT path -> MUST raise ValueError("identity mismatch")
    id_diff_new_path = build_sprint2_run_identity(
        st_diff["model"],
        arm_name="looped_d2",
        dataset_sha256="abcd" * 16,
        config_payload={"repeats": 3},
        checkpoint_path=str(ckpt_vm2_link),
        loop=st_diff["loop"],
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_or_load_cached_json(cache_file, id_diff_new_path)

    # Strict fallback for `path:`-only and `stub:` SHAs without `weights:`
    path_only_cache = tmp_path / "path_only_cache.json"
    id_path_a = dict(id_vm1, checkpoint_sha="path:111111111111")
    id_path_b = dict(id_vm1, checkpoint_sha="path:222222222222")
    save_cached_json(path_only_cache, {"metric": 1.0}, id_path_a)
    assert verify_or_load_cached_json(path_only_cache, id_path_a) is not None
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_or_load_cached_json(path_only_cache, id_path_b)

    stub_cache = tmp_path / "stub_cache.json"
    id_stub_a = dict(id_vm1, checkpoint_sha="stub:aaaa")
    id_stub_b = dict(id_vm1, checkpoint_sha="stub:bbbb")
    save_cached_json(stub_cache, {"metric": 1.0}, id_stub_a)
    assert verify_or_load_cached_json(stub_cache, id_stub_a) is not None
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_or_load_cached_json(stub_cache, id_stub_b)


# ==============================================================================
# 2. Small-Sample Variance Telemetry (Wilson 95% CI + Exact Paired McNemar)
# ==============================================================================


def test_wilson_ci95_boundaries_and_summarize_records() -> None:
    z = 1.959963984540054
    z2 = z * z

    # 0/30 boundary
    lo0, hi0 = wilson_ci95(0, 30)
    assert lo0 == pytest.approx(0.0, abs=1e-12)
    assert hi0 == pytest.approx(z2 / (30.0 + z2), rel=1e-12)
    assert round(hi0, 4) == 0.1135

    # 10/30 interior point
    lo10, hi10 = wilson_ci95(10, 30)
    p = 10.0 / 30.0
    denom = 1.0 + z2 / 30.0
    center = (p + z2 / 60.0) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / 120.0) / 30.0)) / denom
    assert lo10 == pytest.approx(center - half, rel=1e-12)
    assert hi10 == pytest.approx(center + half, rel=1e-12)
    assert [round(lo10, 4), round(hi10, 4)] == [0.1923, 0.5122]

    # 30/30 boundary (exact symmetry with 0/30)
    lo30, hi30 = wilson_ci95(30, 30)
    assert lo30 == pytest.approx(1.0 - hi0, rel=1e-12)
    assert hi30 == pytest.approx(1.0, abs=1e-12)
    assert round(lo30, 4) == 0.8865

    # Degenerate n <= 0 returns uninformative [0, 1]
    assert wilson_ci95(0, 0) == (0.0, 1.0)

    # summarize_records attaches rounded ci95 over item-level mean scores
    recs_30 = [
        {
            "id": str(i),
            "mean_score": 1.0 if i < 10 else 0.0,
            "samples": [{"score": 1.0 if i < 10 else 0.0, "completion_tokens": 5, "finish_reason": "stop"}],
        }
        for i in range(30)
    ]
    summ = summarize_records(recs_30)
    assert summ["ci95"] == [round(lo10, 4), round(hi10, 4)]

    # Multi-sample records omitting top-level `mean_score` still compute ci95 from item means
    recs_multi = [
        {
            "samples": [
                {"score": 1.0, "completion_tokens": 4, "finish_reason": "stop"},
                {"score": 0.0, "completion_tokens": 4, "finish_reason": "stop"},
            ]
        },
        {
            "samples": [
                {"score": 1.0, "completion_tokens": 4, "finish_reason": "stop"},
                {"score": 1.0, "completion_tokens": 4, "finish_reason": "stop"},
            ]
        },
    ]
    summ_multi = summarize_records(recs_multi)
    expected_lo, expected_hi = wilson_ci95(1.5, 2)
    assert summ_multi["ci95"] == [round(expected_lo, 4), round(expected_hi, 4)]

    # Out-of-range or non-finite item mean_score omits `ci95`
    recs_oob = [
        {"id": "1", "mean_score": 1.5, "samples": [{"score": 1.5, "completion_tokens": 2, "finish_reason": "stop"}]}
    ]
    assert "ci95" not in summarize_records(recs_oob)

    recs_nan = [
        {
            "id": "1",
            "mean_score": float("nan"),
            "samples": [{"score": float("nan"), "completion_tokens": 2, "finish_reason": "stop"}],
        }
    ]
    assert "ci95" not in summarize_records(recs_nan)
    assert "ci95" not in summarize_records([])


def test_paired_mcnemar_summary_exact_p_values_and_oracle_union() -> None:
    # 1. Zero discordant pairs (b=0, c=0) -> exact p = 1.0
    s_same = paired_mcnemar_summary(
        {"1": 1.0, "2": 1.0, "3": 1.0, "4": 0.0, "5": 0.0},
        {"1": 1.0, "2": 1.0, "3": 1.0, "4": 0.0, "5": 0.0},
    )
    assert s_same["n_paired"] == 5
    assert s_same["both_pass"] == 3
    assert s_same["a_only"] == 0
    assert s_same["b_only"] == 0
    assert s_same["both_fail"] == 2
    assert s_same["mean_a"] == pytest.approx(0.6)
    assert s_same["mean_b"] == pytest.approx(0.6)
    assert s_same["delta_b_minus_a"] == pytest.approx(0.0)
    assert s_same["oracle_union_rate"] == pytest.approx(0.6)
    assert s_same["mcnemar_exact_p"] == 1.0

    # 2. Asymmetric discordant pairs (b=1, c=5) + unshared IDs ignored
    scores_a = {
        "bp1": 1.0,
        "bp2": 1.0,
        "a1": 1.0,
        "b1": 0.0,
        "b2": 0.0,
        "b3": 0.0,
        "b4": 0.0,
        "b5": 0.0,
        "bf1": 0.0,
        "bf2": 0.0,
        "only_in_a": 1.0,
    }
    scores_b = {
        "bp1": 1.0,
        "bp2": 1.0,
        "a1": 0.0,
        "b1": 1.0,
        "b2": 1.0,
        "b3": 1.0,
        "b4": 1.0,
        "b5": 1.0,
        "bf1": 0.0,
        "bf2": 0.0,
        "only_in_b": 0.0,
    }
    res = paired_mcnemar_summary(scores_a, scores_b)
    assert res["n_paired"] == 10
    assert res["both_pass"] == 2
    assert res["a_only"] == 1
    assert res["b_only"] == 5
    assert res["both_fail"] == 2
    assert res["mean_a"] == pytest.approx(0.3)
    assert res["mean_b"] == pytest.approx(0.7)
    assert res["delta_b_minus_a"] == pytest.approx(0.4)
    assert res["oracle_union_rate"] == pytest.approx(0.8)  # (2 + 1 + 5) / 10
    assert res["mcnemar_exact_p"] == pytest.approx(2 * (math.comb(6, 0) + math.comb(6, 1)) / (2**6))
    assert res["mcnemar_exact_p"] == pytest.approx(14 / 64)

    # 3. Significant discordant split (b=0, c=6) -> p = 2/64 = 0.03125
    sig = paired_mcnemar_summary(
        {f"i{i}": 0.0 for i in range(6)},
        {f"i{i}": 1.0 for i in range(6)},
    )
    assert sig["a_only"] == 0 and sig["b_only"] == 6
    assert sig["oracle_union_rate"] == pytest.approx(1.0)
    assert sig["mcnemar_exact_p"] == pytest.approx(2 / 64)

    # 4. Balanced discordant tie (b=2, c=2) -> clamped to 1.0
    tie = paired_mcnemar_summary(
        {"1": 1.0, "2": 1.0, "3": 0.0, "4": 0.0},
        {"1": 0.0, "2": 0.0, "3": 1.0, "4": 1.0},
    )
    assert tie["mcnemar_exact_p"] == 1.0

    # 5. Custom pass_threshold and empty overlap
    custom = paired_mcnemar_summary({"1": 0.6, "2": 0.8}, {"1": 0.8, "2": 0.8}, pass_threshold=0.75)
    assert custom["both_pass"] == 1 and custom["b_only"] == 1 and custom["a_only"] == 0
    assert custom["mcnemar_exact_p"] == 1.0

    empty = paired_mcnemar_summary({"a": 1.0}, {"b": 0.0})
    assert empty["n_paired"] == 0 and empty["mcnemar_exact_p"] == 1.0

    # 6. Large discordant count avoids float overflow/underflow
    big_a = {str(i): (1.0 if i < 600 else 0.0) for i in range(1200)}
    big_b = {str(i): (0.0 if i < 600 else 1.0) for i in range(1200)}
    big = paired_mcnemar_summary(big_a, big_b)
    assert big["a_only"] == 600 and big["b_only"] == 600 and big["mcnemar_exact_p"] == 1.0


def test_run_benchmark_multi_depth_paired_comparisons_and_ci95(tmp_path: Path) -> None:
    answers = {1: "11", 2: "22", 3: "33", 4: "44", 5: "55", 6: "66"}
    items = [
        {"problem_idx": idx, "problem": f"ITEM_{idx}: Compute answer {idx}.", "answer": ans}
        for idx, ans in answers.items()
    ]
    # d=1 passes {1, 2}; d=2 passes {1, 3, 4, 5}; d=3 passes {1, 2, 3, 4, 5, 6}
    gen = _DepthSensitiveGenerator(
        depth_correct_items={1: {1, 2}, 2: {1, 3, 4, 5}, 3: {1, 2, 3, 4, 5, 6}},
        answers=answers,
    )
    out_dir = str(tmp_path / "multi_depth_eval")
    summary = run_benchmark(
        "aime_2026",
        gen,
        depths=[1, 2, 3],
        max_new_tokens=16,
        out_dir=out_dir,
        offline_items=items,
        model_id="depth-sensitive-test",
    )

    # Per-depth Wilson 95% CIs present and exact
    for d_label, successes in (("1", 2), ("2", 4), ("3", 6)):
        lo, hi = wilson_ci95(successes, 6)
        assert summary["depths"][d_label]["ci95"] == [round(lo, 4), round(hi, 4)]

    # Ordered depth pairs i < j
    pc = summary["paired_comparisons"]
    assert list(pc.keys()) == ["1_vs_2", "1_vs_3", "2_vs_3"]

    c12 = pc["1_vs_2"]
    assert c12["n_paired"] == 6
    assert c12["both_pass"] == 1
    assert c12["a_only"] == 1
    assert c12["b_only"] == 3
    assert c12["both_fail"] == 1
    assert c12["mean_a"] == pytest.approx(2 / 6)
    assert c12["mean_b"] == pytest.approx(4 / 6)
    assert c12["delta_b_minus_a"] == pytest.approx(2 / 6)
    assert c12["oracle_union_rate"] == pytest.approx(5 / 6)
    assert c12["mcnemar_exact_p"] == pytest.approx(2 * (1 + 4) / 16)

    c13 = pc["1_vs_3"]
    assert c13["both_pass"] == 2 and c13["a_only"] == 0 and c13["b_only"] == 4 and c13["both_fail"] == 0
    assert c13["oracle_union_rate"] == pytest.approx(1.0)
    assert c13["mcnemar_exact_p"] == pytest.approx(2 / 16)

    c23 = pc["2_vs_3"]
    assert c23["both_pass"] == 4 and c23["a_only"] == 0 and c23["b_only"] == 2 and c23["both_fail"] == 0
    assert c23["oracle_union_rate"] == pytest.approx(1.0)
    assert c23["mcnemar_exact_p"] == pytest.approx(2 / 4)

    # Persisted summary.json matches returned summary
    saved = json.loads((tmp_path / "multi_depth_eval" / "aime_2026" / "summary.json").read_text(encoding="utf-8"))
    assert saved["paired_comparisons"] == pc
    assert saved["depths"]["1"]["ci95"] == summary["depths"]["1"]["ci95"]

    # Single-depth run omits `paired_comparisons`
    single = run_benchmark(
        "aime_2026",
        gen,
        depths=[1],
        max_new_tokens=16,
        out_dir=str(tmp_path / "single_depth_eval"),
        offline_items=items,
        model_id="depth-sensitive-test",
    )
    assert "paired_comparisons" not in single
