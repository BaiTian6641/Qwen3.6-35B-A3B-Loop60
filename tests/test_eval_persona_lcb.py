"""Tests for eval `--persona` wiring and script-free LiveCodeBench HF JSONL loading."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from qloop.eval import registry as R
from qloop.eval import sprint2_reasoning as SR
from qloop.eval.generate import Generator
from qloop.eval.runners import run_benchmark
from qloop.eval.testing import ByteTokenizer, ScriptedLM
from qloop.persona import resolve_system_prompt

_AIME_ROWS = [
    {"problem_idx": 1, "problem": "What is 6 * 7?", "answer": "42"},
    {"problem_idx": 2, "problem": "What is 40 + 2?", "answer": "42"},
]


class _PromptCapturingGenerator:
    """Thin wrapper around Generator that records every prompt batch passed to `generate()`."""

    def __init__(self, inner: Generator) -> None:
        self.inner = inner
        self.loop_controller = inner.loop_controller
        self.batch_size = inner.batch_size
        self.seen_prompts: list[list[dict[str, Any]]] = []

    def generate(self, prompts: list[list[dict[str, Any]]], **kw: Any) -> Any:
        for msgs in prompts:
            self.seen_prompts.append([dict(m) for m in msgs])
        return self.inner.generate(prompts, **kw)


def _make_capturing_gen(text: str = r"Answer: \boxed{42}") -> _PromptCapturingGenerator:
    return _PromptCapturingGenerator(Generator(ScriptedLM.from_text(text), ByteTokenizer()))


# ==============================================================================
# 1. `run_benchmark(..., persona=...)` prompt injection & backward compatibility
# ==============================================================================


def test_run_benchmark_persona_prompt_wrapping_and_raw_noop(tmp_path: Path) -> None:
    expected_sys = resolve_system_prompt("grounded_peer")
    assert expected_sys is not None

    # persona="grounded_peer" prepends system prompt and records persona in cfg + summary
    gen_peer = _make_capturing_gen()
    out_peer = tmp_path / "peer"
    summ_peer = run_benchmark(
        "aime_2026",
        gen_peer,
        depths=[1],
        max_new_tokens=32,
        out_dir=str(out_peer),
        offline_items=_AIME_ROWS,
        persona="grounded_peer",
    )
    assert summ_peer["persona"] == "grounded_peer"
    assert len(gen_peer.seen_prompts) == 2
    for msgs in gen_peer.seen_prompts:
        assert len(msgs) == 2
        assert msgs[0] == {"role": "system", "content": expected_sys}
        assert msgs[1]["role"] == "user"
    cfg_peer = json.loads((out_peer / "aime_2026" / "run_config.json").read_text(encoding="utf-8"))
    assert cfg_peer["persona"] == "grounded_peer"

    # persona=None leaves messages completely unmodified and omits "persona" from cfg
    gen_none = _make_capturing_gen()
    out_none = tmp_path / "none"
    summ_none = run_benchmark(
        "aime_2026",
        gen_none,
        depths=[1],
        max_new_tokens=32,
        out_dir=str(out_none),
        offline_items=_AIME_ROWS,
        persona=None,
    )
    assert summ_none["persona"] == "raw"
    assert len(gen_none.seen_prompts) == 2
    for msgs in gen_none.seen_prompts:
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
    cfg_none = json.loads((out_none / "aime_2026" / "run_config.json").read_text(encoding="utf-8"))
    assert "persona" not in cfg_none

    # persona="raw" behaves identically to persona=None (zero behavior or cache-hash drift)
    gen_raw = _make_capturing_gen()
    out_raw = tmp_path / "raw"
    summ_raw = run_benchmark(
        "aime_2026",
        gen_raw,
        depths=[1],
        max_new_tokens=32,
        out_dir=str(out_raw),
        offline_items=_AIME_ROWS,
        persona="raw",
    )
    assert summ_raw["persona"] == "raw"
    assert gen_raw.seen_prompts == gen_none.seen_prompts
    cfg_raw = json.loads((out_raw / "aime_2026" / "run_config.json").read_text(encoding="utf-8"))
    assert "persona" not in cfg_raw
    assert summ_raw["run_identity"]["config_hash"] == summ_none["run_identity"]["config_hash"]
    assert summ_peer["run_identity"]["config_hash"] != summ_none["run_identity"]["config_hash"]

    # Invalid persona fails fast before running generator or writing cache
    gen_bad = _make_capturing_gen()
    out_bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="Unknown persona"):
        run_benchmark(
            "aime_2026",
            gen_bad,
            depths=[1],
            max_new_tokens=32,
            out_dir=str(out_bad),
            offline_items=_AIME_ROWS,
            persona="definitely_not_a_persona",
        )
    assert gen_bad.seen_prompts == []
    assert not (out_bad / "aime_2026").exists()


# ==============================================================================
# 2. Cache identity safety between `raw` / `None` and `grounded_peer`
# ==============================================================================


def test_run_benchmark_persona_cache_identity_safety(tmp_path: Path) -> None:
    shared_dir = tmp_path / "shared_cache"
    gen1 = _make_capturing_gen()
    run_benchmark(
        "aime_2026",
        gen1,
        depths=[1],
        max_new_tokens=32,
        out_dir=str(shared_dir),
        offline_items=_AIME_ROWS,
        persona=None,
    )
    assert len(gen1.seen_prompts) == 2

    # Same out_dir with persona="grounded_peer" MUST raise cache identity mismatch
    gen2 = _make_capturing_gen()
    with pytest.raises(ValueError, match="eval cache identity mismatch"):
        run_benchmark(
            "aime_2026",
            gen2,
            depths=[1],
            max_new_tokens=32,
            out_dir=str(shared_dir),
            offline_items=_AIME_ROWS,
            persona="grounded_peer",
        )
    assert gen2.seen_prompts == []

    # Same out_dir with persona="raw" is equivalent to persona=None and resumes cleanly
    gen_raw_resume = _make_capturing_gen()
    summ_resumed = run_benchmark(
        "aime_2026",
        gen_raw_resume,
        depths=[1],
        max_new_tokens=32,
        out_dir=str(shared_dir),
        offline_items=_AIME_ROWS,
        persona="raw",
    )
    assert gen_raw_resume.seen_prompts == []
    assert summ_resumed["persona"] == "raw"

    # Reverse direction: grounded_peer cache -> persona=None MUST also raise mismatch
    peer_only_dir = tmp_path / "peer_cache"
    run_benchmark(
        "aime_2026",
        _make_capturing_gen(),
        depths=[1],
        max_new_tokens=32,
        out_dir=str(peer_only_dir),
        offline_items=_AIME_ROWS,
        persona="grounded_peer",
    )
    with pytest.raises(ValueError, match="eval cache identity mismatch"):
        run_benchmark(
            "aime_2026",
            _make_capturing_gen(),
            depths=[1],
            max_new_tokens=32,
            out_dir=str(peer_only_dir),
            offline_items=_AIME_ROWS,
            persona=None,
        )

    # Separate out_dirs succeed cleanly for both None and grounded_peer
    out_a = tmp_path / "sep_raw"
    out_b = tmp_path / "sep_peer"
    sa = run_benchmark(
        "aime_2026",
        _make_capturing_gen(),
        depths=[1],
        max_new_tokens=32,
        out_dir=str(out_a),
        offline_items=_AIME_ROWS,
        persona=None,
    )
    sb = run_benchmark(
        "aime_2026",
        _make_capturing_gen(),
        depths=[1],
        max_new_tokens=32,
        out_dir=str(out_b),
        offline_items=_AIME_ROWS,
        persona="grounded_peer",
    )
    assert sa["persona"] == "raw" and sb["persona"] == "grounded_peer"
    assert sa["depths"]["native"]["n_items"] == 2 and sb["depths"]["native"]["n_items"] == 2


# ==============================================================================
# 3. Script-free `livecodebench` (`release_v6`) HF JSONL loader + date filtering
# ==============================================================================


def test_livecodebench_hf_jsonl_loader_and_date_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = R.get_spec("livecodebench")
    assert spec.hf_id == "livecodebench/code_generation_lite"
    assert spec.config == "release_v6"
    assert spec.split == "test"
    assert spec.verified is True
    assert spec.extra.get("min_contest_date") == "2025-02-01"
    assert spec.extra.get("hf_jsonl_files") == ["test5.jsonl", "test6.jsonl"]

    # Ensure datasets.load_dataset is NEVER touched (datasets>=4.0 script-free safety)
    def _forbid_datasets(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"datasets.load_dataset must not be called for livecodebench: {args} {kwargs}")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid_datasets))

    test5_path = tmp_path / "test5.jsonl"
    test6_path = tmp_path / "test6.jsonl"
    test5_rows = [
        {
            "question_id": "lcb_pre_cutoff",
            "question_content": "Old problem before Feb 2025",
            "contest_date": "2025-01-20T00:00:00",
            "public_test_cases": json.dumps([{"input": "", "output": "0\n", "testtype": "stdin"}]),
            "private_test_cases": "",
            "metadata": "{}",
            "starter_code": "",
        },
        {
            "question_id": "lcb_boundary",
            "question_content": "Print 1",
            "contest_date": "2025-02-01T00:00:00",
            "public_test_cases": json.dumps([{"input": "", "output": "1\n", "testtype": "stdin"}]),
            "private_test_cases": "",
            "metadata": "{}",
            "starter_code": "",
        },
        {
            "question_id": "lcb_shared",
            "question_content": "Canonical from test5",
            "contest_date": "2025-02-10T00:00:00",
            "public_test_cases": json.dumps([{"input": "", "output": "2\n", "testtype": "stdin"}]),
            "private_test_cases": "",
            "metadata": "{}",
            "starter_code": "",
        },
    ]
    test6_rows = [
        {
            "question_id": "lcb_shared",
            "question_content": "Duplicate from test6 should be skipped",
            "contest_date": "2025-02-10T00:00:00",
            "public_test_cases": json.dumps([{"input": "", "output": "999\n", "testtype": "stdin"}]),
            "private_test_cases": "",
            "metadata": "{}",
            "starter_code": "",
        },
        {
            "question_id": "lcb_march",
            "question_content": "Print 3",
            "contest_date": "2025-03-15T00:00:00",
            "public_test_cases": json.dumps([{"input": "", "output": "3\n", "testtype": "stdin"}]),
            "private_test_cases": "",
            "metadata": "{}",
            "starter_code": "",
        },
    ]
    test5_path.write_text("\n".join(json.dumps(r) for r in test5_rows) + "\n", encoding="utf-8")
    test6_path.write_text("\n\n" + "\n".join(json.dumps(r) for r in test6_rows) + "\n", encoding="utf-8")

    file_map = {"test5.jsonl": str(test5_path), "test6.jsonl": str(test6_path)}
    download_calls: list[dict[str, Any]] = []

    def _fake_hf_hub_download(
        repo_id: str,
        filename: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: str | None = None,
    ) -> str:
        download_calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": repo_type,
                "revision": revision,
                "token": token,
            }
        )
        return file_map[filename]

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_fake_hf_hub_download))

    raw_rows = list(R._load_hf_rows(spec, token="tok_test"))
    assert [r["question_id"] for r in raw_rows] == ["lcb_pre_cutoff", "lcb_boundary", "lcb_shared", "lcb_march"]
    assert raw_rows[2]["question_content"] == "Canonical from test5"
    assert download_calls == [
        {
            "repo_id": "livecodebench/code_generation_lite",
            "filename": "test5.jsonl",
            "repo_type": "dataset",
            "revision": None,
            "token": "tok_test",
        },
        {
            "repo_id": "livecodebench/code_generation_lite",
            "filename": "test6.jsonl",
            "repo_type": "dataset",
            "revision": None,
            "token": "tok_test",
        },
    ]

    # load_items applies min_contest_date >= 2025-02-01 and adapts rows cleanly
    items = R.load_items(spec, token="tok_test")
    assert [it["id"] for it in items] == ["lcb_boundary", "lcb_shared", "lcb_march"]
    assert items[0]["public_tests"][0]["output"] == "1\n"
    assert items[1]["question"] == "Canonical from test5"
    assert items[2]["contest_date"] == "2025-03-15T00:00:00"


# ==============================================================================
# 4. `sprint2_reasoning` CLI `--persona` arg parsing & end-to-end forwarding
# ==============================================================================


def test_sprint2_reasoning_cli_persona_arg_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ap = SR.build_arg_parser()
    assert ap.parse_args([]).persona is None
    assert ap.parse_args(["--persona", "grounded_peer"]).persona == "grounded_peer"
    assert ap.parse_args(["--persona", "reasoning_crisp"]).persona == "reasoning_crisp"

    # End-to-end forwarding check through run_sprint2_reasoning -> run_benchmark -> Generator.generate
    captured_prompts: list[list[dict[str, Any]]] = []
    orig_generate = Generator.generate

    def _recording_generate(self: Generator, prompts: Any, **kw: Any) -> Any:
        # Ignore the 1-prompt throughput probe (`Compute 17 * 23`), capture benchmark prompts
        for msgs in prompts:
            if any("6 * 7" in str(m.get("content", "")) for m in msgs):
                captured_prompts.append([dict(m) for m in msgs])
        return orig_generate(self, prompts, **kw)

    monkeypatch.setattr(Generator, "generate", _recording_generate)

    def _scripted_arm_factory() -> tuple[Any, str | None]:
        stack = types.SimpleNamespace(
            model=ScriptedLM.from_text(r"\boxed{42}"),
            tokenizer=ByteTokenizer(),
            loop=None,
            lsa=None,
            gdn2=None,
            d1_lora=None,
        )
        return stack, None

    arm = SR.ArmConfig(name="toy_arm", model_id="toy-scripted")
    budget = SR.BenchmarkBudget(name="aime_2026", limit=1, n_samples=1, max_new_tokens=16, temperature=0.0)

    out_peer = tmp_path / "s2_peer"
    report_peer = SR.run_sprint2_reasoning(
        [arm],
        benchmarks=[budget],
        out_dir=out_peer,
        baseline_arm="toy_arm",
        probe_max_new_tokens=4,
        offline_items={"aime_2026": _AIME_ROWS[:1]},
        arm_factories={"toy_arm": _scripted_arm_factory},
        persona="grounded_peer",
    )
    assert report_peer["persona"] == "grounded_peer"
    saved_json = json.loads((out_peer / "sprint2_reasoning.json").read_text(encoding="utf-8"))
    assert saved_json["persona"] == "grounded_peer"
    assert "`grounded_peer`" in (out_peer / "sprint2_reasoning.md").read_text(encoding="utf-8")
    assert len(captured_prompts) == 1
    assert captured_prompts[0][0] == {"role": "system", "content": resolve_system_prompt("grounded_peer")}

    # Default persona=None records "raw" and leaves prompts untouched
    captured_prompts.clear()
    out_raw = tmp_path / "s2_raw"
    report_raw = SR.run_sprint2_reasoning(
        [arm],
        benchmarks=[budget],
        out_dir=out_raw,
        baseline_arm="toy_arm",
        probe_max_new_tokens=4,
        offline_items={"aime_2026": _AIME_ROWS[:1]},
        arm_factories={"toy_arm": _scripted_arm_factory},
    )
    assert report_raw["persona"] == "raw"
    assert len(captured_prompts) == 1
    assert len(captured_prompts[0]) == 1 and captured_prompts[0][0]["role"] == "user"

    # Invalid persona fails fast before invoking arm factories
    factory_called = False

    def _forbid_factory() -> tuple[Any, str | None]:
        nonlocal factory_called
        factory_called = True
        return _scripted_arm_factory()

    with pytest.raises(ValueError, match="Unknown persona"):
        SR.run_sprint2_reasoning(
            [arm],
            benchmarks=[budget],
            out_dir=tmp_path / "s2_bad",
            baseline_arm="toy_arm",
            offline_items={"aime_2026": _AIME_ROWS[:1]},
            arm_factories={"toy_arm": _forbid_factory},
            persona="unknown_persona_xyz",
        )
    assert factory_called is False
