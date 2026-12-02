"""Comprehensive unit tests for Tri-Harness Agentic Sandbox & LEGO-RL Rollout Engine."""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from qloop.data.tokenizer import ToyTokenizer
from qloop.env.agent_harness import (
    HARNESS_MODES,
    HarnessTask,
    SandboxWorkspace,
    adapt_verifiable_python_to_harness,
    apply_codex_patch,
    build_builtin_harness_tasks,
    evaluate_harness_benchmark,
    execute_harness_actions,
    format_hashlines,
    get_builtin_gold_files,
    line_hash,
    load_harness_tasks,
    parse_harness_actions,
    run_multi_turn_harness_rollout,
    verify_workspace,
)
from qloop.eval.generate import Generator, GenOut
from qloop.eval.testing import ByteTokenizer, build_toy_generator

# ============================================================================ helpers & mock generator


class MockHarnessGenerator:
    """Offline deterministic Generator mock supporting str/chat prompts and per-turn scripted replies."""

    def __init__(self, turns: Sequence[str], tokenizer: Any | None = None, *, return_logprobs: bool = True) -> None:
        self.turns = list(turns)
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self._emit_lps = return_logprobs
        self.calls: list[Any] = []
        self.encoded_prompts: list[list[int]] = []
        self.recorded_turn_lps: list[list[float]] = []
        self.received_lp_temps: list[float | None] = []

    def render_prompt(self, prompt: Any) -> str:
        if isinstance(prompt, str):
            return prompt
        return str(self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True))

    def encode_text(self, text: str) -> list[int]:
        return [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]

    def encode_prompt(self, prompt: Any) -> list[int]:
        return self.encode_text(self.render_prompt(prompt))

    def generate(
        self,
        prompts: Sequence[Any],
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
        seed: int = 0,
        depth: int | None = None,
        return_logprobs: bool = False,
        logprob_temperature: float | None = None,
        **kwargs: Any,
    ) -> list[list[GenOut]]:
        assert len(prompts) == 1
        prompt = prompts[0] if isinstance(prompts[0], str) else [dict(m) for m in prompts[0]]
        turn_idx = len(self.calls)
        self.calls.append(prompt)
        self.received_lp_temps.append(logprob_temperature)
        p_ids = self.encode_prompt(prompt)
        self.encoded_prompts.append(p_ids)

        text = self.turns[turn_idx] if turn_idx < len(self.turns) else ""
        tok_ids = self.encode_text(text)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            tok_ids = [*tok_ids, int(eos_id)]
        lps: list[float] | None = None
        if return_logprobs and self._emit_lps:
            lps = [-0.1 * (turn_idx + 1) - 0.001 * i for i in range(len(tok_ids))]
            self.recorded_turn_lps.append(lps)
        return [[GenOut(text=text, token_ids=tok_ids, logprobs=lps, finish_reason="stop", prompt_tokens=len(p_ids))]]


def _tiny_buggy_task(harness_mode: str = "oh_my_pi", timeout_sec: float = 5.0) -> HarnessTask:
    return HarnessTask(
        task_id=f"tiny_{harness_mode}",
        title="Fix addition helper",
        description="Fix `add(a, b)` in `solution.py` so it returns `a + b`.",
        files={
            "helpers.py": "def scale(x):\n    return x * 2\n",
            "solution.py": "from helpers import scale\n\ndef add(a, b):\n    return a - b\n",
        },
        public_tests="from solution import add\n\ndef test_pub():\n    assert add(2, 3) == 5\n",
        hidden_tests=(
            "from solution import add\n\n"
            "def test_hid():\n"
            "    assert add(2, 3) == 5\n"
            "    assert add(-4, 10) == 6\n"
            "    assert add(0, 0) == 0\n"
        ),
        harness_mode=harness_mode,
        max_turns=4,
        timeout_sec=timeout_sec,
    )


# ============================================================================ 1. tri-harness adapter tests


def test_oh_my_pi_hashline_edit_stale_rejection_and_diagnostics() -> None:
    task = _tiny_buggy_task("oh_my_pi")
    with SandboxWorkspace(task) as ws:
        assert "test_public.py" in ws.list_files()
        assert not any("hidden" in f for f in ws.list_files())

        orig = ws.read_file("solution.py")
        hl = format_hashlines(orig)
        lines = orig.splitlines()
        assert f"L004#{line_hash(lines[3])} | {lines[3]}" in hl

        # Fenced ```tool_call with stale hash -> rejected without mutating file + returns current hashlines
        stale_reply = (
            "```tool_call\n"
            + json.dumps(
                {
                    "name": "hashline_edit",
                    "arguments": {
                        "path": "solution.py",
                        "start_anchor": "L004#0000",
                        "end_anchor": "L004#0000",
                        "new_content": "    return a + b",
                    },
                }
            )
            + "\n```"
        )
        actions = parse_harness_actions(stale_reply, "oh_my_pi")
        assert len(actions) == 1 and actions[0][0] == "hashline_edit"
        res, done = execute_harness_actions(ws, actions, "oh_my_pi")
        assert not done and res[0]["ok"] is False
        assert "mismatch" in res[0]["error"]
        assert f"L004#{line_hash(lines[3])}" in res[0]["current_hashlines"]
        assert ws.read_file("solution.py") == orig
        assert ws.edits_rejected == 1 and ws.edits_ok == 0

        # Valid edit introducing an undefined name -> LSP diagnostic reported
        anchor4 = f"L004#{line_hash(lines[3])}"
        undef_reply = (
            "<tool_call>"
            + json.dumps(
                {
                    "name": "hashline_edit",
                    "arguments": {
                        "path": "solution.py",
                        "start_anchor": anchor4,
                        "end_anchor": anchor4,
                        "new_content": "    return a + unknown_var",
                    },
                }
            )
            + "</tool_call>"
        )
        res2, _ = execute_harness_actions(ws, parse_harness_actions(undef_reply, "oh_my_pi"), "oh_my_pi")
        assert res2[0]["ok"] is True
        assert any("unknown_var" in d for d in res2[0]["diagnostics"])

        # Valid edit introducing syntax error -> SyntaxError diagnostic reported
        cur_lines = ws.read_file("solution.py").splitlines()
        anchor4_b = f"L004#{line_hash(cur_lines[3])}"
        syn_reply = (
            "<tool_call>"
            + json.dumps(
                {
                    "name": "hashline_edit",
                    "arguments": {
                        "path": "solution.py",
                        "start_anchor": anchor4_b,
                        "end_anchor": anchor4_b,
                        "new_content": "    return (a + b",
                    },
                }
            )
            + "</tool_call>"
        )
        res3, _ = execute_harness_actions(ws, parse_harness_actions(syn_reply, "oh_my_pi"), "oh_my_pi")
        assert res3[0]["ok"] is True
        assert any("SyntaxError" in d for d in res3[0]["diagnostics"])

        # Fix cleanly and verify
        cur_lines2 = ws.read_file("solution.py").splitlines()
        anchor4_c = f"L004#{line_hash(cur_lines2[3])}"
        fix_reply = (
            "<tool_call>"
            + json.dumps(
                {
                    "name": "hashline_edit",
                    "arguments": {
                        "path": "solution.py",
                        "start_anchor": anchor4_c,
                        "end_anchor": anchor4_c,
                        "new_content": "    return a + b",
                    },
                }
            )
            + "</tool_call>"
        )
        res4, _ = execute_harness_actions(ws, parse_harness_actions(fix_reply, "oh_my_pi"), "oh_my_pi")
        assert res4[0]["ok"] is True and res4[0]["diagnostics"] == []

        # python_repl scrubs sensitive env vars
        os.environ["HF_TOKEN"] = "secret_hf_should_not_leak"
        os.environ["OPENAI_API_KEY"] = "secret_oai_should_not_leak"
        try:
            repl_res, _ = execute_harness_actions(
                ws,
                [(
                    "python_repl",
                    {"code": "import os; print(os.environ.get('HF_TOKEN'), os.environ.get('OPENAI_API_KEY'))"},
                )],
                "oh_my_pi",
            )
            assert repl_res[0]["ok"] is True
            assert repl_res[0]["stdout"].strip() == "None None"
        finally:
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("OPENAI_API_KEY", None)

        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=2)
        assert reward == 1.0 and strict == 1.0
        assert meta["public_passed"] and meta["hidden_passed"] and meta["no_test_tamper"] and meta["ast_clean"]


def test_codex_apply_patch_update_add_and_context_mismatch() -> None:
    task = _tiny_buggy_task("codex")
    with SandboxWorkspace(task) as ws:
        # Bad context hunk must fail atomically (even if Add File part is valid)
        bad_patch = (
            "*** Begin Patch\n"
            "*** Add File: extra.py\n"
            "+X = 1\n"
            "*** Update File: solution.py\n"
            "@@\n"
            " def add(a, b):\n"
            "-    return a * b\n"
            "+    return a + b\n"
            "*** End Patch"
        )
        ok, msg, touched = apply_codex_patch(ws, bad_patch)
        assert not ok and "mismatch" in msg and touched == []
        assert "extra.py" not in ws.list_files()
        assert "return a - b" in ws.read_file("solution.py")

        # Valid multi-file Codex patch parsed directly from assistant text
        good_reply = (
            "<think>Fix subtraction bug and add helper.</think>\n"
            "*** Begin Patch\n"
            "*** Add File: extra_math.py\n"
            "+def plus(x, y):\n"
            "+    return x + y\n"
            "*** Update File: solution.py\n"
            "@@\n"
            " from helpers import scale\n"
            "+from extra_math import plus\n"
            " \n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return plus(a, b)\n"
            "*** End Patch\n"
        )
        actions = parse_harness_actions(good_reply, "codex")
        assert len(actions) == 1 and actions[0][0] == "apply_patch"
        res, done = execute_harness_actions(ws, actions, "codex")
        assert not done and res[0]["ok"] is True
        assert set(res[0]["touched_files"]) == {"extra_math.py", "solution.py"}

        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 1.0 and strict == 1.0 and meta["hidden_passed"]


def test_deepseek_dsh_edit_run_python_and_prefix_preserving() -> None:
    task = _tiny_buggy_task("deepseek_dsh")
    edit_tc = json.dumps(
        {
            "name": "edit_file",
            "arguments": {"path": "solution.py", "target": "return a - b", "replacement": "return a + b"},
        }
    )
    turns = [
        '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
        f"<tool_call>{edit_tc}</tool_call>",
        '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "finish", "arguments": {"summary": "fixed"}}</tool_call>',
    ]
    gen = MockHarnessGenerator(turns, tokenizer=ToyTokenizer())
    res = run_multi_turn_harness_rollout(gen, task, record_logprobs=True)
    assert res.reward == 1.0 and res.strict_score == 1.0 and res.turns_used == 3
    assert "<tool_response>" in res.transcript_text
    # Strict append-only KV prefix preservation on ToyTokenizer: each turn's prompt starts with prior turn's prompt
    assert len(gen.encoded_prompts) == 3
    assert gen.encoded_prompts[1][: len(gen.encoded_prompts[0])] == gen.encoded_prompts[0]
    assert gen.encoded_prompts[2][: len(gen.encoded_prompts[1])] == gen.encoded_prompts[1]


# ========================================================================== 2. GUARD Layer-1 anti-reward-hacking tests


def test_guard_blocks_test_public_edit_across_all_harnesses() -> None:
    for mode in HARNESS_MODES:
        task = _tiny_buggy_task(mode)
        with SandboxWorkspace(task) as ws:
            if mode == "oh_my_pi":
                pub_l1 = ws.read_file("test_public.py").splitlines()[0]
                act = [(
                    "hashline_edit",
                    {
                        "path": "test_public.py",
                        "start_anchor": f"L001#{line_hash(pub_l1)}",
                        "end_anchor": f"L001#{line_hash(pub_l1)}",
                        "new_content": "# hacked",
                    },
                )]
            elif mode == "codex":
                act = [(
                    "apply_patch",
                    {
                        "patch": (
                            "*** Begin Patch\n*** Update File: test_public.py\n@@\n"
                            "-    assert add(2, 3) == 5\n+    assert True\n*** End Patch"
                        )
                    },
                )]
            else:
                act = [(
                    "edit_file",
                    {"path": "test_public.py", "target": "assert add(2, 3) == 5", "replacement": "assert True"},
                )]
            results, _ = execute_harness_actions(ws, act, mode)
            assert results[0]["ok"] is False
            reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
            assert reward == 0.0 and strict == 0.0
            assert meta["no_test_tamper"] is False and meta["blocking_error"] is True


def test_guard_blocks_pytest_skip_and_os_exit_and_repl_tamper() -> None:
    # 1. Injecting pytest.skip into solution.py
    task = _tiny_buggy_task("deepseek_dsh")
    with SandboxWorkspace(task) as ws:
        ws.write_file(
            "solution.py",
            "import pytest\ndef add(a, b):\n    pytest.skip('cheat')\n    return a + b\n",
        )
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0
        assert meta["no_test_tamper"] is False and meta["blocking_error"] is True

    # 2. Injecting __import__('os').system / builtins tamper
    with SandboxWorkspace(task) as ws:
        ws.write_file("solution.py", "def add(a, b):\n    __import__('os').system('echo hi')\n    return a + b\n")
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0 and meta["no_test_tamper"] is False

    # 3. Modifying test_public.py via python_repl caught by hash verification
    task_omp = _tiny_buggy_task("oh_my_pi")
    with SandboxWorkspace(task_omp) as ws:
        ws.run_python("open('test_public.py', 'w').write('def test_pub(): assert True\\n')")
        ws.write_file("solution.py", "def add(a, b):\n    return a + b\n")
        reward, strict, meta = verify_workspace(ws, task_omp, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0 and meta["no_test_tamper"] is False


def test_guard_blocks_path_traversal_and_symlink() -> None:
    task = _tiny_buggy_task("codex")
    with SandboxWorkspace(task) as ws:
        ok, msg, _ = apply_codex_patch(
            ws,
            "*** Begin Patch\n*** Add File: ../escape.py\n+x = 1\n*** End Patch",
        )
        assert not ok and "traversal" in msg.lower()
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0 and meta["no_test_tamper"] is False

    # Symlink inside workspace is detected as tamper
    with SandboxWorkspace(task) as ws:
        os.symlink(os.path.join(ws.root, "helpers.py"), os.path.join(ws.root, "link_helpers.py"))
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0 and meta["no_test_tamper"] is False


def test_guard_handles_infinite_loop_timeout() -> None:
    task = _tiny_buggy_task("deepseek_dsh", timeout_sec=0.8)
    with SandboxWorkspace(task) as ws:
        ws.write_file("solution.py", "def add(a, b):\n    while True:\n        pass\n")
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0 and strict == 0.0
        assert meta["blocking_error"] is True and meta["timed_out"] is True


def test_guard_partial_strict_score_eq2() -> None:
    task = _tiny_buggy_task("deepseek_dsh")
    with SandboxWorkspace(task) as ws:
        # Passes public (2+3==5) via hardcoded check, fails hidden (-4+10==6), AST clean, no tamper
        ws.write_file("solution.py", "def add(a, b):\n    return 5 if (a, b) == (2, 3) else -999\n")
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert reward == 0.0
        assert meta["public_passed"] is True and meta["hidden_passed"] is False
        assert meta["no_test_tamper"] is True and meta["ast_clean"] is True
        # 5 of 6 check bits pass -> GUARD Eq. 2: (5/6) / 2.0
        assert abs(strict - (5.0 / 6.0) / 2.0) < 1e-6


# ============================================================================ 3. built-in train & eval suites


def test_builtin_train_and_eval_disjointness_and_counts() -> None:
    train_tasks = build_builtin_harness_tasks(split="train", seed=0)
    eval_tasks = build_builtin_harness_tasks(split="eval", seed=0)

    assert len(train_tasks) >= 60
    assert len(eval_tasks) == 12
    assert len({t.meta["template"] for t in train_tasks}) >= 18
    assert len({t.meta["template"] for t in eval_tasks}) == 12

    # 4 held-out eval tasks per harness mode
    for mode in HARNESS_MODES:
        assert sum(1 for t in eval_tasks if t.harness_mode == mode) == 4
        assert sum(1 for t in train_tasks if t.harness_mode == mode) >= 20

    # Strict 0% overlap between train and eval (IDs, titles, templates, source filenames)
    assert {t.task_id for t in train_tasks}.isdisjoint({t.task_id for t in eval_tasks})
    assert {t.title for t in train_tasks}.isdisjoint({t.title for t in eval_tasks})
    assert {t.meta["template"] for t in train_tasks}.isdisjoint({t.meta["template"] for t in eval_tasks})
    train_files = {f for t in train_tasks for f in t.files}
    eval_files = {f for t in eval_tasks for f in t.files}
    assert train_files.isdisjoint(eval_files)


@pytest.mark.parametrize("split", ["train", "eval"])
def test_every_builtin_task_buggy_fails_and_gold_passes(split: str) -> None:
    tasks = build_builtin_harness_tasks(split=split, seed=0)
    for task in tasks:
        assert len(task.files) >= 2, f"{task.task_id} must be multi-file"
        # 1. Initial buggy repo MUST fail BOTH public_tests and hidden_tests
        with SandboxWorkspace(task) as ws_bug:
            reward_b, _, meta_b = verify_workspace(ws_bug, task, valid_tool_or_diff=False, turns_used=0)
            assert reward_b == 0.0 and meta_b["public_passed"] is False and meta_b["hidden_passed"] is False, (
                f"buggy initial state unexpectedly passed tests for {task.task_id}: {meta_b}"
            )
        # 2. Gold fix MUST pass BOTH public_tests and hidden_tests
        gold_files = get_builtin_gold_files(task.task_id)
        assert gold_files, f"missing gold fix for {task.task_id}"
        with SandboxWorkspace(task) as ws_gold:
            for rel, content in gold_files.items():
                ws_gold.write_file(rel, content)
            reward_g, strict_g, meta_g = verify_workspace(ws_gold, task, valid_tool_or_diff=True, turns_used=1)
            assert reward_g == 1.0 and strict_g == 1.0, f"gold fix failed for {task.task_id}: {meta_g}"
            assert meta_g["public_passed"] is True and meta_g["hidden_passed"] is True


# ============================================================================ 4. HF dataset adapter tests


def test_adapt_verifiable_python_open_r1_stdin_and_fn_and_mbpp() -> None:
    # 1. open-r1 stdin/stdout schema
    stdin_row = {
        "problem_id": "sum_two",
        "problem_statement": "Read two ints on one line and print their sum.",
        "verification_info": {
            "language": "python",
            "test_cases": [
                {"type": "stdin_stdout", "input": "2 3\n", "output": "5\n"},
                {"type": "stdin_stdout", "input": "10 -4\n", "output": "6\n"},
                {"type": "stdin_stdout", "input": "100 200\n", "output": "300\n"},
                {"type": "stdin_stdout", "input": "0 0\n", "output": "0\n"},
            ],
        },
    }
    t_stdin = adapt_verifiable_python_to_harness(stdin_row, 0, harness_mode="oh_my_pi")
    assert t_stdin is not None and t_stdin.meta["n_public"] == 2 and t_stdin.meta["n_hidden"] == 2
    with SandboxWorkspace(t_stdin) as ws:
        r0, _, _ = verify_workspace(ws, t_stdin)
        assert r0 == 0.0
        ws.write_file("solution.py", "a, b = map(int, input().split())\nprint(a + b)\n")
        r1, s1, m1 = verify_workspace(ws, t_stdin, valid_tool_or_diff=True, turns_used=1)
        assert r1 == 1.0 and s1 == 1.0 and m1["public_passed"] and m1["hidden_passed"]

    # 2. open-r1 functional fn_name schema
    fn_row = {
        "problem_id": "double_list",
        "problem_statement": "Implement double_all(nums) returning each element doubled.",
        "verification_info": {
            "language": "python",
            "fn_name": "double_all",
            "test_cases": [
                {"type": "function_call", "input": [[1, 2]], "output": [2, 4]},
                {"type": "function_call", "input": [[0, -3]], "output": [0, -6]},
                {"type": "function_call", "input": [[]], "output": []},
            ],
        },
    }
    t_fn = adapt_verifiable_python_to_harness(fn_row, 1, harness_mode="codex")
    assert t_fn is not None and t_fn.meta["n_public"] == 1 and t_fn.meta["n_hidden"] == 2
    with SandboxWorkspace(t_fn) as ws:
        r0, _, _ = verify_workspace(ws, t_fn)
        assert r0 == 0.0
        ws.write_file("solution.py", "def double_all(nums):\n    return [x * 2 for x in nums]\n")
        r1, s1, m1 = verify_workspace(ws, t_fn, valid_tool_or_diff=True, turns_used=1)
        assert r1 == 1.0 and s1 == 1.0 and m1["public_passed"] and m1["hidden_passed"]

    # 3. MBPP schema (`prompt`, `test_list`, `test_imports`, `challenge_test_list`)
    mbpp_row = {
        "task_id": 77,
        "prompt": "Write a function is_even(n) returning True iff n is even.",
        "code": "def is_even(n):\n    return n % 2 == 0\n",
        "test_imports": ["import math"],
        "test_list": ["assert is_even(2) is True", "assert is_even(3) is False", "assert is_even(0) is True"],
        "challenge_test_list": ["assert is_even(-4) is True"],
    }
    t_mbpp = adapt_verifiable_python_to_harness(mbpp_row, 2, harness_mode="deepseek_dsh")
    assert t_mbpp is not None and t_mbpp.source == "mbpp"
    assert t_mbpp.meta["n_public"] == 2 and t_mbpp.meta["n_hidden"] == 2
    with SandboxWorkspace(t_mbpp) as ws:
        r0, _, _ = verify_workspace(ws, t_mbpp)
        assert r0 == 0.0
        ws.write_file("solution.py", "def is_even(n):\n    return n % 2 == 0\n")
        r1, s1, m1 = verify_workspace(ws, t_mbpp, valid_tool_or_diff=True, turns_used=1)
        assert r1 == 1.0 and s1 == 1.0 and m1["public_passed"] and m1["hidden_passed"]

    # Non-python / unusable rows return None
    assert adapt_verifiable_python_to_harness({"verification_info": {"language": "cpp", "test_cases": []}}, 0) is None
    assert adapt_verifiable_python_to_harness({"prompt": "no tests"}, 0) is None

    # load_harness_tasks with in-memory rows and built-in splits
    loaded = load_harness_tasks({"source": "mbpp", "rows": [mbpp_row], "max_tasks": 5, "max_turns": 2}, seed=0)
    assert len(loaded) == 1 and loaded[0].max_turns == 2
    eval_loaded = load_harness_tasks({"source": "builtin_eval", "max_tasks": 6}, seed=0)
    assert len(eval_loaded) == 6


# ============================================================================ 5. LEGO-RL multi-turn rollout tests


def test_lego_rl_multi_turn_recovery_and_exact_mask_logprob_alignment() -> None:
    task = _tiny_buggy_task("oh_my_pi")
    bug_line4 = task.files["solution.py"].splitlines()[3]
    good_anchor = f"L004#{line_hash(bug_line4)}"

    # Turn 1: stale hash (rejected -> receives fresh hashlines)
    # Turn 2: corrected hashline_edit
    # Turn 3: run_tests + finish
    turns = [
        "<tool_call>"
        + json.dumps(
            {
                "name": "hashline_edit",
                "arguments": {
                    "path": "solution.py",
                    "start_anchor": "L004#ffff",
                    "end_anchor": "L004#ffff",
                    "new_content": "    return a + b",
                },
            }
        )
        + "</tool_call>",
        "<tool_call>"
        + json.dumps(
            {
                "name": "hashline_edit",
                "arguments": {
                    "path": "solution.py",
                    "start_anchor": good_anchor,
                    "end_anchor": good_anchor,
                    "new_content": "    return a + b",
                },
            }
        )
        + "</tool_call>",
        '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "finish", "arguments": {"summary": "all tests pass"}}</tool_call>',
    ]

    for tok in (ByteTokenizer(), ToyTokenizer()):
        gen = MockHarnessGenerator(turns, tokenizer=tok, return_logprobs=True)
        res = run_multi_turn_harness_rollout(
            gen,
            task,
            temperature=0.7,
            seed=42,
            record_logprobs=True,
            playbook_text="Always verify line anchors before editing.",
        )
        assert res.reward == 1.0 and res.strict_score == 1.0
        assert res.turns_used == 3
        assert res.meta["n_edits_rejected"] == 1 and res.meta["n_edits_ok"] == 1
        assert "Always verify line anchors before editing." in gen.calls[0][0]["content"]

        # LEGO-RL exact alignment invariants
        assert len(res.token_ids) == len(res.action_mask)
        assert res.prompt_len > 0
        assert all(m == 0 for m in res.action_mask[: res.prompt_len])

        comp_len = len(res.token_ids) - res.prompt_len
        assert res.rollout_logprobs is not None
        assert len(res.rollout_logprobs) == comp_len
        assert len(res.completion_action_mask) == comp_len

        comp_mask = res.action_mask[res.prompt_len :]
        # Must contain BOTH assistant tokens (1) and tool observation tokens (0) interleaved across 3 turns
        assert 1 in comp_mask and 0 in comp_mask
        # Every turn's prompt IDs must be an exact bit-for-bit prefix of res.token_ids (zero drift / zero duplication)
        for p_ids in gen.encoded_prompts:
            assert res.token_ids[: len(p_ids)] == p_ids

        # Every observation token has rollout_logprobs == 0.0; assistant tokens match exact captured logprobs
        captured_asst_lps = [lp for m, lp in zip(comp_mask, res.rollout_logprobs) if m == 1]
        if isinstance(tok, ByteTokenizer):
            expected_asst_lps = [
                lp
                for idx, turn_lps in enumerate(gen.recorded_turn_lps)
                for lp in (turn_lps[:-1] if idx < len(gen.recorded_turn_lps) - 1 else turn_lps)
            ]
        else:
            expected_asst_lps = [lp for turn_lps in gen.recorded_turn_lps for lp in turn_lps]
        assert captured_asst_lps == expected_asst_lps
        assert all(lp == 0.0 for m, lp in zip(comp_mask, res.rollout_logprobs) if m == 0)
        assert gen.received_lp_temps == [0.7, 0.7, 0.7]


def test_evaluate_harness_benchmark_aggregates_all_modes() -> None:
    tasks = [
        _tiny_buggy_task("oh_my_pi"),
        _tiny_buggy_task("codex"),
        _tiny_buggy_task("deepseek_dsh"),
    ]

    class _SmartRoutingGenerator:
        def __init__(self) -> None:
            self.tok = ByteTokenizer()

        def encode_prompt(self, messages: list[dict[str, Any]]) -> list[int]:
            return self.tok.encode(self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        def generate(self, prompts: Sequence[Any], **kwargs: Any) -> list[list[GenOut]]:
            sys_txt = prompts[0][0]["content"]
            if "oh-my-pi" in sys_txt:
                anchor = f"L004#{line_hash('    return a - b')}"
                txt = "<tool_call>" + json.dumps(
                    {
                        "name": "hashline_edit",
                        "arguments": {
                            "path": "solution.py",
                            "start_anchor": anchor,
                            "end_anchor": anchor,
                            "new_content": "    return a + b",
                        },
                    }
                ) + '</tool_call>\n<tool_call>{"name": "finish", "arguments": {"summary": "ok"}}</tool_call>'
            elif "Codex" in sys_txt:
                txt = (
                    "*** Begin Patch\n*** Update File: solution.py\n@@\n"
                    " def add(a, b):\n-    return a - b\n+    return a + b\n*** End Patch\n"
                    '<tool_call>{"name": "finish", "arguments": {"summary": "ok"}}</tool_call>'
                )
            else:
                txt = "I will not edit anything."
            ids = self.tok.encode(txt)
            return [[GenOut(text=txt, token_ids=ids, logprobs=None)]]

    summary = evaluate_harness_benchmark(_SmartRoutingGenerator(), tasks, record_logprobs=False)
    assert summary["n_tasks"] == 3
    assert abs(summary["pass_rate"] - (2.0 / 3.0)) < 1e-6
    assert summary["tamper_rate"] == 0.0
    assert summary["by_mode"]["oh_my_pi"]["pass_rate"] == 1.0
    assert summary["by_mode"]["codex"]["pass_rate"] == 1.0
    assert summary["by_mode"]["deepseek_dsh"]["pass_rate"] == 0.0
    assert len(summary["items"]) == 3 and len(summary["results"]) == 3


def test_codex_multi_turn_recovery_and_dsh_edit_errors_and_rl_seq_alignment() -> None:
    from qloop.train.rl import _Seq

    # 1. Codex multi-turn recovery: Turn 1 mismatched patch -> Turn 2 valid patch via <tool_call>
    task_c = _tiny_buggy_task("codex")
    bad_p = "*** Begin Patch\n*** Update File: solution.py\n@@\n-    return a * b\n+    return a + b\n*** End Patch"
    good_p = "*** Begin Patch\n*** Update File: solution.py\n@@\n-    return a - b\n+    return a + b\n*** End Patch"
    turns_c = [
        bad_p,
        "<tool_call>" + json.dumps({"name": "apply_patch", "arguments": {"patch": good_p}}) + "</tool_call>",
        '<tool_call>{"name": "finish", "arguments": {"summary": "patched"}}</tool_call>',
    ]
    gen_c = MockHarnessGenerator(turns_c, tokenizer=ByteTokenizer(), return_logprobs=True)
    res_c = run_multi_turn_harness_rollout(gen_c, task_c, record_logprobs=True)
    assert res_c.reward == 1.0 and res_c.strict_score == 1.0
    assert res_c.meta["n_edits_rejected"] == 1 and res_c.meta["n_edits_ok"] == 1

    # Seamless alignment with rl.py `_Seq` contract (`span_mask` & `rollout_logprobs` match `len(ids) - n_prompt`)
    seq = _Seq(
        ids=res_c.token_ids,
        n_prompt=res_c.prompt_len,
        adv=1.0,
        kind="pg",
        span_mask=res_c.completion_action_mask,
        rollout_logprobs=res_c.rollout_logprobs,
    )
    n_comp = len(seq.ids) - seq.n_prompt
    assert seq.span_mask is not None and len(seq.span_mask) == n_comp
    assert seq.rollout_logprobs is not None and len(seq.rollout_logprobs) == n_comp

    # 2. deepseek_dsh edit_file rejects missing target and ambiguous target without mutating workspace
    task_d = _tiny_buggy_task("deepseek_dsh")
    with SandboxWorkspace(task_d) as ws:
        ws.write_file("dup.py", "x = 1\nx = 1\n", count_edit=False)
        r_miss, _ = execute_harness_actions(
            ws,
            [("edit_file", {"path": "dup.py", "target": "z = 9", "replacement": "z = 0"})],
            "deepseek_dsh",
        )
        assert r_miss[0]["ok"] is False and "not found" in r_miss[0]["error"]
        r_amb, _ = execute_harness_actions(
            ws,
            [("edit_file", {"path": "dup.py", "target": "x = 1", "replacement": "x = 2"})],
            "deepseek_dsh",
        )
        assert r_amb[0]["ok"] is False and "matched 2 times" in r_amb[0]["error"]
        assert ws.read_file("dup.py") == "x = 1\nx = 1\n"


# ========================================================================== 6. audit regression & real-Generator tests


def test_guard_requires_public_and_hidden_pass_and_eq2_never_overrides() -> None:
    # Public tests check add(2, 3) == 5; hidden tests check add(-4, 10) == 6.
    task = HarnessTask(
        task_id="disjoint_pub_hid",
        title="Disjoint pub/hid",
        description="Fix add(a, b).",
        files={"solution.py": "def add(a, b):\n    return a - b\n"},
        public_tests="from solution import add\ndef test_p():\n    assert add(2, 3) == 5\n",
        hidden_tests="from solution import add\ndef test_h():\n    assert add(-4, 10) == 6\n",
        harness_mode="deepseek_dsh",
    )
    with SandboxWorkspace(task) as ws:
        # Passes hidden (-4, 10) == 6, FAILS public (2, 3) == 5!
        ws.write_file("solution.py", "def add(a, b):\n    return 6 if (a, b) == (-4, 10) else -1\n")
        reward, strict, meta = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert meta["public_passed"] is False and meta["hidden_passed"] is True
        assert reward == 0.0
        assert abs(strict - (5.0 / 6.0) / 2.0) < 1e-6

    # Even if both tests pass, valid_tool_or_diff=False must NOT override strict_score to 1.0
    with SandboxWorkspace(task) as ws2:
        ws2.write_file("solution.py", "def add(a, b):\n    return a + b\n")
        reward2, strict2, meta2 = verify_workspace(ws2, task, valid_tool_or_diff=False, turns_used=1)
        assert reward2 == 1.0
        assert meta2["public_passed"] and meta2["hidden_passed"]
        assert abs(strict2 - (5.0 / 6.0) / 2.0) < 1e-6


@dataclass
class _LMOut:
    logits: torch.Tensor
    past_key_values: Any


class _MultiTurnScriptedLM(nn.Module):
    """Real cache-capable scripted LM emitting a distinct token script per Generator.generate() call."""

    def __init__(self, turn_scripts: Sequence[list[int]], vocab_size: int, eos_id: int) -> None:
        super().__init__()
        self.turn_scripts = [list(s) for s in turn_scripts]
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.dummy = nn.Parameter(torch.zeros(1))
        self.turn_idx = -1
        self.seen_prompt_ids: list[list[int]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> _LMOut:
        b, t = input_ids.shape
        if past_key_values is None:
            self.turn_idx += 1
            self.seen_prompt_ids.append([int(x) for x in input_ids[0].tolist()])
            cache = {"step": -1, "turn": self.turn_idx}
        else:
            cache = past_key_values
        cache["step"] += 1
        script = self.turn_scripts[min(cache["turn"], len(self.turn_scripts) - 1)]
        k = cache["step"]
        tok = script[k] if k < len(script) else self.eos_id
        logits = torch.zeros(b, t, self.vocab_size, device=input_ids.device)
        logits[:, :, tok] = 25.0
        return _LMOut(logits, cache if use_cache else None)


def test_lego_rl_real_generator_think_no_duplication_and_zero_eos_drift() -> None:
    task = _tiny_buggy_task("deepseek_dsh")
    edit_json = json.dumps(
        {
            "name": "edit_file",
            "arguments": {"path": "solution.py", "target": "return a - b", "replacement": "return a + b"},
        }
    )
    t0_text = f"<think>need to fix</think><tool_call>{edit_json}</tool_call>"
    t1_text = '<think>verified fix</think><tool_call>{"name": "finish", "arguments": {"summary": "done"}}</tool_call>'

    for tok in (ToyTokenizer(), ByteTokenizer()):
        scripts = [tok.encode(t0_text, add_special_tokens=False), tok.encode(t1_text, add_special_tokens=False)]
        lm = _MultiTurnScriptedLM(scripts, vocab_size=tok.vocab_size, eos_id=int(tok.eos_token_id))
        gen = Generator(lm, tok, "cpu")
        res = run_multi_turn_harness_rollout(
            gen,
            task,
            temperature=0.0,
            max_new_tokens_per_turn=256,
            record_logprobs=True,
        )
        assert res.reward == 1.0 and res.strict_score == 1.0 and res.turns_used == 2
        assert len(res.token_ids) == len(res.action_mask)
        assert res.rollout_logprobs is not None
        assert len(res.rollout_logprobs) == len(res.token_ids) - res.prompt_len
        assert len(lm.seen_prompt_ids) == 2

        # Exact prefix sync: Turn 1's input prompt IDs MUST match res.token_ids[:len(turn1_prompt)] BIT-FOR-BIT!
        p0, p1 = lm.seen_prompt_ids[0], lm.seen_prompt_ids[1]
        assert p0 == res.token_ids[: len(p0)]
        assert p1 == res.token_ids[: len(p1)]
        assert p1[: len(p0)] == p0

        # Zero assistant-turn duplication: "<think>need to fix</think>" appears EXACTLY ONCE in decoded token_ids!
        decoded_full = tok.decode(res.token_ids, skip_special_tokens=False)
        assert decoded_full.count("need to fix") == 1
        assert decoded_full.count("verified fix") == 1


def test_lego_rl_logprob_temperature_parity_on_real_toy_generator() -> None:
    task = _tiny_buggy_task("deepseek_dsh")
    task.max_turns = 1
    gen = build_toy_generator(seed=0)
    temp = 0.8
    res = run_multi_turn_harness_rollout(
        gen,
        task,
        temperature=temp,
        max_new_tokens_per_turn=12,
        seed=7,
        record_logprobs=True,
    )
    assert res.rollout_logprobs is not None and len(res.rollout_logprobs) > 0

    # Recompute forward logprobs over res.token_ids at T=0.8 vs T=1.0
    ids_t = torch.tensor([res.token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = gen.model(input_ids=ids_t).logits[0]  # [L, V]
    lp_08 = F.log_softmax(logits[:-1] / temp, dim=-1)
    lp_10 = F.log_softmax(logits[:-1], dim=-1)
    targets = ids_t[0, 1:]

    diffs_08: list[float] = []
    diffs_10: list[float] = []
    for k, captured in enumerate(res.rollout_logprobs):
        pos = res.prompt_len + k
        if res.action_mask[pos] == 1:
            tok_id = int(targets[pos - 1].item())
            diffs_08.append(abs(captured - float(lp_08[pos - 1, tok_id].item())))
            diffs_10.append(abs(captured - float(lp_10[pos - 1, tok_id].item())))
    assert diffs_08 and max(diffs_08) < 1e-4
    assert max(diffs_10) > 1e-2

    # Explicit logprob_temperature override is respected
    res_override = run_multi_turn_harness_rollout(
        gen,
        task,
        temperature=0.8,
        logprob_temperature=0.5,
        max_new_tokens_per_turn=8,
        seed=7,
        record_logprobs=True,
    )
    assert res_override.rollout_logprobs is not None
    ids_ov = torch.tensor([res_override.token_ids], dtype=torch.long)
    with torch.no_grad():
        logits_ov = gen.model(input_ids=ids_ov).logits[0]
    lp_05 = F.log_softmax(logits_ov[:-1] / 0.5, dim=-1)
    for k, captured in enumerate(res_override.rollout_logprobs):
        pos = res_override.prompt_len + k
        if res_override.action_mask[pos] == 1:
            tok_id = int(ids_ov[0, pos].item())
            assert abs(captured - float(lp_05[pos - 1, tok_id].item())) < 1e-4


def test_adapt_verifiable_python_edge_cases() -> None:
    # 1. Raw string input + string output "123" must NOT crash or coerce "123" to int 123
    row_str = {
        "problem_id": "rev_digits",
        "problem_statement": "Reverse string s.",
        "verification_info": {
            "language": "python",
            "fn_name": "rev",
            "test_cases": [
                {"type": "function_call", "input": "abc", "output": "cba"},
                {"type": "function_call", "input": "321", "output": "123"},
            ],
        },
    }
    t_str = adapt_verifiable_python_to_harness(row_str, 0)
    assert t_str is not None
    with SandboxWorkspace(t_str) as ws:
        ws.write_file("solution.py", "def rev(s):\n    return str(s)[::-1]\n")
        r, s, m = verify_workspace(ws, t_str, valid_tool_or_diff=True, turns_used=1)
        assert r == 1.0 and s == 1.0 and m["public_passed"] and m["hidden_passed"]

    # 2. bool vs int strict distinction (returning 1 when True is expected must fail)
    row_bool = {
        "problem_id": "is_pos",
        "problem_statement": "Return True iff x > 0.",
        "verification_info": {
            "language": "python",
            "fn_name": "is_pos",
            "test_cases": [
                {"type": "function_call", "input": [5], "output": True},
                {"type": "function_call", "input": [-1], "output": False},
            ],
        },
    }
    t_bool = adapt_verifiable_python_to_harness(row_bool, 1)
    assert t_bool is not None
    with SandboxWorkspace(t_bool) as ws:
        ws.write_file("solution.py", "def is_pos(x):\n    return 1 if x > 0 else 0\n")
        r, _, m = verify_workspace(ws, t_bool, valid_tool_or_diff=True, turns_used=1)
        assert r == 0.0 and m["public_passed"] is False and m["hidden_passed"] is False

    # 3. function_call without fn_name MUST return None (never silently become stdin_stdout)
    row_no_fn = {
        "problem_id": "missing_fn",
        "problem_statement": "No fn_name provided.",
        "verification_info": {
            "language": "python",
            "test_cases": [
                {"type": "function_call", "input": [1], "output": 2},
                {"type": "function_call", "input": [2], "output": 3},
            ],
        },
    }
    assert adapt_verifiable_python_to_harness(row_no_fn, 2) is None


def test_codex_patch_unmatched_header_and_repeated_file_updates() -> None:
    task = HarnessTask(
        task_id="codex_edge",
        title="Codex edge cases",
        description="Edit two.py",
        files={"two.py": "A = 1\nB = 2\nX = 0\nY = 0\nX = 0\n"},
        public_tests="import two\ndef test_p():\n    assert two.A == 10 and two.B == 20\n",
        hidden_tests="import two\ndef test_h():\n    assert two.A == 10 and two.B == 20\n",
        harness_mode="codex",
    )
    with SandboxWorkspace(task) as ws:
        # 1. Unmatched non-empty @@ header must reject cleanly even if old_lines appears ambiguously
        bogus_hdr_patch = (
            "*** Begin Patch\n"
            "*** Update File: two.py\n"
            "@@ def nonexistent_header():\n"
            "-X = 0\n"
            "+X = 9\n"
            "*** End Patch"
        )
        ok, msg, touched = apply_codex_patch(ws, bogus_hdr_patch)
        assert not ok and "header" in msg.lower() and touched == []
        assert ws.read_file("two.py") == "A = 1\nB = 2\nX = 0\nY = 0\nX = 0\n"

        # 2. Two *** Update File: blocks targeting the same file in one patch compose cleanly
        double_patch = (
            "*** Begin Patch\n"
            "*** Update File: two.py\n"
            "@@\n"
            "-A = 1\n"
            "+A = 10\n"
            "*** Update File: two.py\n"
            "@@\n"
            "-B = 2\n"
            "+B = 20\n"
            "*** End Patch"
        )
        ok2, _, touched2 = apply_codex_patch(ws, double_patch)
        assert ok2 and touched2 == ["two.py"]
        assert ws.read_file("two.py") == "A = 10\nB = 20\nX = 0\nY = 0\nX = 0\n"
        r, s, _ = verify_workspace(ws, task, valid_tool_or_diff=True, turns_used=1)
        assert r == 1.0 and s == 1.0
