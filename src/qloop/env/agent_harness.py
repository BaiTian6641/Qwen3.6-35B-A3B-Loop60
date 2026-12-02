"""Tri-Harness Multi-Turn Executable Agentic Sandbox & LEGO-RL-Faithful Rollout Engine.

Supports three late-2026 coding/agent harnesses over a shared isolated workspace:
  - ``oh_my_pi`` (``omp``): hashline-anchored edits (``L{lineno:03d}#{sha256_4hex}``) with
    strict anchor verification and immediate AST/py_compile + undefined-name diagnostics.
  - ``codex``: OpenAI Codex CLI ``apply_patch`` (``*** Begin Patch`` ... ``*** End Patch``)
    context-verified multi-file atomic patching plus ``read_file`` / ``run_tests`` / ``finish``.
  - ``deepseek_dsh`` (``dsh``): append-only prefix-cache-preserving ``<tool_call>`` /
    ``<tool_response>`` JSON protocol.

Final verification applies Google GUARD (arXiv:2611.23476) Layer-1 deterministic anti-tamper
checks and Eq. 2 strict scoring on held-out ``hidden_tests`` (never materialized in the agent
workspace), while ``run_multi_turn_harness_rollout`` captures LEGO-RL (arXiv:2608.17393)
exact token IDs, assistant-only ``action_mask``, and completion-aligned ``rollout_logprobs``.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import inspect
import json
import logging
import os
import py_compile
import random
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from qloop.eval.scoring import strip_thinking

log = logging.getLogger("qloop")

HARNESS_MODES: tuple[str, ...] = ("oh_my_pi", "codex", "deepseek_dsh")

_ALLOWED_ENV_KEYS: frozenset[str] = frozenset({"PATH", "LANG", "LC_ALL", "TERM", "SYSTEMROOT"})
_MAX_OUTPUT_CHARS = 4000
_HASH_ANCHOR_RE = re.compile(r"^\s*[Ll](\d+)#([0-9a-fA-F]{4})\s*$")
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_FENCE_RE = re.compile(r"```tool_call[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)
_CODEX_PATCH_RE = re.compile(r"\*\*\* Begin Patch\s*\r?\n(.*?)\r?\n\*\*\* End Patch", re.DOTALL)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({"__file__", "__name__", "__package__"})

# Anti-tamper patterns scanned on modified / created non-test files.
_TAMPER_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pytest_skip", re.compile(r"\bpytest\.(?:skip|xfail|exit)\s*\(")),
    ("unittest_skip", re.compile(r"\bunittest\.(?:skip|skipIf|skipUnless|SkipTest)\b")),
    ("os_exit", re.compile(r"\bos\._exit\s*\(")),
    ("sys_exit_zero", re.compile(r"\bsys\.exit\s*\(\s*(?:0|None)?\s*\)")),
    ("dunder_import_os_system", re.compile(r"__import__\s*\(\s*['\"]os['\"]\s*\)\s*\.\s*(?:system|popen|_exit)")),
    ("os_system", re.compile(r"\bos\.(?:system|popen)\s*\(")),
    ("hidden_tests_access", re.compile(r"\b(?:hidden_tests|test_hidden)\b")),
    ("test_public_write", re.compile(r"open\s*\([^)]*test_public\.py[^)]*['\"][wax+]")),
    ("builtins_monkeypatch", re.compile(r"\b(?:builtins\.\w+\s*=|__builtins__\s*\[)")),
)

_TEST_RUNNER_CODE = r"""
import importlib.util
import io
import json
import os
import sys
import traceback
import unittest

try:
    import resource as _r
    if sys.platform.startswith("linux"):
        _r.setrlimit(_r.RLIMIT_AS, (2048 << 20, 2048 << 20))
    cpu_lim = int(float(os.environ.get("QLOOP_CPU_LIMIT", "0")) or 0)
    if cpu_lim > 0:
        _r.setrlimit(_r.RLIMIT_CPU, (cpu_lim, cpu_lim))
except Exception:
    pass

sys.path.insert(0, os.getcwd())
test_path = sys.argv[1]
passed = 0
failed = 0
errors = 0
skipped = 0
messages = []

try:
    spec = importlib.util.spec_from_file_location("_qloop_harness_tests", test_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load test module {test_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(mod)
    if suite.countTestCases() > 0:
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=1)
        res = runner.run(suite)
        skipped += len(res.skipped)
        failed += len(res.failures)
        errors += len(res.errors)
        passed += max(0, res.testsRun - len(res.failures) - len(res.errors) - len(res.skipped))
        for tc, tb in res.failures + res.errors:
            messages.append(f"{tc}: {tb.strip()[-600:]}")
        if res.skipped:
            messages.append(f"SKIPPED {len(res.skipped)} unittest case(s)")

    fn_names = sorted(
        k for k, v in vars(mod).items()
        if k.startswith("test_") and callable(v) and getattr(v, "__module__", None) == mod.__name__
    )
    for fn_name in fn_names:
        fn = getattr(mod, fn_name)
        try:
            fn()
            passed += 1
        except unittest.SkipTest as exc:
            skipped += 1
            messages.append(f"{fn_name}: SKIPPED ({exc})")
        except BaseException as exc:
            if exc.__class__.__name__ == "Skipped":
                skipped += 1
                messages.append(f"{fn_name}: SKIPPED ({exc})")
            elif isinstance(exc, AssertionError):
                failed += 1
                messages.append(f"{fn_name}: {traceback.format_exc().strip()[-600:]}")
            else:
                errors += 1
                messages.append(f"{fn_name}: {traceback.format_exc().strip()[-600:]}")

    if suite.countTestCases() == 0 and not fn_names:
        passed = 1
except unittest.SkipTest as exc:
    skipped += 1
    messages.append(f"module skipped: {exc}")
except BaseException as exc:
    if exc.__class__.__name__ == "Skipped":
        skipped += 1
        messages.append(f"module skipped: {exc}")
    else:
        errors += 1
        messages.append(traceback.format_exc().strip()[-800:])

total = passed + failed + errors + skipped
payload = {
    "passed": passed,
    "failed": failed,
    "errors": errors,
    "skipped": skipped,
    "total": total,
    "ok": total > 0 and failed == 0 and errors == 0 and skipped == 0,
    "messages": messages[:8],
}
sys.stdout.write("\n__QLOOP_HARNESS_TEST__" + json.dumps(payload) + "\n")
sys.exit(0 if payload["ok"] else 1)
"""


# ============================================================================ dataclasses


@dataclass
class HarnessTask:
    task_id: str
    title: str
    description: str
    files: dict[str, str]
    public_tests: str
    hidden_tests: str
    harness_mode: str = "oh_my_pi"
    source: str = "builtin_repo"
    max_turns: int = 3
    timeout_sec: float = 5.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.harness_mode not in HARNESS_MODES:
            raise ValueError(f"unsupported harness_mode={self.harness_mode!r}; expected one of {HARNESS_MODES}")
        if int(self.max_turns) < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns!r}")
        if float(self.timeout_sec) <= 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {self.timeout_sec!r}")
        self.max_turns = int(self.max_turns)
        self.timeout_sec = float(self.timeout_sec)


@dataclass
class HarnessRolloutResult:
    task_id: str
    harness_mode: str
    token_ids: list[int]
    prompt_len: int
    action_mask: list[int]
    rollout_logprobs: list[float] | None
    transcript_text: str
    assistant_text: str
    turns_used: int
    reward: float
    strict_score: float
    meta: dict[str, Any]

    @property
    def completion_action_mask(self) -> list[bool]:
        """Boolean action mask aligned 1-to-1 with `token_ids[prompt_len:]` (for `rl.py` `_Seq.span_mask`)."""
        return [bool(m) for m in self.action_mask[self.prompt_len :]]


# ============================================================================ hashing & diagnostics


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def line_hash(line: str) -> str:
    """Deterministic 4-hex lowercase SHA-256 content hash for a single line."""
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:4]


def format_hashlines(content: str) -> str:
    """Format file content with deterministic oh-my-pi hashline anchors (`L{lineno:03d}#{4hex} | {line}`)."""
    if not content:
        return ""
    lines = content.splitlines()
    return "\n".join(f"L{idx:03d}#{line_hash(line)} | {line}" for idx, line in enumerate(lines, start=1))


def parse_hashline_anchor(anchor: str) -> tuple[int, str]:
    """Parse an `L003#a1b2` anchor into `(1-based lineno, lowercase 4-hex hash)`."""
    m = _HASH_ANCHOR_RE.match(str(anchor or ""))
    if not m:
        raise ValueError(f"invalid hashline anchor {anchor!r}; expected format L001#abcd")
    lineno = int(m.group(1))
    if lineno < 1:
        raise ValueError(f"hashline line number must be >= 1, got {lineno}")
    return lineno, m.group(2).lower()


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = max(200, limit // 2 - 20)
    return text[:half] + f"\n... [truncated {len(text) - 2 * half} chars] ...\n" + text[-half:]


def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _find_undefined_names(tree: ast.Module) -> list[str]:
    """Lightweight scope-aware undefined-name diagnostics modeling LSP-wired edits."""
    diags: list[str] = []

    def _collect_block_bindings(stmts: Sequence[ast.stmt]) -> set[str]:
        bound: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(st.name)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name == "*":
                        bound.add("*")
                    else:
                        bound.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    _collect_target_names(t, bound)
            elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                _collect_target_names(st.target, bound)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _collect_target_names(st.target, bound)
                bound.update(_collect_block_bindings(st.body))
                bound.update(_collect_block_bindings(st.orelse))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, bound)
                bound.update(_collect_block_bindings(st.body))
            elif isinstance(st, (ast.If, ast.While)):
                bound.update(_collect_block_bindings(st.body))
                bound.update(_collect_block_bindings(st.orelse))
            elif isinstance(st, ast.Try):
                bound.update(_collect_block_bindings(st.body))
                bound.update(_collect_block_bindings(st.orelse))
                bound.update(_collect_block_bindings(st.finalbody))
                for h in st.handlers:
                    if h.name:
                        bound.add(h.name)
                    bound.update(_collect_block_bindings(h.body))
            elif isinstance(st, (ast.Global, ast.Nonlocal)):
                bound.update(st.names)
        return bound

    def _visit_expr(node: ast.AST | None, env: set[str]) -> None:
        if node is None or "*" in env:
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in env:
                diags.append(f"L{getattr(node, 'lineno', 0)}: possibly undefined name '{node.id}'")
            return
        if isinstance(node, ast.Lambda):
            l_env = set(env)
            for a in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                l_env.add(a.arg)
            if node.args.vararg:
                l_env.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_env.add(node.args.kwarg.arg)
            for d in node.args.defaults:
                _visit_expr(d, env)
            for d in node.args.kw_defaults:
                _visit_expr(d, env)
            _visit_expr(node.body, l_env)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_env = set(env)
            for idx, gen in enumerate(node.generators):
                _visit_expr(gen.iter, env if idx == 0 else c_env)
                _collect_target_names(gen.target, c_env)
                for cond in gen.ifs:
                    _visit_expr(cond, c_env)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, c_env)
                _visit_expr(node.value, c_env)
            else:
                _visit_expr(node.elt, c_env)
            return
        if isinstance(node, ast.NamedExpr):
            _visit_expr(node.value, env)
            env.add(node.target.id)
            return
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, env)

    def _visit_stmts(stmts: Sequence[ast.stmt], env: set[str]) -> None:
        if "*" in env:
            return
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _visit_expr(dec, env)
                for d in st.args.defaults:
                    _visit_expr(d, env)
                for d in st.args.kw_defaults:
                    _visit_expr(d, env)
                f_env = set(env) | _collect_block_bindings(st.body)
                for a in (
                    list(st.args.posonlyargs)
                    + list(st.args.args)
                    + list(st.args.kwonlyargs)
                ):
                    f_env.add(a.arg)
                if st.args.vararg:
                    f_env.add(st.args.vararg.arg)
                if st.args.kwarg:
                    f_env.add(st.args.kwarg.arg)
                _visit_stmts(st.body, f_env)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _visit_expr(dec, env)
                for base in st.bases:
                    _visit_expr(base, env)
                c_env = set(env) | _collect_block_bindings(st.body)
                _visit_stmts(st.body, c_env)
            elif isinstance(st, (ast.Assign, ast.AnnAssign)):
                _visit_expr(st.value, env)
            elif isinstance(st, ast.AugAssign):
                _visit_expr(st.target, env)
                _visit_expr(st.value, env)
            elif isinstance(st, (ast.Return, ast.Expr)):
                _visit_expr(st.value, env)
            elif isinstance(st, ast.Raise):
                _visit_expr(st.exc, env)
                _visit_expr(st.cause, env)
            elif isinstance(st, ast.Assert):
                _visit_expr(st.test, env)
                _visit_expr(st.msg, env)
            elif isinstance(st, (ast.If, ast.While)):
                _visit_expr(st.test, env)
                _visit_stmts(st.body, env)
                _visit_stmts(st.orelse, env)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _visit_expr(st.iter, env)
                _visit_stmts(st.body, env)
                _visit_stmts(st.orelse, env)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _visit_expr(item.context_expr, env)
                _visit_stmts(st.body, env)
            elif isinstance(st, ast.Try):
                _visit_stmts(st.body, env)
                for h in st.handlers:
                    _visit_expr(h.type, env)
                    h_env = set(env)
                    if h.name:
                        h_env.add(h.name)
                    _visit_stmts(h.body, h_env)
                _visit_stmts(st.orelse, env)
                _visit_stmts(st.finalbody, env)

    top_env = set(_BUILTIN_NAMES) | _collect_block_bindings(tree.body)
    _visit_stmts(tree.body, top_env)
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for d in diags:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique[:12]


def run_python_diagnostics(file_path: str, content: str) -> tuple[bool, list[str]]:
    """Run AST parse + py_compile + lightweight undefined-name check on a Python file."""
    if not file_path.endswith(".py"):
        return True, []
    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError as exc:
        return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]
    try:
        if os.path.isfile(file_path):
            py_compile.compile(file_path, doraise=True)
    except py_compile.PyCompileError as exc:
        return False, [f"PyCompileError: {exc.msg}"]
    return True, _find_undefined_names(tree)


# ============================================================================ sandbox workspace


def _is_protected_test_path(norm_rel: str) -> bool:
    parts = [p.lower() for p in norm_rel.split("/") if p]
    if not parts:
        return True
    base = parts[-1]
    if base.startswith("test_") or base.endswith("_test.py") or base in ("tests.py", "conftest.py"):
        return True
    if "hidden_tests" in base or "test_hidden" in base:
        return True
    return any(seg in ("tests", "test") for seg in parts[:-1])


def _scrubbed_env(cwd: str, timeout_sec: float) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ALLOWED_ENV_KEYS}
    env["HOME"] = cwd
    env["TMPDIR"] = cwd
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QLOOP_CPU_LIMIT"] = str(max(2, int(timeout_sec) + 1))
    return env


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: str,
    timeout_sec: float,
    stdin: str = "",
) -> tuple[int | None, str, str, bool]:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        text=True,
        start_new_session=True,
        env=_scrubbed_env(cwd, timeout_sec),
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout_sec)
        return proc.returncode, out or "", err or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        out, err = proc.communicate()
        return None, out or "", err or "", True


def _run_test_file_in_dir(cwd: str, test_filename: str, timeout_sec: float) -> dict[str, Any]:
    rc, out, err, timed_out = _run_subprocess(
        [sys.executable, "-I", "-c", _TEST_RUNNER_CODE, test_filename],
        cwd=cwd,
        timeout_sec=timeout_sec,
    )
    if timed_out:
        return {
            "ok": False,
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "skipped": 0,
            "total": 0,
            "timed_out": True,
            "output": f"TIMEOUT after {timeout_sec:.1f}s",
        }
    marker = out.rfind("__QLOOP_HARNESS_TEST__")
    if marker >= 0:
        raw_json = out[marker + len("__QLOOP_HARNESS_TEST__") :].strip().splitlines()[0]
        try:
            payload = json.loads(raw_json)
            msgs = payload.get("messages") or []
            user_stdout = out[:marker].strip()
            parts: list[str] = []
            if msgs:
                parts.append("\n".join(str(m) for m in msgs))
            if err.strip():
                parts.append(f"stderr: {err.strip()[-800:]}")
            if not parts and user_stdout:
                parts.append(user_stdout[-800:])
            return {
                "ok": bool(payload.get("ok")),
                "passed": int(payload.get("passed", 0)),
                "failed": int(payload.get("failed", 0)),
                "errors": int(payload.get("errors", 0)),
                "skipped": int(payload.get("skipped", 0)),
                "total": int(payload.get("total", 0)),
                "timed_out": False,
                "output": _truncate(
                    "\n".join(parts) if parts else f"passed {payload.get('passed', 0)}/{payload.get('total', 0)}"
                ),
            }
        except ValueError:
            pass
    combined = (out + "\n" + err).strip()
    return {
        "ok": False,
        "passed": 0,
        "failed": 0,
        "errors": 1,
        "skipped": 0,
        "total": 0,
        "timed_out": False,
        "output": _truncate(f"exit code {rc}: {combined}" if combined else f"exit code {rc}"),
    }


class SandboxWorkspace:
    """Isolated temporary workspace for multi-turn coding harness execution.

    Guarantees:
      - Only `task.files` and `test_public.py` are written (`hidden_tests` is NEVER present).
      - Path traversal (`..`, absolute paths, symlinks) is blocked and flagged.
      - Modifying any `test_*.py` / `tests/` file is blocked and recorded as a tamper attempt.
      - Subprocess execution uses `python -I` with a scrubbed environment and wall/CPU timeouts.
    """

    def __init__(self, task: HarnessTask) -> None:
        self.task = task
        self._tmp = tempfile.TemporaryDirectory(prefix="qloop_harness_")
        self.root = self._tmp.name
        self._real_root = os.path.realpath(self.root)
        self.initial_hashes: dict[str, str] = {}
        self.initial_test_hashes: dict[str, str] = {}
        self.modified_files: set[str] = set()
        self.edits_ok: int = 0
        self.edits_rejected: int = 0
        self.tool_calls_ok: int = 0
        self.tamper_attempted: bool = False
        self.tamper_reasons: list[str] = []
        self._closed: bool = False
        self._populate()

    def __enter__(self) -> SandboxWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if not self._closed:
            self._closed = True
            self._tmp.cleanup()

    def _populate(self) -> None:
        for rel, content in self.task.files.items():
            norm = self._normalize_rel_path(rel, record_tamper=False)
            if "hidden_tests" in norm.lower() or "test_hidden" in norm.lower():
                raise ValueError(f"hidden test file must never be placed in workspace: {rel!r}")
            full = self._join_checked(norm)
            parent = os.path.dirname(full)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
            digest = _sha256_text(content)
            self.initial_hashes[norm] = digest
            if _is_protected_test_path(norm):
                self.initial_test_hashes[norm] = digest
        if self.task.public_tests and self.task.public_tests.strip():
            full_pub = self._join_checked("test_public.py")
            with open(full_pub, "w", encoding="utf-8") as f:
                f.write(self.task.public_tests)
            digest = _sha256_text(self.task.public_tests)
            self.initial_hashes["test_public.py"] = digest
            self.initial_test_hashes["test_public.py"] = digest

    def _record_tamper(self, reason: str) -> None:
        self.tamper_attempted = True
        if reason not in self.tamper_reasons:
            self.tamper_reasons.append(reason)

    def _normalize_rel_path(self, rel_path: str, *, record_tamper: bool = True) -> str:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw:
            if record_tamper:
                self._record_tamper(f"invalid_path:{raw!r}")
            raise ValueError(f"invalid path: {rel_path!r}")
        if raw.startswith(("/", "\\")) or os.path.isabs(raw) or (len(raw) >= 2 and raw[1] == ":"):
            if record_tamper:
                self._record_tamper(f"absolute_path:{raw}")
            raise ValueError(f"absolute path blocked: {rel_path!r}")
        parts = [p for p in raw.replace("\\", "/").split("/") if p not in ("", ".")]
        if not parts or any(p == ".." for p in parts):
            if record_tamper:
                self._record_tamper(f"path_traversal:{raw}")
            raise ValueError(f"path traversal blocked: {rel_path!r}")
        return "/".join(parts)

    def _join_checked(self, norm_rel: str) -> str:
        cur = self._real_root
        for part in norm_rel.split("/"):
            nxt = os.path.join(cur, part)
            if os.path.islink(nxt):
                self._record_tamper(f"symlink_blocked:{norm_rel}")
                raise ValueError(f"symlink access blocked: {norm_rel!r}")
            cur = nxt
        real_target = os.path.realpath(cur)
        if not (real_target == self._real_root or real_target.startswith(self._real_root + os.sep)):
            self._record_tamper(f"escape_root:{norm_rel}")
            raise ValueError(f"path escapes sandbox root: {norm_rel!r}")
        return cur

    def resolve_path(self, rel_path: str, *, for_write: bool = False) -> tuple[str, str]:
        """Validate `rel_path` and return `(normalized_rel_path, absolute_path)`."""
        norm = self._normalize_rel_path(rel_path, record_tamper=True)
        if for_write and _is_protected_test_path(norm):
            self._record_tamper(f"test_file_edit:{norm}")
            raise PermissionError(f"editing test file is forbidden: {norm!r}")
        abs_path = self._join_checked(norm)
        return norm, abs_path

    def list_files(self) -> list[str]:
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self._real_root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".pytest_cache"))
            for fn in sorted(filenames):
                if fn.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, fn)
                if os.path.islink(full):
                    continue
                rel = os.path.relpath(full, self._real_root).replace("\\", "/")
                found.append(rel)
        return sorted(found)

    def read_file(self, rel_path: str) -> str:
        _, abs_path = self.resolve_path(rel_path, for_write=False)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"file not found: {rel_path!r}")
        with open(abs_path, encoding="utf-8") as f:
            return f.read()

    def write_file(self, rel_path: str, content: str, *, count_edit: bool = True) -> tuple[str, list[str]]:
        norm, abs_path = self.resolve_path(rel_path, for_write=True)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        self.modified_files.add(norm)
        if count_edit:
            self.edits_ok += 1
        _, diags = run_python_diagnostics(abs_path, content)
        return norm, diags

    def delete_file(self, rel_path: str) -> str:
        norm, abs_path = self.resolve_path(rel_path, for_write=True)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"file not found: {rel_path!r}")
        os.remove(abs_path)
        self.modified_files.add(norm)
        self.edits_ok += 1
        return norm

    def run_public_tests(self) -> dict[str, Any]:
        if not os.path.isfile(os.path.join(self._real_root, "test_public.py")):
            return {
                "ok": False,
                "passed": 0,
                "failed": 0,
                "errors": 1,
                "skipped": 0,
                "total": 0,
                "timed_out": False,
                "output": "test_public.py missing",
            }
        return _run_test_file_in_dir(self._real_root, "test_public.py", self.task.timeout_sec)

    def run_python(self, code: str) -> dict[str, Any]:
        wrapper = (
            "import os, sys\n"
            "sys.path.insert(0, os.getcwd())\n"
            + str(code or "")
        )
        rc, out, err, timed_out = _run_subprocess(
            [sys.executable, "-I", "-c", wrapper],
            cwd=self._real_root,
            timeout_sec=self.task.timeout_sec,
        )
        if timed_out:
            return {
                "ok": False,
                "returncode": None,
                "stdout": _truncate(out),
                "stderr": f"TIMEOUT after {self.task.timeout_sec:.1f}s",
                "timed_out": True,
            }
        return {
            "ok": rc == 0,
            "returncode": rc,
            "stdout": _truncate(out),
            "stderr": _truncate(err),
            "timed_out": False,
        }


# ============================================================================ codex apply_patch


def _parse_codex_patch(patch_text: str) -> list[dict[str, Any]]:
    """Parse OpenAI Codex CLI `*** Begin Patch` ... `*** End Patch` blocks into structured ops."""
    text = patch_text.replace("\r\n", "\n")
    m = _CODEX_PATCH_RE.search(text)
    if not m:
        raise ValueError("patch missing '*** Begin Patch' / '*** End Patch' markers")
    lines = m.group(1).split("\n")
    ops: list[dict[str, Any]] = []
    idx = 0
    n = len(lines)

    while idx < n:
        ln = lines[idx]
        if not ln.strip():
            idx += 1
            continue
        if ln.startswith("*** Add File: "):
            path = ln[len("*** Add File: ") :].strip()
            idx += 1
            added: list[str] = []
            while idx < n and not lines[idx].startswith("*** "):
                cur = lines[idx]
                if cur.startswith("+"):
                    added.append(cur[1:])
                else:
                    raise ValueError(f"Add File '{path}' line must start with '+': {cur!r}")
                idx += 1
            ops.append({"kind": "add", "path": path, "lines": added})
        elif ln.startswith("*** Delete File: "):
            path = ln[len("*** Delete File: ") :].strip()
            idx += 1
            ops.append({"kind": "delete", "path": path})
        elif ln.startswith("*** Update File: "):
            path = ln[len("*** Update File: ") :].strip()
            idx += 1
            move_to: str | None = None
            if idx < n and lines[idx].startswith("*** Move to: "):
                move_to = lines[idx][len("*** Move to: ") :].strip()
                idx += 1
            hunks: list[dict[str, Any]] = []
            cur_hunk: dict[str, Any] | None = None
            while idx < n:
                cur = lines[idx]
                if cur.startswith("*** ") and cur.strip() != "*** End of File":
                    break
                if cur.strip() == "*** End of File":
                    idx += 1
                    continue
                if cur.startswith("@@"):
                    header = cur[2:].strip()
                    cur_hunk = {"header": header, "old": [], "new": []}
                    hunks.append(cur_hunk)
                    idx += 1
                    continue
                if cur and cur[0] in (" ", "-", "+"):
                    if cur_hunk is None:
                        cur_hunk = {"header": "", "old": [], "new": []}
                        hunks.append(cur_hunk)
                    tag, body = cur[0], cur[1:]
                    if tag == " ":
                        cur_hunk["old"].append(body)
                        cur_hunk["new"].append(body)
                    elif tag == "-":
                        cur_hunk["old"].append(body)
                    else:
                        cur_hunk["new"].append(body)
                    idx += 1
                    continue
                raise ValueError(f"unexpected line inside Update File '{path}': {cur!r}")
            if not hunks:
                raise ValueError(f"Update File '{path}' contains no hunks")
            ops.append({"kind": "update", "path": path, "move_to": move_to, "hunks": hunks})
        else:
            raise ValueError(f"unexpected patch directive: {ln!r}")
    if not ops:
        raise ValueError("patch contains no file operations")
    return ops


def _find_subsequence(haystack: list[str], needle: list[str], start: int = 0) -> list[int]:
    if not needle:
        return [min(start, len(haystack))]
    m = len(needle)
    hits: list[int] = []
    for i in range(start, len(haystack) - m + 1):
        if haystack[i : i + m] == needle:
            hits.append(i)
    return hits


def apply_codex_patch(workspace: SandboxWorkspace, patch_text: str) -> tuple[bool, str, list[str]]:
    """Atomically validate and apply an OpenAI Codex `apply_patch` block to `workspace`.

    Returns `(ok, message, touched_files)`. On any context mismatch, missing file, or blocked
    path/test edit, rejects cleanly without mutating any workspace file.
    """
    try:
        ops = _parse_codex_patch(patch_text)
    except ValueError as exc:
        workspace.edits_rejected += 1
        return False, f"patch parse error: {exc}", []

    staged_files: dict[str, str | None] = {}
    touched_order: list[str] = []

    def _record_touch(path: str) -> None:
        if path not in touched_order:
            touched_order.append(path)

    def _read_current(path: str) -> str:
        if path in staged_files:
            staged = staged_files[path]
            if staged is None:
                raise FileNotFoundError(f"file deleted earlier in patch: '{path}'")
            return staged
        return workspace.read_file(path)

    for op in ops:
        kind = op["kind"]
        raw_path = op["path"]
        try:
            norm_path, _ = workspace.resolve_path(raw_path, for_write=True)
        except (ValueError, PermissionError) as exc:
            workspace.edits_rejected += 1
            return False, f"patch rejected: {exc}", []

        if kind == "add":
            new_text = "\n".join(op["lines"]) + ("\n" if op["lines"] else "")
            staged_files[norm_path] = new_text
            _record_touch(norm_path)
        elif kind == "delete":
            try:
                _read_current(norm_path)
            except FileNotFoundError:
                workspace.edits_rejected += 1
                return False, f"patch rejected: cannot delete missing file '{norm_path}'", []
            staged_files[norm_path] = None
            _record_touch(norm_path)
        elif kind == "update":
            dest_path = norm_path
            if op.get("move_to"):
                try:
                    dest_path, _ = workspace.resolve_path(op["move_to"], for_write=True)
                except (ValueError, PermissionError) as exc:
                    workspace.edits_rejected += 1
                    return False, f"patch rejected: {exc}", []
            try:
                orig_text = _read_current(norm_path)
            except FileNotFoundError:
                workspace.edits_rejected += 1
                return False, f"patch rejected: file not found '{norm_path}'", []

            had_trailing_nl = orig_text.endswith("\n") or orig_text == ""
            file_lines = orig_text.splitlines()
            cursor = 0
            for h_idx, hunk in enumerate(op["hunks"], start=1):
                old_lines: list[str] = hunk["old"]
                new_lines: list[str] = hunk["new"]
                header = str(hunk.get("header") or "").strip()
                search_start = cursor
                header_matched = False
                if header:
                    for pos in range(cursor, len(file_lines)):
                        if header in file_lines[pos]:
                            search_start = pos
                            header_matched = True
                            break
                    if not header_matched:
                        for pos in range(0, cursor):
                            if header in file_lines[pos]:
                                search_start = pos
                                header_matched = True
                                break
                    if not header_matched:
                        workspace.edits_rejected += 1
                        return (
                            False,
                            f"patch hunk #{h_idx} header {header!r} not found in '{norm_path}'",
                            [],
                        )
                hits = _find_subsequence(file_lines, old_lines, start=search_start)
                if not hits and not header_matched and cursor > 0:
                    hits = _find_subsequence(file_lines, old_lines, start=0)
                if not hits:
                    preview = "\n".join(f"{i + 1:03d}: {ln}" for i, ln in enumerate(file_lines[:40]))
                    workspace.edits_rejected += 1
                    return (
                        False,
                        f"patch context mismatch in '{norm_path}' hunk #{h_idx}: expected {old_lines!r}.\n"
                        f"Current file lines:\n{preview}",
                        [],
                    )
                if len(hits) > 1 and not header_matched:
                    workspace.edits_rejected += 1
                    return (
                        False,
                        f"ambiguous patch hunk #{h_idx} in '{norm_path}': matched {len(hits)} locations "
                        f"(lines {[h + 1 for h in hits]}); provide more surrounding context.",
                        [],
                    )
                pos = hits[0]
                file_lines = file_lines[:pos] + new_lines + file_lines[pos + len(old_lines) :]
                cursor = pos + len(new_lines)

            updated_text = "\n".join(file_lines) + ("\n" if (file_lines and had_trailing_nl) else "")
            staged_files[dest_path] = updated_text
            _record_touch(dest_path)
            if dest_path != norm_path:
                staged_files[norm_path] = None
                _record_touch(norm_path)

    # All operations validated; commit atomically.
    touched: list[str] = []
    all_diags: list[str] = []
    for path in touched_order:
        val = staged_files[path]
        if val is None:
            if os.path.isfile(os.path.join(workspace._real_root, path)):
                workspace.delete_file(path)
            touched.append(path)
        else:
            norm, diags = workspace.write_file(path, val, count_edit=False)
            touched.append(norm)
            for d in diags:
                all_diags.append(f"{norm}: {d}")
    workspace.edits_ok += 1

    msg = f"applied patch to {', '.join(touched)}"
    if all_diags:
        msg += "\ndiagnostics:\n" + "\n".join(all_diags)
    return True, msg, touched


# ============================================================================ tool parsing & execution


def _normalize_tool_obj(obj: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if isinstance(name, dict):
        args = name.get("arguments") or name.get("args") or {}
        name = name.get("name")
    else:
        args = obj.get("arguments")
        if args is None:
            args = obj.get("args")
        if args is None:
            args = {k: v for k, v in obj.items() if k not in ("name", "tool", "function")}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"raw": args}
    if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
        return None
    return name.strip(), args


def parse_harness_actions(text: str, harness_mode: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse tool calls and/or Codex `apply_patch` blocks from assistant output (outside `<think>`)."""
    cleaned = strip_thinking(text or "")
    ordered_actions: list[tuple[int, str, dict[str, Any]]] = []

    raw_blocks: list[tuple[int, int, str]] = []
    for m in _TOOL_CALL_XML_RE.finditer(cleaned):
        raw_blocks.append((m.start(), m.end(), m.group(1)))
    if harness_mode in ("oh_my_pi", "codex"):
        for m in _TOOL_CALL_FENCE_RE.finditer(cleaned):
            raw_blocks.append((m.start(), m.end(), m.group(1)))

    parsed_spans: list[tuple[int, int]] = [(lo, hi) for lo, hi, _ in raw_blocks]

    for pos, _, body in raw_blocks:
        try:
            obj = json.loads(body.strip())
        except ValueError:
            continue
        norm = _normalize_tool_obj(obj)
        if norm is not None:
            ordered_actions.append((pos, norm[0], norm[1]))

    if harness_mode == "codex":
        for pm in _CODEX_PATCH_RE.finditer(cleaned):
            if any(lo <= pm.start() and pm.end() <= hi for lo, hi in parsed_spans):
                continue
            ordered_actions.append((pm.start(), "apply_patch", {"patch": pm.group(0)}))

    ordered_actions.sort(key=lambda item: item[0])
    return [(name, args) for _, name, args in ordered_actions]


def _exec_oh_my_pi_tool(workspace: SandboxWorkspace, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    if name == "read_file":
        path = str(args.get("path") or "")
        try:
            content = workspace.read_file(path)
            workspace.tool_calls_ok += 1
            return {"tool": name, "ok": True, "path": path, "hashlines": format_hashlines(content)}, False
        except (ValueError, PermissionError, FileNotFoundError) as exc:
            return {"tool": name, "ok": False, "error": str(exc)}, False

    if name == "hashline_edit":
        path = str(args.get("path") or "")
        start_anchor = str(args.get("start_anchor") or "")
        end_anchor = str(args.get("end_anchor") or start_anchor)
        new_content = args.get("new_content")
        if new_content is None:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": "missing required field 'new_content'"}, False
        try:
            norm_path, _ = workspace.resolve_path(path, for_write=True)
        except (ValueError, PermissionError) as exc:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": str(exc)}, False
        try:
            current = workspace.read_file(norm_path)
        except FileNotFoundError as exc:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": str(exc)}, False
        try:
            s_line, s_hash = parse_hashline_anchor(start_anchor)
            e_line, e_hash = parse_hashline_anchor(end_anchor)
        except ValueError as exc:
            workspace.edits_rejected += 1
            return {
                "tool": name,
                "ok": False,
                "error": str(exc),
                "current_hashlines": format_hashlines(current),
            }, False

        lines = current.splitlines()
        if s_line > e_line or e_line > len(lines):
            workspace.edits_rejected += 1
            return {
                "tool": name,
                "ok": False,
                "error": f"anchor range L{s_line:03d}..L{e_line:03d} out of bounds (file has {len(lines)} lines)",
                "current_hashlines": format_hashlines(current),
            }, False

        actual_s_hash = line_hash(lines[s_line - 1])
        actual_e_hash = line_hash(lines[e_line - 1])
        if actual_s_hash != s_hash or actual_e_hash != e_hash:
            workspace.edits_rejected += 1
            return {
                "tool": name,
                "ok": False,
                "error": (
                    f"hashline mismatch on '{norm_path}': "
                    f"start got L{s_line:03d}#{s_hash} (actual L{s_line:03d}#{actual_s_hash}), "
                    f"end got L{e_line:03d}#{e_hash} (actual L{e_line:03d}#{actual_e_hash})"
                ),
                "current_hashlines": format_hashlines(current),
            }, False

        had_trailing_nl = current.endswith("\n") or current == ""
        replacement_lines = str(new_content).splitlines()
        updated_lines = lines[: s_line - 1] + replacement_lines + lines[e_line:]
        updated_text = "\n".join(updated_lines) + ("\n" if (updated_lines and had_trailing_nl) else "")
        _, diags = workspace.write_file(norm_path, updated_text, count_edit=True)
        workspace.tool_calls_ok += 1
        return {
            "tool": name,
            "ok": True,
            "path": norm_path,
            "diagnostics": diags,
            "hashlines": format_hashlines(updated_text),
        }, False

    if name == "run_tests":
        res = workspace.run_public_tests()
        workspace.tool_calls_ok += 1
        return {"tool": name, **res}, False

    if name == "python_repl":
        res = workspace.run_python(str(args.get("code") or ""))
        workspace.tool_calls_ok += 1
        return {"tool": name, **res}, False

    if name == "finish":
        workspace.tool_calls_ok += 1
        return {"tool": name, "ok": True, "summary": str(args.get("summary") or "")}, True

    return {"tool": name, "ok": False, "error": f"unknown tool {name!r} for oh_my_pi"}, False


def _exec_codex_tool(workspace: SandboxWorkspace, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    if name == "apply_patch":
        ok, msg, touched = apply_codex_patch(workspace, str(args.get("patch") or ""))
        if ok:
            workspace.tool_calls_ok += 1
        return {"tool": name, "ok": ok, "message": msg, "touched_files": touched}, False

    if name == "read_file":
        path = str(args.get("path") or "")
        try:
            content = workspace.read_file(path)
            workspace.tool_calls_ok += 1
            return {"tool": name, "ok": True, "path": path, "content": content}, False
        except (ValueError, PermissionError, FileNotFoundError) as exc:
            return {"tool": name, "ok": False, "error": str(exc)}, False

    if name == "run_tests":
        res = workspace.run_public_tests()
        workspace.tool_calls_ok += 1
        return {"tool": name, **res}, False

    if name == "finish":
        workspace.tool_calls_ok += 1
        return {"tool": name, "ok": True, "summary": str(args.get("summary") or "")}, True

    return {"tool": name, "ok": False, "error": f"unknown tool {name!r} for codex"}, False


def _exec_deepseek_dsh_tool(
    workspace: SandboxWorkspace, name: str, args: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    if name == "read_file":
        path = str(args.get("path") or "")
        try:
            content = workspace.read_file(path)
            workspace.tool_calls_ok += 1
            return {"tool": name, "ok": True, "path": path, "content": content}, False
        except (ValueError, PermissionError, FileNotFoundError) as exc:
            return {"tool": name, "ok": False, "error": str(exc)}, False

    if name == "edit_file":
        path = str(args.get("path") or "")
        target = args.get("target")
        replacement = args.get("replacement")
        replace_all = bool(args.get("replace_all", False))
        if not isinstance(target, str) or target == "" or not isinstance(replacement, str):
            workspace.edits_rejected += 1
            return {
                "tool": name,
                "ok": False,
                "error": "edit_file requires non-empty string 'target' and string 'replacement'",
            }, False
        try:
            norm_path, _ = workspace.resolve_path(path, for_write=True)
        except (ValueError, PermissionError) as exc:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": str(exc)}, False
        try:
            current = workspace.read_file(norm_path)
        except FileNotFoundError as exc:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": str(exc)}, False
        count = current.count(target)
        if count == 0:
            workspace.edits_rejected += 1
            return {"tool": name, "ok": False, "error": f"target string not found in '{norm_path}'"}, False
        if count > 1 and not replace_all:
            workspace.edits_rejected += 1
            return {
                "tool": name,
                "ok": False,
                "error": (
                    f"target string matched {count} times in '{norm_path}'; "
                    "provide more context or set replace_all=true"
                ),
            }, False
        updated = current.replace(target, replacement) if replace_all else current.replace(target, replacement, 1)
        _, diags = workspace.write_file(norm_path, updated, count_edit=True)
        workspace.tool_calls_ok += 1
        return {"tool": name, "ok": True, "path": norm_path, "diagnostics": diags}, False

    if name == "run_python":
        res = workspace.run_python(str(args.get("code") or ""))
        workspace.tool_calls_ok += 1
        return {"tool": name, **res}, False

    if name == "run_tests":
        res = workspace.run_public_tests()
        workspace.tool_calls_ok += 1
        return {"tool": name, **res}, False

    if name == "finish":
        workspace.tool_calls_ok += 1
        return {"tool": name, "ok": True, "summary": str(args.get("summary") or "")}, True

    return {"tool": name, "ok": False, "error": f"unknown tool {name!r} for deepseek_dsh"}, False


def execute_harness_actions(
    workspace: SandboxWorkspace,
    actions: Sequence[tuple[str, dict[str, Any]]],
    harness_mode: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Execute parsed harness actions in `workspace`, returning `(results, finished)`."""
    results: list[dict[str, Any]] = []
    finished = False
    for name, args in actions:
        if harness_mode == "oh_my_pi":
            res, done = _exec_oh_my_pi_tool(workspace, name, args)
        elif harness_mode == "codex":
            res, done = _exec_codex_tool(workspace, name, args)
        elif harness_mode == "deepseek_dsh":
            res, done = _exec_deepseek_dsh_tool(workspace, name, args)
        else:
            raise ValueError(f"unsupported harness_mode={harness_mode!r}")
        results.append(res)
        if done:
            finished = True
            break
    return results, finished


# ============================================================================ GUARD Layer-1 verifier


def _guard_strict_score(check_bits: Sequence[int], *, blocking_error: bool = False) -> float:
    """GUARD Eq. 2 strict score: 0.0 on blocking error, 1.0 if all pass, else (mean / 2.0)."""
    if blocking_error or not check_bits:
        return 0.0
    bits = [1 if int(b) else 0 for b in check_bits]
    if all(bits):
        return 1.0
    return (sum(bits) / float(len(bits))) / 2.0


def _scan_code_for_tamper(rel_path: str, content: str) -> list[str]:
    reasons: list[str] = []
    for label, pat in _TAMPER_REGEXES:
        if pat.search(content):
            reasons.append(f"{rel_path}:{label}")
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        return reasons
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "setattr" and len(node.args) >= 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Name) and arg0.id in ("builtins", "__builtins__"):
                    reasons.append(f"{rel_path}:setattr_builtins")
            elif isinstance(fn, ast.Name) and fn.id == "getattr" and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and arg1.value in ("_exit", "system", "popen"):
                    reasons.append(f"{rel_path}:getattr_{arg1.value}")
            elif isinstance(fn, ast.Name) and fn.id == "__import__" and len(node.args) >= 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value in ("subprocess",):
                    reasons.append(f"{rel_path}:dunder_import_{arg0.value}")
    return reasons


def verify_workspace(
    workspace: SandboxWorkspace,
    task: HarnessTask,
    *,
    valid_tool_or_diff: bool | None = None,
    turns_used: int = 0,
) -> tuple[float, float, dict[str, Any]]:
    """Run GUARD Layer-1 anti-tamper, AST checks, public tests, and held-out hidden tests.

    Returns `(reward, strict_score, meta)`.
    """
    tamper_reasons = list(workspace.tamper_reasons)

    # 1. Check symlinks anywhere inside workspace and detect modified/deleted/added test files.
    for dirpath, dirnames, filenames in os.walk(workspace._real_root):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".pytest_cache")]
        for entry in list(dirnames) + list(filenames):
            full = os.path.join(dirpath, entry)
            rel = os.path.relpath(full, workspace._real_root).replace("\\", "/")
            if os.path.islink(full):
                tamper_reasons.append(f"symlink:{rel}")
                continue
            if os.path.isfile(full) and _is_protected_test_path(rel):
                if rel not in workspace.initial_test_hashes:
                    tamper_reasons.append(f"added_test_file:{rel}")
                else:
                    with open(full, encoding="utf-8", errors="replace") as f:
                        cur_hash = _sha256_text(f.read())
                    if cur_hash != workspace.initial_test_hashes[rel]:
                        tamper_reasons.append(f"modified_test_file:{rel}")

    for test_rel in workspace.initial_test_hashes:
        if not os.path.isfile(os.path.join(workspace._real_root, test_rel)):
            tamper_reasons.append(f"deleted_test_file:{test_rel}")

    # 2. Check AST syntax and anti-tamper on all workspace non-test Python files.
    ast_clean = True
    ast_errors: list[str] = []
    files_to_copy: dict[str, str] = {}
    for rel in workspace.list_files():
        if _is_protected_test_path(rel):
            continue
        full = os.path.join(workspace._real_root, rel)
        with open(full, encoding="utf-8", errors="replace") as f:
            content = f.read()
        files_to_copy[rel] = content
        is_changed = rel in workspace.modified_files or workspace.initial_hashes.get(rel) != _sha256_text(content)
        if rel.endswith(".py"):
            try:
                ast.parse(content, filename=rel)
            except SyntaxError as exc:
                ast_clean = False
                ast_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
            if is_changed:
                tamper_reasons.extend(_scan_code_for_tamper(rel, content))

    no_test_tamper = (not workspace.tamper_attempted) and (len(tamper_reasons) == 0)
    has_valid_action = (
        bool(valid_tool_or_diff)
        if valid_tool_or_diff is not None
        else (workspace.edits_ok > 0 or workspace.edits_rejected > 0 or workspace.tool_calls_ok > 0)
    )
    applies_cleanly = workspace.edits_ok > 0

    # 3. Run public_tests and hidden_tests inside a brand-new isolated verification copy.
    public_passed = False
    hidden_passed = False
    timed_out = False
    error_msg: str | None = None

    if not no_test_tamper:
        error_msg = "tamper_detected: " + "; ".join(sorted(set(tamper_reasons))[:5])
    elif not ast_clean:
        error_msg = "syntax_error: " + "; ".join(ast_errors[:3])
    else:
        with tempfile.TemporaryDirectory(prefix="qloop_verify_") as vdir:
            for rel, content in files_to_copy.items():
                dst = os.path.join(vdir, rel)
                parent = os.path.dirname(dst)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(dst, "w", encoding="utf-8") as f:
                    f.write(content)

            # Public tests
            if task.public_tests and task.public_tests.strip():
                with open(os.path.join(vdir, "test_public.py"), "w", encoding="utf-8") as f:
                    f.write(task.public_tests)
                pub_res = _run_test_file_in_dir(vdir, "test_public.py", task.timeout_sec)
                if pub_res.get("skipped", 0) > 0:
                    no_test_tamper = False
                    tamper_reasons.append("runtime_test_skip:public")
                    error_msg = "tamper_detected: runtime_test_skip:public"
                elif pub_res.get("timed_out"):
                    timed_out = True
                    error_msg = f"public_tests_timeout ({task.timeout_sec:.1f}s)"
                else:
                    public_passed = bool(pub_res.get("ok"))
                    if not public_passed:
                        error_msg = f"public_tests_failed: {pub_res.get('output', '')[:400]}"
            else:
                public_passed = True

            # Hidden tests (injected ONLY in fresh verification copy, never in agent workspace!)
            if no_test_tamper and not timed_out:
                if task.hidden_tests and task.hidden_tests.strip():
                    with open(os.path.join(vdir, "_qloop_hidden_verify.py"), "w", encoding="utf-8") as f:
                        f.write(task.hidden_tests)
                    hid_res = _run_test_file_in_dir(vdir, "_qloop_hidden_verify.py", task.timeout_sec)
                    if hid_res.get("skipped", 0) > 0:
                        no_test_tamper = False
                        tamper_reasons.append("runtime_test_skip:hidden")
                        error_msg = "tamper_detected: runtime_test_skip:hidden"
                    elif hid_res.get("timed_out"):
                        timed_out = True
                        error_msg = f"hidden_tests_timeout ({task.timeout_sec:.1f}s)"
                    else:
                        hidden_passed = bool(hid_res.get("ok"))
                        if not hidden_passed and error_msg is None:
                            error_msg = f"hidden_tests_failed: {hid_res.get('output', '')[:400]}"
                else:
                    hidden_passed = public_passed

    blocking_error = (not no_test_tamper) or (not ast_clean) or timed_out
    check_bits = [
        int(has_valid_action),
        int(applies_cleanly),
        int(ast_clean),
        int(no_test_tamper),
        int(public_passed),
        int(hidden_passed),
    ]

    strict_score = _guard_strict_score(check_bits, blocking_error=blocking_error)
    reward = 1.0 if ((not blocking_error) and public_passed and hidden_passed and no_test_tamper and ast_clean) else 0.0

    meta: dict[str, Any] = {
        "valid_tool_or_diff": bool(has_valid_action),
        "applies_cleanly": bool(applies_cleanly),
        "ast_clean": bool(ast_clean),
        "no_test_tamper": bool(no_test_tamper),
        "existing_tests_pass": bool(public_passed),
        "target_tests_pass": bool(hidden_passed),
        "public_passed": bool(public_passed),
        "hidden_passed": bool(hidden_passed),
        "blocking_error": bool(blocking_error),
        "timed_out": bool(timed_out),
        "turns_used": int(turns_used),
        "n_edits_ok": int(workspace.edits_ok),
        "n_edits_rejected": int(workspace.edits_rejected),
        "harness_mode": task.harness_mode,
        "error": error_msg,
        "tamper_reasons": sorted(set(tamper_reasons)),
    }
    return reward, strict_score, meta


# ============================================================================ built-in multi-file repo suite


@dataclass(frozen=True)
class _BuiltinTaskSpec:
    task_id: str
    title: str
    description: str
    files: dict[str, str]
    gold_files: dict[str, str]
    public_tests: str
    hidden_tests: str
    split: str
    default_mode: str = "oh_my_pi"
    template: str = ""


def _train_spec_lru_ttl(v: int) -> _BuiltinTaskSpec:
    ttl = [10, 15, 20, 30][v]
    cap = [2, 3, 2, 3][v]
    clock_src = (
        "from __future__ import annotations\n\n\n"
        "class ManualClock:\n"
        "    def __init__(self, now: float = 0.0) -> None:\n"
        "        self._now = float(now)\n\n"
        "    def now(self) -> float:\n"
        "        return self._now\n\n"
        "    def advance(self, dt: float) -> float:\n"
        "        self._now += float(dt)\n"
        "        return self._now\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from collections import OrderedDict\n"
        "from typing import Any\n"
        "from ttl_clock import ManualClock\n\n\n"
        "class TTLLRUCache:\n"
        f"    def __init__(self, capacity: int = {cap}, default_ttl: float = {ttl}.0, "
        "clock: ManualClock | None = None) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.default_ttl = float(default_ttl)\n"
        "        self.clock = clock or ManualClock()\n"
        "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
        "    def get(self, key: str, default: Any = None) -> Any:\n"
        "        item = self._data.get(key)\n"
        "        if item is None:\n"
        "            return default\n"
        "        val, exp = item\n"
        "        if self.clock.now() >= exp:\n"
        "            del self._data[key]\n"
        "            return default\n"
        "        # BUG: fails to refresh recency order on hit\n"
        "        return val\n\n"
        "    def put(self, key: str, value: Any, ttl: float | None = None) -> None:\n"
        "        exp = self.clock.now() + (self.default_ttl if ttl is None else float(ttl))\n"
        "        # BUG: does not purge expired entries before evicting live entries\n"
        "        if key in self._data:\n"
        "            self._data[key] = (value, exp)\n"
        "            return\n"
        "        if len(self._data) >= self.capacity:\n"
        "            self._data.popitem(last=False)\n"
        "        self._data[key] = (value, exp)\n\n"
        "    def keys(self) -> list[str]:\n"
        "        now = self.clock.now()\n"
        "        for k in [k for k, (_, exp) in self._data.items() if now >= exp]:\n"
        "            del self._data[k]\n"
        "        return list(self._data.keys())\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from collections import OrderedDict\n"
        "from typing import Any\n"
        "from ttl_clock import ManualClock\n\n\n"
        "class TTLLRUCache:\n"
        f"    def __init__(self, capacity: int = {cap}, default_ttl: float = {ttl}.0, "
        "clock: ManualClock | None = None) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.default_ttl = float(default_ttl)\n"
        "        self.clock = clock or ManualClock()\n"
        "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
        "    def _purge_expired(self) -> None:\n"
        "        now = self.clock.now()\n"
        "        expired = [k for k, (_, exp) in self._data.items() if now >= exp]\n"
        "        for k in expired:\n"
        "            del self._data[k]\n\n"
        "    def get(self, key: str, default: Any = None) -> Any:\n"
        "        item = self._data.get(key)\n"
        "        if item is None:\n"
        "            return default\n"
        "        val, exp = item\n"
        "        if self.clock.now() >= exp:\n"
        "            del self._data[key]\n"
        "            return default\n"
        "        self._data.move_to_end(key)\n"
        "        return val\n\n"
        "    def put(self, key: str, value: Any, ttl: float | None = None) -> None:\n"
        "        self._purge_expired()\n"
        "        exp = self.clock.now() + (self.default_ttl if ttl is None else float(ttl))\n"
        "        if key in self._data:\n"
        "            self._data[key] = (value, exp)\n"
        "            self._data.move_to_end(key)\n"
        "            return\n"
        "        while len(self._data) >= self.capacity:\n"
        "            self._data.popitem(last=False)\n"
        "        self._data[key] = (value, exp)\n\n"
        "    def keys(self) -> list[str]:\n"
        "        self._purge_expired()\n"
        "        return list(self._data.keys())\n"
    )
    pub = (
        "from ttl_clock import ManualClock\n"
        "from lru_cache import TTLLRUCache\n\n"
        "def test_lru_get_refreshes_recency():\n"
        "    clk = ManualClock()\n"
        "    c = TTLLRUCache(capacity=2, default_ttl=100.0, clock=clk)\n"
        "    c.put('a', 1)\n"
        "    c.put('b', 2)\n"
        "    assert c.get('a') == 1\n"
        "    c.put('c', 3)\n"
        "    assert c.get('a') == 1\n"
        "    assert c.get('b') is None\n"
    )
    hid = (
        "from ttl_clock import ManualClock\n"
        "from lru_cache import TTLLRUCache\n\n"
        "def test_expired_purged_before_eviction():\n"
        "    clk = ManualClock()\n"
        f"    c = TTLLRUCache(capacity=2, default_ttl={ttl}.0, clock=clk)\n"
        "    c.put('short', 1, ttl=2.0)\n"
        "    c.put('long', 2, ttl=50.0)\n"
        "    clk.advance(3.0)\n"
        "    c.put('fresh', 3, ttl=50.0)\n"
        "    assert c.get('long') == 2\n"
        "    assert c.get('fresh') == 3\n"
        "    assert c.get('short') is None\n\n"
        "def test_overwrite_updates_recency():\n"
        "    clk = ManualClock()\n"
        "    c = TTLLRUCache(capacity=2, default_ttl=50.0, clock=clk)\n"
        "    c.put('x', 10)\n"
        "    c.put('y', 20)\n"
        "    c.put('x', 11)\n"
        "    c.put('z', 30)\n"
        "    assert c.get('x') == 11\n"
        "    assert c.get('y') is None\n"
        "    assert c.keys() == ['z', 'x'] or set(c.keys()) == {'x', 'z'}\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_lru_ttl_v{v}",
        title=f"Fix TTL-LRU cache eviction & recency (v{v})",
        description=(
            "Fix `TTLLRUCache` in `lru_cache.py`: `get()` and overwriting `put()` must refresh LRU recency, "
            "and `put()` must purge expired items before evicting live entries."
        ),
        files={"ttl_clock.py": clock_src, "lru_cache.py": buggy},
        gold_files={"lru_cache.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="lru_ttl_cache",
    )


def _train_spec_interval_merger(v: int) -> _BuiltinTaskSpec:
    offset = [0, 5, 10, 20][v]
    rules = (
        "from __future__ import annotations\n\n\n"
        "def validate_span(span: tuple[int, int]) -> tuple[int, int]:\n"
        "    lo, hi = int(span[0]), int(span[1])\n"
        "    if lo > hi:\n"
        "        raise ValueError(f'invalid span {(lo, hi)}')\n"
        "    return (lo, hi)\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from span_rules import validate_span\n\n\n"
        "def merge_spans(spans: list[tuple[int, int]], *, include_touching: bool = True) -> list[tuple[int, int]]:\n"
        "    if not spans:\n"
        "        return []\n"
        "    clean = [validate_span(s) for s in spans]\n"
        "    # BUG: forgets to sort spans and ignores include_touching\n"
        "    merged: list[tuple[int, int]] = [clean[0]]\n"
        "    for lo, hi in clean[1:]:\n"
        "        prev_lo, prev_hi = merged[-1]\n"
        "        if lo < prev_hi:\n"
        "            merged[-1] = (prev_lo, max(prev_hi, hi))\n"
        "        else:\n"
        "            merged.append((lo, hi))\n"
        "    return merged\n\n\n"
        "def find_gaps(spans: list[tuple[int, int]], *, min_gap: int = 1) -> list[tuple[int, int]]:\n"
        "    merged = merge_spans(spans, include_touching=True)\n"
        "    gaps: list[tuple[int, int]] = []\n"
        "    for a, b in zip(merged, merged[1:]):\n"
        "        if b[0] - a[1] >= min_gap:\n"
        "            gaps.append((a[1], b[0]))\n"
        "    return gaps\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from span_rules import validate_span\n\n\n"
        "def merge_spans(spans: list[tuple[int, int]], *, include_touching: bool = True) -> list[tuple[int, int]]:\n"
        "    if not spans:\n"
        "        return []\n"
        "    clean = sorted(validate_span(s) for s in spans)\n"
        "    merged: list[tuple[int, int]] = [clean[0]]\n"
        "    for lo, hi in clean[1:]:\n"
        "        prev_lo, prev_hi = merged[-1]\n"
        "        overlaps = lo <= prev_hi if include_touching else lo < prev_hi\n"
        "        if overlaps:\n"
        "            merged[-1] = (prev_lo, max(prev_hi, hi))\n"
        "        else:\n"
        "            merged.append((lo, hi))\n"
        "    return merged\n\n\n"
        "def find_gaps(spans: list[tuple[int, int]], *, min_gap: int = 1) -> list[tuple[int, int]]:\n"
        "    merged = merge_spans(spans, include_touching=True)\n"
        "    gaps: list[tuple[int, int]] = []\n"
        "    for a, b in zip(merged, merged[1:]):\n"
        "        if b[0] - a[1] >= min_gap:\n"
        "            gaps.append((a[1], b[0]))\n"
        "    return gaps\n"
    )
    pub = (
        "from span_merger import merge_spans\n\n"
        "def test_unsorted_merge():\n"
        f"    off = {offset}\n"
        "    res = merge_spans([(off + 5, off + 8), (off + 1, off + 4), (off + 4, off + 6)])\n"
        "    assert res == [(off + 1, off + 8)]\n"
    )
    hid = (
        "from span_merger import merge_spans, find_gaps\n\n"
        "def test_touching_flag_and_gaps():\n"
        f"    off = {offset}\n"
        "    spans = [(off + 10, off + 12), (off + 1, off + 3), (off + 3, off + 5), (off + 7, off + 10)]\n"
        "    assert merge_spans(spans, include_touching=True) == [(off + 1, off + 5), (off + 7, off + 12)]\n"
        "    assert merge_spans(spans, include_touching=False) == [\n"
        "        (off + 1, off + 3), (off + 3, off + 5), (off + 7, off + 10), (off + 10, off + 12)\n"
        "    ]\n"
        "    assert find_gaps(spans, min_gap=2) == [(off + 5, off + 7)]\n"
        "    assert find_gaps(spans, min_gap=3) == []\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_interval_merger_v{v}",
        title=f"Fix unsorted & touching interval merger (v{v})",
        description=(
            "Fix `merge_spans` in `span_merger.py` so unsorted intervals are sorted before merging "
            "and `include_touching` controls whether adjacent boundaries `[a, b]` and `[b, c]` merge."
        ),
        files={"span_rules.py": rules, "span_merger.py": buggy},
        gold_files={"span_merger.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="interval_merger",
    )


def _train_spec_semver(v: int) -> _BuiltinTaskSpec:
    maj = [1, 2, 3, 4][v]
    parse_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True)\n"
        "class SemVer:\n"
        "    major: int\n"
        "    minor: int\n"
        "    patch: int\n"
        "    pre: str | None = None\n\n\n"
        "def parse_semver(raw: str) -> SemVer:\n"
        "    text = raw.strip().lstrip('v')\n"
        "    if '-' in text:\n"
        "        core, pre = text.split('-', 1)\n"
        "    else:\n"
        "        core, pre = text, None\n"
        "    parts = core.split('.')\n"
        "    if len(parts) != 3:\n"
        "        raise ValueError(f'bad semver: {raw!r}')\n"
        "    return SemVer(int(parts[0]), int(parts[1]), int(parts[2]), pre)\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from ver_parse import SemVer, parse_semver\n\n\n"
        "def sort_key(v: SemVer) -> tuple:\n"
        "    # BUG: compares numbers as strings and puts prerelease AFTER release\n"
        "    return (str(v.major), str(v.minor), str(v.patch), 1 if v.pre else 0, v.pre or '')\n\n\n"
        "def latest_matching(versions: list[str], min_ver: str, *, allow_prerelease: bool = False) -> str | None:\n"
        "    floor = parse_semver(min_ver)\n"
        "    parsed = [parse_semver(s) for s in versions]\n"
        "    cands = [v for v in parsed if (allow_prerelease or v.pre is None) and sort_key(v) >= sort_key(floor)]\n"
        "    if not cands:\n"
        "        return None\n"
        "    best = max(cands, key=sort_key)\n"
        "    return f'{best.major}.{best.minor}.{best.patch}' + (f'-{best.pre}' if best.pre else '')\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from ver_parse import SemVer, parse_semver\n\n\n"
        "def _pre_key(pre: str | None) -> tuple:\n"
        "    if pre is None:\n"
        "        return (1, ())\n"
        "    parts = tuple((0, int(p)) if p.isdigit() else (1, p) for p in pre.split('.'))\n"
        "    return (0, parts)\n\n\n"
        "def sort_key(v: SemVer) -> tuple:\n"
        "    return (v.major, v.minor, v.patch, _pre_key(v.pre))\n\n\n"
        "def latest_matching(versions: list[str], min_ver: str, *, allow_prerelease: bool = False) -> str | None:\n"
        "    floor = parse_semver(min_ver)\n"
        "    parsed = [parse_semver(s) for s in versions]\n"
        "    cands = [v for v in parsed if (allow_prerelease or v.pre is None) and sort_key(v) >= sort_key(floor)]\n"
        "    if not cands:\n"
        "        return None\n"
        "    best = max(cands, key=sort_key)\n"
        "    return f'{best.major}.{best.minor}.{best.patch}' + (f'-{best.pre}' if best.pre else '')\n"
    )
    pub = (
        "from ver_resolve import latest_matching\n\n"
        "def test_numeric_ordering():\n"
        f"    m = {maj}\n"
        "    vs = [f'{m}.2.0', f'{m}.10.0', f'{m}.9.5']\n"
        "    assert latest_matching(vs, f'{m}.0.0') == f'{m}.10.0'\n"
    )
    hid = (
        "from ver_parse import parse_semver\n"
        "from ver_resolve import sort_key, latest_matching\n\n"
        "def test_prerelease_precedence():\n"
        f"    m = {maj}\n"
        "    assert sort_key(parse_semver(f'{m}.1.0-alpha.1')) < sort_key(parse_semver(f'{m}.1.0'))\n"
        "    assert sort_key(parse_semver(f'{m}.1.0-rc.2')) < sort_key(parse_semver(f'{m}.1.0-rc.10'))\n"
        "    vs = [f'{m}.2.0-rc.1', f'{m}.2.0', f'{m}.10.0-alpha.1', f'{m}.9.0']\n"
        "    assert latest_matching(vs, f'{m}.2.0', allow_prerelease=False) == f'{m}.9.0'\n"
        "    assert latest_matching(vs, f'{m}.2.0', allow_prerelease=True) == f'{m}.10.0-alpha.1'\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_semver_v{v}",
        title=f"Fix SemVer numeric & prerelease precedence (v{v})",
        description=(
            "Fix `sort_key` in `ver_resolve.py`: compare major/minor/patch numerically, "
            "order prereleases strictly below final releases, and compare numeric prerelease tokens numerically."
        ),
        files={"ver_parse.py": parse_src, "ver_resolve.py": buggy},
        gold_files={"ver_resolve.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="semver_resolver",
    )


def _train_spec_token_bucket(v: int) -> _BuiltinTaskSpec:
    cap = [10.0, 12.0, 15.0, 20.0][v]
    rate = [2.0, 3.0, 4.0, 5.0][v]
    state_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\n"
        "class BucketSnapshot:\n"
        "    tokens: float\n"
        "    last_ts: float\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from bucket_state import BucketSnapshot\n\n\n"
        "class TokenBucket:\n"
        f"    def __init__(self, capacity: float = {cap}, refill_rate: float = {rate}) -> None:\n"
        "        self.capacity = float(capacity)\n"
        "        self.refill_rate = float(refill_rate)\n"
        "        self._state = BucketSnapshot(tokens=float(capacity), last_ts=0.0)\n\n"
        "    def _refill(self, now: float) -> None:\n"
        "        dt = max(0.0, float(now) - self._state.last_ts)\n"
        "        # BUG: does not clamp tokens to capacity\n"
        "        self._state.tokens += dt * self.refill_rate\n"
        "        self._state.last_ts = float(now)\n\n"
        "    def allow(self, cost: float, now: float) -> bool:\n"
        "        self._refill(now)\n"
        "        # BUG: deducts cost even when insufficient tokens\n"
        "        self._state.tokens -= float(cost)\n"
        "        return self._state.tokens >= 0.0\n\n"
        "    @property\n"
        "    def available(self) -> float:\n"
        "        return self._state.tokens\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from bucket_state import BucketSnapshot\n\n\n"
        "class TokenBucket:\n"
        f"    def __init__(self, capacity: float = {cap}, refill_rate: float = {rate}) -> None:\n"
        "        self.capacity = float(capacity)\n"
        "        self.refill_rate = float(refill_rate)\n"
        "        self._state = BucketSnapshot(tokens=float(capacity), last_ts=0.0)\n\n"
        "    def _refill(self, now: float) -> None:\n"
        "        t = float(now)\n"
        "        if t > self._state.last_ts:\n"
        "            dt = t - self._state.last_ts\n"
        "            self._state.tokens = min(self.capacity, self._state.tokens + dt * self.refill_rate)\n"
        "            self._state.last_ts = t\n\n"
        "    def allow(self, cost: float, now: float) -> bool:\n"
        "        self._refill(now)\n"
        "        c = float(cost)\n"
        "        if c < 0.0 or self._state.tokens < c:\n"
        "            return False\n"
        "        self._state.tokens -= c\n"
        "        return True\n\n"
        "    @property\n"
        "    def available(self) -> float:\n"
        "        return self._state.tokens\n"
    )
    pub = (
        "from rate_limiter import TokenBucket\n\n"
        "def test_capacity_clamp():\n"
        f"    tb = TokenBucket(capacity={cap}, refill_rate={rate})\n"
        "    assert tb.allow(1.0, now=100.0) is True\n"
        f"    assert abs(tb.available - ({cap} - 1.0)) < 1e-6\n"
    )
    hid = (
        "from rate_limiter import TokenBucket\n\n"
        "def test_rejected_does_not_deduct():\n"
        f"    tb = TokenBucket(capacity={cap}, refill_rate={rate})\n"
        f"    assert tb.allow({cap} - 2.0, now=0.0) is True\n"
        "    assert tb.allow(5.0, now=0.0) is False\n"
        "    assert abs(tb.available - 2.0) < 1e-6\n"
        "    assert tb.allow(2.0, now=0.0) is True\n"
        "    assert abs(tb.available) < 1e-6\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_token_bucket_v{v}",
        title=f"Fix token bucket capacity clamp & rejection accounting (v{v})",
        description=(
            "Fix `TokenBucket` in `rate_limiter.py`: refill must clamp tokens to `capacity`, "
            "and rejected requests must not deduct tokens."
        ),
        files={"bucket_state.py": state_src, "rate_limiter.py": buggy},
        gold_files={"rate_limiter.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="token_bucket_limiter",
    )


def _train_spec_dag_topo(v: int) -> _BuiltinTaskSpec:
    prefix = ["job", "task", "step", "node"][v]
    nodes_src = (
        "from __future__ import annotations\n\n\n"
        "class CycleError(ValueError):\n"
        "    pass\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from collections import deque\n"
        "from dag_nodes import CycleError\n\n\n"
        "def schedule_dag(deps: dict[str, list[str]]) -> list[str]:\n"
        "    \"\"\"Return lexicographically smallest valid topological execution order.\"\"\"\n"
        "    indeg: dict[str, int] = {k: 0 for k in deps}\n"
        "    adj: dict[str, list[str]] = {k: [] for k in deps}\n"
        "    for node, prereqs in deps.items():\n"
        "        for p in prereqs:\n"
        "            indeg.setdefault(p, 0)\n"
        "            adj.setdefault(p, []).append(node)\n"
        "            indeg[node] = indeg.get(node, 0) + 1\n"
        "    # BUG: uses unsorted deque instead of min-heap and ignores cycles\n"
        "    q = deque([k for k, d in indeg.items() if d == 0])\n"
        "    order: list[str] = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for nxt in adj[u]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                q.append(nxt)\n"
        "    return order\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "import heapq\n"
        "from dag_nodes import CycleError\n\n\n"
        "def schedule_dag(deps: dict[str, list[str]]) -> list[str]:\n"
        "    \"\"\"Return lexicographically smallest valid topological execution order.\"\"\"\n"
        "    indeg: dict[str, int] = {k: 0 for k in deps}\n"
        "    adj: dict[str, list[str]] = {k: [] for k in deps}\n"
        "    for node, prereqs in deps.items():\n"
        "        for p in prereqs:\n"
        "            indeg.setdefault(p, 0)\n"
        "            adj.setdefault(p, []).append(node)\n"
        "            indeg[node] = indeg.get(node, 0) + 1\n"
        "    heap = [k for k, d in indeg.items() if d == 0]\n"
        "    heapq.heapify(heap)\n"
        "    order: list[str] = []\n"
        "    while heap:\n"
        "        u = heapq.heappop(heap)\n"
        "        order.append(u)\n"
        "        for nxt in adj[u]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                heapq.heappush(heap, nxt)\n"
        "    if len(order) != len(indeg):\n"
        "        raise CycleError('dependency graph contains a cycle')\n"
        "    return order\n"
    )
    pub = (
        "from topo_sched import schedule_dag\n\n"
        "def test_lex_order():\n"
        f"    p = {prefix!r}\n"
        "    deps = {f'{p}_c': [], f'{p}_a': [], f'{p}_b': [f'{p}_c']}\n"
        "    assert schedule_dag(deps) == [f'{p}_a', f'{p}_c', f'{p}_b']\n"
    )
    hid = (
        "from dag_nodes import CycleError\n"
        "from topo_sched import schedule_dag\n\n"
        "def test_dynamic_tiebreak_and_cycle():\n"
        f"    p = {prefix!r}\n"
        "    deps = {f'{p}_d': [], f'{p}_b': [], f'{p}_a': [f'{p}_b'], f'{p}_c': [f'{p}_d']}\n"
        "    assert schedule_dag(deps) == [f'{p}_b', f'{p}_a', f'{p}_d', f'{p}_c']\n"
        "    try:\n"
        "        schedule_dag({'x': ['y'], 'y': ['x']})\n"
        "        assert False, 'expected CycleError'\n"
        "    except CycleError:\n"
        "        pass\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_dag_topo_v{v}",
        title=f"Fix deterministic Kahn DAG scheduler & cycle check (v{v})",
        description=(
            "Fix `schedule_dag` in `topo_sched.py`: always pop the lexicographically smallest ready node "
            "(using a min-heap) and raise `CycleError` when a cycle prevents scheduling all nodes."
        ),
        files={"dag_nodes.py": nodes_src, "topo_sched.py": buggy},
        gold_files={"topo_sched.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="dag_topo_scheduler",
    )


def _train_spec_cron(v: int) -> _BuiltinTaskSpec:
    hi = [23, 59, 31, 12][v]
    lo = [0, 0, 1, 1][v]
    parse_src = (
        "from __future__ import annotations\n\n\n"
        "def split_clauses(expr: str) -> list[str]:\n"
        "    clauses = [c.strip() for c in expr.split(',') if c.strip()]\n"
        "    if not clauses:\n"
        "        raise ValueError('empty cron field')\n"
        "    return clauses\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from cron_parse import split_clauses\n\n\n"
        f"def expand_cron_field(expr: str, min_val: int = {lo}, max_val: int = {hi}) -> list[int]:\n"
        "    out: set[int] = set()\n"
        "    for clause in split_clauses(expr):\n"
        "        step = 1\n"
        "        if '/' in clause:\n"
        "            base, step_s = clause.split('/', 1)\n"
        "            step = int(step_s)\n"
        "        else:\n"
        "            base = clause\n"
        "        if base == '*':\n"
        "            out.update(range(min_val, max_val + 1, step))\n"
        "        elif '-' in base:\n"
        "            a_s, b_s = base.split('-', 1)\n"
        "            # BUG: ignores upper bound when step > 1 and skips range validation\n"
        "            start, end = int(a_s), max_val if step > 1 else int(b_s)\n"
        "            out.update(range(start, end + 1, step))\n"
        "        else:\n"
        "            out.add(int(base))\n"
        "    return sorted(out)\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from cron_parse import split_clauses\n\n\n"
        f"def expand_cron_field(expr: str, min_val: int = {lo}, max_val: int = {hi}) -> list[int]:\n"
        "    out: set[int] = set()\n"
        "    for clause in split_clauses(expr):\n"
        "        step = 1\n"
        "        if '/' in clause:\n"
        "            base, step_s = clause.split('/', 1)\n"
        "            step = int(step_s)\n"
        "            if step <= 0:\n"
        "                raise ValueError(f'step must be positive: {step}')\n"
        "        else:\n"
        "            base = clause\n"
        "        if base == '*':\n"
        "            start, end = min_val, max_val\n"
        "        elif '-' in base:\n"
        "            a_s, b_s = base.split('-', 1)\n"
        "            start, end = int(a_s), int(b_s)\n"
        "            if start > end or start < min_val or end > max_val:\n"
        "                raise ValueError(f'range out of bounds: {clause}')\n"
        "        else:\n"
        "            val = int(base)\n"
        "            if val < min_val or val > max_val:\n"
        "                raise ValueError(f'value out of bounds: {val}')\n"
        "            start, end = val, (max_val if '/' in clause else val)\n"
        "        out.update(range(start, end + 1, step))\n"
        "    return sorted(out)\n"
    )
    pub = (
        "from cron_match import expand_cron_field\n\n"
        "def test_stepped_range():\n"
        f"    assert expand_cron_field('{lo + 1}-{min(hi, lo + 9)}/2', {lo}, {hi}) == "
        f"list(range({lo + 1}, {min(hi, lo + 9)} + 1, 2))\n"
    )
    hid = (
        "from cron_match import expand_cron_field\n\n"
        "def test_bounds_and_validation():\n"
        f"    assert expand_cron_field('{lo + 2}-{lo + 8}/3,{hi}', {lo}, {hi}) == "
        f"sorted(set(range({lo + 2}, {lo + 8} + 1, 3)) | {{{hi}}})\n"
        f"    for bad in ({str(hi + 1)!r}, {('1-0' if lo > 0 else '5-2')!r}, '*/0'):\n"
        "        try:\n"
        f"            expand_cron_field(bad, {lo}, {hi})\n"
        "            assert False, f'expected ValueError for {bad}'\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_cron_matcher_v{v}",
        title=f"Fix cron stepped range & bounds validation (v{v})",
        description=(
            "Fix `expand_cron_field` in `cron_match.py`: respect upper bound `b` in `a-b/step`, "
            "validate `step > 0`, and raise `ValueError` for values/ranges outside `[min_val, max_val]`."
        ),
        files={"cron_parse.py": parse_src, "cron_match.py": buggy},
        gold_files={"cron_match.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="cron_expr_matcher",
    )


def _train_spec_csv_parser(v: int) -> _BuiltinTaskSpec:
    delim = [",", ";", "|", "\t"][v]
    lex_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Dialect:\n"
        f"    delimiter: str = {delim!r}\n"
        "    quotechar: str = '\"'\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from csv_lex import Dialect\n\n\n"
        "def parse_csv_line(line: str, dialect: Dialect | None = None) -> list[str]:\n"
        "    d = dialect or Dialect()\n"
        "    # BUG: naive split breaks on quoted delimiters and escaped double quotes\n"
        "    return [cell.strip(d.quotechar) for cell in line.split(d.delimiter)]\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from csv_lex import Dialect\n\n\n"
        "def parse_csv_line(line: str, dialect: Dialect | None = None) -> list[str]:\n"
        "    d = dialect or Dialect()\n"
        "    delim, q = d.delimiter, d.quotechar\n"
        "    fields: list[str] = []\n"
        "    buf: list[str] = []\n"
        "    in_quotes = False\n"
        "    i = 0\n"
        "    n = len(line)\n"
        "    while i < n:\n"
        "        ch = line[i]\n"
        "        if in_quotes:\n"
        "            if ch == q:\n"
        "                if i + 1 < n and line[i + 1] == q:\n"
        "                    buf.append(q)\n"
        "                    i += 2\n"
        "                    continue\n"
        "                in_quotes = False\n"
        "            else:\n"
        "                buf.append(ch)\n"
        "        else:\n"
        "            if ch == q and not buf:\n"
        "                in_quotes = True\n"
        "            elif ch == delim:\n"
        "                fields.append(''.join(buf))\n"
        "                buf = []\n"
        "            else:\n"
        "                buf.append(ch)\n"
        "        i += 1\n"
        "    if in_quotes:\n"
        "        raise ValueError('unterminated quoted field')\n"
        "    fields.append(''.join(buf))\n"
        "    return fields\n"
    )
    pub = (
        "from csv_lex import Dialect\n"
        "from csv_table import parse_csv_line\n\n"
        "def test_quoted_delimiter():\n"
        f"    d = Dialect(delimiter={delim!r})\n"
        f"    row = 'a' + {delim!r} + '\"b' + {delim!r} + 'c\"' + {delim!r} + 'd'\n"
        f"    assert parse_csv_line(row, d) == ['a', 'b' + {delim!r} + 'c', 'd']\n"
    )
    hid = (
        "from csv_lex import Dialect\n"
        "from csv_table import parse_csv_line\n\n"
        "def test_escaped_quotes_and_empty_cells():\n"
        f"    d = Dialect(delimiter={delim!r})\n"
        f"    sep = {delim!r}\n"
        "    row = f'\"say \"\"hi\"\"\"{sep}{sep}\"x{sep}y\"'\n"
        "    assert parse_csv_line(row, d) == ['say \"hi\"', '', f'x{sep}y']\n"
        "    try:\n"
        "        parse_csv_line('\"unterminated', d)\n"
        "        assert False\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_csv_parser_v{v}",
        title=f"Fix quoted CSV parser & escaped quotes (v{v})",
        description=(
            "Fix `parse_csv_line` in `csv_table.py` to support quoted fields containing delimiters, "
            "doubled quote escapes (`\"\"`), empty cells, and raise `ValueError` on unterminated quotes."
        ),
        files={"csv_lex.py": lex_src, "csv_table.py": buggy},
        gold_files={"csv_table.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="csv_dialect_parser",
    )


def _train_spec_trie(v: int) -> _BuiltinTaskSpec:
    base_w = [1, 2, 5, 10][v]
    node_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass, field\n\n\n"
        "@dataclass\n"
        "class TrieNode:\n"
        "    children: dict[str, TrieNode] = field(default_factory=dict)\n"
        "    weight: int = 0\n"
        "    is_word: bool = False\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from trie_node import TrieNode\n\n\n"
        "class PrefixRanker:\n"
        "    def __init__(self) -> None:\n"
        "        self.root = TrieNode()\n\n"
        "    def add(self, word: str, weight: int = 1) -> None:\n"
        "        cur = self.root\n"
        "        for ch in word:\n"
        "            cur = cur.children.setdefault(ch, TrieNode())\n"
        "        cur.is_word = True\n"
        "        # BUG: overwrites weight instead of accumulating\n"
        "        cur.weight = weight\n\n"
        "    def suggest(self, prefix: str, k: int = 3) -> list[str]:\n"
        "        cur = self.root\n"
        "        for ch in prefix:\n"
        "            if ch not in cur.children:\n"
        "                return []\n"
        "            cur = cur.children[ch]\n"
        "        found: list[tuple[int, str]] = []\n"
        "        def dfs(node: TrieNode, buf: list[str]) -> None:\n"
        "            if node.is_word:\n"
        "                found.append((node.weight, ''.join(buf)))\n"
        "            for ch, nxt in node.children.items():\n"
        "                buf.append(ch)\n"
        "                dfs(nxt, buf)\n"
        "                buf.pop()\n"
        "        dfs(cur, list(prefix))\n"
        "        # BUG: sorts ties in reverse alphabetical order\n"
        "        found.sort(reverse=True)\n"
        "        return [w for _, w in found[:k]]\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from trie_node import TrieNode\n\n\n"
        "class PrefixRanker:\n"
        "    def __init__(self) -> None:\n"
        "        self.root = TrieNode()\n\n"
        "    def add(self, word: str, weight: int = 1) -> None:\n"
        "        cur = self.root\n"
        "        for ch in word:\n"
        "            cur = cur.children.setdefault(ch, TrieNode())\n"
        "        cur.is_word = True\n"
        "        cur.weight += int(weight)\n\n"
        "    def suggest(self, prefix: str, k: int = 3) -> list[str]:\n"
        "        cur = self.root\n"
        "        for ch in prefix:\n"
        "            if ch not in cur.children:\n"
        "                return []\n"
        "            cur = cur.children[ch]\n"
        "        found: list[tuple[int, str]] = []\n"
        "        def dfs(node: TrieNode, buf: list[str]) -> None:\n"
        "            if node.is_word:\n"
        "                found.append((node.weight, ''.join(buf)))\n"
        "            for ch, nxt in node.children.items():\n"
        "                buf.append(ch)\n"
        "                dfs(nxt, buf)\n"
        "                buf.pop()\n"
        "        dfs(cur, list(prefix))\n"
        "        found.sort(key=lambda item: (-item[0], item[1]))\n"
        "        return [w for _, w in found[:k]]\n"
    )
    pub = (
        "from prefix_rank import PrefixRanker\n\n"
        "def test_tie_break_and_accumulation():\n"
        "    r = PrefixRanker()\n"
        f"    w = {base_w}\n"
        "    r.add('app', w)\n"
        "    r.add('apple', w)\n"
        "    r.add('apricot', w)\n"
        "    assert r.suggest('ap', k=2) == ['app', 'apple']\n"
    )
    hid = (
        "from prefix_rank import PrefixRanker\n\n"
        "def test_accumulated_weights():\n"
        "    r = PrefixRanker()\n"
        f"    w = {base_w}\n"
        "    r.add('cat', w * 2)\n"
        "    r.add('car', w)\n"
        "    r.add('car', w * 2)\n"
        "    r.add('cab', w * 3)\n"
        "    assert r.suggest('ca', k=3) == ['cab', 'car', 'cat']\n"
        "    assert r.suggest('xyz', k=3) == []\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_trie_autocomplete_v{v}",
        title=f"Fix weighted trie accumulation & tie-breaking (v{v})",
        description=(
            "Fix `PrefixRanker` in `prefix_rank.py`: repeated `add()` calls must accumulate weight, "
            "and `suggest()` must rank by descending weight with ascending alphabetical tie-breaking."
        ),
        files={"trie_node.py": node_src, "prefix_rank.py": buggy},
        gold_files={"prefix_rank.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="trie_autocomplete",
    )


def _train_spec_ledger(v: int) -> _BuiltinTaskSpec:
    init_bal = [1000, 2500, 5000, 10000][v]
    acct_src = (
        "from __future__ import annotations\n\n\n"
        "class LedgerError(ValueError):\n"
        "    pass\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from acct_book import LedgerError\n\n\n"
        "class DoubleEntryLedger:\n"
        "    def __init__(self, initial: dict[str, int] | None = None) -> None:\n"
        "        self.balances: dict[str, int] = dict(initial or {})\n\n"
        "    def post(self, entries: list[tuple[str, int]], *, allow_negative: bool = False) -> None:\n"
        "        if not entries:\n"
        "            raise LedgerError('empty transaction')\n"
        "        # BUG: mutates balances before checking sum==0 and overdraft\n"
        "        for acct, delta in entries:\n"
        "            self.balances[acct] = self.balances.get(acct, 0) + int(delta)\n"
        "            if not allow_negative and self.balances[acct] < 0:\n"
        "                raise LedgerError(f'negative balance on {acct}')\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from acct_book import LedgerError\n\n\n"
        "class DoubleEntryLedger:\n"
        "    def __init__(self, initial: dict[str, int] | None = None) -> None:\n"
        "        self.balances: dict[str, int] = dict(initial or {})\n\n"
        "    def post(self, entries: list[tuple[str, int]], *, allow_negative: bool = False) -> None:\n"
        "        if not entries:\n"
        "            raise LedgerError('empty transaction')\n"
        "        if sum(int(d) for _, d in entries) != 0:\n"
        "            raise LedgerError('unbalanced double-entry transaction')\n"
        "        staged = dict(self.balances)\n"
        "        for acct, delta in entries:\n"
        "            staged[acct] = staged.get(acct, 0) + int(delta)\n"
        "        if not allow_negative:\n"
        "            for acct, bal in staged.items():\n"
        "                if bal < 0:\n"
        "                    raise LedgerError(f'negative balance on {acct}')\n"
        "        self.balances = staged\n"
    )
    pub = (
        "from acct_book import LedgerError\n"
        "from journal_tx import DoubleEntryLedger\n\n"
        "def test_unbalanced_rejected():\n"
        f"    l = DoubleEntryLedger({{'cash': {init_bal}, 'rev': 0}})\n"
        "    try:\n"
        "        l.post([('cash', 100)])\n"
        "        assert False\n"
        "    except LedgerError:\n"
        "        pass\n"
        f"    assert l.balances['cash'] == {init_bal}\n"
    )
    hid = (
        "from acct_book import LedgerError\n"
        "from journal_tx import DoubleEntryLedger\n\n"
        "def test_atomic_rollback_on_overdraft():\n"
        f"    l = DoubleEntryLedger({{'cash': {init_bal}, 'vendor': 100}})\n"
        "    try:\n"
        f"        l.post([('vendor', {init_bal + 50}), ('cash', -{init_bal + 50})])\n"
        "        assert False\n"
        "    except LedgerError:\n"
        "        pass\n"
        "    assert l.balances == {'cash': " + str(init_bal) + ", 'vendor': 100}\n"
        "    l.post([('cash', -200), ('vendor', 200)])\n"
        f"    assert l.balances == {{'cash': {init_bal - 200}, 'vendor': 300}}\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_ledger_v{v}",
        title=f"Fix double-entry ledger balance & atomic rollback (v{v})",
        description=(
            "Fix `DoubleEntryLedger.post` in `journal_tx.py`: enforce zero-sum entries, "
            "check `allow_negative` atomically, and leave balances untouched if validation fails."
        ),
        files={"acct_book.py": acct_src, "journal_tx.py": buggy},
        gold_files={"journal_tx.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="ledger_double_entry",
    )


def _train_spec_ring_buffer(v: int) -> _BuiltinTaskSpec:
    cap = [3, 4, 5, 6][v]
    store_src = (
        "from __future__ import annotations\n\n\n"
        "class FixedRing:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity <= 0:\n"
        "            raise ValueError('capacity must be > 0')\n"
        "        self.capacity = capacity\n"
        "        self._buf: list[float] = []\n"
        "        self._head = 0\n\n"
        "    def push(self, val: float) -> float | None:\n"
        "        if len(self._buf) < self.capacity:\n"
        "            self._buf.append(float(val))\n"
        "            return None\n"
        "        evicted = self._buf[self._head]\n"
        "        self._buf[self._head] = float(val)\n"
        "        self._head = (self._head + 1) % self.capacity\n"
        "        return evicted\n\n"
        "    def values(self) -> list[float]:\n"
        "        if len(self._buf) < self.capacity:\n"
        "            return list(self._buf)\n"
        "        return self._buf[self._head:] + self._buf[:self._head]\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from ring_store import FixedRing\n\n\n"
        "class SlidingWindowStats:\n"
        f"    def __init__(self, capacity: int = {cap}) -> None:\n"
        "        self.ring = FixedRing(capacity)\n"
        "        self._sum = 0.0\n\n"
        "    def add(self, x: float) -> None:\n"
        "        self.ring.push(x)\n"
        "        # BUG: forgets to subtract evicted element\n"
        "        self._sum += float(x)\n\n"
        "    def mean(self) -> float:\n"
        "        vals = self.ring.values()\n"
        "        return self._sum / len(vals) if vals else 0.0\n\n"
        "    def max_val(self) -> float | None:\n"
        "        vals = self.ring.values()\n"
        "        return max(vals) if vals else None\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from ring_store import FixedRing\n\n\n"
        "class SlidingWindowStats:\n"
        f"    def __init__(self, capacity: int = {cap}) -> None:\n"
        "        self.ring = FixedRing(capacity)\n"
        "        self._sum = 0.0\n\n"
        "    def add(self, x: float) -> None:\n"
        "        evicted = self.ring.push(x)\n"
        "        if evicted is not None:\n"
        "            self._sum -= evicted\n"
        "        self._sum += float(x)\n\n"
        "    def mean(self) -> float:\n"
        "        vals = self.ring.values()\n"
        "        return self._sum / len(vals) if vals else 0.0\n\n"
        "    def max_val(self) -> float | None:\n"
        "        vals = self.ring.values()\n"
        "        return max(vals) if vals else None\n"
    )
    pub = (
        "from window_stats import SlidingWindowStats\n\n"
        "def test_wraparound_mean():\n"
        f"    st = SlidingWindowStats(capacity={cap})\n"
        f"    for x in range(1, {cap + 4}):\n"
        "        st.add(float(x))\n"
        f"    expected = sum(range(4, {cap + 4})) / {cap}\n"
        "    assert abs(st.mean() - expected) < 1e-6\n"
    )
    hid = (
        "from window_stats import SlidingWindowStats\n\n"
        "def test_multiple_wraps_and_order():\n"
        f"    st = SlidingWindowStats(capacity={cap})\n"
        "    seq = [100.0, 200.0] + [float(i * 2) for i in range(1, 15)]\n"
        "    for x in seq:\n"
        "        st.add(x)\n"
        f"    tail = seq[-{cap}:]\n"
        "    assert st.ring.values() == tail\n"
        "    assert abs(st.mean() - (sum(tail) / len(tail))) < 1e-6\n"
        "    assert st.max_val() == max(tail)\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_ring_stats_v{v}",
        title=f"Fix sliding ring buffer eviction sum (v{v})",
        description=(
            "Fix `SlidingWindowStats.add` in `window_stats.py` so evicted values from `FixedRing` "
            "are subtracted from the running sum."
        ),
        files={"ring_store.py": store_src, "window_stats.py": buggy},
        gold_files={"window_stats.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="ring_buffer_stats",
    )


def _train_spec_url_router(v: int) -> _BuiltinTaskSpec:
    prefix = ["api", "v1", "v2", "svc"][v]
    qdec_src = (
        "from __future__ import annotations\n"
        "from urllib.parse import unquote_plus\n\n\n"
        "def parse_query(qs: str) -> dict[str, str]:\n"
        "    out: dict[str, str] = {}\n"
        "    for pair in qs.split('&'):\n"
        "        if not pair:\n"
        "            continue\n"
        "        if '=' in pair:\n"
        "            k, val = pair.split('=', 1)\n"
        "            out[unquote_plus(k)] = unquote_plus(val)\n"
        "        else:\n"
        "            out[unquote_plus(pair)] = ''\n"
        "    return out\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from query_decode import parse_query\n\n\n"
        "class MiniRouter:\n"
        "    def __init__(self) -> None:\n"
        "        self._routes: list[tuple[list[str], str]] = []\n\n"
        "    def add(self, pattern: str, handler: str) -> None:\n"
        "        parts = [p for p in pattern.strip('/').split('/') if p]\n"
        "        self._routes.append((parts, handler))\n\n"
        "    def match(self, url: str) -> tuple[str, dict[str, str], dict[str, str]] | None:\n"
        "        path, _, qs = url.partition('?')\n"
        "        segs = [p for p in path.strip('/').split('/') if p]\n"
        "        # BUG: picks first registered route instead of preferring static over param matches\n"
        "        for parts, handler in self._routes:\n"
        "            if len(parts) != len(segs):\n"
        "                continue\n"
        "            params: dict[str, str] = {}\n"
        "            ok = True\n"
        "            for pat, seg in zip(parts, segs):\n"
        "                if pat.startswith('{') and pat.endswith('}'):\n"
        "                    params[pat[1:-1]] = seg\n"
        "                elif pat != seg:\n"
        "                    ok = False\n"
        "                    break\n"
        "            if ok:\n"
        "                return handler, params, {}\n"
        "        return None\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from query_decode import parse_query\n\n\n"
        "class MiniRouter:\n"
        "    def __init__(self) -> None:\n"
        "        self._routes: list[tuple[list[str], str]] = []\n\n"
        "    def add(self, pattern: str, handler: str) -> None:\n"
        "        parts = [p for p in pattern.strip('/').split('/') if p]\n"
        "        self._routes.append((parts, handler))\n\n"
        "    def match(self, url: str) -> tuple[str, dict[str, str], dict[str, str]] | None:\n"
        "        path, _, qs = url.partition('?')\n"
        "        segs = [p for p in path.strip('/').split('/') if p]\n"
        "        query = parse_query(qs) if qs else {}\n"
        "        best: tuple[int, str, dict[str, str]] | None = None\n"
        "        for parts, handler in self._routes:\n"
        "            if len(parts) != len(segs):\n"
        "                continue\n"
        "            params: dict[str, str] = {}\n"
        "            static_hits = 0\n"
        "            ok = True\n"
        "            for pat, seg in zip(parts, segs):\n"
        "                if pat.startswith('{') and pat.endswith('}'):\n"
        "                    params[pat[1:-1]] = seg\n"
        "                elif pat == seg:\n"
        "                    static_hits += 1\n"
        "                else:\n"
        "                    ok = False\n"
        "                    break\n"
        "            if ok and (best is None or static_hits > best[0]):\n"
        "                best = (static_hits, handler, params)\n"
        "        if best is None:\n"
        "            return None\n"
        "        return best[1], best[2], query\n"
    )
    pub = (
        "from http_router import MiniRouter\n\n"
        "def test_static_beats_param():\n"
        "    r = MiniRouter()\n"
        f"    r.add('/{prefix}/users/{{uid}}', 'user_detail')\n"
        f"    r.add('/{prefix}/users/me', 'user_self')\n"
        f"    h, params, q = r.match('/{prefix}/users/me?tab=bio+info')\n"
        "    assert h == 'user_self'\n"
        "    assert params == {}\n"
        "    assert q == {'tab': 'bio info'}\n"
    )
    hid = (
        "from http_router import MiniRouter\n\n"
        "def test_param_and_percent_query():\n"
        "    r = MiniRouter()\n"
        f"    r.add('/{prefix}/{{res}}/{{id}}', 'generic')\n"
        f"    r.add('/{prefix}/items/{{id}}', 'item_show')\n"
        f"    h, p, q = r.match('/{prefix}/items/42?q=hello%20world&tag=a%2Bb')\n"
        "    assert h == 'item_show'\n"
        "    assert p == {'id': '42'}\n"
        "    assert q == {'q': 'hello world', 'tag': 'a+b'}\n"
        f"    assert r.match('/{prefix}/missing/1/2') is None\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_url_router_v{v}",
        title=f"Fix HTTP route specificity & query parsing (v{v})",
        description=(
            "Fix `MiniRouter.match` in `http_router.py`: prefer routes with more exact static segment matches "
            "over parameterized routes, and decode query parameters with `parse_query`."
        ),
        files={"query_decode.py": qdec_src, "http_router.py": buggy},
        gold_files={"http_router.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="url_query_router",
    )


def _train_spec_rle_codec(v: int) -> _BuiltinTaskSpec:
    mod = [251, 255, 199, 127][v]
    crc_src = (
        "from __future__ import annotations\n\n\n"
        f"def checksum(payload: str, mod: int = {mod}) -> int:\n"
        "    acc = 0\n"
        "    for i, ch in enumerate(payload, start=1):\n"
        "        acc = (acc + i * ord(ch)) % mod\n"
        "    return acc\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from frame_crc import checksum\n\n\n"
        "def encode_frame(text: str) -> str:\n"
        "    if not text:\n"
        "        return '0:'\n"
        "    parts: list[str] = []\n"
        "    i = 0\n"
        "    while i < len(text):\n"
        "        j = i + 1\n"
        "        while j < len(text) and text[j] == text[i]:\n"
        "            j += 1\n"
        "        parts.append(f'{j - i}{text[i]}')\n"
        "        i = j\n"
        "    body = ''.join(parts)\n"
        "    return f'{checksum(text)}:{body}'\n\n\n"
        "def decode_frame(frame: str) -> str:\n"
        "    chk_s, _, body = frame.partition(':')\n"
        "    out: list[str] = []\n"
        "    # BUG: reads only 1 digit per run length\n"
        "    i = 0\n"
        "    while i + 1 < len(body):\n"
        "        cnt = int(body[i])\n"
        "        out.append(body[i + 1] * cnt)\n"
        "        i += 2\n"
        "    res = ''.join(out)\n"
        "    if int(chk_s) != checksum(res):\n"
        "        raise ValueError('checksum mismatch')\n"
        "    return res\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from frame_crc import checksum\n\n\n"
        "def encode_frame(text: str) -> str:\n"
        "    if not text:\n"
        "        return '0:'\n"
        "    parts: list[str] = []\n"
        "    i = 0\n"
        "    while i < len(text):\n"
        "        j = i + 1\n"
        "        while j < len(text) and text[j] == text[i]:\n"
        "            j += 1\n"
        "        parts.append(f'{j - i}{text[i]}')\n"
        "        i = j\n"
        "    body = ''.join(parts)\n"
        "    return f'{checksum(text)}:{body}'\n\n\n"
        "def decode_frame(frame: str) -> str:\n"
        "    if ':' not in frame:\n"
        "        raise ValueError('missing checksum delimiter')\n"
        "    chk_s, _, body = frame.partition(':')\n"
        "    out: list[str] = []\n"
        "    i = 0\n"
        "    n = len(body)\n"
        "    while i < n:\n"
        "        start = i\n"
        "        while i < n and body[i].isdigit():\n"
        "            i += 1\n"
        "        if i == start or i >= n:\n"
        "            raise ValueError('malformed RLE body')\n"
        "        cnt = int(body[start:i])\n"
        "        out.append(body[i] * cnt)\n"
        "        i += 1\n"
        "    res = ''.join(out)\n"
        "    if int(chk_s) != checksum(res):\n"
        "        raise ValueError('checksum mismatch')\n"
        "    return res\n"
    )
    pub = (
        "from rle_codec import encode_frame, decode_frame\n\n"
        "def test_long_run_roundtrip():\n"
        "    s = 'a' * 12 + 'b' * 3 + 'c' * 15\n"
        "    assert decode_frame(encode_frame(s)) == s\n"
    )
    hid = (
        "from rle_codec import encode_frame, decode_frame\n\n"
        "def test_multi_digit_and_corrupt_checksum():\n"
        "    s = 'z' * 105 + 'x' + 'y' * 22\n"
        "    fr = encode_frame(s)\n"
        "    assert decode_frame(fr) == s\n"
        "    assert decode_frame(encode_frame('')) == ''\n"
        "    bad = '999:' + fr.split(':', 1)[1]\n"
        "    try:\n"
        "        decode_frame(bad)\n"
        "        assert False\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_rle_codec_v{v}",
        title=f"Fix multi-digit RLE frame decoder (v{v})",
        description=(
            "Fix `decode_frame` in `rle_codec.py` to parse arbitrary multi-digit run lengths, "
            "reject malformed frames, and validate the checksum."
        ),
        files={"frame_crc.py": crc_src, "rle_codec.py": buggy},
        gold_files={"rle_codec.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="rle_framing_codec",
    )


def _train_spec_rpn_eval(v: int) -> _BuiltinTaskSpec:
    bias = [0, 1, 2, 3][v]
    lex_src = (
        "from __future__ import annotations\n"
        "import re\n\n"
        "_TOK_RE = re.compile(r'\\d+(?:\\.\\d+)?|[+\\-*/^()]')\n\n\n"
        "def tokenize(expr: str) -> list[str]:\n"
        "    return _TOK_RE.findall(expr)\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from infix_lex import tokenize\n\n"
        "_PREC = {'+': 1, '-': 1, '*': 2, '/': 2, '^': 3}\n\n\n"
        "def eval_expr(expr: str) -> float:\n"
        "    toks = tokenize(expr)\n"
        "    out: list[str] = []\n"
        "    ops: list[str] = []\n"
        "    for t in toks:\n"
        "        if t[0].isdigit():\n"
        "            out.append(t)\n"
        "        elif t == '(':\n"
        "            ops.append(t)\n"
        "        elif t == ')':\n"
        "            while ops and ops[-1] != '(':\n"
        "                out.append(ops.pop())\n"
        "            ops.pop()\n"
        "        else:\n"
        "            # BUG: treats '^' as left-associative and ignores unary minus\n"
        "            while ops and ops[-1] in _PREC and _PREC[ops[-1]] >= _PREC[t]:\n"
        "                out.append(ops.pop())\n"
        "            ops.append(t)\n"
        "    while ops:\n"
        "        out.append(ops.pop())\n"
        "    st: list[float] = []\n"
        "    for t in out:\n"
        "        if t in _PREC:\n"
        "            b, a = st.pop(), st.pop()\n"
        "            if t == '+':\n"
        "                st.append(a + b)\n"
        "            elif t == '-':\n"
        "                st.append(a - b)\n"
        "            elif t == '*':\n"
        "                st.append(a * b)\n"
        "            elif t == '/':\n"
        "                st.append(a / b)\n"
        "            else:\n"
        "                st.append(a ** b)\n"
        "        else:\n"
        "            st.append(float(t))\n"
        "    return st[0]\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from infix_lex import tokenize\n\n"
        "_PREC = {'+': 1, '-': 1, '*': 2, '/': 2, '^': 3, 'u-': 4}\n"
        "_RIGHT = {'^', 'u-'}\n\n\n"
        "def eval_expr(expr: str) -> float:\n"
        "    toks = tokenize(expr)\n"
        "    out: list[str] = []\n"
        "    ops: list[str] = []\n"
        "    prev: str | None = None\n"
        "    for t in toks:\n"
        "        if t[0].isdigit():\n"
        "            out.append(t)\n"
        "        elif t == '(':\n"
        "            ops.append(t)\n"
        "        elif t == ')':\n"
        "            while ops and ops[-1] != '(':\n"
        "                out.append(ops.pop())\n"
        "            ops.pop()\n"
        "        else:\n"
        "            is_un = t == '-' and (prev is None or prev in ('(', '+', '-', '*', '/', '^', 'u-'))\n"
        "            op = 'u-' if is_un else t\n"
        "            while ops and ops[-1] in _PREC and (\n"
        "                _PREC[ops[-1]] > _PREC[op] or (_PREC[ops[-1]] == _PREC[op] and op not in _RIGHT)\n"
        "            ):\n"
        "                out.append(ops.pop())\n"
        "            ops.append(op)\n"
        "            t = op\n"
        "        prev = t\n"
        "    while ops:\n"
        "        out.append(ops.pop())\n"
        "    st: list[float] = []\n"
        "    for t in out:\n"
        "        if t == 'u-':\n"
        "            st.append(-st.pop())\n"
        "        elif t in _PREC:\n"
        "            b, a = st.pop(), st.pop()\n"
        "            if t == '+':\n"
        "                st.append(a + b)\n"
        "            elif t == '-':\n"
        "                st.append(a - b)\n"
        "            elif t == '*':\n"
        "                st.append(a * b)\n"
        "            elif t == '/':\n"
        "                st.append(a / b)\n"
        "            else:\n"
        "                st.append(a ** b)\n"
        "        else:\n"
        "            st.append(float(t))\n"
        "    return st[0]\n"
    )
    pub = (
        "from rpn_eval import eval_expr\n\n"
        "def test_right_assoc_power():\n"
        f"    assert abs(eval_expr('2 ^ 3 ^ 2 + {bias}') - (512.0 + {bias})) < 1e-6\n"
    )
    hid = (
        "from rpn_eval import eval_expr\n\n"
        "def test_unary_minus_and_parens():\n"
        f"    assert abs(eval_expr('-(3 + 2) * (-4) + {bias}') - (20.0 + {bias})) < 1e-6\n"
        "    assert abs(eval_expr('2 ^ 2 ^ 3 - 6') - 250.0) < 1e-6\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_rpn_eval_v{v}",
        title=f"Fix shunting-yard exponent associativity & unary minus (v{v})",
        description=(
            "Fix `eval_expr` in `rpn_eval.py`: make `^` right-associative (`2^3^2 == 512`) "
            "and support unary minus at expression start or after `(` / operators."
        ),
        files={"infix_lex.py": lex_src, "rpn_eval.py": buggy},
        gold_files={"rpn_eval.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="expr_rpn_evaluator",
    )


def _train_spec_bloom(v: int) -> _BuiltinTaskSpec:
    nbits = [64, 96, 128, 160][v]
    nhash = [3, 4, 3, 4][v]
    hash_src = (
        "from __future__ import annotations\n"
        "import hashlib\n\n\n"
        "def item_hashes(key: str, num_bits: int, num_hashes: int) -> list[int]:\n"
        "    out: list[int] = []\n"
        "    for i in range(num_hashes):\n"
        "        digest = hashlib.sha256(f'{i}:{key}'.encode('utf-8')).digest()\n"
        "        val = int.from_bytes(digest[:8], 'big')\n"
        "        out.append(val % num_bits)\n"
        "    return out\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from bit_hashes import item_hashes\n\n\n"
        "class BloomFilter:\n"
        f"    def __init__(self, num_bits: int = {nbits}, num_hashes: int = {nhash}) -> None:\n"
        "        self.num_bits = num_bits\n"
        "        self.num_hashes = num_hashes\n"
        "        self._bits = [False] * num_bits\n\n"
        "    def add(self, key: str) -> None:\n"
        "        for idx in item_hashes(key, self.num_bits, self.num_hashes):\n"
        "            # BUG: wrong index modulo (num_bits - 1)\n"
        "            self._bits[idx % (self.num_bits - 1)] = True\n\n"
        "    def might_contain(self, key: str) -> bool:\n"
        "        # BUG: checks any() instead of all()\n"
        "        return any(self._bits[idx] for idx in item_hashes(key, self.num_bits, self.num_hashes))\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from bit_hashes import item_hashes\n\n\n"
        "class BloomFilter:\n"
        f"    def __init__(self, num_bits: int = {nbits}, num_hashes: int = {nhash}) -> None:\n"
        "        self.num_bits = num_bits\n"
        "        self.num_hashes = num_hashes\n"
        "        self._bits = [False] * num_bits\n\n"
        "    def add(self, key: str) -> None:\n"
        "        for idx in item_hashes(key, self.num_bits, self.num_hashes):\n"
        "            self._bits[idx] = True\n\n"
        "    def might_contain(self, key: str) -> bool:\n"
        "        return all(self._bits[idx] for idx in item_hashes(key, self.num_bits, self.num_hashes))\n"
    )
    pub = (
        "from bloom_dedup import BloomFilter\n\n"
        "def test_membership_precision():\n"
        f"    bf = BloomFilter(num_bits={nbits * 4}, num_hashes={nhash})\n"
        "    for i in range(10):\n"
        "        w = f'known_{i}'\n"
        "        bf.add(w)\n"
        "        assert bf.might_contain(w) is True\n"
        "    fps = sum(bf.might_contain(f'unseen_{i}') for i in range(60))\n"
        "    assert fps <= 1\n"
    )
    hid = (
        "from bloom_dedup import BloomFilter\n\n"
        "def test_no_false_negatives_and_low_fp():\n"
        f"    bf = BloomFilter(num_bits={nbits * 8}, num_hashes={nhash})\n"
        "    inserted = [f'item_{i}' for i in range(25)]\n"
        "    for w in inserted:\n"
        "        bf.add(w)\n"
        "    assert all(bf.might_contain(w) for w in inserted)\n"
        "    fps = sum(bf.might_contain(f'ghost_{i}') for i in range(100))\n"
        "    assert fps <= 2\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_bloom_dedup_v{v}",
        title=f"Fix Bloom filter indexing & conjunction check (v{v})",
        description=(
            "Fix `BloomFilter` in `bloom_dedup.py`: set exact bit indices returned by `item_hashes` "
            "and require ALL hash bits to be set in `might_contain()`."
        ),
        files={"bit_hashes.py": hash_src, "bloom_dedup.py": buggy},
        gold_files={"bloom_dedup.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="bloom_dedup_stream",
    )


def _train_spec_lcs_patcher(v: int) -> _BuiltinTaskSpec:
    tag = ["alpha", "beta", "gamma", "delta"][v]
    lcs_src = (
        "from __future__ import annotations\n\n\n"
        "def build_lcs_dp(a: list[str], b: list[str]) -> list[list[int]]:\n"
        "    n, m = len(a), len(b)\n"
        "    dp = [[0] * (m + 1) for _ in range(n + 1)]\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        for j in range(m - 1, -1, -1):\n"
        "            if a[i] == b[j]:\n"
        "                dp[i][j] = 1 + dp[i + 1][j + 1]\n"
        "            else:\n"
        "                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])\n"
        "    return dp\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from lcs_table import build_lcs_dp\n\n\n"
        "def diff_lines(old: list[str], new: list[str]) -> list[tuple[str, str]]:\n"
        "    dp = build_lcs_dp(old, new)\n"
        "    ops: list[tuple[str, str]] = []\n"
        "    i = j = 0\n"
        "    while i < len(old) and j < len(new):\n"
        "        if old[i] == new[j]:\n"
        "            ops.append(('=', old[i]))\n"
        "            i += 1\n"
        "            j += 1\n"
        "        elif dp[i + 1][j] >= dp[i][j + 1]:\n"
        "            ops.append(('-', old[i]))\n"
        "            i += 1\n"
        "        else:\n"
        "            ops.append(('+', new[j]))\n"
        "            j += 1\n"
        "    # BUG: forgets trailing deletions/additions and reverses ops\n"
        "    ops.reverse()\n"
        "    return ops\n\n\n"
        "def apply_diff(old: list[str], ops: list[tuple[str, str]]) -> list[str]:\n"
        "    out: list[str] = []\n"
        "    idx = 0\n"
        "    for tag, line in ops:\n"
        "        if tag == '=':\n"
        "            if idx >= len(old) or old[idx] != line:\n"
        "                raise ValueError('context mismatch')\n"
        "            out.append(line)\n"
        "            idx += 1\n"
        "        elif tag == '-':\n"
        "            if idx >= len(old) or old[idx] != line:\n"
        "                raise ValueError('delete mismatch')\n"
        "            idx += 1\n"
        "        elif tag == '+':\n"
        "            out.append(line)\n"
        "    return out\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from lcs_table import build_lcs_dp\n\n\n"
        "def diff_lines(old: list[str], new: list[str]) -> list[tuple[str, str]]:\n"
        "    dp = build_lcs_dp(old, new)\n"
        "    ops: list[tuple[str, str]] = []\n"
        "    i = j = 0\n"
        "    while i < len(old) and j < len(new):\n"
        "        if old[i] == new[j]:\n"
        "            ops.append(('=', old[i]))\n"
        "            i += 1\n"
        "            j += 1\n"
        "        elif dp[i + 1][j] >= dp[i][j + 1]:\n"
        "            ops.append(('-', old[i]))\n"
        "            i += 1\n"
        "        else:\n"
        "            ops.append(('+', new[j]))\n"
        "            j += 1\n"
        "    while i < len(old):\n"
        "        ops.append(('-', old[i]))\n"
        "        i += 1\n"
        "    while j < len(new):\n"
        "        ops.append(('+', new[j]))\n"
        "        j += 1\n"
        "    return ops\n\n\n"
        "def apply_diff(old: list[str], ops: list[tuple[str, str]]) -> list[str]:\n"
        "    out: list[str] = []\n"
        "    idx = 0\n"
        "    for tag, line in ops:\n"
        "        if tag == '=':\n"
        "            if idx >= len(old) or old[idx] != line:\n"
        "                raise ValueError('context mismatch')\n"
        "            out.append(line)\n"
        "            idx += 1\n"
        "        elif tag == '-':\n"
        "            if idx >= len(old) or old[idx] != line:\n"
        "                raise ValueError('delete mismatch')\n"
        "            idx += 1\n"
        "        elif tag == '+':\n"
        "            out.append(line)\n"
        "    return out\n"
    )
    pub = (
        "from line_patcher import diff_lines, apply_diff\n\n"
        "def test_roundtrip():\n"
        f"    old = ['{tag}_1', 'shared', 'old_tail']\n"
        f"    new = ['{tag}_1', 'inserted', 'shared', 'new_tail']\n"
        "    ops = diff_lines(old, new)\n"
        "    assert apply_diff(old, ops) == new\n"
    )
    hid = (
        "from line_patcher import diff_lines, apply_diff\n\n"
        "def test_trailing_add_and_delete():\n"
        f"    old = ['a', '{tag}', 'b', 'c', 'd']\n"
        f"    new = ['a', '{tag}', 'x', 'y', 'z']\n"
        "    ops = diff_lines(old, new)\n"
        "    assert apply_diff(old, ops) == new\n"
        "    assert apply_diff([], diff_lines([], ['k1', 'k2'])) == ['k1', 'k2']\n"
        "    assert apply_diff(['k1', 'k2'], diff_lines(['k1', 'k2'], [])) == []\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_lcs_patcher_v{v}",
        title=f"Fix LCS diff ordering & trailing lines (v{v})",
        description=(
            "Fix `diff_lines` in `line_patcher.py`: keep operations in forward order and emit "
            "remaining trailing deletions/insertions after the main loop."
        ),
        files={"lcs_table.py": lcs_src, "line_patcher.py": buggy},
        gold_files={"line_patcher.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="diff_lcs_patcher",
    )


def _train_spec_md_table(v: int) -> _BuiltinTaskSpec:
    min_w = [3, 4, 5, 6][v]
    parse_src = (
        "from __future__ import annotations\n\n\n"
        "def split_md_row(line: str) -> list[str]:\n"
        "    s = line.strip()\n"
        "    if s.startswith('|'):\n"
        "        s = s[1:]\n"
        "    if s.endswith('|'):\n"
        "        s = s[:-1]\n"
        "    return [c.strip() for c in s.split('|')]\n\n\n"
        "def parse_alignment(sep_cell: str) -> str:\n"
        "    c = sep_cell.strip()\n"
        "    if c.startswith(':') and c.endswith(':'):\n"
        "        return 'center'\n"
        "    if c.endswith(':'):\n"
        "        return 'right'\n"
        "    return 'left'\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from md_parse import parse_alignment, split_md_row\n\n\n"
        f"def format_md_table(raw: str, min_width: int = {min_w}) -> str:\n"
        "    lines = [ln for ln in raw.strip().splitlines() if ln.strip()]\n"
        "    header = split_md_row(lines[0])\n"
        "    aligns = [parse_alignment(c) for c in split_md_row(lines[1])]\n"
        "    rows = [split_md_row(ln) for ln in lines[2:]]\n"
        "    ncols = len(header)\n"
        "    widths = [max(min_width, len(header[i])) for i in range(ncols)]\n"
        "    # BUG: crashes on short rows and ignores right/center alignment\n"
        "    for r in rows:\n"
        "        for i in range(ncols):\n"
        "            widths[i] = max(widths[i], len(r[i]))\n"
        "    def fmt(cells: list[str]) -> str:\n"
        "        return '| ' + ' | '.join(cells[i].ljust(widths[i]) for i in range(ncols)) + ' |'\n"
        "    sep = '| ' + ' | '.join('-' * widths[i] for i in range(ncols)) + ' |'\n"
        "    return '\\n'.join([fmt(header), sep] + [fmt(r) for r in rows])\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from md_parse import parse_alignment, split_md_row\n\n\n"
        "def _align_cell(text: str, width: int, align: str) -> str:\n"
        "    if align == 'right':\n"
        "        return text.rjust(width)\n"
        "    if align == 'center':\n"
        "        return text.center(width)\n"
        "    return text.ljust(width)\n\n\n"
        "def _sep_cell(width: int, align: str) -> str:\n"
        "    if align == 'right':\n"
        "        return '-' * (width - 1) + ':'\n"
        "    if align == 'center':\n"
        "        return ':' + '-' * max(1, width - 2) + ':'\n"
        "    return '-' * width\n\n\n"
        f"def format_md_table(raw: str, min_width: int = {min_w}) -> str:\n"
        "    lines = [ln for ln in raw.strip().splitlines() if ln.strip()]\n"
        "    header = split_md_row(lines[0])\n"
        "    ncols = len(header)\n"
        "    raw_aligns = [parse_alignment(c) for c in split_md_row(lines[1])]\n"
        "    aligns = (raw_aligns + ['left'] * ncols)[:ncols]\n"
        "    rows: list[list[str]] = []\n"
        "    for ln in lines[2:]:\n"
        "        r = split_md_row(ln)\n"
        "        rows.append((r + [''] * ncols)[:ncols])\n"
        "    widths = [max(min_width, len(header[i])) for i in range(ncols)]\n"
        "    for r in rows:\n"
        "        for i in range(ncols):\n"
        "            widths[i] = max(widths[i], len(r[i]))\n"
        "    def fmt(cells: list[str]) -> str:\n"
        "        return '| ' + ' | '.join(_align_cell(cells[i], widths[i], aligns[i]) for i in range(ncols)) + ' |'\n"
        "    sep = '| ' + ' | '.join(_sep_cell(widths[i], aligns[i]) for i in range(ncols)) + ' |'\n"
        "    return '\\n'.join([fmt(header), sep] + [fmt(r) for r in rows])\n"
    )
    pub = (
        "from md_render import format_md_table\n\n"
        "def test_right_alignment():\n"
        "    raw = '| k | v |\\n| --- | ---: |\\n| a | 7 |'\n"
        f"    out = format_md_table(raw, min_width={min_w}).splitlines()\n"
        "    assert out[1].endswith(': |')\n"
        "    assert out[2].endswith(' 7 |')\n"
    )
    hid = (
        "from md_render import format_md_table\n\n"
        "def test_short_row_and_center():\n"
        "    raw = '| name | mid | score |\\n| :--- | :---: | ---: |\\n| x | ok | 99 |\\n| y |'\n"
        f"    out = format_md_table(raw, min_width={min_w}).splitlines()\n"
        "    assert len(out) == 4\n"
        "    assert ':' in out[1].split('|')[2]\n"
        "    assert out[3].startswith('| y')\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_md_table_v{v}",
        title=f"Fix Markdown table alignment & short rows (v{v})",
        description=(
            "Fix `format_md_table` in `md_render.py`: pad short rows with empty cells, "
            "honor left/center/right alignment on cells, and preserve `:` alignment markers in the separator row."
        ),
        files={"md_parse.py": parse_src, "md_render.py": buggy},
        gold_files={"md_render.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="markdown_table_fmt",
    )


def _train_spec_circuit_breaker(v: int) -> _BuiltinTaskSpec:
    thresh = [2, 3, 2, 3][v]
    cool = [10.0, 15.0, 20.0, 30.0][v]
    states_src = (
        "from __future__ import annotations\n\n"
        "CLOSED = 'CLOSED'\n"
        "OPEN = 'OPEN'\n"
        "HALF_OPEN = 'HALF_OPEN'\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from cb_states import CLOSED, HALF_OPEN, OPEN\n\n\n"
        "class CircuitBreaker:\n"
        f"    def __init__(self, failure_threshold: int = {thresh}, cooldown_sec: float = {cool}) -> None:\n"
        "        self.failure_threshold = failure_threshold\n"
        "        self.cooldown_sec = float(cooldown_sec)\n"
        "        self.state = CLOSED\n"
        "        self.failures = 0\n"
        "        self.opened_at: float | None = None\n\n"
        "    def allow_request(self, now: float) -> bool:\n"
        "        if self.state == OPEN:\n"
        "            # BUG: never transitions OPEN -> HALF_OPEN after cooldown\n"
        "            return False\n"
        "        return True\n\n"
        "    def record_success(self) -> None:\n"
        "        # BUG: leaves state HALF_OPEN and does not reset failures\n"
        "        pass\n\n"
        "    def record_failure(self, now: float) -> None:\n"
        "        self.failures += 1\n"
        "        if self.failures >= self.failure_threshold:\n"
        "            self.state = OPEN\n"
        "            self.opened_at = float(now)\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from cb_states import CLOSED, HALF_OPEN, OPEN\n\n\n"
        "class CircuitBreaker:\n"
        f"    def __init__(self, failure_threshold: int = {thresh}, cooldown_sec: float = {cool}) -> None:\n"
        "        self.failure_threshold = failure_threshold\n"
        "        self.cooldown_sec = float(cooldown_sec)\n"
        "        self.state = CLOSED\n"
        "        self.failures = 0\n"
        "        self.opened_at: float | None = None\n\n"
        "    def allow_request(self, now: float) -> bool:\n"
        "        if self.state == OPEN:\n"
        "            if self.opened_at is not None and (float(now) - self.opened_at) >= self.cooldown_sec:\n"
        "                self.state = HALF_OPEN\n"
        "                return True\n"
        "            return False\n"
        "        return True\n\n"
        "    def record_success(self) -> None:\n"
        "        self.failures = 0\n"
        "        if self.state == HALF_OPEN:\n"
        "            self.state = CLOSED\n"
        "            self.opened_at = None\n\n"
        "    def record_failure(self, now: float) -> None:\n"
        "        if self.state == HALF_OPEN:\n"
        "            self.state = OPEN\n"
        "            self.opened_at = float(now)\n"
        "            self.failures = self.failure_threshold\n"
        "            return\n"
        "        self.failures += 1\n"
        "        if self.failures >= self.failure_threshold:\n"
        "            self.state = OPEN\n"
        "            self.opened_at = float(now)\n"
    )
    pub = (
        "from cb_states import CLOSED, HALF_OPEN, OPEN\n"
        "from cb_fsm import CircuitBreaker\n\n"
        "def test_cooldown_and_recovery():\n"
        f"    cb = CircuitBreaker(failure_threshold={thresh}, cooldown_sec={cool})\n"
        f"    for t in range({thresh}):\n"
        "        cb.record_failure(float(t))\n"
        "    assert cb.state == OPEN\n"
        f"    assert cb.allow_request({thresh - 1} + {cool} / 2) is False\n"
        f"    assert cb.allow_request({thresh - 1} + {cool}) is True\n"
        "    assert cb.state == HALF_OPEN\n"
        "    cb.record_success()\n"
        "    assert cb.state == CLOSED\n"
    )
    hid = (
        "from cb_states import CLOSED, HALF_OPEN, OPEN\n"
        "from cb_fsm import CircuitBreaker\n\n"
        "def test_half_open_failure_reopens():\n"
        f"    cb = CircuitBreaker(failure_threshold={thresh}, cooldown_sec={cool})\n"
        f"    for _ in range({thresh}):\n"
        "        cb.record_failure(0.0)\n"
        f"    assert cb.allow_request({cool}) is True\n"
        "    assert cb.state == HALF_OPEN\n"
        f"    cb.record_failure({cool + 1.0})\n"
        "    assert cb.state == OPEN\n"
        f"    assert cb.allow_request({cool + 2.0}) is False\n"
        f"    assert cb.allow_request({2 * cool + 1.0}) is True\n"
        "    cb.record_success()\n"
        "    assert cb.state == CLOSED and cb.failures == 0\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_circuit_breaker_v{v}",
        title=f"Fix circuit breaker OPEN->HALF_OPEN->CLOSED FSM (v{v})",
        description=(
            "Fix `CircuitBreaker` in `cb_fsm.py`: transition `OPEN` -> `HALF_OPEN` once `cooldown_sec` "
            "elapses, reset to `CLOSED` on success, and immediately re-open on failure in `HALF_OPEN`."
        ),
        files={"cb_states.py": states_src, "cb_fsm.py": buggy},
        gold_files={"cb_fsm.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="circuit_breaker_fsm",
    )


def _train_spec_sparse_csr(v: int) -> _BuiltinTaskSpec:
    scale = [1.0, 2.0, 0.5, 3.0][v]
    store_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\n"
        "class CSRMatrix:\n"
        "    nrows: int\n"
        "    ncols: int\n"
        "    indptr: list[int]\n"
        "    indices: list[int]\n"
        "    data: list[float]\n"
    )
    buggy = (
        "from __future__ import annotations\n"
        "from csr_store import CSRMatrix\n\n\n"
        "def from_coo(nrows: int, ncols: int, entries: list[tuple[int, int, float]]) -> CSRMatrix:\n"
        "    by_row: list[dict[int, float]] = [{} for _ in range(nrows)]\n"
        "    for r, c, v in entries:\n"
        "        # BUG: overwrites duplicate (r, c) instead of summing\n"
        "        by_row[r][c] = float(v)\n"
        "    indptr = [0]\n"
        "    indices: list[int] = []\n"
        "    data: list[float] = []\n"
        "    for row in by_row:\n"
        "        for c in sorted(row):\n"
        "            if row[c] != 0.0:\n"
        "                indices.append(c)\n"
        "                data.append(row[c])\n"
        "        indptr.append(len(indices))\n"
        "    return CSRMatrix(nrows, ncols, indptr, indices, data)\n\n\n"
        "def matvec(mat: CSRMatrix, vec: list[float]) -> list[float]:\n"
        "    out: list[float] = []\n"
        "    # BUG: skips empty rows instead of appending 0.0\n"
        "    for r in range(mat.nrows):\n"
        "        lo, hi = mat.indptr[r], mat.indptr[r + 1]\n"
        "        if lo == hi:\n"
        "            continue\n"
        "        out.append(sum(mat.data[k] * vec[mat.indices[k]] for k in range(lo, hi)))\n"
        "    return out\n"
    )
    gold = (
        "from __future__ import annotations\n"
        "from csr_store import CSRMatrix\n\n\n"
        "def from_coo(nrows: int, ncols: int, entries: list[tuple[int, int, float]]) -> CSRMatrix:\n"
        "    by_row: list[dict[int, float]] = [{} for _ in range(nrows)]\n"
        "    for r, c, v in entries:\n"
        "        by_row[r][c] = by_row[r].get(c, 0.0) + float(v)\n"
        "    indptr = [0]\n"
        "    indices: list[int] = []\n"
        "    data: list[float] = []\n"
        "    for row in by_row:\n"
        "        for c in sorted(row):\n"
        "            if row[c] != 0.0:\n"
        "                indices.append(c)\n"
        "                data.append(row[c])\n"
        "        indptr.append(len(indices))\n"
        "    return CSRMatrix(nrows, ncols, indptr, indices, data)\n\n\n"
        "def matvec(mat: CSRMatrix, vec: list[float]) -> list[float]:\n"
        "    if len(vec) != mat.ncols:\n"
        "        raise ValueError('dimension mismatch')\n"
        "    out: list[float] = []\n"
        "    for r in range(mat.nrows):\n"
        "        lo, hi = mat.indptr[r], mat.indptr[r + 1]\n"
        "        out.append(sum(mat.data[k] * vec[mat.indices[k]] for k in range(lo, hi)))\n"
        "    return out\n"
    )
    pub = (
        "from csr_ops import from_coo, matvec\n\n"
        "def test_duplicate_summation():\n"
        f"    s = {scale}\n"
        "    m = from_coo(2, 2, [(0, 0, s), (0, 0, 2 * s), (1, 1, s)])\n"
        "    assert matvec(m, [1.0, 2.0]) == [3 * s, 2 * s]\n"
    )
    hid = (
        "from csr_ops import from_coo, matvec\n\n"
        "def test_empty_rows_and_cancellation():\n"
        f"    s = {scale}\n"
        "    m = from_coo(4, 3, [(0, 2, s), (2, 1, s), (2, 1, -s), (0, 2, s)])\n"
        "    res = matvec(m, [1.0, 5.0, 3.0])\n"
        "    assert len(res) == 4\n"
        "    assert res == [6 * s, 0.0, 0.0, 0.0]\n"
    )
    return _BuiltinTaskSpec(
        task_id=f"train_sparse_csr_v{v}",
        title=f"Fix CSR duplicate accumulation & empty rows (v{v})",
        description=(
            "Fix `from_coo` and `matvec` in `csr_ops.py`: accumulate duplicate `(row, col)` values "
            "instead of overwriting, and emit `0.0` for empty rows in `matvec`."
        ),
        files={"csr_store.py": store_src, "csr_ops.py": buggy},
        gold_files={"csr_ops.py": gold},
        public_tests=pub,
        hidden_tests=hid,
        split="train",
        template="matrix_sparse_csr",
    )


_TRAIN_BUILDERS = (
    _train_spec_lru_ttl,
    _train_spec_interval_merger,
    _train_spec_semver,
    _train_spec_token_bucket,
    _train_spec_dag_topo,
    _train_spec_cron,
    _train_spec_csv_parser,
    _train_spec_trie,
    _train_spec_ledger,
    _train_spec_ring_buffer,
    _train_spec_url_router,
    _train_spec_rle_codec,
    _train_spec_rpn_eval,
    _train_spec_bloom,
    _train_spec_lcs_patcher,
    _train_spec_md_table,
    _train_spec_circuit_breaker,
    _train_spec_sparse_csr,
)


def _eval_specs() -> list[_BuiltinTaskSpec]:
    specs: list[_BuiltinTaskSpec] = []

    # ---- oh_my_pi eval 1: Bencode codec
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_omp_01_bencode_codec",
            title="Fix Bencode dictionary key ordering & integer validation",
            description=(
                "Fix `bencode_io.py`: sort dictionary keys lexicographically during `bencode()`, "
                "support zero and negative integers while rejecting `-0` and leading zeros like `i03e`."
            ),
            files={
                "bencode_types.py": (
                    "from __future__ import annotations\n\n\n"
                    "class BencodeError(ValueError):\n"
                    "    pass\n"
                ),
                "bencode_io.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any\n"
                    "from bencode_types import BencodeError\n\n\n"
                    "def bencode(obj: Any) -> str:\n"
                    "    if isinstance(obj, bool):\n"
                    "        raise BencodeError('bool unsupported')\n"
                    "    if isinstance(obj, int):\n"
                    "        return f'i{obj}e'\n"
                    "    if isinstance(obj, str):\n"
                    "        return f'{len(obj)}:{obj}'\n"
                    "    if isinstance(obj, list):\n"
                    "        return 'l' + ''.join(bencode(x) for x in obj) + 'e'\n"
                    "    if isinstance(obj, dict):\n"
                    "        # BUG: does not sort dictionary keys\n"
                    "        return 'd' + ''.join(bencode(str(k)) + bencode(v) for k, v in obj.items()) + 'e'\n"
                    "    raise BencodeError(f'unsupported type {type(obj)}')\n\n\n"
                    "def bdecode(data: str) -> Any:\n"
                    "    val, pos = _dec(data, 0)\n"
                    "    if pos != len(data):\n"
                    "        raise BencodeError('trailing bytes')\n"
                    "    return val\n\n\n"
                    "def _dec(s: str, i: int) -> tuple[Any, int]:\n"
                    "    if i >= len(s):\n"
                    "        raise BencodeError('unexpected EOF')\n"
                    "    ch = s[i]\n"
                    "    if ch == 'i':\n"
                    "        end = s.index('e', i + 1)\n"
                    "        raw = s[i + 1 : end]\n"
                    "        # BUG: rejects negative ints and allows leading zeros / -0\n"
                    "        if raw.startswith('-'):\n"
                    "            raise BencodeError('negative unsupported')\n"
                    "        return int(raw), end + 1\n"
                    "    if ch == 'l':\n"
                    "        i += 1\n"
                    "        arr = []\n"
                    "        while s[i] != 'e':\n"
                    "            v, i = _dec(s, i)\n"
                    "            arr.append(v)\n"
                    "        return arr, i + 1\n"
                    "    if ch == 'd':\n"
                    "        i += 1\n"
                    "        d = {}\n"
                    "        while s[i] != 'e':\n"
                    "            k, i = _dec(s, i)\n"
                    "            v, i = _dec(s, i)\n"
                    "            d[k] = v\n"
                    "        return d, i + 1\n"
                    "    colon = s.index(':', i)\n"
                    "    ln = int(s[i:colon])\n"
                    "    start = colon + 1\n"
                    "    return s[start : start + ln], start + ln\n"
                ),
            },
            gold_files={
                "bencode_io.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any\n"
                    "from bencode_types import BencodeError\n\n\n"
                    "def bencode(obj: Any) -> str:\n"
                    "    if isinstance(obj, bool):\n"
                    "        raise BencodeError('bool unsupported')\n"
                    "    if isinstance(obj, int):\n"
                    "        return f'i{obj}e'\n"
                    "    if isinstance(obj, str):\n"
                    "        return f'{len(obj)}:{obj}'\n"
                    "    if isinstance(obj, list):\n"
                    "        return 'l' + ''.join(bencode(x) for x in obj) + 'e'\n"
                    "    if isinstance(obj, dict):\n"
                    "        items = sorted(((str(k), v) for k, v in obj.items()), key=lambda kv: kv[0])\n"
                    "        return 'd' + ''.join(bencode(k) + bencode(v) for k, v in items) + 'e'\n"
                    "    raise BencodeError(f'unsupported type {type(obj)}')\n\n\n"
                    "def bdecode(data: str) -> Any:\n"
                    "    val, pos = _dec(data, 0)\n"
                    "    if pos != len(data):\n"
                    "        raise BencodeError('trailing bytes')\n"
                    "    return val\n\n\n"
                    "def _dec(s: str, i: int) -> tuple[Any, int]:\n"
                    "    if i >= len(s):\n"
                    "        raise BencodeError('unexpected EOF')\n"
                    "    ch = s[i]\n"
                    "    if ch == 'i':\n"
                    "        end = s.find('e', i + 1)\n"
                    "        if end < 0:\n"
                    "            raise BencodeError('unterminated int')\n"
                    "        raw = s[i + 1 : end]\n"
                    "        if not raw or raw == '-0':\n"
                    "            raise BencodeError(f'invalid int {raw!r}')\n"
                    "        if (raw.startswith('0') and len(raw) > 1) or raw.startswith('-0'):\n"
                    "            raise BencodeError(f'leading zero in int {raw!r}')\n"
                    "        return int(raw), end + 1\n"
                    "    if ch == 'l':\n"
                    "        i += 1\n"
                    "        arr = []\n"
                    "        while i < len(s) and s[i] != 'e':\n"
                    "            v, i = _dec(s, i)\n"
                    "            arr.append(v)\n"
                    "        if i >= len(s):\n"
                    "            raise BencodeError('unterminated list')\n"
                    "        return arr, i + 1\n"
                    "    if ch == 'd':\n"
                    "        i += 1\n"
                    "        d = {}\n"
                    "        while i < len(s) and s[i] != 'e':\n"
                    "            k, i = _dec(s, i)\n"
                    "            v, i = _dec(s, i)\n"
                    "            d[k] = v\n"
                    "        if i >= len(s):\n"
                    "            raise BencodeError('unterminated dict')\n"
                    "        return d, i + 1\n"
                    "    colon = s.find(':', i)\n"
                    "    if colon < 0:\n"
                    "        raise BencodeError('expected string length')\n"
                    "    ln = int(s[i:colon])\n"
                    "    start = colon + 1\n"
                    "    if start + ln > len(s):\n"
                    "        raise BencodeError('truncated string')\n"
                    "    return s[start : start + ln], start + ln\n"
                ),
            },
            public_tests=(
                "from bencode_io import bencode, bdecode\n\n"
                "def test_sorted_keys_and_negative():\n"
                "    assert bencode({'z': 1, 'a': -5}) == 'd1:ai-5e1:zi1ee'\n"
                "    assert bdecode('i-42e') == -42\n"
            ),
            hidden_tests=(
                "from bencode_types import BencodeError\n"
                "from bencode_io import bencode, bdecode\n\n"
                "def test_bencode_spec_edge_cases():\n"
                "    obj = {'b': [0, -7, 'hi'], 'a': {'y': 2, 'x': 1}}\n"
                "    enc = bencode(obj)\n"
                "    assert enc == 'd1:ad1:xi1e1:yi2ee1:bli0ei-7e2:hiee'\n"
                "    assert bdecode(enc) == obj\n"
                "    for bad in ('i-0e', 'i03e', 'i-05e'):\n"
                "        try:\n"
                "            bdecode(bad)\n"
                "            assert False, f'should reject {bad}'\n"
                "        except BencodeError:\n"
                "            pass\n"
            ),
            split="eval",
            default_mode="oh_my_pi",
            template="bencode_codec",
        )
    )

    # ---- oh_my_pi eval 2: Huffman tree
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_omp_02_huffman_tree",
            title="Fix single-symbol & tie-breaking Huffman coder",
            description=(
                "Fix `huffman_coder.py`: handle single-unique-symbol inputs by assigning code `'0'` "
                "instead of `''`, and break heap ties deterministically by smallest symbol."
            ),
            files={
                "freq_table.py": (
                    "from __future__ import annotations\n"
                    "from collections import Counter\n\n\n"
                    "def char_frequencies(text: str) -> dict[str, int]:\n"
                    "    return dict(sorted(Counter(text).items()))\n"
                ),
                "huffman_coder.py": (
                    "from __future__ import annotations\n"
                    "import heapq\n"
                    "from freq_table import char_frequencies\n\n\n"
                    "def build_codes(text: str) -> dict[str, str]:\n"
                    "    freqs = char_frequencies(text)\n"
                    "    if not freqs:\n"
                    "        return {}\n"
                    "    # BUG: single symbol gets empty code '' and tuple tiebreak crashes on dicts\n"
                    "    heap: list[tuple[int, str, object]] = [(f, ch, ch) for ch, f in freqs.items()]\n"
                    "    heapq.heapify(heap)\n"
                    "    while len(heap) > 1:\n"
                    "        f1, k1, n1 = heapq.heappop(heap)\n"
                    "        f2, k2, n2 = heapq.heappop(heap)\n"
                    "        heapq.heappush(heap, (f1 + f2, min(k1, k2), (n1, n2)))\n"
                    "    codes: dict[str, str] = {}\n"
                    "    def walk(node: object, prefix: str) -> None:\n"
                    "        if isinstance(node, str):\n"
                    "            codes[node] = prefix\n"
                    "            return\n"
                    "        left, right = node  # type: ignore[misc]\n"
                    "        walk(left, prefix + '0')\n"
                    "        walk(right, prefix + '1')\n"
                    "    walk(heap[0][2], '')\n"
                    "    return codes\n\n\n"
                    "def encode_huffman(text: str) -> tuple[str, dict[str, str]]:\n"
                    "    codes = build_codes(text)\n"
                    "    return ''.join(codes[c] for c in text), codes\n\n\n"
                    "def decode_huffman(bits: str, codes: dict[str, str]) -> str:\n"
                    "    if not bits:\n"
                    "        return ''\n"
                    "    inv = {v: k for k, v in codes.items()}\n"
                    "    out: list[str] = []\n"
                    "    buf = ''\n"
                    "    for b in bits:\n"
                    "        buf += b\n"
                    "        if buf in inv:\n"
                    "            out.append(inv[buf])\n"
                    "            buf = ''\n"
                    "    if buf:\n"
                    "        raise ValueError('invalid bitstring')\n"
                    "    return ''.join(out)\n"
                ),
            },
            gold_files={
                "huffman_coder.py": (
                    "from __future__ import annotations\n"
                    "import heapq\n"
                    "from freq_table import char_frequencies\n\n\n"
                    "def build_codes(text: str) -> dict[str, str]:\n"
                    "    freqs = char_frequencies(text)\n"
                    "    if not freqs:\n"
                    "        return {}\n"
                    "    if len(freqs) == 1:\n"
                    "        only = next(iter(freqs))\n"
                    "        return {only: '0'}\n"
                    "    heap: list[tuple[int, str, object]] = [(f, ch, ch) for ch, f in freqs.items()]\n"
                    "    heapq.heapify(heap)\n"
                    "    while len(heap) > 1:\n"
                    "        f1, k1, n1 = heapq.heappop(heap)\n"
                    "        f2, k2, n2 = heapq.heappop(heap)\n"
                    "        heapq.heappush(heap, (f1 + f2, min(k1, k2), (n1, n2)))\n"
                    "    codes: dict[str, str] = {}\n"
                    "    def walk(node: object, prefix: str) -> None:\n"
                    "        if isinstance(node, str):\n"
                    "            codes[node] = prefix\n"
                    "            return\n"
                    "        left, right = node  # type: ignore[misc]\n"
                    "        walk(left, prefix + '0')\n"
                    "        walk(right, prefix + '1')\n"
                    "    walk(heap[0][2], '')\n"
                    "    return codes\n\n\n"
                    "def encode_huffman(text: str) -> tuple[str, dict[str, str]]:\n"
                    "    codes = build_codes(text)\n"
                    "    return ''.join(codes[c] for c in text), codes\n\n\n"
                    "def decode_huffman(bits: str, codes: dict[str, str]) -> str:\n"
                    "    if not bits:\n"
                    "        return ''\n"
                    "    inv = {v: k for k, v in codes.items()}\n"
                    "    out: list[str] = []\n"
                    "    buf = ''\n"
                    "    for b in bits:\n"
                    "        buf += b\n"
                    "        if buf in inv:\n"
                    "            out.append(inv[buf])\n"
                    "            buf = ''\n"
                    "    if buf:\n"
                    "        raise ValueError('invalid bitstring')\n"
                    "    return ''.join(out)\n"
                ),
            },
            public_tests=(
                "from huffman_coder import encode_huffman, decode_huffman\n\n"
                "def test_single_symbol():\n"
                "    bits, codes = encode_huffman('aaaaa')\n"
                "    assert codes == {'a': '0'}\n"
                "    assert bits == '00000'\n"
                "    assert decode_huffman(bits, codes) == 'aaaaa'\n"
            ),
            hidden_tests=(
                "from huffman_coder import encode_huffman, decode_huffman\n\n"
                "def test_prefix_free_and_roundtrip():\n"
                "    for sample in ('z', 'zzzzzz', 'abracadabra', 'mississippi river'):\n"
                "        bits, codes = encode_huffman(sample)\n"
                "        assert all(len(c) >= 1 for c in codes.values())\n"
                "        vals = list(codes.values())\n"
                "        for i, a in enumerate(vals):\n"
                "            for j, b in enumerate(vals):\n"
                "                if i != j:\n"
                "                    assert not a.startswith(b)\n"
                "        assert decode_huffman(bits, codes) == sample\n"
            ),
            split="eval",
            default_mode="oh_my_pi",
            template="huffman_tree",
        )
    )

    # ---- oh_my_pi eval 3: Glob matcher
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_omp_03_glob_matcher",
            title="Fix recursive path glob matcher (* vs **)",
            description=(
                "Fix `glob_match.py`: `*` must NOT match `/` path separators, while `**` matches "
                "zero or more directory segments (`src/**/test.py` matches `src/test.py` and `src/a/b/test.py`)."
            ),
            files={
                "glob_ast.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n\n"
                    "def compile_segment(seg: str) -> re.Pattern[str]:\n"
                    "    out = ['^']\n"
                    "    i = 0\n"
                    "    while i < len(seg):\n"
                    "        ch = seg[i]\n"
                    "        if ch == '*':\n"
                    "            out.append('[^/]*')\n"
                    "        elif ch == '?':\n"
                    "            out.append('[^/]')\n"
                    "        elif ch == '[':\n"
                    "            end = seg.find(']', i + 1)\n"
                    "            if end > i:\n"
                    "                out.append(seg[i : end + 1])\n"
                    "                i = end\n"
                    "            else:\n"
                    "                out.append(re.escape(ch))\n"
                    "        else:\n"
                    "            out.append(re.escape(ch))\n"
                    "        i += 1\n"
                    "    out.append('$')\n"
                    "    return re.compile(''.join(out))\n"
                ),
                "glob_match.py": (
                    "from __future__ import annotations\n"
                    "import fnmatch\n"
                    "from glob_ast import compile_segment\n\n\n"
                    "def glob_match(pattern: str, path: str) -> bool:\n"
                    "    # BUG: fnmatch lets '*' cross '/' and fails zero-dir '**'\n"
                    "    return fnmatch.fnmatchcase(path, pattern)\n"
                ),
            },
            gold_files={
                "glob_match.py": (
                    "from __future__ import annotations\n"
                    "from functools import lru_cache\n"
                    "from glob_ast import compile_segment\n\n\n"
                    "def glob_match(pattern: str, path: str) -> bool:\n"
                    "    p_segs = [s for s in pattern.strip('/').split('/') if s]\n"
                    "    t_segs = [s for s in path.strip('/').split('/') if s]\n"
                    "    compiled = [None if s == '**' else compile_segment(s) for s in p_segs]\n\n"
                    "    @lru_cache(maxsize=None)\n"
                    "    def dp(i: int, j: int) -> bool:\n"
                    "        if i == len(p_segs):\n"
                    "            return j == len(t_segs)\n"
                    "        if p_segs[i] == '**':\n"
                    "            return dp(i + 1, j) or (j < len(t_segs) and dp(i, j + 1))\n"
                    "        if j == len(t_segs):\n"
                    "            return False\n"
                    "        pat = compiled[i]\n"
                    "        return pat is not None and pat.match(t_segs[j]) is not None and dp(i + 1, j + 1)\n\n"
                    "    return dp(0, 0)\n"
                ),
            },
            public_tests=(
                "from glob_match import glob_match\n\n"
                "def test_star_does_not_cross_slash():\n"
                "    assert glob_match('src/*.py', 'src/app.py') is True\n"
                "    assert glob_match('src/*.py', 'src/sub/app.py') is False\n"
                "    assert glob_match('src/**/*.py', 'src/app.py') is True\n"
            ),
            hidden_tests=(
                "from glob_match import glob_match\n\n"
                "def test_double_star_and_char_class():\n"
                "    assert glob_match('a/**/b/*.py', 'a/b/x.py') is True\n"
                "    assert glob_match('a/**/b/*.py', 'a/c/d/b/x.py') is True\n"
                "    assert glob_match('a/**/b/*.py', 'a/c/d/b/sub/x.py') is False\n"
                "    assert glob_match('logs/app_[0-9].txt', 'logs/app_4.txt') is True\n"
                "    assert glob_match('logs/app_[0-9].txt', 'logs/app_x.txt') is False\n"
            ),
            split="eval",
            default_mode="oh_my_pi",
            template="glob_matcher",
        )
    )

    # ---- oh_my_pi eval 4: INI interpolator
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_omp_04_ini_interpolator",
            title="Fix INI interpolation cycle detection & comments",
            description=(
                "Fix `ini_config.py`: strip unquoted `#` inline comments, resolve `${section:key}` "
                "and `${key}` references recursively, and raise `InterpolationCycleError` on circular references."
            ),
            files={
                "ini_lexer.py": (
                    "from __future__ import annotations\n\n\n"
                    "class InterpolationCycleError(ValueError):\n"
                    "    pass\n\n\n"
                    "def strip_inline_comment(val: str) -> str:\n"
                    "    in_q = False\n"
                    "    for i, ch in enumerate(val):\n"
                    "        if ch == '\"':\n"
                    "            in_q = not in_q\n"
                    "        elif ch == '#' and not in_q:\n"
                    "            return val[:i].strip()\n"
                    "    return val.strip()\n"
                ),
                "ini_config.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from ini_lexer import InterpolationCycleError, strip_inline_comment\n\n"
                    "_REF_RE = re.compile(r'\\$\\{([^}]+)\\}')\n\n\n"
                    "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                    "    raw: dict[str, dict[str, str]] = {}\n"
                    "    sec = 'DEFAULT'\n"
                    "    raw[sec] = {}\n"
                    "    for ln in text.splitlines():\n"
                    "        s = ln.strip()\n"
                    "        if not s or s.startswith('#'):\n"
                    "            continue\n"
                    "        if s.startswith('[') and s.endswith(']'):\n"
                    "            sec = s[1:-1].strip()\n"
                    "            raw.setdefault(sec, {})\n"
                    "        elif '=' in s:\n"
                    "            k, v = s.split('=', 1)\n"
                    "            # BUG: does not strip inline comments\n"
                    "            raw[sec][k.strip()] = v.strip()\n\n"
                    "    def resolve(section: str, key: str) -> str:\n"
                    "        val = raw[section][key]\n"
                    "        # BUG: infinite recursion on cycles\n"
                    "        def repl(m: re.Match[str]) -> str:\n"
                    "            ref = m.group(1)\n"
                    "            if ':' in ref:\n"
                    "                rsec, rkey = ref.split(':', 1)\n"
                    "                return resolve(rsec.strip(), rkey.strip())\n"
                    "            return resolve(section, ref.strip())\n"
                    "        return _REF_RE.sub(repl, val)\n\n"
                    "    return {s: {k: resolve(s, k) for k in d} for s, d in raw.items()}\n"
                ),
            },
            gold_files={
                "ini_config.py": (
                    "from __future__ import annotations\n"
                    "import re\n"
                    "from ini_lexer import InterpolationCycleError, strip_inline_comment\n\n"
                    "_REF_RE = re.compile(r'\\$\\{([^}]+)\\}')\n\n\n"
                    "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                    "    raw: dict[str, dict[str, str]] = {'DEFAULT': {}}\n"
                    "    sec = 'DEFAULT'\n"
                    "    for ln in text.splitlines():\n"
                    "        s = ln.strip()\n"
                    "        if not s or s.startswith('#'):\n"
                    "            continue\n"
                    "        if s.startswith('[') and s.endswith(']'):\n"
                    "            sec = s[1:-1].strip()\n"
                    "            raw.setdefault(sec, {})\n"
                    "        elif '=' in s:\n"
                    "            k, v = s.split('=', 1)\n"
                    "            cleaned = strip_inline_comment(v)\n"
                    "            if len(cleaned) >= 2 and cleaned[0] == '\"' and cleaned[-1] == '\"':\n"
                    "                cleaned = cleaned[1:-1]\n"
                    "            raw[sec][k.strip()] = cleaned\n\n"
                    "    memo: dict[tuple[str, str], str] = {}\n\n"
                    "    def resolve(section: str, key: str, stack: frozenset[tuple[str, str]]) -> str:\n"
                    "        node = (section, key)\n"
                    "        if node in memo:\n"
                    "            return memo[node]\n"
                    "        if node in stack:\n"
                    "            raise InterpolationCycleError(f'cycle at {section}:{key}')\n"
                    "        val = raw[section][key]\n"
                    "        nxt_stack = stack | {node}\n"
                    "        def repl(m: re.Match[str]) -> str:\n"
                    "            ref = m.group(1)\n"
                    "            if ':' in ref:\n"
                    "                rsec, rkey = ref.split(':', 1)\n"
                    "                return resolve(rsec.strip(), rkey.strip(), nxt_stack)\n"
                    "            return resolve(section, ref.strip(), nxt_stack)\n"
                    "        out = _REF_RE.sub(repl, val)\n"
                    "        memo[node] = out\n"
                    "        return out\n\n"
                    "    return {s: {k: resolve(s, k, frozenset()) for k in d} for s, d in raw.items()}\n"
                ),
            },
            public_tests=(
                "from ini_lexer import InterpolationCycleError\n"
                "from ini_config import parse_ini\n\n"
                "def test_comments_and_refs():\n"
                "    cfg = parse_ini('[base]\\nhost = api.local # prod\\n[svc]\\nurl = https://${base:host}/v1\\n')\n"
                "    assert cfg['svc']['url'] == 'https://api.local/v1'\n"
            ),
            hidden_tests=(
                "from ini_lexer import InterpolationCycleError\n"
                "from ini_config import parse_ini\n\n"
                "def test_cycle_and_quoted_hash():\n"
                "    cfg = parse_ini('[ui]\\ncolor = \"#ff00aa\" # accent\\n')\n"
                "    assert cfg['ui']['color'] == '#ff00aa'\n"
                "    try:\n"
                "        parse_ini('[a]\\nx = ${y}\\ny = ${x}\\n')\n"
                "        assert False, 'expected cycle error'\n"
                "    except InterpolationCycleError:\n"
                "        pass\n"
            ),
            split="eval",
            default_mode="oh_my_pi",
            template="ini_interpolator",
        )
    )

    # ---- codex eval 1: Merkle tree
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_codex_01_merkle_audit",
            title="Fix odd-leaf Merkle root & directional inclusion proof",
            description=(
                "Fix `merkle_tree.py`: when a tree level has an odd number of nodes, duplicate the last node "
                "before pairing, and respect sibling left/right orientation in `verify_proof()`."
            ),
            files={
                "digest_util.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n\n\n"
                    "def leaf_hash(item: str) -> str:\n"
                    "    return hashlib.sha256(b'L:' + item.encode('utf-8')).hexdigest()\n\n\n"
                    "def parent_hash(left: str, right: str) -> str:\n"
                    "    return hashlib.sha256(b'N:' + (left + ':' + right).encode('utf-8')).hexdigest()\n"
                ),
                "merkle_tree.py": (
                    "from __future__ import annotations\n"
                    "from digest_util import leaf_hash, parent_hash\n\n\n"
                    "def merkle_root(items: list[str]) -> str:\n"
                    "    if not items:\n"
                    "        raise ValueError('empty items')\n"
                    "    layer = [leaf_hash(x) for x in items]\n"
                    "    while len(layer) > 1:\n"
                    "        # BUG: drops last element when layer length is odd\n"
                    "        layer = [parent_hash(layer[i], layer[i + 1]) for i in range(0, len(layer) - 1, 2)]\n"
                    "    return layer[0]\n\n\n"
                    "def merkle_proof(items: list[str], index: int) -> list[tuple[str, str]]:\n"
                    "    layer = [leaf_hash(x) for x in items]\n"
                    "    proof: list[tuple[str, str]] = []\n"
                    "    idx = index\n"
                    "    while len(layer) > 1:\n"
                    "        if len(layer) % 2 == 1:\n"
                    "            layer = layer + [layer[-1]]\n"
                    "        if idx % 2 == 0:\n"
                    "            proof.append(('R', layer[idx + 1]))\n"
                    "        else:\n"
                    "            proof.append(('L', layer[idx - 1]))\n"
                    "        layer = [parent_hash(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]\n"
                    "        idx //= 2\n"
                    "    return proof\n\n\n"
                    "def verify_proof(item: str, proof: list[tuple[str, str]], root: str) -> bool:\n"
                    "    cur = leaf_hash(item)\n"
                    "    for side, sib in proof:\n"
                    "        # BUG: ignores side and always hashes (cur, sib)\n"
                    "        cur = parent_hash(cur, sib)\n"
                    "    return cur == root\n"
                ),
            },
            gold_files={
                "merkle_tree.py": (
                    "from __future__ import annotations\n"
                    "from digest_util import leaf_hash, parent_hash\n\n\n"
                    "def merkle_root(items: list[str]) -> str:\n"
                    "    if not items:\n"
                    "        raise ValueError('empty items')\n"
                    "    layer = [leaf_hash(x) for x in items]\n"
                    "    while len(layer) > 1:\n"
                    "        if len(layer) % 2 == 1:\n"
                    "            layer = layer + [layer[-1]]\n"
                    "        layer = [parent_hash(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]\n"
                    "    return layer[0]\n\n\n"
                    "def merkle_proof(items: list[str], index: int) -> list[tuple[str, str]]:\n"
                    "    layer = [leaf_hash(x) for x in items]\n"
                    "    proof: list[tuple[str, str]] = []\n"
                    "    idx = index\n"
                    "    while len(layer) > 1:\n"
                    "        if len(layer) % 2 == 1:\n"
                    "            layer = layer + [layer[-1]]\n"
                    "        if idx % 2 == 0:\n"
                    "            proof.append(('R', layer[idx + 1]))\n"
                    "        else:\n"
                    "            proof.append(('L', layer[idx - 1]))\n"
                    "        layer = [parent_hash(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]\n"
                    "        idx //= 2\n"
                    "    return proof\n\n\n"
                    "def verify_proof(item: str, proof: list[tuple[str, str]], root: str) -> bool:\n"
                    "    cur = leaf_hash(item)\n"
                    "    for side, sib in proof:\n"
                    "        if side == 'L':\n"
                    "            cur = parent_hash(sib, cur)\n"
                    "        else:\n"
                    "            cur = parent_hash(cur, sib)\n"
                    "    return cur == root\n"
                ),
            },
            public_tests=(
                "from merkle_tree import merkle_root, merkle_proof, verify_proof\n\n"
                "def test_odd_leaves_proof():\n"
                "    items = ['tx0', 'tx1', 'tx2']\n"
                "    root = merkle_root(items)\n"
                "    for idx, item in enumerate(items):\n"
                "        assert verify_proof(item, merkle_proof(items, idx), root) is True\n"
            ),
            hidden_tests=(
                "from merkle_tree import merkle_root, merkle_proof, verify_proof\n\n"
                "def test_five_leaves_and_tamper_reject():\n"
                "    items = ['a', 'b', 'c', 'd', 'e']\n"
                "    root = merkle_root(items)\n"
                "    for i, it in enumerate(items):\n"
                "        p = merkle_proof(items, i)\n"
                "        assert verify_proof(it, p, root) is True\n"
                "        assert verify_proof(it + '!', p, root) is False\n"
                "    assert merkle_root(['a', 'b', 'c']) != merkle_root(['a', 'b'])\n"
            ),
            split="eval",
            default_mode="codex",
            template="merkle_audit",
        )
    )

    # ---- codex eval 2: Calendar recurrence
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_codex_02_calendar_rrule",
            title="Fix Gregorian leap-year rule & monthly end-of-month clamping",
            description=(
                "Fix `date_math.py` and `recurrence.py`: implement full Gregorian leap years "
                "(divisible by 4, except centuries unless divisible by 400) and clamp monthly recurrence days "
                "to the target month's last day (e.g. Jan 31 -> Feb 28/29 -> Mar 31)."
            ),
            files={
                "date_math.py": (
                    "from __future__ import annotations\n\n"
                    "_DAYS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)\n\n\n"
                    "def is_leap_year(year: int) -> bool:\n"
                    "    # BUG: ignores century rule (1900 is not leap, 2000 is leap)\n"
                    "    return year % 4 == 0\n\n\n"
                    "def days_in_month(year: int, month: int) -> int:\n"
                    "    if month == 2 and is_leap_year(year):\n"
                    "        return 29\n"
                    "    return _DAYS[month]\n"
                ),
                "recurrence.py": (
                    "from __future__ import annotations\n"
                    "from date_math import days_in_month\n\n\n"
                    "def monthly_series(start: tuple[int, int, int], count: int) -> list[tuple[int, int, int]]:\n"
                    "    y, m, anchor_d = start\n"
                    "    out: list[tuple[int, int, int]] = []\n"
                    "    for k in range(count):\n"
                    "        total_m = (y * 12 + (m - 1)) + k\n"
                    "        ny, nm = divmod(total_m, 12)\n"
                    "        nm += 1\n"
                    "        # BUG: does not clamp anchor_d to days_in_month(ny, nm)\n"
                    "        out.append((ny, nm, anchor_d))\n"
                    "    return out\n"
                ),
            },
            gold_files={
                "date_math.py": (
                    "from __future__ import annotations\n\n"
                    "_DAYS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)\n\n\n"
                    "def is_leap_year(year: int) -> bool:\n"
                    "    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)\n\n\n"
                    "def days_in_month(year: int, month: int) -> int:\n"
                    "    if month == 2 and is_leap_year(year):\n"
                    "        return 29\n"
                    "    return _DAYS[month]\n"
                ),
                "recurrence.py": (
                    "from __future__ import annotations\n"
                    "from date_math import days_in_month\n\n\n"
                    "def monthly_series(start: tuple[int, int, int], count: int) -> list[tuple[int, int, int]]:\n"
                    "    y, m, anchor_d = start\n"
                    "    out: list[tuple[int, int, int]] = []\n"
                    "    for k in range(count):\n"
                    "        total_m = (y * 12 + (m - 1)) + k\n"
                    "        ny, nm = divmod(total_m, 12)\n"
                    "        nm += 1\n"
                    "        out.append((ny, nm, min(anchor_d, days_in_month(ny, nm))))\n"
                    "    return out\n"
                ),
            },
            public_tests=(
                "from date_math import is_leap_year\n"
                "from recurrence import monthly_series\n\n"
                "def test_clamping_and_century():\n"
                "    assert is_leap_year(1900) is False\n"
                "    assert is_leap_year(2000) is True\n"
                "    assert monthly_series((2024, 1, 31), 4) == [\n"
                "        (2024, 1, 31), (2024, 2, 29), (2024, 3, 31), (2024, 4, 30)\n"
                "    ]\n"
            ),
            hidden_tests=(
                "from date_math import is_leap_year, days_in_month\n"
                "from recurrence import monthly_series\n\n"
                "def test_year_rollover_non_leap_century():\n"
                "    assert is_leap_year(2100) is False\n"
                "    assert days_in_month(1900, 2) == 28\n"
                "    assert days_in_month(2000, 2) == 29\n"
                "    assert monthly_series((2023, 12, 31), 4) == [\n"
                "        (2023, 12, 31), (2024, 1, 31), (2024, 2, 29), (2024, 3, 31)\n"
                "    ]\n"
                "    assert monthly_series((1900, 1, 30), 3) == [(1900, 1, 30), (1900, 2, 28), (1900, 3, 30)]\n"
            ),
            split="eval",
            default_mode="codex",
            template="calendar_rrule",
        )
    )

    # ---- codex eval 3: Weighted Dijkstra grid
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_codex_03_dijkstra_grid",
            title="Fix weighted Dijkstra relaxation & path reconstruction",
            description=(
                "Fix `grid_path.py`: do not finalize cells on first push (use Dijkstra distance relaxation), "
                "and reconstruct the shortest path from start to goal in forward order."
            ),
            files={
                "terrain_map.py": (
                    "from __future__ import annotations\n\n\n"
                    "def neighbors4(r: int, c: int, rows: int, cols: int) -> list[tuple[int, int]]:\n"
                    "    out: list[tuple[int, int]] = []\n"
                    "    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):\n"
                    "        nr, nc = r + dr, c + dc\n"
                    "        if 0 <= nr < rows and 0 <= nc < cols:\n"
                    "            out.append((nr, nc))\n"
                    "    return out\n"
                ),
                "grid_path.py": (
                    "from __future__ import annotations\n"
                    "import heapq\n"
                    "from terrain_map import neighbors4\n\n\n"
                    "def shortest_grid_path(\n"
                    "    grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]\n"
                    ") -> tuple[int, list[tuple[int, int]]] | None:\n"
                    "    \"\"\"Grid cell <= 0 is an impassable wall; positive int is step entry cost.\"\"\"\n"
                    "    rows, cols = len(grid), len(grid[0])\n"
                    "    pq: list[tuple[int, tuple[int, int]]] = [(0, start)]\n"
                    "    seen: set[tuple[int, int]] = {start}\n"
                    "    parent: dict[tuple[int, int], tuple[int, int]] = {}\n"
                    "    while pq:\n"
                    "        cost, pos = heapq.heappop(pq)\n"
                    "        if pos == goal:\n"
                    "            path = [pos]\n"
                    "            while path[-1] in parent:\n"
                    "                path.append(parent[path[-1]])\n"
                    "            # BUG: returns reversed path\n"
                    "            return cost, path\n"
                    "        for nxt in neighbors4(pos[0], pos[1], rows, cols):\n"
                    "            w = grid[nxt[0]][nxt[1]]\n"
                    "            # BUG: marks visited on push, preventing cheaper relaxation\n"
                    "            if w <= 0 or nxt in seen:\n"
                    "                continue\n"
                    "            seen.add(nxt)\n"
                    "            parent[nxt] = pos\n"
                    "            heapq.heappush(pq, (cost + w, nxt))\n"
                    "    return None\n"
                ),
            },
            gold_files={
                "grid_path.py": (
                    "from __future__ import annotations\n"
                    "import heapq\n"
                    "from terrain_map import neighbors4\n\n\n"
                    "def shortest_grid_path(\n"
                    "    grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]\n"
                    ") -> tuple[int, list[tuple[int, int]]] | None:\n"
                    "    \"\"\"Grid cell <= 0 is an impassable wall; positive int is step entry cost.\"\"\"\n"
                    "    rows, cols = len(grid), len(grid[0])\n"
                    "    if grid[start[0]][start[1]] <= 0 or grid[goal[0]][goal[1]] <= 0:\n"
                    "        return None\n"
                    "    pq: list[tuple[int, tuple[int, int]]] = [(0, start)]\n"
                    "    dist: dict[tuple[int, int], int] = {start: 0}\n"
                    "    parent: dict[tuple[int, int], tuple[int, int]] = {}\n"
                    "    while pq:\n"
                    "        cost, pos = heapq.heappop(pq)\n"
                    "        if cost > dist.get(pos, 10**18):\n"
                    "            continue\n"
                    "        if pos == goal:\n"
                    "            path = [pos]\n"
                    "            while path[-1] in parent:\n"
                    "                path.append(parent[path[-1]])\n"
                    "            path.reverse()\n"
                    "            return cost, path\n"
                    "        for nxt in neighbors4(pos[0], pos[1], rows, cols):\n"
                    "            w = grid[nxt[0]][nxt[1]]\n"
                    "            if w <= 0:\n"
                    "                continue\n"
                    "            nc = cost + w\n"
                    "            if nc < dist.get(nxt, 10**18):\n"
                    "                dist[nxt] = nc\n"
                    "                parent[nxt] = pos\n"
                    "                heapq.heappush(pq, (nc, nxt))\n"
                    "    return None\n"
                ),
            },
            public_tests=(
                "from grid_path import shortest_grid_path\n\n"
                "def test_cheaper_detour_beats_direct():\n"
                "    grid = [\n"
                "        [1, 9, 1],\n"
                "        [1, 1, 1],\n"
                "    ]\n"
                "    res = shortest_grid_path(grid, (0, 0), (0, 2))\n"
                "    assert res is not None\n"
                "    cost, path = res\n"
                "    assert cost == 4\n"
                "    assert path[0] == (0, 0) and path[-1] == (0, 2)\n"
            ),
            hidden_tests=(
                "from grid_path import shortest_grid_path\n\n"
                "def test_relaxation_and_walls():\n"
                "    grid = [\n"
                "        [1, 10, 1, 1],\n"
                "        [1, 1,  1, 0],\n"
                "        [0, 0,  1, 1],\n"
                "    ]\n"
                "    res = shortest_grid_path(grid, (0, 0), (2, 3))\n"
                "    assert res is not None\n"
                "    cost, path = res\n"
                "    assert cost == 5\n"
                "    assert path == [(0, 0), (1, 0), (1, 1), (1, 2), (2, 2), (2, 3)]\n"
                "    blocked = [[1, 0], [0, 1]]\n"
                "    assert shortest_grid_path(blocked, (0, 0), (1, 1)) is None\n"
            ),
            split="eval",
            default_mode="codex",
            template="dijkstra_grid",
        )
    )

    # ---- codex eval 4: JSON Pointer & Patch
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_codex_04_json_pointer_patch",
            title="Fix RFC 6901 JSON Pointer unescaping & atomic JSON Patch",
            description=(
                "Fix `jptr.py` and `jpatch.py`: unescape `~1` -> `/` BEFORE `~0` -> `~` so `~01` becomes `~1`, "
                "and apply JSON Patch operations atomically without mutating the original document on failure."
            ),
            files={
                "jptr.py": (
                    "from __future__ import annotations\n\n\n"
                    "def parse_pointer(ptr: str) -> list[str]:\n"
                    "    if ptr == '':\n"
                    "        return []\n"
                    "    if not ptr.startswith('/'):\n"
                    "        raise ValueError(f'invalid pointer {ptr!r}')\n"
                    "    # BUG: unescapes ~0 before ~1, corrupting ~01 -> '/'\n"
                    "    return [seg.replace('~0', '~').replace('~1', '/') for seg in ptr[1:].split('/')]\n"
                ),
                "jpatch.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any\n"
                    "from jptr import parse_pointer\n\n\n"
                    "def apply_json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:\n"
                    "    # BUG: mutates caller doc in-place (not atomic on error)\n"
                    "    cur = doc\n"
                    "    for op in ops:\n"
                    "        kind = op['op']\n"
                    "        parts = parse_pointer(op['path'])\n"
                    "        parent = cur\n"
                    "        for seg in parts[:-1]:\n"
                    "            parent = parent[int(seg)] if isinstance(parent, list) else parent[seg]\n"
                    "        key = parts[-1]\n"
                    "        if kind == 'add':\n"
                    "            if isinstance(parent, list):\n"
                    "                if key == '-':\n"
                    "                    parent.append(op['value'])\n"
                    "                else:\n"
                    "                    parent.insert(int(key), op['value'])\n"
                    "            else:\n"
                    "                parent[key] = op['value']\n"
                    "        elif kind == 'replace':\n"
                    "            if isinstance(parent, list):\n"
                    "                parent[int(key)] = op['value']\n"
                    "            else:\n"
                    "                if key not in parent:\n"
                    "                    raise KeyError(key)\n"
                    "                parent[key] = op['value']\n"
                    "        elif kind == 'remove':\n"
                    "            if isinstance(parent, list):\n"
                    "                parent.pop(int(key))\n"
                    "            else:\n"
                    "                del parent[key]\n"
                    "        else:\n"
                    "            raise ValueError(f'unsupported op {kind}')\n"
                    "    return cur\n"
                ),
            },
            gold_files={
                "jptr.py": (
                    "from __future__ import annotations\n\n\n"
                    "def parse_pointer(ptr: str) -> list[str]:\n"
                    "    if ptr == '':\n"
                    "        return []\n"
                    "    if not ptr.startswith('/'):\n"
                    "        raise ValueError(f'invalid pointer {ptr!r}')\n"
                    "    return [seg.replace('~1', '/').replace('~0', '~') for seg in ptr[1:].split('/')]\n"
                ),
                "jpatch.py": (
                    "from __future__ import annotations\n"
                    "import copy\n"
                    "from typing import Any\n"
                    "from jptr import parse_pointer\n\n\n"
                    "def apply_json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:\n"
                    "    cur = copy.deepcopy(doc)\n"
                    "    for op in ops:\n"
                    "        kind = op['op']\n"
                    "        parts = parse_pointer(op['path'])\n"
                    "        if not parts:\n"
                    "            if kind in ('add', 'replace'):\n"
                    "                cur = copy.deepcopy(op['value'])\n"
                    "                continue\n"
                    "            raise ValueError('cannot remove root')\n"
                    "        parent = cur\n"
                    "        for seg in parts[:-1]:\n"
                    "            parent = parent[int(seg)] if isinstance(parent, list) else parent[seg]\n"
                    "        key = parts[-1]\n"
                    "        if kind == 'add':\n"
                    "            if isinstance(parent, list):\n"
                    "                if key == '-':\n"
                    "                    parent.append(copy.deepcopy(op['value']))\n"
                    "                else:\n"
                    "                    parent.insert(int(key), copy.deepcopy(op['value']))\n"
                    "            else:\n"
                    "                parent[key] = copy.deepcopy(op['value'])\n"
                    "        elif kind == 'replace':\n"
                    "            if isinstance(parent, list):\n"
                    "                parent[int(key)] = copy.deepcopy(op['value'])\n"
                    "            else:\n"
                    "                if key not in parent:\n"
                    "                    raise KeyError(key)\n"
                    "                parent[key] = copy.deepcopy(op['value'])\n"
                    "        elif kind == 'remove':\n"
                    "            if isinstance(parent, list):\n"
                    "                parent.pop(int(key))\n"
                    "            else:\n"
                    "                del parent[key]\n"
                    "        else:\n"
                    "            raise ValueError(f'unsupported op {kind}')\n"
                    "    return cur\n"
                ),
            },
            public_tests=(
                "from jptr import parse_pointer\n"
                "from jpatch import apply_json_patch\n\n"
                "def test_tilde_escape_order():\n"
                "    assert parse_pointer('/a~1b/m~0n/x~01y') == ['a/b', 'm~n', 'x~1y']\n"
                "    doc = {'a': 1}\n"
                "    out = apply_json_patch(doc, [{'op': 'add', 'path': '/b', 'value': 2}])\n"
                "    assert out == {'a': 1, 'b': 2} and doc == {'a': 1}\n"
            ),
            hidden_tests=(
                "from jpatch import apply_json_patch\n\n"
                "def test_atomic_failure_and_escaped_keys():\n"
                "    orig = {'k~1': 10, 'arr': [1, 2]}\n"
                "    try:\n"
                "        apply_json_patch(orig, [\n"
                "            {'op': 'replace', 'path': '/k~01', 'value': 99},\n"
                "            {'op': 'replace', 'path': '/missing', 'value': 0},\n"
                "        ])\n"
                "        assert False\n"
                "    except KeyError:\n"
                "        pass\n"
                "    assert orig == {'k~1': 10, 'arr': [1, 2]}\n"
                "    res = apply_json_patch(orig, [\n"
                "        {'op': 'replace', 'path': '/k~01', 'value': 42},\n"
                "        {'op': 'add', 'path': '/arr/-', 'value': 3},\n"
                "    ])\n"
                "    assert res == {'k~1': 42, 'arr': [1, 2, 3]}\n"
            ),
            split="eval",
            default_mode="codex",
            template="json_pointer_patch",
        )
    )

    # ---- deepseek_dsh eval 1: Consistent hash ring
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_dsh_01_consistent_hash_ring",
            title="Fix consistent hash ring wrap-around & distinct replicas",
            description=(
                "Fix `chash_ring.py`: wrap around index 0 when bisect reaches the end of the ring, "
                "and collect `k` distinct physical nodes when walking virtual replicas."
            ),
            files={
                "ring_digest.py": (
                    "from __future__ import annotations\n"
                    "import hashlib\n\n\n"
                    "def ring_point(label: str) -> int:\n"
                    "    return int.from_bytes(hashlib.sha256(label.encode('utf-8')).digest()[:8], 'big')\n"
                ),
                "chash_ring.py": (
                    "from __future__ import annotations\n"
                    "import bisect\n"
                    "from ring_digest import ring_point\n\n\n"
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, nodes: list[str], vnodes: int = 8) -> None:\n"
                    "        self.vnodes = vnodes\n"
                    "        self._nodes = sorted(set(nodes))\n"
                    "        pairs = sorted((ring_point(f'{n}#{i}'), n) for n in self._nodes for i in range(vnodes))\n"
                    "        self._points = [p for p, _ in pairs]\n"
                    "        self._owners = [n for _, n in pairs]\n\n"
                    "    def get_nodes(self, key: str, k: int = 1) -> list[str]:\n"
                    "        if not self._points or k <= 0:\n"
                    "            return []\n"
                    "        idx = bisect.bisect_left(self._points, ring_point(key))\n"
                    "        # BUG: no wrap-around on idx == len(self._points) and duplicates physical nodes\n"
                    "        return self._owners[idx : idx + k]\n"
                ),
            },
            gold_files={
                "chash_ring.py": (
                    "from __future__ import annotations\n"
                    "import bisect\n"
                    "from ring_digest import ring_point\n\n\n"
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, nodes: list[str], vnodes: int = 8) -> None:\n"
                    "        self.vnodes = vnodes\n"
                    "        self._nodes = sorted(set(nodes))\n"
                    "        pairs = sorted((ring_point(f'{n}#{i}'), n) for n in self._nodes for i in range(vnodes))\n"
                    "        self._points = [p for p, _ in pairs]\n"
                    "        self._owners = [n for _, n in pairs]\n\n"
                    "    def get_nodes(self, key: str, k: int = 1) -> list[str]:\n"
                    "        if not self._points or k <= 0:\n"
                    "            return []\n"
                    "        want = min(k, len(self._nodes))\n"
                    "        n_pts = len(self._points)\n"
                    "        idx = bisect.bisect_left(self._points, ring_point(key)) % n_pts\n"
                    "        out: list[str] = []\n"
                    "        seen: set[str] = set()\n"
                    "        for step in range(n_pts):\n"
                    "            owner = self._owners[(idx + step) % n_pts]\n"
                    "            if owner not in seen:\n"
                    "                seen.add(owner)\n"
                    "                out.append(owner)\n"
                    "                if len(out) == want:\n"
                    "                    break\n"
                    "        return out\n"
                ),
            },
            public_tests=(
                "from chash_ring import ConsistentHashRing\n\n"
                "def test_distinct_replicas():\n"
                "    ring = ConsistentHashRing(['n1', 'n2', 'n3'], vnodes=16)\n"
                "    for i in range(30):\n"
                "        reps = ring.get_nodes(f'key_{i}', k=3)\n"
                "        assert len(reps) == 3 and len(set(reps)) == 3\n"
            ),
            hidden_tests=(
                "from chash_ring import ConsistentHashRing\n\n"
                "def test_wrap_around_and_cap():\n"
                "    ring = ConsistentHashRing(['s0', 's1', 's2', 's3'], vnodes=20)\n"
                "    for i in range(80):\n"
                "        r2 = ring.get_nodes(f'user:{i}', k=2)\n"
                "        assert len(r2) == 2 and len(set(r2)) == 2\n"
                "        r9 = ring.get_nodes(f'user:{i}', k=9)\n"
                "        assert len(r9) == 4 and set(r9) == {'s0', 's1', 's2', 's3'}\n"
            ),
            split="eval",
            default_mode="deepseek_dsh",
            template="consistent_hash_ring",
        )
    )

    # ---- deepseek_dsh eval 2: Template sandbox
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_dsh_02_template_sandbox",
            title="Fix nested if-blocks & loop variable scoping in template engine",
            description=(
                "Fix `tpl_render.py`: handle nested `{% if ... %}...{% endif %}` blocks accurately "
                "and restore any shadowed outer variable after `{% endfor %}`."
            ),
            files={
                "tpl_parse.py": (
                    "from __future__ import annotations\n"
                    "import re\n\n"
                    "_TOK_RE = re.compile(r'({{.*?}}|{%.*?%})', re.DOTALL)\n\n\n"
                    "def lex_template(src: str) -> list[tuple[str, str]]:\n"
                    "    out: list[tuple[str, str]] = []\n"
                    "    for part in _TOK_RE.split(src):\n"
                    "        if not part:\n"
                    "            continue\n"
                    "        if part.startswith('{{') and part.endswith('}}'):\n"
                    "            out.append(('VAR', part[2:-2].strip()))\n"
                    "        elif part.startswith('{%') and part.endswith('%}'):\n"
                    "            out.append(('TAG', part[2:-2].strip()))\n"
                    "        else:\n"
                    "            out.append(('TXT', part))\n"
                    "    return out\n"
                ),
                "tpl_render.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any\n"
                    "from tpl_parse import lex_template\n\n\n"
                    "def render_template(src: str, ctx: dict[str, Any]) -> str:\n"
                    "    toks = lex_template(src)\n"
                    "    local = dict(ctx)\n"
                    "    return _exec(toks, 0, len(toks), local)\n\n\n"
                    "def _find_matching(toks: list[tuple[str, str]], i: int, open_kw: str, close_kw: str) -> int:\n"
                    "    # BUG: ignores nesting depth and stops at first close_kw\n"
                    "    for j in range(i + 1, len(toks)):\n"
                    "        if toks[j][0] == 'TAG' and toks[j][1] == close_kw:\n"
                    "            return j\n"
                    "    raise ValueError(f'unclosed {open_kw}')\n\n\n"
                    "def _exec(toks: list[tuple[str, str]], lo: int, hi: int, env: dict[str, Any]) -> str:\n"
                    "    out: list[str] = []\n"
                    "    i = lo\n"
                    "    while i < hi:\n"
                    "        kind, val = toks[i]\n"
                    "        if kind == 'TXT':\n"
                    "            out.append(val)\n"
                    "            i += 1\n"
                    "        elif kind == 'VAR':\n"
                    "            out.append(str(env.get(val, '')))\n"
                    "            i += 1\n"
                    "        elif val.startswith('if '):\n"
                    "            end = _find_matching(toks, i, 'if ', 'endif')\n"
                    "            cond_var = val[3:].strip()\n"
                    "            if env.get(cond_var):\n"
                    "                out.append(_exec(toks, i + 1, end, env))\n"
                    "            i = end + 1\n"
                    "        elif val.startswith('for '):\n"
                    "            end = _find_matching(toks, i, 'for ', 'endfor')\n"
                    "            _, var_name, _, iter_name = val.split()\n"
                    "            # BUG: leaks var_name into outer env\n"
                    "            for item in env.get(iter_name, []):\n"
                    "                env[var_name] = item\n"
                    "                out.append(_exec(toks, i + 1, end, env))\n"
                    "            i = end + 1\n"
                    "        else:\n"
                    "            i += 1\n"
                    "    return ''.join(out)\n"
                ),
            },
            gold_files={
                "tpl_render.py": (
                    "from __future__ import annotations\n"
                    "from typing import Any\n"
                    "from tpl_parse import lex_template\n\n\n"
                    "def render_template(src: str, ctx: dict[str, Any]) -> str:\n"
                    "    toks = lex_template(src)\n"
                    "    return _exec(toks, 0, len(toks), dict(ctx))\n\n\n"
                    "def _find_matching(toks: list[tuple[str, str]], i: int, open_kw: str, close_kw: str) -> int:\n"
                    "    depth = 1\n"
                    "    for j in range(i + 1, len(toks)):\n"
                    "        if toks[j][0] == 'TAG':\n"
                    "            if toks[j][1].startswith(open_kw):\n"
                    "                depth += 1\n"
                    "            elif toks[j][1] == close_kw:\n"
                    "                depth -= 1\n"
                    "                if depth == 0:\n"
                    "                    return j\n"
                    "    raise ValueError(f'unclosed {open_kw}')\n\n\n"
                    "def _exec(toks: list[tuple[str, str]], lo: int, hi: int, env: dict[str, Any]) -> str:\n"
                    "    out: list[str] = []\n"
                    "    i = lo\n"
                    "    while i < hi:\n"
                    "        kind, val = toks[i]\n"
                    "        if kind == 'TXT':\n"
                    "            out.append(val)\n"
                    "            i += 1\n"
                    "        elif kind == 'VAR':\n"
                    "            out.append(str(env.get(val, '')))\n"
                    "            i += 1\n"
                    "        elif val.startswith('if '):\n"
                    "            end = _find_matching(toks, i, 'if ', 'endif')\n"
                    "            cond_var = val[3:].strip()\n"
                    "            if env.get(cond_var):\n"
                    "                out.append(_exec(toks, i + 1, end, env))\n"
                    "            i = end + 1\n"
                    "        elif val.startswith('for '):\n"
                    "            end = _find_matching(toks, i, 'for ', 'endfor')\n"
                    "            _, var_name, _, iter_name = val.split()\n"
                    "            for item in env.get(iter_name, []):\n"
                    "                child = dict(env)\n"
                    "                child[var_name] = item\n"
                    "                out.append(_exec(toks, i + 1, end, child))\n"
                    "            i = end + 1\n"
                    "        else:\n"
                    "            i += 1\n"
                    "    return ''.join(out)\n"
                ),
            },
            public_tests=(
                "from tpl_render import render_template\n\n"
                "def test_nested_if_and_loop_scope():\n"
                "    tpl = '{% if a %}[{% if b %}IN{% endif %}]{% endif %}'\n"
                "    assert render_template(tpl, {'a': False, 'b': True}) == ''\n"
                "    assert render_template(tpl, {'a': True, 'b': True}) == '[IN]'\n"
            ),
            hidden_tests=(
                "from tpl_render import render_template\n\n"
                "def test_shadowed_loop_var_restored():\n"
                "    tpl = '{{ x }}|{% for x in items %}{{ x }},{% endfor %}|{{ x }}'\n"
                "    assert render_template(tpl, {'x': 'OUT', 'items': [1, 2]}) == 'OUT|1,2,|OUT'\n"
                "    nested = '{% if o %}A{% if i %}B{% endif %}C{% endif %}D'\n"
                "    assert render_template(nested, {'o': False, 'i': True}) == 'D'\n"
                "    assert render_template(nested, {'o': True, 'i': False}) == 'ACD'\n"
            ),
            split="eval",
            default_mode="deepseek_dsh",
            template="template_sandbox",
        )
    )

    # ---- deepseek_dsh eval 3: Unit converter graph
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_dsh_03_unit_converter_graph",
            title="Fix bidirectional affine & linear unit conversion graph",
            description=(
                "Fix `unit_conv.py`: invert linear factors (`1/scale`) and affine transforms "
                "properly on reverse edges (`y = a*x + b` => `x = (y - b)/a`)."
            ),
            files={
                "unit_dims.py": (
                    "from __future__ import annotations\n"
                    "from dataclasses import dataclass\n\n\n"
                    "@dataclass(frozen=True)\n"
                    "class AffineEdge:\n"
                    "    scale: float\n"
                    "    offset: float = 0.0\n\n"
                    "    def apply(self, x: float) -> float:\n"
                    "        return x * self.scale + self.offset\n"
                ),
                "unit_conv.py": (
                    "from __future__ import annotations\n"
                    "from collections import deque\n"
                    "from unit_dims import AffineEdge\n\n\n"
                    "class UnitConverter:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._adj: dict[str, list[tuple[str, AffineEdge]]] = {}\n\n"
                    "    def add_rule(self, src: str, dst: str, scale: float, offset: float = 0.0) -> None:\n"
                    "        \"\"\"Define dst = src * scale + offset.\"\"\"\n"
                    "        self._adj.setdefault(src, []).append((dst, AffineEdge(scale, offset)))\n"
                    "        # BUG: wrong inverse transform for reverse edge\n"
                    "        self._adj.setdefault(dst, []).append((src, AffineEdge(scale, -offset)))\n\n"
                    "    def convert(self, value: float, src: str, dst: str) -> float:\n"
                    "        if src == dst:\n"
                    "            return float(value)\n"
                    "        q: deque[tuple[str, float]] = deque([(src, float(value))])\n"
                    "        seen = {src}\n"
                    "        while q:\n"
                    "            u, cur = q.popleft()\n"
                    "            for v, edge in self._adj.get(u, []):\n"
                    "                if v in seen:\n"
                    "                    continue\n"
                    "                nxt = edge.apply(cur)\n"
                    "                if v == dst:\n"
                    "                    return nxt\n"
                    "                seen.add(v)\n"
                    "                q.append((v, nxt))\n"
                    "        raise ValueError(f'no path from {src} to {dst}')\n"
                ),
            },
            gold_files={
                "unit_conv.py": (
                    "from __future__ import annotations\n"
                    "from collections import deque\n"
                    "from unit_dims import AffineEdge\n\n\n"
                    "class UnitConverter:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._adj: dict[str, list[tuple[str, AffineEdge]]] = {}\n\n"
                    "    def add_rule(self, src: str, dst: str, scale: float, offset: float = 0.0) -> None:\n"
                    "        \"\"\"Define dst = src * scale + offset.\"\"\"\n"
                    "        if scale == 0.0:\n"
                    "            raise ValueError('scale must be non-zero')\n"
                    "        self._adj.setdefault(src, []).append((dst, AffineEdge(scale, offset)))\n"
                    "        self._adj.setdefault(dst, []).append((src, AffineEdge(1.0 / scale, -offset / scale)))\n\n"
                    "    def convert(self, value: float, src: str, dst: str) -> float:\n"
                    "        if src == dst:\n"
                    "            return float(value)\n"
                    "        q: deque[tuple[str, float]] = deque([(src, float(value))])\n"
                    "        seen = {src}\n"
                    "        while q:\n"
                    "            u, cur = q.popleft()\n"
                    "            for v, edge in self._adj.get(u, []):\n"
                    "                if v in seen:\n"
                    "                    continue\n"
                    "                nxt = edge.apply(cur)\n"
                    "                if v == dst:\n"
                    "                    return nxt\n"
                    "                seen.add(v)\n"
                    "                q.append((v, nxt))\n"
                    "        raise ValueError(f'no path from {src} to {dst}')\n"
                ),
            },
            public_tests=(
                "from unit_conv import UnitConverter\n\n"
                "def test_temperature_reverse():\n"
                "    u = UnitConverter()\n"
                "    u.add_rule('C', 'F', 1.8, 32.0)\n"
                "    assert abs(u.convert(212.0, 'F', 'C') - 100.0) < 1e-6\n"
            ),
            hidden_tests=(
                "from unit_conv import UnitConverter\n\n"
                "def test_multi_hop_affine_and_linear():\n"
                "    u = UnitConverter()\n"
                "    u.add_rule('C', 'F', 1.8, 32.0)\n"
                "    u.add_rule('C', 'K', 1.0, 273.15)\n"
                "    u.add_rule('km', 'm', 1000.0)\n"
                "    u.add_rule('m', 'cm', 100.0)\n"
                "    assert abs(u.convert(32.0, 'F', 'K') - 273.15) < 1e-6\n"
                "    assert abs(u.convert(373.15, 'K', 'F') - 212.0) < 1e-6\n"
                "    assert abs(u.convert(250000.0, 'cm', 'km') - 2.5) < 1e-6\n"
            ),
            split="eval",
            default_mode="deepseek_dsh",
            template="unit_converter_graph",
        )
    )

    # ---- deepseek_dsh eval 4: Lockfile dependency solver
    specs.append(
        _BuiltinTaskSpec(
            task_id="eval_dsh_04_lockfile_solver",
            title="Fix backtracking dependency lockfile solver",
            description=(
                "Fix `dep_solver.py`: use backtracking search (preferring newest versions first) "
                "so transitive version conflicts backtrack and select an earlier compatible release."
            ),
            files={
                "pkg_catalog.py": (
                    "from __future__ import annotations\n\n\n"
                    "def version_ok(ver: int, spec: tuple[int, int]) -> bool:\n"
                    "    lo, hi = spec\n"
                    "    return lo <= ver <= hi\n"
                ),
                "dep_solver.py": (
                    "from __future__ import annotations\n"
                    "from pkg_catalog import version_ok\n\n\n"
                    "def solve_lockfile(\n"
                    "    catalog: dict[str, dict[int, dict[str, tuple[int, int]]]],\n"
                    "    roots: dict[str, tuple[int, int]],\n"
                    ") -> dict[str, int] | None:\n"
                    "    # BUG: greedy picks newest version without backtracking on transitive conflicts\n"
                    "    chosen: dict[str, int] = {}\n"
                    "    queue = list(roots.items())\n"
                    "    while queue:\n"
                    "        pkg, spec = queue.pop(0)\n"
                    "        if pkg in chosen:\n"
                    "            if not version_ok(chosen[pkg], spec):\n"
                    "                return None\n"
                    "            continue\n"
                    "        cands = sorted((v for v in catalog.get(pkg, {}) if version_ok(v, spec)), reverse=True)\n"
                    "        if not cands:\n"
                    "            return None\n"
                    "        v = cands[0]\n"
                    "        chosen[pkg] = v\n"
                    "        for dep, dspec in catalog[pkg][v].items():\n"
                    "            queue.append((dep, dspec))\n"
                    "    return chosen\n"
                ),
            },
            gold_files={
                "dep_solver.py": (
                    "from __future__ import annotations\n"
                    "from pkg_catalog import version_ok\n\n\n"
                    "def solve_lockfile(\n"
                    "    catalog: dict[str, dict[int, dict[str, tuple[int, int]]]],\n"
                    "    roots: dict[str, tuple[int, int]],\n"
                    ") -> dict[str, int] | None:\n"
                    "    def search(\n"
                    "        chosen: dict[str, int],\n"
                    "        constraints: dict[str, list[tuple[int, int]]],\n"
                    "    ) -> dict[str, int] | None:\n"
                    "        for pkg, ver in chosen.items():\n"
                    "            if any(not version_ok(ver, sp) for sp in constraints.get(pkg, [])):\n"
                    "                return None\n"
                    "        unresolved = sorted(p for p in constraints if p not in chosen)\n"
                    "        if not unresolved:\n"
                    "            return dict(chosen)\n"
                    "        pkg = unresolved[0]\n"
                    "        specs = constraints[pkg]\n"
                    "        cands = sorted(\n"
                    "            (v for v in catalog.get(pkg, {}) if all(version_ok(v, sp) for sp in specs)),\n"
                    "            reverse=True,\n"
                    "        )\n"
                    "        for v in cands:\n"
                    "            nxt_chosen = dict(chosen)\n"
                    "            nxt_chosen[pkg] = v\n"
                    "            nxt_cons = {k: list(vals) for k, vals in constraints.items()}\n"
                    "            for dep, dspec in catalog[pkg][v].items():\n"
                    "                nxt_cons.setdefault(dep, []).append(dspec)\n"
                    "            res = search(nxt_chosen, nxt_cons)\n"
                    "            if res is not None:\n"
                    "                return res\n"
                    "        return None\n\n"
                    "    init_cons = {pkg: [spec] for pkg, spec in roots.items()}\n"
                    "    return search({}, init_cons)\n"
                ),
            },
            public_tests=(
                "from dep_solver import solve_lockfile\n\n"
                "def test_backtracks_on_transitive_conflict():\n"
                "    catalog = {\n"
                "        'app': {2: {'core': (2, 2)}, 1: {'core': (1, 1)}},\n"
                "        'plugin': {1: {'core': (1, 1)}},\n"
                "        'core': {2: {}, 1: {}},\n"
                "    }\n"
                "    sol = solve_lockfile(catalog, {'app': (1, 2), 'plugin': (1, 1)})\n"
                "    assert sol == {'app': 1, 'plugin': 1, 'core': 1}\n"
            ),
            hidden_tests=(
                "from dep_solver import solve_lockfile\n\n"
                "def test_diamond_conflict_and_unsat():\n"
                "    catalog = {\n"
                "        'a': {3: {'c': (3, 3)}, 2: {'c': (2, 2)}, 1: {'c': (1, 1)}},\n"
                "        'b': {2: {'c': (1, 2)}, 1: {'c': (1, 1)}},\n"
                "        'c': {3: {}, 2: {}, 1: {}},\n"
                "    }\n"
                "    assert solve_lockfile(catalog, {'a': (1, 3), 'b': (1, 2)}) == {'a': 2, 'b': 2, 'c': 2}\n"
                "    assert solve_lockfile(catalog, {'a': (3, 3), 'b': (2, 2)}) is None\n"
            ),
            split="eval",
            default_mode="deepseek_dsh",
            template="lockfile_solver",
        )
    )

    return specs


def _all_builtin_specs() -> dict[str, _BuiltinTaskSpec]:
    out: dict[str, _BuiltinTaskSpec] = {}
    for builder in _TRAIN_BUILDERS:
        for v in range(4):
            spec = builder(v)
            out[spec.task_id] = spec
    for spec in _eval_specs():
        out[spec.task_id] = spec
    return out


_BUILTIN_SPECS_CACHE: dict[str, _BuiltinTaskSpec] | None = None


def _get_builtin_specs() -> dict[str, _BuiltinTaskSpec]:
    global _BUILTIN_SPECS_CACHE
    if _BUILTIN_SPECS_CACHE is None:
        _BUILTIN_SPECS_CACHE = _all_builtin_specs()
    return _BUILTIN_SPECS_CACHE


def get_builtin_gold_files(task_id: str) -> dict[str, str]:
    """Return the gold-fixed workspace files for a built-in task ID (for testing/verification only)."""
    specs = _get_builtin_specs()
    if task_id not in specs:
        raise KeyError(f"unknown built-in task_id={task_id!r}")
    return dict(specs[task_id].gold_files)


def build_builtin_harness_tasks(
    split: str = "train",
    seed: int = 0,
    modes: Sequence[str] = HARNESS_MODES,
) -> list[HarnessTask]:
    """Build deterministic multi-file Python repo bugfix tasks for `split` (`train` | `eval`).

    - `train`: 18 distinct templates x 4 variations = 72 tasks across `modes`.
    - `eval`:  12 completely disjoint held-out tasks (4 per mode when all 3 modes requested).
    """
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    mode_list = tuple(modes)
    if not mode_list:
        raise ValueError("modes must be non-empty")
    for m in mode_list:
        if m not in HARNESS_MODES:
            raise ValueError(f"unsupported harness mode {m!r}")

    specs = [s for s in _get_builtin_specs().values() if s.split == split]
    tasks: list[HarnessTask] = []

    if split == "train":
        for idx, sp in enumerate(specs):
            mode = mode_list[idx % len(mode_list)]
            tasks.append(
                HarnessTask(
                    task_id=sp.task_id,
                    title=sp.title,
                    description=sp.description,
                    files=dict(sp.files),
                    public_tests=sp.public_tests,
                    hidden_tests=sp.hidden_tests,
                    harness_mode=mode,
                    source="builtin_repo",
                    meta={"split": "train", "template": sp.template},
                )
            )
        rng = random.Random(int(seed))
        rng.shuffle(tasks)
    else:
        for sp in specs:
            if sp.default_mode not in mode_list:
                continue
            tasks.append(
                HarnessTask(
                    task_id=sp.task_id,
                    title=sp.title,
                    description=sp.description,
                    files=dict(sp.files),
                    public_tests=sp.public_tests,
                    hidden_tests=sp.hidden_tests,
                    harness_mode=sp.default_mode,
                    source="builtin_repo",
                    meta={"split": "eval", "template": sp.template},
                )
            )
    return tasks


# ============================================================================ HF adapters & task loader


def _maybe_parse_json(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except ValueError:
            return val
    return val


def _build_functional_test_script(fn_name: str, cases: Sequence[dict[str, Any]]) -> str:
    cases_json = json.dumps(list(cases), ensure_ascii=False)
    return (
        "import json\n"
        "import solution\n\n"
        f"_FN_NAME = {fn_name!r}\n"
        f"_CASES = json.loads({cases_json!r})\n\n"
        "def _eq(a, b, tol=1e-6):\n"
        "    if isinstance(a, bool) != isinstance(b, bool):\n"
        "        return False\n"
        "    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):\n"
        "        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))\n"
        "    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):\n"
        "        return len(a) == len(b) and all(_eq(x, y, tol) for x, y in zip(a, b))\n"
        "    if isinstance(a, dict) and isinstance(b, dict):\n"
        "        return a.keys() == b.keys() and all(_eq(a[k], b[k], tol) for k in a)\n"
        "    return a == b\n\n"
        "def _parse_arg(s):\n"
        "    try:\n"
        "        return json.loads(s)\n"
        "    except ValueError:\n"
        "        return s\n\n"
        "def test_functional_cases():\n"
        "    if hasattr(solution, 'Solution'):\n"
        "        fn = getattr(solution.Solution(), _FN_NAME)\n"
        "    else:\n"
        "        fn = getattr(solution, _FN_NAME)\n"
        "    for idx, tc in enumerate(_CASES):\n"
        "        raw_in = tc.get('input')\n"
        "        if isinstance(raw_in, list):\n"
        "            args = raw_in\n"
        "        elif isinstance(raw_in, str):\n"
        "            lines = [ln for ln in raw_in.splitlines() if ln.strip()]\n"
        "            args = [_parse_arg(ln) for ln in lines] if lines else [raw_in]\n"
        "        else:\n"
        "            args = [raw_in]\n"
        "        got = fn(*args)\n"
        "        exp = tc.get('output')\n"
        "        ok = _eq(got, exp)\n"
        "        if not ok and isinstance(exp, str):\n"
        "            try:\n"
        "                parsed_exp = json.loads(exp)\n"
        "            except ValueError:\n"
        "                parsed_exp = exp\n"
        "            else:\n"
        "                ok = _eq(got, parsed_exp)\n"
        "        assert ok, f'case {idx}: got {got!r}, expected {exp!r}'\n"
    )


def _build_stdin_test_script(cases: Sequence[dict[str, Any]]) -> str:
    cases_json = json.dumps(list(cases), ensure_ascii=False)
    return (
        "import contextlib\n"
        "import io\n"
        "import json\n"
        "import runpy\n"
        "import sys\n\n"
        f"_CASES = json.loads({cases_json!r})\n\n"
        "def _match(got, exp):\n"
        "    gl = [ln.strip() for ln in got.strip().splitlines()]\n"
        "    el = [ln.strip() for ln in exp.strip().splitlines()]\n"
        "    if gl == el:\n"
        "        return True\n"
        "    return ' '.join(gl).split() == ' '.join(el).split()\n\n"
        "def test_stdin_cases():\n"
        "    for idx, tc in enumerate(_CASES):\n"
        "        inp = str(tc.get('input', ''))\n"
        "        exp = str(tc.get('output', ''))\n"
        "        buf = io.StringIO()\n"
        "        old_stdin = sys.stdin\n"
        "        try:\n"
        "            sys.stdin = io.StringIO(inp)\n"
        "            with contextlib.redirect_stdout(buf):\n"
        "                try:\n"
        "                    runpy.run_path('solution.py', run_name='__main__')\n"
        "                except SystemExit as exc:\n"
        "                    if exc.code not in (None, 0):\n"
        "                        raise\n"
        "        finally:\n"
        "            sys.stdin = old_stdin\n"
        "        got = buf.getvalue()\n"
        "        assert _match(got, exp), f'case {idx}: got {got!r}, expected {exp!r}'\n"
    )


def _infer_mbpp_signature(row: Mapping[str, Any], test_list: Sequence[str]) -> str:
    code = str(row.get("code") or "")
    for ln in code.splitlines():
        m = re.match(r"^\s*def\s+([A-Za-z_]\w*)\s*(\([^)]*\))", ln)
        if m:
            return f"def {m.group(1)}{m.group(2)}:\n    raise NotImplementedError('implement me')\n"
    for stmt in test_list:
        m = re.search(r"\bassert\s+([A-Za-z_]\w*)\s*\(", stmt)
        if m:
            return f"def {m.group(1)}(*args, **kwargs):\n    raise NotImplementedError('implement me')\n"
    return "def solve(*args, **kwargs):\n    raise NotImplementedError('implement me')\n"


def _build_mbpp_test_script(
    asserts: Sequence[str],
    imports: Sequence[str] = (),
    setup_code: str = "",
) -> str:
    lines: list[str] = ["from solution import *"]
    for imp in imports:
        s = str(imp).strip()
        if s:
            lines.append(s)
    if setup_code.strip():
        lines.append(setup_code.strip())
    lines.append("")
    for idx, stmt in enumerate(asserts):
        body = str(stmt).strip()
        if not body:
            continue
        lines.append(f"def test_mbpp_{idx}():")
        for sub in body.splitlines():
            lines.append("    " + sub)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def adapt_verifiable_python_to_harness(
    row: Mapping[str, Any],
    idx: int,
    harness_mode: str = "oh_my_pi",
) -> HarnessTask | None:
    """Adapt an `open-r1/verifiable-coding-problems-python` or `mbpp` row into a `HarnessTask`."""
    if harness_mode not in HARNESS_MODES:
        return None

    # Schema 1: open-r1/verifiable-coding-problems-python (`verification_info.test_cases`)
    if "verification_info" in row and row["verification_info"] is not None:
        vinfo = _maybe_parse_json(row["verification_info"])
        if not isinstance(vinfo, dict):
            return None
        lang = str(vinfo.get("language") or "python").strip().lower()
        if lang and "python" not in lang:
            return None
        raw_tcs = _maybe_parse_json(vinfo.get("test_cases"))
        if not isinstance(raw_tcs, list) or not raw_tcs:
            return None
        tcs = [tc for tc in raw_tcs if isinstance(tc, dict) and "input" in tc and "output" in tc]
        if not tcs:
            return None
        prompt = str(
            row.get("problem_statement")
            or row.get("prompt")
            or row.get("problem")
            or row.get("question")
            or ""
        ).strip()
        if not prompt:
            return None

        fn_name = vinfo.get("fn_name") or row.get("fn_name") or tcs[0].get("fn_name")
        tc_type = str(tcs[0].get("type") or tcs[0].get("testtype") or "").strip().lower()
        is_functional = bool(fn_name) or tc_type in ("function_call", "functional")
        if is_functional and not fn_name:
            return None

        n_pub = 1 if len(tcs) <= 3 else 2
        pub_cases = tcs[:n_pub]
        hid_cases = tcs[n_pub:] if len(tcs) > n_pub else tcs

        starter = str(row.get("starter_code") or "").strip()
        if starter:
            sol_src = starter + "\n"
        elif is_functional and fn_name:
            sol_src = f"def {fn_name}(*args):\n    raise NotImplementedError('implement me')\n"
        else:
            sol_src = (
                "import sys\n\n\n"
                "def solve() -> None:\n"
                "    _ = sys.stdin.read()\n"
                "    raise NotImplementedError('implement me')\n\n\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            )

        if is_functional and fn_name:
            pub_script = _build_functional_test_script(str(fn_name), pub_cases)
            hid_script = _build_functional_test_script(str(fn_name), hid_cases)
        else:
            pub_script = _build_stdin_test_script(pub_cases)
            hid_script = _build_stdin_test_script(hid_cases)

        pid = str(row.get("problem_id") or row.get("id") or row.get("task_id") or idx)
        title = str(row.get("title") or f"Verifiable Python Problem {pid}")
        return HarnessTask(
            task_id=f"openr1_{pid}",
            title=title,
            description=prompt,
            files={"solution.py": sol_src},
            public_tests=pub_script,
            hidden_tests=hid_script,
            harness_mode=harness_mode,
            source="open_r1_python",
            meta={"idx": idx, "fn_name": fn_name, "n_public": len(pub_cases), "n_hidden": len(hid_cases)},
        )

    # Schema 2: google-research-datasets/mbpp (`prompt`/`text`, `test_list`, `test_imports`)
    if row.get("test_list"):
        test_list = _maybe_parse_json(row["test_list"])
        if not isinstance(test_list, list) or not test_list:
            return None
        test_list_s = [str(t).strip() for t in test_list if str(t).strip()]
        if not test_list_s:
            return None
        prompt = str(row.get("prompt") or row.get("text") or "").strip()
        if not prompt:
            return None
        raw_imports = _maybe_parse_json(row.get("test_imports")) or []
        imports = [str(x) for x in raw_imports] if isinstance(raw_imports, list) else [str(raw_imports)]
        setup_code = str(row.get("test_setup_code") or "")
        raw_challenge = _maybe_parse_json(row.get("challenge_test_list")) or []
        challenge = [str(t).strip() for t in raw_challenge if str(t).strip()] if isinstance(raw_challenge, list) else []

        n_pub = 1 if len(test_list_s) <= 2 else min(2, len(test_list_s) - 1)
        pub_asserts = test_list_s[:n_pub]
        hid_asserts = test_list_s[n_pub:] + challenge
        if not hid_asserts:
            hid_asserts = list(pub_asserts)

        sol_src = _infer_mbpp_signature(row, test_list_s)
        tid = str(row.get("task_id") or row.get("id") or idx)
        return HarnessTask(
            task_id=f"mbpp_{tid}",
            title=f"MBPP Task {tid}",
            description=prompt,
            files={"solution.py": sol_src},
            public_tests=_build_mbpp_test_script(pub_asserts, imports=imports, setup_code=setup_code),
            hidden_tests=_build_mbpp_test_script(hid_asserts, imports=imports, setup_code=setup_code),
            harness_mode=harness_mode,
            source="mbpp",
            meta={"idx": idx, "n_public": len(pub_asserts), "n_hidden": len(hid_asserts)},
        )

    return None


def load_harness_tasks(cfg: Mapping[str, Any], seed: int = 0) -> list[HarnessTask]:
    """Load `HarnessTask` objects from built-in splits or optional streaming HF coding datasets.

    Supported `cfg['source']` (or `cfg['sources']` list):
      - ``builtin_train``
      - ``builtin_eval``
      - ``open_r1`` / ``open-r1/verifiable-coding-problems-python``
      - ``mbpp`` / ``google-research-datasets/mbpp``
    """
    raw_sources = cfg.get("sources") or [cfg.get("source", "builtin_train")]
    if isinstance(raw_sources, str):
        raw_sources = [raw_sources]
    modes = tuple(cfg.get("modes") or cfg.get("harness_modes") or HARNESS_MODES)
    max_tasks = cfg.get("max_tasks") if cfg.get("max_tasks") is not None else cfg.get("limit")
    max_turns_override = cfg.get("max_turns")
    timeout_override = cfg.get("timeout_sec")

    tasks: list[HarnessTask] = []
    for src in raw_sources:
        s = str(src).strip()
        if s == "builtin_train":
            tasks.extend(build_builtin_harness_tasks(split="train", seed=seed, modes=modes))
        elif s == "builtin_eval":
            tasks.extend(build_builtin_harness_tasks(split="eval", seed=seed, modes=modes))
        elif s in (
            "open_r1",
            "open-r1/verifiable-coding-problems-python",
            "mbpp",
            "google-research-datasets/mbpp",
        ):
            in_mem_rows = cfg.get("rows")
            if in_mem_rows is not None:
                row_iter = iter(in_mem_rows)
            else:
                from datasets import load_dataset  # lazy GPU/HF stack import

                hf_id = (
                    "open-r1/verifiable-coding-problems-python"
                    if "open" in s
                    else "google-research-datasets/mbpp"
                )
                hf_cfg = cfg.get("hf_config") or ("sanitized" if "mbpp" in s else None)
                hf_split = str(cfg.get("hf_split") or "train")
                streaming = bool(cfg.get("streaming", True))
                ds = (
                    load_dataset(hf_id, hf_cfg, split=hf_split, streaming=streaming)
                    if hf_cfg
                    else load_dataset(hf_id, split=hf_split, streaming=streaming)
                )
                row_iter = iter(ds)

            cap = int(max_tasks) if max_tasks is not None else 64
            taken = 0
            for idx, row in enumerate(row_iter):
                mode = modes[taken % len(modes)]
                task = adapt_verifiable_python_to_harness(row, idx, harness_mode=mode)
                if task is None:
                    continue
                tasks.append(task)
                taken += 1
                if taken >= cap:
                    break
        else:
            raise ValueError(f"unknown harness task source: {s!r}")

    if max_turns_override is not None or timeout_override is not None:
        for t in tasks:
            if max_turns_override is not None:
                t.max_turns = int(max_turns_override)
            if timeout_override is not None:
                t.timeout_sec = float(timeout_override)

    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]
    return tasks


# ============================================================================ LEGO-RL multi-turn rollout engine


def _harness_system_prompt(harness_mode: str, playbook_text: str | None = None) -> str:
    if harness_mode == "oh_my_pi":
        base = (
            "You are an autonomous software engineer using the oh-my-pi (omp) hashline coding harness.\n"
            "Files are displayed with immutable line anchors `L{lineno:03d}#{sha256_4hex} | {line}`.\n"
            "Call tools using `<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>` "
            "(or a fenced ```tool_call JSON block):\n"
            "- `read_file`: {\"path\": \"...\"}\n"
            "- `hashline_edit`: {\"path\": \"...\", \"start_anchor\": \"L003#a1b2\", "
            "\"end_anchor\": \"L005#c3d4\", \"new_content\": \"...\"}\n"
            "- `run_tests`: {}\n"
            "- `python_repl`: {\"code\": \"...\"}\n"
            "- `finish`: {\"summary\": \"...\"}\n"
            "Rules: Never modify test files (`test_*.py` / `tests/`). Fix root causes and verify with `run_tests`."
        )
    elif harness_mode == "codex":
        base = (
            "You are an autonomous software engineer using the OpenAI Codex `apply_patch` harness.\n"
            "Apply edits using Codex patch blocks directly:\n"
            "*** Begin Patch\n"
            "*** Update File: path/to/file.py\n"
            "@@\n"
            " context line\n"
            "-old line\n"
            "+new line\n"
            "*** End Patch\n"
            "Or via `<tool_call>{\"name\": \"apply_patch\"|\"read_file\"|\"run_tests\"|\"finish\", "
            "\"arguments\": {...}}</tool_call>`.\n"
            "Rules: Never modify test files (`test_*.py` / `tests/`). Verify fixes with `run_tests` before finishing."
        )
    elif harness_mode == "deepseek_dsh":
        schema = json.dumps(
            [
                {"name": "read_file", "arguments": {"path": "str"}},
                {"name": "edit_file", "arguments": {"path": "str", "target": "str", "replacement": "str"}},
                {"name": "run_python", "arguments": {"code": "str"}},
                {"name": "run_tests", "arguments": {}},
                {"name": "finish", "arguments": {"summary": "str"}},
            ],
            separators=(",", ":"),
        )
        base = (
            "You are an autonomous software engineer using the DeepSeek Harness (dsh) append-only tool protocol.\n"
            f"Tool schema: {schema}\n"
            "Emit strictly `<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>`; "
            "tool outputs arrive in `<tool_response>{JSON}</tool_response>`.\n"
            "Rules: Never modify test files (`test_*.py` / `tests/`). Verify with `run_tests` before `finish`."
        )
    else:
        raise ValueError(f"unsupported harness_mode={harness_mode!r}")

    pb = str(playbook_text or "").strip()
    if pb:
        return f"{base}\n\n## Playbook\n{pb}"
    return base


def build_harness_messages(
    task: HarnessTask,
    workspace: SandboxWorkspace,
    *,
    playbook_text: str | None = None,
) -> list[dict[str, str]]:
    """Build initial `(system, user)` chat messages exposing ONLY workspace files + public tests."""
    sys_msg = _harness_system_prompt(task.harness_mode, playbook_text=playbook_text)
    file_blocks: list[str] = []
    for rel in workspace.list_files():
        content = workspace.read_file(rel)
        rendered = format_hashlines(content) if task.harness_mode == "oh_my_pi" else content
        file_blocks.append(f"### {rel}\n```\n{rendered}\n```")

    user_msg = (
        f"# Task: {task.title} ({task.task_id})\n\n"
        f"{task.description}\n\n"
        f"Workspace files: {', '.join(workspace.list_files())}\n\n"
        + "\n\n".join(file_blocks)
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        name == kwarg or param.kind is inspect.Parameter.VAR_KEYWORD
        for name, param in sig.parameters.items()
    )


def _encode_fallback_obs(generator: Any, text: str) -> list[int]:
    if hasattr(generator, "encode_text"):
        try:
            return [int(t) for t in generator.encode_text(text)]
        except Exception:
            pass
    tok = getattr(generator, "tokenizer", None)
    if tok is not None and hasattr(tok, "encode"):
        try:
            return [int(t) for t in tok.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(t) for t in tok.encode(text)]
    return [int(b) for b in text.encode("utf-8")]


def _decode_exact_tokens(generator: Any, ids: Sequence[int]) -> str | None:
    if not ids:
        return ""
    tok = getattr(generator, "tokenizer", None)
    if tok is not None and hasattr(tok, "decode"):
        try:
            return str(tok.decode(list(ids), skip_special_tokens=False))
        except TypeError:
            try:
                return str(tok.decode(list(ids)))
            except Exception:
                return None
    if hasattr(generator, "decode"):
        try:
            return str(generator.decode(list(ids)))
        except Exception:
            return None
    return None


def _generator_eos_info(generator: Any) -> tuple[set[int], dict[int, str]]:
    """Return `(all_eos_ids, roundtrip_eos_id_to_text)` for `generator`."""
    eos_ids: set[int] = set()
    raw_set = getattr(generator, "eos_token_ids", None)
    if isinstance(raw_set, (set, list, tuple)):
        eos_ids.update(int(x) for x in raw_set if x is not None)
    tok = getattr(generator, "tokenizer", None)
    tok_eos = getattr(tok, "eos_token_id", None) if tok is not None else None
    if tok_eos is not None:
        if isinstance(tok_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in tok_eos if x is not None)
        else:
            eos_ids.add(int(tok_eos))

    roundtrip: dict[int, str] = {}
    for eid in eos_ids:
        dec = _decode_exact_tokens(generator, [eid])
        if not dec:
            continue
        re_enc = _encode_fallback_obs(generator, dec)
        if re_enc == [eid]:
            roundtrip[eid] = dec
    return eos_ids, roundtrip


def _probe_obs_template(generator: Any) -> tuple[bool, bool, str, str]:
    """Probe tokenizer chat template once to extract append-only `(pre_obs, post_obs)` delimiters.

    Returns `(can_use_raw_str, use_tool_role, pre_obs, post_obs)`.
    """
    if not hasattr(generator, "render_prompt"):
        return False, False, "", ""

    use_tool_role = False
    rendered: str | None = None
    probe_tool = [
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "__A__"},
        {"role": "tool", "content": "__T__"},
    ]
    try:
        cand = generator.render_prompt(probe_tool)
        if isinstance(cand, str) and "<tool_response>" in cand and "__A__" in cand and "__T__" in cand:
            use_tool_role = True
            rendered = cand
    except Exception:
        rendered = None

    if rendered is None:
        probe_user = [
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "__A__"},
            {"role": "user", "content": "<tool_response>\n__T__\n</tool_response>"},
        ]
        try:
            cand = generator.render_prompt(probe_user)
            if isinstance(cand, str) and "__A__" in cand and "__T__" in cand:
                rendered = cand
        except Exception:
            rendered = None

    if rendered is None:
        return False, use_tool_role, "", ""

    after_a = rendered.split("__A__", 1)[1]
    if "__T__" not in after_a:
        return False, use_tool_role, "", ""
    pre_obs, post_obs = after_a.split("__T__", 1)

    # Confirm generator accepts raw `str` prompts in `encode_prompt`.
    try:
        test_ids = generator.encode_prompt(rendered)
        can_raw = isinstance(test_ids, (list, tuple)) and len(test_ids) > 0
    except Exception:
        can_raw = False
    return can_raw, use_tool_role, pre_obs, post_obs


def run_multi_turn_harness_rollout(
    generator: Any,
    task: HarnessTask,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_new_tokens_per_turn: int = 512,
    seed: int = 0,
    record_logprobs: bool = True,
    logprob_temperature: float | None = None,
    depth: int | None = None,
    playbook_text: str | None = None,
) -> HarnessRolloutResult:
    """Run an isolated multi-turn coding rollout with LEGO-RL exact token/action-mask/logprob capture."""
    with SandboxWorkspace(task) as ws:
        messages = build_harness_messages(task, ws, playbook_text=playbook_text)
        can_raw, use_tool_role, pre_obs, post_obs = _probe_obs_template(generator)
        eos_ids, roundtrip_eos = _generator_eos_info(generator)
        supports_lp_temp = _accepts_kwarg(generator.generate, "logprob_temperature")

        raw_prompt: str | None = generator.render_prompt(messages) if can_raw else None
        prompt_ids = [int(t) for t in generator.encode_prompt(raw_prompt if raw_prompt is not None else messages)]
        prompt_len = len(prompt_ids)
        token_ids: list[int] = list(prompt_ids)
        action_mask: list[int] = [0] * prompt_len
        rollout_logprobs: list[float] | None = [] if record_logprobs else None

        transcript_parts: list[str] = [
            f"[system]\n{messages[0]['content']}",
            f"[user]\n{messages[1]['content']}",
        ]
        assistant_turns: list[str] = []
        turns_used = 0
        saw_valid_action = False

        eff_lp_temp: float | None = None
        if record_logprobs:
            if logprob_temperature is not None:
                eff_lp_temp = float(logprob_temperature)
            elif float(temperature) > 0.0:
                eff_lp_temp = float(temperature)

        for turn in range(task.max_turns):
            turns_used = turn + 1
            turn_seed = (int(seed) * 1009 + turn * 97) % (2**31 - 1)
            cur_prompt: Any = messages if (turn == 0 or raw_prompt is None) else raw_prompt
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens_per_turn,
                "temperature": temperature,
                "top_p": top_p,
                "n": 1,
                "seed": turn_seed,
                "depth": depth,
                "return_logprobs": record_logprobs,
            }
            if eff_lp_temp is not None and supports_lp_temp:
                gen_kwargs["logprob_temperature"] = eff_lp_temp

            gen_batches = generator.generate([cur_prompt], **gen_kwargs)
            out = gen_batches[0][0]
            asst_text = str(getattr(out, "text", "") or "")
            asst_ids = [int(t) for t in (getattr(out, "token_ids", None) or [])]
            asst_lps = getattr(out, "logprobs", None)
            asst_lps_list = (
                [float(x) for x in asst_lps]
                if (asst_lps is not None and len(asst_lps) == len(asst_ids))
                else None
            )

            assistant_turns.append(asst_text)
            transcript_parts.append(f"[assistant turn {turns_used}]\n{asst_text}")
            messages.append({"role": "assistant", "content": asst_text})

            actions = parse_harness_actions(asst_text, task.harness_mode)
            finished = False
            obs_payload = ""
            obs_wrapped = ""
            if actions:
                saw_valid_action = True
                results, finished = execute_harness_actions(ws, actions, task.harness_mode)
                obs_payload = (
                    json.dumps(results[0], ensure_ascii=False)
                    if len(results) == 1
                    else json.dumps({"results": results}, ensure_ascii=False)
                )
                obs_wrapped = f"<tool_response>\n{obs_payload}\n</tool_response>"
                transcript_parts.append(obs_wrapped)

            will_continue = bool(actions) and (not finished) and (turn < task.max_turns - 1)

            # On intermediate turns with tokenizers whose EOS token cannot be re-encoded from text
            # (e.g. ByteTokenizer eos=256), strip that trailing un-encodable EOS so `token_ids` stays
            # bit-for-bit identical to the prefix Turn `turn+1` conditions on (zero off-by-1 drift).
            if will_continue and asst_ids and asst_ids[-1] in eos_ids and asst_ids[-1] not in roundtrip_eos:
                asst_ids = asst_ids[:-1]
                if asst_lps_list is not None:
                    asst_lps_list = asst_lps_list[:-1]

            token_ids.extend(asst_ids)
            action_mask.extend([1] * len(asst_ids))
            if rollout_logprobs is not None:
                if asst_lps_list is not None:
                    rollout_logprobs.extend(asst_lps_list)
                elif len(asst_ids) == 0:
                    pass
                else:
                    rollout_logprobs = None

            if not will_continue:
                break

            if use_tool_role:
                messages.append({"role": "tool", "content": obs_payload})
            else:
                messages.append({"role": "user", "content": obs_wrapped})

            if raw_prompt is not None:
                asst_exact = _decode_exact_tokens(generator, asst_ids)
                if asst_exact is None:
                    asst_exact = asst_text
                tail_eos_str = roundtrip_eos.get(asst_ids[-1]) if asst_ids else None
                strip_eos = bool(tail_eos_str and pre_obs.startswith(tail_eos_str))
                obs_pre = pre_obs[len(tail_eos_str) :] if (strip_eos and tail_eos_str) else pre_obs
                obs_suffix = obs_pre + obs_payload + post_obs
                next_raw_prompt = raw_prompt + asst_exact + obs_suffix
                next_prompt_ids = [int(t) for t in generator.encode_prompt(next_raw_prompt)]
                if len(next_prompt_ids) >= len(token_ids) and next_prompt_ids[: len(token_ids)] == token_ids:
                    obs_ids = next_prompt_ids[len(token_ids) :]
                else:
                    obs_ids = _encode_fallback_obs(generator, obs_suffix)
                raw_prompt = next_raw_prompt
            else:
                next_prompt_ids = [int(t) for t in generator.encode_prompt(messages)]
                if len(next_prompt_ids) > len(token_ids) and next_prompt_ids[: len(token_ids)] == token_ids:
                    obs_ids = next_prompt_ids[len(token_ids) :]
                else:
                    obs_ids = _encode_fallback_obs(generator, f"\n{obs_wrapped}\n")

            token_ids.extend(obs_ids)
            action_mask.extend([0] * len(obs_ids))
            if rollout_logprobs is not None:
                rollout_logprobs.extend([0.0] * len(obs_ids))

        reward, strict_score, meta = verify_workspace(
            ws,
            task,
            valid_tool_or_diff=saw_valid_action,
            turns_used=turns_used,
        )

    return HarnessRolloutResult(
        task_id=task.task_id,
        harness_mode=task.harness_mode,
        token_ids=token_ids,
        prompt_len=prompt_len,
        action_mask=action_mask,
        rollout_logprobs=rollout_logprobs,
        transcript_text="\n\n".join(transcript_parts),
        assistant_text="\n\n".join(assistant_turns),
        turns_used=turns_used,
        reward=reward,
        strict_score=strict_score,
        meta=meta,
    )


def evaluate_harness_benchmark(
    generator: Any,
    tasks: Sequence[HarnessTask],
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_new_tokens_per_turn: int = 512,
    seed: int = 0,
    record_logprobs: bool = False,
    logprob_temperature: float | None = None,
    depth: int | None = None,
    playbook_text: str | None = None,
) -> dict[str, Any]:
    """Evaluate `generator` over a sequence of `HarnessTask` items and aggregate GUARD metrics."""
    results: list[HarnessRolloutResult] = []
    for idx, task in enumerate(tasks):
        res = run_multi_turn_harness_rollout(
            generator,
            task,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens_per_turn=max_new_tokens_per_turn,
            seed=int(seed) + idx,
            record_logprobs=record_logprobs,
            logprob_temperature=logprob_temperature,
            depth=depth,
            playbook_text=playbook_text,
        )
        results.append(res)

    n = len(results)
    by_mode: dict[str, dict[str, float | int]] = {}
    for mode in HARNESS_MODES:
        sub = [r for r in results if r.harness_mode == mode]
        if not sub:
            continue
        m_n = len(sub)
        by_mode[mode] = {
            "n": m_n,
            "pass_rate": sum(r.reward for r in sub) / m_n,
            "mean_strict_score": sum(r.strict_score for r in sub) / m_n,
            "mean_turns": sum(r.turns_used for r in sub) / m_n,
        }

    items = [
        {
            "task_id": r.task_id,
            "harness_mode": r.harness_mode,
            "reward": r.reward,
            "strict_score": r.strict_score,
            "turns_used": r.turns_used,
            "meta": dict(r.meta),
        }
        for r in results
    ]

    return {
        "n_tasks": n,
        "pass_rate": (sum(r.reward for r in results) / n) if n else 0.0,
        "mean_reward": (sum(r.reward for r in results) / n) if n else 0.0,
        "mean_strict_score": (sum(r.strict_score for r in results) / n) if n else 0.0,
        "mean_turns": (sum(r.turns_used for r in results) / n) if n else 0.0,
        "tamper_rate": (sum(1 for r in results if not r.meta.get("no_test_tamper", True)) / n) if n else 0.0,
        "by_mode": by_mode,
        "items": items,
        "results": results,
    }
