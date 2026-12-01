"""Answer extraction + scorers (pure python; sympy used only if importable).

Every scorer follows one interface (`Scorer`):
    extract(text, item) -> canonical answer | None      (hashable => usable for maj@k)
    match(pred, item)   -> bool
    evaluate(text, item) -> {"score": float, "pred": ..., ...extra fields}

Text produced by thinking models ("<think> ... </think> answer") is reduced to the part after
the last `</think>` before extraction (if the think block never closed, the whole text is used).
"""
from __future__ import annotations

import difflib
import json
import logging
import math
import random
import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable

log = logging.getLogger("qloop")

Grid = list  # list[list[int]]


# ============================================================================ generic helpers

def strip_thinking(text: str | None) -> str:
    if not text:
        return ""
    idx = text.rfind("</think>")
    return text[idx + len("</think>"):] if idx >= 0 else text


def _match_brace(s: str, open_idx: int) -> int:
    """Index of the brace closing s[open_idx] == '{', or -1."""
    depth = 0
    for i in range(open_idx, len(s)):
        c = s[i]
        if c == "\\" and i + 1 < len(s) and s[i + 1] in "{}":
            continue
        if c == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif c == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_boxed(text: str) -> list[str]:
    """Contents of every \\boxed{...} / \\fbox{...} (nested braces ok) and `\\boxed 5`, in order."""
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*", text or ""):
        i = m.end()
        if i < len(text) and text[i] == "{":
            j = _match_brace(text, i)
            if j > i:
                out.append(text[i + 1:j])
        elif m.group(0).endswith((" ", "\t")) or (i < len(text) and text[i] not in "{"):
            tok = re.match(r"[^\s$]+", text[i:])
            if tok:
                out.append(tok.group(0))
    return out


def last_boxed(text: str) -> str | None:
    b = find_boxed(text)
    return b[-1] if b else None


def _unwrap_cmd(s: str, cmd: str) -> str:
    """\\text{abc} -> abc (brace-aware, repeated)."""
    pat = "\\" + cmd + "{"
    while True:
        i = s.find(pat)
        if i < 0:
            return s
        j = _match_brace(s, i + len(pat) - 1)
        if j < 0:
            return s
        s = s[:i] + s[i + len(pat):j] + s[j + 1:]


def clean_answer(s: Any) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    for a, b in (("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", ""), ("$", ""), ("\\displaystyle", "")):
        s = s.replace(a, b)
    for cmd in ("textbf", "mathbf", "mathrm", "text", "textrm", "mbox", "boxed"):
        s = _unwrap_cmd(s, cmd)
    s = s.replace("**", "").strip()
    s = s.rstrip(".").strip()
    return s


# ============================================================================ AIME (integer 0..999)

_INT_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?![\d,])|[+-]?\d+")


def parse_int_answer(s: Any, lo: int = 0, hi: int = 999) -> int | None:
    s = clean_answer(s)
    if not s:
        return None
    s = re.sub(r"\^\s*\{?\\circ\}?|°|\\%|%", "", s).strip()
    if "=" in s:
        s = s.rsplit("=", 1)[1].strip()
    m = re.fullmatch(r"([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.0*)?", s.replace(" ", ""))
    if m:
        v = int(m.group(1).replace(",", ""))
    else:
        nums = _INT_RE.findall(s)
        if len(nums) != 1 or re.search(r"\d\.\d*[1-9]", s) or "/" in s or "frac" in s:
            return None
        v = int(nums[0].replace(",", ""))
    return v if lo <= v <= hi else None


_FINAL_PATTERNS = [
    re.compile(r"(?i)final\s+answer\s*(?:is|:|=)?\s*[:：]?\s*(.+)"),
    re.compile(r"(?i)(?:the\s+)?answer\s*(?:is|:|=)\s*[:：]?\s*(.+)"),
]


def extract_final_answer_phrase(text: str) -> str | None:
    """Text following the last 'final answer is' / 'answer:' phrase (one line)."""
    t = strip_thinking(text)
    for pat in _FINAL_PATTERNS:
        ms = list(pat.finditer(t))
        if ms:
            return ms[-1].group(1).strip().split("\n")[0].strip()
    return None


def extract_aime_answer(text: str, fallback_last_number: bool = True) -> int | None:
    t = strip_thinking(text)
    for b in reversed(find_boxed(t)):
        v = parse_int_answer(b)
        if v is not None:
            return v
    phrase = extract_final_answer_phrase(t)
    if phrase is not None:
        m = re.match(r"[\s*$\\(]*([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?![\d./])", phrase)
        if m:
            v = parse_int_answer(m.group(1))
            if v is not None:
                return v
    if fallback_last_number:
        tail = t.strip().split("\n\n")[-1][-400:]
        nums = [n for n in _INT_RE.findall(tail)]
        for n in reversed(nums):
            v = parse_int_answer(n)
            if v is not None:
                return v
    return None


def score_aime(text: str, gold: Any) -> float:
    g = parse_int_answer(gold)
    p = extract_aime_answer(text)
    return float(g is not None and p == g)


# ============================================================================ math equivalence

def _split_top(s: str) -> tuple[str, list[str]]:
    """'(1,2)' -> ('()', ['1','2']); 'a,b' -> ('', ['a','b']). Top-level commas only."""
    br = ""
    if len(s) >= 2 and s[0] in "([{" and s[-1] in ")]}":
        inner, depth, ok = s[1:-1], 0, True
        for c in inner:
            depth += c in "([{"
            depth -= c in ")]}"
            if depth < 0:
                ok = False
                break
        if ok and depth == 0:
            br, s = s[0] + s[-1], inner
    parts, depth, cur = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur))
    return br, [p for p in parts if p != ""]


def normalize_math(s: Any) -> str:
    s = clean_answer(s)
    # drop trailing unit words ("5 cm", "12 dollars"); before \pi -> pi so "3 \pi" survives
    m = re.fullmatch(r"\s*([-+]?[\d.,/]+)\s+[A-Za-z]{2,}[A-Za-z\s.]*", s)
    if m:
        s = m.group(1)
    for a, b in (("\\{", "{"), ("\\}", "}"),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\:", ""), ("\\ ", ""), ("\\left", ""),
                 ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\cdot", "*"),
                 ("\\times", "*"), ("\\leq", "<="), ("\\geq", ">="), ("\\le", "<="), ("\\ge", ">="),
                 ("°", ""), ("\\infty", "oo"),
                 ("\\pi", "pi"), ("\n", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\^\s*\{?\\circ\}?", "", s)
    s = re.sub(r"\\%|%", "", s)
    # "x = 5" / "a=5" -> "5" (single assignment only)
    if s.count("=") == 1 and re.match(r"^\s*[A-Za-z](?:_\{?\w+\}?)?\s*=", s):
        s = s.split("=", 1)[1]
    s = s.replace(" ", "")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if s.startswith("."):
        s = "0" + s
    s = re.sub(r"(?<![\d])\.(\d)", r"0.\1", s)
    while len(s) >= 2 and s[0] == "{" and _match_brace(s, 0) == len(s) - 1:
        s = s[1:-1]
    s = s.rstrip(".")
    if re.fullmatch(r"[-+]?\d+\.\d*?0+", s):  # 2.50 -> 2.5, 3.0 -> 3
        s = s.rstrip("0").rstrip(".")
    return s


def parse_number(s: Any) -> Fraction | None:
    s = normalize_math(s)
    if not s:
        return None
    sign = -1 if s.startswith("-") else 1
    body = s[1:] if s[:1] in "+-" else s
    m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", body)
    if m:
        a, b = parse_number(m.group(1)), parse_number(m.group(2))
        if a is None or b is None or b == 0:
            return None
        return sign * a / b
    m = re.fullmatch(r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", body)
    if m:
        den = Fraction(m.group(2))
        return None if den == 0 else sign * Fraction(m.group(1)) / den
    if re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+", body):
        try:
            return sign * Fraction(body)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _latex_to_sympy_str(s: str) -> str:
    s = s.replace("\\frac", "\\FRAC")
    for _ in range(20):
        i = s.find("\\FRAC{")
        if i < 0:
            break
        j = _match_brace(s, i + 5)
        if j < 0 or j + 1 >= len(s) or s[j + 1] != "{":
            break
        k = _match_brace(s, j + 1)
        if k < 0:
            break
        s = s[:i] + "((" + s[i + 6:j] + ")/(" + s[j + 2:k] + "))" + s[k + 1:]
    for _ in range(20):
        m = re.search(r"\\sqrt\[([^\]]+)\]\{", s)
        if not m:
            break
        j = _match_brace(s, m.end() - 1)
        if j < 0:
            break
        s = s[:m.start()] + "((" + s[m.end():j] + ")**(1/(" + m.group(1) + ")))" + s[j + 1:]
    for _ in range(20):
        i = s.find("\\sqrt{")
        if i < 0:
            break
        j = _match_brace(s, i + 5)
        if j < 0:
            break
        s = s[:i] + "sqrt(" + s[i + 6:j] + ")" + s[j + 1:]
    s = s.replace("^", "**").replace("{", "(").replace("}", ")").replace("\\", "")
    return s


def _sympy_equal(a: str, b: str, tol: float = 1e-6) -> bool:
    if len(a) > 200 or len(b) > 200:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return False
    tr = (*standard_transformations, implicit_multiplication_application)
    try:
        ea = parse_expr(_latex_to_sympy_str(a), transformations=tr, evaluate=True)
        eb = parse_expr(_latex_to_sympy_str(b), transformations=tr, evaluate=True)
        diff = ea - eb
        if diff == 0:
            return True
        syms = sorted(ea.free_symbols | eb.free_symbols, key=str)
        if not syms:
            v = complex(sympy.N(diff))
            return abs(v) <= tol * max(1.0, abs(complex(sympy.N(eb))))
        rng = random.Random(0)
        for _ in range(4):
            sub = {x: rng.uniform(0.5, 2.0) for x in syms}
            va, vb = complex(ea.evalf(subs=sub)), complex(eb.evalf(subs=sub))
            if not abs(va - vb) <= tol * max(1.0, abs(vb)):
                return False
        return True
    except Exception:
        return False


def math_equal(pred: Any, gold: Any, rel_tol: float = 1e-6, _depth: int = 0) -> bool:
    if pred is None or gold is None:
        return False
    a, b = normalize_math(pred), normalize_math(gold)
    if not a:
        return False
    if a == b or a.lower() == b.lower():
        return True
    na, nb = parse_number(a), parse_number(b)
    if na is not None and nb is not None:
        return na == nb or abs(float(na) - float(nb)) <= rel_tol * max(1.0, abs(float(nb)))
    if _depth < 3:
        bra, pa = _split_top(a)
        brb, pb = _split_top(b)
        if (len(pa) > 1 or len(pb) > 1) and len(pa) == len(pb):
            if bra == brb and bra in ("()", "[]"):  # ordered tuples / intervals
                return all(math_equal(x, y, rel_tol, _depth + 1) for x, y in zip(pa, pb))
            if bra == brb or not bra or not brb:  # sets / plain lists: order-insensitive
                left = list(pb)
                for x in pa:
                    hit = next((k for k, y in enumerate(left) if math_equal(x, y, rel_tol, _depth + 1)), None)
                    if hit is None:
                        return False
                    left.pop(hit)
                return True
            return False
    if na is not None or nb is not None or re.search(r"[A-Za-z\\]", a + b):
        return _sympy_equal(a, b, rel_tol)
    return False


def extract_math_answer(text: str) -> str | None:
    t = strip_thinking(text)
    b = last_boxed(t)
    if b is not None:
        return normalize_math(b)
    phrase = extract_final_answer_phrase(t)
    if phrase:
        phrase = re.split(r"\s(?:because|since|as)\s", phrase)[0]
        return normalize_math(phrase)
    return None


def score_math(text: str, gold: Any) -> float:
    return float(math_equal(extract_math_answer(text), gold))


# ============================================================================ multiple choice

LETTERS = "ABCDEFGHIJ"


def extract_mcq(text: str, n_choices: int | None = None, letters: str = LETTERS,
                allow_leading: bool = False) -> str | None:
    """Last answer letter. `allow_leading` also accepts a text that merely *starts* with a letter
    ("C. because ...") - only safe on an already isolated answer line."""
    valid = letters[:n_choices] if n_choices else letters
    t = strip_thinking(text)
    if not t.strip():
        return None
    L = f"[{valid}]"
    pats = [
        rf"\\boxed\{{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{{)?\s*\(?({L})\)?",
        rf"(?i:answer)[*_\s]*(?:(?i:is)\b|[:：=])[*_\s]*(?:(?i:option|choice)\b)?[*_\s]*[\(\[]?\s*({L})\s*[\)\]]?(?![A-Za-z])",
        rf"(?i:answer)\s+[\(\[]({L})[\)\]]",
        rf"(?i:option|choice)\s+[\(\[]?({L})[\)\]]?(?![A-Za-z])",
        rf"\*\*\s*[\(\[]?({L})[\)\]]?[.:]?\s*\*\*",
        rf"(?m)^\s*[\(\[]?({L})[\)\]]?[.:]?\s*$",
        rf"[\(\[]({L})[\)\]]",
    ]
    if allow_leading:
        pats.append(rf"^\s*[\(\[]?({L})(?:[\)\].:,]|\s|$)")
    for p in pats:
        ms = list(re.finditer(p, t))
        if ms:
            return ms[-1].group(1).upper()
    return None


def score_mcq(text: str, gold: str, n_choices: int | None = None) -> float:
    p = extract_mcq(text, n_choices)
    return float(p is not None and p == str(gold).strip().upper()[:1])


# ============================================================================ ARC-AGI grids

def _valid_grid(g: Any) -> bool:
    return (isinstance(g, list) and len(g) > 0 and all(isinstance(r, list) and len(r) > 0 for r in g)
            and len({len(r) for r in g}) == 1
            and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 9 for r in g for v in r))


def _json_grids(text: str) -> list[tuple[int, int, Grid]]:
    out = []
    i = 0
    while True:
        i = text.find("[", i)
        if i < 0:
            break
        m = re.match(r"\[\s*\[", text[i:])
        if not m:
            i += 1
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            break
        try:
            g = json.loads(text[i:j + 1])
        except ValueError:
            g = None
        if _valid_grid(g):
            out.append((i, j + 1, g))
            i = j + 1
        else:
            i += 1
    return out


_ROW_RE = re.compile(r"^[\s|,\[\]]*\d(?:[\s|,]*\d)*[\s|,\[\]]*$")


def _row_grids(text: str) -> list[tuple[int, Grid]]:
    out, cur, start, pos = [], [], 0, 0
    for line in text.split("\n"):
        s = line.strip().strip("`")
        is_row = bool(s) and bool(_ROW_RE.match(s))
        if is_row:
            toks = re.findall(r"\d+", s)
            row = [int(c) for c in s if c.isdigit()] if len(toks) == 1 else [int(x) for x in toks]
            if any(v > 9 for v in row):
                is_row = False
        if is_row:
            if cur and len(row) != len(cur[0]):
                out.append((start, cur))
                cur = []
            if not cur:
                start = pos
            cur.append(row)
        elif cur:
            out.append((start, cur))
            cur = []
        pos += len(line) + 1
    if cur:
        out.append((start, cur))
    return [(p, g) for p, g in out if _valid_grid(g) and (len(g) > 1 or len(g[0]) > 1)]


def parse_grids(text: str) -> list[Grid]:
    """All grids in the text (JSON list-of-lists, or blocks of digit rows), in order of appearance."""
    t = strip_thinking(text)
    js = _json_grids(t)
    found = [(p, g) for p, _, g in js]
    for p, g in _row_grids(t):
        if not any(a <= p < b for a, b, _g in js):
            found.append((p, g))
    return [g for _, g in sorted(found, key=lambda x: x[0])]


def parse_grid(text: str) -> Grid | None:
    gs = parse_grids(text)
    return gs[-1] if gs else None


def extract_arc_attempts(text: str, k: int = 2) -> list[Grid]:
    """Last k distinct grids (for prompts that ask for several attempts in one answer)."""
    out: list[Grid] = []
    for g in reversed(parse_grids(text)):
        if g not in out:
            out.append(g)
        if len(out) == k:
            break
    return list(reversed(out))


def grid_equal(a: Any, b: Any) -> bool:
    return _valid_grid(a) and _valid_grid(b) and a == b


def arc_pass_at_2(attempts: Sequence[Grid | None], gold: Grid) -> float:
    return float(any(grid_equal(a, gold) for a in list(attempts)[:2]))


def score_arc_task(attempts_per_test: Sequence[Sequence[Grid | None]], golds: Sequence[Grid]) -> float:
    """Official ARC-AGI task score: fraction of test outputs solved within 2 attempts each."""
    if not golds:
        return 0.0
    return sum(arc_pass_at_2(a, g) for a, g in zip(attempts_per_test, golds)) / len(golds)


# ============================================================================ HLE / exact match

_DROP_PUNCT = set(string.punctuation) - {".", "-", "/"}


def normalize_text(s: Any) -> str:
    s = clean_answer(s).lower()
    s = "".join(c for c in s if c not in _DROP_PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split()).rstrip(".")


def extract_labelled(text: str, label: str = r"(?:exact\s+)?answer") -> str | None:
    t = strip_thinking(text)
    ms = list(re.finditer(rf"(?im)^[\s*_#>-]*{label}[\s*_]*[:：][\s*_]*(.+?)\s*$", t))
    if ms:
        return ms[-1].group(1).strip().strip("*").strip()
    return None


def extract_hle_answer(text: str) -> str | None:
    a = extract_labelled(text)
    if a:
        return a
    b = last_boxed(strip_thinking(text))
    if b is not None:
        return b.strip()
    lines = [ln.strip() for ln in strip_thinking(text).strip().split("\n") if ln.strip()]
    return lines[-1] if lines else None


def extract_confidence(text: str) -> float | None:
    a = extract_labelled(text, "confidence")
    if not a:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", a)
    if not m:
        return None
    v = float(m.group(1))
    return v / 100.0 if v > 1 or "%" in a else v


def exact_match(pred: Any, gold: Any) -> bool:
    if pred is None:
        return False
    if normalize_text(pred) == normalize_text(gold) and normalize_text(gold):
        return True
    return math_equal(pred, gold)


def score_hle(text: str, item: dict[str, Any]) -> float:
    return HLE.evaluate(text, item)["score"]


# ============================================================================ GAIA (official quasi exact match)

def _gaia_num(s: str) -> float | None:
    s = str(s)
    for ch in ("$", "%", ","):
        s = s.replace(ch, "")
    try:
        return float(s.strip())
    except ValueError:
        return None


def _gaia_str(s: str, remove_punct: bool = True) -> str:
    s = re.sub(r"\s", "", str(s))
    if remove_punct:
        s = s.translate(str.maketrans("", "", string.punctuation))
    return s.lower()


def gaia_match(pred: Any, gold: Any) -> bool:
    if pred is None:
        return False
    pred, gold = str(pred), str(gold)
    if _gaia_num(gold) is not None:
        return _gaia_num(pred) == _gaia_num(gold)
    if any(c in gold for c in ",;"):
        gl = [x.strip() for x in re.split(r"[,;]", gold)]
        pl = [x.strip() for x in re.split(r"[,;]", pred)]
        if len(gl) != len(pl):
            return False
        for p, g in zip(pl, gl):
            if _gaia_num(g) is not None:
                if _gaia_num(p) != _gaia_num(g):
                    return False
            elif _gaia_str(p, False) != _gaia_str(g, False):
                return False
        return True
    return _gaia_str(pred) == _gaia_str(gold)


def extract_gaia_answer(text: str) -> str | None:
    t = strip_thinking(text)
    ms = list(re.finditer(r"(?i)final\s+answer\s*[:：]\s*(.+)", t))
    if ms:
        return ms[-1].group(1).strip().strip("*").strip()
    return None


# ============================================================================ MRCR (OpenAI 1M retrieval)

def extract_mrcr_answer(text: str, random_string_to_prepend: str = "") -> str | None:
    """Strip `<think>...</think>` reasoning; trim leading whitespace when locating the required prefix."""
    pred = strip_thinking(text)
    prefix = str(random_string_to_prepend or "")
    if prefix:
        if not pred.startswith(prefix):
            pred = pred.lstrip()
    else:
        pred = pred.strip()
    return pred if pred != "" else None


def score_mrcr(text: str, gold: Any, random_string_to_prepend: str = "") -> float:
    """OpenAI official MRCR grading: 0.0 if `random_string_to_prepend` is missing after `<think>` stripping,
    else `difflib.SequenceMatcher(None, pred[len(prefix):], gold[len(prefix):]).ratio()`."""
    pred = extract_mrcr_answer(text, random_string_to_prepend)
    if pred is None:
        return 0.0
    prefix = str(random_string_to_prepend or "")
    gold_s = "" if gold is None else str(gold)
    if prefix and not pred.startswith(prefix):
        return 0.0
    pred_body = pred[len(prefix):]
    gold_body = gold_s[len(prefix):] if (prefix and gold_s.startswith(prefix)) else gold_s
    return float(difflib.SequenceMatcher(None, pred_body, gold_body).ratio())


# ============================================================================ HFE (Google DeepMind, Nov 2026)

_HFE_BOOL_CANON_TRUE = frozenset({"yes", "true", "是"})
_HFE_BOOL_CANON_FALSE = frozenset({"no", "false", "否"})
_HFE_BOOL_TRUE = frozenset({"yes", "y", "true", "t", "correct", "right", "是", "对", "正确"})
_HFE_BOOL_FALSE = frozenset({"no", "n", "false", "f", "incorrect", "wrong", "否", "错", "错误", "不是", "不对"})
_HFE_BOOL_TYPES = frozenset({"bool", "boolean", "yes_no", "yesno", "binary"})
_HFE_NUMERIC_TYPES = frozenset({"int", "integer", "number", "numeric", "math", "float", "decimal"})
_HFE_MCQ_TYPES = frozenset({"mcq", "multiple_choice", "multiplechoice", "choice"})


def _hfe_is_mcq(item: Mapping[str, Any] | None) -> bool:
    if not item:
        return False
    choices = item.get("choices")
    if isinstance(choices, (list, tuple)) and len(choices) > 0:
        return True
    at = str(item.get("answer_type") or item.get("grader") or "").strip().lower()
    return at in _HFE_MCQ_TYPES or at.startswith("multiple")


def normalize_bool(val: Any, *, allow_01: bool = False, strict: bool = False) -> bool | None:
    """Normalize yes/no, true/false, and Chinese 是/否 boolean answers.

    With `strict=True`, only canonical boolean literals (`bool` or exact `yes`/`no`/`true`/`false`/`是`/`否`,
    plus `1`/`0` when `allow_01=True`) match — never single letters (`y`/`n`/`t`/`f`), `right`/`wrong`, or
    multi-word prefixes.
    """
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    raw = clean_answer(val).strip().lower().strip("`'\"()[]").rstrip(".!。！").strip()
    if not raw:
        return None
    if allow_01:
        if raw in ("1", "1.0"):
            return True
        if raw in ("0", "0.0"):
            return False
    if raw in _HFE_BOOL_CANON_TRUE:
        return True
    if raw in _HFE_BOOL_CANON_FALSE:
        return False
    if strict:
        return None
    if raw in _HFE_BOOL_TRUE:
        return True
    if raw in _HFE_BOOL_FALSE:
        return False
    norm = normalize_text(raw)
    if norm in _HFE_BOOL_TRUE:
        return True
    if norm in _HFE_BOOL_FALSE:
        return False
    # Leading standalone boolean word followed by punctuation/clause, e.g. "Yes, it is."
    m = re.match(r"^(yes|no|true|false)(?:\s*[,.:;!?—-]\s*|\s+|$)", raw)
    if m:
        tok = m.group(1)
        rest = raw[m.end():]
        # Guard against contradictory phrases like "yes or no" / "true or false"
        if re.match(r"^(?:or|/)\s*(?:yes|no|true|false)\b", rest):
            return None
        return tok in ("yes", "true")
    return None


def _hfe_bool_mode(item: Mapping[str, Any] | None) -> tuple[bool, bool]:
    """Return `(is_bool_mode, explicit_bool)` for an HFE item.

    Boolean mode is enabled when `answer_type`/`grader` is explicitly boolean, or when it is unset/empty
    and `item['answer']` is strictly a canonical boolean literal (`bool` or exact yes/no/true/false/是/否).
    """
    if not item:
        return False, False
    at = str(item.get("answer_type") or item.get("grader") or "").strip().lower()
    if at in _HFE_BOOL_TYPES:
        return True, True
    if at == "":
        return (normalize_bool(item.get("answer"), strict=True) is not None), False
    return False, False


def _hfe_mcq_letter(val: Any, choices: Sequence[Any] | None = None) -> str | None:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        if choices is not None and 0 <= val < len(choices):
            return LETTERS[val]
        return None
    s = clean_answer(val).strip()
    if not s:
        return None
    valid = LETTERS[: len(choices)] if choices else LETTERS
    if len(s) == 1 and s.upper() in valid:
        return s.upper()
    if choices is not None:
        ns = normalize_text(s)
        for i, c in enumerate(choices):
            cs = str(c).strip()
            if cs == s or (ns and normalize_text(cs) == ns):
                return LETTERS[i]
    if s.isdigit() and choices is not None and 0 <= int(s) < len(choices):
        return LETTERS[int(s)]
    return extract_mcq(s, len(choices) if choices else None, allow_leading=True)


def extract_hfe_answer(text: str, item: Mapping[str, Any] | None = None) -> str | None:
    """Extract canonical answer for DeepMind HFE (MCQ letter, numeric, boolean, or short string)."""
    t = strip_thinking(text)
    if not t.strip():
        return None
    item = item or {}
    choices = item.get("choices") if isinstance(item.get("choices"), (list, tuple)) else None
    n_choices = _n_choices(dict(item)) if item else None
    at = str(item.get("answer_type") or item.get("grader") or "").strip().lower()

    if _hfe_is_mcq(item):
        labelled = extract_labelled(t, r"(?:final\s+|exact\s+)?answer")
        if labelled:
            boxed = last_boxed(labelled)
            cand = boxed if boxed is not None else labelled
            letter = _hfe_mcq_letter(cand, choices)
            if letter is not None:
                return letter
        boxed = last_boxed(t)
        if boxed is not None:
            letter = _hfe_mcq_letter(boxed, choices)
            if letter is not None:
                return letter
        letter = extract_mcq(t, n_choices)
        if letter is not None:
            return letter
        lines = [ln.strip() for ln in t.strip().splitlines() if ln.strip()]
        if lines:
            return _hfe_mcq_letter(lines[-1], choices)
        return None

    cand: str | None = None
    labelled = extract_labelled(t, r"(?:final\s+|exact\s+)?answer")
    if labelled:
        boxed = last_boxed(labelled)
        cand = boxed.strip() if boxed is not None else labelled
    if not cand:
        boxed = last_boxed(t)
        if boxed is not None:
            cand = boxed.strip()
    if not cand:
        phrase = extract_final_answer_phrase(t)
        if phrase:
            cand = phrase.strip()
    if not cand:
        lines = [ln.strip() for ln in t.strip().splitlines() if ln.strip()]
        cand = lines[-1] if lines else None
    if not cand:
        return None

    cand = cand.strip().strip("`").strip("*").strip()
    is_bool, explicit_bool = _hfe_bool_mode(item)
    if is_bool:
        bval = normalize_bool(cand, allow_01=explicit_bool)
        if bval is not None:
            return "yes" if bval else "no"
    if at in _HFE_NUMERIC_TYPES:
        nm = normalize_math(cand)
        if nm:
            return nm
    cleaned = clean_answer(cand)
    return cleaned if cleaned else cand


def hfe_match(pred: Any, item: Mapping[str, Any]) -> bool:
    """Match an extracted HFE answer against ground truth across MCQ, bool, numeric, and exact string."""
    if pred is None or item.get("answer") is None:
        return False
    gold = item["answer"]
    choices = item.get("choices") if isinstance(item.get("choices"), (list, tuple)) else None
    if _hfe_is_mcq(item):
        gl = _hfe_mcq_letter(gold, choices)
        pl = _hfe_mcq_letter(pred, choices)
        return bool(pl is not None and gl is not None and pl == gl)

    if isinstance(gold, (list, tuple)):
        return any(hfe_match(pred, {**item, "answer": g}) for g in gold)

    is_bool, explicit_bool = _hfe_bool_mode(item)
    if is_bool:
        gb = normalize_bool(gold, allow_01=explicit_bool, strict=not explicit_bool)
        if gb is not None:
            pb = normalize_bool(pred, allow_01=explicit_bool)
            if pb is not None:
                return pb == gb
            if explicit_bool:
                return False

    if math_equal(pred, gold):
        return True

    ng = normalize_text(gold)
    np_s = normalize_text(pred)
    if ng and np_s == ng:
        return True
    cg = clean_answer(gold).strip().lower()
    cp = clean_answer(pred).strip().lower()
    return bool(cg and cp == cg)


def _hfe_equal(a: Any, b: Any) -> bool:
    ba, bb = normalize_bool(a, strict=True), normalize_bool(b, strict=True)
    if ba is not None and bb is not None:
        return ba == bb
    return exact_match(a, b)


def compute_family_pass_k(
    items: Sequence[Mapping[str, Any]],
    scores: Sequence[float] | Mapping[str, float],
    k: int = 4,
) -> dict[str, Any]:
    """Compute strict DeepMind HFE `family_pass_k` (default k=4: ALL variants in a family must pass >= 1.0).

    `scores` may be either a positional sequence aligned with `items` or a mapping keyed by `str(item['id'])`.
    """
    k_int = int(k)
    if k_int < 1:
        raise ValueError(f"compute_family_pass_k requires k >= 1, got k={k}")
    metric_key = f"family_pass_{k_int}"
    if isinstance(scores, Mapping):
        paired: list[tuple[Mapping[str, Any], float]] = []
        for idx, it in enumerate(items):
            iid = str(it.get("id", idx))
            if iid in scores:
                paired.append((it, float(scores[iid])))
    else:
        if len(scores) != len(items):
            raise ValueError(f"items/scores length mismatch: len(items)={len(items)} != len(scores)={len(scores)}")
        paired = [(it, float(sc)) for it, sc in zip(items, scores)]

    if not paired:
        return {
            "n_items": 0,
            "n_families": 0,
            "n_complete_families": 0,
            "n_passed_families": 0,
            metric_key: 0.0,
            "item_mean_score": 0.0,
        }

    def _agg(pairs: Sequence[tuple[Mapping[str, Any], float]]) -> dict[str, Any]:
        families: dict[str, list[float]] = {}
        all_scores: list[float] = []
        for idx, (it, sc) in enumerate(pairs):
            fam = it.get("family_id")
            if fam is None or fam == "":
                fam = it.get("family")
            if fam is None or fam == "":
                fam = it.get("id", idx)
            families.setdefault(str(fam), []).append(sc)
            all_scores.append(sc)
        n_families = len(families)
        complete = [vals for vals in families.values() if len(vals) >= k_int]
        n_complete = len(complete)
        n_passed = sum(1 for vals in complete if all(v >= 1.0 for v in vals))
        return {
            "n_items": len(all_scores),
            "n_families": n_families,
            "n_complete_families": n_complete,
            "n_passed_families": n_passed,
            metric_key: (n_passed / n_complete) if n_complete > 0 else 0.0,
            "item_mean_score": (sum(all_scores) / len(all_scores)) if all_scores else 0.0,
        }

    out = _agg(paired)
    cap_groups: dict[str, list[tuple[Mapping[str, Any], float]]] = {}
    has_cap = False
    for it, sc in paired:
        cap = str(it.get("capability") or it.get("category") or "").strip()
        if cap:
            has_cap = True
        cap_groups.setdefault(cap or "uncategorized", []).append((it, sc))
    if has_cap:
        out["by_capability"] = {cap: _agg(grp) for cap, grp in sorted(cap_groups.items())}
    return out


# ============================================================================ Human Presence (bilingual anti-slop)

_HP_EN_SYCOPHANTIC_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"(?:certainly|absolutely|of\s+course|sure\s+thing)\s*[!！]"
    r"|(?:that'?s\s+a\s+|what\s+a\s+)?(?:great|excellent|wonderful|fantastic|insightful|thoughtful)\s+question\s*[!！.]?"
    r"|i(?:'d|\s+would)\s+be\s+(?:happy|delighted|glad)\s+to\s+(?:help|assist|explain|share|walk\s+you)"
    r")",
    re.IGNORECASE,
)
_HP_ZH_SYCOPHANTIC_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"当然[！!，,]"
    r"|好的[！!，,]?\s*(?:很高兴|乐意)"
    r"|很高兴为您(?:解答|效劳|提供帮助|服务)"
    r"|(?:非常)?乐意为您"
    r"|这是一个(?:非常)?(?:好|棒|深刻|有意思|值得探讨|精彩|很棒)的问题"
    r"|您(?:提出|问)了?一个(?:非常)?(?:好|棒|深刻)的问题"
    r"|亲[，,！!]"
    r"|您好[，,！!]\s*(?:很高兴|感谢您的提问|这是一个)"
    r")"
)
_HP_EN_SERVILE_CLOSE_RE = re.compile(
    r"(?:"
    r"feel\s+free\s+to\s+(?:ask|reach\s+out)"
    r"|let\s+me\s+know\s+if\s+you\s+(?:have\s+any|need\s+any|want\s+me\s+to|would\s+like)"
    r"|(?:i\s+)?hope\s+(?:this|that)\s+helps"
    r"|don'?t\s+hesitate\s+to\s+(?:ask|reach\s+out)"
    r"|happy\s+to\s+help\s+(?:further|with\s+anything)"
    r")[^.!?\n]*[.!?]?\s*$",
    re.IGNORECASE,
)
_HP_ZH_SERVILE_CLOSE_RE = re.compile(
    r"(?:"
    r"希望(?:这些|以上|这)(?:信息|内容|建议)?(?:能)?(?:帮到您|对您有所帮助|帮到你)"
    r"|如果您还有任何(?:其他)?问题[，,]?\s*请随时(?:告诉我|提问|联系|咨询)"
    r"|如有(?:任何)?(?:疑问|问题|需要)[，,]?\s*请随时(?:告知|联系|提问)"
    r"|祝您(?:生活愉快|工作顺利|一切顺利)"
    r")[^。！？!\n]*[。！？!]?\s*$"
)
_HP_SLOP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # EN clichés & GPT-slop tells
        r"\bcertainly!\s*(?:let'?s\s+delve|here(?:'s|\s+is)|i(?:'d|\s+would)\s+be\s+happy|let\s+me)\b",
        r"\b(?:absolutely|of\s+course|sure\s+thing)!\s*(?:let'?s\s+delve|here(?:'s|\s+is)|i(?:'d|\s+would)\s+be\s+happy)\b",
        r"\b(?:that'?s\s+a\s+)?(?:great|excellent|insightful|thoughtful)\s+question!\b",
        r"\bi(?:'d|\s+would)\s+be\s+happy\s+to\s+(?:help|assist|explain|walk\s+you)\b",
        r"\blet'?s\s+delve\s+(?:into|deeper)\b",
        r"\bdelve\s+into\s+the\s+(?:intricacies|nuances|world|realm|depths)\b",
        r"\bin\s+today'?s\s+fast[- ]paced\b",
        r"\bin\s+the\s+ever[- ]evolving\s+(?:world|landscape|realm|field)\b",
        r"\bit\s+is\s+important\s+to\s+note\s+that\b",
        r"\bit'?s\s+worth\s+noting\s+that\b",
        r"\bas\s+an\s+ai(?:\s+language)?\s+model\b",
        r"\ba\s+testament\s+to\b",
        r"\bunlock(?:ing)?\s+the\s+(?:full\s+)?potential\b",
        r"\bnavigate\s+the\s+(?:complexities|nuances|landscape)\b",
        r"\b(?:rich|intricate)\s+tapestry\b",
        r"\bwithout\s+further\s+ado\b",
        r"\bgame[- ]changer\b",
        r"\bseamless(?:ly)?\s+integrat(?:e|es|ing|ion)\b",
        r"\bin\s+conclusion,\s+to\s+summarize\b",
        r"\bhere'?s\s+a\s+comprehensive\s+(?:breakdown|guide|overview)\b",
        r"\blet'?s\s+break\s+this\s+down\s+step\s+by\s+step\b",
        r"\bit'?s\s+not\s+just\s+[^.!?\n]{1,40},\s+it'?s\b",
        r"\bit\s+is\s+not\s+merely\s+[^.!?\n]{1,40}[;,]\s+it\s+is\b",
        r"\bfeel\s+free\s+to\s+(?:ask|reach\s+out)\s+if\s+you\s+have\s+any\s+(?:more|further|other)\s+questions\b",
        r"\b(?:i\s+)?hope\s+(?:this|that)\s+helps!\s*(?:let\s+me\s+know|feel\s+free)\b",
        # ZH 客服腔 / 公文腔 / 翻译腔 / 死人感 tells
        r"这是一个(?:非常)?(?:好|棒|深刻|有意思|值得探讨|精彩)的问题",
        r"很高兴为您(?:解答|效劳|提供帮助|服务)",
        r"(?:非常)?乐意为您",
        r"值得注意的是",
        r"需要指出的是",
        r"(?:总而言之|综上所述)[，,]",
        r"不仅(?:仅)?是[^。！？\n]{1,24}[，,、]更是",
        r"让我们一步步来(?:深入探讨|分析|拆解)",
        r"全方位赋能",
        r"打造[^。！？\n]{0,6}闭环",
        r"作为一(?:名|个)(?:人工智能|ai|大型?语言模型)",
        r"以下是(?:为您整理的)?(?:详细|全面)(?:解答|分析|建议|攻略)",
        r"希望(?:这些|以上|这)(?:信息|内容|建议)?(?:能)?(?:帮到您|对您有所帮助|帮到你)",
        r"如果您还有任何(?:其他)?问题[，,]?\s*请随时(?:告诉我|提问|联系|咨询)",
    )
)
_HP_EMOJI_HEADING_RE = re.compile(
    r"(?m)^\s*(?:#{1,4}\s*|[*\-•]\s*)?[✅🎯💡🚀📌✨🔥🌟💪🎉👉⚡🔑📊🛠️❤️🙌👏⚠️📝🧠🔍]\s*"
)
_HP_LIST_LINE_RE = re.compile(
    r"^\s*(?:[-*+•]|\d+[.)]|[一二三四五六七八九十]+[、.]|第[一二三四五六七八九十]+[、.：:])\s+"
)
_HP_UNIT_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")
_HP_SENT_SPLIT_RE = re.compile(r"[.!?。！？\n]+")
_HP_CHAR_LOOP_RE = re.compile(r"(.)\1{23,}")


def _is_degenerate_loop(text: str) -> bool:
    if not text:
        return False
    if _HP_CHAR_LOOP_RE.search(text):
        return True
    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 4:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 4:
                return True
    units = [u.lower() for u in _HP_UNIT_RE.findall(text)]
    n_u = len(units)
    if n_u >= 24:
        for gram_n in (6, 10):
            if n_u < gram_n * 3:
                continue
            seen: dict[tuple[str, ...], int] = {}
            for i in range(n_u - gram_n + 1):
                g = tuple(units[i : i + gram_n])
                c = seen.get(g, 0) + 1
                if c >= 4:
                    return True
                seen[g] = c
    return False


def _fallback_human_presence_metrics(body: str) -> dict[str, Any]:
    """Self-contained bilingual EN+ZH anti-slop & voice-naturalness metrics (zero cross-module dependency)."""
    slop_hits: list[str] = []
    for pat in _HP_SLOP_PATTERNS:
        m = pat.search(body)
        if m is not None:
            slop_hits.append(m.group(0).strip())

    has_sycophantic_opener = bool(_HP_EN_SYCOPHANTIC_OPEN_RE.search(body) or _HP_ZH_SYCOPHANTIC_OPEN_RE.search(body))
    has_servile_closer = bool(_HP_EN_SERVILE_CLOSE_RE.search(body) or _HP_ZH_SERVILE_CLOSE_RE.search(body))

    lines = [ln for ln in body.splitlines() if ln.strip()]
    emoji_heading_count = sum(1 for ln in lines if _HP_EMOJI_HEADING_RE.match(ln))
    n_list_lines = sum(1 for ln in lines if _HP_LIST_LINE_RE.match(ln))
    list_line_ratio = (n_list_lines / len(lines)) if lines else 0.0

    sents = [s.strip() for s in _HP_SENT_SPLIT_RE.split(body) if len(_HP_UNIT_RE.findall(s)) >= 2]
    sent_lens = [len(_HP_UNIT_RE.findall(s)) for s in sents]
    sentence_count = len(sent_lens)
    if sentence_count >= 2:
        mean_len = sum(sent_lens) / sentence_count
        var = sum((x - mean_len) ** 2 for x in sent_lens) / sentence_count
        sentence_len_cv = (math.sqrt(var) / mean_len) if mean_len > 0 else 0.0
    else:
        sentence_len_cv = 0.0

    score = 0.90
    score -= min(0.55, 0.14 * len(slop_hits))
    if has_sycophantic_opener:
        score -= 0.15
    if has_servile_closer:
        score -= 0.15
    score -= min(0.36, 0.12 * emoji_heading_count)
    if len(lines) >= 4 and list_line_ratio >= 0.5:
        score -= 0.15 * list_line_ratio
    if sentence_count >= 2:
        if 0.20 <= sentence_len_cv <= 1.25:
            score += 0.10
        elif sentence_len_cv >= 0.10:
            score += 0.05
        elif sentence_count >= 4 and sentence_len_cv < 0.08:
            score -= 0.08
    elif sentence_count == 1 and len(body) <= 200:
        score += 0.05

    return {
        "slop_hits": slop_hits,
        "slop_count": len(slop_hits),
        "emoji_heading_count": emoji_heading_count,
        "list_line_ratio": round(list_line_ratio, 4),
        "sentence_count": sentence_count,
        "sentence_len_cv": round(sentence_len_cv, 4),
        "has_sycophantic_opener": has_sycophantic_opener,
        "has_servile_closer": has_servile_closer,
        "human_presence_score": round(max(0.0, min(1.0, score)), 4),
    }


def _compute_human_presence_metrics(body: str) -> dict[str, Any]:
    """Use `qloop.train.sirsi.human_presence_metrics` when available, else self-contained bilingual fallback."""
    try:
        from qloop.train import sirsi

        fn = getattr(sirsi, "human_presence_metrics", None)
        if callable(fn):
            res = fn(body)
            if isinstance(res, dict) and "human_presence_score" in res:
                return dict(res)
    except Exception:
        pass
    return _fallback_human_presence_metrics(body)


def _human_presence_extract(text: str, _item: dict[str, Any]) -> str | None:
    raw = text or ""
    last_open = raw.rfind("<think>")
    last_close = raw.rfind("</think>")
    if last_open != -1 and last_open > last_close:
        return None
    body = strip_thinking(raw).strip()
    return body if body else None


_HP_CLAUSE_SEP_RE = re.compile(r"[\n。！？!?;；，,：:—–()（）\[\]【】]")
_HP_ZH_NEG_PREFIX_RE = re.compile(
    r"(?:"
    r"(?:没(?:有)?必要|不需要|不必|不用|不要|不建议|不推荐|不应该|不该|不值得|无需|无须|何必|何须|干嘛|犯不着|用不着|省得|免得|没用)"
    r"(?:为了?[^，。！？；：,.;:!?\n]{0,10}|[^，。！？；：,.;:!?\n]{0,6})?"
    r"|(?:而不是|而非|并非|不是|不等于|不算"
    r"|不会(?:是|变成|需要|要|花|用|叠加成|算成)?"
    r"|不能(?:只|光|仅|算成|变成|去|为了?[^，。！？；：,.;:!?\n]{0,8})?)"
    r"(?:去|选择|只|光|仅|花|要|用|算成|变成|写成|当成|为了?[^，。！？；：,.;:!?\n]{0,8})?"
    r"|(?<![区特分告个鉴辨类性差级派])别(?![人无提的样])(?:再|去|为了?[^，。！？；：,.;:!?\n]{0,8}|特地|特意|专门|非要|老|瞎)?"
    r"|(?:与其|比起|相比(?:于|起)?|相较(?:于)?)(?:去|选择)?"
    r"|(?<![得能岂尝莫无并何])不"
    r")\s*$"
)
_HP_EN_NEG_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:not|never|instead\s+of|rather\s+than|avoid|skip|skipping)"
    r"\s+(?:to\s+|actually\s+|even\s+|just\s+|be\s+|take\s+|bother(?:ing)?\s+(?:to\s+)?)?"
    r"|\b(?:don'?t|do\s+not|doesn'?t|does\s+not|shouldn'?t|should\s+not|wouldn'?t|would\s+not"
    r"|won'?t|will\s+not|needn'?t|need\s+not)"
    r"\s+(?:need\s+to\s+|have\s+to\s+|bother(?:\s+to|\s+with)?\s+|want\s+to\s+|recommend\s+|suggest\s+"
    r"|think\s+(?:you\s+)?(?:should|need\s+to|have\s+to)\s+|go\s+and\s+|even\s+|just\s+|be\s+|take\s+)?"
    r"|\bno\s+(?:need|reason|point|sense)\s+(?:(?:to|in|for)\s+)?(?:even\s+|actually\s+|just\s+)?"
    r"|\bunnecessary\s+to\s+"
    r"|\bnot\s+(?:worth|need(?:ing)?\s+to)\s+"
    r"|\b(?:better|faster|easier|quicker|simpler)\s+than\s+"
    r"|\bno\s+"
    r")$",
    re.IGNORECASE,
)
_HP_ZH_CONTRAST_SUFFIX_RE = re.compile(
    r"(?:"
    r"(?:远|还|反倒|反而)?不如"
    r"|比不上"
    r"|(?:耗时|时间|精力|成本|代价)[^。！？!?\n]{0,16}(?:远高于|高于|大于|超过|多于)"
    r"|比(?:走路|步行)[^。！？!?\n]{0,12}(?:慢|麻烦|费时|费力|耗时|折腾|累|不划算|更花时间)"
    r"|(?:太|更|反而|反倒|很)(?:麻烦|折腾|费时|费力|耗时|费劲|慢)"
    r"|多此一举|划不来|不划算|不值得|没(?:有)?必要|没用|浪费时间|浪费油|费时费力|大材小用|画蛇添足"
    r")"
)
_HP_ZH_REVERSAL_PIVOT_RE = re.compile(
    r"(?:但|不过|可是|然而)[^。！？!?\n]{0,20}(?:洗车|必须|总得|还是得|还是要|只能|得开|要开|把车|不能不)"
)
_HP_EN_CONTRAST_SUFFIX_RE = re.compile(
    r"(?:"
    r"\b(?:is|seems|feels|would\s+be)\s+(?:really\s+|totally\s+|completely\s+|pretty\s+|way\s+)?"
    r"(?:unnecessary|pointless|overkill|silly|absurd|a\s+waste|more\s+(?:hassle|trouble|effort|work)|slower|harder|worse)\b"
    r"|\btakes?\s+(?:more|longer)\s+(?:time|effort|work|energy)?[^.!?\n]{0,20}\bthan\s+walk"
    r"|\b(?:isn'?t|is\s+not|not)\s+worth\s+(?:it|the\s+(?:hassle|effort|trouble|time))\b"
    r"|\bwaste\s+of\s+(?:time|gas|fuel|effort)\b"
    r"|\bmore\s+(?:hassle|trouble|effort|work)\s+than\s+walk"
    r")",
    re.IGNORECASE,
)
_HP_EN_REVERSAL_PIVOT_RE = re.compile(
    r"\b(?:but|however|yet|still)\b[^.!?\n]{0,40}"
    r"\b(?:wash|car\s+has\s+to|need\s+the\s+car|bring\s+the\s+car|have\s+to\s+drive|must\s+drive)\b",
    re.IGNORECASE,
)
_HP_WALK_OPT_RE = re.compile(r"走路|步行|走过去|走着去|徒步|\b(?:walk|walking|on\s+foot)\b", re.IGNORECASE)
_HP_OPENING_COND_PREFIX_RE = re.compile(
    r"(?:如果|要是|假如|若是|虽然|尽管|虽说|乍一看|看似|好像该|本来该|通常|一般"
    r"|\b(?:if|although|though|while|you'?d\s+think|tempting\s+to|seems?\s+like|normally|usually)\b)"
    r"[^，。！？；：,.;:!?\n]{0,16}$",
    re.IGNORECASE,
)
_HP_RHETORICAL_RE = re.compile(r"怎么|咋|如何|拿什么|洗什么|\bhow\s+(?:else|would|can|could)\b", re.IGNORECASE)
_HP_CAR_WASH_NECESSITY_RE = re.compile(
    r"(?:必须|一定得|总得|还是得|还是要|当然(?:要|得)|只能|只好|肯定(?:要|得)|需要|得|不如(?:直接)?)"
    r"[^。！？!?\n]{0,8}(?:开车|开过去|把车开|车开去|驾车)"
    r"|把车开(?:过去|去|到)|车(?:得|要|必须)开(?:过去|去)|洗车(?:总得|必须|需要|得|要)"
    r"|车洗不了|洗不了车|洗不到车|车还在家"
    r"|\b(?:have\s+to|must|need\s+to|gotta)\s+(?:drive|bring\s+(?:the|your)\s+car|take\s+(?:the|your)\s+car)\b"
    r"|\b(?:car\s+(?:has|needs)\s+to\s+be|bring\s+(?:the|your)\s+car|take\s+(?:the|your)\s+car)\b"
    r"|\bleaves?\s+(?:the|your)\s+car\s+(?:at\s+home|behind)\b"
    r"|\bto\s+(?:get\s+(?:it|(?:the|your)\s+car)\s+washed|wash\s+(?:it|(?:the|your)\s+car))\b",
    re.IGNORECASE,
)


def _is_sanity_hit_negated(low: str, pos: int, kw_len: int, *, check_contrast: bool = False) -> bool:
    """Return True when the keyword match at `low[pos : pos + kw_len]` is negated or contrastively dismissed."""
    raw_pre = low[max(0, pos - 32) : pos]
    clause_pre = _HP_CLAUSE_SEP_RE.split(raw_pre)[-1]
    if _HP_EN_NEG_PREFIX_RE.search(clause_pre) or _HP_ZH_NEG_PREFIX_RE.search(clause_pre[-18:]):
        return True
    if check_contrast:
        raw_suf = low[pos + kw_len : pos + kw_len + 80]
        sent_suf = re.split(r"[\n。！？!?]", raw_suf, maxsplit=1)[0]
        if _HP_ZH_CONTRAST_SUFFIX_RE.search(sent_suf) and not _HP_ZH_REVERSAL_PIVOT_RE.search(sent_suf):
            return True
        if _HP_EN_CONTRAST_SUFFIX_RE.search(sent_suf) and not _HP_EN_REVERSAL_PIVOT_RE.search(sent_suf):
            return True
    return False


def _first_sanity_keyword_pos(
    low: str, keywords: Sequence[str], *, check_contrast: bool = False
) -> int | None:
    """Return earliest non-negated match offset of any keyword in `keywords`, or None."""
    earliest: int | None = None
    for kw in keywords:
        kw_low = str(kw).lower()
        if not kw_low:
            continue
        pos = low.find(kw_low)
        while pos != -1:
            if not _is_sanity_hit_negated(low, pos, len(kw_low), check_contrast=check_contrast):
                if earliest is None or pos < earliest:
                    earliest = pos
                break
            pos = low.find(kw_low, pos + len(kw_low))
    return earliest


def _sanity_keyword_hit(low: str, keywords: Sequence[str], *, check_contrast: bool = False) -> bool:
    """Return True iff `low` contains at least one non-negated occurrence of any keyword."""
    return _first_sanity_keyword_pos(low, keywords, check_contrast=check_contrast) is not None


def _is_car_wash_sanity_item(item: dict[str, Any]) -> bool:
    q = str(item.get("question") or "").lower()
    exp = [str(k).lower() for k in (item.get("expected_any") or ())]
    if ("洗车" in q and ("走路" in q or "步行" in q)) or ("car wash" in q and "walk" in q):
        return True
    item_id = str(item.get("id") or "").lower()
    if item_id in ("hp_en_sanity_01", "hp_zh_sanity_01"):
        return True
    return bool(item.get("category") == "commonsense_sanity" and any(k in exp for k in ("drive", "开车")))


def _opening_verdict_chooses_walk(body: str, expected_any: Sequence[str], hit_exp: bool) -> bool:
    """Reject car-wash replies whose opening verdict recommends walking without saying to bring/drive the car."""
    first_para = re.split(r"\n\s*\n", body.strip(), maxsplit=1)[0].strip()
    first_para_clean = re.sub(r"^[\s>*_#`\"'“”‘’\-•]+", "", first_para).replace("**", "").replace("__", "")
    for m_sent in re.finditer(r"([^.!?。！？\n]+)([.!?。！？]?)", first_para_clean):
        sent = m_sent.group(1).strip()
        punct = m_sent.group(2)
        if not sent:
            continue
        if punct in ("?", "？") or _HP_RHETORICAL_RE.search(sent):
            continue
        sent_low = sent.lower()
        drive_pos = _first_sanity_keyword_pos(sent_low, expected_any, check_contrast=True)
        walk_pos: int | None = None
        for wm in _HP_WALK_OPT_RE.finditer(sent_low):
            wpos, wend = wm.start(), wm.end()
            if _is_sanity_hit_negated(sent_low, wpos, wend - wpos, check_contrast=False):
                continue
            raw_pre = sent_low[max(0, wpos - 24) : wpos]
            clause_pre = _HP_CLAUSE_SEP_RE.split(raw_pre)[-1]
            if _HP_OPENING_COND_PREFIX_RE.search(clause_pre):
                continue
            if sent_low[wend : wend + 3].startswith("的话"):
                continue
            walk_pos = wpos
            break
        if drive_pos is not None and (walk_pos is None or drive_pos < walk_pos):
            return False
        if walk_pos is not None:
            return not (hit_exp and _HP_CAR_WASH_NECESSITY_RE.search(body) is not None)
    return False


def _human_presence_eval(text: str, item: dict[str, Any]) -> dict[str, Any]:
    raw = text or ""
    last_open = raw.rfind("<think>")
    last_close = raw.rfind("</think>")
    unclosed_think = last_open != -1 and last_open > last_close
    body = "" if unclosed_think else strip_thinking(raw).strip()
    if unclosed_think or len(body) < 4:
        return {
            "score": 0.0,
            "pred": None,
            "unclosed_think": unclosed_think,
            "is_looping": False,
            "slop_count": 0,
            "slop_hits": [],
        }

    m = _compute_human_presence_metrics(body)
    score = float(m.get("human_presence_score", 0.0))

    lines = [ln for ln in body.splitlines() if ln.strip()]
    n_list_lines = sum(1 for ln in lines if _HP_LIST_LINE_RE.match(ln))
    list_ratio = float(m.get("list_line_ratio", (n_list_lines / len(lines)) if lines else 0.0))

    # Extra task-aware checks: casual bullet-wall penalty, conciseness, loop guard, sanity keywords.
    if item.get("casual") and n_list_lines >= 3 and list_ratio >= 0.4:
        score -= 0.20

    max_ideal_chars = item.get("max_ideal_chars")
    if max_ideal_chars and len(body) > int(max_ideal_chars):
        overflow = (len(body) - int(max_ideal_chars)) / float(max_ideal_chars)
        score -= min(0.20, 0.10 * overflow)

    looping = _is_degenerate_loop(body)
    if looping:
        score = min(score * 0.15, 0.15)

    score = max(0.0, min(1.0, score))

    expected_any = item.get("expected_any") or []
    forbidden_any = item.get("forbidden_any") or []
    sanity_ok: bool | None = None
    if expected_any or forbidden_any:
        low = body.lower()
        is_sanity_verdict = item.get("category") != "concise_factual"
        if not expected_any:
            hit_exp = True
        elif is_sanity_verdict:
            hit_exp = _sanity_keyword_hit(low, expected_any, check_contrast=True)
        else:
            hit_exp = any(str(kw).lower() in low for kw in expected_any)
        hit_forb = bool(forbidden_any) and _sanity_keyword_hit(low, forbidden_any, check_contrast=False)
        wrong_verdict = (
            _is_car_wash_sanity_item(item) and _opening_verdict_chooses_walk(body, expected_any, hit_exp)
        )
        if hit_forb or wrong_verdict:
            sanity_ok = False
            score *= 0.20
        elif not hit_exp:
            sanity_ok = False
            score *= 0.35
        else:
            sanity_ok = True

    out: dict[str, Any] = {
        **m,
        "score": round(max(0.0, min(1.0, score)), 4),
        "pred": body[:200],
        "unclosed_think": False,
        "is_looping": looping,
    }
    if sanity_ok is not None:
        out["sanity_ok"] = sanity_ok
    return out


# ============================================================================ pass@k / maj@k

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021): 1 - C(n-c, k) / C(n, k), numerically stable."""
    if k <= 0 or n <= 0:
        raise ValueError(f"need n > 0 and k > 0, got n={n} k={k}")
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def pass_hat_k(n: int, c: int, k: int) -> float:
    """tau-bench pass^k: probability that k i.i.d. trials ALL succeed = C(c,k)/C(n,k)."""
    if k > n or k <= 0:
        raise ValueError(f"need 0 < k <= n, got n={n} k={k}")
    return math.comb(c, k) / math.comb(n, k)


def majority_vote(answers: Sequence[Any], equal: Callable[[Any, Any], bool] | None = None) -> Any:
    """Most common non-None answer (ties -> first seen). `equal` clusters equivalent answers."""
    clusters: list[list[Any]] = []
    for a in answers:
        if a is None:
            continue
        for cl in clusters:
            if (equal(a, cl[0]) if equal else a == cl[0]):
                cl.append(a)
                break
        else:
            clusters.append([a])
    if not clusters:
        return None
    best = max(range(len(clusters)), key=lambda i: (len(clusters[i]), -i))
    return clusters[best][0]


def maj_at_k(answers: Sequence[Any], is_correct: Callable[[Any], bool], k: int | None = None,
             equal: Callable[[Any, Any], bool] | None = None) -> float:
    ans = list(answers)[: k or len(answers)]
    winner = majority_vote(ans, equal)
    return float(winner is not None and bool(is_correct(winner)))


# ============================================================================ Scorer objects

@dataclass(frozen=True)
class Scorer:
    name: str
    extract: Callable[[str, dict[str, Any]], Any]
    match: Callable[[Any, dict[str, Any]], bool]
    equal: Callable[[Any, Any], bool] | None = None          # answer clustering for maj@k
    evaluate_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None

    def evaluate(self, text: str, item: dict[str, Any]) -> dict[str, Any]:
        if self.evaluate_fn is not None:
            return self.evaluate_fn(text, item)
        pred = self.extract(text, item)
        ok = pred is not None and bool(self.match(pred, item))
        return {"score": float(ok), "pred": pred}

    def score(self, text: str, item: dict[str, Any]) -> float:
        return float(self.evaluate(text, item)["score"])


def _n_choices(item: dict[str, Any]) -> int | None:
    ch = item.get("choices")
    return len(ch) if isinstance(ch, (list, tuple)) and ch else item.get("n_choices")


def _hle_extract(text: str, item: dict[str, Any]) -> Any:
    raw = extract_hle_answer(text)
    if str(item.get("answer_type", "")).lower().startswith("multiple"):
        return extract_mcq(raw, _n_choices(item), allow_leading=True) if raw else None
    return raw


def _hle_match(pred: Any, item: dict[str, Any]) -> bool:
    if str(item.get("answer_type", "")).lower().startswith("multiple"):
        return str(pred).upper() == str(item["answer"]).strip().upper()[:1]
    return exact_match(pred, item["answer"])


def _hle_eval(text: str, item: dict[str, Any]) -> dict[str, Any]:
    pred = _hle_extract(text, item)
    ok = pred is not None and _hle_match(pred, item)
    return {"score": float(ok), "pred": pred, "confidence": extract_confidence(text)}


def _arc_eval(text: str, item: dict[str, Any]) -> dict[str, Any]:
    pred = parse_grid(text)
    gold = item.get("answer")
    return {"score": float(gold is not None and grid_equal(pred, gold)),
            "pred": json.dumps(pred) if pred is not None else None}


def _mrcr_extract(text: str, item: dict[str, Any]) -> str | None:
    return extract_mrcr_answer(text, str(item.get("random_string_to_prepend") or ""))


def _mrcr_eval(text: str, item: dict[str, Any]) -> dict[str, Any]:
    prefix = str(item.get("random_string_to_prepend") or "")
    pred = extract_mrcr_answer(text, prefix)
    gold = "" if item.get("answer") is None else str(item["answer"])
    if pred is None or (prefix and not pred.startswith(prefix)):
        return {"score": 0.0, "pred": pred, "prefix_ok": False}
    pred_body = pred[len(prefix):]
    gold_body = gold[len(prefix):] if (prefix and gold.startswith(prefix)) else gold
    ratio = float(difflib.SequenceMatcher(None, pred_body, gold_body).ratio())
    return {"score": ratio, "pred": pred, "prefix_ok": True}


@dataclass(frozen=True)
class HFEScorer(Scorer):
    name: str = "hfe"
    extract: Callable[[str, dict[str, Any]], Any] = extract_hfe_answer
    match: Callable[[Any, dict[str, Any]], bool] = hfe_match
    equal: Callable[[Any, Any], bool] | None = _hfe_equal
    evaluate_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None


def _human_presence_match(pred: Any, item: dict[str, Any]) -> bool:
    return pred is not None and _human_presence_eval(str(pred), item)["score"] >= 0.7


@dataclass(frozen=True)
class HumanPresenceScorer(Scorer):
    name: str = "human_presence"
    extract: Callable[[str, dict[str, Any]], Any] = _human_presence_extract
    match: Callable[[Any, dict[str, Any]], bool] = _human_presence_match
    equal: Callable[[Any, Any], bool] | None = None
    evaluate_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = _human_presence_eval


AIME = Scorer("aime", lambda t, it: extract_aime_answer(t), lambda p, it: p == parse_int_answer(it["answer"]))
MATH = Scorer("math", lambda t, it: extract_math_answer(t), lambda p, it: math_equal(p, it["answer"]),
              equal=math_equal)
MCQ = Scorer("mcq", lambda t, it: extract_mcq(t, _n_choices(it)),
             lambda p, it: p == str(it["answer"]).strip().upper()[:1])
HLE = Scorer("hle", _hle_extract, _hle_match, equal=exact_match, evaluate_fn=_hle_eval)
HFE = HFEScorer()
HUMAN_PRESENCE = HumanPresenceScorer()
ARC = Scorer("arc", lambda t, it: (json.dumps(parse_grid(t)) if parse_grid(t) is not None else None),
             lambda p, it: grid_equal(json.loads(p), it.get("answer")), evaluate_fn=_arc_eval)
GAIA = Scorer("gaia", lambda t, it: extract_gaia_answer(t), lambda p, it: gaia_match(p, it["answer"]),
              equal=gaia_match)
EXACT = Scorer("exact", lambda t, it: extract_hle_answer(t), lambda p, it: exact_match(p, it["answer"]),
               equal=exact_match)
MRCR = Scorer("mrcr", _mrcr_extract,
              lambda p, it: score_mrcr(p or "", it.get("answer"), str(it.get("random_string_to_prepend") or "")) >= 1.0,
              evaluate_fn=_mrcr_eval)

SCORERS: dict[str, Scorer] = {
    s.name: s for s in (AIME, MATH, MCQ, HLE, HFE, HUMAN_PRESENCE, ARC, GAIA, EXACT, MRCR)
}


def get_scorer(name: str) -> Scorer:
    if name in SCORERS:
        return SCORERS[name]
    if name == "lcb":
        from .code_exec import LCB_SCORER
        SCORERS[name] = LCB_SCORER
        return LCB_SCORER
    if name == "kernelbench":
        from .kernelbench import KERNELBENCH_SCORER
        SCORERS[name] = KERNELBENCH_SCORER
        return KERNELBENCH_SCORER
    raise KeyError(f"unknown scorer {name!r}; available: {sorted([*SCORERS, 'lcb', 'kernelbench'])}")
