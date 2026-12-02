"""Authentic Google `GUARD` (`arXiv:2611.23476` §§4.1–4.4) Fast Outer Playbook Optimizer.

Implements a zero-GPU, pure-Python outer playbook controller faithful to Google `GUARD`:
  * **Directional Regret (`compute_directional_regret`, Eqs. 3–5 & Proposition 1):**
    `Delta_hurt(c) = max(0, obey_prev(c) - obey_curr(c))`, `Delta_gap(c) = 1 - obey_curr(c)`,
    `Priority(c) = Delta_hurt(c) + Delta_gap(c) in [0, 2]`. Newly broken checks (`delta_hurt > 0`)
    strictly dominate still-unsolved gaps and route to `"wrap_in_iff_guard"`; unsolved gaps route
    to `"add_method_and_check"`; mastered checks (`priority == 0`) route to `"pin_mastered"`.
  * **Critic-Free Group-Relative Fitness (`score_candidate_group`, Eqs. 6–8):**
    `R_m = (mean_strict_m + 0.25 * mean_partial_m) - beta_hurt * |Q_m^-| + gamma_help * |Q_m^+|`
    and standardized group-relative advantage `A_m = (R_m - mu_R) / (sigma_R + 1e-8)`.
  * **ContrastEvolve + Bounded Rejection Ledger + 1-Shot `[iff]` Scope-Guard Repair:**
    Generates `M >= 2` parallel candidate playbooks steered away from prior rejected edits recorded
    in a bounded `rejection_ledger` (`<= rejection_ledger_max`), gates the top candidate via exact
    `GUARD` `Soft-HURT` (`qloop.memory.guard_outer.evaluate_soft_hurt`), and when rejected solely
    with `1 <= |Q^-| <= max_repair_hurt`, executes at most 1 in-round `[iff <trigger>]` scope-guard
    repair pass before committing or rolling back cleanly.
  * **$O(1)$ Character Budget Distillation:**
    `render(domain=None)` and rule distillation guarantee `len(rendered) <= max_chars` at all times
    by superseding/evicting low-hit, high-regression unpinned rules while preserving pinned rules.
"""
from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

from qloop.memory.guard_outer import SoftHurtGateConfig, SoftHurtOutcome, evaluate_soft_hurt

SCHEMA_VERSION = "guard_playbook_v1"

ACTION_WRAP_IFF = "wrap_in_iff_guard"
ACTION_ADD_METHOD = "add_method_and_check"
ACTION_PIN_MASTERED = "pin_mastered"

_HEADER = "# GUARD Playbook"
_IFF_PREFIX_RE = re.compile(r"^\[iff\s+([^\]]+)\]\s*", re.IGNORECASE)


def _clamp01(value: float) -> float:
    v = float(value)
    if math.isnan(v) or v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _clean_inline(text: str, max_len: int = 240) -> str:
    s = " ".join(str(text or "").strip().split())
    if len(s) > max_len:
        s = s[: max(1, max_len - 3)].rstrip() + "..."
    return s


# ============================================================================ Data Structures


@dataclass
class PlaybookRule:
    """Single bounded rule entry in a `GUARDHarnessPlaybook`."""

    rule_id: str
    domain: str
    trigger_iff: str | None
    text: str
    pinned: bool = False
    hits: int = 0
    regressions: int = 0
    created_round: int = 0

    def __post_init__(self) -> None:
        self.rule_id = str(self.rule_id).strip()
        self.domain = str(self.domain or "global").strip() or "global"
        self.trigger_iff = _clean_inline(self.trigger_iff, 120) if self.trigger_iff else None
        raw_text = _clean_inline(self.text, 280)
        # Avoid duplicate [iff ...] prefix when trigger_iff is stored explicitly.
        m = _IFF_PREFIX_RE.match(raw_text)
        if m:
            if not self.trigger_iff:
                self.trigger_iff = _clean_inline(m.group(1), 120)
            raw_text = raw_text[m.end() :].strip()
        self.text = raw_text
        self.pinned = bool(self.pinned)
        self.hits = max(0, int(self.hits))
        self.regressions = max(0, int(self.regressions))
        self.created_round = max(0, int(self.created_round))

    def render_line(self) -> str:
        prefix = f"- [{self.domain}]"
        if self.trigger_iff:
            return f"{prefix} [iff {self.trigger_iff}] {self.text}"
        return f"{prefix} {self.text}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "domain": self.domain,
            "trigger_iff": self.trigger_iff,
            "text": self.text,
            "pinned": bool(self.pinned),
            "hits": int(self.hits),
            "regressions": int(self.regressions),
            "created_round": int(self.created_round),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlaybookRule:
        return cls(
            rule_id=str(d["rule_id"]),
            domain=str(d.get("domain", "global")),
            trigger_iff=d.get("trigger_iff"),
            text=str(d["text"]),
            pinned=bool(d.get("pinned", False)),
            hits=int(d.get("hits", 0)),
            regressions=int(d.get("regressions", 0)),
            created_round=int(d.get("created_round", 0)),
        )


@dataclass
class GuardPlaybookConfig:
    """Configuration for `GUARDHarnessPlaybook` matching Google `GUARD` (`arXiv:2611.23476`)."""

    max_chars: int = 2400
    beta_hurt: float = 3.5
    gamma_help: float = 1.5
    noise_floor: float = 0.15
    lambda_hurt: float = 2.0
    max_hurt_frac: float = 0.05
    max_repair_hurt: int = 2
    rejection_ledger_max: int = 40
    parallel_candidates: int = 2
    min_soft_hurt: float = 0.0
    max_bench_drop: float = 0.025
    pass_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.max_chars = int(self.max_chars)
        self.beta_hurt = float(self.beta_hurt)
        self.gamma_help = float(self.gamma_help)
        self.noise_floor = float(self.noise_floor)
        self.lambda_hurt = float(self.lambda_hurt)
        self.max_hurt_frac = float(self.max_hurt_frac)
        self.max_repair_hurt = int(self.max_repair_hurt)
        self.rejection_ledger_max = int(self.rejection_ledger_max)
        self.parallel_candidates = int(self.parallel_candidates)
        self.min_soft_hurt = float(self.min_soft_hurt)
        self.max_bench_drop = float(self.max_bench_drop)
        self.pass_threshold = float(self.pass_threshold)
        self.validate()

    def validate(self) -> None:
        if self.max_chars < 64:
            raise ValueError(f"max_chars must be >= 64, got {self.max_chars}")
        if not math.isfinite(self.beta_hurt) or self.beta_hurt < 0.0:
            raise ValueError(f"beta_hurt must be finite and >= 0, got {self.beta_hurt}")
        if not math.isfinite(self.gamma_help) or self.gamma_help < 0.0:
            raise ValueError(f"gamma_help must be finite and >= 0, got {self.gamma_help}")
        if not math.isfinite(self.noise_floor) or not (0.0 <= self.noise_floor <= 1.0):
            raise ValueError(f"noise_floor must be in [0, 1], got {self.noise_floor}")
        if not math.isfinite(self.lambda_hurt) or self.lambda_hurt < 0.0:
            raise ValueError(f"lambda_hurt must be finite and >= 0, got {self.lambda_hurt}")
        if not math.isfinite(self.max_hurt_frac) or not (0.0 <= self.max_hurt_frac <= 1.0):
            raise ValueError(f"max_hurt_frac must be in [0, 1], got {self.max_hurt_frac}")
        if self.max_repair_hurt < 0:
            raise ValueError(f"max_repair_hurt must be >= 0, got {self.max_repair_hurt}")
        if self.rejection_ledger_max < 1:
            raise ValueError(f"rejection_ledger_max must be >= 1, got {self.rejection_ledger_max}")
        if self.parallel_candidates < 2:
            raise ValueError(f"parallel_candidates must be >= 2, got {self.parallel_candidates}")
        if not math.isfinite(self.min_soft_hurt):
            raise ValueError(f"min_soft_hurt must be finite, got {self.min_soft_hurt}")
        if not math.isfinite(self.max_bench_drop) or self.max_bench_drop < 0.0:
            raise ValueError(f"max_bench_drop must be finite and >= 0, got {self.max_bench_drop}")
        if not math.isfinite(self.pass_threshold) or not (0.0 <= self.pass_threshold <= 1.0):
            raise ValueError(f"pass_threshold must be in [0, 1], got {self.pass_threshold}")

    def soft_hurt_config(self) -> SoftHurtGateConfig:
        return SoftHurtGateConfig(
            lambda_hurt=self.lambda_hurt,
            min_soft_hurt=self.min_soft_hurt,
            max_hurt_frac=self.max_hurt_frac,
            max_bench_drop=self.max_bench_drop,
            pass_threshold=self.pass_threshold,
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, raw: GuardPlaybookConfig | Mapping[str, Any] | None) -> GuardPlaybookConfig:
        if isinstance(raw, cls):
            return raw
        d = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown GuardPlaybookConfig keys {sorted(unknown)}; valid: {sorted(known)}")
        return cls(**d)


@dataclass(frozen=True)
class RegretAction:
    """Directional regret record for a single check/constraint (GUARD Eqs. 3–5)."""

    check_id: str
    prev_obey: float
    curr_obey: float
    delta_hurt: float
    delta_gap: float
    priority: float
    action: str  # "wrap_in_iff_guard" | "add_method_and_check" | "pin_mastered"


@dataclass
class PlaybookCandidate:
    """Proposed candidate playbook generated for parallel group evaluation."""

    candidate_id: str
    strategy: str
    rules: list[PlaybookRule]
    rendered: str
    diff_summary: str
    target_checks: tuple[str, ...] = ()
    round_idx: int = 0


@dataclass
class CandidateEval:
    """Evaluation summary for one candidate playbook in a parallel candidate group."""

    candidate_id: str
    mean_strict_score: float
    mean_partial_score: float
    n_hurt: int
    n_helped: int
    item_scores: dict[str, float] = field(default_factory=dict)
    item_strict_scores: dict[str, float] = field(default_factory=dict)
    candidate: PlaybookCandidate | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_item_scores(
        cls,
        candidate_id: str,
        baseline_items: Mapping[str, float],
        candidate_items: Mapping[str, float],
        *,
        candidate_strict_items: Mapping[str, float] | None = None,
        noise_floor: float = 0.15,
        pass_threshold: float = 0.5,
        candidate: PlaybookCandidate | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> CandidateEval:
        """Build `CandidateEval` from per-item baseline vs candidate scores with noise-floor filtering."""
        cand_clamped = {str(k): _clamp01(v) for k, v in candidate_items.items()}
        if candidate_strict_items is not None:
            strict_map = {str(k): _clamp01(v) for k, v in candidate_strict_items.items()}
        else:
            strict_map = {k: (1.0 if v >= pass_threshold else 0.0) for k, v in cand_clamped.items()}

        n_all = len(cand_clamped)
        mean_partial = (sum(cand_clamped.values()) / float(n_all)) if n_all else 0.0
        mean_strict = (sum(strict_map.get(k, 0.0) for k in cand_clamped) / float(n_all)) if n_all else 0.0

        n_hurt = 0
        n_helped = 0
        nf = max(0.0, float(noise_floor))
        for k, cv in cand_clamped.items():
            if k not in baseline_items:
                continue
            bv = _clamp01(baseline_items[k])
            if (bv >= pass_threshold and cv < pass_threshold) or (bv - cv > nf):
                n_hurt += 1
            elif (bv < pass_threshold and cv >= pass_threshold) or (cv - bv > nf):
                n_helped += 1

        return cls(
            candidate_id=str(candidate_id),
            mean_strict_score=float(mean_strict),
            mean_partial_score=float(mean_partial),
            n_hurt=int(n_hurt),
            n_helped=int(n_helped),
            item_scores=cand_clamped,
            item_strict_scores=strict_map,
            candidate=candidate,
            meta=dict(meta or {}),
        )


@dataclass(frozen=True)
class RejectionRecord:
    """Bounded ContrastEvolve rejection memory entry."""

    round_idx: int
    candidate_id: str
    strategy: str
    diff_summary: str
    rejection_reasons: tuple[str, ...]
    newly_hurt_ids: tuple[str, ...]
    soft_hurt_score: float
    avoid_pattern: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": int(self.round_idx),
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "diff_summary": self.diff_summary,
            "rejection_reasons": list(self.rejection_reasons),
            "newly_hurt_ids": list(self.newly_hurt_ids),
            "soft_hurt_score": float(self.soft_hurt_score),
            "avoid_pattern": self.avoid_pattern,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RejectionRecord:
        return cls(
            round_idx=int(d.get("round_idx", 0)),
            candidate_id=str(d.get("candidate_id", "")),
            strategy=str(d.get("strategy", "")),
            diff_summary=str(d.get("diff_summary", "")),
            rejection_reasons=tuple(str(x) for x in d.get("rejection_reasons", ())),
            newly_hurt_ids=tuple(str(x) for x in d.get("newly_hurt_ids", ())),
            soft_hurt_score=float(d.get("soft_hurt_score", 0.0)),
            avoid_pattern=str(d.get("avoid_pattern", "")),
        )


@dataclass(frozen=True)
class PlaybookGateOutcome:
    """Result of `GUARDHarnessPlaybook.gate_and_commit(...)`."""

    promoted: bool
    winner_id: str | None
    winner_fitness: float
    winner_advantage: float
    candidate_scores: dict[str, tuple[float, float]]
    soft_hurt: SoftHurtOutcome
    repaired: bool = False
    repair_attempted: bool = False
    rejection_reasons: tuple[str, ...] = ()
    active_chars: int = 0
    round_idx: int = 0


# ============================================================================ GUARD Eqs. 3–8 Core Functions


def compute_directional_regret(
    prev_obey: Mapping[str, float],
    curr_obey: Mapping[str, float],
) -> list[RegretAction]:
    """Compute GUARD directional regret and action routing (Eqs. 3–5 & Proposition 1).

    For each check `c` in `curr_obey`:
      * `Delta_hurt(c) = max(0, obey_prev(c) - obey_curr(c))`
      * `Delta_gap(c)  = 1 - obey_curr(c)`
      * `Priority(c)   = Delta_hurt(c) + Delta_gap(c) in [0, 2]`

    Routing & Proposition 1 ordering:
      * `delta_hurt > 0` -> `"wrap_in_iff_guard"` (strictly precedes unsolved gaps).
      * `delta_hurt == 0 and delta_gap > 0` -> `"add_method_and_check"`.
      * `priority == 0` -> `"pin_mastered"`.
    """
    actions: list[RegretAction] = []
    for cid in sorted(curr_obey.keys()):
        curr = _clamp01(curr_obey[cid])
        prev = _clamp01(prev_obey.get(cid, 0.0))
        delta_hurt = max(0.0, prev - curr)
        delta_gap = max(0.0, 1.0 - curr)
        priority = delta_hurt + delta_gap
        if delta_hurt > 0.0:
            action = ACTION_WRAP_IFF
        elif delta_gap > 0.0:
            action = ACTION_ADD_METHOD
        else:
            action = ACTION_PIN_MASTERED
        actions.append(
            RegretAction(
                check_id=str(cid),
                prev_obey=prev,
                curr_obey=curr,
                delta_hurt=delta_hurt,
                delta_gap=delta_gap,
                priority=priority,
                action=action,
            )
        )

    # Proposition 1 strict dominance: newly hurt checks strictly precede unsolved gaps,
    # which precede mastered checks; ties broken by priority, delta_hurt, delta_gap, check_id.
    actions.sort(
        key=lambda a: (
            0 if a.delta_hurt > 0.0 else (1 if a.delta_gap > 0.0 else 2),
            -a.priority,
            -a.delta_hurt,
            -a.delta_gap,
            a.check_id,
        )
    )
    return actions


def score_candidate_group(
    candidates: Sequence[CandidateEval],
    *,
    beta_hurt: float = 3.5,
    gamma_help: float = 1.5,
) -> list[tuple[float, float]]:
    """Compute exact GUARD Eqs. 6–8 candidate fitness `R_m` and standardized advantage `A_m`.

    `R_m = (mean_strict_m + 0.25 * mean_partial_m) - beta_hurt * |Q_m^-| + gamma_help * |Q_m^+|`
    `A_m = (R_m - mu_R) / (sigma_R + 1e-8)`
    """
    if not candidates:
        return []
    beta = float(beta_hurt)
    gamma = float(gamma_help)
    fitnesses = [
        (float(c.mean_strict_score) + 0.25 * float(c.mean_partial_score))
        - beta * float(c.n_hurt)
        + gamma * float(c.n_helped)
        for c in candidates
    ]
    n = float(len(fitnesses))
    mu = sum(fitnesses) / n
    var = sum((r - mu) ** 2 for r in fitnesses) / n
    sigma = math.sqrt(var)
    denom = sigma + 1e-8
    return [(float(r), float((r - mu) / denom)) for r in fitnesses]


# ============================================================================ GUARDHarnessPlaybook Controller


def _clone_rules(rules: Sequence[PlaybookRule]) -> list[PlaybookRule]:
    return [replace(r) for r in rules]


def _render_rule_list(rules: Sequence[PlaybookRule], max_chars: int) -> str:
    if not rules:
        return _HEADER[:max_chars]
    lines = [_HEADER]
    used = len(_HEADER)
    for r in rules:
        ln = r.render_line()
        need = 1 + len(ln)
        if used + need <= max_chars:
            lines.append(ln)
            used += need
        else:
            # Hard O(1) guarantee even if a single pinned rule were oversized.
            rem = max_chars - used - 1
            if rem >= 16 and len(lines) == 1:
                lines.append(ln[: rem - 3].rstrip() + "...")
                used = max_chars
            break
    out = "\n".join(lines)
    return out[:max_chars]


def _normalize_domain_failures(
    domain_failures: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, list[dict[str, str]]]:
    """Normalize flexible caller failure dicts into `domain -> list[{check_id, trigger, detail}]`."""
    out: dict[str, list[dict[str, str]]] = {}
    if not domain_failures:
        return out
    if isinstance(domain_failures, Mapping):
        for dom, entries in domain_failures.items():
            dom_s = str(dom or "global").strip() or "global"
            seq = entries if isinstance(entries, (list, tuple)) else [entries]
            for entry in seq:
                if isinstance(entry, Mapping):
                    out.setdefault(dom_s, []).append(
                        {
                            "check_id": str(entry.get("check_id") or entry.get("check") or ""),
                            "trigger": _clean_inline(str(entry.get("trigger") or ""), 80),
                            "detail": _clean_inline(
                                str(entry.get("detail") or entry.get("summary") or entry.get("message") or ""),
                                180,
                            ),
                        }
                    )
                else:
                    out.setdefault(dom_s, []).append(
                        {"check_id": "", "trigger": "", "detail": _clean_inline(str(entry), 180)}
                    )
    else:
        for entry in domain_failures:
            if not isinstance(entry, Mapping):
                continue
            dom_s = str(entry.get("domain") or "global").strip() or "global"
            out.setdefault(dom_s, []).append(
                {
                    "check_id": str(entry.get("check_id") or entry.get("check") or ""),
                    "trigger": _clean_inline(str(entry.get("trigger") or ""), 80),
                    "detail": _clean_inline(
                        str(entry.get("detail") or entry.get("summary") or entry.get("message") or ""),
                        180,
                    ),
                }
            )
    return out


def _infer_domain_and_trigger(
    check_id: str,
    norm_failures: Mapping[str, list[dict[str, str]]],
) -> tuple[str, str, str]:
    """Infer `(domain, trigger, detail)` for a check_id using failure records and check naming."""
    for dom, items in norm_failures.items():
        for it in items:
            if it["check_id"] and it["check_id"] == check_id:
                trig = it["trigger"] or f"{dom}:{check_id}"
                det = it["detail"] or f"verify {check_id} before emitting final output"
                return dom, trig, det

    if ":" in check_id:
        dom, sub = check_id.split(":", 1)
        dom = dom.strip() or "global"
        sub = sub.strip() or check_id
    else:
        low = check_id.lower()
        if any(k in low for k in ("harness", "diff", "patch", "test", "ast")):
            dom = "harness"
        elif any(k in low for k in ("hfe", "family", "consistency", "count")):
            dom = "hfe"
        elif any(k in low for k in ("math", "aime", "boxed")):
            dom = "math"
        elif any(k in low for k in ("mcq", "hle", "knowledge")):
            dom = "knowledge"
        else:
            dom = next(iter(norm_failures.keys()), "global")
        sub = check_id

    entries = norm_failures.get(dom) or []
    trig = entries[0]["trigger"] if (entries and entries[0]["trigger"]) else f"{dom} task involves {sub}"
    det = (
        entries[0]["detail"]
        if (entries and entries[0]["detail"])
        else f"verify {sub} explicitly before finalizing"
    )
    return dom, trig, det


def _invoke_repair_fn(
    repair_fn: Callable[..., Any],
    repaired_candidate: PlaybookCandidate,
    newly_hurt_ids: tuple[str, ...],
) -> Any:
    try:
        sig = inspect.signature(repair_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 2:
            return repair_fn(repaired_candidate, newly_hurt_ids)
        return repair_fn(repaired_candidate)
    except (TypeError, ValueError):
        return repair_fn(repaired_candidate, newly_hurt_ids)


class GUARDHarnessPlaybook:
    """Fast Outer Playbook Optimizer with $O(1)$ budget distillation, ContrastEvolve & Soft-HURT gating."""

    def __init__(
        self,
        cfg: GuardPlaybookConfig | Mapping[str, Any] | None = None,
        rules: Sequence[PlaybookRule] | None = None,
    ) -> None:
        self.cfg = GuardPlaybookConfig.from_dict(cfg)
        self.rules: list[PlaybookRule] = self._distill_rules(_clone_rules(rules or ()))
        self.rejection_ledger: list[RejectionRecord] = []
        self.round_idx: int = 0
        self.history: list[dict[str, Any]] = []

    # ---- O(1) distillation & rendering

    def _distill_rules(self, rules: Sequence[PlaybookRule]) -> list[PlaybookRule]:
        """Deduplicate/supersede rules and enforce hard `cfg.max_chars` without dropping pinned rules."""
        # Deduplicate by rule_id (later replaces earlier, preserving pinned if previously pinned).
        by_id: dict[str, PlaybookRule] = {}
        order: list[str] = []
        for r in rules:
            rc = replace(r)
            if rc.rule_id in by_id:
                prev = by_id[rc.rule_id]
                if prev.pinned:
                    rc.pinned = True
                rc.hits = max(prev.hits, rc.hits)
                by_id[rc.rule_id] = rc
            else:
                by_id[rc.rule_id] = rc
                order.append(rc.rule_id)

        deduped = [by_id[rid] for rid in order]
        # Supersede identical (domain, trigger_iff) unpinned rules with the latest/highest-hit version.
        seen_scope: dict[tuple[str, str | None], int] = {}
        merged: list[PlaybookRule] = []
        for r in deduped:
            key = (r.domain, r.trigger_iff)
            if not r.pinned and r.trigger_iff is not None and key in seen_scope:
                idx = seen_scope[key]
                existing = merged[idx]
                if not existing.pinned and (
                    r.created_round >= existing.created_round or r.hits > existing.hits
                ):
                    merged[idx] = r
                    continue
            seen_scope[key] = len(merged)
            merged.append(r)

        # Keep pinned rules first, then higher-utility unpinned rules.
        pinned = [r for r in merged if r.pinned]
        unpinned = [r for r in merged if not r.pinned]

        def _fits(cand_rules: Sequence[PlaybookRule]) -> bool:
            if not cand_rules:
                return len(_HEADER) <= self.cfg.max_chars
            total = len(_HEADER) + sum(1 + len(r.render_line()) for r in cand_rules)
            return total <= self.cfg.max_chars

        # Evict lowest-utility unpinned rules first: high regressions, low hits, oldest round, longest line.
        while unpinned and not _fits([*pinned, *unpinned]):
            worst_idx = max(
                range(len(unpinned)),
                key=lambda i: (
                    unpinned[i].regressions,
                    -unpinned[i].hits,
                    -unpinned[i].created_round,
                    len(unpinned[i].render_line()),
                ),
            )
            unpinned.pop(worst_idx)

        result = [*pinned, *unpinned]
        # Safety fallback if pinned rules alone exceed max_chars: trim rule text without dropping pinned entries.
        if not _fits(result) and pinned:
            per_rule_budget = max(
                24,
                (self.cfg.max_chars - len(_HEADER) - len(pinned)) // max(1, len(pinned)),
            )
            trimmed: list[PlaybookRule] = []
            for rule in pinned:
                line = rule.render_line()
                if len(line) > per_rule_budget:
                    overhead = len(line) - len(rule.text)
                    keep_text = max(8, per_rule_budget - overhead - 3)
                    trimmed.append(replace(rule, text=rule.text[:keep_text].rstrip() + "..."))
                else:
                    trimmed.append(rule)
            result = trimmed
        return result

    def render(self, domain: str | None = None) -> str:
        """Render active playbook strictly within `self.cfg.max_chars` ($O(1)$ budget)."""
        if domain is None:
            selected = list(self.rules)
        else:
            dom = str(domain).strip()
            selected = [r for r in self.rules if r.domain == dom or r.domain in ("global", "all", "*")]
        distilled = self._distill_rules(selected)
        rendered = _render_rule_list(distilled, self.cfg.max_chars)
        return rendered

    # ---- ContrastEvolve candidate proposal

    def _contrast_avoid_hints(self) -> set[str]:
        return {rec.avoid_pattern for rec in self.rejection_ledger if rec.avoid_pattern}

    def analyze_and_propose(
        self,
        prev_obey: Mapping[str, float],
        curr_obey: Mapping[str, float],
        domain_failures: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        *,
        round_idx: int | None = None,
    ) -> list[PlaybookCandidate]:
        """Generate `M >= 2` parallel candidate playbooks using directional regret + ContrastEvolve."""
        r_idx = int(round_idx) if round_idx is not None else (self.round_idx + 1)
        regrets = compute_directional_regret(prev_obey, curr_obey)
        norm_failures = _normalize_domain_failures(domain_failures)
        avoid_hints = self._contrast_avoid_hints()

        hurt_actions = [a for a in regrets if a.action == ACTION_WRAP_IFF]
        gap_actions = [a for a in regrets if a.action == ACTION_ADD_METHOD]
        mastered_checks = {a.check_id for a in regrets if a.action == ACTION_PIN_MASTERED}

        base_rules = _clone_rules(self.rules)
        for rule in base_rules:
            if rule.rule_id in mastered_checks or any(mc in rule.rule_id for mc in mastered_checks):
                rule.pinned = True
                rule.hits += 1

        candidates: list[PlaybookCandidate] = []
        n_cands = max(2, int(self.cfg.parallel_candidates))

        # --- Candidate 0: Conservative [iff] narrowing + minimal repair
        c0_rules = _clone_rules(base_rules)
        c0_targets: list[str] = []
        c0_diffs: list[str] = []

        if hurt_actions:
            top_hurt = hurt_actions[0]
            dom, trig, det = _infer_domain_and_trigger(top_hurt.check_id, norm_failures)
            if f"broad:{dom}" in avoid_hints:
                trig = f"{trig} and exact failure signature"
            c0_targets.append(top_hurt.check_id)
            narrowed_existing = False
            for r in c0_rules:
                if not r.pinned and r.domain == dom and (r.trigger_iff is None or top_hurt.check_id in r.rule_id):
                    r.trigger_iff = trig
                    r.created_round = r_idx
                    narrowed_existing = True
                    c0_diffs.append(f"narrowed {r.rule_id} with [iff {trig}]")
                    break
            if not narrowed_existing:
                rid = f"iff_{dom}_{top_hurt.check_id}_r{r_idx}"
                c0_rules.append(
                    PlaybookRule(
                        rule_id=rid,
                        domain=dom,
                        trigger_iff=trig,
                        text=f"Guard regression on {top_hurt.check_id}: {det}.",
                        pinned=False,
                        hits=0,
                        regressions=0,
                        created_round=r_idx,
                    )
                )
                c0_diffs.append(f"added scoped guard {rid}")
        elif gap_actions:
            top_gap = gap_actions[0]
            dom, trig, det = _infer_domain_and_trigger(top_gap.check_id, norm_failures)
            c0_targets.append(top_gap.check_id)
            rid = f"min_{dom}_{top_gap.check_id}_r{r_idx}"
            c0_rules.append(
                PlaybookRule(
                    rule_id=rid,
                    domain=dom,
                    trigger_iff=trig,
                    text=f"Check {top_gap.check_id}: {det}.",
                    pinned=False,
                    hits=0,
                    regressions=0,
                    created_round=r_idx,
                )
            )
            c0_diffs.append(f"added minimal scoped check {rid}")
        else:
            c0_diffs.append("pinned mastered rules (no regressions or gaps)")

        c0_distilled = self._distill_rules(c0_rules)
        candidates.append(
            PlaybookCandidate(
                candidate_id=f"r{r_idx}_cand0_conservative_iff",
                strategy="conservative_iff_repair",
                rules=c0_distilled,
                rendered=_render_rule_list(c0_distilled, self.cfg.max_chars),
                diff_summary="; ".join(c0_diffs),
                target_checks=tuple(c0_targets),
                round_idx=r_idx,
            )
        )

        # --- Candidate 1: Method + self-check expansion (guided by ContrastEvolve ledger)
        c1_rules = _clone_rules(base_rules)
        c1_targets: list[str] = []
        c1_diffs: list[str] = []

        for act in hurt_actions[:2]:
            dom, trig, det = _infer_domain_and_trigger(act.check_id, norm_failures)
            c1_targets.append(act.check_id)
            rid = f"iff_{dom}_{act.check_id}_r{r_idx}"
            c1_rules.append(
                PlaybookRule(
                    rule_id=rid,
                    domain=dom,
                    trigger_iff=f"{trig} (narrowed)",
                    text=f"Isolate {act.check_id}: {det}; do not alter unrelated passing steps.",
                    pinned=False,
                    hits=0,
                    regressions=0,
                    created_round=r_idx,
                )
            )
            c1_diffs.append(f"iff-guarded {act.check_id}")

        for act in gap_actions[:2]:
            dom, trig, det = _infer_domain_and_trigger(act.check_id, norm_failures)
            c1_targets.append(act.check_id)
            rid = f"method_{dom}_{act.check_id}_r{r_idx}"
            # ContrastEvolve: if prior broad edits in this domain hurt items, tighten explicit [iff] scope.
            use_trig: str | None = (
                f"{trig} and exact failure pattern"
                if (f"broad:{dom}" in avoid_hints or bool(self.rejection_ledger))
                else trig
            )
            c1_rules.append(
                PlaybookRule(
                    rule_id=rid,
                    domain=dom,
                    trigger_iff=use_trig,
                    text=f"Method & self-check for {act.check_id}: {det}; verify result before final answer.",
                    pinned=False,
                    hits=0,
                    regressions=0,
                    created_round=r_idx,
                )
            )
            c1_diffs.append(f"added method+check {rid}")

        if not c1_diffs:
            c1_diffs.append("consolidated existing rules with mastered pins")

        c1_distilled = self._distill_rules(c1_rules)
        candidates.append(
            PlaybookCandidate(
                candidate_id=f"r{r_idx}_cand1_method_check",
                strategy="method_and_check_expansion",
                rules=c1_distilled,
                rendered=_render_rule_list(c1_distilled, self.cfg.max_chars),
                diff_summary="; ".join(c1_diffs),
                target_checks=tuple(c1_targets),
                round_idx=r_idx,
            )
        )

        # --- Optional extra candidates (M > 2): Contrastive compact distillation
        for m in range(2, n_cands):
            cm_rules = [r for r in _clone_rules(c1_distilled) if r.pinned or r.regressions == 0]
            cm_distilled = self._distill_rules(cm_rules)
            candidates.append(
                PlaybookCandidate(
                    candidate_id=f"r{r_idx}_cand{m}_contrastive_distill",
                    strategy="contrastive_distill",
                    rules=cm_distilled,
                    rendered=_render_rule_list(cm_distilled, self.cfg.max_chars),
                    diff_summary=f"pruned regressed unpinned rules + top-{len(c1_targets)} fixes",
                    target_checks=tuple(c1_targets),
                    round_idx=r_idx,
                )
            )

        return candidates

    # ---- Soft-HURT gate + bounded rejection ledger + 1-shot [iff] scope repair

    def _append_rejection(self, rec: RejectionRecord) -> None:
        self.rejection_ledger.append(rec)
        if len(self.rejection_ledger) > self.cfg.rejection_ledger_max:
            self.rejection_ledger = self.rejection_ledger[-self.cfg.rejection_ledger_max :]

    def _build_iff_scope_repair(
        self,
        winner: CandidateEval,
        newly_hurt_ids: tuple[str, ...],
        round_idx: int,
    ) -> PlaybookCandidate:
        """Build 1-shot narrowed `[iff <trigger>]` scope-guard repair candidate for `newly_hurt_ids`."""
        existing_ids = {r.rule_id for r in self.rules}
        hurt_tag = ",".join(newly_hurt_ids[:3])
        if winner.candidate is not None:
            repaired_rules = _clone_rules(winner.candidate.rules)
            touched = 0
            for r in repaired_rules:
                if r.pinned:
                    continue
                if r.rule_id not in existing_ids or r.created_round >= round_idx:
                    base_trig = r.trigger_iff or f"{r.domain} exact match"
                    if "exclude" not in base_trig.lower():
                        r.trigger_iff = _clean_inline(f"{base_trig} and exclude({hurt_tag})", 120)
                    r.created_round = round_idx
                    touched += 1
            if touched == 0:
                repaired_rules.append(
                    PlaybookRule(
                        rule_id=f"repair_iff_r{round_idx}",
                        domain="global",
                        trigger_iff=f"exact failure scope excluding({hurt_tag})",
                        text="Apply narrow rule strictly when trigger matches; preserve baseline path otherwise.",
                        pinned=False,
                        hits=0,
                        regressions=0,
                        created_round=round_idx,
                    )
                )
            base_diff = winner.candidate.diff_summary
            targets = winner.candidate.target_checks
        else:
            repaired_rules = _clone_rules(self.rules)
            repaired_rules.append(
                PlaybookRule(
                    rule_id=f"repair_iff_r{round_idx}",
                    domain="global",
                    trigger_iff=f"exact failure scope excluding({hurt_tag})",
                    text="Guard narrow fix with [iff] scope so passing baseline items stay untouched.",
                    pinned=False,
                    hits=0,
                    regressions=0,
                    created_round=round_idx,
                )
            )
            base_diff = f"repair {winner.candidate_id}"
            targets = ()

        distilled = self._distill_rules(repaired_rules)
        return PlaybookCandidate(
            candidate_id=f"{winner.candidate_id}__iff_repair",
            strategy="iff_scope_repair",
            rules=distilled,
            rendered=_render_rule_list(distilled, self.cfg.max_chars),
            diff_summary=f"[iff] scope repair ({base_diff}) excluding {hurt_tag}",
            target_checks=targets,
            round_idx=round_idx,
        )

    def _commit_candidate(self, cand: PlaybookCandidate | None, round_idx: int) -> None:
        if cand is not None:
            committed = _clone_rules(cand.rules)
            for r in committed:
                r.hits += 1
            self.rules = self._distill_rules(committed)
        self.round_idx = max(self.round_idx, int(round_idx))

    def gate_and_commit(
        self,
        baseline_items: Mapping[str, float],
        candidate_evals: Sequence[CandidateEval],
        *,
        round_idx: int | None = None,
        repair_fn: Callable[..., CandidateEval | Mapping[str, float]] | None = None,
        bench_map: Mapping[str, str] | None = None,
    ) -> PlaybookGateOutcome:
        """Select highest-fitness candidate via Eqs. 6–8, gate via Soft-HURT, and run <=1 `[iff]` repair."""
        if not candidate_evals:
            raise ValueError("candidate_evals must be non-empty")

        r_idx = int(round_idx) if round_idx is not None else (self.round_idx + 1)
        scored = score_candidate_group(
            candidate_evals,
            beta_hurt=self.cfg.beta_hurt,
            gamma_help=self.cfg.gamma_help,
        )
        score_map: dict[str, tuple[float, float]] = {
            ce.candidate_id: sc for ce, sc in zip(candidate_evals, scored)
        }

        # Select winner with highest fitness R_m (tie-break: fewer hurt, higher strict score, earlier index).
        best_idx = max(
            range(len(candidate_evals)),
            key=lambda i: (
                scored[i][0],
                -candidate_evals[i].n_hurt,
                candidate_evals[i].mean_strict_score,
                -i,
            ),
        )
        winner = candidate_evals[best_idx]
        win_r, win_adv = scored[best_idx]

        sh_cfg = self.cfg.soft_hurt_config()
        sh_out = evaluate_soft_hurt(baseline_items, winner.item_scores, cfg=sh_cfg, bench_map=bench_map)

        if sh_out.promoted:
            self._commit_candidate(winner.candidate, r_idx)
            active_chars = len(self.render())
            self.history.append(
                {
                    "round_idx": r_idx,
                    "winner_id": winner.candidate_id,
                    "promoted": True,
                    "repaired": False,
                    "soft_hurt_score": float(sh_out.soft_hurt_score),
                    "active_chars": active_chars,
                }
            )
            return PlaybookGateOutcome(
                promoted=True,
                winner_id=winner.candidate_id,
                winner_fitness=float(win_r),
                winner_advantage=float(win_adv),
                candidate_scores=score_map,
                soft_hurt=sh_out,
                repaired=False,
                repair_attempted=False,
                rejection_reasons=(),
                active_chars=active_chars,
                round_idx=r_idx,
            )

        # Record rejection in bounded ContrastEvolve rejection ledger.
        win_strategy = winner.candidate.strategy if winner.candidate is not None else "external_candidate"
        win_diff = winner.candidate.diff_summary if winner.candidate is not None else winner.candidate_id
        dom_hint = (
            winner.candidate.rules[-1].domain
            if (winner.candidate is not None and winner.candidate.rules)
            else "global"
        )
        self._append_rejection(
            RejectionRecord(
                round_idx=r_idx,
                candidate_id=winner.candidate_id,
                strategy=win_strategy,
                diff_summary=win_diff,
                rejection_reasons=sh_out.rejection_reasons,
                newly_hurt_ids=sh_out.newly_hurt_ids,
                soft_hurt_score=float(sh_out.soft_hurt_score),
                avoid_pattern=f"broad:{dom_hint}",
            )
        )

        # 1-shot in-round [iff <trigger>] scope-guard repair when rejected solely for 1 <= |Q^-| <= max_repair_hurt.
        n_hurt = len(sh_out.newly_hurt_ids)
        eligible_for_repair = (
            repair_fn is not None
            and sh_out.n_items > 0
            and "no_common_items" not in sh_out.rejection_reasons
            and 1 <= n_hurt <= self.cfg.max_repair_hurt
        )

        if eligible_for_repair and repair_fn is not None:
            repaired_cand = self._build_iff_scope_repair(winner, sh_out.newly_hurt_ids, r_idx)
            raw_rep = _invoke_repair_fn(repair_fn, repaired_cand, sh_out.newly_hurt_ids)
            if isinstance(raw_rep, CandidateEval):
                rep_item_scores = raw_rep.item_scores
                rep_cand_obj = raw_rep.candidate or repaired_cand
            elif isinstance(raw_rep, Mapping):
                rep_item_scores = {str(k): _clamp01(v) for k, v in raw_rep.items()}
                rep_cand_obj = repaired_cand
            else:
                raise TypeError(
                    f"repair_fn must return CandidateEval or Mapping[str, float], got {type(raw_rep).__name__}"
                )

            rep_sh = evaluate_soft_hurt(baseline_items, rep_item_scores, cfg=sh_cfg, bench_map=bench_map)
            if rep_sh.promoted:
                self._commit_candidate(rep_cand_obj, r_idx)
                active_chars = len(self.render())
                self.history.append(
                    {
                        "round_idx": r_idx,
                        "winner_id": rep_cand_obj.candidate_id,
                        "promoted": True,
                        "repaired": True,
                        "soft_hurt_score": float(rep_sh.soft_hurt_score),
                        "active_chars": active_chars,
                    }
                )
                return PlaybookGateOutcome(
                    promoted=True,
                    winner_id=rep_cand_obj.candidate_id,
                    winner_fitness=float(win_r),
                    winner_advantage=float(win_adv),
                    candidate_scores=score_map,
                    soft_hurt=rep_sh,
                    repaired=True,
                    repair_attempted=True,
                    rejection_reasons=(),
                    active_chars=active_chars,
                    round_idx=r_idx,
                )

            # Repair also failed -> log rejection and leave committed rules unchanged.
            self._append_rejection(
                RejectionRecord(
                    round_idx=r_idx,
                    candidate_id=rep_cand_obj.candidate_id,
                    strategy=rep_cand_obj.strategy,
                    diff_summary=rep_cand_obj.diff_summary,
                    rejection_reasons=rep_sh.rejection_reasons,
                    newly_hurt_ids=rep_sh.newly_hurt_ids,
                    soft_hurt_score=float(rep_sh.soft_hurt_score),
                    avoid_pattern=f"repair_failed:{dom_hint}",
                )
            )
            active_chars = len(self.render())
            self.round_idx = max(self.round_idx, r_idx)
            self.history.append(
                {
                    "round_idx": r_idx,
                    "winner_id": winner.candidate_id,
                    "promoted": False,
                    "repaired": False,
                    "repair_attempted": True,
                    "soft_hurt_score": float(rep_sh.soft_hurt_score),
                    "active_chars": active_chars,
                }
            )
            return PlaybookGateOutcome(
                promoted=False,
                winner_id=winner.candidate_id,
                winner_fitness=float(win_r),
                winner_advantage=float(win_adv),
                candidate_scores=score_map,
                soft_hurt=rep_sh,
                repaired=False,
                repair_attempted=True,
                rejection_reasons=rep_sh.rejection_reasons,
                active_chars=active_chars,
                round_idx=r_idx,
            )

        active_chars = len(self.render())
        self.round_idx = max(self.round_idx, r_idx)
        self.history.append(
            {
                "round_idx": r_idx,
                "winner_id": winner.candidate_id,
                "promoted": False,
                "repaired": False,
                "repair_attempted": False,
                "soft_hurt_score": float(sh_out.soft_hurt_score),
                "active_chars": active_chars,
            }
        )
        return PlaybookGateOutcome(
            promoted=False,
            winner_id=winner.candidate_id,
            winner_fitness=float(win_r),
            winner_advantage=float(win_adv),
            candidate_scores=score_map,
            soft_hurt=sh_out,
            repaired=False,
            repair_attempted=False,
            rejection_reasons=sh_out.rejection_reasons,
            active_chars=active_chars,
            round_idx=r_idx,
        )

    # ---- Checkpoint serialization

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "cfg": self.cfg.to_dict(),
            "round_idx": int(self.round_idx),
            "rules": [r.to_dict() for r in self.rules],
            "rejection_ledger": [rec.to_dict() for rec in self.rejection_ledger],
            "history": list(self.history[-100:]),
        }

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        if "cfg" in sd and sd["cfg"] is not None:
            self.cfg = GuardPlaybookConfig.from_dict(sd["cfg"])
        self.round_idx = max(0, int(sd.get("round_idx", 0)))
        raw_rules = [PlaybookRule.from_dict(r) for r in sd.get("rules", ())]
        self.rules = self._distill_rules(raw_rules)
        raw_ledger = [RejectionRecord.from_dict(rec) for rec in sd.get("rejection_ledger", ())]
        self.rejection_ledger = raw_ledger[-self.cfg.rejection_ledger_max :]
        self.history = [dict(h) for h in sd.get("history", ())]


__all__ = [
    "ACTION_ADD_METHOD",
    "ACTION_PIN_MASTERED",
    "ACTION_WRAP_IFF",
    "SCHEMA_VERSION",
    "CandidateEval",
    "GUARDHarnessPlaybook",
    "GuardPlaybookConfig",
    "PlaybookCandidate",
    "PlaybookGateOutcome",
    "PlaybookRule",
    "RegretAction",
    "RejectionRecord",
    "compute_directional_regret",
    "score_candidate_group",
]
