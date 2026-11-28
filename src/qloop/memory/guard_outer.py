"""GUARD G4 — Unified Dual-Loop `LSA-NL` Fast Outer Loop Controller.

Connects Google `GUARD` (`arXiv:2611.23476`) item-level `Soft-HURT` monotonic gating,
directional regret tracking (`TaskRegretTracker`), and reflective rule synthesis
(`FailureLedgerRuleProposer`) with the three-tier `LSA-NL` Split-Horizon Continuum Memory stack:

  * **Reflective Rule Synthesis (`FailureLedgerRuleProposer`):** Parses `FailureLedger` JSONL
    records with a strict held-out `forbidden_item_ids` contamination firewall, enforces
    `GUARD` Proposition 1 strict regression dominance
    (`NEWLY_HURT > LOOP_DEGENERATION > UNSOLVED_CHRONIC > UNSOLVED_NOVEL`), and emits concise
    bounded `$O(1)$` `[iff <trigger>] ...` scoped rule proposals into Tier 1.
  * **Tier 1 (KV-Mem Blobs + DLMG):** `propose_kv_rule()` evaluates candidate `KVMemBlob`s
    (preserving optional `gdn2_recurrent_states`/`gdn2_conv_states` untouched), enforces
    asymmetric `Soft-HURT` gating matching `G1` (`src/qloop/train/rl.py`), admits passing rules
    through `SplitHorizonKVBlobStore.admit()` (respecting salience gating, semantic links, and
    bi-temporal supersession), and logs regressions to `TaskRegretTracker` without mutating
    `kv_store` or baseline scores on rejection.
  * **Tier 2 (ESM Null-Space Compilation):** `graduate_kv_to_esm()` selects hardened blobs via
    `kv_store.select_for_graduation()`, compiles them into `EpisodicSideMemoryBank` (`P_perp`
    AlphaEdit DGKS), verifies them under `Soft-HURT`, tombstones/supersedes promoted blobs in
    `kv_store`, and performs exact reverse-order transactional rollback via
    `esm_bank.rollback_entry()` on rejection OR on any exception raised by `eval_fn`.
  * **Tier 3 (MoE-Engram Parametric Consolidation, replacing `Doc-to-LoRA`):**
    `graduate_to_engram()` consolidates hardened blobs into `AnchoredMoEEngramBank` sparse
    conditional memory slots under `Soft-HURT` gating with full transactional snapshot and
    bit-exact `0.0` rollback (including variable-shape `scope_prototypes`) on rejection or
    exception. `export_slow_inner_bundle()` writes a contamination-free `guard_outer_state.json`
    summary (with `engram_stats`) and `slow_inner_distill_queue.jsonl` prioritization queue
    (graduated rules, newly hurt IDs, chronic unsolved IDs — zero raw benchmark text).
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar

import torch

from qloop.train.sirsi import (
    REGRET_NEWLY_HURT,
    REGRET_PINNED_PASS,
    REGRET_UNSOLVED_CHRONIC,
    REGRET_UNSOLVED_NOVEL,
    TAG_AI_SLOP,
    TAG_LOOP_DEGENERATION,
    TAG_PREMATURE_EXIT,
    TAG_UNCLOSED_THINK,
    FailureLedger,
    TaskMasteryState,
    TaskRegretTracker,
)

from .esm import EpisodicSideMemoryBank, ESMLedgerEntry
from .kv_blob import KVMemBlob, SplitHorizonKVBlobStore

SCHEMA_VERSION = "guard_g4_outer_v1"

_BLOCKED_CONTAMINATION_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "prompts",
        "completion",
        "completions",
        "bad_completion",
        "raw_text",
        "eval_text",
        "benchmark_text",
        "answer",
        "ground_truth",
        "solution",
        "samples",
        "messages",
        "response",
        "responses",
    }
)


def _clamp01(value: float) -> float:
    """Clamp item score to `[0.0, 1.0]` matching `G1`, mapping `NaN` safely to `0.0`."""
    v = float(value)
    if math.isnan(v):
        return 0.0
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _sanitize_meta(obj: Any) -> Any:
    """Recursively strip raw eval-text keys and coerce values to JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, Mapping):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.strip().lower() in _BLOCKED_CONTAMINATION_KEYS:
                continue
            clean[ks] = _sanitize_meta(v)
        return clean
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_meta(item) for item in obj]
    return str(obj)


def _normalize_compiled_entries(
    raw: tuple[int, ESMLedgerEntry] | Sequence[tuple[int, ESMLedgerEntry]],
) -> list[tuple[int, ESMLedgerEntry]]:
    """Normalize single `(layer_idx, entry)` or sequence of pairs into a validated list."""
    if (
        isinstance(raw, tuple)
        and len(raw) == 2
        and isinstance(raw[0], int)
        and not isinstance(raw[0], bool)
        and isinstance(raw[1], ESMLedgerEntry)
    ):
        return [(int(raw[0]), raw[1])]

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError(
            "compile_fn must return (layer_idx, ESMLedgerEntry) or a sequence of such pairs; "
            f"got {type(raw).__name__}"
        )

    pairs: list[tuple[int, ESMLedgerEntry]] = []
    for item in raw:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], int)
            or isinstance(item[0], bool)
            or not isinstance(item[1], ESMLedgerEntry)
        ):
            raise TypeError(f"expected (int, ESMLedgerEntry) pair from compile_fn, got {item!r}")
        pairs.append((int(item[0]), item[1]))
    return pairs


_ANCHOR_LAYER_KEY_RE = re.compile(r"(?:^|\.)anchors\.L(\d+)\.")
_ROUTED_EXPERT_KEY_RE = re.compile(r"(?:^|\.)anchors\.L(\d+)\.routed_(?:gate|up|down)_proj$")
_GENERIC_TASK_PREFIXES: frozenset[str] = frozenset(
    {"t", "q", "i", "m", "id", "item", "task", "prob", "problem", "sample", "ex", "case", "test", "eval"}
)


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _coerce_int_tuple(raw: Any) -> tuple[int, ...]:
    if raw is None:
        return ()
    if _is_int_not_bool(raw):
        return (int(raw),)
    if isinstance(raw, (list, tuple, set, frozenset)):
        vals = [int(x) for x in raw if _is_int_not_bool(x)]
        return tuple(sorted(set(vals)))
    return ()


def _max_tensor_tree_diff(before: Any, after: Any) -> float:
    """Compute exact max absolute elementwise diff across nested tensors/mappings/sequences."""
    if isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor):
        if before.shape != after.shape:
            return float("inf")
        if before.numel() == 0:
            return 0.0
        a = before.detach().cpu()
        b = after.detach().cpu()
        if torch.equal(a, b):
            return 0.0
        if torch.bool in (a.dtype, b.dtype):
            return 1.0 if bool((a != b).any().item()) else 0.0
        diff = float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item())
        return float("inf") if math.isnan(diff) else diff

    if isinstance(before, Mapping) and isinstance(after, Mapping):
        if set(before.keys()) != set(after.keys()):
            return float("inf")
        mx = 0.0
        for k in before:
            d = _max_tensor_tree_diff(before[k], after[k])
            if math.isnan(d):
                return float("inf")
            mx = max(mx, d)
        return mx

    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        if len(before) != len(after):
            return float("inf")
        mx = 0.0
        for x, y in zip(before, after):
            d = _max_tensor_tree_diff(x, y)
            if math.isnan(d):
                return float("inf")
            mx = max(mx, d)
        return mx

    if isinstance(before, bool) or isinstance(after, bool):
        return 0.0 if before == after else float("inf")
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        fa = float(before)
        fb = float(after)
        if fa == fb:
            return 0.0
        if math.isnan(fa) or math.isnan(fb):
            return float("inf")
        diff = abs(fa - fb)
        return float("inf") if math.isnan(diff) else diff
    return 0.0 if before == after else float("inf")


def _snapshot_engram_bank(bank: Any) -> dict[str, Any]:
    """Capture a full transactional CPU snapshot of an `engram_bank` (with or without `snapshot_slots`)."""
    has_slot_api = callable(getattr(bank, "snapshot_slots", None)) and callable(getattr(bank, "restore_slots", None))
    has_sd_api = callable(getattr(bank, "state_dict", None)) and callable(getattr(bank, "load_state_dict", None))
    if not has_slot_api and not has_sd_api:
        raise TypeError(
            "engram_bank must implement snapshot_slots()/restore_slots() or state_dict()/load_state_dict()"
        )

    slot_snap = bank.snapshot_slots() if has_slot_api else None
    sd_snap = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()} if has_sd_api else None

    conv_snap: dict[int, dict[int, Any]] = {}
    if callable(getattr(bank, "anchor", None)):
        for lyr in getattr(bank, "anchor_layers", ()):
            anc = bank.anchor(int(lyr))
            raw_cs = getattr(anc, "_conv_states", None)
            if isinstance(raw_cs, dict):
                conv_snap[int(lyr)] = {
                    int(p): (st.clone() if hasattr(st, "clone") else st) for p, st in raw_cs.items()
                }

    return {
        "has_slot_api": has_slot_api,
        "slot_snap": slot_snap,
        "sd_snap": sd_snap,
        "conv_snap": conv_snap,
    }


def _restore_state_dict_with_variable_buffers(bank: Any, sd_snap: Mapping[str, torch.Tensor]) -> None:
    """Restore full `state_dict` while resizing variable-shape buffers (e.g. `scope_prototypes`) cleanly."""
    with torch.no_grad():
        if callable(getattr(bank, "named_modules", None)):
            for mod_name, mod in bank.named_modules():
                bufs = getattr(mod, "_buffers", None)
                if not isinstance(bufs, dict):
                    continue
                for buf_name, cur_buf in list(bufs.items()):
                    full_key = f"{mod_name}.{buf_name}" if mod_name else buf_name
                    if full_key not in sd_snap or not isinstance(cur_buf, torch.Tensor):
                        continue
                    saved = sd_snap[full_key]
                    if cur_buf.shape != saved.shape:
                        mod.register_buffer(
                            buf_name,
                            saved.to(device=cur_buf.device, dtype=cur_buf.dtype).clone(),
                        )
        bank.load_state_dict(dict(sd_snap), strict=True)


def _restore_engram_bank(bank: Any, snapshot: Mapping[str, Any]) -> float:
    """Restore an `engram_bank` to `snapshot` and return exact `max_rollback_diff` (`0.0` when bit-exact)."""
    has_slot_api = bool(snapshot.get("has_slot_api"))
    slot_snap = snapshot.get("slot_snap")
    sd_snap: Mapping[str, torch.Tensor] | None = snapshot.get("sd_snap")
    conv_snap: Mapping[int, Mapping[int, Any]] = snapshot.get("conv_snap") or {}

    with torch.no_grad():
        if has_slot_api:
            bank.restore_slots(slot_snap)
            if sd_snap is not None:
                cur_sd = {k: v.detach().cpu() for k, v in bank.state_dict().items()}
                if _max_tensor_tree_diff(sd_snap, cur_sd) > 0.0:
                    _restore_state_dict_with_variable_buffers(bank, sd_snap)
        elif sd_snap is not None:
            _restore_state_dict_with_variable_buffers(bank, sd_snap)

        if callable(getattr(bank, "anchor", None)):
            for lyr, per_pass in conv_snap.items():
                anc = bank.anchor(int(lyr))
                raw_cs = getattr(anc, "_conv_states", None)
                if isinstance(raw_cs, dict):
                    raw_cs.clear()
                    for p_idx, st in per_pass.items():
                        raw_cs[int(p_idx)] = st.clone() if hasattr(st, "clone") else st

        if sd_snap is not None:
            post_sd = {k: v.detach().cpu() for k, v in bank.state_dict().items()}
            return _max_tensor_tree_diff(sd_snap, post_sd)
        return _max_tensor_tree_diff(slot_snap, bank.snapshot_slots())


def _infer_mutated_engram_targets(
    bank: Any,
    snapshot: Mapping[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Infer mutated `(anchor_layers, expert_ids)` by diffing current `state_dict` against `snapshot`."""
    sd_snap: Mapping[str, torch.Tensor] | None = snapshot.get("sd_snap")
    if sd_snap is None or not callable(getattr(bank, "state_dict", None)):
        return (), ()

    cur_sd = bank.state_dict()
    layers: set[int] = set()
    experts: set[int] = set()
    for key, before in sd_snap.items():
        if key not in cur_sd:
            continue
        after = cur_sd[key].detach().cpu()
        if before.shape != after.shape or (before.numel() > 0 and not torch.equal(before, after)):
            m_lyr = _ANCHOR_LAYER_KEY_RE.search(key)
            if m_lyr is not None:
                layers.add(int(m_lyr.group(1)))
            m_exp = _ROUTED_EXPERT_KEY_RE.search(key)
            if m_exp is not None and before.shape == after.shape and before.ndim >= 1:
                for eid in range(before.shape[0]):
                    if not torch.equal(before[eid], after[eid]):
                        experts.add(int(eid))
    return tuple(sorted(layers)), tuple(sorted(experts))


def _normalize_engram_compile_result(
    raw: Any,
    bank: Any,
    snapshot: Mapping[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Parse `(anchor_layers, expert_ids)` from flexible `compile_fn` return payloads with diff fallback."""
    explicit_layers: tuple[int, ...] = ()
    explicit_experts: tuple[int, ...] = ()

    if raw is None:
        pass
    elif isinstance(raw, Mapping):
        explicit_layers = _coerce_int_tuple(raw.get("anchor_layers", raw.get("layers")))
        explicit_experts = _coerce_int_tuple(raw.get("expert_ids", raw.get("experts")))
        sel = raw.get("selected_experts", raw.get("experts_by_layer"))
        if isinstance(sel, Mapping):
            sel_layers: set[int] = set(explicit_layers)
            sel_experts: set[int] = set(explicit_experts)
            for lyr_k, exp_v in sel.items():
                if _is_int_not_bool(lyr_k):
                    sel_layers.add(int(lyr_k))
                elif isinstance(lyr_k, str) and lyr_k.lstrip("Ll").isdigit():
                    sel_layers.add(int(lyr_k.lstrip("Ll")))
                sel_experts.update(_coerce_int_tuple(exp_v))
            explicit_layers = tuple(sorted(sel_layers))
            explicit_experts = tuple(sorted(sel_experts))
    elif hasattr(raw, "anchor_layers") or hasattr(raw, "expert_ids"):
        explicit_layers = _coerce_int_tuple(getattr(raw, "anchor_layers", None))
        explicit_experts = _coerce_int_tuple(getattr(raw, "expert_ids", None))
    elif isinstance(raw, tuple) and len(raw) == 2 and _is_int_not_bool(raw[0]) and _is_int_not_bool(raw[1]):
        explicit_layers = (int(raw[0]),)
        explicit_experts = (int(raw[1]),)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if all(_is_int_not_bool(x) for x in raw):
            explicit_layers = tuple(sorted({int(x) for x in raw}))
        else:
            bank_layers = set(_coerce_int_tuple(getattr(bank, "anchor_layers", ())))
            is_two_seqs = (
                isinstance(raw, tuple)
                and len(raw) == 2
                and isinstance(raw[0], (list, tuple, set, frozenset))
                and isinstance(raw[1], (list, tuple, set, frozenset))
            )
            is_pair_list = all(
                isinstance(item, tuple) and len(item) == 2 and _is_int_not_bool(item[0]) and _is_int_not_bool(item[1])
                for item in raw
            )
            if is_two_seqs and (
                not is_pair_list
                or (
                    bank_layers
                    and bool(raw[0])
                    and all(int(x) in bank_layers for x in raw[0] if _is_int_not_bool(x))
                    and not all(int(x) in bank_layers for x in raw[1] if _is_int_not_bool(x))
                )
            ):
                explicit_layers = _coerce_int_tuple(raw[0])
                explicit_experts = _coerce_int_tuple(raw[1])
            elif is_pair_list:
                explicit_layers = tuple(sorted({int(item[0]) for item in raw}))
                explicit_experts = tuple(sorted({int(item[1]) for item in raw}))

    if not explicit_layers or not explicit_experts:
        inf_layers, inf_experts = _infer_mutated_engram_targets(bank, snapshot)
        if not explicit_layers:
            explicit_layers = inf_layers
        if not explicit_experts:
            explicit_experts = inf_experts
    return explicit_layers, explicit_experts


@dataclass
class SoftHurtGateConfig:
    """Configuration for item-level asymmetric `Soft-HURT` monotonic gating (parity with `G1`)."""

    lambda_hurt: float = 2.0
    min_soft_hurt: float = 0.0
    max_hurt_frac: float = 0.05
    max_bench_drop: float = 0.025
    pass_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.lambda_hurt = float(self.lambda_hurt)
        self.min_soft_hurt = float(self.min_soft_hurt)
        self.max_hurt_frac = float(self.max_hurt_frac)
        self.max_bench_drop = float(self.max_bench_drop)
        self.pass_threshold = float(self.pass_threshold)
        self.validate()

    def validate(self) -> None:
        if not math.isfinite(self.lambda_hurt) or self.lambda_hurt < 0.0:
            raise ValueError(f"lambda_hurt must be finite and >= 0, got {self.lambda_hurt}")
        if not math.isfinite(self.min_soft_hurt):
            raise ValueError(f"min_soft_hurt must be finite, got {self.min_soft_hurt}")
        if not math.isfinite(self.max_hurt_frac) or not (0.0 <= self.max_hurt_frac <= 1.0):
            raise ValueError(f"max_hurt_frac must be finite and in [0, 1], got {self.max_hurt_frac}")
        if not math.isfinite(self.max_bench_drop) or self.max_bench_drop < 0.0:
            raise ValueError(f"max_bench_drop must be finite and >= 0, got {self.max_bench_drop}")
        if not math.isfinite(self.pass_threshold) or not (0.0 <= self.pass_threshold <= 1.0):
            raise ValueError(f"pass_threshold must be finite and in [0, 1], got {self.pass_threshold}")

    def to_dict(self) -> dict[str, float]:
        return {
            "lambda_hurt": float(self.lambda_hurt),
            "min_soft_hurt": float(self.min_soft_hurt),
            "max_hurt_frac": float(self.max_hurt_frac),
            "max_bench_drop": float(self.max_bench_drop),
            "pass_threshold": float(self.pass_threshold),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | SoftHurtGateConfig | None) -> SoftHurtGateConfig:
        if isinstance(d, cls):
            return d
        raw = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(raw) - known
        if bad:
            raise ValueError(f"unknown soft_hurt.* keys {sorted(bad)}; valid: {sorted(known)}")
        return cls(**raw)


@dataclass(frozen=True)
class SoftHurtOutcome:
    """Contamination-free outcome of a `Soft-HURT` baseline-vs-candidate evaluation."""

    promoted: bool
    n_items: int
    gain_mean: float
    hurt_mean: float
    hurt_frac: float
    soft_hurt_score: float
    max_bench_drop_seen: float
    bench_deltas: dict[str, float]
    newly_hurt_ids: tuple[str, ...]
    newly_fixed_ids: tuple[str, ...]
    pinned_passed_ids: tuple[str, ...]
    rejection_reasons: tuple[str, ...]

    def to_diff_dict(self) -> dict[str, Any]:
        """Return a contamination-free JSON-serializable audit dictionary (IDs & metrics only)."""
        return {
            "promoted": bool(self.promoted),
            "n_items": int(self.n_items),
            "gain_mean": float(self.gain_mean),
            "hurt_mean": float(self.hurt_mean),
            "hurt_frac": float(self.hurt_frac),
            "soft_hurt_score": float(self.soft_hurt_score),
            "max_bench_drop_seen": float(self.max_bench_drop_seen),
            "bench_deltas": {str(k): float(v) for k, v in sorted(self.bench_deltas.items())},
            "n_newly_hurt": len(self.newly_hurt_ids),
            "n_newly_fixed": len(self.newly_fixed_ids),
            "n_pinned_passed": len(self.pinned_passed_ids),
            "newly_hurt_ids": list(self.newly_hurt_ids),
            "newly_fixed_ids": list(self.newly_fixed_ids),
            "pinned_passed_ids": list(self.pinned_passed_ids),
            "rejection_reasons": list(self.rejection_reasons),
        }


def evaluate_soft_hurt(
    baseline_items: Mapping[str, float],
    candidate_items: Mapping[str, float],
    *,
    cfg: SoftHurtGateConfig | None = None,
    bench_map: Mapping[str, str] | None = None,
) -> SoftHurtOutcome:
    """Evaluate candidate item scores against baseline using exact `GUARD G1` `Soft-HURT` math.

    Semantics (100% consistent with `GRPOTrainer.gate(mode="soft_hurt")` in `src/qloop/train/rl.py`):
      * All item scores in both `baseline_items` and `candidate_items` are clamped to `[0.0, 1.0]`
        so bonus scores (e.g. KernelBench speedup bonuses > 1.0) can never mask correctness drops.
      * When `baseline_items` is empty (initial bootstrap pass), promotes cleanly with zero gain/hurt
        and populates `pinned_passed_ids` with all candidate items scoring `>= cfg.pass_threshold`.
      * On non-empty baseline, computes over common item IDs:
          - `newly_hurt_ids`: `base[k] >= tau` and `cand[k] < tau` (pass -> fail flip).
          - `newly_fixed_ids`: `base[k] < tau` and `cand[k] >= tau` (fail -> pass flip).
          - `gain_mean = mean(max(0, cand[k] - base[k]))`,
            `hurt_mean = mean(max(0, base[k] - cand[k]))`,
            `soft_hurt_score = gain_mean - lambda_hurt * hurt_mean`,
            `hurt_frac = len(newly_hurt_ids) / len(common)`.
          - Per-benchmark signed mean deltas (`cand_mean - base_mean`) and `max_bench_drop_seen`
            when `bench_map` is provided (`item_id -> benchmark_name`).
      * Promotion requires:
          1. If `hurt_mean > 0`: strictly positive `soft_hurt_score > 0` AND
             `soft_hurt_score >= min_soft_hurt`; else (`hurt_mean == 0`):
             `soft_hurt_score >= min_soft_hurt`.
          2. `hurt_frac <= max_hurt_frac`.
          3. `max_bench_drop_seen <= max_bench_drop`.
    """
    gcfg = cfg if cfg is not None else SoftHurtGateConfig()
    gcfg.validate()
    tau = gcfg.pass_threshold

    base = {str(k): _clamp01(v) for k, v in baseline_items.items()}
    cand = {str(k): _clamp01(v) for k, v in candidate_items.items()}
    pinned_passed = tuple(sorted(k for k, v in cand.items() if v >= tau))

    # Bootstrap / initial baseline pass when no baseline exists yet.
    if not base:
        boot_deltas: dict[str, float] = {}
        if bench_map is not None:
            for item_id in cand:
                b_name = bench_map.get(item_id)
                if b_name is not None:
                    boot_deltas[str(b_name)] = 0.0
        return SoftHurtOutcome(
            promoted=True,
            n_items=len(cand),
            gain_mean=0.0,
            hurt_mean=0.0,
            hurt_frac=0.0,
            soft_hurt_score=0.0,
            max_bench_drop_seen=0.0,
            bench_deltas=dict(sorted(boot_deltas.items())),
            newly_hurt_ids=(),
            newly_fixed_ids=(),
            pinned_passed_ids=pinned_passed,
            rejection_reasons=(),
        )

    common = sorted(k for k in cand if k in base)
    if not common:
        return SoftHurtOutcome(
            promoted=False,
            n_items=0,
            gain_mean=0.0,
            hurt_mean=0.0,
            hurt_frac=0.0,
            soft_hurt_score=0.0,
            max_bench_drop_seen=0.0,
            bench_deltas={},
            newly_hurt_ids=(),
            newly_fixed_ids=(),
            pinned_passed_ids=pinned_passed,
            rejection_reasons=("no_common_items",),
        )

    n = len(common)
    newly_fixed = tuple(k for k in common if base[k] < tau and cand[k] >= tau)
    newly_hurt = tuple(k for k in common if base[k] >= tau and cand[k] < tau)

    gain_mean = sum(max(0.0, cand[k] - base[k]) for k in common) / float(n)
    hurt_mean = sum(max(0.0, base[k] - cand[k]) for k in common) / float(n)
    soft_hurt_score = gain_mean - gcfg.lambda_hurt * hurt_mean
    hurt_frac = float(len(newly_hurt)) / float(n)

    bench_deltas: dict[str, float] = {}
    max_bench_drop_seen = 0.0
    worst_bench = ""
    if bench_map is not None:
        grouped: dict[str, list[str]] = {}
        for item_id in common:
            b_name = bench_map.get(item_id)
            if b_name is not None:
                grouped.setdefault(str(b_name), []).append(item_id)
        for b_name in sorted(grouped):
            b_ids = grouped[b_name]
            b_base = sum(base[i] for i in b_ids) / float(len(b_ids))
            b_cand = sum(cand[i] for i in b_ids) / float(len(b_ids))
            delta = b_cand - b_base
            bench_deltas[b_name] = float(delta)
            drop = max(0.0, b_base - b_cand)
            if drop > max_bench_drop_seen:
                max_bench_drop_seen = float(drop)
                worst_bench = b_name

    reasons: list[str] = []
    eps = 1e-12
    if hurt_mean > 0.0:
        if soft_hurt_score <= eps:
            reasons.append(f"soft_hurt_non_positive({soft_hurt_score:.6f}<=0.0)")
        elif soft_hurt_score + eps < gcfg.min_soft_hurt:
            reasons.append(f"soft_hurt_below_min({soft_hurt_score:.6f}<{gcfg.min_soft_hurt:.6f})")
    elif soft_hurt_score + eps < gcfg.min_soft_hurt:
        reasons.append(f"soft_hurt_below_min({soft_hurt_score:.6f}<{gcfg.min_soft_hurt:.6f})")

    if hurt_frac > gcfg.max_hurt_frac + eps:
        reasons.append(f"hurt_frac_exceeded({hurt_frac:.6f}>{gcfg.max_hurt_frac:.6f})")

    if max_bench_drop_seen > gcfg.max_bench_drop + eps:
        reasons.append(
            f"bench_drop_exceeded({worst_bench}:{max_bench_drop_seen:.6f}>{gcfg.max_bench_drop:.6f})"
        )

    return SoftHurtOutcome(
        promoted=len(reasons) == 0,
        n_items=n,
        gain_mean=float(gain_mean),
        hurt_mean=float(hurt_mean),
        hurt_frac=float(hurt_frac),
        soft_hurt_score=float(soft_hurt_score),
        max_bench_drop_seen=float(max_bench_drop_seen),
        bench_deltas=bench_deltas,
        newly_hurt_ids=newly_hurt,
        newly_fixed_ids=newly_fixed,
        pinned_passed_ids=pinned_passed,
        rejection_reasons=tuple(reasons),
    )


@dataclass
class GuardOuterConfig:
    """Configuration for `LSANLGuardOuterLoop` dual-loop fast outer-loop controller."""

    soft_hurt: SoftHurtGateConfig = field(default_factory=SoftHurtGateConfig)
    graduation_max_per_cycle: int = 4
    graduation_min_hits: int | None = None
    graduation_min_stability: float | None = None
    rollback_esm_on_reject: bool = True
    rollback_engram_on_reject: bool = True
    chronic_fail_streak: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.soft_hurt, SoftHurtGateConfig):
            self.soft_hurt = SoftHurtGateConfig.from_dict(self.soft_hurt)
        self.graduation_max_per_cycle = int(self.graduation_max_per_cycle)
        self.graduation_min_hits = None if self.graduation_min_hits is None else int(self.graduation_min_hits)
        self.graduation_min_stability = (
            None if self.graduation_min_stability is None else float(self.graduation_min_stability)
        )
        self.rollback_esm_on_reject = bool(self.rollback_esm_on_reject)
        self.rollback_engram_on_reject = bool(self.rollback_engram_on_reject)
        self.chronic_fail_streak = int(self.chronic_fail_streak)
        self.validate()

    def validate(self) -> None:
        self.soft_hurt.validate()
        if self.graduation_max_per_cycle < 1:
            raise ValueError(f"graduation_max_per_cycle must be >= 1, got {self.graduation_max_per_cycle}")
        if self.graduation_min_hits is not None and self.graduation_min_hits < 1:
            raise ValueError(f"graduation_min_hits must be >= 1, got {self.graduation_min_hits}")
        if self.graduation_min_stability is not None and (
            not math.isfinite(self.graduation_min_stability) or self.graduation_min_stability <= 0.0
        ):
            raise ValueError(
                f"graduation_min_stability must be finite and > 0, got {self.graduation_min_stability}"
            )
        if self.chronic_fail_streak < 1:
            raise ValueError(f"chronic_fail_streak must be >= 1, got {self.chronic_fail_streak}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "soft_hurt": self.soft_hurt.to_dict(),
            "graduation_max_per_cycle": int(self.graduation_max_per_cycle),
            "graduation_min_hits": self.graduation_min_hits,
            "graduation_min_stability": self.graduation_min_stability,
            "rollback_esm_on_reject": bool(self.rollback_esm_on_reject),
            "rollback_engram_on_reject": bool(self.rollback_engram_on_reject),
            "chronic_fail_streak": int(self.chronic_fail_streak),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | GuardOuterConfig | None) -> GuardOuterConfig:
        if isinstance(d, cls):
            return d
        raw = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(raw) - known
        if bad:
            raise ValueError(f"unknown guard_outer.* keys {sorted(bad)}; valid: {sorted(known)}")
        if "soft_hurt" in raw and raw["soft_hurt"] is not None:
            raw["soft_hurt"] = SoftHurtGateConfig.from_dict(raw["soft_hurt"])
        return cls(**raw)


@dataclass(frozen=True)
class GuardProposalResult:
    """Result record for one Tier-1 `KVMemBlob` rule proposal."""

    blob_id: str
    outcome: SoftHurtOutcome
    admitted: bool
    promoted: bool
    superseded_ids: tuple[str, ...] = ()
    semantic_links_added: tuple[tuple[str, float], ...] = ()
    rejection_reasons: tuple[str, ...] = ()
    has_gdn2_state: bool = False
    rule_meta: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "kv_proposal",
            "blob_id": str(self.blob_id),
            "admitted": bool(self.admitted),
            "promoted": bool(self.promoted),
            "superseded_ids": list(self.superseded_ids),
            "semantic_links_added": [[str(dst), float(w)] for dst, w in self.semantic_links_added],
            "rejection_reasons": list(self.rejection_reasons),
            "has_gdn2_state": bool(self.has_gdn2_state),
            "rule_meta": _sanitize_meta(self.rule_meta),
            "timestamp": float(self.timestamp),
            "outcome": self.outcome.to_diff_dict(),
        }


@dataclass(frozen=True)
class GuardGraduationResult:
    """Result record for one Tier-2 `KVMemBlob -> ESM` null-space graduation attempt."""

    blob_id: str
    outcome: SoftHurtOutcome
    promoted: bool
    compiled_entries: tuple[tuple[int, str], ...] = ()
    rolled_back_entries: tuple[tuple[int, str], ...] = ()
    superseded_in_kv: bool = False
    max_post_leakage: float = 0.0
    rejection_reasons: tuple[str, ...] = ()
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "esm_graduation",
            "blob_id": str(self.blob_id),
            "promoted": bool(self.promoted),
            "compiled_entries": [[int(lyr), str(eid)] for lyr, eid in self.compiled_entries],
            "rolled_back_entries": [[int(lyr), str(eid)] for lyr, eid in self.rolled_back_entries],
            "superseded_in_kv": bool(self.superseded_in_kv),
            "max_post_leakage": float(self.max_post_leakage),
            "rejection_reasons": list(self.rejection_reasons),
            "timestamp": float(self.timestamp),
            "outcome": self.outcome.to_diff_dict(),
        }


@dataclass(frozen=True)
class GuardEngramGraduationResult:
    """Result record for one Tier-3 `KVMemBlob -> MoE-Engram` parametric graduation attempt."""

    blob_id: str
    outcome: SoftHurtOutcome
    promoted: bool
    anchor_layers: tuple[int, ...] = ()
    expert_ids: tuple[int, ...] = ()
    rolled_back: bool = False
    superseded_in_kv: bool = False
    max_rollback_diff: float = 0.0
    rejection_reasons: tuple[str, ...] = ()
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "engram_graduation",
            "blob_id": str(self.blob_id),
            "promoted": bool(self.promoted),
            "anchor_layers": [int(lyr) for lyr in self.anchor_layers],
            "expert_ids": [int(eid) for eid in self.expert_ids],
            "rolled_back": bool(self.rolled_back),
            "superseded_in_kv": bool(self.superseded_in_kv),
            "max_rollback_diff": float(self.max_rollback_diff),
            "rejection_reasons": list(self.rejection_reasons),
            "timestamp": float(self.timestamp),
            "outcome": self.outcome.to_diff_dict(),
        }


@dataclass(frozen=True)
class ReflectiveRuleProposal:
    """Concise, bounded `$O(1)` `[iff <trigger>] ...` scoped rule proposed from `FailureLedger`."""

    rule_id: str
    trigger_condition: str
    rule_text: str
    pathology_tag: str
    source_task_ids: tuple[str, ...]
    priority_score: float
    topic_tags: tuple[str, ...]
    estimated_salience: float

    @property
    def signature(self) -> str:
        return f"{self.pathology_tag.strip().upper()}::{self.trigger_condition.strip().lower()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": str(self.rule_id),
            "trigger_condition": str(self.trigger_condition),
            "rule_text": str(self.rule_text),
            "pathology_tag": str(self.pathology_tag),
            "source_task_ids": list(self.source_task_ids),
            "priority_score": float(self.priority_score),
            "topic_tags": list(self.topic_tags),
            "estimated_salience": float(self.estimated_salience),
            "signature": self.signature,
        }


def _slug_token(raw: str, *, default: str = "general", max_len: int = 32) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw).strip().lower()).strip("_-")
    if not cleaned:
        return default
    return cleaned[:max_len]


def _extract_domain(
    rec: Mapping[str, Any],
    task_id: str,
    bench_map: Mapping[str, str] | None,
) -> str:
    for key in ("domain", "category", "benchmark", "topic"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return _slug_token(val)
    if bench_map is not None:
        b = bench_map.get(task_id)
        if isinstance(b, str) and b.strip():
            return _slug_token(b)
    raw_tags = rec.get("topic_tags")
    if isinstance(raw_tags, (list, tuple)):
        for tag in raw_tags:
            if isinstance(tag, str) and tag.strip():
                return _slug_token(tag)
    m = re.match(r"^([a-zA-Z][a-zA-Z0-9-]{1,24})[:/_-]", task_id)
    if m is not None:
        prefix = m.group(1).lower()
        if prefix not in _GENERIC_TASK_PREFIXES:
            return _slug_token(prefix)
    return "general"


class FailureLedgerRuleProposer:
    """Reflective `GUARD G4` rule synthesizer consuming `FailureLedger` records under strict dominance.

    Enforces:
      * Strict contamination firewall (`forbidden_item_ids`): held-out gate benchmark IDs are
        excluded before grouping, and raw `prompt` / `bad_completion` text is never copied.
      * `GUARD` Proposition 1 strict regression dominance across grouped `(pathology, domain)`
        buckets: `NEWLY_HURT` > `LOOP_DEGENERATION` > `UNSOLVED_CHRONIC` > `UNSOLVED_NOVEL`.
      * Bounded `$O(1)` `[iff <trigger>] ...` rule emission capped at `max_rule_chars` (default
        `320`) with signature deduplication against already-admitted rules.
    """

    _TIER_BASE_PRIORITY: ClassVar[dict[str, float]] = {
        REGRET_NEWLY_HURT: 400.0,
        TAG_LOOP_DEGENERATION: 300.0,
        REGRET_UNSOLVED_CHRONIC: 200.0,
        TAG_UNCLOSED_THINK: 150.0,
        TAG_PREMATURE_EXIT: 150.0,
        REGRET_UNSOLVED_NOVEL: 100.0,
        TAG_AI_SLOP: 50.0,
    }

    _TRIGGER_SUFFIX: ClassVar[dict[str, str]] = {
        REGRET_NEWLY_HURT: "regression_risk",
        TAG_LOOP_DEGENERATION: "repetition_onset",
        REGRET_UNSOLVED_CHRONIC: "chronic_failure",
        TAG_UNCLOSED_THINK: "unclosed_think",
        TAG_PREMATURE_EXIT: "premature_exit",
        REGRET_UNSOLVED_NOVEL: "novel_failure",
        TAG_AI_SLOP: "final_answer_prose",
    }

    _BASE_SALIENCE: ClassVar[dict[str, float]] = {
        REGRET_NEWLY_HURT: 0.86,
        TAG_LOOP_DEGENERATION: 0.78,
        REGRET_UNSOLVED_CHRONIC: 0.68,
        TAG_UNCLOSED_THINK: 0.64,
        TAG_PREMATURE_EXIT: 0.62,
        REGRET_UNSOLVED_NOVEL: 0.54,
        TAG_AI_SLOP: 0.45,
    }

    def __init__(
        self,
        *,
        max_rule_chars: int = 320,
        max_proposals: int = 8,
        min_group_size: int = 1,
        chronic_fail_streak: int = 2,
        admitted_signatures: Iterable[str] = (),
        forbidden_item_ids: Iterable[str] = (),
    ) -> None:
        self.max_rule_chars = int(max_rule_chars)
        self.max_proposals = int(max_proposals)
        self.min_group_size = int(min_group_size)
        self.chronic_fail_streak = int(chronic_fail_streak)
        if self.max_rule_chars < 32:
            raise ValueError(f"max_rule_chars must be >= 32, got {self.max_rule_chars}")
        if self.max_proposals < 1:
            raise ValueError(f"max_proposals must be >= 1, got {self.max_proposals}")
        if self.min_group_size < 1:
            raise ValueError(f"min_group_size must be >= 1, got {self.min_group_size}")
        if self.chronic_fail_streak < 1:
            raise ValueError(f"chronic_fail_streak must be >= 1, got {self.chronic_fail_streak}")

        self.admitted_signatures: set[str] = {self._norm_sig(s) for s in admitted_signatures if str(s).strip()}
        self.forbidden_item_ids: set[str] = {str(x).strip() for x in forbidden_item_ids if str(x).strip()}

    @staticmethod
    def _norm_sig(sig: str) -> str:
        return " ".join(str(sig).strip().lower().split())

    def mark_admitted(self, proposal_or_sig: ReflectiveRuleProposal | str) -> None:
        """Record an admitted proposal signature/ID so future cycles deduplicate against it."""
        if isinstance(proposal_or_sig, ReflectiveRuleProposal):
            self.admitted_signatures.add(self._norm_sig(proposal_or_sig.signature))
            self.admitted_signatures.add(self._norm_sig(proposal_or_sig.rule_id))
            self.admitted_signatures.add(self._norm_sig(proposal_or_sig.rule_text))
        else:
            norm = self._norm_sig(proposal_or_sig)
            if norm:
                self.admitted_signatures.add(norm)

    @staticmethod
    def _load_records(
        records: Sequence[Mapping[str, Any]] | str | Path | FailureLedger,
    ) -> list[Mapping[str, Any]]:
        if isinstance(records, FailureLedger):
            path = Path(records.path)
        elif isinstance(records, (str, Path)):
            path = Path(records)
        else:
            return [r for r in records if isinstance(r, Mapping)]

        if not path.exists():
            return []
        loaded: list[Mapping[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    loaded.append(obj)
        return loaded

    @staticmethod
    def _extract_tracker_states(
        regret_tracker: TaskRegretTracker | Mapping[str, Any] | None,
    ) -> tuple[dict[str, TaskMasteryState], float]:
        if regret_tracker is None:
            return {}, 1e-6
        if isinstance(regret_tracker, TaskRegretTracker):
            return dict(regret_tracker.states), float(regret_tracker.cfg.regret_drop_eps)
        raw_states = regret_tracker.get("states", regret_tracker) if isinstance(regret_tracker, Mapping) else {}
        out: dict[str, TaskMasteryState] = {}
        if isinstance(raw_states, Mapping):
            for tid, val in raw_states.items():
                if isinstance(val, TaskMasteryState):
                    out[str(tid)] = val
                elif isinstance(val, Mapping):
                    out[str(tid)] = TaskMasteryState.from_dict(dict(val))
        return out, 1e-6

    def _classify_tracker_state(self, st: TaskMasteryState | None, drop_eps: float) -> str | None:
        if st is None:
            return None
        regressed_bits = False
        if st.best_check_bits and st.last_check_bits:
            n_cmp = min(len(st.best_check_bits), len(st.last_check_bits))
            regressed_bits = any(st.best_check_bits[i] == 1 and st.last_check_bits[i] == 0 for i in range(n_cmp))
        if (
            regressed_bits
            or (st.ever_passed and st.last_pass_rate < st.best_pass_rate - drop_eps)
            or (st.best_pass_rate >= 0.5 and st.last_pass_rate == 0.0)
        ):
            return REGRET_NEWLY_HURT
        if st.last_pass_rate > 0.0:
            return REGRET_PINNED_PASS
        if st.consec_fails >= self.chronic_fail_streak:
            return REGRET_UNSOLVED_CHRONIC
        return REGRET_UNSOLVED_NOVEL

    def _resolve_pathology_tag(
        self,
        *,
        tags: Sequence[str],
        regret_kind: str | None,
        tracker_kind: str | None,
        loop_onset_char: Any,
        reward: float,
        batch_fail_count: int,
    ) -> str | None:
        tag_set = {str(t).strip().upper() for t in tags if str(t).strip()}
        rk = str(regret_kind).strip().upper() if regret_kind else ""
        tk = str(tracker_kind).strip().upper() if tracker_kind else ""

        if REGRET_NEWLY_HURT in (rk, tk) or REGRET_NEWLY_HURT in tag_set:
            return REGRET_NEWLY_HURT
        if TAG_LOOP_DEGENERATION in tag_set or loop_onset_char is not None:
            return TAG_LOOP_DEGENERATION
        if (
            REGRET_UNSOLVED_CHRONIC in (rk, tk)
            or REGRET_UNSOLVED_CHRONIC in tag_set
            or (not rk and not tk and reward <= 0.0 and batch_fail_count >= self.chronic_fail_streak)
        ):
            return REGRET_UNSOLVED_CHRONIC
        if TAG_UNCLOSED_THINK in tag_set:
            return TAG_UNCLOSED_THINK
        if TAG_PREMATURE_EXIT in tag_set:
            return TAG_PREMATURE_EXIT
        if (
            REGRET_UNSOLVED_NOVEL in (rk, tk)
            or REGRET_UNSOLVED_NOVEL in tag_set
            or "ALL_FAIL" in tag_set
            or reward <= 0.0
        ):
            return REGRET_UNSOLVED_NOVEL
        if TAG_AI_SLOP in tag_set:
            return TAG_AI_SLOP
        for t in tags:
            ts = str(t).strip().upper()
            if ts and ts != "ALL_FAIL":
                return ts
        # Non-failure passing row (e.g. `REGRET_PINNED_PASS` with `reward > 0` and no pathology tags)
        return None

    def _synthesize_rule_text(
        self,
        *,
        pathology_tag: str,
        domain: str,
        trigger: str,
        sub_tags: Sequence[str],
        regressed_checks: Sequence[str],
    ) -> str:
        checks_clause = ""
        if regressed_checks:
            checks_clause = f" ({', '.join(regressed_checks[:3])})"
        sub_clause = ""
        if sub_tags:
            sub_clause = f" Guard sub-pathologies: {', '.join(t.lower() for t in sub_tags[:2])}."

        if pathology_tag == REGRET_NEWLY_HURT:
            body = (
                f"Preserve passing {domain} invariants before revising; re-verify prior checks"
                f"{checks_clause} and abort edits that regress baseline assertions.{sub_clause}"
            )
        elif pathology_tag == TAG_LOOP_DEGENERATION:
            body = (
                f"Detect repeated {domain} reasoning cycles early; stop identical expansion, "
                "pivot strategy once, close </think>, and emit a concise verified answer."
            )
        elif pathology_tag == REGRET_UNSOLVED_CHRONIC:
            body = (
                f"Decompose chronic {domain} failures into minimal atomic sub-checks"
                f"{checks_clause}; validate each intermediate step before finalizing.{sub_clause}"
            )
        elif pathology_tag == TAG_UNCLOSED_THINK:
            body = (
                f"Bound internal {domain} reasoning steps and always emit a closing </think> tag "
                "followed by an explicit final answer."
            )
        elif pathology_tag == TAG_PREMATURE_EXIT:
            body = (
                f"Do not terminate {domain} responses early; complete verification and state "
                "the final result explicitly after </think>."
            )
        elif pathology_tag == REGRET_UNSOLVED_NOVEL:
            body = (
                f"Parse {domain} constraints explicitly, sanity-check edge cases on a small example, "
                "and verify output format before finalizing."
            )
        elif pathology_tag == TAG_AI_SLOP:
            body = (
                f"Emit direct, technical {domain} final answers without filler phrases or "
                "boilerplate disclaimers."
            )
        else:
            body = (
                f"Guard against {pathology_tag.lower()} in {domain}; validate key constraints "
                "before emitting the final response."
            )

        max_trigger_len = max(8, self.max_rule_chars - 24)
        trig = trigger if len(trigger) <= max_trigger_len else trigger[:max_trigger_len].rstrip(" &_")
        prefix = f"[iff {trig}] "
        full = prefix + body
        if len(full) <= self.max_rule_chars:
            return full

        avail = self.max_rule_chars - len(prefix)
        if avail <= 3:
            return full[: self.max_rule_chars]
        clipped = body[: avail - 3].rstrip(" ,;:")
        if " " in clipped:
            clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,;:")
        if not clipped:
            clipped = body[: avail - 3]
        return f"{prefix}{clipped}..."

    def propose(
        self,
        records: Sequence[Mapping[str, Any]] | str | Path | FailureLedger,
        *,
        regret_tracker: TaskRegretTracker | Mapping[str, Any] | None = None,
        forbidden_item_ids: Iterable[str] | None = None,
        admitted_signatures: Iterable[str] | None = None,
        bench_map: Mapping[str, str] | None = None,
        max_proposals: int | None = None,
    ) -> list[ReflectiveRuleProposal]:
        """Synthesize prioritized, deduplicated, contamination-free `[iff ...]` rule proposals."""
        raw_records = self._load_records(records)
        if not raw_records:
            return []

        forbidden = set(self.forbidden_item_ids)
        if forbidden_item_ids is not None:
            forbidden.update(str(x).strip() for x in forbidden_item_ids if str(x).strip())

        admitted = set(self.admitted_signatures)
        if admitted_signatures is not None:
            admitted.update(self._norm_sig(s) for s in admitted_signatures if str(s).strip())

        tracker_states, drop_eps = self._extract_tracker_states(regret_tracker)

        # First pass: contamination firewall & per-task batch failure count
        clean_rows: list[tuple[str, Mapping[str, Any]]] = []
        batch_fail_counts: dict[str, int] = {}
        for rec in raw_records:
            tid = str(rec.get("task_id") or rec.get("item_id") or "").strip()
            alt_item_id = str(rec.get("item_id") or "").strip()
            if not tid or tid in forbidden or (alt_item_id and alt_item_id in forbidden):
                continue
            clean_rows.append((tid, rec))
            try:
                rew = float(rec.get("reward", 0.0))
            except (TypeError, ValueError):
                rew = 0.0
            if rew <= 0.0:
                batch_fail_counts[tid] = batch_fail_counts.get(tid, 0) + 1

        if not clean_rows:
            return []

        # Second pass: group by (pathology_tag, domain)
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for tid, rec in clean_rows:
            raw_tags = rec.get("tags")
            tags = [str(t) for t in raw_tags] if isinstance(raw_tags, (list, tuple)) else []
            try:
                reward = float(rec.get("reward", 0.0))
            except (TypeError, ValueError):
                reward = 0.0
            st = tracker_states.get(tid)
            tracker_kind = self._classify_tracker_state(st, drop_eps)
            pathology_tag = self._resolve_pathology_tag(
                tags=tags,
                regret_kind=rec.get("regret_kind"),
                tracker_kind=tracker_kind,
                loop_onset_char=rec.get("loop_onset_char"),
                reward=reward,
                batch_fail_count=batch_fail_counts.get(tid, 0),
            )
            if pathology_tag is None:
                continue
            domain = _extract_domain(rec, tid, bench_map)
            gkey = (pathology_tag, domain)
            grp = groups.get(gkey)
            if grp is None:
                grp = {
                    "count": 0,
                    "task_ids": set(),
                    "weights": [],
                    "max_drop": 0.0,
                    "sub_tags": set(),
                    "regressed_checks": set(),
                    "topic_tags": {domain, pathology_tag.lower()},
                }
                groups[gkey] = grp

            grp["count"] += 1
            grp["task_ids"].add(tid)

            try:
                rw_val = float(rec.get("regret_weight", 1.0))
                if not math.isfinite(rw_val) or rw_val <= 0.0:
                    rw_val = 1.0
            except (TypeError, ValueError):
                rw_val = 1.0
            grp["weights"].append(rw_val)

            prev_pr_raw = rec.get("prev_pass_rate")
            if prev_pr_raw is not None:
                try:
                    drop = max(0.0, _clamp01(float(prev_pr_raw)) - _clamp01(reward))
                    grp["max_drop"] = max(grp["max_drop"], drop)
                except (TypeError, ValueError):
                    pass
            if st is not None:
                grp["max_drop"] = max(grp["max_drop"], 0.0, st.best_pass_rate - st.last_pass_rate)

            for t in tags:
                tu = str(t).strip().upper()
                if tu and tu not in ("ALL_FAIL", pathology_tag):
                    grp["sub_tags"].add(tu)
                    grp["topic_tags"].add(_slug_token(tu))

            raw_checks = rec.get("regressed_checks")
            if isinstance(raw_checks, (list, tuple)):
                for chk in raw_checks:
                    cs = _slug_token(str(chk), default="", max_len=24)
                    if cs:
                        grp["regressed_checks"].add(cs)

            extra_topics = rec.get("topic_tags")
            if isinstance(extra_topics, (list, tuple)):
                for tp in extra_topics:
                    ts = _slug_token(str(tp), default="", max_len=24)
                    if ts:
                        grp["topic_tags"].add(ts)

        proposals: list[ReflectiveRuleProposal] = []
        for (pathology_tag, domain), grp in groups.items():
            if grp["count"] < self.min_group_size:
                continue

            trigger_suffix = self._TRIGGER_SUFFIX.get(pathology_tag, _slug_token(pathology_tag, default="failure"))
            trigger_condition = f"domain={domain} & {trigger_suffix}"
            rule_id = f"refl_{_slug_token(pathology_tag, default='rule', max_len=24)}_{domain}"

            # Strict GUARD Proposition 1 dominance: intra-tier bonus strictly bounded in [0.0, 49.0)
            # so tier gaps (50-100 pts) can NEVER be inverted by recurrence volume.
            base_tier = self._TIER_BASE_PRIORITY.get(pathology_tag, 75.0)
            eff_n = float(grp["count"]) + 0.5 * float(len(grp["task_ids"]))
            freq_bonus = 32.0 * (1.0 - math.exp(-0.35 * eff_n))
            mean_w = sum(grp["weights"]) / float(len(grp["weights"]))
            weight_bonus = min(10.0, 2.5 * max(0.0, mean_w))
            drop_bonus = min(6.0, 6.0 * float(grp["max_drop"]))
            priority_score = float(base_tier + freq_bonus + weight_bonus + drop_bonus)

            base_sal = self._BASE_SALIENCE.get(pathology_tag, 0.55)
            sal_boost = 0.12 * (1.0 - math.exp(-0.4 * float(grp["count"]))) + 0.03 * float(grp["max_drop"])
            estimated_salience = min(0.99, max(0.10, float(base_sal + sal_boost)))

            rule_text = self._synthesize_rule_text(
                pathology_tag=pathology_tag,
                domain=domain,
                trigger=trigger_condition,
                sub_tags=sorted(grp["sub_tags"]),
                regressed_checks=sorted(grp["regressed_checks"]),
            )
            prop = ReflectiveRuleProposal(
                rule_id=rule_id,
                trigger_condition=trigger_condition,
                rule_text=rule_text,
                pathology_tag=pathology_tag,
                source_task_ids=tuple(sorted(grp["task_ids"])),
                priority_score=priority_score,
                topic_tags=tuple(sorted(grp["topic_tags"])[:8]),
                estimated_salience=estimated_salience,
            )

            # Deduplicate against already-admitted signatures/IDs/texts
            if (
                self._norm_sig(prop.signature) in admitted
                or self._norm_sig(prop.rule_id) in admitted
                or self._norm_sig(prop.rule_text) in admitted
            ):
                continue

            proposals.append(prop)

        proposals.sort(key=lambda p: (-float(p.priority_score), p.pathology_tag, p.rule_id))
        cap = self.max_proposals if max_proposals is None else max(0, int(max_proposals))
        return proposals[:cap]


class LSANLGuardOuterLoop:
    """Unified `GUARD G4` + `LSA-NL` Fast Outer Loop Controller across KV-Mem, ESM, MoE-Engram, and Slow-Inner RL."""

    def __init__(
        self,
        kv_store: SplitHorizonKVBlobStore,
        *,
        esm_bank: EpisodicSideMemoryBank | None = None,
        engram_bank: Any | None = None,
        config: GuardOuterConfig | None = None,
        regret_tracker: TaskRegretTracker | None = None,
    ) -> None:
        self.kv_store = kv_store
        self.esm_bank = esm_bank
        self.engram_bank = engram_bank
        self.config = config if config is not None else GuardOuterConfig()
        self.regret_tracker = regret_tracker if regret_tracker is not None else TaskRegretTracker()

        self.baseline_items: dict[str, float] = {}
        self.bench_map: dict[str, str] = {}
        self.pinned_passed: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self.graduated_rules: list[dict[str, Any]] = []
        self.graduated_engram_rules: list[dict[str, Any]] = []
        self.admitted_rule_meta: dict[str, dict[str, Any]] = {}
        self._admitted_rule_signatures: set[str] = set()

        self._hurt_event_counts: dict[str, int] = {}
        self._cycle_count: int = 0
        self._promoted_kv_count: int = 0
        self._rejected_kv_count: int = 0
        self._salience_rejected_kv_count: int = 0
        self._promoted_esm_count: int = 0
        self._rejected_esm_count: int = 0
        self._rollback_esm_count: int = 0
        self._promoted_engram_count: int = 0
        self._rejected_engram_count: int = 0
        self._rollback_engram_count: int = 0
        self._clock: float = 0.0

    def _resolve_time(self, now: float | None, *, floor_time: float = 0.0) -> float:
        if now is not None:
            t = float(now)
            self._clock = max(self._clock, t)
            return t
        self._clock = max(self._clock, float(floor_time))
        return self._clock

    def _resolve_bench_map(self, bench_map: Mapping[str, str] | None) -> dict[str, str] | None:
        if bench_map is None:
            return dict(self.bench_map) if self.bench_map else None
        merged = dict(self.bench_map)
        for k, v in bench_map.items():
            merged[str(k)] = str(v)
        return merged

    def _record_promoted_scores(self, cand_clamped: Mapping[str, float], outcome: SoftHurtOutcome) -> None:
        if not self.baseline_items:
            self.baseline_items = dict(cand_clamped)
        else:
            self.baseline_items.update(cand_clamped)
        self.pinned_passed |= set(outcome.pinned_passed_ids)
        for item_id in outcome.newly_hurt_ids:
            self._hurt_event_counts[item_id] = self._hurt_event_counts.get(item_id, 0) + 1
        for item_id in sorted(cand_clamped):
            self.regret_tracker.classify_and_update(item_id, cand_clamped[item_id])

    def _record_rejected_hurt_ids(
        self,
        cand_clamped: Mapping[str, float],
        newly_hurt_ids: Sequence[str],
    ) -> None:
        for item_id in newly_hurt_ids:
            self._hurt_event_counts[item_id] = self._hurt_event_counts.get(item_id, 0) + 1
            if item_id not in self.regret_tracker.states and item_id in self.baseline_items:
                self.regret_tracker.classify_and_update(item_id, self.baseline_items[item_id])
            if item_id in cand_clamped:
                self.regret_tracker.classify_and_update(item_id, cand_clamped[item_id])

    def initialize_baseline(
        self,
        item_scores: Mapping[str, float],
        *,
        bench_map: Mapping[str, str] | None = None,
    ) -> None:
        """Seed the controller baseline item scores, benchmark map, pinned set, and regret tracker."""
        clamped = {str(k): _clamp01(v) for k, v in item_scores.items()}
        self.baseline_items = dict(clamped)
        if bench_map is not None:
            self.bench_map = {str(k): str(v) for k, v in bench_map.items()}
        tau = self.config.soft_hurt.pass_threshold
        self.pinned_passed = {k for k, v in clamped.items() if v >= tau}
        for item_id in sorted(clamped):
            self.regret_tracker.classify_and_update(item_id, clamped[item_id])

    def propose_kv_rule(
        self,
        blob: KVMemBlob,
        *,
        eval_fn: Callable[[KVMemBlob], Mapping[str, float]],
        supersede_ids: Sequence[str] = (),
        semantic_links: Sequence[tuple[str, float]] = (),
        bench_map: Mapping[str, str] | None = None,
        rule_meta: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> GuardProposalResult:
        """Evaluate and monotonically gate a Tier-1 `KVMemBlob` rule under `Soft-HURT`."""
        self._cycle_count += 1
        t_now = self._resolve_time(now, floor_time=max(blob.header.t_valid, blob.header.t_created))
        eff_bench_map = self._resolve_bench_map(bench_map)
        if bench_map is not None:
            for k, v in bench_map.items():
                self.bench_map[str(k)] = str(v)

        has_gdn2 = bool(blob.gdn2_recurrent_states or blob.gdn2_conv_states)
        clean_meta = _sanitize_meta(rule_meta) if rule_meta is not None else {}

        raw_cand = eval_fn(blob)
        cand_clamped = {str(k): _clamp01(v) for k, v in raw_cand.items()}
        outcome = evaluate_soft_hurt(
            self.baseline_items,
            cand_clamped,
            cfg=self.config.soft_hurt,
            bench_map=eff_bench_map,
        )

        if not outcome.promoted:
            self._rejected_kv_count += 1
            self._record_rejected_hurt_ids(cand_clamped, outcome.newly_hurt_ids)
            result = GuardProposalResult(
                blob_id=blob.blob_id,
                outcome=outcome,
                admitted=False,
                promoted=False,
                rejection_reasons=outcome.rejection_reasons,
                has_gdn2_state=has_gdn2,
                rule_meta=clean_meta,
                timestamp=t_now,
            )
            self.history.append(result.to_dict())
            return result

        # Soft-HURT promoted: attempt salience-gated admission into `SplitHorizonKVBlobStore`.
        # NOTE: `kv_store.admit(blob)` preserves `blob.gdn2_recurrent_states` and `gdn2_conv_states` untouched.
        admitted = self.kv_store.admit(blob)
        if not admitted:
            self._salience_rejected_kv_count += 1
            return GuardProposalResult(
                blob_id=blob.blob_id,
                outcome=outcome,
                admitted=False,
                promoted=False,
                rejection_reasons=("kv_salience_rejected",),
                has_gdn2_state=has_gdn2,
                rule_meta=clean_meta,
                timestamp=t_now,
            )

        links_added: list[tuple[str, float]] = []
        for dst_id, weight in semantic_links:
            dst = str(dst_id)
            w = float(weight)
            if dst != blob.blob_id and dst in self.kv_store.graph.nodes and w > 0.0:
                self.kv_store.graph.add_semantic_edge(blob.blob_id, dst, w)
                links_added.append((dst, w))

        superseded: list[str] = []
        for old_id in supersede_ids:
            oid = str(old_id)
            if oid != blob.blob_id and oid in self.kv_store.blobs:
                self.kv_store.supersede(oid, blob.blob_id, now=t_now)
                superseded.append(oid)

        self._promoted_kv_count += 1
        self.admitted_rule_meta[blob.blob_id] = dict(clean_meta)
        self._record_promoted_scores(cand_clamped, outcome)

        result = GuardProposalResult(
            blob_id=blob.blob_id,
            outcome=outcome,
            admitted=True,
            promoted=True,
            superseded_ids=tuple(superseded),
            semantic_links_added=tuple(links_added),
            rejection_reasons=(),
            has_gdn2_state=has_gdn2,
            rule_meta=clean_meta,
            timestamp=t_now,
        )
        self.history.append(result.to_dict())
        return result

    def propose_rules_from_failure_ledger(
        self,
        records: Sequence[Mapping[str, Any]] | str | Path | FailureLedger,
        *,
        encode_blob_fn: Callable[[ReflectiveRuleProposal], KVMemBlob],
        eval_fn: Callable[[KVMemBlob], Mapping[str, float]],
        proposer: FailureLedgerRuleProposer | None = None,
        forbidden_item_ids: Iterable[str] | None = None,
        bench_map: Mapping[str, str] | None = None,
        now: float | None = None,
        max_proposals: int | None = None,
    ) -> list[GuardProposalResult]:
        """Synthesize rules from `FailureLedger` and gate each into Tier-1 `KV-Mem` via `Soft-HURT`."""
        eff_proposer = (
            proposer
            if proposer is not None
            else FailureLedgerRuleProposer(chronic_fail_streak=self.config.chronic_fail_streak)
        )
        eff_bench_map = self._resolve_bench_map(bench_map)
        proposals = eff_proposer.propose(
            records,
            regret_tracker=self.regret_tracker,
            forbidden_item_ids=forbidden_item_ids,
            admitted_signatures=self._admitted_rule_signatures,
            bench_map=eff_bench_map,
            max_proposals=max_proposals,
        )
        results: list[GuardProposalResult] = []
        for proposal in proposals:
            blob = encode_blob_fn(proposal)
            meta = {
                "source": "failure_ledger_proposer",
                "rule_id": proposal.rule_id,
                "rule_signature": proposal.signature,
                "trigger_condition": proposal.trigger_condition,
                "rule_text": proposal.rule_text,
                "pathology_tag": proposal.pathology_tag,
                "priority_score": float(proposal.priority_score),
                "source_task_ids": list(proposal.source_task_ids),
                "topic_tags": list(proposal.topic_tags),
                "estimated_salience": float(proposal.estimated_salience),
            }
            res = self.propose_kv_rule(
                blob,
                eval_fn=eval_fn,
                bench_map=bench_map,
                rule_meta=meta,
                now=now,
            )
            if res.promoted and res.admitted:
                self._admitted_rule_signatures.add(FailureLedgerRuleProposer._norm_sig(proposal.signature))
                self._admitted_rule_signatures.add(FailureLedgerRuleProposer._norm_sig(proposal.rule_id))
                eff_proposer.mark_admitted(proposal)
            results.append(res)
        return results

    def _select_graduation_candidates(self, *, now: float | None = None) -> list[KVMemBlob]:
        """Select graduation candidates via `kv_store.select_for_graduation`, honoring config overrides."""
        orig_hits = self.kv_store.config.graduation_hits
        orig_stab = self.kv_store.config.graduation_min_stability
        try:
            if self.config.graduation_min_hits is not None:
                self.kv_store.config.graduation_hits = int(self.config.graduation_min_hits)
            if self.config.graduation_min_stability is not None:
                self.kv_store.config.graduation_min_stability = float(self.config.graduation_min_stability)
            ready = self.kv_store.select_for_graduation(now=now)
        finally:
            self.kv_store.config.graduation_hits = orig_hits
            self.kv_store.config.graduation_min_stability = orig_stab
        return ready[: self.config.graduation_max_per_cycle]

    def _rollback_esm_entries(
        self,
        compiled_pairs: Sequence[tuple[int, ESMLedgerEntry]],
        *,
        pre_ledger_lens: Mapping[int, int] | None = None,
    ) -> tuple[tuple[int, str], ...]:
        assert self.esm_bank is not None
        rolled: list[tuple[int, str]] = []
        rolled_set: set[tuple[int, str]] = set()
        for layer_idx, entry in reversed(compiled_pairs):
            key = (int(layer_idx), str(entry.entry_id))
            if key in rolled_set:
                continue
            self.esm_bank.rollback_entry(key[0], key[1])
            rolled.append(key)
            rolled_set.add(key)

        if pre_ledger_lens is not None:
            for layer_idx in reversed(self.esm_bank.anchor_layers):
                lyr = int(layer_idx)
                pre_len = int(pre_ledger_lens.get(lyr, 0))
                anchor = self.esm_bank.anchor(lyr)
                for entry in reversed(anchor.ledger[pre_len:]):
                    key = (lyr, str(entry.entry_id))
                    if key in rolled_set or not entry.active:
                        continue
                    self.esm_bank.rollback_entry(lyr, key[1])
                    rolled.append(key)
                    rolled_set.add(key)
        return tuple(rolled)

    def _supersede_graduated_blob(self, blob: KVMemBlob, target_id: str, *, now: float) -> bool:
        """Bi-temporally tombstone a graduated KV blob in `kv_store` & `DLMG` (`t_invalid = now`)."""
        t_inv = float(now)
        blob.header.t_invalid = t_inv
        if blob.blob_id in self.kv_store.blobs:
            self.kv_store.blobs[blob.blob_id].header.t_invalid = t_inv
        if blob.blob_id in self.kv_store.graph.nodes:
            self.kv_store.graph.nodes[blob.blob_id].t_invalid = t_inv
            self.kv_store.graph.supersession_edges[blob.blob_id] = str(target_id)
        return True

    def graduate_kv_to_esm(
        self,
        *,
        compile_fn: Callable[
            [KVMemBlob, EpisodicSideMemoryBank],
            tuple[int, ESMLedgerEntry] | Sequence[tuple[int, ESMLedgerEntry]],
        ],
        eval_fn: Callable[[KVMemBlob, EpisodicSideMemoryBank], Mapping[str, float]],
        bench_map: Mapping[str, str] | None = None,
        now: float | None = None,
    ) -> list[GuardGraduationResult]:
        """Graduate hardened `KVMemBlob`s into `ESM` with `Soft-HURT` gating and transactional rollback."""
        if self.esm_bank is None:
            raise ValueError("graduate_kv_to_esm requires esm_bank to be provided on LSANLGuardOuterLoop")

        eff_bench_map = self._resolve_bench_map(bench_map)
        if bench_map is not None:
            for k, v in bench_map.items():
                self.bench_map[str(k)] = str(v)

        candidates = self._select_graduation_candidates(now=now)
        results: list[GuardGraduationResult] = []

        for blob in candidates:
            self._cycle_count += 1
            t_now = self._resolve_time(
                now,
                floor_time=max(blob.header.t_last_access, blob.header.t_valid, blob.header.t_created),
            )
            pre_ledger_lens = {
                int(lyr): len(self.esm_bank.anchor(int(lyr)).ledger) for lyr in self.esm_bank.anchor_layers
            }
            compiled_pairs: list[tuple[int, ESMLedgerEntry]] = []
            compiled_refs: tuple[tuple[int, str], ...] = ()
            max_post_leak = 0.0

            try:
                compiled_pairs = _normalize_compiled_entries(compile_fn(blob, self.esm_bank))
                compiled_refs = tuple((int(lyr), str(entry.entry_id)) for lyr, entry in compiled_pairs)
                max_post_leak = max((float(entry.post_leakage) for _, entry in compiled_pairs), default=0.0)
                raw_cand = eval_fn(blob, self.esm_bank)
                cand_clamped = {str(k): _clamp01(v) for k, v in raw_cand.items()}
                outcome = evaluate_soft_hurt(
                    self.baseline_items,
                    cand_clamped,
                    cfg=self.config.soft_hurt,
                    bench_map=eff_bench_map,
                )
            except BaseException as exc:
                rolled_refs = self._rollback_esm_entries(compiled_pairs, pre_ledger_lens=pre_ledger_lens)
                self._rejected_esm_count += 1
                if rolled_refs:
                    self._rollback_esm_count += 1
                self.history.append(
                    {
                        "kind": "esm_graduation_exception_rollback",
                        "blob_id": blob.blob_id,
                        "compiled_entries": [[lyr, eid] for lyr, eid in compiled_refs],
                        "rolled_back_entries": [[lyr, eid] for lyr, eid in rolled_refs],
                        "error_type": type(exc).__name__,
                        "timestamp": t_now,
                    }
                )
                raise

            if outcome.promoted:
                target_tag = (
                    "esm:" + ",".join(f"L{lyr}:{eid}" for lyr, eid in compiled_refs)
                    if compiled_refs
                    else f"esm:{blob.blob_id}"
                )
                superseded_ok = self._supersede_graduated_blob(blob, target_tag, now=t_now)
                self._promoted_esm_count += 1
                self._record_promoted_scores(cand_clamped, outcome)

                grad_res = GuardGraduationResult(
                    blob_id=blob.blob_id,
                    outcome=outcome,
                    promoted=True,
                    compiled_entries=compiled_refs,
                    rolled_back_entries=(),
                    superseded_in_kv=superseded_ok,
                    max_post_leakage=max_post_leak,
                    rejection_reasons=(),
                    timestamp=t_now,
                )
                grad_record = {
                    **grad_res.to_dict(),
                    "topic_tags": list(blob.header.topic_tags),
                    "hit_count": int(blob.header.hit_count),
                    "stability": float(blob.header.stability),
                    "salience": float(blob.header.salience),
                    "rule_meta": _sanitize_meta(self.admitted_rule_meta.get(blob.blob_id, {})),
                }
                self.graduated_rules.append(grad_record)
                self.history.append(grad_res.to_dict())
                results.append(grad_res)
            else:
                rolled_refs = ()
                if self.config.rollback_esm_on_reject:
                    rolled_refs = self._rollback_esm_entries(compiled_pairs, pre_ledger_lens=pre_ledger_lens)
                    if rolled_refs:
                        self._rollback_esm_count += 1
                self._rejected_esm_count += 1
                self._record_rejected_hurt_ids(cand_clamped, outcome.newly_hurt_ids)

                grad_res = GuardGraduationResult(
                    blob_id=blob.blob_id,
                    outcome=outcome,
                    promoted=False,
                    compiled_entries=compiled_refs,
                    rolled_back_entries=rolled_refs,
                    superseded_in_kv=False,
                    max_post_leakage=max_post_leak,
                    rejection_reasons=outcome.rejection_reasons,
                    timestamp=t_now,
                )
                self.history.append(grad_res.to_dict())
                results.append(grad_res)

        return results

    def graduate_to_engram(
        self,
        *,
        compile_fn: Callable[[KVMemBlob, Any], Any],
        eval_fn: Callable[[KVMemBlob, Any], Mapping[str, float]],
        bench_map: Mapping[str, str] | None = None,
        now: float | None = None,
        candidate_blobs: Sequence[KVMemBlob] | None = None,
    ) -> list[GuardEngramGraduationResult]:
        """Graduate hardened `KVMemBlob`s into Tier-3 `MoE-Engram` with transactional `0.0` rollback."""
        if self.engram_bank is None:
            raise ValueError("graduate_to_engram requires engram_bank to be provided on LSANLGuardOuterLoop")

        eff_bench_map = self._resolve_bench_map(bench_map)
        if bench_map is not None:
            for k, v in bench_map.items():
                self.bench_map[str(k)] = str(v)

        candidates = (
            list(candidate_blobs) if candidate_blobs is not None else self._select_graduation_candidates(now=now)
        )
        results: list[GuardEngramGraduationResult] = []

        for blob in candidates:
            self._cycle_count += 1
            t_now = self._resolve_time(
                now,
                floor_time=max(blob.header.t_last_access, blob.header.t_valid, blob.header.t_created),
            )
            snapshot = _snapshot_engram_bank(self.engram_bank)
            anchor_layers: tuple[int, ...] = ()
            expert_ids: tuple[int, ...] = ()

            try:
                raw_compile = compile_fn(blob, self.engram_bank)
                anchor_layers, expert_ids = _normalize_engram_compile_result(raw_compile, self.engram_bank, snapshot)
                raw_cand = eval_fn(blob, self.engram_bank)
                cand_clamped = {str(k): _clamp01(v) for k, v in raw_cand.items()}
                outcome = evaluate_soft_hurt(
                    self.baseline_items,
                    cand_clamped,
                    cfg=self.config.soft_hurt,
                    bench_map=eff_bench_map,
                )
            except BaseException as exc:
                max_rb_diff = _restore_engram_bank(self.engram_bank, snapshot)
                self._rejected_engram_count += 1
                self._rollback_engram_count += 1
                self.history.append(
                    {
                        "kind": "engram_graduation_exception_rollback",
                        "blob_id": blob.blob_id,
                        "anchor_layers": [int(lyr) for lyr in anchor_layers],
                        "expert_ids": [int(eid) for eid in expert_ids],
                        "rolled_back": True,
                        "max_rollback_diff": float(max_rb_diff),
                        "error_type": type(exc).__name__,
                        "timestamp": t_now,
                    }
                )
                raise

            if outcome.promoted:
                layer_tag = ",".join(f"L{lyr}" for lyr in anchor_layers) if anchor_layers else "all"
                expert_tag = f":E{','.join(str(e) for e in expert_ids)}" if expert_ids else ""
                target_tag = f"engram:{blob.blob_id}@{layer_tag}{expert_tag}"
                superseded_ok = self._supersede_graduated_blob(blob, target_tag, now=t_now)
                self._promoted_engram_count += 1
                self._record_promoted_scores(cand_clamped, outcome)

                grad_res = GuardEngramGraduationResult(
                    blob_id=blob.blob_id,
                    outcome=outcome,
                    promoted=True,
                    anchor_layers=anchor_layers,
                    expert_ids=expert_ids,
                    rolled_back=False,
                    superseded_in_kv=superseded_ok,
                    max_rollback_diff=0.0,
                    rejection_reasons=(),
                    timestamp=t_now,
                )
                engram_record = {
                    **grad_res.to_dict(),
                    "target_tag": target_tag,
                    "topic_tags": list(blob.header.topic_tags),
                    "hit_count": int(blob.header.hit_count),
                    "stability": float(blob.header.stability),
                    "salience": float(blob.header.salience),
                    "rule_meta": _sanitize_meta(self.admitted_rule_meta.get(blob.blob_id, {})),
                }
                self.graduated_engram_rules.append(engram_record)
                self.history.append(grad_res.to_dict())
                results.append(grad_res)
            else:
                rolled_back = False
                max_rb_diff = 0.0
                if self.config.rollback_engram_on_reject:
                    max_rb_diff = _restore_engram_bank(self.engram_bank, snapshot)
                    rolled_back = True
                    self._rollback_engram_count += 1
                self._rejected_engram_count += 1
                self._record_rejected_hurt_ids(cand_clamped, outcome.newly_hurt_ids)

                grad_res = GuardEngramGraduationResult(
                    blob_id=blob.blob_id,
                    outcome=outcome,
                    promoted=False,
                    anchor_layers=anchor_layers,
                    expert_ids=expert_ids,
                    rolled_back=rolled_back,
                    superseded_in_kv=False,
                    max_rollback_diff=float(max_rb_diff),
                    rejection_reasons=outcome.rejection_reasons,
                    timestamp=t_now,
                )
                self.history.append(grad_res.to_dict())
                results.append(grad_res)

        return results

    def _classify_regret_bucket(self, item_id: str) -> str:
        st = self.regret_tracker.states.get(item_id)
        tau = self.config.soft_hurt.pass_threshold
        if item_id in self._hurt_event_counts and (
            st is None or st.last_pass_rate < st.best_pass_rate or st.last_pass_rate < tau
        ):
            return REGRET_NEWLY_HURT
        if st is None:
            return REGRET_UNSOLVED_NOVEL
        drop_eps = float(self.regret_tracker.cfg.regret_drop_eps)
        if (st.ever_passed and st.last_pass_rate < st.best_pass_rate - drop_eps) or (
            st.best_pass_rate >= self.config.soft_hurt.pass_threshold and st.last_pass_rate == 0.0
        ):
            return REGRET_NEWLY_HURT
        if st.last_pass_rate > 0.0:
            return REGRET_PINNED_PASS
        if st.consec_fails >= self.config.chronic_fail_streak:
            return REGRET_UNSOLVED_CHRONIC
        return REGRET_UNSOLVED_NOVEL

    def _regret_summary(self) -> dict[str, Any]:
        bucket_counts: dict[str, int] = {
            REGRET_NEWLY_HURT: 0,
            REGRET_UNSOLVED_CHRONIC: 0,
            REGRET_UNSOLVED_NOVEL: 0,
            REGRET_PINNED_PASS: 0,
        }
        all_ids = sorted(set(self.regret_tracker.states) | set(self._hurt_event_counts))
        ever_passed = 0
        for item_id in all_ids:
            bucket = self._classify_regret_bucket(item_id)
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
            st = self.regret_tracker.states.get(item_id)
            if st is not None and st.ever_passed:
                ever_passed += 1
        return {
            "n_tracked": len(all_ids),
            "n_ever_passed": ever_passed,
            "n_newly_hurt": bucket_counts[REGRET_NEWLY_HURT],
            "n_chronic_unsolved": bucket_counts[REGRET_UNSOLVED_CHRONIC],
            "n_novel_unsolved": bucket_counts[REGRET_UNSOLVED_NOVEL],
            "n_pinned_pass": bucket_counts[REGRET_PINNED_PASS],
            "bucket_counts": bucket_counts,
        }

    def export_slow_inner_bundle(self, out_dir: str | Path) -> dict[str, Any]:
        """Export contamination-free outer-loop state and prioritized slow-inner distillation queue."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        bench_means: dict[str, float] = {}
        if self.bench_map and self.baseline_items:
            grouped: dict[str, list[float]] = {}
            for item_id, sc in self.baseline_items.items():
                b_name = self.bench_map.get(item_id)
                if b_name is not None:
                    grouped.setdefault(b_name, []).append(sc)
            for b_name in sorted(grouped):
                vals = grouped[b_name]
                bench_means[b_name] = sum(vals) / float(len(vals))

        esm_stats: dict[str, Any] | None = None
        if self.esm_bank is not None:
            active_entries = 0
            total_entries = 0
            for lyr in self.esm_bank.anchor_layers:
                ledger = self.esm_bank.anchor(lyr).ledger
                total_entries += len(ledger)
                active_entries += sum(1 for e in ledger if e.active)
            esm_stats = {
                "anchor_layers": list(self.esm_bank.anchor_layers),
                "shard_bytes": int(self.esm_bank.shard_bytes()),
                "shard_mib": float(self.esm_bank.shard_mib()),
                "active_ledger_entries": active_entries,
                "total_ledger_entries": total_entries,
            }

        engram_bank_stats: dict[str, Any] | None = None
        if self.engram_bank is not None:
            bank_layers = [int(lyr) for lyr in getattr(self.engram_bank, "anchor_layers", ())]
            param_sum = (
                _sanitize_meta(self.engram_bank.param_summary())
                if callable(getattr(self.engram_bank, "param_summary", None))
                else {}
            )
            scope_proto_counts: dict[str, int] = {}
            if callable(getattr(self.engram_bank, "anchor", None)):
                for lyr in bank_layers:
                    anc = self.engram_bank.anchor(lyr)
                    sp = getattr(anc, "scope_prototypes", None)
                    if isinstance(sp, torch.Tensor):
                        scope_proto_counts[f"L{lyr}"] = int(sp.shape[0])
            engram_bank_stats = {
                "anchor_layers": bank_layers,
                "param_summary": param_sum,
                "scope_prototype_counts": scope_proto_counts,
            }

        engram_stats: dict[str, Any] = {
            "attached": self.engram_bank is not None,
            "promoted_engram": int(self._promoted_engram_count),
            "rejected_engram": int(self._rejected_engram_count),
            "rollback_engram": int(self._rollback_engram_count),
            "graduated_engram_rules": len(self.graduated_engram_rules),
            "anchor_layers": engram_bank_stats["anchor_layers"] if engram_bank_stats is not None else [],
            "scope_prototype_counts": (
                engram_bank_stats["scope_prototype_counts"] if engram_bank_stats is not None else {}
            ),
            "param_summary": engram_bank_stats["param_summary"] if engram_bank_stats is not None else None,
        }

        state_summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "cycle_count": int(self._cycle_count),
            "config": self.config.to_dict(),
            "counts": {
                "promoted_kv": int(self._promoted_kv_count),
                "rejected_kv": int(self._rejected_kv_count),
                "salience_rejected_kv": int(self._salience_rejected_kv_count),
                "promoted_esm": int(self._promoted_esm_count),
                "rejected_esm": int(self._rejected_esm_count),
                "rollback_esm": int(self._rollback_esm_count),
                "promoted_engram": int(self._promoted_engram_count),
                "rejected_engram": int(self._rejected_engram_count),
                "rollback_engram": int(self._rollback_engram_count),
                "graduated_rules": len(self.graduated_rules),
                "graduated_engram_rules": len(self.graduated_engram_rules),
                "history_events": len(self.history),
            },
            "baseline_summary": {
                "n_items": len(self.baseline_items),
                "mean_score": (
                    sum(self.baseline_items.values()) / float(len(self.baseline_items))
                    if self.baseline_items
                    else 0.0
                ),
                "n_pinned_passed": len(self.pinned_passed),
                "bench_means": bench_means,
            },
            "kv_store_stats": self.kv_store.memory_stats(),
            "esm_bank_stats": esm_stats,
            "engram_bank_stats": engram_bank_stats,
            "engram_stats": engram_stats,
            "regret_tracker_summary": self._regret_summary(),
            "graduated_rules": [_sanitize_meta(r) for r in self.graduated_rules],
            "graduated_engram_rules": [_sanitize_meta(r) for r in self.graduated_engram_rules],
        }

        queue_records: list[dict[str, Any]] = []

        # 1a. Graduated ESM rules -> slow-inner MoE-Engram consolidation queue
        for rule in self.graduated_rules:
            outcome_d = rule.get("outcome") or {}
            sh_score = float(outcome_d.get("soft_hurt_score", 0.0))
            n_fixed = int(outcome_d.get("n_newly_fixed", 0))
            priority = 2.0 + max(0.0, sh_score) + 0.1 * float(n_fixed)
            queue_records.append(
                {
                    "record_type": "graduated_rule",
                    "item_id": str(rule["blob_id"]),
                    "blob_id": str(rule["blob_id"]),
                    "regret_bucket": REGRET_PINNED_PASS,
                    "priority": float(priority),
                    "compiled_entries": rule.get("compiled_entries", []),
                    "max_post_leakage": float(rule.get("max_post_leakage", 0.0)),
                    "soft_hurt_score": sh_score,
                    "topic_tags": [str(t) for t in (rule.get("topic_tags") or ())],
                    "rule_meta": _sanitize_meta(rule.get("rule_meta", {})),
                }
            )

        # 1b. Graduated Tier-3 MoE-Engram rules -> consolidated parametric memory ledger
        for rule in self.graduated_engram_rules:
            outcome_d = rule.get("outcome") or {}
            sh_score = float(outcome_d.get("soft_hurt_score", 0.0))
            n_fixed = int(outcome_d.get("n_newly_fixed", 0))
            priority = 2.2 + max(0.0, sh_score) + 0.1 * float(n_fixed)
            queue_records.append(
                {
                    "record_type": "graduated_engram_rule",
                    "item_id": str(rule["blob_id"]),
                    "blob_id": str(rule["blob_id"]),
                    "regret_bucket": REGRET_PINNED_PASS,
                    "priority": float(priority),
                    "anchor_layers": list(rule.get("anchor_layers") or ()),
                    "expert_ids": list(rule.get("expert_ids") or ()),
                    "target_tag": str(rule.get("target_tag", "")),
                    "soft_hurt_score": sh_score,
                    "topic_tags": [str(t) for t in (rule.get("topic_tags") or ())],
                    "rule_meta": _sanitize_meta(rule.get("rule_meta", {})),
                }
            )

        # 2. Newly hurt & chronic unsolved items -> slow-inner targeted RL / curriculum sculpting queue
        emitted_hurt: set[str] = set()
        candidate_ids = sorted(set(self.regret_tracker.states) | set(self._hurt_event_counts))
        for item_id in candidate_ids:
            st = self.regret_tracker.states.get(item_id)
            hurt_cnt = int(self._hurt_event_counts.get(item_id, 0))
            bucket = self._classify_regret_bucket(item_id)
            if hurt_cnt > 0 or bucket == REGRET_NEWLY_HURT:
                drop_mag = max(0.0, (st.best_pass_rate - st.last_pass_rate)) if st is not None else 1.0
                priority = 3.0 + self.config.soft_hurt.lambda_hurt * drop_mag + 0.25 * float(max(1, hurt_cnt))
                emitted_hurt.add(item_id)
                queue_records.append(
                    {
                        "record_type": "newly_hurt_item",
                        "item_id": item_id,
                        "benchmark": self.bench_map.get(item_id),
                        "regret_bucket": REGRET_NEWLY_HURT,
                        "priority": float(priority),
                        "hurt_events": hurt_cnt,
                        "baseline_score": (
                            float(self.baseline_items[item_id]) if item_id in self.baseline_items else None
                        ),
                        "best_pass_rate": float(st.best_pass_rate) if st is not None else None,
                        "last_pass_rate": float(st.last_pass_rate) if st is not None else None,
                    }
                )
            elif (
                st is not None
                and (not st.ever_passed)
                and st.consec_fails >= self.config.chronic_fail_streak
                and item_id not in emitted_hurt
            ):
                priority = 1.0 + 0.1 * float(min(st.consec_fails, 10))
                queue_records.append(
                    {
                        "record_type": "chronic_unsolved_item",
                        "item_id": item_id,
                        "benchmark": self.bench_map.get(item_id),
                        "regret_bucket": REGRET_UNSOLVED_CHRONIC,
                        "priority": float(priority),
                        "consec_fails": int(st.consec_fails),
                        "seen": int(st.seen),
                        "baseline_score": (
                            float(self.baseline_items[item_id]) if item_id in self.baseline_items else None
                        ),
                    }
                )

        queue_records.sort(key=lambda r: (-float(r["priority"]), str(r["record_type"]), str(r["item_id"])))

        state_path = out_path / "guard_outer_state.json"
        queue_path = out_path / "slow_inner_distill_queue.jsonl"

        state_path.write_text(json.dumps(state_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with queue_path.open("w", encoding="utf-8") as qf:
            for rec in queue_records:
                qf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "out_dir": str(out_path),
            "state_path": str(state_path),
            "queue_path": str(queue_path),
            "n_queue_records": len(queue_records),
            "state": state_summary,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize controller state into a JSON-compatible dictionary for cross-session persistence."""
        return {
            "schema_version": SCHEMA_VERSION,
            "config": self.config.to_dict(),
            "baseline_items": {str(k): float(v) for k, v in sorted(self.baseline_items.items())},
            "bench_map": {str(k): str(v) for k, v in sorted(self.bench_map.items())},
            "pinned_passed": sorted(self.pinned_passed),
            "regret_tracker": self.regret_tracker.state_dict(),
            "history": [_sanitize_meta(h) for h in self.history],
            "graduated_rules": [_sanitize_meta(r) for r in self.graduated_rules],
            "graduated_engram_rules": [_sanitize_meta(r) for r in self.graduated_engram_rules],
            "admitted_rule_meta": {
                str(k): _sanitize_meta(v) for k, v in sorted(self.admitted_rule_meta.items())
            },
            "admitted_rule_signatures": sorted(self._admitted_rule_signatures),
            "hurt_event_counts": {str(k): int(v) for k, v in sorted(self._hurt_event_counts.items())},
            "counts": {
                "cycle_count": int(self._cycle_count),
                "promoted_kv": int(self._promoted_kv_count),
                "rejected_kv": int(self._rejected_kv_count),
                "salience_rejected_kv": int(self._salience_rejected_kv_count),
                "promoted_esm": int(self._promoted_esm_count),
                "rejected_esm": int(self._rejected_esm_count),
                "rollback_esm": int(self._rollback_esm_count),
                "promoted_engram": int(self._promoted_engram_count),
                "rejected_engram": int(self._rejected_engram_count),
                "rollback_engram": int(self._rollback_engram_count),
            },
            "clock": float(self._clock),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore controller state from a dictionary produced by `state_dict()`."""
        if "config" in state and isinstance(state["config"], Mapping):
            self.config = GuardOuterConfig.from_dict(state["config"])
        self.baseline_items = {
            str(k): _clamp01(v) for k, v in (state.get("baseline_items") or {}).items()
        }
        self.bench_map = {str(k): str(v) for k, v in (state.get("bench_map") or {}).items()}
        self.pinned_passed = {str(k) for k in (state.get("pinned_passed") or ())}
        if isinstance(state.get("regret_tracker"), Mapping):
            self.regret_tracker.load_state_dict(dict(state["regret_tracker"]))
        self.history = [dict(h) for h in (state.get("history") or ()) if isinstance(h, Mapping)]
        self.graduated_rules = [
            dict(r) for r in (state.get("graduated_rules") or ()) if isinstance(r, Mapping)
        ]
        self.graduated_engram_rules = [
            dict(r) for r in (state.get("graduated_engram_rules") or ()) if isinstance(r, Mapping)
        ]
        self.admitted_rule_meta = {
            str(k): dict(v)
            for k, v in (state.get("admitted_rule_meta") or {}).items()
            if isinstance(v, Mapping)
        }
        self._admitted_rule_signatures = {str(s) for s in (state.get("admitted_rule_signatures") or ())}
        self._hurt_event_counts = {
            str(k): int(v) for k, v in (state.get("hurt_event_counts") or {}).items()
        }
        counts = state.get("counts") or {}
        self._cycle_count = int(counts.get("cycle_count", 0))
        self._promoted_kv_count = int(counts.get("promoted_kv", 0))
        self._rejected_kv_count = int(counts.get("rejected_kv", 0))
        self._salience_rejected_kv_count = int(counts.get("salience_rejected_kv", 0))
        self._promoted_esm_count = int(counts.get("promoted_esm", 0))
        self._rejected_esm_count = int(counts.get("rejected_esm", 0))
        self._rollback_esm_count = int(counts.get("rollback_esm", 0))
        self._promoted_engram_count = int(counts.get("promoted_engram", 0))
        self._rejected_engram_count = int(counts.get("rejected_engram", 0))
        self._rollback_engram_count = int(counts.get("rollback_engram", 0))
        self._clock = float(state.get("clock", 0.0))


__all__ = [
    "SCHEMA_VERSION",
    "FailureLedgerRuleProposer",
    "GuardEngramGraduationResult",
    "GuardGraduationResult",
    "GuardOuterConfig",
    "GuardProposalResult",
    "LSANLGuardOuterLoop",
    "ReflectiveRuleProposal",
    "SoftHurtGateConfig",
    "SoftHurtOutcome",
    "evaluate_soft_hurt",
]
