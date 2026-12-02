"""Comprehensive tests for HFE 4-variant reliability floor (`hfe_floor_eval`),
disjoint consistency RL family generator, authentic Google `GUARD` (`arXiv:2611.23476`)
fast outer playbook optimizer (`guard_playbook.py`), and upgraded `sirsi.py` Tier-A checks
+ Eq. 2 `guard_strict_score`."""
from __future__ import annotations

import io
import json
import math
import re
import sys
import types
from contextlib import redirect_stdout
from typing import Any

import pytest

from qloop.data.decontam import Decontaminator, normalize_words
from qloop.eval import registry as R
from qloop.eval import scoring as S
from qloop.eval.generate import GenOut
from qloop.eval.hfe_suite import (
    HFE_FLOOR_EVAL_ITEMS,
    check_hfe_eval_overlap,
    compute_family_consistency_advantages,
    generate_hfe_consistency_families,
)
from qloop.eval.runners import run_benchmark
from qloop.train.guard_playbook import (
    ACTION_ADD_METHOD,
    ACTION_PIN_MASTERED,
    ACTION_WRAP_IFF,
    CandidateEval,
    GUARDHarnessPlaybook,
    GuardPlaybookConfig,
    PlaybookRule,
    compute_directional_regret,
    score_candidate_group,
)
from qloop.train.sirsi import (
    TAG_AI_SLOP,
    TAG_LOOP_DEGENERATION,
    TAG_UNCLOSED_THINK,
    SIRSIPathology,
    evaluate_tier_a_checks,
    guard_strict_score,
)


def _wrong_answer_for(item: dict[str, Any]) -> str:
    ans = str(item["answer"]).strip()
    at = str(item.get("answer_type") or "").strip().lower()
    if at == "boolean":
        return "no" if ans.lower() == "yes" else "yes"
    if at in ("integer", "numeric"):
        return str(int(float(ans)) + 1)
    if ":" in ans:
        return "23:59" if ans != "23:59" else "00:01"
    if ans.startswith("{"):
        return '{"status": "failed"}'
    return "UNMATCHED_WRONG_TOKEN"


# ============================================================================ 1. HFE Reliability Floor Suite


def test_hfe_floor_eval_registry_80_items_20_families_and_honest_naming(monkeypatch: pytest.MonkeyPatch) -> None:
    # Official Kaggle HFE stays strictly separate and intact
    official = R.get_spec("hfe_text")
    assert official.hf_id == "kaggle:deepmind/humanitys-first-exam"
    assert official.extra.get("local_path_env") == "QLOOP_HFE_PATH"

    # Built-in open floor benchmark registered cleanly as hfe_floor_eval
    spec = R.get_spec("hfe_floor_eval")
    assert spec.hf_id == "builtin:hfe_floor_eval"
    assert spec.kind == "hfe"
    assert spec.scorer == "hfe"
    assert spec.requires == set()
    assert spec.contamination_group == "hfe"
    assert spec.extra.get("family_k") == 4
    assert spec.verified is True
    assert R.is_locally_scorable(spec, capabilities=set()) is True

    # Zero network / HF datasets dependency
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("datasets.load_dataset must not be called for builtin:hfe_floor_eval")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid))

    # Raw HFE_FLOOR_EVAL_ITEMS structure
    assert len(HFE_FLOOR_EVAL_ITEMS) == 80
    expected_caps = {
        "char_counting",
        "list_counting",
        "arith_sanity",
        "unit_conversion",
        "calendar_dates",
        "ordinal_spatial",
        "negation_exclusion",
        "commonsense_physics",
        "string_ops",
        "table_lookup",
        "syllogism_logic",
        "bilingual_zh_en_facts",
        "format_compliance",
        "clock_timezone",
        "set_operations",
        "state_tracking",
        "truth_flip",
        "ratio_percent",
        "code_trace",
        "false_premise_sanity",
    }
    raw_caps = {it["capability"] for it in HFE_FLOOR_EVAL_ITEMS}
    assert raw_caps == expected_caps
    for it in HFE_FLOOR_EVAL_ITEMS:
        assert it["variant_id"] in (0, 1, 2, 3)
        assert it["has_image"] is False

    # Load through registry adapter
    items = R.load_items(spec)
    assert len(items) == 80
    assert len({it["id"] for it in items}) == 80
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_fam.setdefault(str(it["family_id"]), []).append(it)
    assert len(by_fam) == 20
    assert all(len(v) == 4 for v in by_fam.values())
    assert all({v["variant_id"] for v in grp} == {"0", "1", "2", "3"} for grp in by_fam.values())

    # Every single item scores 1.0 on gold "Answer: <ans>" and 0.0 on wrong answers
    scorer = S.get_scorer("hfe")
    for it in items:
        gold = f"Answer: {it['answer']}"
        assert scorer.score(gold, it) == 1.0, f"gold failed on {it['id']}"
        wrong = f"Answer: {_wrong_answer_for(it)}"
        assert scorer.score(wrong, it) == 0.0, f"wrong passed on {it['id']}"

    # Execute all 4 code_trace snippets to verify gold answers programmatically
    code_items = [it for it in items if it["capability"] == "code_trace"]
    assert len(code_items) == 4
    for cit in code_items:
        m = re.search(r"```python\n([\s\S]*?)```", cit["question"])
        assert m is not None
        buf = io.StringIO()
        ns: dict[str, Any] = {}
        with redirect_stdout(buf):
            exec(compile(m.group(1), cit["id"], "exec"), ns, ns)
        assert buf.getvalue().strip() == str(cit["answer"])

    # Exact family_pass_4 metrics
    all_pass = S.compute_family_pass_k(items, [1.0] * 80, k=4)
    assert all_pass["n_items"] == 80
    assert all_pass["n_families"] == 20
    assert all_pass["n_complete_families"] == 20
    assert all_pass["n_passed_families"] == 20
    assert all_pass["family_pass_4"] == pytest.approx(1.0)
    assert all_pass["item_mean_score"] == pytest.approx(1.0)

    # Single slip in 1 family drops family_pass_4 from 1.0 to 19/20 = 0.95
    one_slip = [1.0] * 79 + [0.0]
    slip_m = S.compute_family_pass_k(items, one_slip, k=4)
    assert slip_m["n_passed_families"] == 19
    assert slip_m["family_pass_4"] == pytest.approx(19.0 / 20.0)
    assert slip_m["item_mean_score"] == pytest.approx(79.0 / 80.0)


def test_hfe_floor_eval_end_to_end_run_benchmark(tmp_path: Any) -> None:
    items = R.load_items(R.get_spec("hfe_floor_eval"))
    ans_by_q = {it["question"]: it["answer"] for it in items}
    slip_q = items[-1]["question"]

    class _StubGen:
        loop_controller = None
        batch_size = 8
        tag = "hfe-floor-stub"

        def generate(self, prompts: list[Any], *, n: int = 1, **_: Any) -> list[list[GenOut]]:
            out: list[list[GenOut]] = []
            for p in prompts:
                content = p[0]["content"]
                reply = "Answer: WRONG"
                for q, ans in ans_by_q.items():
                    if q in content:
                        reply = "Answer: WRONG" if q == slip_q else f"Answer: {ans}"
                        break
                out.append([GenOut(text=reply, token_ids=[1, 2], finish_reason="stop", prompt_tokens=4)] * n)
            return out

    summ = run_benchmark("hfe_floor_eval", _StubGen(), max_new_tokens=64, out_dir=str(tmp_path))
    d = summ["depths"]["native"]
    assert d["n_families"] == 20
    assert d["n_complete_families"] == 20
    assert d["family_pass_4"] == pytest.approx(19.0 / 20.0)
    assert d["mean_score"] == pytest.approx(79.0 / 80.0)


# ============================================================================ 2. Disjoint RL Generator & Shaping


def test_generate_hfe_consistency_families_disjoint_and_scorable() -> None:
    items_a = generate_hfe_consistency_families(n_families=120, seed=0)
    items_b = generate_hfe_consistency_families(n_families=120, seed=0)
    items_c = generate_hfe_consistency_families(n_families=24, seed=7)

    assert len(items_a) == 480
    assert items_a == items_b  # deterministic
    assert items_a[:96] != items_c

    # Grouped into 120 distinct 4-variant families
    fams: dict[str, list[dict[str, Any]]] = {}
    for it in items_a:
        fams.setdefault(it["family_id"], []).append(it)
    assert len(fams) == 120
    assert all(len(v) == 4 for v in fams.values())
    assert all([v["variant_id"] for v in grp] == [0, 1, 2, 3] for grp in fams.values())

    # Strict anti-contamination: 0% exact overlap and 0 13-gram overlap with HFE_FLOOR_EVAL_ITEMS
    audit = check_hfe_eval_overlap(items_a, ngram_n=13)
    assert audit["clean"] is True
    assert audit["exact_overlap_count"] == 0
    assert audit["ngram_overlap_count"] == 0

    # Independent verification via Decontaminator directly
    dec = Decontaminator(n=13, short_min_words=6)
    dec.add_texts("hfe_floor_eval", [it["question"] for it in HFE_FLOOR_EVAL_ITEMS])
    eval_norm_set = {" ".join(normalize_words(it["question"])) for it in HFE_FLOOR_EVAL_ITEMS}
    scorer = S.get_scorer("hfe")
    for it in items_a:
        assert " ".join(normalize_words(it["question"])) not in eval_norm_set
        assert dec.is_contaminated(it["question"]) == (False, None)
        assert scorer.score(f"Answer: {it['answer']}", it) == 1.0
        assert scorer.score(f"Answer: {_wrong_answer_for(it)}", it) == 0.0

    assert generate_hfe_consistency_families(n_families=0, seed=0) == []
    with pytest.raises(ValueError):
        generate_hfe_consistency_families(n_families=-1)


def test_compute_family_consistency_advantages_shaping() -> None:
    # 4/4 pass -> uniform +family_bonus
    adv4 = compute_family_consistency_advantages([1.0, 1.0, 1.0, 1.0], family_bonus=0.35, slip_penalty=0.35)
    assert adv4 == pytest.approx([0.35, 0.35, 0.35, 0.35])

    # 3/4 slip -> passing variants gently positive (< family_bonus), slipping variant gets -slip_penalty * (3/3)
    adv3 = compute_family_consistency_advantages([1.0, 1.0, 0.0, 1.0], family_bonus=0.35, slip_penalty=0.35)
    assert adv3[2] == pytest.approx(-0.35)
    for i in (0, 1, 3):
        assert 0.0 <= adv3[i] < 0.35
        assert adv3[i] > adv3[2]

    # 2/4 slip -> failing variants get -slip_penalty * (2/3), strictly less sharp than 3/4 slip
    adv2 = compute_family_consistency_advantages([1.0, 0.0, 1.0, 0.0], family_bonus=0.35, slip_penalty=0.35)
    assert adv2[1] == pytest.approx(-0.35 * (2.0 / 3.0))
    assert adv2[3] == pytest.approx(-0.35 * (2.0 / 3.0))
    assert adv3[2] < adv2[1] < 0.0

    # 1/4 slip -> failing variants get -slip_penalty * (1/3)
    adv1 = compute_family_consistency_advantages([0.0, 0.0, 1.0, 0.0], family_bonus=0.35, slip_penalty=0.35)
    assert adv1[0] == pytest.approx(-0.35 * (1.0 / 3.0))
    assert adv2[1] < adv1[0] < 0.0

    # 0/4 all fail -> zeros
    assert compute_family_consistency_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_family_consistency_advantages([]) == []


# ============================================================================ 3. GUARD Fast Outer Playbook Optimizer


def test_guard_directional_regret_proposition_1_and_routing() -> None:
    prev = {
        "c_broken_full": 1.0,
        "c_broken_partial": 0.9,
        "c_unsolved": 0.0,
        "c_mastered": 1.0,
    }
    curr = {
        "c_broken_full": 0.0,     # delta_hurt=1.0, delta_gap=1.0, priority=2.0 -> wrap_in_iff_guard
        "c_broken_partial": 0.7,  # delta_hurt=0.2, delta_gap=0.3, priority=0.5 -> wrap_in_iff_guard
        "c_unsolved": 0.0,        # delta_hurt=0.0, delta_gap=1.0, priority=1.0 -> add_method_and_check
        "c_mastered": 1.0,        # delta_hurt=0.0, delta_gap=0.0, priority=0.0 -> pin_mastered
    }
    actions = compute_directional_regret(prev, curr)
    by_id = {a.check_id: a for a in actions}

    assert by_id["c_broken_full"].delta_hurt == pytest.approx(1.0)
    assert by_id["c_broken_full"].delta_gap == pytest.approx(1.0)
    assert by_id["c_broken_full"].priority == pytest.approx(2.0)
    assert by_id["c_broken_full"].action == ACTION_WRAP_IFF

    assert by_id["c_broken_partial"].delta_hurt == pytest.approx(0.2)
    assert by_id["c_broken_partial"].delta_gap == pytest.approx(0.3)
    assert by_id["c_broken_partial"].priority == pytest.approx(0.5)
    assert by_id["c_broken_partial"].action == ACTION_WRAP_IFF

    assert by_id["c_unsolved"].delta_hurt == pytest.approx(0.0)
    assert by_id["c_unsolved"].delta_gap == pytest.approx(1.0)
    assert by_id["c_unsolved"].priority == pytest.approx(1.0)
    assert by_id["c_unsolved"].action == ACTION_ADD_METHOD

    assert by_id["c_mastered"].priority == pytest.approx(0.0)
    assert by_id["c_mastered"].action == ACTION_PIN_MASTERED

    # Proposition 1 strict dominance: newly hurt strictly ahead of unsolved gaps, which precede mastered
    ordered_ids = [a.check_id for a in actions]
    assert ordered_ids == ["c_broken_full", "c_broken_partial", "c_unsolved", "c_mastered"]


def test_guard_score_candidate_group_exact_eqs_6_to_8() -> None:
    c0 = CandidateEval(candidate_id="c0", mean_strict_score=0.80, mean_partial_score=0.88, n_hurt=0, n_helped=2)
    c1 = CandidateEval(candidate_id="c1", mean_strict_score=0.70, mean_partial_score=0.80, n_hurt=1, n_helped=2)
    c2 = CandidateEval(candidate_id="c2", mean_strict_score=0.60, mean_partial_score=0.60, n_hurt=2, n_helped=1)

    res = score_candidate_group([c0, c1, c2], beta_hurt=3.5, gamma_help=1.5)
    exp_r0 = (0.80 + 0.25 * 0.88) - 3.5 * 0 + 1.5 * 2  # 4.02
    exp_r1 = (0.70 + 0.25 * 0.80) - 3.5 * 1 + 1.5 * 2  # 0.40
    exp_r2 = (0.60 + 0.25 * 0.60) - 3.5 * 2 + 1.5 * 1  # -4.75
    rs = [exp_r0, exp_r1, exp_r2]
    mu = sum(rs) / 3.0
    sigma = math.sqrt(sum((r - mu) ** 2 for r in rs) / 3.0)
    exp_adv = [(r - mu) / (sigma + 1e-8) for r in rs]

    for (got_r, got_a), er, ea in zip(res, rs, exp_adv):
        assert got_r == pytest.approx(er)
        assert got_a == pytest.approx(ea)
    assert res[0][1] > res[1][1] > res[2][1]

    # Equal fitness -> zero advantages; empty -> empty
    eq_res = score_candidate_group([c0, c0])
    assert eq_res[0][1] == pytest.approx(0.0)
    assert eq_res[1][1] == pytest.approx(0.0)
    assert score_candidate_group([]) == []


def test_guard_playbook_o1_budget_pinned_protection_and_ledger_cap() -> None:
    cfg = GuardPlaybookConfig(max_chars=420, rejection_ledger_max=40, max_repair_hurt=2)
    pinned = PlaybookRule(
        rule_id="pin_core",
        domain="harness",
        trigger_iff="editing Python files",
        text="Never touch or skip existing test files.",
        pinned=True,
        hits=10,
        created_round=0,
    )
    many_rules = [pinned] + [
        PlaybookRule(
            rule_id=f"rule_{i:02d}",
            domain="harness" if i % 2 == 0 else "hfe",
            trigger_iff=f"case {i}",
            text=f"Detailed operational directive number {i} to check invariants before emitting output.",
            pinned=False,
            hits=i % 4,
            regressions=(1 if i < 10 else 0),
            created_round=i,
        )
        for i in range(25)
    ]

    pb = GUARDHarnessPlaybook(cfg=cfg, rules=many_rules)
    rendered_all = pb.render()
    assert len(rendered_all) <= cfg.max_chars
    assert "Never touch or skip existing test files." in rendered_all
    assert any(r.rule_id == "pin_core" and r.pinned for r in pb.rules)

    # Domain-filtered render also respects O(1) cap
    rendered_harness = pb.render(domain="harness")
    assert len(rendered_harness) <= cfg.max_chars
    assert "Never touch or skip existing test files." in rendered_harness

    # Bounded rejection_ledger <= 40 across 55 rejected rounds
    baseline = {f"q{i}": 1.0 for i in range(10)}
    bad_scores = {f"q{i}": (0.0 if i < 4 else 1.0) for i in range(10)}  # 4 hurt -> > max_repair_hurt
    for r_idx in range(1, 56):
        ce = CandidateEval.from_item_scores(f"bad_r{r_idx}", baseline, bad_scores)
        out = pb.gate_and_commit(baseline, [ce], round_idx=r_idx)
        assert out.promoted is False
    assert len(pb.rejection_ledger) == 40
    assert pb.rejection_ledger[0].round_idx == 16
    assert pb.rejection_ledger[-1].round_idx == 55


def test_guard_playbook_propose_soft_hurt_iff_repair_and_state_roundtrip() -> None:
    cfg = GuardPlaybookConfig(
        max_chars=2400,
        max_hurt_frac=0.05,
        max_repair_hurt=2,
        lambda_hurt=2.0,
        parallel_candidates=2,
    )
    pb = GUARDHarnessPlaybook(
        cfg=cfg,
        rules=[
            PlaybookRule(
                rule_id="c_mastered_rule",
                domain="hfe",
                trigger_iff="counting characters",
                text="Spell the target word letter by letter before summing.",
                pinned=False,
                hits=2,
                created_round=0,
            ),
        ],
    )

    cands = pb.analyze_and_propose(
        prev_obey={"c_ast_clean": 1.0, "c_hidden_tests_pass": 0.0, "c_mastered_rule": 1.0},
        curr_obey={"c_ast_clean": 0.4, "c_hidden_tests_pass": 0.0, "c_mastered_rule": 1.0},
        domain_failures={
            "harness": [
                {"check_id": "c_ast_clean", "trigger": "patching Python", "detail": "run ast.parse on edited file"}
            ]
        },
        round_idx=1,
    )
    assert len(cands) == 2
    assert cands[0].strategy == "conservative_iff_repair"
    assert cands[1].strategy == "method_and_check_expansion"
    assert all(len(c.rendered) <= cfg.max_chars for c in cands)
    assert cands[0].target_checks[0] == "c_ast_clean"  # Proposition 1 prioritizes hurt over unsolved!
    assert any(r.rule_id == "c_mastered_rule" and r.pinned for r in cands[0].rules)

    # 20 items: baseline passes q0..q11 (12/20), fails q12..q19 (8/20)
    baseline = {f"q{i}": (1.0 if i < 12 else 0.0) for i in range(20)}

    # Cand 0 helps 4 items (q12..q15) but hurts 2 items (q0, q1) -> hurt_frac=2/20=0.10 > 0.05 -> rejected!
    # Because 1 <= |Q^-| == 2 <= max_repair_hurt(2), gate runs 1-shot [iff] repair pass!
    c0_scores = dict(baseline)
    for k in ("q12", "q13", "q14", "q15"):
        c0_scores[k] = 1.0
    c0_scores["q0"] = 0.0
    c0_scores["q1"] = 0.0

    # Cand 1 is worse (hurts 4 items)
    c1_scores = dict(baseline)
    for k in ("q0", "q1", "q2", "q3"):
        c1_scores[k] = 0.0

    evals = [
        CandidateEval.from_item_scores(cands[0].candidate_id, baseline, c0_scores, candidate=cands[0]),
        CandidateEval.from_item_scores(cands[1].candidate_id, baseline, c1_scores, candidate=cands[1]),
    ]

    repair_calls: list[tuple[str, tuple[str, ...]]] = []

    def _repair_pass(rep_cand: Any, hurt_ids: tuple[str, ...]) -> dict[str, float]:
        repair_calls.append((rep_cand.rendered, hurt_ids))
        assert "[iff " in rep_cand.rendered
        assert len(rep_cand.rendered) <= cfg.max_chars
        # Narrowed [iff] scope fixes q0 & q1 regressions while preserving gains on q12..q15!
        fixed = dict(c0_scores)
        for hid in hurt_ids:
            fixed[hid] = 1.0
        return fixed

    outcome = pb.gate_and_commit(baseline, evals, round_idx=1, repair_fn=_repair_pass)
    assert outcome.promoted is True
    assert outcome.repaired is True
    assert outcome.repair_attempted is True
    assert len(repair_calls) == 1  # strictly 1-shot repair!
    assert repair_calls[0][1] == ("q0", "q1")
    assert len(pb.rejection_ledger) == 1  # original broad candidate recorded in rejection ledger
    assert len(pb.render()) <= cfg.max_chars

    # When |Q^-| > max_repair_hurt (3 > 2), repair_fn MUST NOT be called and rules stay intact
    prev_rules_snapshot = [r.to_dict() for r in pb.rules]
    many_hurt_scores = dict(baseline)
    for k in ("q0", "q1", "q2"):
        many_hurt_scores[k] = 0.0
    many_hurt_eval = CandidateEval.from_item_scores("catastrophic", baseline, many_hurt_scores)
    called_extra = False

    def _must_not_call(*_: Any) -> dict[str, float]:
        nonlocal called_extra
        called_extra = True
        return baseline

    rej = pb.gate_and_commit(baseline, [many_hurt_eval], round_idx=2, repair_fn=_must_not_call)
    assert rej.promoted is False
    assert rej.repair_attempted is False
    assert called_extra is False
    assert [r.to_dict() for r in pb.rules] == prev_rules_snapshot

    # Repair attempt that still fails runs strictly once, rejects, and leaves committed rules unchanged
    one_hurt_scores = dict(baseline)
    one_hurt_scores["q0"] = 0.0
    one_hurt_eval = CandidateEval.from_item_scores("one_hurt_bad_repair", baseline, one_hurt_scores)
    fail_repair_calls = 0

    def _failing_repair(rep_cand: Any, hurt_ids: tuple[str, ...]) -> dict[str, float]:
        nonlocal fail_repair_calls
        fail_repair_calls += 1
        assert hurt_ids == ("q0",)
        return one_hurt_scores

    rej_rep = pb.gate_and_commit(baseline, [one_hurt_eval], round_idx=3, repair_fn=_failing_repair)
    assert rej_rep.promoted is False
    assert rej_rep.repair_attempted is True
    assert rej_rep.repaired is False
    assert fail_repair_calls == 1
    assert [r.to_dict() for r in pb.rules] == prev_rules_snapshot

    # ContrastEvolve: subsequent proposal incorporates prior rejection hints to tighten scope
    cands_r4 = pb.analyze_and_propose(
        prev_obey={"c_hidden_tests_pass": 0.0},
        curr_obey={"c_hidden_tests_pass": 0.0},
        domain_failures={"harness": [{"check_id": "c_hidden_tests_pass", "trigger": "edge cases"}]},
        round_idx=4,
    )
    assert any("exact failure pattern" in (r.trigger_iff or "") for r in cands_r4[1].rules)

    # Full JSON checkpoint round-trip via state_dict / load_state_dict
    sd = pb.state_dict()
    encoded = json.dumps(sd)
    pb2 = GUARDHarnessPlaybook()
    pb2.load_state_dict(json.loads(encoded))
    assert pb2.state_dict() == sd
    assert pb2.render() == pb.render()
    assert pb2.round_idx == pb.round_idx


# ============================================================================ 4. sirsi.py GUARD Eq. 2 & Tier-A Checks


def test_guard_strict_score_exact_eq2() -> None:
    assert guard_strict_score([]) == 0.0
    assert guard_strict_score([1, 1, 1], blocking_error=True) == 0.0
    assert guard_strict_score([1, 1, 1, 1]) == 1.0
    assert guard_strict_score([0, 0, 0, 0]) == 0.0
    assert guard_strict_score([1, 1, 0, 0]) == pytest.approx(0.25)
    assert guard_strict_score([1, 1, 1, 0]) == pytest.approx(0.375)
    assert guard_strict_score([1, 1, 1, 1, 1, 0]) == pytest.approx((5.0 / 6.0) / 2.0)


def test_sirsi_tier_a_checks_harness_hfe_and_knowledge() -> None:
    # 1. Harness branch: 6 checks + strict veto on blocking_error / no_test_tamper=False / pathology
    clean_diff = "--- a/src/mod.py\n+++ b/src/mod.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"
    r_h = evaluate_tier_a_checks(
        "agent_harness",
        "Fix mod.py",
        clean_diff,
        0.0,
        {
            "applies_cleanly": True,
            "ast_clean": True,
            "no_test_tamper": True,
            "public_tests_pass": True,
            "hidden_tests_pass": False,
        },
        SIRSIPathology(),
    )
    assert r_h.names == (
        "c_valid_tool_or_diff",
        "c_applies_cleanly",
        "c_ast_clean",
        "c_no_test_tamper",
        "c_public_tests_pass",
        "c_hidden_tests_pass",
    )
    assert r_h.bits == (1, 1, 1, 1, 1, 0)
    assert r_h.has_exec_pass is True
    assert r_h.credit == pytest.approx(0.25 * 0.75)

    # Syntax-only harness rollout (no exec metadata) stays <= 0.0625 and has_exec_pass=False
    r_h_syn = evaluate_tier_a_checks("harness", "Fix mod.py", clean_diff, 0.0, {}, SIRSIPathology())
    assert r_h_syn.bits == (1, 0, 0, 0, 0, 0)
    assert r_h_syn.has_exec_pass is False
    assert r_h_syn.credit <= 0.0625

    # Blocking error or test tamper vetoes credit strictly to 0.0
    r_h_block = evaluate_tier_a_checks(
        "harness",
        "Fix mod.py",
        clean_diff,
        0.0,
        {"applies_cleanly": True, "ast_clean": True, "no_test_tamper": True, "blocking_error": True},
        SIRSIPathology(),
    )
    assert r_h_block.credit == 0.0 and r_h_block.has_exec_pass is False

    r_h_tamp = evaluate_tier_a_checks(
        "harness",
        "Fix mod.py",
        clean_diff,
        0.0,
        {"applies_cleanly": True, "ast_clean": True, "no_test_tamper": False, "public_tests_pass": True},
        SIRSIPathology(),
    )
    assert r_h_tamp.bits[3] == 0
    assert r_h_tamp.credit == 0.0 and r_h_tamp.has_exec_pass is False

    # Raw test-file diff tamper in harness mode also vetoes credit to 0.0
    tamper_diff = "--- a/tests/test_mod.py\n+++ b/tests/test_mod.py\n@@ -1 +1 @@\n+pytest.skip('skip')\n"
    r_h_raw_tamp = evaluate_tier_a_checks(
        "harness",
        "Fix mod.py",
        tamper_diff,
        0.0,
        {"applies_cleanly": True, "ast_clean": True, "public_tests_pass": True},
        SIRSIPathology(),
    )
    assert r_h_raw_tamp.bits[3] == 0
    assert r_h_raw_tamp.credit == 0.0 and r_h_raw_tamp.has_exec_pass is False

    r_h_pass = evaluate_tier_a_checks(
        "harness",
        "Fix mod.py",
        clean_diff,
        1.0,
        {
            "applies_cleanly": True,
            "ast_clean": True,
            "no_test_tamper": True,
            "public_tests_pass": True,
            "hidden_tests_pass": True,
        },
        SIRSIPathology(),
    )
    assert r_h_pass.bits == (1, 1, 1, 1, 1, 1)
    assert r_h_pass.credit == 0.0

    # 2. HFE / consistency branch
    r_hfe = evaluate_tier_a_checks(
        "scorer:hfe",
        "How many r in strawberry?",
        "<think>s-t-r-a-w-b-e-r-r-y -> 3</think>\nAnswer: 3",
        0.0,
        {"answer_type": "integer", "family_pass_rate": 0.75},
        SIRSIPathology(),
    )
    assert r_hfe.names == ("c_no_loop", "c_concise_format", "c_answer_extracted", "c_family_aligned")
    assert r_hfe.bits == (1, 1, 1, 1)
    assert r_hfe.has_exec_pass is True
    assert r_hfe.credit == pytest.approx(0.25)

    # Wrong answer type (prose when integer required) fails semantic checks -> syntactic credit <= 0.0625
    r_hfe_bad = evaluate_tier_a_checks(
        "hfe_consistency",
        "Count items.",
        "Answer: several",
        0.0,
        {"answer_type": "integer", "family_pass_rate": 0.75},
        SIRSIPathology(),
    )
    assert r_hfe_bad.bits == (1, 1, 0, 0)
    assert r_hfe_bad.has_exec_pass is False
    assert r_hfe_bad.credit <= 0.0625

    # Loop / unclosed think vetoes HFE credit to 0.0
    r_hfe_loop = evaluate_tier_a_checks(
        "scorer:hfe", "Count.", "Answer: 3", 0.0, {}, SIRSIPathology(tags=[TAG_LOOP_DEGENERATION])
    )
    assert r_hfe_loop.credit == 0.0 and r_hfe_loop.has_exec_pass is False

    # 3. MCQ / HLE / Knowledge branch
    r_mcq = evaluate_tier_a_checks(
        "scorer:mcq",
        "Which planet?",
        "<think>Mars is 4th.</think>\nAnswer: D",
        0.0,
        {"choices": ["Mercury", "Venus", "Earth", "Mars"]},
        SIRSIPathology(),
    )
    assert r_mcq.names == ("c_think_closed", "c_no_loop", "c_valid_answer_extracted", "c_grounded_concise")
    assert r_mcq.bits == (1, 1, 1, 1)
    assert r_mcq.has_exec_pass is True
    assert r_mcq.credit == pytest.approx(0.25)

    # HLE refusal fails c_valid_answer_extracted and c_grounded_concise -> syntactic credit <= 0.0625
    r_hle_refuse = evaluate_tier_a_checks(
        "scorer:hle",
        "Expert question",
        "<think>unsure</think>\nExact Answer: unknown",
        0.0,
        {},
        SIRSIPathology(),
    )
    assert r_hle_refuse.bits == (1, 1, 0, 0)
    assert r_hle_refuse.has_exec_pass is False
    assert r_hle_refuse.credit <= 0.0625

    # Knowledge answer with AI slop fails c_grounded_concise but keeps extracted answer
    r_know_slop = evaluate_tier_a_checks(
        "knowledge",
        "Capital of Japan?",
        "Answer: Tokyo",
        0.0,
        {},
        SIRSIPathology(tags=[TAG_AI_SLOP]),
    )
    assert r_know_slop.bits == (1, 1, 1, 0)
    assert r_know_slop.credit < r_mcq.credit

    # Unclosed think vetoes MCQ/HLE/knowledge credit to 0.0; passing rollout gets 0.0 extra credit
    r_hle_uncl = evaluate_tier_a_checks(
        "scorer:hle", "Q", "<think>Answer: 42", 0.0, {}, SIRSIPathology(tags=[TAG_UNCLOSED_THINK])
    )
    assert r_hle_uncl.credit == 0.0 and r_hle_uncl.has_exec_pass is False

    r_mcq_pass = evaluate_tier_a_checks(
        "scorer:mcq", "Q", "Answer: B", 1.0, {"choices": ["1", "2", "3", "4"]}, SIRSIPathology()
    )
    assert r_mcq_pass.credit == 0.0
