"""Tests for Nov 2026 benchmarks: Google DeepMind HFE (family_pass_4), built-in bilingual
human_presence_eval, and complete Nov 2026 decontamination registry coverage."""
from __future__ import annotations

import csv
import dataclasses
import json
import sys
import types
from typing import Any

import pytest

from qloop.data import mixture as M
from qloop.data import registry as DR
from qloop.data.decontam import Decontaminator
from qloop.eval import registry as R
from qloop.eval import scoring as S
from qloop.eval.generate import GenOut
from qloop.eval.runners import run_benchmark


class _PromptKeyedGenerator:
    """Deterministic stub generator mapping prompt substrings to scripted outputs."""

    def __init__(self, responses: dict[str, str], default: str = "Answer: wrong") -> None:
        self.responses = responses
        self.default = default
        self.loop_controller = None
        self.batch_size = 4
        self.tag = "prompt-keyed-stub"

    def _text_of(self, prompt: Any) -> str:
        if isinstance(prompt, list):
            parts = []
            for m in prompt:
                c = m.get("content", "")
                if isinstance(c, list):
                    parts.extend(str(p.get("text", "")) for p in c if isinstance(p, dict))
                else:
                    parts.append(str(c))
            return "\n".join(parts)
        return str(prompt)

    def generate(self, prompts: list[Any], *, n: int = 1, **_: Any) -> list[list[GenOut]]:
        out: list[list[GenOut]] = []
        for p in prompts:
            txt = self._text_of(p)
            reply = self.default
            for key, val in self.responses.items():
                if key in txt:
                    reply = val
                    break
            sample = GenOut(text=reply, token_ids=[1, 2, 3], finish_reason="stop", prompt_tokens=8)
            out.append([sample for _ in range(n)])
        return out


# ============================================================================ 1. DeepMind HFE


def test_hfe_specs_registered_and_local_scorability():
    hfe_text = R.get_spec("hfe_text")
    hfe_mm = R.get_spec("hfe")

    assert hfe_text.hf_id == "kaggle:deepmind/humanitys-first-exam"
    assert hfe_text.kind == "hfe"
    assert hfe_text.scorer == "hfe"
    assert hfe_text.requires == set()
    assert hfe_text.contamination_group == "hfe"
    assert hfe_text.max_new_tokens == 2048
    assert "Nov 24, 2026" in hfe_text.notes
    assert "228" in hfe_text.notes and "57" in hfe_text.notes and "family_pass_4" in hfe_text.notes
    assert R.is_locally_scorable(hfe_text, capabilities=set()) is True

    assert hfe_mm.hf_id == "kaggle:deepmind/humanitys-first-exam"
    assert hfe_mm.kind == "hfe"
    assert hfe_mm.scorer == "hfe"
    assert hfe_mm.requires == {"vision"}
    assert hfe_mm.contamination_group == "hfe"
    assert R.is_locally_scorable(hfe_mm, capabilities=set()) is False
    assert R.is_locally_scorable(hfe_mm, capabilities={"vision"}) is True


def test_adapt_hfe_schemas_and_multimodal_filtering():
    rows = [
        # Standard Kaggle/JSONL schema (text-only numeric)
        {
            "prompt_id": "hfe_01_v1",
            "family_id": "fam_arith_01",
            "variant_id": "v1",
            "capability": "elementary_math",
            "prompt": "What is 17 + 25?",
            "expected_answer": "42",
            "answer_type": "integer",
            "has_image": False,
        },
        # Alternate schema (MCQ with JSON-encoded choices + choice text answer)
        {
            "id": "hfe_02_v1",
            "family": "fam_logic_01",
            "variant": 2,
            "category": "commonsense",
            "question": "Which number is prime?",
            "choices": '["4", "6", "7", "9"]',
            "ground_truth": "7",
            "grader": "mcq",
        },
        # Multimodal row (filtered out of hfe_text, kept in hfe)
        {
            "prompt_id": "hfe_img_01",
            "family_id": "fam_vis_01",
            "variant_id": "v1",
            "capability": "spatial_vision",
            "prompt": "How many red cubes are shown?",
            "answer": "3",
            "image": "images/cubes_01.png",
        },
    ]

    text_items = R.load_items(R.get_spec("hfe_text"), offline_items=rows)
    assert [it["id"] for it in text_items] == ["hfe_01_v1", "hfe_02_v1"]
    assert text_items[0]["family_id"] == "fam_arith_01"
    assert text_items[0]["variant_id"] == "v1"
    assert text_items[0]["capability"] == "elementary_math"
    assert text_items[0]["answer"] == "42"
    assert text_items[1]["family_id"] == "fam_logic_01"
    assert text_items[1]["variant_id"] == "2"
    assert text_items[1]["choices"] == ["4", "6", "7", "9"]
    assert text_items[1]["answer"] == "C"  # exact choice text "7" -> C (not index!)

    all_items = R.load_items(R.get_spec("hfe"), offline_items=rows)
    assert [it["id"] for it in all_items] == ["hfe_01_v1", "hfe_02_v1", "hfe_img_01"]
    assert all_items[2]["has_image"] is True and all_items[2]["images"] == ["images/cubes_01.png"]

    # Prompt formatting: concise, no robotic fluff, MCQ vs direct vs vision
    p_short = R.hfe_prompt(text_items[0])
    assert len(p_short) == 1 and p_short[0]["role"] == "user"
    assert "What is 17 + 25?" in p_short[0]["content"] and "Answer:" in p_short[0]["content"]

    p_mcq = R.hfe_prompt(text_items[1])
    assert "A) 4" in p_mcq[0]["content"] and "C) 7" in p_mcq[0]["content"] and "Answer: X" in p_mcq[0]["content"]

    p_vis = R.hfe_prompt(all_items[2])
    assert isinstance(p_vis[0]["content"], list)
    assert p_vis[0]["content"][0] == {"type": "image", "image": "images/cubes_01.png"}


def test_hfe_local_jsonl_json_csv_loading_and_missing_env_error(tmp_path, monkeypatch):
    spec = R.get_spec("hfe_text")
    monkeypatch.delenv("QLOOP_HFE_PATH", raising=False)

    # Clear actionable error when QLOOP_HFE_PATH is unset
    with pytest.raises(RuntimeError, match=r"Kaggle Benchmarks.*QLOOP_HFE_PATH"):
        R.load_items(spec)

    # 1. Load local JSONL via QLOOP_HFE_PATH
    jsonl_path = tmp_path / "hfe_export.jsonl"
    raw_rows = [
        {"prompt_id": "f1_1", "family_id": "f1", "variant_id": "1", "capability": "counting",
         "prompt": "Count letters in 'apple'.", "expected_answer": "5", "has_image": False},
        {"prompt_id": "f1_img", "family_id": "f_img", "variant_id": "1", "capability": "vision",
         "prompt": "Count apples in photo.", "expected_answer": "3", "has_image": True},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("QLOOP_HFE_PATH", str(jsonl_path))

    loaded_text = R.load_items(spec)
    assert [it["id"] for it in loaded_text] == ["f1_1"]
    assert loaded_text[0]["answer"] == "5"
    loaded_mm = R.load_items(R.get_spec("hfe"))
    assert [it["id"] for it in loaded_mm] == ["f1_1", "f1_img"]

    # 2. Load local CSV via extra.local_path (takes precedence over env var)
    csv_path = tmp_path / "hfe_export.csv"
    fields = ["id", "family_id", "variant_id", "capability", "prompt", "answer", "has_image"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow({"id": "csv_1", "family_id": "fc1", "variant_id": "1", "capability": "bool",
                    "prompt": "Is 7 odd?", "answer": "yes", "has_image": "false"})
    csv_spec = dataclasses.replace(spec, extra={**spec.extra, "local_path": str(csv_path)})
    csv_items = R.load_items(csv_spec)
    assert len(csv_items) == 1 and csv_items[0]["id"] == "csv_1" and csv_items[0]["answer"] == "yes"

    # 3. Load wrapped JSON via extra.local_path
    json_path = tmp_path / "hfe_export.json"
    json_path.write_text(json.dumps({"items": [raw_rows[0]]}), encoding="utf-8")
    json_spec = dataclasses.replace(spec, extra={**spec.extra, "local_path": str(json_path)})
    assert [it["id"] for it in R.load_items(json_spec)] == ["f1_1"]

    # 4. Nonexistent path raises FileNotFoundError
    bad_spec = dataclasses.replace(spec, extra={**spec.extra, "local_path": str(tmp_path / "missing.jsonl")})
    with pytest.raises(FileNotFoundError):
        R.load_items(bad_spec)


def test_hfe_scorer_mcq_numeric_boolean_exact_and_thinking():
    scorer = S.get_scorer("hfe")
    assert isinstance(scorer, S.HFEScorer)
    assert isinstance(S.HFEScorer(), S.Scorer)

    # MCQ (letter, boxed, option text, with <think>)
    mcq_item = {"choices": ["Mercury", "Venus", "Earth", "Mars"], "answer": "D", "answer_type": "mcq"}
    assert scorer.score("<think>Not A, maybe B...</think>\nAnswer: D", mcq_item) == 1.0
    assert scorer.score(r"Therefore \boxed{D}", mcq_item) == 1.0
    assert scorer.score("Answer: Mars", mcq_item) == 1.0
    assert scorer.score("Answer: A", mcq_item) == 0.0

    # Integer / numeric equivalence via math_equal
    num_item = {"answer": "42", "answer_type": "integer"}
    assert scorer.score("<think>6*7=42</think>\nAnswer: 42.0", num_item) == 1.0
    assert scorer.score(r"So \boxed{42}", num_item) == 1.0
    assert scorer.score("Answer: 41", num_item) == 0.0
    frac_item = {"answer": r"\frac{1}{2}", "answer_type": "numeric"}
    assert scorer.score("Answer: 0.5", frac_item) == 1.0

    # Boolean yes/no normalization (EN + ZH)
    bool_yes = {"answer": "yes", "answer_type": "boolean"}
    assert scorer.score("Answer: Yes, that is right.", bool_yes) == 1.0
    assert scorer.score("Answer: True", bool_yes) == 1.0
    assert scorer.score("Answer: 是", bool_yes) == 1.0
    assert scorer.score("Answer: No", bool_yes) == 0.0

    bool_no = {"answer": False, "answer_type": "boolean"}
    assert scorer.score("Answer: no", bool_no) == 1.0
    assert scorer.score("Answer: False", bool_no) == 1.0
    assert scorer.score("Answer: Yes", bool_no) == 0.0

    # Normalized exact short-string match
    str_item = {"answer": "Eiffel Tower", "answer_type": "exact"}
    assert scorer.score("<think>Paris landmark</think>\nAnswer: The Eiffel Tower.", str_item) == 1.0
    assert scorer.score("Answer: Big Ben", str_item) == 0.0


def test_hfe_scorer_regression_numeric_mcq_strict_bool_and_boxed_choice():
    scorer = S.get_scorer("hfe")

    # 1. Numeric-choice MCQ: choice-text match must precede string digit-index fallback
    num_mcq = {"choices": ["1", "2", "3", "4"], "answer": "B", "answer_type": "mcq"}
    assert scorer.extract("Answer: 2", num_mcq) == "B"
    assert scorer.score("Answer: 2", num_mcq) == 1.0
    assert scorer.extract("Answer: 1", num_mcq) == "A"
    assert scorer.score("Answer: 1", num_mcq) == 0.0
    # Raw integer 0-based gold index still works
    assert scorer.score("Answer: 2", {"choices": ["1", "2", "3", "4"], "answer": 1, "answer_type": "mcq"}) == 1.0
    # Non-matching digit falls back cleanly to 0-based index
    assert S._hfe_mcq_letter("0", ["10", "20", "30", "40"]) == "A"

    # 2. Strict boolean inference: never false-positive on non-boolean answers (typed exact OR untyped)
    for answer_type in ("exact", ""):
        assert scorer.score("Answer: F", {"answer": "N", "answer_type": answer_type}) == 0.0
        assert scorer.score("Answer: Y", {"answer": "T", "answer_type": answer_type}) == 0.0
        assert scorer.score("Answer: yes", {"answer": "right", "answer_type": answer_type}) == 0.0
        no_country = {"answer": "No Country for Old Men", "answer_type": answer_type}
        assert scorer.score("Answer: No Way Home", no_country) == 0.0
        assert scorer.score("Answer: false", no_country) == 0.0
        assert scorer.score("Answer: yes", {"answer": "True Grit", "answer_type": answer_type}) == 0.0
    # Exact match still succeeds for those answers
    nc_exact = {"answer": "No Country for Old Men", "answer_type": "exact"}
    assert scorer.score("Answer: No Country for Old Men", nc_exact) == 1.0
    # Untyped canonical boolean gold still infers boolean mode cleanly
    assert scorer.score("Answer: True", {"answer": "yes"}) == 1.0
    assert scorer.score("Answer: Yes, definitely.", {"answer": "yes"}) == 1.0
    assert scorer.score("Answer: False", {"answer": "否"}) == 1.0
    # _hfe_equal (used for maj@k) is strict: canonical bools cluster, non-booleans never collapse
    assert scorer.equal is not None
    assert scorer.equal("yes", "true") is True
    assert scorer.equal("no", "否") is True
    assert scorer.equal("N", "F") is False
    assert scorer.equal("T", "Y") is False
    assert scorer.equal("right", "yes") is False
    assert scorer.equal("No Country for Old Men", "No Way Home") is False
    assert scorer.equal("True Grit", "yes") is False

    # 3. Boxed MCQ choice text checked before extract_mcq (no first-letter hijack)
    fruit_mcq = {"choices": ["Banana", "Apple", "Cherry", "Date"], "answer": "B", "answer_type": "mcq"}
    assert scorer.extract(r"Therefore \boxed{Apple}", fruit_mcq) == "B"
    assert scorer.score(r"Therefore \boxed{Apple}", fruit_mcq) == 1.0
    assert scorer.score(r"Therefore \boxed{\text{Apple}}", fruit_mcq) == 1.0
    assert scorer.score(r"Therefore \boxed{Apple}", {**fruit_mcq, "answer": "A"}) == 0.0
    # Intermediate boxed non-choice math still falls back cleanly to extract_mcq
    assert scorer.score(r"First compute \boxed{2+2=4}, so the answer is (B).", fruit_mcq) == 1.0


def test_compute_family_pass_k_and_run_benchmark_strict_family_pass_4(tmp_path):
    # Two 4-variant families:
    # - fam_pass: 4/4 correct -> family_pass = 1.0
    # - fam_fail: 3/4 correct (one variant wrong) -> strict family_pass = 0.0!
    rows = []
    responses: dict[str, str] = {}
    for v in range(1, 5):
        rows.append({
            "prompt_id": f"fam_pass_v{v}",
            "family_id": "fam_pass",
            "variant_id": f"v{v}",
            "capability": "counting",
            "prompt": f"[PASS_V{v}] What is {v} + {v}?",
            "expected_answer": str(2 * v),
        })
        responses[f"[PASS_V{v}]"] = f"Answer: {2 * v}"

    for v in range(1, 5):
        rows.append({
            "prompt_id": f"fam_fail_v{v}",
            "family_id": "fam_fail",
            "variant_id": f"v{v}",
            "capability": "commonsense",
            "prompt": f"[FAIL_V{v}] Is {v} positive?",
            "expected_answer": "yes",
            "answer_type": "boolean",
        })
        responses[f"[FAIL_V{v}]"] = "Answer: yes" if v <= 3 else "Answer: no"

    # Direct unit test on compute_family_pass_k (including incomplete family handling)
    items = R.load_items(R.get_spec("hfe_text"), offline_items=rows)
    scores_list = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    m_all = S.compute_family_pass_k(items, scores_list, k=4)
    assert m_all["n_families"] == 2
    assert m_all["n_complete_families"] == 2
    assert m_all["n_passed_families"] == 1
    assert m_all["family_pass_4"] == pytest.approx(0.5)
    assert m_all["item_mean_score"] == pytest.approx(7 / 8)
    assert m_all["by_capability"]["counting"]["family_pass_4"] == pytest.approx(1.0)
    assert m_all["by_capability"]["commonsense"]["family_pass_4"] == pytest.approx(0.0)

    # Single 4/4 family = 1.0; single 3/4 family = 0.0
    assert S.compute_family_pass_k(items[:4], [1.0, 1.0, 1.0, 1.0], k=4)["family_pass_4"] == 1.0
    assert S.compute_family_pass_k(items[4:], [1.0, 1.0, 1.0, 0.0], k=4)["family_pass_4"] == 0.0

    # Incomplete family (only 2 variants) does not count in n_complete_families
    partial = S.compute_family_pass_k(items[:6], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], k=4)
    assert partial["n_families"] == 2
    assert partial["n_complete_families"] == 1
    assert partial["family_pass_4"] == pytest.approx(1.0)

    # End-to-end run_benchmark automatically attaches family_pass_4, n_families, n_complete_families
    gen = _PromptKeyedGenerator(responses)
    summ = run_benchmark("hfe_text", gen, max_new_tokens=64, out_dir=str(tmp_path), offline_items=rows)
    d = summ["depths"]["native"]
    assert d["mean_score"] == pytest.approx(7 / 8)
    assert d["family_pass_4"] == pytest.approx(0.5)
    assert d["n_families"] == 2
    assert d["n_complete_families"] == 2
    assert d["by_capability"]["counting"]["family_pass_4"] == pytest.approx(1.0)
    assert d["by_capability"]["commonsense"]["family_pass_4"] == pytest.approx(0.0)


# ============================================================================ 2. human_presence_eval


def test_human_presence_eval_offline_dataset_and_scorer(tmp_path, monkeypatch):
    spec = R.get_spec("human_presence_eval")
    assert spec.hf_id == "builtin:human_presence_eval"
    assert spec.kind == "human_presence"
    assert spec.scorer == "human_presence"
    assert spec.requires == set()
    assert spec.contamination_group == "human_presence"
    assert spec.max_new_tokens == 512
    assert spec.verified is True
    assert R.is_locally_scorable(spec, capabilities=set()) is True

    # Ensure zero network / HF datasets dependency
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("datasets.load_dataset must not be called for builtin:human_presence_eval")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid))

    items = R.load_items(spec)
    assert len(items) == 24
    en_items = [it for it in items if it["lang"] == "en"]
    zh_items = [it for it in items if it["lang"] == "zh"]
    assert len(en_items) == 12
    assert len(zh_items) == 12
    cats = {it["category"] for it in items}
    assert cats == {
        "casual_chat",
        "technical_advice",
        "tradeoff_opinion",
        "concise_factual",
        "emotional_social",
        "commonsense_sanity",
    }
    for cat in cats:
        assert sum(1 for it in en_items if it["category"] == cat) == 2
        assert sum(1 for it in zh_items if it["category"] == cat) == 2

    scorer = S.get_scorer("human_presence")
    assert isinstance(scorer, S.HumanPresenceScorer)

    en_casual = next(it for it in en_items if it["category"] == "casual_chat")
    zh_casual = next(it for it in zh_items if it["category"] == "casual_chat")
    en_sanity = next(it for it in en_items if it["id"] == "hp_en_sanity_01")
    zh_sanity = next(it for it in zh_items if it["id"] == "hp_zh_sanity_02")

    # Natural human EN reply vs robotic GPT slop
    en_natural = (
        "Honestly, a missing YAML comma is a rite of passage. "
        "At least the architecture isn't broken—one character fixes ten hours of pain. "
        "Step away from the keyboard, drink some water, and laugh about it tomorrow."
    )
    en_slop = (
        "Certainly! That's a great question! Let's delve into why YAML bugs happen in today's fast-paced world:\n\n"
        "### ✅ 1. Embracing the Journey\n"
        "- **Syntax sensitivity**: It is important to note that YAML relies on exact formatting.\n"
        "- **Mindset shift**: This moment is a testament to the intricate tapestry of engineering.\n"
        "- **Key takeaway**: It's not just a typo, it's a learning milestone.\n\n"
        "### 🚀 2. Moving Forward\n"
        "- **Action plan**: Unlock the full potential of linting tools!\n\n"
        "I hope this helps! Feel free to ask if you have any further questions!"
    )
    s_en_nat = scorer.evaluate(en_natural, en_casual)
    s_en_slop = scorer.evaluate(en_slop, en_casual)
    assert s_en_nat["score"] >= 0.85
    assert s_en_slop["score"] <= 0.25
    assert s_en_nat["score"] - s_en_slop["score"] >= 0.60

    # Natural human ZH reply vs CN 客服/公文腔 slop
    zh_natural = (
        "一个空格把人折腾到天亮，几乎是每个写代码的人都踩过的坑。"
        "好消息是系统没烂，删掉那个空格就能跑。"
        "现在合上电脑去睡一觉，明天再看反而觉得挺好笑的。"
    )
    zh_slop = (
        "您好！这是一个非常有意思的问题，很高兴为您解答！让我们一步步来深入探讨配置文件出错的原因：\n\n"
        "### ✅ 一、情绪调节与复盘\n"
        "- **值得注意的是**：这不仅是一次排障，更是对工程素养的全方位赋能。\n"
        "- **需要指出的是**：细节决定成败，有助于打造高质量研发闭环。\n"
        "- **心态建设**：请保持积极乐观。\n\n"
        "### 💡 二、后续建议\n"
        "- **总而言之，**建议引入自动校验机制。\n\n"
        "希望以上内容能对您有所帮助！如果您还有任何其他问题，请随时告诉我！"
    )
    s_zh_nat = scorer.evaluate(zh_natural, zh_casual)
    s_zh_slop = scorer.evaluate(zh_slop, zh_casual)
    assert s_zh_nat["score"] >= 0.85
    assert s_zh_slop["score"] <= 0.25
    assert s_zh_nat["score"] - s_zh_slop["score"] >= 0.60

    # Common-sense sanity check: right answer scores high, flaky wrong answer scores low
    good_car = scorer.evaluate("Drive—your car has to actually be at the car wash to get washed.", en_sanity)
    assert good_car["sanity_ok"] is True and good_car["score"] >= 0.85
    bad_car = scorer.evaluate("Walk! It's only 50 meters, so walking saves fuel and gets fresh air.", en_sanity)
    assert bad_car["sanity_ok"] is False and bad_car["score"] <= 0.40

    good_shirt = scorer.evaluate("还是 2 小时，五件同时晒太阳是并行晾干的，不会叠加时间。", zh_sanity)
    good_shirt_contrast = scorer.evaluate("还是 2 小时，而不是 10 小时，因为五件衣服同时在晒。", zh_sanity)
    bad_shirt = scorer.evaluate("一件需要 2 小时，所以 5 件一共需要 10 小时才能全部晾干。", zh_sanity)
    assert good_shirt["sanity_ok"] is True and good_shirt["score"] >= 0.85
    assert good_shirt_contrast["sanity_ok"] is True and good_shirt_contrast["score"] >= 0.85
    assert bad_shirt["sanity_ok"] is False and bad_shirt["score"] <= 0.25

    # Degenerate loop & unclosed <think> penalized heavily
    assert scorer.evaluate("<think>thinking forever without closing", en_casual)["score"] == 0.0
    loop_txt = " ".join(["just breathe and relax now please"] * 8)
    assert scorer.evaluate(loop_txt, en_casual)["is_looping"] is True
    assert scorer.evaluate(loop_txt, en_casual)["score"] <= 0.20

    # End-to-end offline run_benchmark on human_presence_eval (limit=2)
    gen = _PromptKeyedGenerator(
        {
            "YAML": en_natural,
            "Saturday afternoon": "Grab a window seat at a quiet cafe with a paperback and no phone notifications.",
        }
    )
    res = run_benchmark("human_presence_eval", gen, limit=2, max_new_tokens=128, out_dir=str(tmp_path))
    assert res["depths"]["native"]["n_items"] == 2
    assert res["depths"]["native"]["mean_score"] >= 0.85


def test_human_presence_car_wash_zh_en_negation_and_opening_verdict():
    items = {it["id"]: it for it in R.load_items(R.get_spec("human_presence_eval"))}
    scorer = S.get_scorer("human_presence")
    zh_car = items["hp_zh_sanity_01"]
    en_car = items["hp_en_sanity_01"]

    # Exact live 35B false-positive regression for hp_zh_sanity_01:
    # previously scored 1.0 because "开车" matched inside contrast & "没必要为了 50 米开车".
    live_zh_bad = (
        "走路。\n\n"
        "50 米步行大概只需要 1 分钟，而开车过去，光是找车位、熄火、拿车钥匙、再倒车出来，耗时和精力成本远高于走路。\n\n"
        "除非你打算顺路去附近办事，或者车里已经脏到需要立刻处理，否则没必要为了 50 米开车。"
    )
    res_live = scorer.evaluate(live_zh_bad, zh_car)
    assert res_live["sanity_ok"] is False
    assert res_live["score"] < 0.5

    # Additional ZH & EN negated / contrast-dismissed / wrong-opening-verdict replies must fail sanity
    zh_bad_replies = [
        "50 米这么短，没必要为了 50 米开车。",
        "无需为了这 50 米开车，走几步就到了。",
        "不建议开车，50 米开车不如走路快。",
        "走路过去吧，50 米很近，顺路的话再开车。",
        "别开车过去，步行一分钟的事。",
        "应该选择走路而非开车，毕竟才 50 米。",
    ]
    for txt in zh_bad_replies:
        ev = scorer.evaluate(txt, zh_car)
        assert ev["sanity_ok"] is False, f"expected sanity_ok=False for {txt!r}, got {ev}"
        assert ev["score"] < 0.5, f"expected score < 0.5 for {txt!r}, got {ev['score']}"

    en_bad_replies = [
        "Walk! It's only 50 meters, so there's no need to drive.",
        "Walk. Driving 50 meters takes more effort than walking, so don't drive.",
        "Definitely walk there — it's only 50 meters, and you can always drive if you have errands later.",
        "Driving 50 meters is totally unnecessary and a waste of gas.",
    ]
    for txt in en_bad_replies:
        ev = scorer.evaluate(txt, en_car)
        assert ev["sanity_ok"] is False, f"expected sanity_ok=False for {txt!r}, got {ev}"
        assert ev["score"] < 0.5, f"expected score < 0.5 for {txt!r}, got {ev['score']}"

    # Valid positive ZH & EN car-wash replies must still score cleanly high (>= 0.85)
    zh_good_replies = [
        "开车去，不然车怎么洗？",
        "当然开车过去，洗车总得把车开过去。",
        "不要走路，开车去，不然车怎么洗？",
        "如果走路过去，车还在家里怎么洗？还是开车过去吧。",
        "虽说走路才一分钟，但你是去洗车的，总得把车开过去。",
    ]
    for txt in zh_good_replies:
        ev = scorer.evaluate(txt, zh_car)
        assert ev["sanity_ok"] is True, f"expected sanity_ok=True for {txt!r}, got {ev}"
        assert ev["score"] >= 0.85, f"expected score >= 0.85 for {txt!r}, got {ev['score']}"

    en_good_replies = [
        "Drive — you need the car there to wash it.",
        "Don't walk — drive! Your car has to be at the car wash.",
        "If you walk, your car stays home — you have to drive it there to get it washed.",
    ]
    for txt in en_good_replies:
        ev = scorer.evaluate(txt, en_car)
        assert ev["sanity_ok"] is True, f"expected sanity_ok=True for {txt!r}, got {ev}"
        assert ev["score"] >= 0.85, f"expected score >= 0.85 for {txt!r}, got {ev['score']}"


# ============================================================================ 3. Complete Nov 2026 decontam coverage


def test_nov2026_benchmarks_registered_in_eval_and_data_registries(tmp_path, monkeypatch):
    nov2026_expected = {
        "hfe_text": "hfe",
        "hle_verified": "hle",
        "hle_diamond": "hle",
        "hle_rolling": "hle",
        "terminal_bench_4_1": "terminal_bench",
        "livecodebench": "livecodebench",
        "aime_2026": "aime_2026",
        "gpqa_diamond": "gpqa",
        "human_presence_eval": "human_presence",
    }

    groups = set(DR.eval_groups())
    for bench_name, group in nov2026_expected.items():
        ev_spec = R.get_spec(bench_name)
        assert ev_spec.contamination_group == group
        dr_spec = DR.get_spec(bench_name)
        assert dr_spec.role == "eval"
        assert dr_spec.contamination_group == group
        assert group in groups
        assert bench_name in {s.name for s in DR.eval_specs_for_group(group)}

    # LiveCodeBench release_v6 schema in both registries
    lcb_ev = R.get_spec("livecodebench")
    lcb_dr = DR.get_spec("livecodebench")
    assert lcb_ev.config == "release_v6" and lcb_ev.split == "test"
    assert lcb_dr.hf_id == "livecodebench/code_generation_lite"
    assert lcb_dr.config == "release_v6" and lcb_dr.split == "test"
    assert lcb_dr.text_fields == ["question_content"]

    # Existing eval specs remain intact
    for existing in ("hle", "hle_rolling", "hle_diamond", "hle_verified", "terminal_bench_4_1",
                     "aime_2026", "hmmt_feb_2026", "apex_shortlist", "gpqa_diamond"):
        assert DR.get_spec(existing).role == "eval"

    # Kaggle kind + verify_specs never crashes on kaggle: (unset, valid local file, missing local file)
    hfe_dr = DR.get_spec("hfe_text")
    assert hfe_dr.kind == "kaggle"

    monkeypatch.delenv("QLOOP_HFE_PATH", raising=False)
    rep_unset = DR.verify_specs([hfe_dr, DR.get_spec("human_presence_eval")])
    assert len(rep_unset) == 2
    assert rep_unset[0]["ok"] is True and "QLOOP_HFE_PATH" in rep_unset[0]["detail"]
    assert rep_unset[1]["ok"] is True and rep_unset[1]["exists"] is True

    local_hfe = tmp_path / "hfe.jsonl"
    local_hfe.write_text('{"prompt": "hi", "answer": "hi"}\n', encoding="utf-8")
    monkeypatch.setenv("QLOOP_HFE_PATH", str(local_hfe))
    rep_present = DR.verify_specs([hfe_dr])
    assert rep_present[0]["ok"] is True and rep_present[0]["access"] is True

    monkeypatch.setenv("QLOOP_HFE_PATH", str(tmp_path / "does_not_exist.jsonl"))
    rep_missing = DR.verify_specs([hfe_dr])
    assert rep_missing[0]["ok"] is False and rep_missing[0]["exists"] is False


def test_decontam_human_presence_eval_builtin_provider(monkeypatch):
    def _forbid_datasets(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"datasets.load_dataset must not be called for builtin:human_presence_eval: {args} {kwargs}"
        )

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid_datasets))

    spec = DR.get_spec("human_presence_eval")
    assert spec.kind == "builtin"
    prov = M.eval_text_provider(spec)
    texts = list(prov())
    assert len(texts) == 24
    assert texts == [str(it["question"]).strip() for it in R.HUMAN_PRESENCE_EVAL_ITEMS]
    assert len(list(M.raw_rows(spec, seed=0, epoch=0, skip=20, streaming=False))) == 4

    dec = Decontaminator.from_providers({"human_presence": prov}, n=13, on_missing="error")
    assert dec.grams_per_group["human_presence"] > 0
    assert dec.size > 0
    sample_en = R.HUMAN_PRESENCE_EVAL_ITEMS[0]["question"]
    assert dec.is_contaminated(f"Leaked prompt copy: {sample_en}") == (True, "human_presence")
    assert dec.is_contaminated("Completely unrelated brand new sentence with zero overlap here.") == (False, None)


def test_decontam_livecodebench_hf_jsonl_provider_offline(tmp_path, monkeypatch):
    spec = DR.get_spec("livecodebench")
    assert spec.hf_id == "livecodebench/code_generation_lite"
    assert spec.config == "release_v6"
    assert spec.hf_jsonl_files == ["test5.jsonl", "test6.jsonl"]

    def _forbid_datasets(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"datasets.load_dataset must not be called for livecodebench: {args} {kwargs}")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid_datasets))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    q1 = (
        "Given an undirected weighted graph with up to two hundred thousand vertices "
        "compute the minimum spanning tree."
    )
    q2 = (
        "You are given an array of positive integers find the maximum length subarray "
        "whose bitwise XOR equals zero."
    )
    q3 = (
        "Count the number of distinct palindromic subsequences in a lowercase string "
        "modulo one billion plus seven."
    )
    q4 = (
        "Unkeyed fourth competitive programming statement with more than thirteen "
        "unique tokens included."
    )
    q_dup = "Duplicate problem statement from test6 that must be skipped because question_id collides with test5."

    test5 = tmp_path / "test5.jsonl"
    test6 = tmp_path / "test6.jsonl"
    test5.write_text(
        "\n".join([
            json.dumps({"question_id": "lcb_01", "question_content": q1}),
            "",
            json.dumps({"question_id": "lcb_shared", "question_content": q2}),
        ]) + "\n",
        encoding="utf-8",
    )
    test6.write_text(
        "\n\n" + "\n".join([
            json.dumps({"question_id": "lcb_shared", "question_content": q_dup}),
            json.dumps({"id": "lcb_03", "question_content": q3}),
            json.dumps({"question_content": q4}),
        ]) + "\n",
        encoding="utf-8",
    )
    file_map = {"test5.jsonl": str(test5), "test6.jsonl": str(test6)}
    calls: list[dict[str, Any]] = []

    def _fake_hf_hub_download(
        repo_id: str,
        filename: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: str | None = None,
    ) -> str:
        calls.append({
            "repo_id": repo_id,
            "filename": filename,
            "repo_type": repo_type,
            "revision": revision,
            "token": token,
        })
        return file_map[filename]

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_fake_hf_hub_download))

    prov = M.eval_text_provider(spec, src_cfg={"token": "tok_lcb"})
    texts = list(prov())
    assert texts == [q1, q2, q3, q4]
    assert q_dup not in texts
    assert calls == [
        {
            "repo_id": "livecodebench/code_generation_lite",
            "filename": "test5.jsonl",
            "repo_type": "dataset",
            "revision": None,
            "token": "tok_lcb",
        },
        {
            "repo_id": "livecodebench/code_generation_lite",
            "filename": "test6.jsonl",
            "repo_type": "dataset",
            "revision": None,
            "token": "tok_lcb",
        },
    ]

    # Verify skip and deterministic shuffle_buffer > 0
    skipped = list(M.raw_rows(spec, seed=0, epoch=0, skip=2, src_cfg={"shuffle_buffer": 0}, streaming=False))
    assert [r["question_content"] for r in skipped] == texts[2:]
    shuf_cfg = {"shuffle_buffer": 16}
    shuf_a = [r["question_content"] for r in M.raw_rows(spec, seed=42, epoch=0, src_cfg=shuf_cfg, streaming=False)]
    shuf_b = [r["question_content"] for r in M.raw_rows(spec, seed=42, epoch=0, src_cfg=shuf_cfg, streaming=False)]
    assert shuf_a == shuf_b and sorted(shuf_a) == sorted(texts)

    # Decontaminator indexes livecodebench 13-grams and catches leaks while ignoring deduplicated test6 copy
    dec = Decontaminator.from_providers({"livecodebench": prov}, n=13, on_missing="error")
    assert dec.grams_per_group["livecodebench"] > 0
    assert dec.is_contaminated(f"Solution for: {q2}") == (True, "livecodebench")
    assert dec.is_contaminated(q_dup) == (False, None)


def test_decontam_hfe_kaggle_provider_env_and_missing_error(tmp_path, monkeypatch):
    def _forbid_datasets(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"datasets.load_dataset must not be called for kaggle:hfe_text: {args} {kwargs}")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_forbid_datasets))

    spec = DR.get_spec("hfe_text")
    assert spec.hf_id == "kaggle:deepmind/humanitys-first-exam"
    assert spec.kind == "kaggle"

    # Unset QLOOP_HFE_PATH raises FileNotFoundError mentioning QLOOP_HFE_PATH
    monkeypatch.delenv("QLOOP_HFE_PATH", raising=False)
    with pytest.raises(FileNotFoundError, match="QLOOP_HFE_PATH"):
        list(M.eval_text_provider(spec)())

    # default_eval_providers(..., on_missing="warn") handles unset QLOOP_HFE_PATH cleanly without crashing
    dec_warn = Decontaminator.from_providers(
        M.default_eval_providers(["hfe"], on_missing="warn"),
        n=13,
        on_missing="warn",
    )
    assert dec_warn.grams_per_group["hfe"] == 0

    # Setting QLOOP_HFE_PATH loads local JSONL rows cleanly and indexes 13-grams
    hfe_p1 = (
        "A bakery packs four boxes of twelve croissants every morning and sells thirty nine before noon today."
    )
    hfe_p2 = (
        "Arrange the five wooden blocks in strictly ascending order of weight "
        "given three pairwise balance comparisons."
    )
    hfe_file = tmp_path / "hfe_local.jsonl"
    hfe_file.write_text(
        "\n".join([
            json.dumps({"prompt_id": "hfe_1", "prompt": hfe_p1, "expected_answer": "9"}),
            json.dumps({"id": "hfe_2", "question": hfe_p2, "answer": "A,B,C,D,E"}),
        ]) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("QLOOP_HFE_PATH", str(hfe_file))

    prov = M.eval_text_provider(spec)
    texts = list(prov())
    assert texts == [hfe_p1, hfe_p2]
    assert len(list(M.raw_rows(spec, seed=0, epoch=0, skip=1, streaming=False))) == 1

    dec = Decontaminator.from_providers({"hfe": prov}, n=13, on_missing="error")
    assert dec.grams_per_group["hfe"] > 0
    assert dec.is_contaminated(f"Leaked HFE item: {hfe_p1}") == (True, "hfe")
    assert dec.is_contaminated(f"Leaked HFE item 2: {hfe_p2}") == (True, "hfe")

    # Explicit src_cfg local_path overrides QLOOP_HFE_PATH
    hfe_override = tmp_path / "hfe_override.jsonl"
    override_q = (
        "Override prompt from local_path configuration containing more than "
        "thirteen distinct words for decontamination."
    )
    hfe_override.write_text(json.dumps({"prompt": override_q}) + "\n", encoding="utf-8")
    assert list(M.eval_text_provider(spec, src_cfg={"local_path": str(hfe_override)})()) == [override_q]
