"""Tests for `qloop.persona` ("活人感" Grounded Peer registry) and `human_presence_metrics`."""
from __future__ import annotations

import pytest

from qloop.persona import (
    BENCHMARK_DEFAULT_PERSONA,
    CHAT_DEFAULT_PERSONA,
    PERSONAS,
    apply_persona,
    get_persona,
    list_personas,
    resolve_system_prompt,
)
from qloop.train.sirsi import human_presence_metrics

# ============================================================================ persona registry API


def test_persona_registry_contracts_and_benchmark_isolation():
    keys = list_personas()
    assert keys == ("grounded_peer", "reasoning_crisp", "raw")
    assert set(PERSONAS.keys()) == set(keys)
    assert BENCHMARK_DEFAULT_PERSONA == "raw"
    assert CHAT_DEFAULT_PERSONA == "grounded_peer"

    raw_spec = get_persona("raw")
    assert raw_spec.system_prompt is None
    assert raw_spec.benchmark_safe is True

    peer_spec = get_persona("grounded_peer")
    assert peer_spec.system_prompt is not None and len(peer_spec.system_prompt) > 80
    assert peer_spec.benchmark_safe is False
    # Bilingual CN/EN grounded peer prompt covers directness, boundary conditions, and anti-slop bans
    assert "真人同行" in peer_spec.system_prompt
    assert "boundary conditions" in peer_spec.system_prompt
    assert "Great question!" in peer_spec.system_prompt
    assert "这是一个非常好的问题" in peer_spec.system_prompt

    crisp_spec = get_persona("reasoning_crisp")
    assert crisp_spec.system_prompt is not None
    assert crisp_spec.benchmark_safe is False
    assert "derivation" in crisp_spec.system_prompt


def test_resolve_system_prompt_handles_none_raw_case_and_unknown():
    assert resolve_system_prompt(None) is None
    assert resolve_system_prompt("") is None
    assert resolve_system_prompt("   ") is None
    assert resolve_system_prompt("raw") is None
    assert resolve_system_prompt("  RAW ") is None

    gp = resolve_system_prompt("grounded_peer")
    assert gp is not None and gp == resolve_system_prompt("GROUNDED_PEER")
    rc = resolve_system_prompt("reasoning_crisp")
    assert rc is not None and rc != gp

    with pytest.raises(ValueError, match="Unknown persona"):
        resolve_system_prompt("fake_buddy_slang")


def test_apply_persona_immutability_raw_noop_and_existing_system_preservation():
    base_msgs = [{"role": "user", "content": "Why did my RL gate roll back?"}]

    # Raw / None leaves messages untouched and returns a fresh copy
    out_raw = apply_persona(base_msgs, "raw")
    assert out_raw == base_msgs
    assert out_raw is not base_msgs and out_raw[0] is not base_msgs[0]
    assert apply_persona(base_msgs, None) == base_msgs

    # Injects grounded_peer system message at index 0 without mutating caller input
    out_peer = apply_persona(base_msgs, "grounded_peer")
    assert len(base_msgs) == 1
    assert len(out_peer) == 2
    assert out_peer[0]["role"] == "system"
    assert out_peer[0]["content"] == resolve_system_prompt("grounded_peer")
    assert out_peer[1] == base_msgs[0]

    # Existing system prompt is NEVER overwritten unless override=True
    with_sys = [
        {"role": "system", "content": "Custom harness prompt."},
        {"role": "user", "content": "Compute 17 * 19."},
    ]
    kept = apply_persona(with_sys, "grounded_peer")
    assert kept == with_sys
    assert kept[0]["content"] == "Custom harness prompt."

    replaced = apply_persona(with_sys, "reasoning_crisp", override=True)
    assert len(replaced) == 2
    assert replaced[0]["role"] == "system"
    assert replaced[0]["content"] == resolve_system_prompt("reasoning_crisp")
    assert replaced[1] == with_sys[1]
    # Caller's original list remains untouched
    assert with_sys[0]["content"] == "Custom harness prompt."


# ============================================================================ human_presence_metrics


def test_human_presence_metrics_schema_empty_and_thinking_strip():
    required_keys = {
        "slop_hits",
        "slop_count",
        "emoji_heading_count",
        "list_line_ratio",
        "sentence_count",
        "sentence_len_cv",
        "has_sycophantic_opener",
        "has_servile_closer",
        "human_presence_score",
    }

    empty = human_presence_metrics("")
    assert set(empty.keys()) == required_keys
    assert empty["human_presence_score"] == 0.0
    assert empty["sentence_count"] == 0 and empty["slop_count"] == 0

    unclosed = human_presence_metrics("<think>Certainly! Great question! Still thinking...")
    assert unclosed["human_presence_score"] == 0.0
    assert unclosed["slop_count"] == 0
    assert unclosed["has_sycophantic_opener"] is False

    # Slop inside <think> is stripped before scoring final prose
    with_think = (
        "<think>That's a great question! Let's delve into the intricacies. "
        "这是一个非常好的问题，很高兴为您解答。</think>\n"
        "Use `loop_window_tokens=256`. It keeps distant casework clean while catching actual local repeats."
    )
    m = human_presence_metrics(with_think)
    assert set(m.keys()) == required_keys
    assert m["slop_count"] == 0
    assert m["has_sycophantic_opener"] is False
    assert m["has_servile_closer"] is False
    assert m["sentence_count"] == 2
    assert m["human_presence_score"] >= 0.90


def test_human_presence_metrics_separates_natural_from_slop_in_en_and_zh():
    en_natural_samples = [
        (
            "Skip the thread pool and use `asyncio.gather` directly. "
            "Your bottleneck is network RTT rather than CPU, so OS threads only add context-switch overhead "
            "and messier cancellation. Cap concurrency with a semaphore around 32 unless upstream sends 429s."
        ),
        (
            "Keep the frozen `d=1` anchor untouched. Once you let dense LoRA adapters perturb shared "
            "attention layers across five continual tasks, representation drift compounds fast. "
            "If you only care about one static offline domain, a small adapter is fine; otherwise route "
            "memory through sparse conditional slots."
        ),
    ]
    en_slop_samples = [
        (
            "Certainly! That's a great question! Here's a comprehensive breakdown.\n"
            "### 🎯 Key Strategy\n"
            "- Let's break this down step by step.\n"
            "- It's not just speed, it's about unlocking the full potential of your stack.\n"
            "- Seamless integration helps you navigate the complexities.\n"
            "### 💡 Final Thoughts\n"
            "Hope that helps! Let me know if you have any more questions."
        ),
        (
            "I'd be happy to help explain this! In today's fast-paced world, it is important to note that "
            "architecture choices are a true game-changer.\n"
            "### 🚀 Overview\n"
            "- Point one covers the rich tapestry of options.\n"
            "- Point two is a testament to modern engineering.\n"
            "- Point three ensures everything works smoothly.\n"
            "Feel free to reach out if you have any further questions!"
        ),
    ]

    zh_natural_samples = [
        (
            "别用全局 LoRA 扛长期记忆，直接上稀疏 `MoE-Engram`。"
            "256 个 NVFP4 专家锁死之后，全局低秩更新每叠加一个新任务就会在通用表征上留一层漂移；"
            "如果只是单任务离线蒸馏，轻量适配层省事，但只要涉及连续写入就得靠作用域门控把无关查询压回精确零。"
        ),
        (
            "先把窗口收紧到 256 个 token。AIME 里相隔五百词的分情况讨论根本不是死循环，"
            "真正要打掉的是局部高密度复读机。改完后先拿 `depth_2.jsonl` 复跑一遍，确认已解出的题零误杀再开训。"
        ),
    ]
    zh_slop_samples = [
        (
            "这是一个非常好的问题！很高兴为您解答。\n"
            "### 🚀 核心拆解\n"
            "- 让我们一步步来深入探讨这个问题。\n"
            "- 值得注意的是，这不仅仅是工具选择，更是全方位赋能与打造闭环的关键。\n"
            "- 需要指出的是，总而言之，这种方案非常重要。\n"
            "希望以上信息能帮到您，如果您还有任何问题，请随时告诉我！"
        ),
        (
            "您好！非常乐意为您效劳。\n"
            "### 💡 核心要点\n"
            "1. 首先，需要指出的是，这是一个系统工程。\n"
            "2. 其次，值得注意的是，它不仅是效率提升，更是体验升级。\n"
            "3. 最后，综上所述，打造业务闭环能全面深度赋能团队。\n"
            "希望这些内容对您有所帮助，如有任何疑问请随时联系！"
        ),
    ]

    for nat in en_natural_samples:
        mn = human_presence_metrics(nat)
        assert mn["slop_count"] == 0
        assert mn["emoji_heading_count"] == 0
        assert mn["has_sycophantic_opener"] is False
        assert mn["has_servile_closer"] is False
        assert 0.85 <= mn["human_presence_score"] <= 1.0

    for slop in en_slop_samples:
        ms = human_presence_metrics(slop)
        assert ms["slop_count"] >= 4
        assert ms["emoji_heading_count"] >= 1
        assert ms["has_sycophantic_opener"] is True
        assert ms["has_servile_closer"] is True
        assert 0.0 <= ms["human_presence_score"] <= 0.30

    for nat in zh_natural_samples:
        mn = human_presence_metrics(nat)
        assert mn["slop_count"] == 0
        assert mn["emoji_heading_count"] == 0
        assert mn["has_sycophantic_opener"] is False
        assert mn["has_servile_closer"] is False
        assert 0.85 <= mn["human_presence_score"] <= 1.0

    for slop in zh_slop_samples:
        ms = human_presence_metrics(slop)
        assert ms["slop_count"] >= 5
        assert ms["emoji_heading_count"] >= 1
        assert ms["has_sycophantic_opener"] is True
        assert ms["has_servile_closer"] is True
        assert 0.0 <= ms["human_presence_score"] <= 0.25


def test_human_presence_metrics_code_fence_safety_and_burstiness_rhythm():
    # Fenced code blocks containing `# ✅` comments or bulleted docstrings must not penalize prose metrics
    code_answer = (
        "Patch the sliding window directly in `_detect_loop_onset`.\n\n"
        "```python\n"
        "# ✅ keep positions within window\n"
        "- not a markdown bullet\n"
        "pos_list = [p for p in pos_list if i - p <= window]\n"
        "```\n\n"
        "That drops false positives on multi-case proofs without missing tight loops."
    )
    mc = human_presence_metrics(code_answer)
    assert mc["emoji_heading_count"] == 0
    assert mc["list_line_ratio"] == 0.0
    assert mc["slop_count"] == 0
    assert mc["human_presence_score"] >= 0.90

    # Leading/trailing fenced code blocks containing slop openers/closers must NOT leak into prose flags
    fenced_opener_closer = (
        "```python\n"
        'PROMPT = "Certainly! Great question!"\n'
        "```\n\n"
        "Use `apply_persona(msgs, 'raw')` for official benchmarks.\n\n"
        "```python\n"
        'CLOSER = "Hope this helps! Feel free to ask."\n'
        "```"
    )
    mf = human_presence_metrics(fenced_opener_closer)
    assert mf["has_sycophantic_opener"] is False
    assert mf["has_servile_closer"] is False
    assert mf["slop_count"] == 0
    assert mf["human_presence_score"] >= 0.90

    # Natural varied rhythm outscores robotically uniform cadence + bullet-wall formatting
    varied = (
        "Cut the learning rate in half. "
        "At 4e-5 the router logits oscillate across mini-batches and trigger early gate rollback "
        "before the second pass even stabilizes. "
        "Test 2e-5 for thirty steps first."
    )
    monotone_wall = (
        "- First check the current learning rate setting carefully right now.\n"
        "- Second verify the router logit scale value carefully right now.\n"
        "- Third monitor the early gate rollback metric carefully right now.\n"
        "- Fourth inspect the second pass stability curve carefully right now.\n"
    )
    mv = human_presence_metrics(varied)
    mm = human_presence_metrics(monotone_wall)
    assert mv["sentence_len_cv"] > mm["sentence_len_cv"]
    assert mm["list_line_ratio"] == pytest.approx(1.0)
    assert mv["human_presence_score"] > mm["human_presence_score"] + 0.15
