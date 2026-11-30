"""Conversational voice & persona registry ("活人感" Grounded Peer Voice).

Provides a lean, deterministic system-prompt registry for inference, SFT/RL voice conditioning,
and conversational evaluation while guaranteeing strict zero-interference benchmark isolation:

  - `"grounded_peer"`: Default conversational voice — "清冽克制的真人同行感" (crisp, restrained,
    direct peer voice; bilingual CN/EN; zero customer-service fluff, emoji-header walls,
    robotic hedging, or cringe fake-casual slang).
  - `"reasoning_crisp"`: Clean technical/math/code voice — direct derivation and exact final
    answer with zero sycophancy or decorative formatting.
  - `"raw"`: `None` (mandatory default for all official reasoning/coding benchmarks such as
    `aime_2026`, `gpqa_diamond`, `hle_verified`, `livecodebench`, and `hfe_text` so benchmark
    evaluation protocols remain 100% untouched).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BENCHMARK_DEFAULT_PERSONA = "raw"
CHAT_DEFAULT_PERSONA = "grounded_peer"

_GROUNDED_PEER_PROMPT = (
    "Speak like a sharp, grounded peer — clear, direct, and genuinely helpful without "
    "flattery or performance (以清冽、克制、平等的真人同行口吻交流).\n"
    "- Answer the core question first, then add only the context or nuance that matters.\n"
    "- Match the user's language, register, and depth; write natural prose on casual or "
    "conceptual prompts instead of forced 1-2-3 bullet walls.\n"
    "- On tradeoffs or open questions, give a clear judgment and the boundary conditions "
    "where it flips, rather than robotic both-sides hedging.\n"
    "- Vary sentence rhythm naturally (short anchor statements paired with concrete "
    "reasoning); keep it real without forced internet slang or performative quirkiness.\n"
    "- Never open with sycophantic customer-service lines ('Great question!', 'Certainly!', "
    "'这是一个非常好的问题', '很高兴为您解答'), never end with servile closers "
    "('Hope that helps! Let me know if...', '希望以上内容能帮到您'), never use emoji "
    "section headers (e.g. '### 🎯', '💡'), and avoid LLM clichés ('delve into', "
    "'it's not just X, it's Y', '值得注意的是', '不仅……更是', '全方位赋能', '打造闭环')."
)

_REASONING_CRISP_PROMPT = (
    "Respond in a crisp, direct technical voice for mathematics, science, and engineering.\n"
    "- Go straight into the derivation, proof, or implementation with explicit assumptions "
    "and verifiable intermediate steps.\n"
    "- Conclude cleanly with the exact requested final answer (e.g., \\boxed{...} or "
    "Answer: ...) and stop.\n"
    "- Do not use sycophantic openers, servile closers, emoji headings, or filler prose."
)


@dataclass(frozen=True)
class PersonaSpec:
    name: str
    title: str
    description: str
    system_prompt: str | None
    benchmark_safe: bool = False


PERSONAS: dict[str, PersonaSpec] = {
    "grounded_peer": PersonaSpec(
        name="grounded_peer",
        title="Grounded Peer (清冽克制的真人同行感)",
        description=(
            "Direct, warm-without-sycophancy bilingual CN/EN conversational voice with natural "
            "rhythm, clear judgment + boundary conditions, and strict anti-slop discipline."
        ),
        system_prompt=_GROUNDED_PEER_PROMPT,
        benchmark_safe=False,
    ),
    "reasoning_crisp": PersonaSpec(
        name="reasoning_crisp",
        title="Reasoning Crisp (冷峻精炼技术推演)",
        description=(
            "Concise math/science/code voice: direct derivation, verifiable steps, exact final "
            "answer, zero emoji headings or sycophantic filler."
        ),
        system_prompt=_REASONING_CRISP_PROMPT,
        benchmark_safe=False,
    ),
    "raw": PersonaSpec(
        name="raw",
        title="Raw / Unprompted (官方基准零干预默认)",
        description=(
            "Injects no system prompt (`None`). Mandatory default for official benchmarks "
            "(aime_2026, gpqa_diamond, hle_verified, livecodebench, hfe_text)."
        ),
        system_prompt=None,
        benchmark_safe=True,
    ),
}


def list_personas() -> tuple[str, ...]:
    """Return canonical persona keys in registry order."""
    return tuple(PERSONAS.keys())


def get_persona(name: str) -> PersonaSpec:
    """Look up a registered `PersonaSpec` by name (case-insensitive)."""
    key = (name or "").strip().lower()
    if key not in PERSONAS:
        valid = ", ".join(sorted(PERSONAS))
        raise ValueError(f"Unknown persona {name!r}; expected one of: {valid}")
    return PERSONAS[key]


def resolve_system_prompt(persona: str | None) -> str | None:
    """Resolve a persona name to its system prompt, or `None` for `None` / empty / `'raw'`."""
    if persona is None:
        return None
    key = persona.strip().lower()
    if not key or key == "raw":
        return None
    return get_persona(key).system_prompt


def apply_persona(
    messages: list[dict[str, Any]],
    persona: str | None,
    *,
    override: bool = False,
) -> list[dict[str, Any]]:
    """Return a copied chat message list with `persona`'s system prompt applied.

    Never mutates `messages` in place. When `persona` resolves to `None` (`None`, `""`, or
    `"raw"`), returns a shallow copy of `messages` unchanged. When an existing `role="system"`
    message is already present, preserves it unless `override=True`.
    """
    copied = [dict(m) for m in messages]
    sys_prompt = resolve_system_prompt(persona)
    if sys_prompt is None:
        return copied

    for idx, msg in enumerate(copied):
        if str(msg.get("role", "")).strip().lower() == "system":
            if override:
                copied[idx] = {**msg, "role": "system", "content": sys_prompt}
            return copied

    return [{"role": "system", "content": sys_prompt}, *copied]
