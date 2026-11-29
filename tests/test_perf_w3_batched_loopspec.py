"""Tests for Wave 3.1 + Wave 3.2 performance optimizations:
  1. Unpadded-prefill batched hybrid decode (`src/qloop/eval/generate.py`)
  2. `LoopSpec` O(1) D-LSA `BucketIndex` truncation + `selective_depth` d=1 prefix reuse (`src/qloop/infer/loopspec.py`)
  3. Sync-free decode `collect_expert_stats` toggle + single-sync reduction (`src/qloop/infer/engine.py`)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch import nn

from qloop.data.tokenizer import ToyTokenizer
from qloop.eval.generate import (
    Generator,
    _has_active_sparse_lsa,
    _has_mounted_engram,
    _stack_hybrid_caches,
)
from qloop.eval.testing import ByteTokenizer, ScriptedLM
from qloop.infer.engine import InferenceConfig, OptimizedLoopInferenceEngine
from qloop.infer.loopspec import LoopSpecConfig, LoopSpecEngine, crop_hybrid_cache
from qloop.memory.engram import EngramConfig
from qloop.model.engram_mount import EngramMountConfig, install_engram
from qloop.model.loop import LoopController, LoopSpec, apply_loop
from qloop.model.lsa import LSAConfig, install_lsa
from qloop.model.toy import ToyConfig, ToyForCausalLM, build_toy

TOY_LOOP_SPEC = {"prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24}


def _build_perturbed_loop_toy(
    seed: int = 7,
    *,
    num_passes: int = 2,
    with_lsa: bool = False,
    n_layers: int = 16,
) -> tuple[ToyForCausalLM, LoopController, Any]:
    """Build a hybrid (Gated DeltaNet + Gated Full Attention + MoE) looped `ToyForCausalLM`."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 100)

    if n_layers == 6:
        tcfg = ToyConfig(
            vocab_size=ToyTokenizer().vocab_size,
            hidden_size=32,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            partial_rotary_factor=0.5,
            linear_num_heads=2,
            linear_head_dim=8,
            linear_conv_kernel_dim=4,
            num_experts=8,
            num_experts_per_tok=2,
            layer_types=[
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "full_attention",
            ],
        )
        model = ToyForCausalLM(tcfg).eval()
        spec = LoopSpec(
            prelude_end=2,
            core_end=5,
            num_passes=num_passes,
            target_virtual_layers=6 + 3 * (num_passes - 1),
            kv_share=True,
            gate_init=0.0,
            bridge_rank=4,
            step_embedding=True,
            per_pass_router=True,
            router_adapter_rank=4,
            router_repel_init=0.0,
        )
    else:
        model = build_toy(seed=seed, vocab_size=ByteTokenizer.vocab_size)
        spec = LoopSpec(
            prelude_end=4,
            core_end=12,
            num_passes=num_passes,
            target_virtual_layers=16 + 8 * (num_passes - 1),
            kv_share=True,
            gate_init=0.0,
            bridge_rank=4,
            step_embedding=True,
            per_pass_router=True,
            router_adapter_rank=4,
            router_repel_init=0.0,
        )

    lsa = None
    if with_lsa:
        lsa = install_lsa(
            model,
            LSAConfig(
                mode="sparse",
                index_dim=8,
                block_size=8,
                pool=2,
                avg_bucket_keys=4,
                max_bucket_keys=8,
                num_select=2,
                window=8,
                sinks=2,
                query_chunk=8,
            ),
        )
        with torch.no_grad():
            for ix in lsa.indexers.values():
                ix.wk.normal_(0.0, 0.25, generator=gen)
                ix.wq.normal_(0.0, 0.25, generator=gen)

    ctl = apply_loop(model, spec)
    with torch.no_grad():
        ctl.adapters.gates.uniform_(0.6, 1.4, generator=gen)
        if ctl.adapters.bridge.step_emb is not None:
            ctl.adapters.bridge.step_emb.normal_(0.0, 0.4, generator=gen)
        if ctl.adapters.bridge.rank > 0:
            ctl.adapters.bridge.up.weight.normal_(0.0, 0.4, generator=gen)
        if ctl.adapters.pass_router is not None:
            ctl.adapters.pass_router.up.normal_(0.0, 0.7, generator=gen)
            ctl.adapters.pass_router.bias.normal_(0.0, 0.4, generator=gen)
            ctl.adapters.pass_router.repel.fill_(2.0)

    model.eval()
    return model, ctl, lsa


# ============================================================================ 1. Unpadded-Prefill Batched Hybrid Decode


@pytest.mark.parametrize("temperature,logprob_temp", [(0.0, None), (0.7, None), (0.7, 1.25)])
def test_unpadded_batched_decode_parity_hybrid_looped_d2_different_lengths(
    temperature: float,
    logprob_temp: float | None,
) -> None:
    """B=4 different-length prompts (5, 9, 13, 17) match B=1 serial decode on looped d=2 ToyForCausalLM."""
    model, ctl, _ = _build_perturbed_loop_toy(seed=7, num_passes=2, n_layers=16)
    tok = ByteTokenizer()
    prompts = ["12345", "123456789", "1234567890123", "12345678901234567"]
    assert [len(tok.encode(p)) for p in prompts] == [5, 9, 13, 17]

    gen_serial = Generator(model, tok, "cpu", ctl, batch_size=1)
    gen_batched = Generator(model, tok, "cpu", ctl, batch_size=4)
    assert gen_batched.unpadded_batched_decode is True

    # Spy on model.forward shapes during batched generation
    seen_shapes: list[tuple[int, int]] = []
    orig_fwd = model.forward

    def _spy_fwd(input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        seen_shapes.append((int(input_ids.shape[0]), int(input_ids.shape[1])))
        return orig_fwd(input_ids, *args, **kwargs)

    ref = gen_serial.generate(
        prompts,
        max_new_tokens=10,
        temperature=temperature,
        top_p=0.95 if temperature > 0 else 1.0,
        n=1,
        seed=42,
        depth=2,
        return_logprobs=True,
        logprob_temperature=logprob_temp,
    )

    model.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        got = gen_batched.generate(
            prompts,
            max_new_tokens=10,
            temperature=temperature,
            top_p=0.95 if temperature > 0 else 1.0,
            n=1,
            seed=42,
            depth=2,
            return_logprobs=True,
            logprob_temperature=logprob_temp,
        )
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]

    # Prefills must be B=1 unpadded (zero padding tokens enter DeltaNet!); decodes must be batched (4, 1)
    prefill_shapes = seen_shapes[:4]
    decode_shapes = seen_shapes[4:]
    assert sorted(prefill_shapes) == [(1, 5), (1, 9), (1, 13), (1, 17)]
    assert len(decode_shapes) == 9
    assert all(sh == (4, 1) for sh in decode_shapes)

    for pi in range(len(prompts)):
        assert got[pi][0].token_ids == ref[pi][0].token_ids
        assert got[pi][0].text == ref[pi][0].text
        assert got[pi][0].prompt_tokens == ref[pi][0].prompt_tokens
        assert got[pi][0].finish_reason == ref[pi][0].finish_reason
        assert got[pi][0].logprobs == pytest.approx(ref[pi][0].logprobs, abs=1e-4)

    # Explicit opt-out (`unpadded_batched_decode=False`) runs strictly serial B=1
    gen_optout = Generator(model, tok, "cpu", ctl, batch_size=4, unpadded_batched_decode=False)
    assert gen_optout.unpadded_batched_decode is False
    seen_shapes.clear()
    model.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        got_optout = gen_optout.generate(
            prompts[:2],
            max_new_tokens=3,
            temperature=temperature,
            top_p=0.95 if temperature > 0 else 1.0,
            seed=42,
            depth=2,
        )
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]
    assert all(b == 1 for b, _ in seen_shapes)
    assert [r[0].token_ids for r in got_optout] == [r[0].token_ids[:3] for r in ref[:2]]


def test_unpadded_batched_decode_grpo_repeat_interleave_and_early_eos_freezing() -> None:
    """GRPO multi-rollout (n=3) prefills each unique prompt once (B=1) and freezes rows on early EOS."""
    model, ctl, _ = _build_perturbed_loop_toy(seed=13, num_passes=2, n_layers=16)
    tok = ByteTokenizer()
    prompts = ["short!", "this is a longer prompt"]

    # 1) Multi-rollout GRPO (`n=3`, `P=2` -> 2 prefills + batched `(6, 1)` decode)
    gen_batched = Generator(model, tok, "cpu", ctl, batch_size=2, unpadded_batched_decode=True)
    seen_shapes: list[tuple[int, int]] = []
    orig_fwd = model.forward

    def _spy_fwd(input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        seen_shapes.append((int(input_ids.shape[0]), int(input_ids.shape[1])))
        return orig_fwd(input_ids, *args, **kwargs)

    model.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        got = gen_batched.generate(
            prompts,
            max_new_tokens=6,
            temperature=0.7,
            n=3,
            seed=[101, 202],
            depth=2,
            return_logprobs=True,
        )
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]

    assert len(seen_shapes) == 2 + 5  # 2 unique B=1 prefills + 5 batched (6, 1) decode steps
    assert sorted(seen_shapes[:2]) == [(1, len(prompts[0])), (1, len(prompts[1]))]
    assert all(sh == (6, 1) for sh in seen_shapes[2:])
    assert len({tuple(o.token_ids) for o in got[0]}) > 1
    assert len({tuple(o.token_ids) for o in got[1]}) > 1

    # Every (prompt, j) rollout matches single-prompt B=1 prefill + repeat with the same seed!
    gen_single = Generator(model, tok, "cpu", ctl, batch_size=1, unpadded_batched_decode=True)
    ref0 = gen_single.generate(
        [prompts[0]], max_new_tokens=6, temperature=0.7, n=3, seed=[101], depth=2, return_logprobs=True
    )[0]
    ref1 = gen_single.generate(
        [prompts[1]], max_new_tokens=6, temperature=0.7, n=3, seed=[202], depth=2, return_logprobs=True
    )[0]
    for j in range(3):
        assert got[0][j].token_ids == ref0[j].token_ids
        assert got[0][j].logprobs == pytest.approx(ref0[j].logprobs, abs=1e-4)
        assert got[1][j].token_ids == ref1[j].token_ids
        assert got[1][j].logprobs == pytest.approx(ref1[j].logprobs, abs=1e-4)

    # 2) Early EOS freezing: pick the 2nd generated token of prompt 0 as EOS so prompt 0 stops at len=2
    # while prompt 1 keeps generating cleanly to max_new_tokens=6!
    base = gen_batched.generate(prompts, max_new_tokens=6, temperature=0.0, n=1, depth=2)
    eos_tok = base[0][0].token_ids[1]
    assert eos_tok not in base[1][0].token_ids  # prompt 1 should not stop early

    gen_eos = Generator(model, tok, "cpu", ctl, batch_size=2, eos_token_ids=[eos_tok])
    gen_eos_serial = Generator(model, tok, "cpu", ctl, batch_size=1, eos_token_ids=[eos_tok])
    out_b = gen_eos.generate(prompts, max_new_tokens=6, temperature=0.0, depth=2, return_logprobs=True)
    out_s = gen_eos_serial.generate(prompts, max_new_tokens=6, temperature=0.0, depth=2, return_logprobs=True)

    assert out_b[0][0].token_ids == out_s[0][0].token_ids
    assert len(out_b[0][0].token_ids) == 2
    assert out_b[0][0].finish_reason == "stop" and out_b[0][0].stop_reason == eos_tok
    assert out_b[1][0].token_ids == out_s[1][0].token_ids
    assert len(out_b[1][0].token_ids) == 6
    assert out_b[1][0].finish_reason == "length"
    assert out_b[1][0].logprobs == pytest.approx(out_s[1][0].logprobs, abs=1e-4)


def test_unpadded_batched_decode_hf524_layer_cache_and_exotic_fallback() -> None:
    """Stacks HF >= 5.24 `.layers[l]` hybrid caches (native mask + position_ids) and falls back cleanly on dicts."""

    class _FakeHFLayer:
        def __init__(self, is_full: bool) -> None:
            self.keys: torch.Tensor | None = None
            self.values: torch.Tensor | None = None
            self.conv_states: dict[int, torch.Tensor] | None = None if is_full else {}
            self.recurrent_states: dict[int, torch.Tensor] | None = None if is_full else {}
            self.batch_size: int = 1
            self.cumulative_length: int = 0

    class _FakeTF524HybridCache:
        def __init__(self) -> None:
            self.layers = [_FakeHFLayer(False), _FakeHFLayer(True)]
            self._seen_tokens = 0

    @dataclass
    class _Out524:
        logits: torch.Tensor
        cache: _FakeTF524HybridCache

    class _StrictTF524HybridLM(nn.Module):
        """Strict TF 5.24 mock: uses `cache=`, `.cache`, `attention_mask`, and `position_ids`."""

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.decode_masks: list[torch.Tensor | None] = []
            self.decode_pos: list[torch.Tensor | None] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            *,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            cache: _FakeTF524HybridCache | None = None,
            use_cache: bool = False,
        ) -> _Out524:
            b, t = input_ids.shape
            if cache is None:
                cache = _FakeTF524HybridCache()
            lin_lyr, full_lyr = cache.layers[0], cache.layers[1]
            # Linear layer: accumulate unpadded token sum into conv/recurrent states
            tok_f = input_ids.float()
            prev_rec = lin_lyr.recurrent_states.get(0) if lin_lyr.recurrent_states else None
            if prev_rec is None:
                rec = tok_f.sum(dim=1, keepdim=True)  # [B, 1]
                conv = tok_f[:, -1:]
            else:
                rec = prev_rec + tok_f.sum(dim=1, keepdim=True)
                conv = tok_f[:, -1:]
            assert lin_lyr.conv_states is not None and lin_lyr.recurrent_states is not None
            lin_lyr.conv_states[0] = conv
            lin_lyr.recurrent_states[0] = rec
            lin_lyr.batch_size = b

            # Full-attn layer: append [B, 1, T, 1] keys/values and compute masked mean + position_ids
            kv = tok_f[:, None, :, None]
            if full_lyr.keys is None:
                full_lyr.keys = kv
                full_lyr.values = kv
            else:
                full_lyr.keys = torch.cat([full_lyr.keys, kv], dim=2)
                full_lyr.values = torch.cat([full_lyr.values, kv], dim=2)
            full_lyr.batch_size = b
            full_lyr.cumulative_length = int(full_lyr.keys.shape[2])
            cache._seen_tokens = full_lyr.cumulative_length

            if t == 1 and cache._seen_tokens > 1:
                self.decode_masks.append(None if attention_mask is None else attention_mask.clone())
                self.decode_pos.append(None if position_ids is None else position_ids.clone())

            # Compute logits from exact masked KV sum + recurrent state + position_ids
            tk = full_lyr.keys.shape[2]
            if attention_mask is not None:
                m = attention_mask[:, None, :tk, None].float()
                kv_sum = (full_lyr.keys * m).sum(dim=2).reshape(b)
            else:
                kv_sum = full_lyr.keys.sum(dim=2).reshape(b)
            if position_ids is not None:
                pos_last = position_ids[:, -1].float()
            else:
                pos_last = torch.full((b,), float(tk - 1), dtype=torch.float32)

            next_id = ((kv_sum + rec.reshape(b) + pos_last).long() % 200) + 32
            logits = torch.zeros(b, t, 258)
            for i in range(b):
                logits[i, -1, int(next_id[i].item())] = 12.0
            return _Out524(logits=logits, cache=cache)

    lm = _StrictTF524HybridLM()
    tok = ByteTokenizer()
    prompts = ["ab", "abcdef", "abcdefghij"]  # lengths 2, 6, 10

    gen_s = Generator(lm, tok, "cpu", batch_size=1)
    gen_b = Generator(lm, tok, "cpu", batch_size=3)
    ref = gen_s.generate(prompts, max_new_tokens=5, temperature=0.0, return_logprobs=True)
    lm.decode_masks.clear()
    lm.decode_pos.clear()
    got = gen_b.generate(prompts, max_new_tokens=5, temperature=0.0, return_logprobs=True)

    for pi in range(len(prompts)):
        assert got[pi][0].token_ids == ref[pi][0].token_ids
        assert got[pi][0].logprobs == pytest.approx(ref[pi][0].logprobs, abs=1e-5)

    # Verify exact per-row position_ids and growing attention_mask on decode steps
    assert len(lm.decode_masks) == 4
    assert len(lm.decode_pos) == 4
    # Prompts sorted by descending length [10, 6, 2]
    assert lm.decode_pos[0].squeeze(1).tolist() == [10, 6, 2]
    assert lm.decode_pos[1].squeeze(1).tolist() == [11, 7, 3]
    assert lm.decode_masks[0].shape == (3, 11)
    assert lm.decode_masks[0].sum(dim=1).tolist() == [11, 7, 3]

    # Exotic dict cache (`ScriptedLM`) cannot be stacked -> falls back cleanly to serial
    scripted = ScriptedLM.from_text("hello")
    gen_scripted = Generator(scripted, tok, "cpu", batch_size=4)
    outs = gen_scripted.generate(["a", "bb", "ccc", "dddd"], max_new_tokens=4)
    assert [r[0].text for r in outs] == ["hell", "hell", "hell", "hell"]
    assert _stack_hybrid_caches([{"step": 0}, {"step": 0}], [1, 1], [1, 2]) is None


def test_unpadded_batched_decode_mounted_engram_falls_back_cleanly() -> None:
    """Bug 1 regression: model-mounted `AnchoredMoEEngramBank` falls back cleanly (no `prev_tokens` shape crash)."""
    model, ctl, _ = _build_perturbed_loop_toy(seed=19, num_passes=2, n_layers=6)
    tok = ToyTokenizer()
    ecfg = EngramConfig(
        d_model=32,
        anchor_layers=(4,),
        num_passes=2,
        num_experts=4,
        top_k=2,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        tier1a_buckets=64,
        tier1b_buckets=64,
        tier1_dim=16,
    )
    mount = install_engram(
        model,
        EngramMountConfig(engram=ecfg, use_conv_cache=True),
        loop_controller=ctl,
    )
    assert _has_mounted_engram(model) is True

    prompts = ["hello world", "a much longer prompt for engram testing"]
    gen_serial = Generator(model, tok, "cpu", ctl, batch_size=1)
    gen_batched = Generator(model, tok, "cpu", ctl, batch_size=2, unpadded_batched_decode=True)

    # n=1 varying lengths: must NOT crash with `prev_tokens must have shape (2, 2), got (1, 2)`
    mount.reset_conv_state()
    ref_n1 = gen_serial.generate(prompts, max_new_tokens=5, temperature=0.0, n=1, depth=2, return_logprobs=True)
    mount.reset_conv_state()
    got_n1 = gen_batched.generate(prompts, max_new_tokens=5, temperature=0.0, n=1, depth=2, return_logprobs=True)
    for pi in range(len(prompts)):
        assert got_n1[pi][0].token_ids == ref_n1[pi][0].token_ids
        assert got_n1[pi][0].logprobs == pytest.approx(ref_n1[pi][0].logprobs, abs=1e-4)

    # n=2 single-prompt and multi-prompt: must also fall back to `_generate_rows` cleanly without shape mismatch
    mount.reset_conv_state()
    ref_n2 = gen_serial.generate(
        [prompts[0]], max_new_tokens=4, temperature=0.7, n=2, seed=5, depth=2, return_logprobs=True
    )
    mount.reset_conv_state()
    got_n2 = gen_batched.generate(
        [prompts[0]], max_new_tokens=4, temperature=0.7, n=2, seed=5, depth=2, return_logprobs=True
    )
    for j in range(2):
        assert got_n2[0][j].token_ids == ref_n2[0][j].token_ids
        assert got_n2[0][j].logprobs == pytest.approx(ref_n2[0][j].logprobs, abs=1e-4)

    mount.remove()
    assert _has_mounted_engram(model) is False


def test_unpadded_batched_decode_sparse_lsa_varying_vs_equal_length() -> None:
    """Bug 2: sparse D-LSA falls back on `has_left_pad=True` (zero sink/block shift) and batches equal len."""
    model, ctl, lsa = _build_perturbed_loop_toy(seed=23, num_passes=2, with_lsa=True, n_layers=6)
    assert lsa is not None
    assert _has_active_sparse_lsa(model) is True
    tok = ToyTokenizer()

    # 1) Varying lengths exceeding block_size=8 / window=8 (lens 20 and 36): exact parity with serial!
    p_short = "abcdefghijklmnopqrst"  # 20 bytes
    p_long = "abcdefghijklmnopqrstuvwxyz0123456789"  # 36 bytes
    assert len(tok.encode(p_short)) == 20 and len(tok.encode(p_long)) == 36

    gen_s = Generator(model, tok, "cpu", ctl, batch_size=1)
    gen_b = Generator(model, tok, "cpu", ctl, batch_size=2)

    ref_var = gen_s.generate([p_short, p_long], max_new_tokens=6, temperature=0.0, depth=2, return_logprobs=True)
    got_var = gen_b.generate([p_short, p_long], max_new_tokens=6, temperature=0.0, depth=2, return_logprobs=True)
    for pi in range(2):
        assert got_var[pi][0].token_ids == ref_var[pi][0].token_ids
        assert got_var[pi][0].logprobs == pytest.approx(ref_var[pi][0].logprobs, abs=1e-4)

    # 2) Varying lengths with GRPO `n=2`: single-prompt rollouts still batch at (2, 1) with exact parity!
    seen_shapes: list[tuple[int, int]] = []
    orig_fwd = model.forward

    def _spy_fwd(input_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        seen_shapes.append((int(input_ids.shape[0]), int(input_ids.shape[1])))
        return orig_fwd(input_ids, *args, **kwargs)

    model.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        got_grpo = gen_b.generate(
            [p_short, p_long], max_new_tokens=4, temperature=0.7, n=2, seed=11, depth=2, return_logprobs=True
        )
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]
    assert any(sh == (2, 1) for sh in seen_shapes), f"expected batched (2, 1) GRPO decode, got {seen_shapes}"
    assert all(len(o.token_ids) == 4 for r in got_grpo for o in r)

    # 3) Equal-length prompts (`has_left_pad=False`, both len=24): stays batched (2, 1) AND matches serial!
    p_eq_a = "aaaaabbbbbcccccdddddeeee"
    p_eq_b = "111112222233333444445555"
    assert len(tok.encode(p_eq_a)) == len(tok.encode(p_eq_b)) == 24
    ref_eq = gen_s.generate([p_eq_a, p_eq_b], max_new_tokens=5, temperature=0.0, depth=2, return_logprobs=True)

    seen_shapes.clear()
    model.forward = _spy_fwd  # type: ignore[method-assign]
    try:
        got_eq = gen_b.generate([p_eq_a, p_eq_b], max_new_tokens=5, temperature=0.0, depth=2, return_logprobs=True)
    finally:
        model.forward = orig_fwd  # type: ignore[method-assign]
    assert seen_shapes[:2] == [(1, 24), (1, 24)]
    assert seen_shapes[2:] == [(2, 1)] * 4
    for pi in range(2):
        assert got_eq[pi][0].token_ids == ref_eq[pi][0].token_ids
        assert got_eq[pi][0].logprobs == pytest.approx(ref_eq[pi][0].logprobs, abs=1e-4)


def test_stack_hybrid_caches_preserves_zero_cumulative_length_on_uninit_layers() -> None:
    """Bug 3 regression: uninitialized Pass-2 SharedKV `DynamicLayer` (`cumulative_length=0`) stays `0`."""

    class _DynLayer:
        def __init__(self, seq_len: int) -> None:
            self.keys: torch.Tensor | None = torch.randn(1, 2, seq_len, 4) if seq_len > 0 else None
            self.values: torch.Tensor | None = torch.randn(1, 2, seq_len, 4) if seq_len > 0 else None
            self.cumulative_length: int = seq_len
            self.batch_size: int = 1

    class _DynCache:
        def __init__(self, seq_len: int) -> None:
            self.layers = [_DynLayer(seq_len), _DynLayer(0)]  # L0 active, L1 uninitialized SharedKV slot
            self._seen_tokens = seq_len

    c0, c1 = _DynCache(5), _DynCache(9)
    stacked = _stack_hybrid_caches([c0, c1], [1, 1], [5, 9])
    assert stacked is not None
    assert stacked.layers[0].cumulative_length == 9
    assert stacked.layers[0].keys is not None and stacked.layers[0].keys.shape == (2, 2, 9, 4)
    assert stacked.layers[1].cumulative_length == 0
    assert stacked.layers[1].keys is None and stacked.layers[1].values is None
    assert stacked.layers[1].batch_size == 2


# ============================================================================ 2. LoopSpec Smart LSA & Selective Depth


def test_loopspec_smart_lsa_cache_preservation_and_boundary_truncation() -> None:
    """`crop_hybrid_cache` preserves immutable completed D-LSA blocks and only truncates across boundaries."""
    model, ctl, lsa = _build_perturbed_loop_toy(seed=202, num_passes=2, with_lsa=True, n_layers=6)
    assert lsa is not None
    tok = ToyTokenizer()
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant="native"),
        loop_controller=ctl,
        lsa_manager=lsa,
    )

    # Spy on `_cluster_blocks` calls across all indexers
    cluster_blocks_built: list[int] = []
    orig_fns: dict[int, Any] = {}
    for lid, ix in lsa.indexers.items():
        orig = ix._cluster_blocks
        orig_fns[lid] = orig

        def _spy_cluster(zblocks: torch.Tensor, _orig: Any = orig) -> Any:
            cluster_blocks_built.append(int(zblocks.shape[2]))
            return _orig(zblocks)

        ix._cluster_blocks = _spy_cluster  # type: ignore[method-assign]

    try:
        # Prompt len = 19 with block_size=8 -> 2 complete blocks [0..16), 3 tail tokens [16..19)
        prompt_19 = torch.tensor([[((i * 7 + 3) % 80) + 4 for i in range(19)]], dtype=torch.long)
        eng.set_active_passes(2)
        _, cache, _ = eng.prefill(prompt_19)
        assert len(cluster_blocks_built) > 0
        for ix in lsa.indexers.values():
            assert len(ix._cache) == 1
            ent = next(iter(ix._cache.values()))
            assert ent.n_blocks == 2 and ent.last_tk == 19

        # A) Within-block rollback (19 -> 22 -> crop back to 19): ZERO wipes & ZERO re-clustering!
        cluster_blocks_built.clear()
        for tid in (11, 12, 13):
            _, cache, _ = eng._run_text_model_step(torch.tensor([[tid]], dtype=torch.long), cache)
        assert len(cluster_blocks_built) == 0  # still 2 blocks (22 // 8 == 2)
        crop_hybrid_cache(cache, 19, lsa_manager=lsa)

        for ix in lsa.indexers.values():
            assert len(ix._cache) == 1, "unaffected BucketIndex blocks must NOT be wiped on within-block rollback"
            ent = next(iter(ix._cache.values()))
            assert ent.n_blocks == 2
            assert ent.last_tk == 19
            assert ent.assembled is not None

        # Next decode step (19 -> 20) hits O(1) cache with ZERO `_cluster_blocks` calls!
        _, cache, _ = eng._run_text_model_step(torch.tensor([[14]], dtype=torch.long), cache)
        assert len(cluster_blocks_built) == 0

        # B) Cross-boundary rollback (20 -> 26 crosses block 3 at 24 -> crop back to 22):
        # Must truncate in O(1) to valid_blocks=2 (dropping tainted block 2) while keeping blocks [0, 1]!
        for tid in (15, 16, 17, 18, 19, 20):
            _, cache, _ = eng._run_text_model_step(torch.tensor([[tid]], dtype=torch.long), cache)
        for ix in lsa.indexers.values():
            ent = next(iter(ix._cache.values()))
            assert ent.n_blocks == 3 and ent.last_tk == 26

        cluster_blocks_built.clear()
        crop_hybrid_cache(cache, 22, lsa_manager=lsa)
        for ix in lsa.indexers.values():
            assert len(ix._cache) == 1
            ent = next(iter(ix._cache.values()))
            assert ent.n_blocks == 2
            assert ent.last_tk == 22
            assert ent.labels.shape[2] == 2
            assert ent.assembled is None

        # Crossing 24 again (22 -> 25) clusters ONLY the 1 new block (NOT blocks 0..1)!
        _, cache, _ = eng._run_text_model_step(torch.tensor([[21, 22, 23]], dtype=torch.long), cache)
        assert len(cluster_blocks_built) == len(lsa.indexers)
        assert all(nb_new == 1 for nb_new in cluster_blocks_built), (
            f"expected only 1 new block clustered per layer, got {cluster_blocks_built}"
        )

        # C) Rollback below block_size (target=5 -> valid_blocks=0) cleanly evicts all stale entries
        crop_hybrid_cache(cache, 5, lsa_manager=lsa)
        for ix in lsa.indexers.values():
            assert len(ix._cache) == 0

        # D) End-to-end exact_loopspec with perturbed d=2 + LSA stays 100% bit-exact lossless AND avoids full rebuilds!
        prompt_list = [((i * 5 + 7) % 80) + 4 for i in range(18)]  # 2 complete blocks
        d2_ref = eng.generate(prompt_list, max_new_tokens=16, depth=2, temperature=0.0, ignore_eos=True)

        cluster_blocks_built.clear()
        spec_eng = LoopSpecEngine(
            eng,
            LoopSpecConfig(
                draft_passes=1,
                verify_passes=2,
                gamma=3,
                mode="exact_loopspec",
                temperature=0.0,
                max_new_tokens=16,
            ),
        )
        res = spec_eng.generate(prompt_list, ignore_eos=True)
        assert res.token_ids == d2_ref.token_ids
        assert res.metrics.commit_replay_steps > 0
        # After prefill builds the initial 2 blocks per layer, NO subsequent rollback ever rebuilds >= 2 blocks at once!
        post_prefill_builds = cluster_blocks_built[len(lsa.indexers):]
        assert all(nb_new == 1 for nb_new in post_prefill_builds), (
            f"rollback unexpectedly rebuilt prior completed blocks: {post_prefill_builds}"
        )
    finally:
        for lid, orig in orig_fns.items():
            lsa.indexers[lid]._cluster_blocks = orig  # type: ignore[method-assign]


@pytest.mark.parametrize("kv_quant", ["native", "fp8"])
def test_loopspec_selective_depth_reuses_d1_prefix_bit_exact(kv_quant: str) -> None:
    """`selective_depth` with `reuse_d1_prefix=True` skips prelude+core-pass-1 recompute and stays 100% bit-exact."""
    model, ctl, lsa = _build_perturbed_loop_toy(seed=505, num_passes=2, with_lsa=True, n_layers=6)
    tok = ToyTokenizer()
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant=kv_quant),
        loop_controller=ctl,
        lsa_manager=lsa,
    )
    prompt = [((i * 3 + 5) % 80) + 4 for i in range(14)]
    max_new = 10

    d2_ref = eng.generate(prompt, max_new_tokens=max_new, depth=2, temperature=0.0, ignore_eos=True)

    # Count decode invocations of Prelude layer 0 and Core Pass-1 entry layer
    counts = {"prelude0": 0, "core_p1": 0, "counting": False}

    def _count_pre0(_m: nn.Module, _i: Any, _o: Any) -> None:
        if counts["counting"] and _i[0].shape[1] == 1:
            counts["prelude0"] += 1

    def _count_p1(_m: nn.Module, _i: Any, _o: Any) -> None:
        if counts["counting"] and _i[0].shape[1] == 1:
            counts["core_p1"] += 1

    h0 = eng.text_model.layers[0].register_forward_hook(_count_pre0)
    h1 = eng.text_model.layers[ctl.spec.prelude_end].register_forward_hook(_count_p1)
    try:
        # 1) All tokens escalate with `reuse_d1_prefix=True` (default)
        counts["prelude0"] = counts["core_p1"] = 0
        counts["counting"] = True
        spec_fast = LoopSpecEngine(
            eng,
            LoopSpecConfig(
                mode="selective_depth",
                entropy_threshold=0.0,
                confidence_threshold=1.0,
                reuse_d1_prefix=True,
                temperature=0.0,
                max_new_tokens=max_new,
            ),
        )
        res_fast = spec_fast.generate(prompt, ignore_eos=True)
        counts["counting"] = False
        fast_pre0, fast_p1 = counts["prelude0"], counts["core_p1"]

        # 2) Same run with `reuse_d1_prefix=False` (full rollback baseline)
        counts["prelude0"] = counts["core_p1"] = 0
        counts["counting"] = True
        res_full = spec_fast.generate(prompt, ignore_eos=True, reuse_d1_prefix=False)
        counts["counting"] = False
        full_pre0, full_p1 = counts["prelude0"], counts["core_p1"]
    finally:
        h0.remove()
        h1.remove()

    n_decode = max_new - 1
    assert res_fast.token_ids == d2_ref.token_ids
    assert res_full.token_ids == d2_ref.token_ids
    assert res_fast.metrics.d2_escalated_tokens == n_decode
    assert res_fast.metrics.d1_prefix_reused_steps == n_decode
    assert res_full.metrics.d1_prefix_reused_steps == 0
    # Fast reuse runs prelude + core pass-1 ONLY ONCE per decode token (vs TWICE without reuse!)
    assert fast_pre0 == n_decode and fast_p1 == n_decode
    assert full_pre0 == 2 * n_decode and full_p1 == 2 * n_decode

    # 3) Mixed confident + escalated steps: fast prefix reuse matches full rollback bit-exactly
    probe_state = {"calls": 0}

    def _alternating_head(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if eng.active_passes == 1 and out.shape[1] == 1:
            idx = probe_state["calls"]
            probe_state["calls"] += 1
            if idx % 2 == 0:
                peaked = torch.full_like(out, -6.0)
                peaked[..., 9] = 6.0
                return peaked
            return torch.zeros_like(out)
        return out

    hh = eng.lm_head.register_forward_hook(_alternating_head)
    try:
        probe_state["calls"] = 0
        mixed_fast = spec_fast.generate(
            prompt, entropy_threshold=0.65, confidence_threshold=0.85, reuse_d1_prefix=True, ignore_eos=True
        )
        probe_state["calls"] = 0
        mixed_full = spec_fast.generate(
            prompt, entropy_threshold=0.65, confidence_threshold=0.85, reuse_d1_prefix=False, ignore_eos=True
        )
    finally:
        hh.remove()

    assert mixed_fast.token_ids == mixed_full.token_ids
    assert mixed_fast.metrics.d1_only_tokens == mixed_full.metrics.d1_only_tokens > 0
    assert mixed_fast.metrics.d2_escalated_tokens == mixed_full.metrics.d2_escalated_tokens > 0
    assert mixed_fast.metrics.d1_prefix_reused_steps == mixed_fast.metrics.d2_escalated_tokens
    assert mixed_full.metrics.d1_prefix_reused_steps == 0


# ============================================================================ 3. Engine Sync-Free Expert Stats Toggle


def test_engine_collect_expert_stats_toggle_skips_hot_decode_syncs() -> None:
    """`collect_expert_stats=False` (default) avoids per-token `_unique_experts_last_step()` in decode."""
    assert InferenceConfig().collect_expert_stats is False

    model, ctl, _ = _build_perturbed_loop_toy(seed=99, num_passes=3, n_layers=6)
    tok = ToyTokenizer()
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(active_passes=3),
        loop_controller=ctl,
    )
    prompt = [5, 11, 17, 23, 29, 35]
    max_new = 10

    calls: list[int] = []
    decode_steps_seen = {"n": 0}
    orig_u = eng._unique_experts_last_step
    orig_step = eng._run_text_model_step

    def _spy_step(*args: Any, **kwargs: Any) -> Any:
        decode_steps_seen["n"] += 1
        return orig_step(*args, **kwargs)

    def _spy_unique() -> float:
        calls.append(decode_steps_seen["n"])
        return orig_u()

    eng._unique_experts_last_step = _spy_unique  # type: ignore[method-assign]
    eng._run_text_model_step = _spy_step  # type: ignore[method-assign]
    try:
        # Default (`collect_expert_stats=False`): ZERO calls during decode steps, 1 call after decode finishes
        calls.clear()
        decode_steps_seen["n"] = 0
        res_fast_d3 = eng.generate(prompt, max_new_tokens=max_new, depth=3, ignore_eos=True)
        fast_calls = list(calls)

        calls.clear()
        decode_steps_seen["n"] = 0
        res_fast_d1 = eng.generate(prompt, max_new_tokens=max_new, depth=1, ignore_eos=True)

        # Explicit (`collect_expert_stats=True`): called after prefill + every decode step (1 + max_new - 1 = max_new)
        calls.clear()
        decode_steps_seen["n"] = 0
        res_full_d3 = eng.generate(
            prompt, max_new_tokens=max_new, depth=3, ignore_eos=True, collect_expert_stats=True
        )
        full_calls = list(calls)
    finally:
        eng._unique_experts_last_step = orig_u  # type: ignore[method-assign]
        eng._run_text_model_step = orig_step  # type: ignore[method-assign]

    assert res_fast_d3.token_ids == res_full_d3.token_ids
    # Default mode: called ONCE at the very end (after 1 prefill + 9 decode steps completed), NEVER mid-decode!
    assert fast_calls == [max_new]
    # Full stats mode: called after prefill (step 1) and after every decode step (2..10)
    assert full_calls == list(range(1, max_new + 1))
    # End-of-run sample still reports valid expert diversity (d=3 > d=1)
    assert res_fast_d3.metrics.unique_experts_per_tok > res_fast_d1.metrics.unique_experts_per_tok > 0.0

    # `benchmark()` enables `collect_expert_stats=True` and reports full expert diversity across depths
    bench = eng.benchmark(prompt_len=16, gen_len=5, depths=(1, 2, 3))
    assert bench[3]["unique_experts_per_tok"] > bench[1]["unique_experts_per_tok"] > 0.0
