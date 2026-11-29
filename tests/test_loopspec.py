"""Comprehensive tests for Stage U3 `LoopSpec` (`arXiv:2609.17184`) + `Floodgates` (`arXiv:2611.33896`)."""
from __future__ import annotations

from typing import Any

import pytest
import torch

from qloop.data.tokenizer import ToyTokenizer
from qloop.infer import (
    InferenceConfig,
    LoopSpecConfig,
    LoopSpecEngine,
    LoopSpecMetrics,
    LoopSpecResult,
    OptimizedLoopInferenceEngine,
    QuantizedHybridCache,
)
from qloop.infer.loopspec import (
    HybridStateSnapshot,
    cache_seq_len,
    crop_hybrid_cache,
    restore_hybrid_state,
    snapshot_hybrid_state,
)
from qloop.memory.engram import AnchoredMoEEngramBank, EngramConfig
from qloop.model.hssd import HSSDCacheState, HSSDHybridCache
from qloop.model.loop import LoopController, LoopSpec, apply_loop
from qloop.model.lsa import LSAConfig, install_lsa
from qloop.model.toy import ToyConfig, ToyForCausalLM, ToyHybridCache


def _build_toy_loop_model(
    seed: int = 42,
    *,
    num_passes: int = 2,
    perturb_d2: bool = False,
    with_lsa: bool = False,
    kv_share: bool = True,
) -> tuple[ToyForCausalLM, ToyTokenizer, LoopController, Any]:
    """Build a hybrid (Gated DeltaNet + Gated Attention) `ToyForCausalLM` wrapped with `LoopController`."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    tok = ToyTokenizer()

    tcfg = ToyConfig(
        vocab_size=tok.vocab_size,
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
            "linear_attention",  # L0 prelude
            "full_attention",    # L1 prelude
            "linear_attention",  # L2 core
            "linear_attention",  # L3 core
            "full_attention",    # L4 core
            "full_attention",    # L5 coda
        ],
    )
    model = ToyForCausalLM(tcfg).eval()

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

    spec = LoopSpec(
        prelude_end=2,
        core_end=5,
        num_passes=num_passes,
        target_virtual_layers=6 + 3 * (num_passes - 1),
        kv_share=kv_share,
        gate_init=0.0,
        bridge_rank=4,
        step_embedding=True,
        per_pass_router=True,
        router_adapter_rank=4,
        router_repel_init=0.0,
    )
    loop = apply_loop(model, spec)

    if perturb_d2:
        with torch.no_grad():
            # Strong d=2 adapter perturbations so d=1 and d=2 diverge frequently
            loop.adapters.gates.uniform_(0.9, 1.8, generator=gen)
            if loop.adapters.bridge.step_emb is not None:
                loop.adapters.bridge.step_emb.normal_(0.0, 0.6, generator=gen)
            if loop.adapters.bridge.rank > 0:
                loop.adapters.bridge.up.weight.normal_(0.0, 0.5, generator=gen)
            if loop.adapters.pass_router is not None:
                loop.adapters.pass_router.up.normal_(0.0, 0.9, generator=gen)
                loop.adapters.pass_router.bias.normal_(0.0, 0.5, generator=gen)
                loop.adapters.pass_router.repel.fill_(2.5)

    model.eval()
    return model, tok, loop, lsa


def _collect_tensor_ptrs(obj: Any, out: set[int]) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.numel() > 0:
            out.add(int(obj.untyped_storage().data_ptr()))
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_tensor_ptrs(x, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_tensor_ptrs(v, out)
    elif hasattr(obj, "__dataclass_fields__"):
        for f in obj.__dataclass_fields__:
            _collect_tensor_ptrs(getattr(obj, f), out)


# ============================================================================ config & constructor validation


def test_config_validation_and_engine_guards() -> None:
    LoopSpecConfig().validate()
    LoopSpecConfig(mode="selective_depth", entropy_threshold=0.5, confidence_threshold=0.8).validate()

    with pytest.raises(ValueError):
        LoopSpecConfig(draft_passes=2, verify_passes=2).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(draft_passes=0, verify_passes=2).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(min_gamma=0).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(min_gamma=5, max_gamma=3, gamma=4).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(gamma=9, max_gamma=8).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(mode="bogus").validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(entropy_threshold=-0.1).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(confidence_threshold=1.2).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(temperature=-0.5).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(top_p=0.0).validate()
    with pytest.raises(ValueError):
        LoopSpecConfig(top_k=-1).validate()

    # Non-loop model must be rejected by LoopSpecEngine
    plain_model = ToyForCausalLM(ToyConfig(num_hidden_layers=4, full_attention_interval=4)).eval()
    plain_engine = OptimizedLoopInferenceEngine(plain_model)
    with pytest.raises(ValueError, match="loop_controller"):
        LoopSpecEngine(plain_engine)

    # verify_passes > num_passes must be rejected
    model, tok, loop, _ = _build_toy_loop_model(seed=1, num_passes=2)
    eng = OptimizedLoopInferenceEngine(model, tokenizer=tok, loop_controller=loop)
    with pytest.raises(ValueError, match="num_passes"):
        LoopSpecEngine(eng, LoopSpecConfig(draft_passes=1, verify_passes=3))


# ============================================================================ hybrid cache snapshot & rollback tests


@pytest.mark.parametrize("kv_quant", ["native", "fp8", "hadamard_int4"])
def test_hybrid_cache_snapshot_restore_compact_no_kv_copy(kv_quant: str) -> None:
    """Snapshot copies ONLY compact recurrent/conv states (zero KV copies) and restores bit-exact state."""
    model, tok, loop, lsa = _build_toy_loop_model(seed=11, num_passes=2, perturb_d2=True, with_lsa=True)
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant=kv_quant),
        loop_controller=loop,
        lsa_manager=lsa,
    )

    prompt_ids = torch.tensor([[5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59]], dtype=torch.long)
    eng.set_active_passes(2)
    _, cache, _ = eng.prefill(prompt_ids)
    pos = cache_seq_len(cache)
    assert pos == prompt_ids.shape[1]

    if kv_quant == "native":
        assert isinstance(cache, ToyHybridCache)
    else:
        assert isinstance(cache, QuantizedHybridCache)

    # Attach an optional cache.engram_conv_states dict + explicit AnchoredMoEEngramBank with active conv state
    cache.engram_conv_states = {"anchor_0": torch.randn(1, 32, 3)}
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
    engram_bank = AnchoredMoEEngramBank(ecfg, loop_spec=loop.spec)
    with torch.no_grad():
        engram_bank.anchor(4).conv1d.weight.normal_(0.0, 0.1)
        engram_bank.tier1.tier1a_embed.weight.normal_(0.0, 0.1)
        engram_bank(
            4,
            torch.randn(1, prompt_ids.shape[1], 32),
            input_ids=prompt_ids,
            pass_idx=0,
            use_conv_cache=True,
        )
    engram_buf_before = engram_bank.anchor(4).get_conv_state(0).conv_buffer.clone()
    cache_engram_before = cache.engram_conv_states["anchor_0"].clone()

    # Capture reference KV & recurrent tensors before speculative steps
    ref_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kv_ptrs: set[int] = set()
    for idx, lt in enumerate(cache.layer_types):
        if lt == "full_attention":
            if isinstance(cache, QuantizedHybridCache):
                if cache._k_slots[idx] is not None:
                    ref_kv[idx] = (
                        cache._k_slots[idx].dequantize(torch.float32).clone(),
                        cache._v_slots[idx].dequantize(torch.float32).clone(),
                    )
                    k_slot = cache._k_slots[idx]
                    v_slot = cache._v_slots[idx]
                    _collect_tensor_ptrs(k_slot.q_data if kv_quant == "fp8" else k_slot.packed, kv_ptrs)
                    _collect_tensor_ptrs(v_slot.q_data if kv_quant == "fp8" else v_slot.packed, kv_ptrs)
            elif cache.key_cache[idx] is not None:
                ref_kv[idx] = (cache.key_cache[idx].clone(), cache.value_cache[idx].clone())
                _collect_tensor_ptrs(cache.key_cache[idx], kv_ptrs)
                _collect_tensor_ptrs(cache.value_cache[idx], kv_ptrs)
    assert ref_kv

    ref_conv = [None if c is None else c.clone() for c in cache.conv_states]
    ref_rec = [None if r is None else r.clone() for r in cache.recurrent_states]

    # Take compact snapshot
    snap = snapshot_hybrid_state(cache, engram_bank=engram_bank)
    assert isinstance(snap, HybridStateSnapshot)
    assert snap.seq_len == pos

    # Verify ZERO KV tensor storage pointers appear in snapshot
    snap_ptrs: set[int] = set()
    _collect_tensor_ptrs(snap, snap_ptrs)
    assert kv_ptrs.isdisjoint(snap_ptrs), "snapshot must NOT reference or deep-copy full-attention KV tensors!"

    # Mutate cache + engram bank with 3 speculative steps
    eng.set_active_passes(1)
    for tok_id in (7, 13, 19):
        _, cache, _ = eng._run_text_model_step(torch.tensor([[tok_id]], dtype=torch.long), cache)
    cache.engram_conv_states["anchor_0"].add_(5.0)
    with torch.no_grad():
        engram_bank(
            4,
            torch.randn(1, 3, 32),
            input_ids=torch.tensor([[7, 13, 19]], dtype=torch.long),
            pass_idx=0,
            use_conv_cache=True,
        )
    assert cache_seq_len(cache) == pos + 3
    assert not torch.equal(engram_bank.anchor(4).get_conv_state(0).conv_buffer, engram_buf_before)

    # Restore snapshot (including LSA cache clear)
    restore_hybrid_state(cache, snap, engram_bank=engram_bank, lsa_manager=lsa)
    assert cache_seq_len(cache) == pos
    assert torch.equal(cache.engram_conv_states["anchor_0"], cache_engram_before)
    assert torch.equal(engram_bank.anchor(4).get_conv_state(0).conv_buffer, engram_buf_before)
    for ix in lsa.indexers.values():
        assert len(ix._cache) == 0

    for idx, (rk, rv) in ref_kv.items():
        if isinstance(cache, QuantizedHybridCache):
            ak = cache._k_slots[idx].dequantize(torch.float32)
            av = cache._v_slots[idx].dequantize(torch.float32)
        else:
            ak = cache.key_cache[idx]
            av = cache.value_cache[idx]
        assert torch.equal(ak, rk)
        assert torch.equal(av, rv)

    for idx, rc in enumerate(ref_conv):
        if rc is None:
            assert cache.conv_states[idx] is None
        else:
            assert torch.equal(cache.conv_states[idx], rc)

    for idx, rr in enumerate(ref_rec):
        if rr is None:
            assert cache.recurrent_states[idx] is None
        else:
            assert torch.equal(cache.recurrent_states[idx], rr)

    # Verify snapshot remains immutable and reusable across a second mutation + restore
    cache.conv_states[0].mul_(0.0)
    restore_hybrid_state(cache, snap, engram_bank=engram_bank, lsa_manager=lsa)
    assert torch.equal(cache.conv_states[0], ref_conv[0])


def test_snapshot_restore_hssd_cache_state_and_zero_crop() -> None:
    """Verify `snapshot_hybrid_state` / `restore_hybrid_state` / `crop_hybrid_cache` on `HSSDHybridCache`."""
    hcache = HSSDHybridCache(num_layers=2, layer_types=["linear_attention", "full_attention"])
    st = HSSDCacheState.zeros(
        batch_size=1,
        num_pages=2,
        num_v_heads=2,
        head_k_dim=4,
        head_v_dim=4,
        chunk_size=4,
        window_chunks=2,
    )
    st.page_states.normal_()
    st.step_count.fill_(5)
    hcache.recurrent_states[0] = st
    hcache.conv_states[0] = torch.randn(1, 8, 3)
    hcache.update(torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4), layer_idx=1)

    snap = snapshot_hybrid_state(hcache)
    assert snap.seq_len == 5
    orig_pages = st.page_states.clone()
    orig_conv = hcache.conv_states[0].clone()

    # Mutate in-place + grow KV
    hcache.recurrent_states[0].page_states.add_(9.0)
    hcache.recurrent_states[0].step_count.fill_(8)
    hcache.conv_states[0].fill_(0.0)
    hcache.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), layer_idx=1)
    assert cache_seq_len(hcache) == 8

    restore_hybrid_state(hcache, snap)
    assert cache_seq_len(hcache) == 5
    assert int(hcache.recurrent_states[0].step_count.item()) == 5
    assert torch.equal(hcache.recurrent_states[0].page_states, orig_pages)
    assert torch.equal(hcache.conv_states[0], orig_conv)

    # Cropping to 0 resets KV cleanly without crashing
    crop_hybrid_cache(hcache, 0)
    assert hcache.key_cache[1] is None
    assert hcache.value_cache[1] is None


def test_snapshot_restore_hf524_layer_based_cache_and_qcache_zero_crop() -> None:
    """Verify HF >= 5.24 per-layer cache fallback and `QuantizedHybridCache` target_len=0 restore."""

    class _FakeHFLayer:
        def __init__(self, is_full: bool) -> None:
            self.keys = torch.randn(1, 2, 4, 8) if is_full else None
            self.values = torch.randn(1, 2, 4, 8) if is_full else None
            self.conv_states = None if is_full else [torch.randn(1, 8, 3)]
            self.recurrent_states = None if is_full else [torch.randn(1, 2, 4, 4)]

    class _FakeHFCache:
        def __init__(self) -> None:
            self.layers = [_FakeHFLayer(False), _FakeHFLayer(True)]

        def get_seq_length(self) -> int:
            return 0 if self.layers[1].keys is None else int(self.layers[1].keys.shape[-2])

    fc = _FakeHFCache()
    orig_k = fc.layers[1].keys.clone()
    orig_conv = fc.layers[0].conv_states[0].clone()
    orig_rec = fc.layers[0].recurrent_states[0].clone()

    snap = snapshot_hybrid_state(fc)
    assert snap.seq_len == 4

    fc.layers[1].keys = torch.cat([fc.layers[1].keys, torch.randn(1, 2, 2, 8)], dim=-2)
    fc.layers[1].values = torch.cat([fc.layers[1].values, torch.randn(1, 2, 2, 8)], dim=-2)
    fc.layers[0].conv_states[0].add_(3.0)
    fc.layers[0].recurrent_states[0].add_(4.0)
    assert cache_seq_len(fc) == 6

    restore_hybrid_state(fc, snap)
    assert cache_seq_len(fc) == 4
    assert torch.equal(fc.layers[1].keys, orig_k)
    assert torch.equal(fc.layers[0].conv_states[0], orig_conv)
    assert torch.equal(fc.layers[0].recurrent_states[0], orig_rec)

    # QuantizedHybridCache with target_len=0 preserves restored recurrent/conv state while clearing KV
    qc = QuantizedHybridCache(num_layers=2, layer_types=["linear_attention", "full_attention"], mode="fp8")
    qc.conv_states[0] = torch.randn(1, 8, 3)
    qc.recurrent_states[0] = torch.randn(1, 2, 4, 4)
    q_snap = snapshot_hybrid_state(qc)
    assert q_snap.seq_len == 0
    qc.update(torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8), layer_idx=1)
    qc.conv_states[0].zero_()
    restore_hybrid_state(qc, q_snap, target_len=0)
    assert qc._k_slots[1] is None
    assert torch.equal(qc.conv_states[0], q_snap.conv_states[0])


# ============================================================================ bit-exact lossless equivalence tests


@pytest.mark.parametrize("kv_quant", ["native", "fp8", "hadamard_int4"])
@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_exact_loopspec_zero_init_d2_bit_exact_and_zero_replays(kv_quant: str, gamma: int) -> None:
    """Regime 1: Zero-init d=2 adapters -> 100% identical tokens to d=2, 100% acceptance, bonus tokens, 0 replays."""
    model, tok, loop, _ = _build_toy_loop_model(seed=101, num_passes=2, perturb_d2=False)
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant=kv_quant),
        loop_controller=loop,
    )
    prompt = [3, 9, 14, 21, 28, 35, 42]
    max_new = 18

    eng.set_active_passes(1)  # verify LoopSpecEngine restores original active_passes cleanly
    baseline = eng.generate(prompt, max_new_tokens=max_new, depth=2, temperature=0.0, ignore_eos=True)

    spec_eng = LoopSpecEngine(
        eng,
        LoopSpecConfig(
            draft_passes=1,
            verify_passes=2,
            gamma=gamma,
            min_gamma=1,
            max_gamma=8,
            adaptive_gamma=True,
            mode="exact_loopspec",
            temperature=0.0,
            max_new_tokens=max_new,
        ),
    )
    res = spec_eng.generate(prompt, ignore_eos=True)

    assert isinstance(res, LoopSpecResult)
    assert isinstance(res.metrics, LoopSpecMetrics)
    assert eng.active_passes == 1  # restored in finally:
    assert res.token_ids == baseline.token_ids, (
        f"kv_quant={kv_quant} gamma={gamma} mismatch: {res.token_ids} != {baseline.token_ids}"
    )
    assert res.prompt_token_ids == prompt
    assert res.finish_reason == "length"
    assert res.stop_token_id is None
    assert res.metrics.mode == "exact_loopspec"
    assert res.metrics.prompt_tokens == len(prompt)
    assert res.metrics.generated_tokens == max_new
    assert res.metrics.acceptance_rate == 1.0
    assert res.metrics.accepted_draft_tokens == res.metrics.total_draft_tokens > 0
    assert res.metrics.bonus_tokens > 0
    assert res.metrics.commit_replay_steps == 0
    assert res.metrics.effective_passes_per_token < 2.0
    assert res.to_dict()["metrics"]["acceptance_rate"] == 1.0


@pytest.mark.parametrize("kv_quant", ["native", "fp8"])
@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_exact_loopspec_perturbed_d2_bit_exact_with_rejections(kv_quant: str, gamma: int) -> None:
    """Regime 2: Strongly perturbed d=2 adapters -> frequent partial rejections, bit-exact rollback & replay."""
    model, tok, loop, lsa = _build_toy_loop_model(seed=202, num_passes=2, perturb_d2=True, with_lsa=True)
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant=kv_quant),
        loop_controller=loop,
        lsa_manager=lsa,
    )
    prompt = [4, 12, 19, 25, 33, 40, 48, 55, 62, 70]
    max_new = 20

    # Sanity-check that d=1 and d=2 genuinely diverge on this perturbed model
    d1_res = eng.generate(prompt, max_new_tokens=max_new, depth=1, temperature=0.0, ignore_eos=True)
    d2_res = eng.generate(prompt, max_new_tokens=max_new, depth=2, temperature=0.0, ignore_eos=True)
    assert d1_res.token_ids != d2_res.token_ids, "perturbed d=2 must diverge from d=1 to test rejections"

    eng.set_active_passes(2)
    spec_eng = LoopSpecEngine(
        eng,
        LoopSpecConfig(
            draft_passes=1,
            verify_passes=2,
            gamma=gamma,
            min_gamma=1,
            max_gamma=8,
            adaptive_gamma=True,
            mode="exact_loopspec",
            temperature=0.0,
            max_new_tokens=max_new,
        ),
    )
    res = spec_eng.generate(prompt, ignore_eos=True)

    assert eng.active_passes == 2  # restored in finally:
    assert res.token_ids == d2_res.token_ids, (
        f"kv_quant={kv_quant} gamma={gamma} mismatch: {res.token_ids} != {d2_res.token_ids}"
    )
    assert res.metrics.verify_steps > 0
    assert res.metrics.total_draft_tokens > 0
    assert res.metrics.accepted_draft_tokens < res.metrics.total_draft_tokens, "expected genuine rejections"
    assert res.metrics.commit_replay_steps > 0, "expected hybrid recurrent+KV rollback and commit replay"
    assert 0.0 <= res.metrics.acceptance_rate < 1.0


def test_exact_loopspec_stop_token_handling() -> None:
    """Stop token in exact_loopspec matches baseline d=2 stop position and reason exactly."""
    model, tok, loop, _ = _build_toy_loop_model(seed=303, num_passes=2, perturb_d2=True)
    eng = OptimizedLoopInferenceEngine(model, tokenizer=tok, loop_controller=loop)
    prompt = [5, 10, 15, 20, 25]

    full_d2 = eng.generate(prompt, max_new_tokens=16, depth=2, temperature=0.0, ignore_eos=True)
    stop_tok = full_d2.token_ids[7]  # pick an interior token as stop token

    base_stop = eng.generate(
        prompt,
        max_new_tokens=16,
        depth=2,
        temperature=0.0,
        stop_token_ids=(stop_tok,),
    )
    spec_eng = LoopSpecEngine(
        eng,
        LoopSpecConfig(
            draft_passes=1,
            verify_passes=2,
            gamma=4,
            mode="exact_loopspec",
            temperature=0.0,
            max_new_tokens=16,
            stop_token_ids=(stop_tok,),
        ),
    )
    spec_stop = spec_eng.generate(prompt)

    assert spec_stop.token_ids == base_stop.token_ids
    assert spec_stop.finish_reason == "stop"
    assert spec_stop.stop_token_id == stop_tok


# ============================================================================ stochastic sampling & cache invariants


@pytest.mark.parametrize("kv_quant", ["native", "fp8"])
def test_exact_loopspec_stochastic_sampling_and_cache_invariants(kv_quant: str) -> None:
    """Stochastic temperature=0.8, top_p=0.95 produces valid finite tokens, telemetry & exact cache invariants."""
    model, tok, loop, _ = _build_toy_loop_model(seed=404, num_passes=2, perturb_d2=True)
    eng = OptimizedLoopInferenceEngine(
        model,
        tokenizer=tok,
        cfg=InferenceConfig(kv_cache_quant=kv_quant),
        loop_controller=loop,
    )
    prompt = [6, 13, 22, 31, 44, 51]
    max_new = 24
    vocab = model.config.vocab_size

    # Spy on create_cache to assert exact cache length invariants after generation
    created_caches: list[Any] = []
    orig_create_cache = eng.create_cache

    def _spy_create_cache(*args: Any, **kwargs: Any) -> Any:
        c = orig_create_cache(*args, **kwargs)
        created_caches.append(c)
        return c

    eng.create_cache = _spy_create_cache  # type: ignore[method-assign]

    cfg = LoopSpecConfig(
        draft_passes=1,
        verify_passes=2,
        gamma=4,
        min_gamma=1,
        max_gamma=8,
        adaptive_gamma=True,
        mode="exact_loopspec",
        temperature=0.8,
        top_p=0.95,
        max_new_tokens=max_new,
        seed=12345,
    )
    spec_eng = LoopSpecEngine(eng, cfg)
    res1 = spec_eng.generate(prompt, ignore_eos=True)
    res2 = spec_eng.generate(prompt, ignore_eos=True)

    # Deterministic given the same seed
    assert res1.token_ids == res2.token_ids
    assert len(res1.token_ids) == max_new
    assert all(isinstance(t, int) and 0 <= t < vocab for t in res1.token_ids)

    m = res1.metrics
    assert m.prompt_tokens == len(prompt)
    assert m.generated_tokens == max_new
    assert m.draft_steps == m.total_draft_tokens > 0
    assert m.verify_steps > 0
    assert 0.0 <= m.acceptance_rate <= 1.0
    assert m.mean_accepted_per_verify >= 0.0
    assert m.effective_passes_per_token > 0.0
    assert m.prefill_ms >= 0.0
    assert m.decode_ms >= 0.0
    assert m.total_ms >= m.prefill_ms
    assert m.decode_tok_s > 0.0

    # Check exact cache length invariants on every live cache created
    assert len(created_caches) == 2
    for cache in created_caches:
        final_len = cache_seq_len(cache)
        assert len(prompt) <= final_len <= len(prompt) + max_new
        # Every populated full-attention layer must agree on exact cache sequence length
        full_lens = set()
        for idx, lt in enumerate(cache.layer_types):
            if lt == "full_attention":
                if isinstance(cache, QuantizedHybridCache):
                    if cache._kv_seq_len(idx) > 0:
                        full_lens.add(cache._kv_seq_len(idx))
                elif cache.key_cache[idx] is not None:
                    full_lens.add(int(cache.key_cache[idx].shape[-2]))
                    assert int(cache.value_cache[idx].shape[-2]) == int(cache.key_cache[idx].shape[-2])
        assert full_lens == {final_len}


# ============================================================================ Floodgates selective_depth tests


def test_selective_depth_floodgates_routing_and_bounds() -> None:
    """`Floodgates` selective_depth routes confident tokens to d=1 and uncertain tokens to d=2."""
    model, tok, loop, _ = _build_toy_loop_model(seed=505, num_passes=2, perturb_d2=True)
    eng = OptimizedLoopInferenceEngine(model, tokenizer=tok, loop_controller=loop)
    prompt = [2, 8, 16, 24, 32, 40]
    max_new = 14

    # 1) Permissive thresholds -> all decode tokens stay at d=1 (matches depth=1 generation!)
    d1_ref = eng.generate(prompt, max_new_tokens=max_new, depth=1, temperature=0.0, ignore_eos=True)
    spec_all_d1 = LoopSpecEngine(
        eng,
        LoopSpecConfig(
            mode="selective_depth",
            entropy_threshold=100.0,
            confidence_threshold=0.0,
            temperature=0.0,
            max_new_tokens=max_new,
        ),
    )
    res_d1 = spec_all_d1.generate(prompt, ignore_eos=True)
    assert res_d1.metrics.mode == "selective_depth"
    assert res_d1.metrics.d1_only_tokens == max_new - 1
    assert res_d1.metrics.d2_escalated_tokens == 0
    assert res_d1.metrics.effective_passes_per_token == 1.0
    assert 1.0 <= res_d1.metrics.effective_passes_per_token <= 2.0
    assert len(res_d1.token_ids) == max_new

    # 2) Strict thresholds -> all decode tokens escalate to d=2 (exact match with depth=2 generation!)
    d2_ref = eng.generate(prompt, max_new_tokens=max_new, depth=2, temperature=0.0, ignore_eos=True)
    spec_all_d2 = LoopSpecEngine(
        eng,
        LoopSpecConfig(
            mode="selective_depth",
            entropy_threshold=0.0,
            confidence_threshold=1.0,
            temperature=0.0,
            max_new_tokens=max_new,
        ),
    )
    res_d2 = spec_all_d2.generate(prompt, ignore_eos=True)
    assert res_d2.token_ids == d2_ref.token_ids
    assert res_d2.metrics.d1_only_tokens == 0
    assert res_d2.metrics.d2_escalated_tokens == max_new - 1
    assert res_d2.metrics.effective_passes_per_token == 2.0
    assert 1.0 <= res_d2.metrics.effective_passes_per_token <= 2.0
    assert res_d1.token_ids != d2_ref.token_ids or d1_ref.token_ids == d2_ref.token_ids

    # 3) Mixed confident + uncertain steps under default Floodgates thresholds (0.65 / 0.85):
    # Inject a deterministic lm_head forward hook that alternates confident (peaked) and uncertain (flat)
    # logits on d=1 probe steps so both branches are provably exercised in a single run.
    probe_counter = {"d1_calls": 0}

    def _lm_head_hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if eng.active_passes == 1 and out.shape[1] == 1:
            idx = probe_counter["d1_calls"]
            probe_counter["d1_calls"] += 1
            if idx % 2 == 0:
                # Confident: peaked logit at token 7 -> H << 0.65, max_p > 0.99
                peaked = torch.full_like(out, -6.0)
                peaked[..., 7] = 6.0
                return peaked
            # Uncertain: near-uniform logits -> H >> 0.65, max_p << 0.85
            return torch.zeros_like(out)
        return out

    hook_handle = eng.lm_head.register_forward_hook(_lm_head_hook)
    try:
        spec_mixed = LoopSpecEngine(
            eng,
            LoopSpecConfig(
                mode="selective_depth",
                entropy_threshold=0.65,
                confidence_threshold=0.85,
                temperature=0.0,
                max_new_tokens=max_new,
            ),
        )
        res_mixed = spec_mixed.generate(prompt, ignore_eos=True)
    finally:
        hook_handle.remove()

    assert len(res_mixed.token_ids) == max_new
    assert res_mixed.metrics.d1_only_tokens > 0
    assert res_mixed.metrics.d2_escalated_tokens > 0
    assert res_mixed.metrics.d1_only_tokens + res_mixed.metrics.d2_escalated_tokens == max_new - 1
    assert 1.0 < res_mixed.metrics.effective_passes_per_token < 2.0
    # Even-indexed decode steps (output positions 1, 3, 5, ...) committed d=1 token 7 directly
    for step_idx in range(0, max_new - 1, 2):
        assert res_mixed.token_ids[1 + step_idx] == 7


def test_edge_cases_short_generation_string_prompt_and_three_passes() -> None:
    """Test max_new_tokens in {0, 1}, string prompts, and 3-pass (d=1 -> d=3) bit-exact equivalence."""
    model, tok, loop, _ = _build_toy_loop_model(seed=606, num_passes=3, perturb_d2=True)
    eng = OptimizedLoopInferenceEngine(model, tokenizer=tok, loop_controller=loop)

    spec_eng = LoopSpecEngine(
        eng,
        LoopSpecConfig(draft_passes=1, verify_passes=3, gamma=3, mode="exact_loopspec", temperature=0.0),
    )

    # max_new_tokens == 0 and 1
    r0 = spec_eng.generate("hello world", max_new_tokens=0, ignore_eos=True)
    assert r0.token_ids == []
    assert r0.text == ""
    assert r0.metrics.generated_tokens == 0

    r1 = spec_eng.generate("hello world", max_new_tokens=1, ignore_eos=True)
    b1 = eng.generate("hello world", max_new_tokens=1, depth=3, temperature=0.0, ignore_eos=True)
    assert r1.token_ids == b1.token_ids
    assert r1.text == b1.text

    # Full d=1 -> d=3 equivalence on string prompt
    r_full = spec_eng.generate("hello world", max_new_tokens=14, ignore_eos=True)
    b_full = eng.generate("hello world", max_new_tokens=14, depth=3, temperature=0.0, ignore_eos=True)
    assert r_full.token_ids == b_full.token_ids
    assert r_full.text == b_full.text
    assert r_full.metrics.draft_passes == 1
    assert r_full.metrics.verify_passes == 3
    assert r_full["token_ids"] == r_full.token_ids
    assert r_full["generated_tokens"] == 14


def test_loopspec_autodetects_text_model_engram_mount() -> None:
    """LoopSpecEngine.__init__ auto-detects `text_model.engram` mounted by `install_engram()`."""
    model, tok, loop, _ = _build_toy_loop_model(seed=707, num_passes=2, perturb_d2=False)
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
        coda_start=8,
    )
    bank = AnchoredMoEEngramBank(ecfg, loop_spec=loop.spec)
    eng = OptimizedLoopInferenceEngine(model, tokenizer=tok, loop_controller=loop)
    eng.text_model.engram = bank

    spec_eng = LoopSpecEngine(eng)
    assert spec_eng.engram_bank is bank
