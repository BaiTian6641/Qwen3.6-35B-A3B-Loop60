"""Comprehensive CPU & CUDA tests for Wave 3.3 Slice B:
  1. `StaticQuantizedHybridCache` (native + FP8 KV, `_InPlaceTensorList`, SharedKV 1.0x, LSA sync)
  2. `loop.py` CUDA-Graph capture safety hardening (`SharedKVView`, zero `is_zero()` syncs, `prefix_frozen`)
  3. `OptimizedLoopInferenceEngine` & `Generator` config/env resolution (`QLOOP_W3_CUDA_GRAPHS`) & CPU fallback
  4. Real `torch.cuda.CUDAGraph` capture, multi-step replay, multi-prompt zero-recapture reuse, and batched parity
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from qloop.config import load_config
from qloop.debug import setup_run
from qloop.eval.generate import Generator, GenOut
from qloop.eval.testing import ByteTokenizer
from qloop.infer.engine import (
    CUDAGraphDecodeRunner,
    InferenceConfig,
    OptimizedLoopInferenceEngine,
    QuantizedHybridCache,
    StaticQuantizedHybridCache,
    _CapturedGraphSlot,
    _InPlaceTensorList,
    _measure_any_cache_bytes,
    _model_supports_fused_fp8_static_kv,
    _QuantizedCacheLayer,
    _toy_experts_graph_safe_forward,
    _toy_static_decode_context,
    choose_static_cache_bucket,
)
from qloop.model import lsa as lsa_mod
from qloop.model import quant_autograd as qa
from qloop.model.gdn2 import GDN2Config
from qloop.model.loop import LoopController, LoopSpec, SharedKVView, apply_loop
from qloop.model.toy import ToyConfig, ToyForCausalLM, ToyHybridCache, build_toy
from qloop.train.optim import FusedStepOptimizer
from qloop.train.rl import GRPOTrainer

_FP8_DTYPE = getattr(torch, "float8_e4m3fn", torch.int8)


def _build_perturbed_loop_toy(
    seed: int = 11,
    *,
    num_passes: int = 2,
    attn_adapter_rank: int = 4,
    head_dim: int = 8,
    top_k: int = 2,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[ToyForCausalLM, LoopController]:
    torch.manual_seed(seed)
    tcfg = ToyConfig(
        vocab_size=ByteTokenizer.vocab_size,
        hidden_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        partial_rotary_factor=0.5,
        linear_num_heads=2,
        linear_head_dim=8,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=top_k,
        layer_types=[
            "linear_attention",  # L0 prelude
            "full_attention",    # L1 prelude
            "linear_attention",  # L2 core
            "linear_attention",  # L3 core
            "full_attention",    # L4 core (SharedKV)
            "full_attention",    # L5 coda
        ],
    )
    model = ToyForCausalLM(tcfg).to(device=device, dtype=dtype).eval()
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
        attn_adapter_rank=attn_adapter_rank,
    )
    ctl = apply_loop(model, spec)
    gen = torch.Generator(device=ctl.adapters.gates.device).manual_seed(seed + 100)
    with torch.no_grad():
        ctl.adapters.gates.uniform_(0.4, 0.9, generator=gen)
        if ctl.adapters.bridge.step_emb is not None:
            ctl.adapters.bridge.step_emb.normal_(0.0, 0.25, generator=gen)
        if ctl.adapters.bridge.rank > 0:
            ctl.adapters.bridge.up.weight.normal_(0.0, 0.25, generator=gen)
        if ctl.adapters.pass_router is not None:
            ctl.adapters.pass_router.up.normal_(0.0, 0.5, generator=gen)
            ctl.adapters.pass_router.bias.normal_(0.0, 0.25, generator=gen)
            ctl.adapters.pass_router.repel.fill_(1.5)
        if ctl.adapters.pass_attn is not None:
            for pdict in ctl.adapters.pass_attn.layers.values():
                for proj in pdict.values():
                    proj.up.normal_(0.0, 0.15, generator=gen)
    model.eval()
    return model, ctl


# ============================================================================ 1. StaticQuantizedHybridCache unit tests


@dataclass
class _MockRecurrentState:
    page_states: torch.Tensor
    theta_cum: torch.Tensor
    ring: tuple[torch.Tensor, torch.Tensor]
    step_count: int = 0


class _MockHF524Layer:
    def __init__(
        self,
        keys: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
        conv_states: list[torch.Tensor | None] | None = None,
        recurrent_states: list[Any] | None = None,
    ) -> None:
        self.keys = keys
        self.values = values
        self.conv_states = conv_states
        self.recurrent_states = recurrent_states


class _MockHF524DynamicCache:
    def __init__(self, layers: list[_MockHF524Layer], layer_types: list[str]) -> None:
        self.layers = layers
        self.layer_types = layer_types


def test_inplace_tensor_list_preserves_data_ptr_for_tensors_and_dataclasses() -> None:
    slots = _InPlaceTensorList([None, None, None])

    t0 = torch.zeros(2, 6, 3, dtype=torch.float32)
    ptr0 = t0.data_ptr()
    slots.set_raw(0, t0)

    new_t0 = torch.randn(2, 6, 3, dtype=torch.float32)
    assert new_t0.data_ptr() != ptr0
    slots[0] = new_t0
    assert slots[0] is t0
    assert slots[0].data_ptr() == ptr0
    assert torch.equal(slots[0], new_t0)

    # Overlapping self-view assignment stays safe & preserves address
    slots[0] = slots[0]
    assert slots[0].data_ptr() == ptr0
    assert torch.equal(slots[0], new_t0)

    # Custom dataclass state (e.g. GDN2State / HSSDState) preserves every tensor field's data_ptr
    s_init = _MockRecurrentState(
        page_states=torch.zeros(2, 4, 4),
        theta_cum=torch.zeros(2, 4, dtype=torch.float64),
        ring=(torch.zeros(2, 4), torch.zeros(2, 4)),
        step_count=3,
    )
    ptrs = (
        s_init.page_states.data_ptr(),
        s_init.theta_cum.data_ptr(),
        s_init.ring[0].data_ptr(),
        s_init.ring[1].data_ptr(),
    )
    slots.set_raw(1, s_init)

    s_upd = _MockRecurrentState(
        page_states=torch.randn(2, 4, 4),
        theta_cum=torch.randn(2, 4, dtype=torch.float64),
        ring=(torch.randn(2, 4), torch.randn(2, 4)),
        step_count=4,
    )
    slots[1] = s_upd
    assert slots[1] is s_init
    assert (
        slots[1].page_states.data_ptr(),
        slots[1].theta_cum.data_ptr(),
        slots[1].ring[0].data_ptr(),
        slots[1].ring[1].data_ptr(),
    ) == ptrs
    assert torch.equal(slots[1].page_states, s_upd.page_states)
    assert torch.equal(slots[1].theta_cum, s_upd.theta_cum)
    assert torch.equal(slots[1].ring[0], s_upd.ring[0])
    assert torch.equal(slots[1].ring[1], s_upd.ring[1])
    assert slots[1].step_count == 4


@pytest.mark.parametrize("mode,dtype", [("native", torch.float32), ("bf16", torch.bfloat16), ("fp8", torch.float32)])
def test_static_cache_inplace_write_shared_kv_and_hf524_contract(mode: str, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    ltypes = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    scache = StaticQuantizedHybridCache(
        num_layers=4,
        layer_types=ltypes,
        max_cache_len=32,
        batch_size=2,
        mode=mode,
        device="cpu",
        unpadded_decode=True,
        fused_fp8_return=(mode == "fp8"),
    )

    # HF 5.24 static cache contract
    assert scache.is_static_hybrid_cache is True
    assert scache.unpadded_decode is True
    assert scache.is_compileable is True
    assert scache.get_max_cache_shape() == 32
    assert scache.get_mask_sizes(torch.tensor([5])) == (32, 0)
    assert scache.get_seq_length() == 0
    assert all(lyr.supports_early_init is False for lyr in scache.layers)
    assert all(lyr.is_compileable is True for lyr in scache.layers)

    # Prefill write (t_new > 1) on layer 1
    k_pre = torch.randn(2, 2, 5, 8, dtype=dtype)
    v_pre = torch.randn(2, 2, 5, 8, dtype=dtype)
    k_out, v_out = scache.update(k_pre, v_pre, layer_idx=1)
    assert k_out.shape == (2, 2, 32, 8)
    assert v_out.shape == (2, 2, 32, 8)
    if mode == "fp8":
        assert k_out.dtype == _FP8_DTYPE
        assert v_out.dtype == _FP8_DTYPE
    else:
        assert k_out.dtype == dtype

    scache.cache_position.fill_(5)
    scache.valid_len.fill_(6)
    scache._seq_len_py = 5

    kb0, vb0, ks0, vs0, vlen0 = scache.get_static_kv_buffers(1)
    k_ptr, v_ptr = kb0.data_ptr(), vb0.data_ptr()
    if mode == "fp8":
        assert ks0 is not None and vs0 is not None
    else:
        assert ks0 is None and vs0 is None
    assert vlen0 is scache.valid_len
    assert int(vlen0.item()) == 6

    # Sequential T=1 writes via SharedKVView Pass 1 (record) + Pass 2 (zero-write read, both stashed & unstashed)
    k_step = torch.randn(2, 2, 1, 8, dtype=dtype)
    v_step = torch.randn(2, 2, 1, 8, dtype=dtype)
    stash: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    view_p1 = SharedKVView(scache, stash=stash, record=True)
    view_p2_stashed = SharedKVView(scache, stash=stash, record=False)
    view_p2_unstashed = SharedKVView(scache, stash=None, record=False)

    k1, v1 = view_p1.update(k_step, v_step, 1, {"cache_position": scache.cache_position})
    assert kb0.data_ptr() == k_ptr and vb0.data_ptr() == v_ptr

    # Pass 2 with bogus K/V MUST NOT overwrite position 5 or mutate buffers
    k_poison = torch.full_like(k_step, 999.0)
    v_poison = torch.full_like(v_step, -999.0)
    k2s, v2s = view_p2_stashed.update(k_poison, v_poison, 1, {"cache_position": scache.cache_position})
    assert k2s is k1 and v2s is v1

    k2u, v2u = view_p2_unstashed.update(k_poison, v_poison, 1, {"cache_position": scache.cache_position})
    assert k2u.shape == (2, 2, 32, 8)
    assert k2u is k1 and v2u is v1
    assert torch.equal(k2u.view(torch.uint8), k1.view(torch.uint8)) if mode == "fp8" else torch.equal(k2u, k1)
    assert torch.equal(v2u.view(torch.uint8), v1.view(torch.uint8)) if mode == "fp8" else torch.equal(v2u, v1)

    # Verify stored token at slot 5 matches k_step (never poisoned!)
    k_g, v_g = scache.gather_kv(1, torch.tensor([5]), dtype=torch.float32)
    if mode == "fp8":
        assert torch.allclose(k_g, k_step.float(), atol=0.25, rtol=0.15)
        assert torch.allclose(v_g, v_step.float(), atol=0.25, rtol=0.15)
    else:
        assert torch.allclose(k_g, k_step.float(), atol=1e-2)
        assert torch.allclose(v_g, v_step.float(), atol=1e-2)

    # Verify fused_fp8_return=False dequantizes static buffer cleanly
    if mode == "fp8":
        scache.fused_fp8_return = False
        k_dq, v_dq = scache.update(k_step[..., :0, :], v_step[..., :0, :], 1)
        assert k_dq.dtype == dtype and v_dq.dtype == dtype
        assert k_dq.shape == (2, 2, 32, 8)
        assert torch.allclose(k_dq[:, :, 5:6, :].float(), k_g, atol=1e-5)

    # Advance step updates GPU counters + python mirror
    scache.advance_step(1)
    assert int(scache.cache_position.item()) == 6
    assert int(scache.valid_len.item()) == 7
    assert scache.get_seq_length() == 6

    # Layer 3 stayed unallocated (1.0x SharedKV: pass-2 full-attn slot never allocated)
    assert scache.key_cache[3] is None and scache.k_fp8[3] is None


def test_static_cache_load_from_dynamic_and_fp8_direct_slot_copy_and_bytes() -> None:
    torch.manual_seed(5)
    ltypes = ["linear_attention", "full_attention"]
    seq_len = 9

    # Source 1: QuantizedHybridCache(mode="fp8") -> direct FP8 slot copy (zero dequant/requant!)
    qcache = QuantizedHybridCache(num_layers=2, layer_types=ltypes, mode="fp8")
    k0 = torch.randn(1, 2, seq_len, 16, dtype=torch.bfloat16)
    v0 = torch.randn(1, 2, seq_len, 16, dtype=torch.bfloat16)
    qcache.update(k0, v0, 1)
    qcache.conv_states[0] = torch.randn(1, 12, 3, dtype=torch.bfloat16)
    qcache.recurrent_states[0] = torch.randn(1, 2, 8, 8, dtype=torch.float32)

    sc_fp8 = StaticQuantizedHybridCache.from_template_cache(qcache, max_cache_len=64, mode="fp8")
    conv_ptr = sc_fp8.conv_states[0].data_ptr()
    rec_ptr = sc_fp8.recurrent_states[0].data_ptr()
    k_ptr = sc_fp8.k_fp8[1].data_ptr()

    sc_fp8.load_from_cache(qcache, seq_len=seq_len)
    assert sc_fp8.conv_states[0].data_ptr() == conv_ptr
    assert sc_fp8.recurrent_states[0].data_ptr() == rec_ptr
    assert sc_fp8.k_fp8[1].data_ptr() == k_ptr
    assert int(sc_fp8.cache_position.item()) == seq_len
    assert int(sc_fp8.valid_len.item()) == seq_len + 1
    assert sc_fp8.get_seq_length() == seq_len

    # Exact bit-identity against source _FP8Slot!
    assert torch.equal(
        sc_fp8.k_fp8[1][:, :, :seq_len, :].contiguous().view(torch.uint8),
        qcache._k_slots[1].q_data.contiguous().view(torch.uint8),
    )
    assert torch.equal(
        sc_fp8.v_fp8[1][:, :, :seq_len, :].contiguous().view(torch.uint8),
        qcache._v_slots[1].q_data.contiguous().view(torch.uint8),
    )
    assert torch.equal(sc_fp8.k_scale[1][:, :, :seq_len, :], qcache._k_slots[1].scale.float())
    assert torch.equal(sc_fp8.v_scale[1][:, :, :seq_len, :], qcache._v_slots[1].scale.float())
    assert torch.equal(sc_fp8.conv_states[0], qcache.conv_states[0])
    assert torch.equal(sc_fp8.recurrent_states[0], qcache.recurrent_states[0])

    # Source 2: HF 5.24 DynamicCache (layers[i].keys/values/conv_states/recurrent_states)
    hf_cache = _MockHF524DynamicCache(
        layers=[
            _MockHF524Layer(
                conv_states=[torch.randn(1, 12, 3, dtype=torch.bfloat16)],
                recurrent_states=[torch.randn(1, 2, 8, 8, dtype=torch.float32)],
            ),
            _MockHF524Layer(keys=k0, values=v0),
        ],
        layer_types=ltypes,
    )
    sc_bf16 = StaticQuantizedHybridCache.from_template_cache(hf_cache, max_cache_len=64, mode="bf16")
    sc_bf16.load_from_cache(hf_cache, seq_len=seq_len)
    assert torch.equal(sc_bf16.key_cache[1][:, :, :seq_len, :], k0)
    assert torch.equal(sc_bf16.value_cache[1][:, :, :seq_len, :], v0)
    assert torch.equal(sc_bf16.conv_states[0], hf_cache.layers[0].conv_states[0])
    assert torch.equal(sc_bf16.recurrent_states[0], hf_cache.layers[0].recurrent_states[0])

    # Byte measurement: FP8 static KV uses ~50% + small fp32 scales vs BF16 static KV
    kv_fp8, rec_fp8 = _measure_any_cache_bytes(sc_fp8)
    kv_bf16, rec_bf16 = _measure_any_cache_bytes(sc_bf16)
    assert kv_fp8 > 0 and kv_bf16 > 0
    assert rec_fp8 == rec_bf16 and rec_fp8 > 0
    assert kv_fp8 < kv_bf16 * 0.70


def test_static_cache_update_conv_state_parity_and_inplace_ptr() -> None:
    torch.manual_seed(9)
    ltypes = ["linear_attention"]
    dyn = QuantizedHybridCache(num_layers=1, layer_types=ltypes, mode="native")
    sta = StaticQuantizedHybridCache(num_layers=1, layer_types=ltypes, max_cache_len=16, batch_size=2, mode="native")

    init_conv = torch.randn(2, 10, 4)
    dyn.conv_states[0] = init_conv.clone()
    sta.conv_states.set_raw(0, init_conv.clone())
    orig_ptr = sta.conv_states[0].data_ptr()

    for _ in range(6):
        step_x = torch.randn(2, 10, 1)
        out_dyn = dyn.update_conv_state(step_x, 0, conv_kernel_size=4)
        out_sta = sta.update_conv_state(step_x, 0, conv_kernel_size=4)
        assert torch.equal(out_sta, out_dyn)
        assert torch.equal(sta.conv_states[0], dyn.conv_states[0])
        assert sta.conv_states[0].data_ptr() == orig_ptr

    # Also verify HF 5.24 layer proxy write-through preserves address
    new_rec = torch.randn(2, 4, 4)
    sta.recurrent_states.set_raw(0, torch.zeros_like(new_rec))
    rec_ptr = sta.recurrent_states[0].data_ptr()
    sta.layers[0].recurrent_states[0] = new_rec
    assert sta.recurrent_states[0].data_ptr() == rec_ptr
    assert torch.equal(sta.recurrent_states[0], new_rec)


def test_static_cache_lsa_block_boundary_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    sync_calls: list[tuple[int, int]] = []
    sync_dequant_dtypes: list[torch.dtype | None] = []
    reset_calls: list[int] = []

    class _FakeStaticLSABucketBuffer:
        def __init__(self, indexer: Any, batch_size: int, max_cache_len: int, device: Any = None) -> None:
            self.indexer = indexer
            self.batch_size = batch_size
            self.max_cache_len = max_cache_len
            self.device = device

        def reset(self) -> None:
            reset_calls.append(self.indexer.layer_id)

        def sync_from_static_kv(
            self,
            indexer: Any,
            k_buf: torch.Tensor,
            k_scale: Any,
            seq_len_py: int,
            *,
            dequant_dtype: torch.dtype | None = None,
        ) -> None:
            sync_calls.append((indexer.layer_id, int(seq_len_py)))
            sync_dequant_dtypes.append(dequant_dtype)

    monkeypatch.setattr(lsa_mod, "StaticLSABucketBuffer", _FakeStaticLSABucketBuffer, raising=False)

    model, _ctl = _build_perturbed_loop_toy(seed=3, num_passes=2, attn_adapter_rank=0)
    # Attach a fake sparse indexer on physical full-attn layer 4 (core, shared across passes 1 & 2)
    fake_cfg = type("Cfg", (), {"mode": "sparse", "per_head_select": False, "block_size": 4})()
    fake_ix = type("Ix", (), {"cfg": fake_cfg, "layer_id": 4})()
    model.model.layers[4].inner.self_attn.lsa_indexer = fake_ix

    # Prefill with ToyHybridCache
    ids = torch.randint(1, 50, (1, 6))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    sc = StaticQuantizedHybridCache.from_template_cache(
        out.past_key_values, max_cache_len=32, mode="native", model=model
    )
    assert sc.get_static_lsa_slot(4) is not None
    assert sc.get_static_lsa_slot(7) is None  # Pass 2 shares Pass 1's slot 4 (1.0x!)

    sc.load_from_cache(out.past_key_values, seq_len=6, model=model)
    assert reset_calls == [4]
    assert sync_calls == [(4, 6)]
    assert sync_dequant_dtypes == [sc._k_dtypes[4]]

    # Advance 6 -> 7 (not boundary), 7 -> 8 (boundary % 4 == 0!), 8 -> 9 (not boundary)
    sc.advance_step(1)
    sc.sync_lsa_if_block_boundary(model)
    assert sync_calls == [(4, 6)]
    sc.advance_step(1)
    sc.sync_lsa_if_block_boundary(model)
    assert sync_calls == [(4, 6), (4, 8)]
    assert sync_dequant_dtypes == [sc._k_dtypes[4], sc._k_dtypes[4]]
    sc.advance_step(1)
    sc.sync_lsa_if_block_boundary(model)
    assert sync_calls == [(4, 6), (4, 8)]


def test_choose_static_cache_bucket() -> None:
    assert choose_static_cache_bucket(1) == 1024
    assert choose_static_cache_bucket(19) == 1024
    assert choose_static_cache_bucket(1024) == 1024
    assert choose_static_cache_bucket(1025) == 2048
    assert choose_static_cache_bucket(3000) == 4096
    assert choose_static_cache_bucket(50, configured_max_len=256) == 256
    assert choose_static_cache_bucket(300, configured_max_len=256) == 1024


# ============================================================================ 2. loop.py safety & static-cache parity


@pytest.mark.parametrize("depth", [1, 2])
def test_loop_shared_kv_static_vs_dynamic_cache_exact_parity_and_zero_sync(
    depth: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, ctl = _build_perturbed_loop_toy(seed=17, num_passes=2, attn_adapter_rank=4)
    ctl.set_active_passes(depth)

    # Hard assertion: `is_zero()` MUST NEVER be called during forward (prevents GPU->CPU sync!)
    def _forbid_is_zero(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError("is_zero() must NEVER be called during forward!")

    if ctl.adapters.pass_router is not None:
        monkeypatch.setattr(ctl.adapters.pass_router, "is_zero", _forbid_is_zero)
    if ctl.adapters.pass_attn is not None:
        monkeypatch.setattr(ctl.adapters.pass_attn, "is_zero", _forbid_is_zero)

    # Hard assertion: `_compute_prefix_frozen` parameter scan MUST be skipped under `no_grad`
    def _forbid_param_scan(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError("_compute_prefix_frozen should not scan parameters under no_grad!")

    monkeypatch.setattr(ctl, "_compute_prefix_frozen", _forbid_param_scan)

    prompt = torch.randint(4, 90, (1, 11))
    n_virt = model.config.num_hidden_layers
    ltypes = list(model.config.layer_types)
    dyn_cache = QuantizedHybridCache(num_layers=n_virt, layer_types=ltypes, mode="native")

    with torch.no_grad():
        pre_out = model(input_ids=prompt, past_key_values=dyn_cache, use_cache=True)
    assert ctl.ctx.prefix_frozen is True

    static_cache = StaticQuantizedHybridCache.from_template_cache(
        dyn_cache, max_cache_len=64, mode="native", fused_fp8_return=False
    )
    static_cache.load_from_cache(dyn_cache, seq_len=int(prompt.shape[1]))

    # Record fixed addresses of all pre-allocated buffers before decode
    conv_ptrs = {i: t.data_ptr() for i, t in enumerate(static_cache.conv_states) if isinstance(t, torch.Tensor)}
    rec_ptrs = {i: t.data_ptr() for i, t in enumerate(static_cache.recurrent_states) if isinstance(t, torch.Tensor)}
    kv_ptrs = {i: t.data_ptr() for i, t in enumerate(static_cache.key_cache) if isinstance(t, torch.Tensor)}

    next_tok = pre_out.logits[:, -1:].argmax(dim=-1)
    with torch.no_grad():
        for step in range(6):
            pos = int(prompt.shape[1]) + step
            out_dyn = model(input_ids=next_tok, past_key_values=dyn_cache, use_cache=True)

            static_pos = torch.full((1, 1), pos, dtype=torch.int64)
            with _toy_static_decode_context(model.model, static_cache, static_pos, patch_experts=True):
                out_sta = model(input_ids=next_tok, past_key_values=static_cache, use_cache=True)
            static_cache.advance_step(1)

            max_diff = (out_sta.logits - out_dyn.logits).abs().max().item()
            assert max_diff < 1e-4, f"depth={depth} step={step}: static vs dynamic max_diff={max_diff}"
            assert int(out_sta.logits[:, -1].argmax(-1).item()) == int(out_dyn.logits[:, -1].argmax(-1).item())

            # Every pre-allocated tensor address MUST remain unchanged!
            for i, ptr in conv_ptrs.items():
                assert static_cache.conv_states[i].data_ptr() == ptr
            for i, ptr in rec_ptrs.items():
                assert static_cache.recurrent_states[i].data_ptr() == ptr
            for i, ptr in kv_ptrs.items():
                assert static_cache.key_cache[i].data_ptr() == ptr

            next_tok = out_dyn.logits[:, -1:].argmax(dim=-1)


def test_toy_experts_graph_safe_forward_exact_parity() -> None:
    torch.manual_seed(4)
    model = build_toy(seed=4)
    exp = model.model.layers[0].mlp.experts
    x = torch.randn(5, model.config.hidden_size)
    top_idx = torch.tensor([[0, 3], [2, 2], [7, 1], [4, 0], [5, 6]], dtype=torch.long)
    top_w = torch.softmax(torch.randn(5, 2), dim=-1)
    ref = exp(x, top_idx, top_w)
    got = _toy_experts_graph_safe_forward(exp, x, top_idx, top_w)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


# ============================================================================ 3. Config/env resolution & CPU fallback


def test_engine_and_generator_cuda_graph_config_env_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    model, ctl = _build_perturbed_loop_toy(seed=23, num_passes=2)
    tok = ByteTokenizer()

    # Env unset -> False
    monkeypatch.delenv("QLOOP_W3_CUDA_GRAPHS", raising=False)
    assert InferenceConfig().use_cuda_graphs is False
    assert Generator(model, tok, "cpu", ctl).use_cuda_graphs is False

    # Env enabled -> True (and explicit False overrides env!)
    for val in ("1", "true", "YES", "on"):
        monkeypatch.setenv("QLOOP_W3_CUDA_GRAPHS", val)
        assert InferenceConfig().use_cuda_graphs is True
        assert InferenceConfig(use_cuda_graphs=False).use_cuda_graphs is False
        assert Generator(model, tok, "cpu", ctl).use_cuda_graphs is True
        assert Generator(model, tok, "cpu", ctl, use_cuda_graphs=False).use_cuda_graphs is False

    # Env disabled -> explicit True overrides env
    monkeypatch.setenv("QLOOP_W3_CUDA_GRAPHS", "0")
    assert InferenceConfig(use_cuda_graphs=True).use_cuda_graphs is True
    assert Generator(model, tok, "cpu", ctl, use_cuda_graphs=True, static_cache_max_len=256).use_cuda_graphs is True

    # Graceful CPU fallback: never crashes when use_cuda_graphs=True on CPU, exact parity vs eager!
    prompt = [5, 12, 33, 41, 7, 19, 28]
    eng_eager = OptimizedLoopInferenceEngine(
        model, tok, cfg=InferenceConfig(use_cuda_graphs=False, temperature=0.0), loop_controller=ctl
    )
    eng_cg = OptimizedLoopInferenceEngine(
        model,
        tok,
        cfg=InferenceConfig(use_cuda_graphs=True, static_cache_max_len=128, temperature=0.0),
        loop_controller=ctl,
    )
    res_eager = eng_eager.generate(prompt, max_new_tokens=6, depth=2, ignore_eos=True)
    res_cg = eng_cg.generate(prompt, max_new_tokens=6, depth=2, ignore_eos=True)
    assert res_cg.metrics.cuda_graph_decode is False
    assert res_cg.metrics.static_cache_max_len == 0
    assert res_cg.token_ids == res_eager.token_ids
    assert torch.allclose(res_cg.logits_last, res_eager.logits_last, atol=1e-5)

    # Generator CPU fallback exact parity
    gen_eager = Generator(model, tok, "cpu", ctl, use_cuda_graphs=False)
    gen_cg = Generator(model, tok, "cpu", ctl, use_cuda_graphs=True, static_cache_max_len=128)
    out_eager = gen_eager.generate(["hello world"], max_new_tokens=6, depth=2, return_logprobs=True)[0][0]
    out_cg = gen_cg.generate(["hello world"], max_new_tokens=6, depth=2, return_logprobs=True)[0][0]
    assert gen_cg._last_cuda_graph_used is False
    assert out_cg.token_ids == out_eager.token_ids
    assert out_cg.logprobs == pytest.approx(out_eager.logprobs, abs=1e-5)


def test_cudagraph_runner_lru_and_failure_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_toy(seed=1)
    runner = CUDAGraphDecodeRunner(model.model, model.lm_head, max_graphs=2)
    cache = ToyHybridCache(model.config)
    cache.key_cache[3] = torch.zeros(1, 2, 4, 8)
    cache.value_cache[3] = torch.zeros(1, 2, 4, 8)

    # Without CUDA, prepare_prefill cleanly returns None
    if not torch.cuda.is_available():
        assert runner.prepare_prefill(cache, 4, depth=1, batch_size=1, max_cache_len=64, kv_mode="native") is None

    # Simulate failure caching & clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    attempts = 0

    def _fail_capture(key: tuple[int, int, int, str], *_a: Any, **_kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        runner._failed_keys.add(key)
        return None

    monkeypatch.setattr(runner, "_capture_slot", _fail_capture)
    assert runner.prepare_prefill(cache, 4, depth=1, batch_size=1, max_cache_len=64, kv_mode="native") is None
    assert runner.prepare_prefill(cache, 4, depth=1, batch_size=1, max_cache_len=64, kv_mode="native") is None
    assert attempts == 1, "failed capture key must be cached for instantaneous eager fallback"

    runner.clear()
    assert runner.prepare_prefill(cache, 4, depth=1, batch_size=1, max_cache_len=64, kv_mode="native") is None
    assert attempts == 2


# ============================================================================ 3b. Verifier regression tests (items 1-6)


def test_tf524_dict_backed_linear_attention_layer_extraction_and_dtype_preserve() -> None:
    """Blocker 1 + Hardening 7: unwrap TF 5.24.1 `{0: tensor}` & `{0: None}` dicts and preserve existing dtype/ptr."""
    torch.manual_seed(101)
    conv0 = torch.randn(1, 12, 4, dtype=torch.bfloat16)
    rec0 = torch.randn(1, 2, 8, 8, dtype=torch.float32)
    k1 = torch.randn(1, 2, 6, 8, dtype=torch.bfloat16)
    v1 = torch.randn(1, 2, 6, 8, dtype=torch.bfloat16)

    # Layer 0: active linear_attention with dict {0: tensor}; Layer 1: full_attention;
    # Layer 2: inactive Pass-2 linear_attention at d=1 with dict {0: None}
    tf524_cache = _MockHF524DynamicCache(
        layers=[
            _MockHF524Layer(conv_states={0: conv0}, recurrent_states={0: rec0}),  # type: ignore[arg-type]
            _MockHF524Layer(keys=k1, values=v1),
            _MockHF524Layer(conv_states={0: None}, recurrent_states={0: None}),  # type: ignore[arg-type]
        ],
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )

    sc = StaticQuantizedHybridCache.from_template_cache(tf524_cache, max_cache_len=32, mode="native")
    assert isinstance(sc.conv_states[0], torch.Tensor)
    assert isinstance(sc.recurrent_states[0], torch.Tensor)
    assert sc.conv_states[2] is None
    assert sc.recurrent_states[2] is None
    assert bool(sc.has_previous_state(0)) is True
    assert bool(sc.has_previous_state(2)) is False

    conv_ptr = sc.conv_states[0].data_ptr()
    rec_ptr = sc.recurrent_states[0].data_ptr()

    sc.load_from_cache(tf524_cache, seq_len=6)
    assert sc.conv_states[0].data_ptr() == conv_ptr
    assert sc.recurrent_states[0].data_ptr() == rec_ptr
    assert torch.equal(sc.conv_states[0], conv0)
    assert torch.equal(sc.recurrent_states[0], rec0)
    assert torch.equal(sc.key_cache[1][:, :, :6, :], k1)
    assert sc.conv_states[2] is None and sc.recurrent_states[2] is None

    # Hardening 7: source tensor in different dtype (fp32 -> bf16 existing slot) preserves existing dtype & data_ptr!
    conv0_fp32 = torch.randn(1, 12, 4, dtype=torch.float32)
    rec0_bf16 = torch.randn(1, 2, 8, 8, dtype=torch.bfloat16)
    tf524_cache_mixed = _MockHF524DynamicCache(
        layers=[
            _MockHF524Layer(conv_states={0: conv0_fp32}, recurrent_states={0: rec0_bf16}),  # type: ignore[arg-type]
            _MockHF524Layer(keys=k1, values=v1),
            _MockHF524Layer(conv_states={0: None}, recurrent_states={0: None}),  # type: ignore[arg-type]
        ],
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    sc.load_from_cache(tf524_cache_mixed, seq_len=6)
    assert sc.conv_states[0].data_ptr() == conv_ptr
    assert sc.conv_states[0].dtype == torch.bfloat16
    assert torch.equal(sc.conv_states[0], conv0_fp32.to(torch.bfloat16))
    assert sc.recurrent_states[0].data_ptr() == rec_ptr
    assert sc.recurrent_states[0].dtype == torch.float32
    assert torch.equal(sc.recurrent_states[0], rec0_bf16.to(torch.float32))


def test_generator_cuda_graph_runner_unwraps_text_model_and_blocks_mounted_engram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 2: Generator resolves (tm, head), forwards cache_position/position_ids, & guards mounted Engram."""
    recorded_tm_calls: list[dict[str, Any]] = []

    class _MockTF524TextModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"vocab_size": 16, "hidden_size": 8})()
            self.embed_tokens = torch.nn.Embedding(16, 8)
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            cache: Any = None,
            use_cache: bool = False,
            cache_position: torch.Tensor | None = None,
        ) -> Any:
            recorded_tm_calls.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    "cache": cache,
                    "use_cache": use_cache,
                    "cache_position": cache_position,
                }
            )
            h = self.embed_tokens(input_ids)
            return type("Out", (), {"last_hidden_state": h, "cache": cache})()

    class _MockMultimodalOuter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = _MockTF524TextModel()
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            raise AssertionError("Generator CUDA Graph runner must bypass multimodal outer forward!")

    outer = _MockMultimodalOuter().eval()
    gen = Generator(outer, ByteTokenizer(), "cpu", use_cuda_graphs=True)
    runner = gen._get_cuda_graph_runner()
    assert runner.text_model is outer.model.language_model
    assert runner.lm_head is outer.lm_head
    assert runner.step_fn is not None

    sc = StaticQuantizedHybridCache(num_layers=1, layer_types=["full_attention"], max_cache_len=32)
    ids = torch.tensor([[3], [5]], dtype=torch.long)
    pos_ids = torch.tensor([[11], [11]], dtype=torch.long)
    cpos = torch.tensor([11], dtype=torch.long)
    logits = runner.step_fn(ids, pos_ids, cpos, sc)
    assert logits.shape == (2, 16)
    assert len(recorded_tm_calls) == 1
    call = recorded_tm_calls[0]
    assert call["cache"] is sc
    assert call["attention_mask"] is None
    assert call["position_ids"] is pos_ids
    assert call["cache_position"] is cpos
    assert call["use_cache"] is True

    # Mounted Engram guard in Generator._decode_from_prefill: must NOT attempt prepare_prefill!
    from qloop.eval.generate import _has_mounted_engram

    class _FakeEngramBank:
        def export_ngram_cues(self) -> None:
            pass

    toy = build_toy(seed=7, vocab_size=ByteTokenizer.vocab_size)
    assert _has_mounted_engram(toy) is False
    toy.model.engram = _FakeEngramBank()  # type: ignore[attr-defined]
    assert _has_mounted_engram(toy) is True
    gen_eng = Generator(toy, ByteTokenizer(), "cpu", use_cuda_graphs=True)
    monkeypatch.setattr(
        gen_eng,
        "_get_cuda_graph_runner",
        lambda: (_ for _ in ()).throw(AssertionError("mounted Engram must disable CUDA Graph runner")),
    )
    out_eng = gen_eng.generate(["abc"], max_new_tokens=4)[0][0]
    assert len(out_eng.token_ids) == 4
    assert gen_eng._last_cuda_graph_used is False

    # Wrapper forwarding `**kwargs` (like Qwen36LoopHSSDForCausalLM / single-class mock) still forwards cache_position
    seen_varkw: list[dict[str, Any]] = []

    class _MockVarKwSingleModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            seen_varkw.append(dict(kwargs))
            b, t = input_ids.shape
            return type("O", (), {"logits": torch.zeros(b, t, 16), "past_key_values": kwargs.get("past_key_values")})()

    gen_vk = Generator(_MockVarKwSingleModel(), ByteTokenizer(), "cpu", use_cuda_graphs=True)
    r_vk = gen_vk._get_cuda_graph_runner()
    assert r_vk.step_fn is not None
    _ = r_vk.step_fn(ids, pos_ids, cpos, sc)
    assert len(seen_varkw) == 1
    assert seen_varkw[0]["cache_position"] is cpos
    assert seen_varkw[0]["position_ids"] is pos_ids
    assert seen_varkw[0]["attention_mask"] is None


def test_model_supports_fused_fp8_static_kv_strict_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker 3: require `_attn_implementation == 'lsa'` AND fast-path-compatible indexer modes."""
    monkeypatch.setattr(lsa_mod, "static_kv_decode_attention", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(lsa_mod, "StaticLSABucketBuffer", object, raising=False)

    model = build_toy(seed=2)
    attn_mod = model.model.layers[3].self_attn

    def _make_ix(mode: str, *, per_head: bool = False, window: int = 512) -> Any:
        cfg = type(
            "Cfg",
            (),
            {"mode": mode, "per_head_select": per_head, "window": window, "resolved_window": lambda self: self.window},
        )()
        return type("Ix", (), {"cfg": cfg})()

    # Stray lsa_indexer with `_attn_implementation != "lsa"` MUST return False!
    model.model.config._attn_implementation = "eager"
    attn_mod.lsa_indexer = _make_ix("dense")
    assert _model_supports_fused_fp8_static_kv(model, max_cache_len=1024) is False

    # Active `_attn_implementation == "lsa"` checks all indexer modes strictly
    model.model.config._attn_implementation = "lsa"
    for ok_mode in ("off", "dense", "distill"):
        attn_mod.lsa_indexer = _make_ix(ok_mode)
        assert _model_supports_fused_fp8_static_kv(model, max_cache_len=1024) is True

    # `hybrid` falls through -> MUST be False
    attn_mod.lsa_indexer = _make_ix("hybrid")
    assert _model_supports_fused_fp8_static_kv(model, max_cache_len=1024) is False

    # `sparse` with `per_head_select=False` and `StaticLSABucketBuffer` present -> True
    attn_mod.lsa_indexer = _make_ix("sparse", per_head=False, window=512)
    assert _model_supports_fused_fp8_static_kv(model, max_cache_len=1024) is True

    # `sparse` with `per_head_select=True`: False when max_cache_len > window, True when <= window
    attn_mod.lsa_indexer = _make_ix("sparse", per_head=True, window=512)
    assert _model_supports_fused_fp8_static_kv(model, max_cache_len=1024) is False
    assert _model_supports_fused_fp8_static_kv(model, max_cache_len=512) is True


def test_static_cache_update_respects_tf524_nested_kwargs_cache_position() -> None:
    """Hardening 4: `StaticQuantizedHybridCache.update(..., kwargs={'cache_position': ...})`."""
    torch.manual_seed(13)
    sc = StaticQuantizedHybridCache(
        num_layers=2, layer_types=["linear_attention", "full_attention"], max_cache_len=16, mode="native"
    )
    k1 = torch.randn(1, 2, 1, 8)
    v1 = torch.randn(1, 2, 1, 8)
    sc.update(k1, v1, 1, kwargs={"cache_position": torch.tensor([7])})
    assert torch.equal(sc.key_cache[1][:, :, 7:8, :], k1)
    assert torch.equal(sc.value_cache[1][:, :, 7:8, :], v1)
    assert torch.equal(sc.key_cache[1][:, :, 0:1, :], torch.zeros_like(k1))

    k3 = torch.randn(1, 2, 3, 8)
    v3 = torch.randn(1, 2, 3, 8)
    sc.update(k3, v3, 1, kwargs={"cache_position": torch.tensor([2, 3, 4])})
    assert torch.equal(sc.key_cache[1][:, :, 2:5, :], k3)
    assert torch.equal(sc.value_cache[1][:, :, 2:5, :], v3)


def test_cudagraph_runner_replay_step_zero_sync_oob_guard() -> None:
    """Hardening 5: `replay_step()` rejects `seq_len >= max_cache_len` BEFORE calling `graph.replay()`."""
    replays = 0

    class _DummyGraph:
        def replay(self) -> None:
            nonlocal replays
            replays += 1

    model = build_toy(seed=1)
    runner = CUDAGraphDecodeRunner(model.model, model.lm_head)
    sc = StaticQuantizedHybridCache(num_layers=1, layer_types=["full_attention"], max_cache_len=8, mode="native")
    sc.cache_position.fill_(7)
    sc.valid_len.fill_(8)
    sc._seq_len_py = 7
    slot = _CapturedGraphSlot(
        key=(1, 1, 8, "native"),
        graph=_DummyGraph(),
        static_cache=sc,
        static_input_ids=torch.zeros((1, 1), dtype=torch.int64),
        static_position_ids=torch.zeros((1, 1), dtype=torch.int64),
        static_logits=torch.zeros((1, 1, 16)),
        max_cache_len=8,
    )

    # Slot 7 (< 8) succeeds and advances `_seq_len_py` to 8
    _ = runner.replay_step(slot, torch.tensor([[1]]), position=7)
    assert replays == 1
    assert sc._seq_len_py == 8

    # Slot 8 (== max_cache_len) MUST raise BEFORE calling `graph.replay()`
    with pytest.raises(AssertionError, match="capacity exceeded"):
        runner.replay_step(slot, torch.tensor([[2]]), position=8)
    assert replays == 1


def test_engine_benchmark_respects_cfg_collect_expert_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hardening 6: `benchmark()` passes `self.cfg.collect_expert_stats` so CUDA Graphs stay active."""
    model, ctl = _build_perturbed_loop_toy(seed=19, num_passes=2)
    tok = ByteTokenizer()
    eng = OptimizedLoopInferenceEngine(
        model,
        tok,
        cfg=InferenceConfig(use_cuda_graphs=True, collect_expert_stats=False),
        loop_controller=ctl,
    )
    seen_collect: list[Any] = []
    orig_gen = eng.generate

    def _spy_gen(*args: Any, **kwargs: Any) -> Any:
        if "collect_expert_stats" in kwargs:
            seen_collect.append(kwargs["collect_expert_stats"])
        return orig_gen(*args, **kwargs)

    monkeypatch.setattr(eng, "generate", _spy_gen)
    res = eng.benchmark(prompt_len=12, gen_len=4, depths=(1, 2))
    assert seen_collect == [False, False]
    assert res[1]["unique_experts_per_tok"] > 0.0
    assert res[2]["unique_experts_per_tok"] > 0.0


def test_static_cache_and_layer_shadow_tf524_readonly_properties() -> None:
    """TF 5.24.1 regression: read-only `Cache.batch_size`/`max_cache_len`/`device` & layer props never raise."""
    for name in ("batch_size", "max_cache_len", "device"):
        prop = getattr(StaticQuantizedHybridCache, name)
        assert isinstance(prop, property), f"StaticQuantizedHybridCache.{name} must be a @property"
        assert prop.fset is not None, f"StaticQuantizedHybridCache.{name} must define a setter"

    for name in ("is_compileable", "supports_early_init"):
        prop = getattr(_QuantizedCacheLayer, name)
        assert isinstance(prop, property), f"_QuantizedCacheLayer.{name} must be a @property"
        assert prop.fset is not None, f"_QuantizedCacheLayer.{name} must define a setter"

    # Simulate transformers 5.24.1 base classes with read-only @property descriptors (no setter!)
    class _ReadOnlyTF524CacheBase:
        @property
        def batch_size(self) -> int:
            raise AssertionError("base read-only Cache.batch_size must be shadowed")

        @property
        def max_cache_len(self) -> int:
            raise AssertionError("base read-only Cache.max_cache_len must be shadowed")

        @property
        def device(self) -> torch.device:
            raise AssertionError("base read-only Cache.device must be shadowed")

    class _ReadOnlyTF524LayerBase:
        @property
        def is_compileable(self) -> bool:
            raise AssertionError("base read-only CacheLayerMixin.is_compileable must be shadowed")

        @property
        def supports_early_init(self) -> bool:
            raise AssertionError("base read-only CacheLayerMixin.supports_early_init must be shadowed")

    class _SimStaticCache(StaticQuantizedHybridCache, _ReadOnlyTF524CacheBase):
        pass

    class _SimLayer(_QuantizedCacheLayer, _ReadOnlyTF524LayerBase):
        pass

    sc = _SimStaticCache(
        num_layers=2,
        layer_types=["linear_attention", "full_attention"],
        max_cache_len=64,
        batch_size=3,
        mode="native",
        device="cpu",
    )
    assert sc._batch_size == 3 and sc.batch_size == 3
    assert sc._max_cache_len == 64 and sc.max_cache_len == 64
    assert sc._device == torch.device("cpu") and sc.device == torch.device("cpu")
    sc.batch_size = 5
    sc.max_cache_len = 128
    sc.device = "cpu"
    assert sc._batch_size == 5 and sc.batch_size == 5
    assert sc._max_cache_len == 128 and sc.max_cache_len == 128
    assert sc._device == torch.device("cpu") and sc.device == torch.device("cpu")

    lyr = _SimLayer(sc, 1, "full_attention")
    assert lyr._is_compileable is True and lyr.is_compileable is True
    assert lyr._supports_early_init is False and lyr.supports_early_init is False
    lyr.is_compileable = False
    lyr.supports_early_init = True
    assert lyr._is_compileable is False and lyr.is_compileable is False
    assert lyr._supports_early_init is True and lyr.supports_early_init is True


# ============================================================================ 4. Real CUDA Graph tests (GPU only)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real torch.cuda.CUDAGraph capture/replay")
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("kv_mode", ["native", "fp8"])
def test_cuda_graph_engine_decode_exact_parity_d1_d2_native_and_fp8(depth: int, kv_mode: str) -> None:
    device = torch.device("cuda")
    model, ctl = _build_perturbed_loop_toy(seed=31, num_passes=2, head_dim=32, dtype=torch.bfloat16, device=device)
    tok = ByteTokenizer()
    prompt = [10 + (i * 7) % 80 for i in range(17)]

    eng_eager = OptimizedLoopInferenceEngine(
        model,
        tok,
        cfg=InferenceConfig(kv_cache_quant=kv_mode, use_cuda_graphs=False, temperature=0.0),
        loop_controller=ctl,
    )
    eng_cg = OptimizedLoopInferenceEngine(
        model,
        tok,
        cfg=InferenceConfig(
            kv_cache_quant=kv_mode,
            use_cuda_graphs=True,
            static_cache_max_len=128,
            temperature=0.0,
        ),
        loop_controller=ctl,
    )

    res_cg = eng_cg.generate(prompt, max_new_tokens=12, depth=depth, ignore_eos=True)

    assert res_cg.metrics.cuda_graph_decode is True
    assert res_cg.metrics.static_cache_max_len == 128
    assert res_cg.metrics.kv_cache_mb > 0.0
    assert res_cg.metrics.recurrent_state_mb > 0.0

    if kv_mode == "native":
        res_eager = eng_eager.generate(prompt, max_new_tokens=12, depth=depth, ignore_eos=True)
        assert res_cg.token_ids == res_eager.token_ids
        assert torch.allclose(res_cg.logits_last.float(), res_eager.logits_last.float(), atol=1e-2, rtol=1e-2)
        return

    # FP8 parity: `_FP8Slot` stores float16 scales + bf16 multiply while Triton `StaticQuantizedHybridCache`
    # keeps float32 scales (~1e-3 ULP delta can flip a near-tied random argmax on an untrained Toy model).
    # Assert BOTH: (1) zero CUDA-Graph drift vs eager on the SAME `StaticQuantizedHybridCache(mode="fp8")`,
    # and (2) teacher-forced per-step numerical parity against eager `QuantizedHybridCache(mode="fp8")`.
    prompt_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    prompt_len = len(prompt)
    with torch.no_grad(), eng_eager.depth(depth):
        logits0, prefill_cache, _ = eng_eager.prefill(prompt_ids)
        assert isinstance(prefill_cache, QuantizedHybridCache) and prefill_cache.mode == "fp8"

        # 1. Zero CUDA-Graph drift: eager T=1 decode over the SAME `StaticQuantizedHybridCache(mode="fp8")`
        static_eager_cache = StaticQuantizedHybridCache.from_template_cache(
            prefill_cache,
            max_cache_len=128,
            mode="fp8",
            unpadded_decode=True,
            fused_fp8_return=_model_supports_fused_fp8_static_kv(model, max_cache_len=128),
            device=device,
            model=model,
        )
        static_eager_cache.load_from_cache(prefill_cache, seq_len=prompt_len, model=model)
        static_eager_cache._prefer_own_cache_position = True
        pos_ids = torch.empty((1, 1), dtype=torch.int64, device=device)

        nxt_tok = logits0[:, -1, :].float().argmax(dim=-1, keepdim=True)
        static_eager_tokens = [int(nxt_tok.item())]
        static_eager_logits = logits0
        with _toy_static_decode_context(model.model, static_eager_cache, pos_ids, patch_experts=True):
            for step_idx in range(len(res_cg.token_ids) - 1):
                pos_ids.fill_(prompt_len + step_idx)
                tm_out = model.model(
                    input_ids=nxt_tok,
                    past_key_values=static_eager_cache,
                    use_cache=True,
                )
                static_eager_logits = model.lm_head(tm_out.last_hidden_state[:, -1:, :])
                static_eager_cache.advance_step(1)
                nxt_tok = static_eager_logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
                static_eager_tokens.append(int(nxt_tok.item()))

        assert res_cg.token_ids == static_eager_tokens
        assert torch.allclose(
            res_cg.logits_last.float(),
            static_eager_logits.detach().cpu().float(),
            atol=5e-3,
            rtol=5e-3,
        )

    # 2. Cross-cache FP8 numerical parity on a continuous-routing companion model (`top_k == num_experts`):
    #    all experts stay active with smooth softmax weights (zero discontinuous hard-topk MoE cliff),
    #    isolating genuine FP8 KV parity between `CUDAGraphDecodeRunner(StaticQuantizedHybridCache fp8)`
    #    and eager `QuantizedHybridCache(fp8)` across both logits and every populated full-attn KV slot.
    smooth_model, smooth_ctl = _build_perturbed_loop_toy(
        seed=31,
        num_passes=2,
        head_dim=32,
        top_k=model.config.num_experts,
        dtype=torch.bfloat16,
        device=device,
    )
    eng_eager_s = OptimizedLoopInferenceEngine(
        smooth_model,
        tok,
        cfg=InferenceConfig(kv_cache_quant="fp8", use_cuda_graphs=False, temperature=0.0),
        loop_controller=smooth_ctl,
    )
    eng_cg_s = OptimizedLoopInferenceEngine(
        smooth_model,
        tok,
        cfg=InferenceConfig(
            kv_cache_quant="fp8",
            use_cuda_graphs=True,
            static_cache_max_len=128,
            temperature=0.0,
        ),
        loop_controller=smooth_ctl,
    )
    with torch.no_grad(), eng_eager_s.depth(depth):
        _, prefill_cache_s, _ = eng_eager_s.prefill(prompt_ids)
        assert isinstance(prefill_cache_s, QuantizedHybridCache) and prefill_cache_s.mode == "fp8"

        runner_s = eng_cg_s._get_cuda_graph_runner()
        assert isinstance(runner_s, CUDAGraphDecodeRunner)
        cg_slot = runner_s.prepare_prefill(
            prefill_cache_s,
            prompt_len,
            depth=depth,
            batch_size=1,
            max_cache_len=128,
            kv_mode="fp8",
            model=smooth_model,
        )
        assert cg_slot is not None
        qcache: Any = prefill_cache_s
        teacher_tokens = [10 + ((i + 3) * 11) % 80 for i in range(11)]
        for step_idx, tok_id in enumerate(teacher_tokens):
            step_tok = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            step_cg_logits = runner_s.replay_step(
                cg_slot,
                step_tok,
                prompt_len + step_idx,
                model=smooth_model,
            ).clone()
            tm_out, qcache, _ = eng_eager_s._run_text_model_step(
                step_tok,
                qcache,
                allow_mor_early_exit=False,
            )
            step_qcache_logits = smooth_model.lm_head(tm_out.last_hidden_state[:, -1:, :])

            cg_f = step_cg_logits.float()
            qc_f = step_qcache_logits.float()
            assert torch.allclose(cg_f, qc_f, atol=0.12, rtol=0.12), (
                f"FP8 cross-cache logit drift at step {step_idx} (depth={depth}): "
                f"max_abs={(cg_f - qc_f).abs().max().item():.5f}"
            )
            assert (cg_f - qc_f).abs().mean().item() < 0.045, (
                f"FP8 cross-cache logit mean_abs drift at step {step_idx} (depth={depth}): "
                f"mean_abs={(cg_f - qc_f).abs().mean().item():.5f}"
            )
            cos = torch.nn.functional.cosine_similarity(
                cg_f.reshape(1, -1), qc_f.reshape(1, -1), dim=-1
            ).item()
            assert cos > 0.995, f"FP8 cross-cache cosine similarity at step {step_idx} (depth={depth}): {cos:.6f}"

        # Verify every populated full-attention layer's FP8 K/V cache matches between static & dynamic caches.
        # Prefill slots are copied directly in FP8 (exact match); decode slots quantize bf16 K/V via
        # `float8_e4m3fn` (3 mantissa bits -> 1 ULP = 12.5% ≈ 0.18 at |k| ≈ 1.8 for boundary elements), so
        # verify exact prefill copy, tight mean/RMS error, cosine > 0.998, and FP8-ULP element bound.
        end = prompt_len + len(teacher_tokens)
        sc = cg_slot.static_cache
        assert sc.get_seq_length() == end
        checked_layers = 0
        for lyr_idx in range(qcache.num_layers):
            k_slot = qcache._k_slots[lyr_idx]
            v_slot = qcache._v_slots[lyr_idx]
            k_fp8 = sc.k_fp8[lyr_idx]
            v_fp8 = sc.v_fp8[lyr_idx]
            k_scale = sc.k_scale[lyr_idx]
            v_scale = sc.v_scale[lyr_idx]
            if k_slot is None:
                assert v_slot is None and k_fp8 is None and v_fp8 is None
                continue
            assert v_slot is not None and k_fp8 is not None and v_fp8 is not None
            assert k_scale is not None and v_scale is not None
            assert k_slot.seq_len == end and v_slot.seq_len == end
            checked_layers += 1

            k_cg = k_fp8[:, :, :end].float() * k_scale[:, :, :end].float()
            k_qc = k_slot.dequantize(torch.float32)
            v_cg = v_fp8[:, :, :end].float() * v_scale[:, :, :end].float()
            v_qc = v_slot.dequantize(torch.float32)
            assert k_cg.shape == k_qc.shape and v_cg.shape == v_qc.shape

            for kv_name, t_cg, t_qc in (("K", k_cg, k_qc), ("V", v_cg, v_qc)):
                assert torch.allclose(t_cg[:, :, :prompt_len], t_qc[:, :, :prompt_len], atol=1e-5, rtol=1e-5), (
                    f"FP8 {kv_name} prefill copy drift at layer {lyr_idx} (depth={depth}): "
                    f"max_abs={(t_cg[:, :, :prompt_len] - t_qc[:, :, :prompt_len]).abs().max().item():.6f}"
                )
                diff = (t_cg - t_qc).abs()
                mean_abs = diff.mean().item()
                rms_diff = diff.pow(2).mean().sqrt().item()
                assert mean_abs < 0.05, (
                    f"FP8 {kv_name} cache mean_abs drift at layer {lyr_idx} (depth={depth}): {mean_abs:.5f}"
                )
                assert rms_diff < 0.07, (
                    f"FP8 {kv_name} cache rms_diff drift at layer {lyr_idx} (depth={depth}): {rms_diff:.5f}"
                )
                assert torch.allclose(t_cg, t_qc, atol=0.25, rtol=0.25), (
                    f"FP8 {kv_name} cache element drift at layer {lyr_idx} (depth={depth}): "
                    f"max_abs={diff.max().item():.5f}"
                )
                kv_cos = torch.nn.functional.cosine_similarity(
                    t_cg.reshape(1, -1), t_qc.reshape(1, -1), dim=-1
                ).item()
                assert kv_cos > 0.998, (
                    f"FP8 {kv_name} cache cosine similarity at layer {lyr_idx} (depth={depth}): {kv_cos:.6f}"
                )
        assert checked_layers >= 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real torch.cuda.CUDAGraph capture/replay")
def test_cuda_graph_multi_prompt_zero_recapture_and_depth_switch() -> None:
    device = torch.device("cuda")
    model, ctl = _build_perturbed_loop_toy(seed=41, num_passes=2, head_dim=32, dtype=torch.bfloat16, device=device)
    tok = ByteTokenizer()

    prompt_19 = [5 + (i * 11) % 80 for i in range(19)]
    prompt_37 = [3 + (i * 13) % 80 for i in range(37)]

    eng_eager = OptimizedLoopInferenceEngine(
        model, tok, cfg=InferenceConfig(use_cuda_graphs=False, temperature=0.0), loop_controller=ctl
    )
    eng_cg = OptimizedLoopInferenceEngine(
        model, tok, cfg=InferenceConfig(use_cuda_graphs=True, temperature=0.0), loop_controller=ctl
    )

    # Prompt 1 (len 19) -> captures 1 graph (bucket 1024, depth 2)
    r1_ref = eng_eager.generate(prompt_19, max_new_tokens=10, depth=2, ignore_eos=True)
    r1_cg = eng_cg.generate(prompt_19, max_new_tokens=10, depth=2, ignore_eos=True)
    assert r1_cg.metrics.cuda_graph_decode is True
    assert eng_cg._cuda_graph_runner is not None
    assert eng_cg._cuda_graph_runner.capture_count == 1
    assert r1_cg.token_ids == r1_ref.token_ids
    assert torch.allclose(r1_cg.logits_last.float(), r1_ref.logits_last.float(), atol=1e-2, rtol=1e-2)

    # Prompt 2 (len 37) -> MUST reuse exact same graph with ZERO recapture!
    r2_ref = eng_eager.generate(prompt_37, max_new_tokens=10, depth=2, ignore_eos=True)
    r2_cg = eng_cg.generate(prompt_37, max_new_tokens=10, depth=2, ignore_eos=True)
    assert r2_cg.metrics.cuda_graph_decode is True
    assert eng_cg._cuda_graph_runner.capture_count == 1, "Prompt 2 in same bucket must have ZERO recapture"
    assert r2_cg.token_ids == r2_ref.token_ids
    assert torch.allclose(r2_cg.logits_last.float(), r2_ref.logits_last.float(), atol=1e-2, rtol=1e-2)

    # Switch to depth=1 -> captures Graph_d1 (capture_count == 2), then switching back to d=2 has ZERO recapture!
    r3_ref = eng_eager.generate(prompt_19, max_new_tokens=8, depth=1, ignore_eos=True)
    r3_cg = eng_cg.generate(prompt_19, max_new_tokens=8, depth=1, ignore_eos=True)
    assert eng_cg._cuda_graph_runner.capture_count == 2
    assert r3_cg.token_ids == r3_ref.token_ids

    r4_cg = eng_cg.generate(prompt_37, max_new_tokens=10, depth=2, ignore_eos=True)
    assert eng_cg._cuda_graph_runner.capture_count == 2
    assert r4_cg.token_ids == r2_ref.token_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real torch.cuda.CUDAGraph capture/replay")
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize(
    "n_samples,temp,dtype",
    [(1, 0.0, torch.bfloat16), (3, 0.0, torch.bfloat16), (3, 0.8, torch.float32)],
)
def test_cuda_graph_generator_b1_and_shared_prefix_batched_parity(
    depth: int,
    n_samples: int,
    temp: float,
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    model, ctl = _build_perturbed_loop_toy(seed=53, num_passes=2, head_dim=32, dtype=dtype, device=device)
    tok = ByteTokenizer()

    gen_eager = Generator(model, tok, device, ctl, batch_size=1, use_cuda_graphs=False)
    gen_cg = Generator(
        model,
        tok,
        device,
        ctl,
        batch_size=1,
        unpadded_batched_decode=(n_samples > 1),
        use_cuda_graphs=True,
        static_cache_max_len=128,
    )

    ref = gen_eager.generate(
        ["shared prefix prompt for cuda graph test"],
        max_new_tokens=10,
        temperature=temp,
        top_p=0.95 if temp > 0 else 1.0,
        n=n_samples,
        seed=123,
        depth=depth,
        return_logprobs=True,
    )[0]
    got = gen_cg.generate(
        ["shared prefix prompt for cuda graph test"],
        max_new_tokens=10,
        temperature=temp,
        top_p=0.95 if temp > 0 else 1.0,
        n=n_samples,
        seed=123,
        depth=depth,
        return_logprobs=True,
    )[0]

    assert gen_cg._last_cuda_graph_used is True
    assert len(got) == n_samples
    for i in range(n_samples):
        assert got[i].token_ids == ref[i].token_ids
        assert got[i].logprobs == pytest.approx(ref[i].logprobs, abs=2e-2)


# ============================================================================ 5. MoE CUDA-Graph safety regressions


class _NoBincountOrSyncDispatchGuard(TorchDispatchMode):
    """Fail if `aten::bincount` or any host-sync/dynamic-shape op runs during zero-sync dispatch."""

    _FORBIDDEN = frozenset(
        {
            "bincount",
            "_local_scalar_dense",
            "item",
            "nonzero",
            "masked_select",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        op_name = getattr(getattr(func, "_schema", None), "name", str(func))
        short = op_name.split("::")[-1].split(".")[0]
        if short in self._FORBIDDEN:
            self.violations.append(op_name)
        return func(*args, **(kwargs or {}))


def _ref_dispatch_plan_bincount(
    top_k_index: torch.Tensor,
    n_exp: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    k_slots = int(top_k_index.shape[1]) if top_k_index.ndim >= 2 else 1
    flat_idx = top_k_index.reshape(-1).to(device=device, dtype=torch.long)
    valid = (flat_idx >= 0) & (flat_idx < n_exp)
    safe_idx = torch.where(valid, flat_idx, flat_idx.new_zeros(()))
    sorted_e, perm = safe_idx.sort(dim=0, stable=True)
    valid_sorted = valid.index_select(0, perm)
    tok_sorted = torch.div(perm, k_slots, rounding_mode="floor")
    slot_sorted = perm % k_slots
    counts = torch.bincount(sorted_e, minlength=n_exp)
    offs = counts.cumsum(0).to(torch.int32)
    return perm, tok_sorted, slot_sorted, valid_sorted, offs


def test_build_moe_dispatch_plan_zero_sync_scatter_add_parity_and_no_bincount() -> None:
    """CPU regression: `scatter_add_` matches `bincount` across empty experts, duplicates, and sentinels."""
    cpu = torch.device("cpu")
    cases: list[tuple[str, torch.Tensor, int]] = [
        # Leading, middle, and trailing empty experts
        ("empty_experts", torch.tensor([[2, 5], [5, 2], [2, 6]], dtype=torch.long), 8),
        # Duplicate experts within a token and across tokens
        ("duplicates", torch.tensor([[3, 3, 0, 3], [0, 0, 7, 7], [3, 7, 3, 0]], dtype=torch.long), 8),
        # Out-of-range sentinels (< 0 and >= n_exp) mixed with valid IDs
        ("sentinels_mixed", torch.tensor([[-1, 4, 8, 0], [99, -5, 4, 7], [2, 8, -1, 2]], dtype=torch.long), 8),
        # All-sentinel batch -> all routed safely to expert 0 with valid_sorted all False
        ("all_sentinels", torch.tensor([[-1, 8], [15, -3]], dtype=torch.long), 8),
        # Single expert with sentinels
        ("single_expert", torch.tensor([[0, -1, 1, 0]], dtype=torch.long), 1),
        # Sparse 256-expert decode (B=1, k=8 -> 248+ empty experts)
        ("sparse_256", torch.tensor([[0, 17, 17, 64, 128, 255, -1, 256]], dtype=torch.long), 256),
        # 1D top_k_index (`k_slots == 1`)
        ("1d_indices", torch.tensor([5, -1, 2, 5, 8, 0], dtype=torch.long), 8),
        # Empty routing tensor (`numel == 0`)
        ("empty_tokens", torch.empty((0, 4), dtype=torch.long), 8),
    ]

    for label, top_k_index, n_exp in cases:
        ref = _ref_dispatch_plan_bincount(top_k_index, n_exp, cpu)
        guard = _NoBincountOrSyncDispatchGuard()
        with guard:
            got = qa._build_moe_dispatch_plan_zero_sync(top_k_index, n_exp, cpu)
        assert guard.violations == [], f"case={label}: forbidden ops invoked: {guard.violations}"

        assert len(got) == 5 and len(ref) == 5
        for name, g_t, r_t in zip(("perm", "tok_sorted", "slot_sorted", "valid_sorted", "offs"), got, ref):
            assert g_t.dtype == r_t.dtype, f"case={label} {name}: dtype {g_t.dtype} != {r_t.dtype}"
            assert g_t.shape == r_t.shape, f"case={label} {name}: shape {g_t.shape} != {r_t.shape}"
            assert torch.equal(g_t, r_t), f"case={label} {name}: mismatch {g_t} != {r_t}"

        offs = got[4]
        assert offs.dtype == torch.int32
        assert int(offs[-1].item()) == int(top_k_index.numel())

    with pytest.raises(ValueError, match="n_exp must be > 0"):
        qa._build_moe_dispatch_plan_zero_sync(torch.zeros((1, 2), dtype=torch.long), 0, cpu)


def test_resolve_triton_nvfp4_gs_zero_h2d_and_capture_slot_traceback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify `_resolve_triton_nvfp4_gs` avoids `torch.tensor`/H2D copies & `_capture_slot` logs tracebacks."""
    cpu = torch.device("cpu")
    meta = torch.device("meta")
    full_calls: list[tuple[tuple[int, ...], float, torch.device, torch.dtype]] = []
    orig_full = torch.full

    def _spy_full(size: Any, fill_value: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        full_calls.append(
            (
                tuple(int(d) for d in size),
                float(fill_value),
                torch.device(kwargs.get("device", "cpu")),
                kwargs.get("dtype", torch.float32),
            )
        )
        return orig_full(size, fill_value, *args, **kwargs)

    def _forbid_torch_tensor(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("torch.tensor() must NOT be called inside _resolve_triton_nvfp4_gs")

    monkeypatch.setattr(torch, "full", _spy_full)
    monkeypatch.setattr(torch, "tensor", _forbid_torch_tensor)

    # 1. Python float -> pure `torch.full`, zero `torch.tensor` H2D copy
    r_flt = qa._resolve_triton_nvfp4_gs((4, 32, 64), 2.5, cpu)
    assert r_flt is not None
    has_gs, gs_t, is_sc, gs_div = r_flt
    assert (has_gs, is_sc, gs_div) == (True, True, 1)
    assert gs_t.shape == (1,) and gs_t.dtype == torch.float32 and float(gs_t.item()) == pytest.approx(2.5)
    assert full_calls[-1] == ((1,), 2.5, cpu, torch.float32)

    # 2. 1-elem CPU tensor targeting a different device (`meta` simulating non-CPU target) -> pure `torch.full`
    cpu_scalar_0d = orig_full((), 3.25, device="cpu", dtype=torch.float32)
    cpu_scalar_1d = orig_full((1,), 4.75, device="cpu", dtype=torch.float32)
    for src_t, exp_val in ((cpu_scalar_0d, 3.25), (cpu_scalar_1d, 4.75)):
        r_meta = qa._resolve_triton_nvfp4_gs((4, 32, 64), src_t, meta)
        assert r_meta is not None
        has_gs_m, gs_m, is_sc_m, gs_div_m = r_meta
        assert (has_gs_m, is_sc_m, gs_div_m) == (True, True, 1)
        assert gs_m.device == meta and gs_m.shape == (1,) and gs_m.dtype == torch.float32
        assert full_calls[-1] == ((1,), exp_val, meta, torch.float32)

    # 3. `None` -> unscaled empty placeholder
    r_none = qa._resolve_triton_nvfp4_gs((4, 32, 64), None, cpu)
    assert r_none is not None and r_none[0] is False and r_none[1].shape == (1,) and r_none[2] is True

    monkeypatch.undo()

    # 4. Python float `global_scale` on an NVFP4 experts module resolves & matches tensor `global_scale`
    torch.manual_seed(77)
    n_exp, h_dim, i_dim = 4, 32, 16
    gu_f32 = torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)
    dn_f32 = torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)
    gu_p, gu_s, gu_gs = qa.quantize_nvfp4_tensor(gu_f32, group_size=16)
    dn_p, dn_s, dn_gs = qa.quantize_nvfp4_tensor(dn_f32, group_size=16)

    def _make_nvfp4_cpu_mod(gs_gu_val: Any, gs_dn_val: Any) -> nn.Module:
        m = nn.Module()
        m.register_buffer("gate_up_proj_packed", gu_p.clone())
        m.register_buffer("gate_up_proj_scale", gu_s.clone())
        m.register_buffer("down_proj_packed", dn_p.clone())
        m.register_buffer("down_proj_scale", dn_s.clone())
        m.gate_up_proj_global_scale = gs_gu_val  # type: ignore[attr-defined]
        m.down_proj_global_scale = gs_dn_val  # type: ignore[attr-defined]
        m.group_size = 16  # type: ignore[attr-defined]
        m._qloop_nvfp4_scale_mode = "divisor"  # type: ignore[attr-defined]
        m.act_fn = F.silu  # type: ignore[attr-defined]
        return m

    mod_t = _make_nvfp4_cpu_mod(gu_gs.clone(), dn_gs.clone())
    mod_f = _make_nvfp4_cpu_mod(float(gu_gs.item()), float(dn_gs.item()))
    spec_f = qa._resolve_w2_triton_moe_spec(mod_f, cpu, torch.bfloat16, h_dim, require_cuda_triton=False)
    assert spec_f is not None and spec_f.kind == "moe_nvfp4"
    assert spec_f.gu.gs_mode == 1 and spec_f.dn.gs_mode == 1
    assert float(spec_f.gu.gs_t.item()) == pytest.approx(float(gu_gs.item()))
    assert float(spec_f.dn.gs_t.item()) == pytest.approx(float(dn_gs.item()))

    x_in = torch.randn(3, h_dim, dtype=torch.float32)
    top_idx = torch.tensor([[0, 2], [3, 1], [2, 2]], dtype=torch.long)
    top_w = torch.softmax(torch.randn(3, 2), dim=-1)
    y_t, _ = qa._moe_routed_forward_impl(x_in, top_idx, top_w, mod_t)
    y_f, _ = qa._moe_routed_forward_impl(x_in, top_idx, top_w, mod_f)
    assert torch.allclose(y_f, y_t, atol=1e-5, rtol=1e-5)

    # 5. `CUDAGraphDecodeRunner._capture_slot` logs full traceback on capture failure
    class _FakeCudaDevice:
        type = "cuda"

    class _FakeCudaParam:
        device = _FakeCudaDevice()

    class _FakeTextModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Identity()
            self.layers = nn.ModuleList([nn.Identity()])

        def parameters(self, recurse: bool = True) -> Any:
            return iter([_FakeCudaParam()])

    class _FakeStaticCache:
        def __init__(self) -> None:
            self._prefer_own_cache_position = False
            self.cache_position = torch.zeros((1,), dtype=torch.int64)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        StaticQuantizedHybridCache,
        "from_template_cache",
        classmethod(lambda cls, *a, **kw: _FakeStaticCache()),
    )
    orig_zeros = torch.zeros
    orig_ones = torch.ones
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *a, **kw: orig_zeros(shape, dtype=kw.get("dtype", torch.float32)),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, *a, **kw: orig_ones(shape, dtype=kw.get("dtype", torch.float32)),
    )

    def _boom_stream(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated graph capture boom")

    monkeypatch.setattr(torch.cuda, "Stream", _boom_stream)

    runner = CUDAGraphDecodeRunner(_FakeTextModel(), None, step_fn=lambda *a: None)  # type: ignore[arg-type]
    monkeypatch.setattr(logging.getLogger("qloop"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="qloop"):
        slot = runner._capture_slot(
            (1, 1, 64, "native"),
            object(),
            batch_size=1,
            max_cache_len=64,
            kv_mode="native",
        )
    assert slot is None
    assert (1, 1, 64, "native") in runner._failed_keys
    warn_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any(
        "capture failed for key=" in msg
        and "Traceback (most recent call last):" in msg
        and "RuntimeError: simulated graph capture boom" in msg
        for msg in warn_msgs
    ), f"expected warning with full traceback, got: {warn_msgs}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real torch.cuda.CUDAGraph capture/replay")
def test_cuda_graph_capture_w2_triton_moe_nvfp4_and_fp8() -> None:
    """Real CUDA Graph capture & multi-step replay for NVFP4 (float/CPU-1elem/CUDA gs) and FP8 W2 MoE."""
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    n_exp, h_dim, i_dim = 16, 128, 128
    batch_tokens, top_k = 2, 4

    torch.manual_seed(331)
    gu_f32 = (torch.randn(n_exp, 2 * i_dim, h_dim) / math.sqrt(h_dim)).to(device)
    dn_f32 = (torch.randn(n_exp, h_dim, i_dim) / math.sqrt(i_dim)).to(device)

    gu_p, gu_s, gu_gs_cuda = qa.quantize_nvfp4_tensor(gu_f32, group_size=16)
    dn_p, dn_s, dn_gs_cuda = qa.quantize_nvfp4_tensor(dn_f32, group_size=16)
    gu_p, gu_s = gu_p.contiguous(), gu_s.contiguous()
    dn_p, dn_s = dn_p.contiguous(), dn_s.contiguous()
    gu_gs_cuda = gu_gs_cuda.to(device=device, dtype=torch.float32)
    dn_gs_cuda = dn_gs_cuda.to(device=device, dtype=torch.float32)

    def _build_nvfp4_mod(gs_variant: str) -> nn.Module:
        mod = nn.Module()
        mod.register_buffer("gate_up_proj_packed", gu_p)
        mod.register_buffer("gate_up_proj_scale", gu_s)
        mod.register_buffer("down_proj_packed", dn_p)
        mod.register_buffer("down_proj_scale", dn_s)
        mod.group_size = 16  # type: ignore[attr-defined]
        mod._qloop_nvfp4_scale_mode = "divisor"  # type: ignore[attr-defined]
        mod.act_fn = F.silu  # type: ignore[attr-defined]
        if gs_variant == "cuda_tensor":
            mod.register_buffer("gate_up_proj_global_scale", gu_gs_cuda.clone())
            mod.register_buffer("down_proj_global_scale", dn_gs_cuda.clone())
        elif gs_variant == "cpu_1elem":
            mod.gate_up_proj_global_scale = gu_gs_cuda.detach().cpu().reshape(1).clone()  # type: ignore[attr-defined]
            mod.down_proj_global_scale = dn_gs_cuda.detach().cpu().reshape(1).clone()  # type: ignore[attr-defined]
        elif gs_variant == "py_float":
            mod.gate_up_proj_global_scale = float(gu_gs_cuda.item())  # type: ignore[attr-defined]
            mod.down_proj_global_scale = float(dn_gs_cuda.item())  # type: ignore[attr-defined]
        else:
            raise ValueError(f"unknown gs_variant={gs_variant!r}")
        return mod

    gu_fp8, gu_fp8_s = qa.quantize_fp8_blockwise(gu_f32, block_size=(128, 128))
    dn_fp8, dn_fp8_s = qa.quantize_fp8_blockwise(dn_f32, block_size=(128, 128))
    fp8_mod = nn.Module()
    fp8_mod.register_buffer("gate_up_proj", gu_fp8.contiguous())
    fp8_mod.register_buffer("gate_up_proj_scale_inv", gu_fp8_s.contiguous())
    fp8_mod.register_buffer("down_proj", dn_fp8.contiguous())
    fp8_mod.register_buffer("down_proj_scale_inv", dn_fp8_s.contiguous())
    fp8_mod.weight_block_size = [128, 128]  # type: ignore[attr-defined]
    fp8_mod.act_fn = F.silu  # type: ignore[attr-defined]

    # 4 multi-step replay inputs: sparse distinct, duplicates, mixed sentinels (-1 / >=n_exp), all-sentinels
    g = torch.Generator(device="cpu").manual_seed(404)
    step_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [
        (
            (torch.randn(batch_tokens, h_dim, generator=g) * 0.5).to(device=device, dtype=dtype),
            torch.tensor([[0, 5, 11, 15], [2, 7, 9, 14]], device=device, dtype=torch.long),
            torch.softmax(torch.randn(batch_tokens, top_k, generator=g), dim=-1).to(device=device, dtype=torch.float32),
        ),
        (
            (torch.randn(batch_tokens, h_dim, generator=g) * 0.5).to(device=device, dtype=dtype),
            torch.tensor([[3, 3, 12, 0], [8, 8, 8, 1]], device=device, dtype=torch.long),
            torch.softmax(torch.randn(batch_tokens, top_k, generator=g), dim=-1).to(device=device, dtype=torch.float32),
        ),
        (
            (torch.randn(batch_tokens, h_dim, generator=g) * 0.5).to(device=device, dtype=dtype),
            torch.tensor([[1, -1, 6, n_exp], [n_exp + 3, 4, -2, 13]], device=device, dtype=torch.long),
            torch.softmax(torch.randn(batch_tokens, top_k, generator=g), dim=-1).to(device=device, dtype=torch.float32),
        ),
        (
            (torch.randn(batch_tokens, h_dim, generator=g) * 0.5).to(device=device, dtype=dtype),
            torch.tensor([[-1, -1, n_exp, n_exp + 1], [-3, n_exp, -1, n_exp + 2]], device=device, dtype=torch.long),
            torch.softmax(torch.randn(batch_tokens, top_k, generator=g), dim=-1).to(device=device, dtype=torch.float32),
        ),
    ]

    variants: list[tuple[str, nn.Module, str]] = [
        ("nvfp4_cuda_tensor", _build_nvfp4_mod("cuda_tensor"), "moe_nvfp4"),
        ("nvfp4_cpu_1elem", _build_nvfp4_mod("cpu_1elem"), "moe_nvfp4"),
        ("nvfp4_py_float", _build_nvfp4_mod("py_float"), "moe_nvfp4"),
        ("fp8_block128", fp8_mod, "moe_fp8"),
    ]

    nvfp4_outputs: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for name, mod, expected_kind in variants:
            static_h = torch.empty((batch_tokens, h_dim), device=device, dtype=dtype)
            static_idx = torch.empty((batch_tokens, top_k), device=device, dtype=torch.long)
            static_w = torch.empty((batch_tokens, top_k), device=device, dtype=torch.float32)

            if qa._HAS_TRITON:
                spec = qa._resolve_w2_triton_moe_dispatch(
                    static_h, static_idx, mod, n_exp, 256, True
                )
                assert spec is not None and spec.kind == expected_kind, (
                    f"{name}: expected Wave 2 Triton {expected_kind}, got {spec}"
                )

            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    static_h.copy_(step_inputs[0][0])
                    static_idx.copy_(step_inputs[0][1])
                    static_w.copy_(step_inputs[0][2])
                    _ = qa._moe_routed_forward_impl(static_h, static_idx, static_w, mod)[0]
                capture_stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    static_out, _ = qa._moe_routed_forward_impl(static_h, static_idx, static_w, mod)
            torch.cuda.current_stream(device).wait_stream(capture_stream)

            step_outs: list[torch.Tensor] = []
            for step_i, (h_s, idx_s, w_s) in enumerate(step_inputs):
                static_h.copy_(h_s)
                static_idx.copy_(idx_s)
                static_w.copy_(w_s)
                graph.replay()
                got = static_out.clone()
                ref, _ = qa._moe_routed_forward_impl(h_s, idx_s, w_s, mod)

                assert torch.isfinite(got).all(), f"{name} step={step_i}: non-finite CUDA graph output"
                if step_i == len(step_inputs) - 1:
                    assert torch.equal(got, torch.zeros_like(got)), f"{name}: all-sentinel step must be exact zero"
                else:
                    assert float(got.float().abs().max().item()) > 0.0, f"{name} step={step_i}: unexpected all-zero out"
                assert torch.allclose(got.float(), ref.float(), atol=5e-3, rtol=5e-3), (
                    f"{name} step={step_i}: CUDA graph vs eager max_abs="
                    f"{(got.float() - ref.float()).abs().max().item():.6f}"
                )
                step_outs.append(got)

            if expected_kind == "moe_nvfp4":
                nvfp4_outputs[name] = step_outs
            torch.cuda.synchronize(device)

    # All 3 NVFP4 global_scale forms (CUDA tensor, 1-elem CPU tensor, Python float) must match identically
    for alt_name in ("nvfp4_cpu_1elem", "nvfp4_py_float"):
        for step_i in range(len(step_inputs)):
            base_out = nvfp4_outputs["nvfp4_cuda_tensor"][step_i].float()
            alt_out = nvfp4_outputs[alt_name][step_i].float()
            assert torch.allclose(alt_out, base_out, atol=5e-3, rtol=5e-3), (
                f"{alt_name} vs nvfp4_cuda_tensor step={step_i}: max_abs={(alt_out - base_out).abs().max().item():.6f}"
            )


# ============================================================================ 6. Stage U2 RL CUDAGraph wiring & updates


def _rl_cudagraph_toy_cfg(
    *,
    unpadded_batched_decode: bool | None = None,
    use_cuda_graphs: bool | None = None,
    static_cache_max_len: int | None = None,
    include_gate: bool = False,
) -> dict[str, Any]:
    rl_cfg: dict[str, Any] = {
        "enable_thinking": False,
        "tasks": [
            {
                "source": "inline",
                "name": "m",
                "verifier": "scorer:math",
                "items": [{"id": "q0", "prompt": "Compute 3+4.", "answer": "7"}],
            }
        ],
        "group_size": 2,
        "prompts_per_step": 1,
        "max_new_tokens": 6,
        "temperature": 1.0,
        "top_p": 1.0,
        "micro_batch_seqs": 2,
        "kl_coef": 0.02,
        "kl_ref_mode": "d1_frozen",
        "rollout_depth": 2,
        "overlong": {"enabled": False},
        "sirsi": {"enabled": False},
        "gate": (
            {
                "mode": "aggregate",
                "depth": 2,
                "rollback": True,
                "benchmarks": [{"name": "aime_2026", "limit": 2, "max_new_tokens": 4}],
            }
            if include_gate
            else {}
        ),
    }
    if unpadded_batched_decode is not None:
        rl_cfg["unpadded_batched_decode"] = unpadded_batched_decode
    if use_cuda_graphs is not None:
        rl_cfg["use_cuda_graphs"] = use_cuda_graphs
    if static_cache_max_len is not None:
        rl_cfg["static_cache_max_len"] = static_cache_max_len
    return {
        "seed": 11,
        "stage": "u2_rl_cg_unit",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 11}},
        "loop": {
            "enabled": True,
            "prelude_end": 4,
            "core_end": 12,
            "num_passes": 2,
            "target_virtual_layers": 24,
            "kv_share": True,
            "gate_init": -2.0,
            "gate_mode": "softplus_floor",
            "gate_floor_start": 0.02,
            "gate_floor_end": 0.02,
            "checkpoint": False,
            "train_pass_probs": [0.0, 1.0],
        },
        "train": {
            "steps": 2,
            "ckpt_every": 10,
            "train_loop_adapters": True,
            "trainable": [],
            "allowed_groups": ["loop_adapters"],
            "optim": {"lr": 2.0e-5, "fused": False, "impl": "builtin", "warmup_steps": 1},
        },
        "rl": rl_cfg,
    }


def test_grpo_trainer_cudagraph_wiring_eval_mode_rollback_and_u2_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Default wiring: unpadded_batched_decode=True, use_cuda_graphs follows QLOOP_W3_CUDA_GRAPHS when None
    monkeypatch.delenv("QLOOP_W3_CUDA_GRAPHS", raising=False)
    rd_default = str(tmp_path / "rl_default")
    setup_run(rd_default, level=1)
    tr_default = GRPOTrainer(_rl_cudagraph_toy_cfg(), rd_default)
    try:
        assert tr_default.gen.unpadded_batched_decode is True
        assert tr_default.gen.use_cuda_graphs is False
        assert tr_default.gen.static_cache_max_len is None
    finally:
        tr_default.pool.shutdown(wait=False)

    monkeypatch.setenv("QLOOP_W3_CUDA_GRAPHS", "1")
    rd_env = str(tmp_path / "rl_env")
    setup_run(rd_env, level=1)
    tr_env = GRPOTrainer(_rl_cudagraph_toy_cfg(), rd_env)
    try:
        assert tr_env.gen.unpadded_batched_decode is True
        assert tr_env.gen.use_cuda_graphs is True
    finally:
        tr_env.pool.shutdown(wait=False)

    monkeypatch.setenv("QLOOP_W3_CUDA_GRAPHS", "0")
    rd_true = str(tmp_path / "rl_explicit_true")
    setup_run(rd_true, level=1)
    tr_true = GRPOTrainer(_rl_cudagraph_toy_cfg(use_cuda_graphs=True, static_cache_max_len=512), rd_true)
    try:
        assert tr_true.gen.unpadded_batched_decode is True
        assert tr_true.gen.use_cuda_graphs is True
        assert tr_true.gen.static_cache_max_len == 512
    finally:
        tr_true.pool.shutdown(wait=False)
    monkeypatch.setenv("QLOOP_W3_CUDA_GRAPHS", "1")

    # 2. Explicit overrides wire cleanly into self.gen
    rd_explicit = str(tmp_path / "rl_explicit")
    setup_run(rd_explicit, level=1)
    tr_exp = GRPOTrainer(
        _rl_cudagraph_toy_cfg(
            unpadded_batched_decode=False,
            use_cuda_graphs=False,
            static_cache_max_len=256,
            include_gate=True,
        ),
        rd_explicit,
    )
    try:
        assert tr_exp.gen.unpadded_batched_decode is False
        assert tr_exp.gen.use_cuda_graphs is False
        assert tr_exp.gen.static_cache_max_len == 256

        # 3. rollout() explicitly calls model.eval() BEFORE self.gen.generate(...)
        rollout_training_states: list[bool] = []
        fake_outs = [
            [
                GenOut("\\boxed{7}", [20, 21], logprobs=[-0.5, -0.5]),
                GenOut("\\boxed{9}", [30, 31], logprobs=[-0.5, -0.5]),
            ]
        ]

        def _spy_generate(prompts: Any, **_kw: Any) -> list[list[GenOut]]:
            rollout_training_states.append(bool(tr_exp.stack.model.training))
            return fake_outs

        monkeypatch.setattr(tr_exp.gen, "encode_prompt", lambda _p, **_kw: [10, 11])
        monkeypatch.setattr(tr_exp.gen, "generate", _spy_generate)

        tr_exp.stack.model.train()
        assert tr_exp.stack.model.training is True
        tr_exp.rollout()
        assert rollout_training_states == [False], "rollout() must call model.eval() before self.gen.generate()"
        assert tr_exp.stack.model.training is False

        # 4. gate() calls model.eval() BEFORE run_benchmark(...) AND clears CUDA graphs on rollback
        import qloop.eval.runners as runners_mod

        gate_training_states: list[bool] = []
        gate_scores = iter([1.0, 0.0])

        def _fake_run_benchmark(name: str, _gen: Any, **_kw: Any) -> dict[str, Any]:
            gate_training_states.append(bool(tr_exp.stack.model.training))
            return {
                "benchmark": name,
                "depths": {"2": {"mean_score": next(gate_scores), "mean_completion_tokens": 16.0}},
            }

        clear_calls = {"n": 0}
        orig_clear = tr_exp.gen.clear_cuda_graphs

        def _spy_clear() -> None:
            clear_calls["n"] += 1
            orig_clear()

        monkeypatch.setattr(runners_mod, "run_benchmark", _fake_run_benchmark)
        monkeypatch.setattr(tr_exp.gen, "clear_cuda_graphs", _spy_clear)

        tr_exp.stack.model.train()
        g0 = tr_exp.gate()
        assert g0["gate/decision"] == "promoted"
        assert clear_calls["n"] == 0

        tr_exp.step = 1
        tr_exp.stack.model.train()
        g1 = tr_exp.gate()
        assert str(g1["gate/decision"]).startswith("rolled back")
        assert gate_training_states == [False, False], "gate() must call model.eval() before run_benchmark()"
        assert clear_calls["n"] == 1, "gate rollback must invoke self.gen.clear_cuda_graphs() after restore_checkpoint"
    finally:
        tr_exp.pool.shutdown(wait=False)

    # 5. Shipped Stage U2 config (`configs/stages/s4_fuse_a_d2_rl.yaml`) loads cleanly with aligned U1 v2 + W3.3 fields
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "stages" / "s4_fuse_a_d2_rl.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s4_fuse_a_d2_rl.yaml"
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE), "forbidden HBM reference in s4_fuse_a_d2_rl.yaml"

    cfg = load_config(str(cfg_path))
    assert cfg.stage == "s4_fuse_a_d2_rl"
    assert cfg.stage_type == "rl"
    assert list(cfg.loop.bridge_init) == [0.05, 0.80, 0.15]
    assert float(cfg.loop.bridge_anchor_max_start) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_max_end) == pytest.approx(0.40)
    assert float(cfg.loop.bridge_anchor_aux_weight) == pytest.approx(0.05)
    assert float(cfg.loop.gate_init) == pytest.approx(-2.0)
    assert int(cfg.loop.checkpoint_every) == 2
    assert cfg.loop.checkpoint_coda is False
    assert cfg.gdn2.checkpoint_segments is False
    assert int(cfg.gdn2.fla_segment_len) == 0
    qwen_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
    assert LoopSpec.from_dict(cfg.loop.to_dict()).validate(qwen_types) == []
    GDN2Config.from_dict(cfg.gdn2.to_dict()).validate()

    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert int(cfg.train.steps) == 30
    assert int(cfg.train.ckpt_every) == 5
    assert float(cfg.train.optim.lr) == pytest.approx(2.0e-5)
    assert int(cfg.train.optim.warmup_steps) == 5
    assert cfg.train.sha256_frozen_experts is True
    assert list(cfg.train.allowed_groups) == ["loop_adapters"]

    assert cfg.rl.kl_ref_mode == "d1_frozen"
    assert int(cfg.rl.rollout_depth) == 2
    assert float(cfg.rl.kl_coef) == pytest.approx(0.02)
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.adv_norm == "mean"
    assert int(cfg.rl.group_size) == 8
    assert int(cfg.rl.prompts_per_step) == 4
    assert cfg.rl.unpadded_batched_decode is True
    assert cfg.rl.use_cuda_graphs is True
    assert int(cfg.rl.gate.every) == 15
    assert cfg.rl.sirsi.enabled is True
    by_task = {t["name"]: t for t in cfg.rl.tasks}
    assert set(by_task) == {"dapo_math", "supergpqa"}
    assert float(by_task["dapo_math"]["weight"]) == pytest.approx(0.60)
    assert float(by_task["supergpqa"]["weight"]) == pytest.approx(0.40)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real torch.cuda.CUDAGraph capture/replay")
def test_cuda_graph_reflects_inplace_optimizer_step_weight_updates() -> None:
    """Captured `Graph_d2` sees in-place `FusedStepOptimizer.step()` `loop_adapters` updates with ZERO recapture."""
    device = torch.device("cuda")
    model, ctl = _build_perturbed_loop_toy(seed=67, num_passes=2, head_dim=32, dtype=torch.float32, device=device)
    tok = ByteTokenizer()

    for p in model.parameters():
        p.requires_grad_(False)
    named_loop: list[tuple[str, nn.Parameter]] = []
    for n, p in ctl.adapters.named_parameters():
        p.requires_grad_(True)
        named_loop.append((f"loop_adapters.{n}", p))
    assert named_loop, "expected trainable loop_adapters parameters"

    ptrs_before = {n: p.data_ptr() for n, p in named_loop}
    vals_before = {n: p.detach().clone() for n, p in named_loop}

    gen_cg = Generator(
        model,
        tok,
        device,
        ctl,
        batch_size=1,
        unpadded_batched_decode=True,
        use_cuda_graphs=True,
        static_cache_max_len=128,
        eos_token_ids=(),
    )
    gen_eager = Generator(
        model,
        tok,
        device,
        ctl,
        batch_size=1,
        unpadded_batched_decode=True,
        use_cuda_graphs=False,
        eos_token_ids=(),
    )

    prompt = "stage u2 cudagraph inplace weight check"
    n_samples = 4
    max_new = 8

    # 1. Capture Graph_d2 on Generator (B=4, d=2) and verify pre-step parity
    model.eval()
    cg_before = gen_cg.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    eager_before = gen_eager.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    assert gen_cg._last_cuda_graph_used is True
    runner = gen_cg._cuda_graph_runner
    assert runner is not None and runner.capture_count == 1
    slot = next(iter(runner._slots.values()))
    logits_before = slot.static_logits.detach().clone()
    for i in range(n_samples):
        assert cg_before[i].token_ids == eager_before[i].token_ids
        assert cg_before[i].logprobs == pytest.approx(eager_before[i].logprobs, abs=5e-3)

    # 2. Run a real FusedStepOptimizer.step() on loop_adapters (matching s4_fuse_a_d2_rl non-fused AdamW path)
    opt = FusedStepOptimizer.from_config(
        named_loop,
        {
            "lr": 0.25,
            "fused": False,
            "impl": "auto",
            "warmup_steps": 0,
            "total_steps": 10,
            "max_grad_norm": 5.0,
        },
    )
    model.train()
    ctl.set_active_passes(2)
    p_ids = gen_eager.encode_prompt(prompt)
    train_ids = torch.tensor([p_ids + cg_before[0].token_ids], dtype=torch.long, device=device)
    out_tr = model(input_ids=train_ids, use_cache=False)
    loss = F.cross_entropy(
        out_tr.logits[:, :-1].float().reshape(-1, out_tr.logits.shape[-1]),
        train_ids[:, 1:].reshape(-1),
    )
    loss.backward()
    opt_stats = opt.step()
    opt.zero_grad(set_to_none=True)
    ctl.aux_loss()
    model.eval()

    assert opt_stats["optim/stepped_params"] == float(len(named_loop))
    for n, p in named_loop:
        assert p.data_ptr() == ptrs_before[n], f"FusedStepOptimizer must update {n} IN-PLACE"
    moved = [n for n, p in named_loop if not torch.equal(p, vals_before[n])]
    assert len(moved) == len(named_loop), f"expected all loop_adapters params to move, moved={len(moved)}"

    # 3. Replay existing Graph_d2 with ZERO recapture and verify exact parity against fresh eager NEW weights
    cg_after = gen_cg.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    eager_after = gen_eager.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    assert gen_cg._last_cuda_graph_used is True
    assert runner.capture_count == 1, "in-place optimizer step must require ZERO CUDA Graph recapture"
    logits_after_cg = slot.static_logits.detach().clone()

    for i in range(n_samples):
        assert cg_after[i].token_ids == eager_after[i].token_ids
        assert cg_after[i].logprobs == pytest.approx(eager_after[i].logprobs, abs=5e-3)

    # Confirm captured graph genuinely reflected NEW weights (not stale pre-step weights)
    assert cg_after[0].token_ids != cg_before[0].token_ids
    assert float((logits_after_cg - logits_before).abs().max().item()) > 1e-2

    # Direct full-vocab last-step logits parity vs fresh eager forward with NEW weights
    full_seq = p_ids + eager_after[0].token_ids[:-1]
    with torch.no_grad():
        ctl.set_active_passes(2)
        eager_logits_last = model(
            input_ids=torch.tensor([full_seq], dtype=torch.long, device=device), use_cache=False
        ).logits[0, -1].float()
    assert torch.allclose(logits_after_cg[0].float(), eager_logits_last, atol=1e-2, rtol=1e-2), (
        f"post-step CUDAGraph vs fresh eager logits max_abs="
        f"{(logits_after_cg[0].float() - eager_logits_last).abs().max().item():.6f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_survives_kl_init_weights_ref_swap_and_step() -> None:
    """Captured `Graph_d2` survives `kl_ref_mode='init_weights'` ref swap/restore + in-place step (ZERO recapture)."""
    device = torch.device("cuda")
    model, ctl = _build_perturbed_loop_toy(seed=67, num_passes=2, head_dim=32, dtype=torch.float32, device=device)
    tok = ByteTokenizer()

    for p in model.parameters():
        p.requires_grad_(False)
    named_loop: list[tuple[str, nn.Parameter]] = []
    for n, p in ctl.adapters.named_parameters():
        p.requires_grad_(True)
        named_loop.append((f"loop_adapters.{n}", p))
    assert named_loop, "expected trainable loop_adapters parameters"

    ptrs_before = {n: p.data_ptr() for n, p in named_loop}
    vals_before = {n: p.detach().clone() for n, p in named_loop}
    ref_clones = {n: p.detach().clone() for n, p in named_loop}
    ref_ptrs = {n: t.data_ptr() for n, t in ref_clones.items()}
    for n, ptr_before in ptrs_before.items():
        assert ref_ptrs[n] != ptr_before, f"ref clone for {n} must own separate CUDA storage"

    gen_cg = Generator(
        model,
        tok,
        device,
        ctl,
        batch_size=1,
        unpadded_batched_decode=True,
        use_cuda_graphs=True,
        static_cache_max_len=128,
        eos_token_ids=(),
    )
    gen_eager = Generator(
        model,
        tok,
        device,
        ctl,
        batch_size=1,
        unpadded_batched_decode=True,
        use_cuda_graphs=False,
        eos_token_ids=(),
    )

    prompt = "stage u2 v2 cudagraph kl init_weights ref swap check"
    n_samples = 4
    max_new = 8

    # 1. Capture Graph_d2 on Generator (B=4, d=2) and verify pre-step parity
    model.eval()
    cg_before = gen_cg.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    eager_before = gen_eager.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    assert gen_cg._last_cuda_graph_used is True
    runner = gen_cg._cuda_graph_runner
    assert runner is not None and runner.capture_count == 1
    slot = next(iter(runner._slots.values()))
    logits_before = slot.static_logits.detach().clone()
    for i in range(n_samples):
        assert cg_before[i].token_ids == eager_before[i].token_ids
        assert cg_before[i].logprobs == pytest.approx(eager_before[i].logprobs, abs=5e-3)

    # 2. Run exact GRPOTrainer._ref_logprobs init_weights p.data swap/restore + in-place FusedStepOptimizer.step()
    opt = FusedStepOptimizer.from_config(
        named_loop,
        {
            "lr": 0.25,
            "fused": False,
            "impl": "auto",
            "warmup_steps": 0,
            "total_steps": 10,
            "max_grad_norm": 5.0,
        },
    )
    p_ids = gen_eager.encode_prompt(prompt)
    train_ids = torch.tensor([p_ids + cg_before[0].token_ids], dtype=torch.long, device=device)

    kl_vals: list[float] = []
    for _step_idx in range(2):
        model.train()
        ctl.set_active_passes(2)
        out_tr = model(input_ids=train_ids, use_cache=False)
        ce = F.cross_entropy(
            out_tr.logits[:, :-1].float().reshape(-1, out_tr.logits.shape[-1]),
            train_ids[:, 1:].reshape(-1),
        )
        # Exact `_ref_logprobs` init_weights swap/restore pattern
        with torch.no_grad():
            saved: dict[str, torch.Tensor] = {}
            for n, p in named_loop:
                saved[n] = p.data
                p.data = ref_clones[n]
            try:
                for n, p in named_loop:
                    assert p.data_ptr() == ref_ptrs[n]
                ref_logits = model(input_ids=train_ids, use_cache=False).logits.detach()
                ctl.aux_loss()
            finally:
                for n, p in named_loop:
                    p.data = saved[n]
        for n, p in named_loop:
            assert p.data_ptr() == ptrs_before[n], f"ref swap/restore must preserve data_ptr for {n}"

        kl = F.kl_div(
            F.log_softmax(out_tr.logits[:, :-1].float(), dim=-1),
            F.softmax(ref_logits[:, :-1].float(), dim=-1),
            reduction="batchmean",
        )
        kl_vals.append(float(kl.detach().item()))
        loss = ce + 0.01 * kl
        loss.backward()
        opt_stats = opt.step()
        opt.zero_grad(set_to_none=True)
        ctl.aux_loss()
        assert opt_stats["optim/stepped_params"] == float(len(named_loop))
        for n, p in named_loop:
            assert p.data_ptr() == ptrs_before[n], f"FusedStepOptimizer must update {n} IN-PLACE"
            assert ref_clones[n].data_ptr() == ref_ptrs[n]
            assert torch.equal(ref_clones[n], vals_before[n]), f"ref clone {n} must stay immutable"

    model.eval()
    assert kl_vals[0] == pytest.approx(0.0, abs=1e-5)
    assert math.isfinite(kl_vals[1]) and kl_vals[1] > 0.0, f"expected positive KL on step 2, got {kl_vals}"
    moved = [n for n, p in named_loop if not torch.equal(p, ref_clones[n])]
    assert len(moved) == len(named_loop), f"expected all loop_adapters params to move, moved={len(moved)}"

    # 3. Replay existing Graph_d2 with ZERO recapture and verify exact parity against fresh eager NEW weights
    cg_after = gen_cg.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    eager_after = gen_eager.generate(
        [prompt], max_new_tokens=max_new, temperature=0.0, n=n_samples, seed=123, depth=2, return_logprobs=True
    )[0]
    assert gen_cg._last_cuda_graph_used is True
    assert runner.capture_count == 1, "kl init_weights ref swap/restore + step must require ZERO CUDA Graph recapture"
    logits_after_cg = slot.static_logits.detach().clone()

    for i in range(n_samples):
        assert cg_after[i].token_ids == eager_after[i].token_ids
        assert cg_after[i].logprobs == pytest.approx(eager_after[i].logprobs, abs=5e-3)

    # Confirm captured graph genuinely reflected NEW weights (not stale pre-step or ref_clone weights)
    assert cg_after[0].token_ids != cg_before[0].token_ids
    assert float((logits_after_cg - logits_before).abs().max().item()) > 1e-2

    # Direct full-vocab last-step logits parity vs fresh eager forward with NEW weights
    full_seq = p_ids + eager_after[0].token_ids[:-1]
    with torch.no_grad():
        ctl.set_active_passes(2)
        eager_logits_last = model(
            input_ids=torch.tensor([full_seq], dtype=torch.long, device=device), use_cache=False
        ).logits[0, -1].float()
    assert torch.allclose(logits_after_cg[0].float(), eager_logits_last, atol=1e-2, rtol=1e-2), (
        f"post-step CUDAGraph vs fresh eager logits max_abs="
        f"{(logits_after_cg[0].float() - eager_logits_last).abs().max().item():.6f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_decode_with_hot_expert_deltas_and_live_inplace_updates() -> None:
    """Real `CUDAGraphDecodeRunner` capture + replay on `d=2` looped MoE + `HotExpertDeltas(rank=8, alpha=16)`.

    Verifies:
      1. Capture succeeds with zero `cudaErrorStreamCaptureUnsupported`,
      2. Replay output matches eager decode (`<1e-4`),
      3. In-place delta updates (`p.data.add_()` and `FusedStepOptimizer.step()`) are reflected
         IMMEDIATELY on replay with ZERO recapture (`capture_count == 1`).
    """
    from qloop.eval.generate import _has_cudagraph_unsafe_hot_deltas, _has_mounted_hot_deltas
    from qloop.model.experts import attach_hot_expert_deltas

    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        model, ctl = _build_perturbed_loop_toy(seed=73, num_passes=2, head_dim=32, dtype=torch.float32, device=device)
        tok = ByteTokenizer()

        hot = {2: [0, 1, 2, 3], 3: [0, 2, 4, 6], 4: [1, 3, 5, 7]}
        deltas = attach_hot_expert_deltas(model, hot, rank=8, alpha=16.0, dtype=torch.float32)
        assert deltas.scale == pytest.approx(2.0)
        assert deltas.cudagraph_safe_decode is True
        assert _has_mounted_hot_deltas(model) is True
        assert _has_cudagraph_unsafe_hot_deltas(model) is False

        gen_init = torch.Generator(device=device).manual_seed(901)
        with torch.no_grad():
            for p in deltas.parameters():
                p.add_(torch.randn(p.shape, generator=gen_init, device=device, dtype=p.dtype) * 0.25)

        for p in model.parameters():
            p.requires_grad_(False)
        named_deltas: list[tuple[str, nn.Parameter]] = []
        for n, p in deltas.named_parameters():
            p.requires_grad_(True)
            named_deltas.append((f"expert_deltas.{n}", p))
        assert named_deltas
        ptrs_before = {n: p.data_ptr() for n, p in named_deltas}

        # ---------------------------------------------------------------- 1. Direct CUDAGraphDecodeRunner test
        model.eval()
        ctl.set_active_passes(2)
        prompt_ids = torch.tensor(
            [
                [10, 22, 35, 44, 51, 63, 72, 81],
                [14, 29, 31, 47, 58, 66, 70, 88],
            ],
            dtype=torch.long,
            device=device,
        )
        decode_steps = [
            torch.tensor([[19], [27]], dtype=torch.long, device=device),
            torch.tensor([[33], [41]], dtype=torch.long, device=device),
            torch.tensor([[52], [60]], dtype=torch.long, device=device),
            torch.tensor([[77], [15]], dtype=torch.long, device=device),
        ]
        batch_size, prompt_len = int(prompt_ids.shape[0]), int(prompt_ids.shape[1])

        runner = CUDAGraphDecodeRunner(model.model, model.lm_head)
        with torch.no_grad():
            pre_cg = model(input_ids=prompt_ids, use_cache=True)
            pre_eager = model(input_ids=prompt_ids, use_cache=True)
            # Clear both caches right before prepare_prefill so _capture_slot proves cold-start warmup
            deltas.clear_static_cache()
            deltas._is_probs.clear()
            assert deltas._static_base_cache == {}
            assert deltas._is_probs == {}
            slot = runner.prepare_prefill(
                pre_cg.past_key_values,
                prompt_len,
                depth=2,
                batch_size=batch_size,
                max_cache_len=64,
                kv_mode="native",
                model=model,
            )
            assert slot is not None, "CUDAGraph capture must succeed with HotExpertDeltas mounted"
            assert runner.capture_count == 1
            assert len(deltas._static_base_cache) == len(hot)
            assert len(deltas._is_probs) == len(hot)

            eager_cache = pre_eager.past_key_values
            cg_logits_before: list[torch.Tensor] = []
            for step_idx, step_tok in enumerate(decode_steps):
                lg_cg = runner.replay_step(slot, step_tok, prompt_len + step_idx, model=model).detach().clone()
                out_ea = model(input_ids=step_tok, past_key_values=eager_cache, use_cache=True)
                eager_cache = out_ea.past_key_values
                lg_ea = out_ea.logits.detach()
                max_diff = float((lg_cg - lg_ea).abs().max().item())
                assert max_diff < 1e-4, f"pre-update CUDAGraph vs eager mismatch at step {step_idx}: {max_diff:.3e}"
                cg_logits_before.append(lg_cg)

        # ---------------------------------------------------------------- 2. In-place p.data.add_() without recapture
        gen_upd = torch.Generator(device=device).manual_seed(902)
        with torch.no_grad():
            for _n, p in named_deltas:
                p.data.add_(torch.randn(p.shape, generator=gen_upd, device=device, dtype=p.dtype) * 0.35)
        for n, p in named_deltas:
            assert p.data_ptr() == ptrs_before[n], f"in-place update must preserve data_ptr for {n}"

        with torch.no_grad():
            pre_cg2 = model(input_ids=prompt_ids, use_cache=True)
            pre_eager2 = model(input_ids=prompt_ids, use_cache=True)
            slot2 = runner.prepare_prefill(
                pre_cg2.past_key_values,
                prompt_len,
                depth=2,
                batch_size=batch_size,
                max_cache_len=64,
                kv_mode="native",
                model=model,
            )
            assert slot2 is slot
            assert runner.capture_count == 1, "in-place HotExpertDeltas update must require ZERO recapture"

            eager_cache2 = pre_eager2.past_key_values
            max_delta_moved = 0.0
            for step_idx, step_tok in enumerate(decode_steps):
                lg_cg2 = runner.replay_step(slot2, step_tok, prompt_len + step_idx, model=model).detach().clone()
                out_ea2 = model(input_ids=step_tok, past_key_values=eager_cache2, use_cache=True)
                eager_cache2 = out_ea2.past_key_values
                lg_ea2 = out_ea2.logits.detach()
                max_diff = float((lg_cg2 - lg_ea2).abs().max().item())
                assert max_diff < 1e-4, f"post-update CUDAGraph vs eager mismatch at step {step_idx}: {max_diff:.3e}"
                max_delta_moved = max(max_delta_moved, float((lg_cg2 - cg_logits_before[step_idx]).abs().max().item()))
            assert max_delta_moved > 1e-2, f"captured graph did not reflect new delta weights (moved={max_delta_moved})"

        # ---------------------------------------------------------------- 3. Generator + FusedStepOptimizer.step() E2E
        gen_cg = Generator(
            model,
            tok,
            device,
            ctl,
            batch_size=1,
            unpadded_batched_decode=True,
            use_cuda_graphs=True,
            static_cache_max_len=128,
            eos_token_ids=(),
        )
        gen_eager = Generator(
            model,
            tok,
            device,
            ctl,
            batch_size=1,
            unpadded_batched_decode=True,
            use_cuda_graphs=False,
            eos_token_ids=(),
        )
        prompt = "stage u6b hot expert deltas cudagraph test"
        out_cg_before = gen_cg.generate(
            [prompt], max_new_tokens=6, temperature=0.0, n=4, seed=123, depth=2, return_logprobs=True
        )[0]
        out_ea_before = gen_eager.generate(
            [prompt], max_new_tokens=6, temperature=0.0, n=4, seed=123, depth=2, return_logprobs=True
        )[0]
        assert gen_cg._last_cuda_graph_used is True
        g_runner = gen_cg._cuda_graph_runner
        assert g_runner is not None and g_runner.capture_count == 1
        g_slot = next(iter(g_runner._slots.values()))
        g_logits_before = g_slot.static_logits.detach().clone()
        for i in range(4):
            assert out_cg_before[i].token_ids == out_ea_before[i].token_ids
            assert out_cg_before[i].logprobs == pytest.approx(out_ea_before[i].logprobs, abs=1e-4)

        opt = FusedStepOptimizer.from_config(
            named_deltas,
            {
                "lr": 0.25,
                "fused": False,
                "impl": "auto",
                "warmup_steps": 0,
                "total_steps": 10,
                "max_grad_norm": 5.0,
            },
        )
        model.train()
        ctl.set_active_passes(2)
        p_ids = gen_eager.encode_prompt(prompt)
        train_ids = torch.tensor([p_ids + out_cg_before[0].token_ids], dtype=torch.long, device=device)
        out_tr = model(input_ids=train_ids, use_cache=False)
        loss = F.cross_entropy(
            out_tr.logits[:, :-1].float().reshape(-1, out_tr.logits.shape[-1]),
            train_ids[:, 1:].reshape(-1),
        )
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ctl.aux_loss()
        model.eval()
        for n, p in named_deltas:
            assert p.data_ptr() == ptrs_before[n], f"FusedStepOptimizer must update {n} IN-PLACE"

        out_cg_after = gen_cg.generate(
            [prompt], max_new_tokens=6, temperature=0.0, n=4, seed=123, depth=2, return_logprobs=True
        )[0]
        out_ea_after = gen_eager.generate(
            [prompt], max_new_tokens=6, temperature=0.0, n=4, seed=123, depth=2, return_logprobs=True
        )[0]
        assert gen_cg._last_cuda_graph_used is True
        assert g_runner.capture_count == 1, "FusedStepOptimizer step on HotExpertDeltas must require ZERO recapture"
        g_logits_after = g_slot.static_logits.detach().clone()
        assert float((g_logits_after - g_logits_before).abs().max().item()) > 1e-3
        for i in range(4):
            assert out_cg_after[i].token_ids == out_ea_after[i].token_ids
            assert out_cg_after[i].logprobs == pytest.approx(out_ea_after[i].logprobs, abs=1e-4)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
