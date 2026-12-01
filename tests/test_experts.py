"""ESFT primitives on the structurally faithful toy: router scan, hot-expert deltas, freezing."""
from __future__ import annotations

import copy

import pytest
import torch

from qloop.model.experts import (
    ExpertStats,
    HotExpertDeltas,
    attach_hot_expert_deltas,
    freeze_all_but,
    parse_router_output,
    scan_router_affinity,
)
from qloop.model.loop import apply_loop
from qloop.model.toy import build_toy

TOY_SPEC = {"prelude_end": 4, "core_end": 12, "num_passes": 2, "target_virtual_layers": 24}
HOT = {0: [1, 3], 5: [0, 2, 7], 6: list(range(8)), 9: [4, 5], 13: [6]}


def _ids(b=2, t=12, seed=1, vocab=97):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, t), generator=g)


def _randomize(params, scale=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def _merge_into_copy(ref, deltas):
    """Reference: add dense deltas directly into a pristine copy's fused base tensors."""
    with torch.no_grad():
        for layer, experts in deltas.hot.items():
            ex = ref.model.layers[layer].mlp.experts
            for e in experts:
                dgu, ddn = deltas.delta_weights(layer, e)
                ex.gate_up_proj[e] += dgu
                ex.down_proj[e] += ddn


@pytest.mark.parametrize("rank", [0, 2])
def test_zero_init_is_bit_identical(rank):
    model = build_toy()
    ids = _ids()
    ref = model(ids).logits
    deltas = attach_hot_expert_deltas(model, HOT, rank=rank)
    assert any(n.startswith("model.expert_deltas.") for n, _ in model.named_parameters())
    assert torch.equal(model(ids).logits, ref)
    deltas.detach()
    assert torch.equal(model(ids).logits, ref)


@pytest.mark.parametrize("rank", [0, 3])
def test_delta_equals_merged_weights(rank):
    base = build_toy().double()
    ref = copy.deepcopy(base)
    ids = _ids(t=16)
    deltas = HotExpertDeltas(base, HOT, rank=rank).attach()
    _randomize(deltas.parameters())
    out = base(ids).logits
    _merge_into_copy(ref, deltas)
    want = ref(ids).logits
    assert not torch.allclose(out, build_toy().double()(ids).logits)  # deltas really change the output
    torch.testing.assert_close(out, want, rtol=1e-10, atol=1e-10)
    # export path: merge into the base, deltas reset -> same function without the hooks
    deltas.merge_into_base_()
    for n, p in deltas.named_parameters():
        if rank == 0 or n.split(".")[-2].endswith("_B"):
            assert float(p.detach().abs().max()) == 0, n
    deltas.detach()
    torch.testing.assert_close(base(ids).logits, want, rtol=1e-10, atol=1e-10)


def test_delta_correct_under_loop_and_grads_accumulate_over_passes():
    base = build_toy().double()
    ref = copy.deepcopy(base)
    ids = _ids(t=10)
    hot = {5: list(range(8)), 8: [0, 1, 2], 2: [3], 14: [1]}  # core (run twice) + prelude + coda
    deltas = HotExpertDeltas(base, hot).attach()
    _randomize(deltas.parameters(), scale=0.2)
    _merge_into_copy(ref, deltas)
    ctl_a, ctl_b = apply_loop(base, TOY_SPEC), apply_loop(ref, TOY_SPEC)
    _randomize(ctl_a.trainable_parameters(), scale=0.5, seed=11)
    _randomize(ctl_b.trainable_parameters(), scale=0.5, seed=11)
    out_a, out_b = base(ids).logits, ref(ids).logits
    torch.testing.assert_close(out_a, out_b, rtol=1e-10, atol=1e-10)
    # gradient wrt delta == gradient wrt the merged fused slice (both passes contribute)
    out_a.square().mean().backward()
    out_b.square().mean().backward()
    n_checked = 0
    for layer, experts in hot.items():
        ex = ctl_b._orig["layers"][layer].mlp.experts  # physical layer of the wrapped reference
        for e in experts:
            ld = deltas.deltas[f"L{layer}"]
            if ld.gate_up[str(e)].grad is None:  # expert not routed to in this batch
                assert float(ex.gate_up_proj.grad[e].abs().max()) == 0
                continue
            torch.testing.assert_close(ld.gate_up[str(e)].grad, ex.gate_up_proj.grad[e], rtol=1e-9, atol=1e-12)
            torch.testing.assert_close(ld.down[str(e)].grad, ex.down_proj.grad[e], rtol=1e-9, atol=1e-12)
            n_checked += 1
    assert n_checked >= 6


def test_delta_grads_with_activation_checkpointing():
    """Non-reentrant checkpoint recompute re-runs the hooks; grads must match the plain run."""
    grads = []
    for ckpt in (False, True):
        model = build_toy().double()
        deltas = HotExpertDeltas(model, {6: list(range(8)), 1: [0, 1]}).attach()
        _randomize(deltas.parameters(), scale=0.2)
        ctl = apply_loop(model, dict(TOY_SPEC, checkpoint=ckpt))
        _randomize(ctl.trainable_parameters(), scale=0.5, seed=11)
        model.train()
        model(_ids(t=8)).logits.square().mean().backward()
        grads.append({n: p.grad.clone() for n, p in deltas.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) >= 8
    for n in grads[0]:
        torch.testing.assert_close(grads[1][n], grads[0][n], rtol=1e-10, atol=1e-13)


def test_routing_is_recomputed_per_call():
    """Same physical MoE called twice with different inputs must use each call's own routing."""
    model = build_toy().double()
    ref = copy.deepcopy(model)  # copy BEFORE attaching (deepcopy would clone the hooks)
    deltas = HotExpertDeltas(model, {3: list(range(8))}).attach()
    _randomize(deltas.parameters())
    mlp = model.model.layers[3].mlp
    x1, x2 = torch.randn(1, 5, 32, dtype=torch.float64), torch.randn(1, 7, 32, dtype=torch.float64)
    y1, y2 = mlp(x1), mlp(x2)
    deltas.detach()
    _merge_into_copy(ref, deltas)
    torch.testing.assert_close(y1, ref.model.layers[3].mlp(x1), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(y2, ref.model.layers[3].mlp(x2), rtol=1e-10, atol=1e-10)


def test_compact_state_roundtrip():
    model = build_toy()
    d1 = HotExpertDeltas(model, HOT, rank=2)
    _randomize(d1.parameters())
    sd = d1.state_dict_compact()
    assert (5, 7) in sd["deltas"] and set(sd["deltas"][(5, 7)]) == {"gate_up_A", "gate_up_B", "down_A", "down_B"}
    d2 = HotExpertDeltas(model, HOT, rank=2)
    assert d2.load_compact(sd) == sorted((layer, e) for layer, es in HOT.items() for e in es)
    for (n1, p1), (n2, p2) in zip(d1.named_parameters(), d2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    with pytest.raises(AssertionError, match="rank mismatch"):
        HotExpertDeltas(model, HOT, rank=0).load_compact(sd)


def test_parse_router_output_hf5_tuple():
    logits = torch.randn(6, 8)
    probs = torch.softmax(logits, -1)
    w, idx = probs.topk(2, -1)
    w = w / w.sum(-1, keepdim=True)
    r = parse_router_output((probs, w, idx), 8, 2, True)
    assert torch.equal(r.top_idx, idx) and torch.equal(r.top_w, w) and torch.allclose(r.probs, probs)
    r2 = parse_router_output(logits, 8, 2, True)
    assert torch.equal(r2.top_idx, idx) and torch.allclose(r2.top_w, w)


def test_affinity_scan_sums_and_selection(tmp_path):
    model = build_toy()
    batches = [_ids(seed=1), _ids(seed=2)]
    st = scan_router_affinity(model, batches)
    assert st.layers() == list(range(16)) and all(st.passes(i) == [0] for i in range(16))
    ntok = 2 * 2 * 12
    for layer in st.layers():
        k = (layer, 0)
        assert st.tokens[k] == ntok
        assert abs(float(st.prob_mass[k].sum()) - ntok) < 1e-4
        assert abs(float(st.gate_mass[k].sum()) - ntok) < 1e-4  # norm_topk_prob (fp32 router)
        assert int(st.counts[k].sum()) == ntok * 2
    hot = st.select_hot(fraction=0.25)
    assert all(len(v) == 2 for v in hot.values()) and set(hot) == set(range(16))
    by_mass = st.select_hot(mass=0.5, by="prob")
    for layer, sel in by_mass.items():
        s = st.score(layer, "prob")
        assert float(s[sel].sum() / s.sum()) >= 0.5 - 1e-9
    top1 = st.select_hot(per_layer_k={3: 1}, by="count")
    assert set(top1) == {3} and int(st.counts[(3, 0)][top1[3][0]]) == int(st.counts[(3, 0)].max())
    summ = st.log_summary()
    assert 0 < summ[0]["entropy_norm"] <= 1
    path = str(tmp_path / "stats.json")
    st.to_json(path)
    st2 = ExpertStats.from_json(path)
    assert st2.select_hot(fraction=0.25) == hot
    assert ExpertStats.from_json(st.to_json()).tokens == st.tokens


def test_affinity_scan_on_loop_records_per_pass():
    model = build_toy()
    ctl = apply_loop(model, TOY_SPEC)
    st = scan_router_affinity(model, [_ids()])
    assert st.passes(0) == [0] and st.passes(15) == [0]
    assert st.passes(4) == [1, 2] and st.passes(11) == [1, 2]
    for r in (1, 2):
        assert int(st.counts[(6, r)].sum()) == 2 * 12 * 2
    # gates are zero at init but pass-2 routers see the bridged input -> stats exist per pass
    union = st.select_hot(per_layer_k=2, per_pass="union")
    p1 = st.select_hot(per_layer_k=2, per_pass="pass1")
    assert all(set(p1[i]) <= set(union[i]) for i in p1)
    assert all(len(p1[i]) == 2 for i in p1)
    assert "pass12_hot_jaccard" in st.summary()[6]
    ctl.unwrap()


def test_freeze_all_but_report_and_guards():
    model = build_toy()
    ctl = apply_loop(model, TOY_SPEC)
    deltas = HotExpertDeltas(model, HOT)
    rep = freeze_all_but(model, [r"loop_adapters\.", r"mlp\.gate\.weight$"],
                         extra_params=deltas.named_parameters(prefix="expert_deltas"),
                         allowed_groups={"loop_adapters", "router", "expert_deltas"})
    assert rep.groups["expert_deltas"]["trainable"] == sum(p.numel() for p in deltas.parameters())
    assert rep.groups["router"]["trainable"] == 16 * 8 * 32
    assert rep.groups["expert_base"]["trainable"] == 0 and rep.groups["attention"]["trainable"] == 0
    assert rep.groups["norms"]["frozen"] > 0 and rep.groups["deltanet"]["frozen"] > 0
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in ctl.trainable_parameters()} | {
        id(layer.mlp.gate.weight) for layer in ctl._orig["layers"]}
    assert all(p.requires_grad for p in deltas.parameters())
    with pytest.raises(AssertionError, match="forbidden"):
        freeze_all_but(model, [r"experts\.gate_up_proj"])
    with pytest.raises(AssertionError, match="matched no parameter"):
        freeze_all_but(model, [r"no_such_param"])
    with pytest.raises(AssertionError, match="unexpected trainable"):
        freeze_all_but(model, [r"shared_expert\."], allowed_groups={"router"})


# ============================================================================
# Activation-checkpoint (`use_reentrant=False`) discrete-routing replay tests
# ============================================================================


def _patch_fixed_shape_base_experts(model: torch.nn.Module) -> None:
    """Replace `ToyExperts.forward` with mathematically identical dense fixed-shape dispatch.

    Mirrors Blackwell `quant_autograd.py`'s fixed-shape custom autograd Function (zero `.nonzero()`
    branching in the base experts), isolating `HotExpertDeltas._delta()`'s `.nonzero()` dispatch
    as the sole routing-dependent control flow under `use_reentrant=False` recomputation.
    Does not touch any parameters or buffers, preserving `sha256_frozen_experts` verbatim.
    """
    import types

    def _dense_forward(self, x, top_idx, top_w):
        w_dense = x.new_zeros(x.shape[0], self.num_experts)
        w_dense.scatter_add_(1, top_idx, top_w.to(x.dtype))
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            out = out + self.expert_forward(x, e) * w_dense[:, e : e + 1]
        return out

    for layer in model.model.layers:
        inner = getattr(layer, "inner", layer)
        exp = inner.mlp.experts
        exp.forward = types.MethodType(_dense_forward, exp)


def _calibrate_tie_router(
    gate: torch.nn.Module,
    x_anchor: torch.Tensor,
    *,
    hot_expert: int = 0,
    cold_expert: int = 2,
    always_expert: int = 1,
    margin: float = 5e-14,
) -> None:
    """Place token 0's `dim 0` logit right above an exact tie between `hot_expert` and `cold_expert`.

    At `x_anchor[0, 0]`, `hot_expert` beats `cold_expert` by `+margin`; a backward recomputation
    jitter of `-2 * margin` on `dim 0` pushes `hot_expert` below `cold_expert`, flipping `top_idx`.
    """
    w = gate.weight
    with torch.no_grad():
        w.zero_()
        # Make `always_expert` clear rank-1 winner via dim 1; put `hot_expert` & `cold_expert` in tie on dim 0.
        # Choose a non-zero baseline on dim 1 so `always_expert` always wins slot 0 regardless of dim-0 jitter.
        anchor_d0 = float(x_anchor[0, 0].item())
        anchor_d1 = float(x_anchor[0, 1].item())
        sign_d1 = 1.0 if anchor_d1 >= 0.0 else -1.0
        w[always_expert, 1] = sign_d1 * 4.0
        # For `hot_expert` vs `cold_expert`:
        #   logit(hot) - logit(cold) = (w[hot, 0] - w[cold, 0]) * x0 + (w[hot, 2] - w[cold, 2]) * x2
        # Set w[hot, 0] = +0.5, w[cold, 0] = -0.5 -> diff from dim 0 is +1.0 * x0.
        # Cancel anchor_d0 using dim 2 so at x_anchor: logit(hot) - logit(cold) == +margin!
        anchor_d2 = float(x_anchor[0, 2].item())
        assert abs(anchor_d2) > 1e-3, "dim 2 must be non-zero to set tie offset cleanly"
        w[hot_expert, 0] = 0.5
        w[cold_expert, 0] = -0.5
        offset = (margin - anchor_d0) / anchor_d2
        w[hot_expert, 2] = 0.5 * offset
        w[cold_expert, 2] = -0.5 * offset
        # Push remaining experts strongly negative via dim 1
        for e in range(w.shape[0]):
            if e not in (always_expert, hot_expert, cold_expert):
                w[e, 1] = -sign_d1 * 4.0


@pytest.mark.parametrize("rank", [0, 16])
@pytest.mark.parametrize("trainable_router", [False, True])
def test_hot_deltas_standalone_checkpoint_replay_jitter_and_float64_grad_parity(
    rank: int,
    trainable_router: bool,
) -> None:
    from torch.utils.checkpoint import CheckpointError, checkpoint

    from qloop.model.experts import _in_backward
    from qloop.model.loop import sha256_frozen_experts

    torch.manual_seed(1234)
    model = build_toy(seed=7).double()
    _patch_fixed_shape_base_experts(model)
    for p in model.parameters():
        p.requires_grad_(False)
    sha_before = sha256_frozen_experts(model, include_shared=False)

    layer_idx = 5
    mlp = model.model.layers[layer_idx].mlp
    if trainable_router:
        mlp.gate.weight.requires_grad_(True)

    # Construct input with token 0 strictly calibrated on the tie boundary, and remaining tokens away from it.
    gen = torch.Generator().manual_seed(99)
    x_base = torch.randn(1, 6, 32, generator=gen, dtype=torch.float64) * 0.25
    with torch.no_grad():
        x_base[0, 0, 0] = 0.2
        x_base[0, 0, 1] = 0.8
        x_base[0, 0, 2] = 0.5
        # Non-boundary tokens clearly avoid hot expert 0 (`x[..., 0] < -0.5`) so token 0 is the ONLY token
        # routed to hot expert 0 -> flipping token 0 changes `tok.numel()` from 1 to 0!
        x_base[0, 1:, 0] = -0.5
        x_base[0, 1:, 1] = 0.8
        x_base[0, 1:, 2] = 0.5

    _calibrate_tie_router(mlp.gate, x_base[0], hot_expert=0, cold_expert=2, always_expert=1, margin=5e-14)

    # Confirm forward routes token 0 to hot expert 0 and jitter flips it to cold expert 2
    jitter = torch.zeros(32, dtype=torch.float64)
    jitter[0] = -1e-13
    with torch.no_grad():
        r_fwd = parse_router_output(mlp.gate(x_base.reshape(-1, 32)), 8, 2, True)
        r_jit = parse_router_output(mlp.gate((x_base + jitter).reshape(-1, 32)), 8, 2, True)
        assert int((r_fwd.top_idx == 0).sum().item()) == 1
        assert int((r_jit.top_idx == 0).sum().item()) == 0
        base_out = mlp(x_base).detach().clone()

    # 1. Attach HotExpertDeltas -> verify Step-0 exact bit-identity, SHA invariance, & clean state_dict
    deltas = attach_hot_expert_deltas(model, {layer_idx: [0, 3]}, rank=rank, dtype=torch.float64)
    for p in deltas.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        assert torch.equal(mlp(x_base), base_out)
    assert sha256_frozen_experts(model, include_shared=False) == sha_before
    assert not any(k.startswith("_") or "ckpt" in k or "pending" in k for k in deltas.state_dict())
    assert set(deltas.state_dict_compact()) == {"meta", "deltas"}

    # Perturb deltas so both A/B (or full-rank) carry active signal and router/x gradients depend on deltas
    _randomize(deltas.parameters(), scale=0.25, seed=17 + rank)
    assert sha256_frozen_experts(model, include_shared=False) == sha_before

    # 2. Uncheckpointed zero-jitter reference in float64
    x_ref = x_base.clone().requires_grad_(True)
    out_ref = mlp(x_ref)
    assert not deltas._ckpt_route_stack
    out_ref.square().mean().backward()
    ref_x_grad = x_ref.grad.detach().clone()
    ref_gate_grad = mlp.gate.weight.grad.detach().clone() if trainable_router else None
    ref_delta_grads = {n: p.grad.detach().clone() for n, p in deltas.named_parameters() if p.grad is not None}
    assert ref_delta_grads, "expected non-empty delta gradients"
    model.zero_grad(set_to_none=True)

    # 3. Checkpointed replay (zero jitter): exact `< 1e-12` float64 gradient parity on x, gate, AND deltas!
    x_exact = x_base.clone().requires_grad_(True)
    out_exact = checkpoint(mlp, x_exact, use_reentrant=False)
    assert torch.equal(out_exact.detach(), out_ref.detach())
    assert len(deltas._ckpt_route_stack.get(layer_idx, ())) == 1
    out_exact.square().mean().backward()
    assert not deltas._ckpt_route_stack and not deltas._pending
    assert x_exact.grad is not None
    assert float((x_exact.grad - ref_x_grad).abs().max().item()) < 1e-12
    if trainable_router:
        assert ref_gate_grad is not None and mlp.gate.weight.grad is not None
        assert float((mlp.gate.weight.grad - ref_gate_grad).abs().max().item()) < 1e-12
    for name, ref_g in ref_delta_grads.items():
        got_g = dict(deltas.named_parameters())[name].grad
        assert got_g is not None, f"missing grad for {name}"
        assert float((got_g - ref_g).abs().max().item()) < 1e-12, f"grad mismatch on {name}"
    model.zero_grad(set_to_none=True)

    # 4. Negative control: clearing `_ckpt_route_stack` before backward MUST raise `CheckpointError` under jitter!
    recompute_hits = {"n": 0}

    def _ckpt_mlp_with_jitter(x_in: torch.Tensor) -> torch.Tensor:
        if _in_backward():
            recompute_hits["n"] += 1
            x_in = x_in + jitter.to(device=x_in.device, dtype=x_in.dtype)
        return mlp(x_in)

    x_neg = x_base.clone().requires_grad_(True)
    out_neg = checkpoint(_ckpt_mlp_with_jitter, x_neg, use_reentrant=False)
    assert len(deltas._ckpt_route_stack.get(layer_idx, ())) == 1
    deltas.clear_checkpoint_cache()
    assert not deltas._ckpt_route_stack and not deltas._pending
    with pytest.raises(CheckpointError):
        out_neg.square().mean().backward()
    assert recompute_hits["n"] == 1
    model.zero_grad(set_to_none=True)

    # 5. Replay enabled under boundary-flipping jitter: ZERO CheckpointError, stack drained, delta grads `< 1e-12`!
    recompute_hits["n"] = 0
    x_ckpt = x_base.clone().requires_grad_(True)
    out_ckpt = checkpoint(_ckpt_mlp_with_jitter, x_ckpt, use_reentrant=False)
    assert torch.equal(out_ckpt.detach(), out_ref.detach())
    assert len(deltas._ckpt_route_stack.get(layer_idx, ())) == 1

    out_ckpt.square().mean().backward()
    assert recompute_hits["n"] == 1
    assert not deltas._ckpt_route_stack, "_ckpt_route_stack must be empty after backward"
    assert not deltas._pending, "_pending must be empty after backward"

    assert x_ckpt.grad is not None and torch.isfinite(x_ckpt.grad).all()
    assert float((x_ckpt.grad[:, 1:] - ref_x_grad[:, 1:]).abs().max().item()) < 1e-12
    if trainable_router:
        assert mlp.gate.weight.grad is not None and torch.isfinite(mlp.gate.weight.grad).all()
    for name, ref_g in ref_delta_grads.items():
        got_g = dict(deltas.named_parameters())[name].grad
        assert got_g is not None, f"missing grad for {name}"
        assert float((got_g - ref_g).abs().max().item()) < 1e-12, f"grad mismatch on {name}"

    # 6. `_load_from_state_dict()` and `detach()` clear cached checkpoint routes cleanly
    _ = checkpoint(_ckpt_mlp_with_jitter, x_base.clone().requires_grad_(True), use_reentrant=False)
    assert len(deltas._ckpt_route_stack.get(layer_idx, ())) == 1
    deltas.load_state_dict(deltas.state_dict())
    assert not deltas._ckpt_route_stack and not deltas._pending

    _ = checkpoint(_ckpt_mlp_with_jitter, x_base.clone().requires_grad_(True), use_reentrant=False)
    assert len(deltas._ckpt_route_stack.get(layer_idx, ())) == 1
    deltas.detach()
    assert not deltas._ckpt_route_stack and not deltas._pending
    assert sha256_frozen_experts(model, include_shared=False) == sha_before


@pytest.mark.parametrize("return_probs", [False, True])
@pytest.mark.parametrize("norm_topk", [True, False])
def test_hot_deltas_tuple_router_checkpoint_replay_float64_grad_parity(
    return_probs: bool,
    norm_topk: bool,
) -> None:
    """HF>=5 tuple TopKRouter `(logits_or_probs, top_w, top_idx)` replays with `<1e-12` float64 grad parity."""
    from torch.utils.checkpoint import CheckpointError, checkpoint

    from qloop.model.experts import _in_backward

    class _TupleRouter(torch.nn.Module):
        def __init__(self, linear: torch.nn.Linear, top_k: int) -> None:
            super().__init__()
            self.weight = linear.weight
            self.top_k = top_k

        def forward(self, flat: torch.Tensor):
            logits = torch.nn.functional.linear(flat, self.weight)
            probs = torch.softmax(logits, dim=-1)
            tw, ti = probs.topk(self.top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(-1, keepdim=True)
            first = probs if return_probs else logits
            return first, tw, ti

    class _TupleMoe(torch.nn.Module):
        def __init__(self, orig_mlp: torch.nn.Module) -> None:
            super().__init__()
            self.gate = _TupleRouter(orig_mlp.gate, orig_mlp.top_k)
            self.experts = orig_mlp.experts
            self.shared_expert = orig_mlp.shared_expert
            self.shared_expert_gate = orig_mlp.shared_expert_gate

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, h = x.shape
            flat = x.reshape(-1, h)
            _first, top_w, top_idx = self.gate(flat)
            out = self.experts(flat, top_idx, top_w)
            out = out + torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
            return out.view(b, t, h)

    torch.manual_seed(4321)
    model = build_toy(seed=9).double()
    _patch_fixed_shape_base_experts(model)
    for p in model.parameters():
        p.requires_grad_(False)
    layer_idx = 4
    model.model.layers[layer_idx].mlp = _TupleMoe(model.model.layers[layer_idx].mlp)
    mlp = model.model.layers[layer_idx].mlp
    mlp.gate.weight.requires_grad_(True)

    gen = torch.Generator().manual_seed(41)
    x_base = torch.randn(1, 5, 32, generator=gen, dtype=torch.float64) * 0.25
    with torch.no_grad():
        x_base[0, 0, 0] = 0.2
        x_base[0, 0, 1] = 0.8
        x_base[0, 0, 2] = 0.5
        x_base[0, 1:, 0] = -0.5
        x_base[0, 1:, 1] = 0.8
        x_base[0, 1:, 2] = 0.5
    _calibrate_tie_router(mlp.gate, x_base[0], hot_expert=0, cold_expert=2, always_expert=1, margin=5e-14)

    deltas = HotExpertDeltas(
        model,
        {layer_idx: [0]},
        rank=4,
        dtype=torch.float64,
        norm_topk_prob=norm_topk,
    ).attach()
    _randomize(deltas.parameters(), scale=0.2, seed=29)

    jitter = torch.zeros(32, dtype=torch.float64)
    jitter[0] = -1e-13

    # Uncheckpointed reference
    x_ref = x_base.clone().requires_grad_(True)
    mlp(x_ref).square().mean().backward()
    ref_x_grad = x_ref.grad.detach().clone()
    ref_gate_grad = mlp.gate.weight.grad.detach().clone()
    ref_delta_grads = {n: p.grad.detach().clone() for n, p in deltas.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    deltas.zero_grad(set_to_none=True)

    # Zero-jitter checkpointed replay: exact `< 1e-12` float64 parity on x, gate, and deltas
    x_exact = x_base.clone().requires_grad_(True)
    checkpoint(mlp, x_exact, use_reentrant=False).square().mean().backward()
    assert not deltas._ckpt_route_stack
    assert float((x_exact.grad - ref_x_grad).abs().max().item()) < 1e-12
    assert float((mlp.gate.weight.grad - ref_gate_grad).abs().max().item()) < 1e-12
    for name, ref_g in ref_delta_grads.items():
        got_g = dict(deltas.named_parameters())[name].grad
        assert got_g is not None
        assert float((got_g - ref_g).abs().max().item()) < 1e-12
    model.zero_grad(set_to_none=True)
    deltas.zero_grad(set_to_none=True)

    def _fn(x_in: torch.Tensor) -> torch.Tensor:
        if _in_backward():
            x_in = x_in + jitter.to(device=x_in.device, dtype=x_in.dtype)
        return mlp(x_in)

    # Negative control
    out_neg = checkpoint(_fn, x_base.clone().requires_grad_(True), use_reentrant=False)
    deltas.clear_checkpoint_cache()
    with pytest.raises(CheckpointError):
        out_neg.square().mean().backward()
    model.zero_grad(set_to_none=True)
    deltas.zero_grad(set_to_none=True)

    # Replay enabled under jitter -> ZERO CheckpointError & `< 1e-12` float64 delta grad parity
    x_ckpt = x_base.clone().requires_grad_(True)
    checkpoint(_fn, x_ckpt, use_reentrant=False).square().mean().backward()
    assert not deltas._ckpt_route_stack
    assert x_ckpt.grad is not None and torch.isfinite(x_ckpt.grad).all()
    assert float((x_ckpt.grad[:, 1:] - ref_x_grad[:, 1:]).abs().max().item()) < 1e-12
    assert mlp.gate.weight.grad is not None and torch.isfinite(mlp.gate.weight.grad).all()
    for name, ref_g in ref_delta_grads.items():
        got_g = dict(deltas.named_parameters())[name].grad
        assert got_g is not None
        assert float((got_g - ref_g).abs().max().item()) < 1e-12
    deltas.detach()


@pytest.mark.parametrize("rank", [0, 16])
def test_hot_deltas_looped_d2_checkpoint_replay_jitter_cleanup_and_invariants(rank: int) -> None:
    """Full `d=2` `LoopController(checkpoint=True, checkpoint_every=1)` + `HotExpertDeltas` under jitter."""
    from torch.utils.checkpoint import CheckpointError

    from qloop.model.experts import _in_backward
    from qloop.model.loop import LoopSpec, sha256_frozen_experts

    def _build_looped(checkpoint_on: bool, *, trainable_router: bool):
        model = build_toy(seed=7).double()
        _patch_fixed_shape_base_experts(model)
        for p in model.parameters():
            p.requires_grad_(False)
        spec = LoopSpec(
            prelude_end=4,
            core_end=12,
            num_passes=2,
            target_virtual_layers=24,
            gate_init=0.25,
            checkpoint=checkpoint_on,
            checkpoint_every=1,
            checkpoint_coda=True,
            per_pass_router=True,
            router_adapter_rank=4,
        )
        hot = {6: [0, 4], 9: [0, 5]}
        deltas = attach_hot_expert_deltas(model, hot, rank=rank, dtype=torch.float64)
        for p in deltas.parameters():
            p.requires_grad_(True)
        if trainable_router:
            for lyr in hot:
                model.model.layers[lyr].mlp.gate.weight.requires_grad_(True)
        ctl = apply_loop(model, spec)
        for p in ctl.trainable_parameters():
            p.requires_grad_(True)
        return model, deltas, ctl

    ids = _ids(b=1, t=6, seed=3)

    # 1. Step-0 exact bit-identity + `sha256_frozen_experts(model, include_shared=False)` invariance
    ref_base = build_toy(seed=7).double()
    _patch_fixed_shape_base_experts(ref_base)
    for p in ref_base.parameters():
        p.requires_grad_(False)
    ref_ctl = apply_loop(
        ref_base,
        LoopSpec(
            prelude_end=4,
            core_end=12,
            num_passes=2,
            target_virtual_layers=24,
            gate_init=0.25,
            checkpoint=False,
            per_pass_router=True,
            router_adapter_rank=4,
        ),
    )
    sha_ref = sha256_frozen_experts(ref_base, include_shared=False)
    with torch.no_grad():
        base_d2_logits = ref_base(ids).logits.detach().clone()
    ref_ctl.unwrap()

    model, deltas, ctl = _build_looped(checkpoint_on=True, trainable_router=True)
    assert sha256_frozen_experts(model, include_shared=False) == sha_ref
    with torch.no_grad():
        assert torch.equal(model(ids).logits, base_d2_logits)
    assert not deltas._ckpt_route_stack  # no_grad never stashes

    # Capture real Pass-1 input to core layer 6's `mlp.gate` so we can calibrate a genuine tie boundary
    phys_l6 = ctl._orig["layers"][6]
    captured_mlp_in: list[torch.Tensor] = []

    def _cap_in(_mod, args):
        captured_mlp_in.append(args[0].detach().clone())

    cap_h = phys_l6.mlp.register_forward_pre_hook(_cap_in)
    with torch.no_grad():
        model(ids)
    cap_h.remove()
    assert len(captured_mlp_in) == 2  # Pass 1 & Pass 2

    # Calibrate layer 6 router onto Pass-1 token-0 tie boundary so -1e-13 recompute jitter flips hot expert 0!
    flat_p1 = captured_mlp_in[0].reshape(-1, 32)
    _calibrate_tie_router(phys_l6.mlp.gate, flat_p1, hot_expert=0, cold_expert=2, always_expert=1, margin=5e-14)
    _randomize(deltas.parameters(), scale=0.2, seed=53 + rank)
    assert sha256_frozen_experts(model, include_shared=False) == sha_ref

    # Build matching uncheckpointed float64 reference with identical calibrated weights & deltas
    model_ref, deltas_ref, ctl_ref = _build_looped(checkpoint_on=False, trainable_router=True)
    with torch.no_grad():
        ctl_ref._orig["layers"][6].mlp.gate.weight.copy_(phys_l6.mlp.gate.weight)
        deltas_ref.load_state_dict(deltas.state_dict())
    model_ref.train()
    out_ref = model_ref(ids, labels=ids)
    out_ref.loss.backward()
    ref_delta_grads = {n: p.grad.detach().clone() for n, p in deltas_ref.named_parameters() if p.grad is not None}
    ref_gate6_grad = ctl_ref._orig["layers"][6].mlp.gate.weight.grad.detach().clone()
    ctl_ref.unwrap()

    # 2. Zero-jitter checkpointed `d=2` replay: exact `< 1e-12` float64 parity on gate & all deltas!
    model.train()
    out_exact = model(ids, labels=ids)
    assert len(deltas._ckpt_route_stack.get(6, ())) == 2  # Pass 1 + Pass 2
    assert len(deltas._ckpt_route_stack.get(9, ())) == 2
    out_exact.loss.backward()
    assert not deltas._ckpt_route_stack and not deltas._pending
    assert phys_l6.mlp.gate.weight.grad is not None
    assert float((phys_l6.mlp.gate.weight.grad - ref_gate6_grad).abs().max().item()) < 1e-12
    for name, ref_g in ref_delta_grads.items():
        got_g = dict(deltas.named_parameters())[name].grad
        assert got_g is not None, f"missing grad on {name}"
        assert float((got_g - ref_g).abs().max().item()) < 1e-12, f"grad mismatch on {name}"
    model.zero_grad(set_to_none=True)

    # Register backward-only 1-ULP-scale jitter hook on layer 6 `mlp` pre-hook (runs before `mlp.gate`)
    jitter_fired = {"count": 0}
    jitter_vec = torch.zeros(32, dtype=torch.float64)
    jitter_vec[0] = -1e-13

    def _bwd_jitter_pre(_mod, args):
        if not _in_backward():
            return None
        jitter_fired["count"] += 1
        x = args[0]
        return (x + jitter_vec.to(device=x.device, dtype=x.dtype), *args[1:])

    jit_h = phys_l6.mlp.register_forward_pre_hook(_bwd_jitter_pre, prepend=True)
    try:
        model.train()

        # 3. Negative control: clearing `_ckpt_route_stack` before backward raises `CheckpointError`!
        out_neg = model(ids, labels=ids)
        assert len(deltas._ckpt_route_stack.get(6, ())) == 2  # Pass 1 + Pass 2
        assert len(deltas._ckpt_route_stack.get(9, ())) == 2
        deltas.clear_checkpoint_cache()
        with pytest.raises(CheckpointError):
            out_neg.loss.backward()
        model.zero_grad(set_to_none=True)
        jitter_fired["count"] = 0

        # 4. Replay enabled under jitter: ZERO CheckpointError, LIFO drain of both passes, `<1e-12` L6 delta grads!
        out_ckpt = model(ids, labels=ids)
        assert len(deltas._ckpt_route_stack.get(6, ())) == 2
        assert len(deltas._ckpt_route_stack.get(9, ())) == 2
        out_ckpt.loss.backward()
        assert jitter_fired["count"] == 2  # recomputed Pass 2 then Pass 1
        assert not deltas._ckpt_route_stack
        assert not deltas._pending

        assert phys_l6.mlp.gate.weight.grad is not None and torch.isfinite(phys_l6.mlp.gate.weight.grad).all()
        for name, ref_g in ref_delta_grads.items():
            got_g = dict(deltas.named_parameters())[name].grad
            assert got_g is not None and torch.isfinite(got_g).all(), f"missing/non-finite grad on {name}"
            if name.startswith("deltas.L6."):
                assert float((got_g - ref_g).abs().max().item()) < 1e-12, f"grad mismatch on {name}"

        # 5. Skipped-backward cleanup via `text_model` pre-hook: back-to-back forwards never accumulate!
        _ = model(ids)
        _ = model(ids)
        assert len(deltas._ckpt_route_stack.get(6, ())) == 2
        assert len(deltas._ckpt_route_stack.get(9, ())) == 2

        deltas.detach()
        assert not deltas._ckpt_route_stack and not deltas._pending
        assert sha256_frozen_experts(model, include_shared=False) == sha_ref
    finally:
        jit_h.remove()
        ctl.unwrap()


def test_infer_expert_deltas_spec_low_rank_full_rank_skip_and_errors() -> None:
    from qloop.model.experts import infer_expert_deltas_spec

    def _lr_entry(prefix: str, layer: int, expert: int, rank: int = 8) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}expert_deltas.deltas.L{layer}.gate_up_A.{expert}": torch.randn(rank, 32),
            f"{prefix}expert_deltas.deltas.L{layer}.gate_up_B.{expert}": torch.randn(64, rank),
            f"{prefix}expert_deltas.deltas.L{layer}.down_A.{expert}": torch.randn(rank, 32),
            f"{prefix}expert_deltas.deltas.L{layer}.down_B.{expert}": torch.randn(32, rank),
        }

    # Empty / unrelated tensors
    assert infer_expert_deltas_spec({}) == ({}, 0, {})
    assert infer_expert_deltas_spec({"loop_adapters.gates": torch.zeros(2)}) == ({}, 0, {})

    # Low-rank inference with unsorted layers/experts + multiple key prefixes + skip filtering
    e_12_3 = _lr_entry("model.language_model.", 12, 3, rank=8)
    e_5_7 = _lr_entry("model.", 5, 7, rank=8)
    e_5_1 = _lr_entry("", 5, 1, rank=8)
    params_lr = {
        "loop_adapters.gates": torch.zeros(2),
        **e_12_3,
        **e_5_7,
        **e_5_1,
    }
    hot_map, rank, grouped = infer_expert_deltas_spec(params_lr)
    assert list(hot_map.keys()) == [5, 12]
    assert hot_map == {5: [1, 7], 12: [3]}
    assert rank == 8
    assert list(grouped.keys()) == [(5, 1), (5, 7), (12, 3)]
    k_gu_a_12_3 = "model.language_model.expert_deltas.deltas.L12.gate_up_A.3"
    k_dn_b_12_3 = "model.language_model.expert_deltas.deltas.L12.down_B.3"
    assert grouped[(12, 3)]["gate_up_A"] == (k_gu_a_12_3, e_12_3[k_gu_a_12_3])
    assert grouped[(12, 3)]["down_B"] == (k_dn_b_12_3, e_12_3[k_dn_b_12_3])

    # Skip filtering removes both individual experts and emptied layers
    hot_skip, rank_skip, grouped_skip = infer_expert_deltas_spec(params_lr, skip={(12, 3), (5, 1)})
    assert hot_skip == {5: [7]}
    assert rank_skip == 8
    assert list(grouped_skip.keys()) == [(5, 7)]

    # Full-rank inference -> rank == 0
    params_full = {
        "model.expert_deltas.deltas.L9.gate_up.2": torch.randn(64, 32),
        "model.expert_deltas.deltas.L9.down.2": torch.randn(32, 32),
        "model.expert_deltas.deltas.L2.gate_up.0": torch.randn(64, 32),
        "model.expert_deltas.deltas.L2.down.0": torch.randn(32, 32),
    }
    hot_full, rank_full, grouped_full = infer_expert_deltas_spec(params_full)
    assert hot_full == {2: [0], 9: [2]}
    assert rank_full == 0
    assert list(grouped_full.keys()) == [(2, 0), (9, 2)]

    # Incomplete/partial part sets raise ValueError (low-rank & full-rank)
    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8, 32)})
    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.gate_up_B.0": torch.randn(64, 8)})
    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        infer_expert_deltas_spec(
            {
                "model.expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8, 32),
                "model.expert_deltas.deltas.L5.gate_up_B.0": torch.randn(64, 8),
            }
        )
    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.gate_up.0": torch.randn(64, 32)})
    with pytest.raises(ValueError, match="incomplete expert_deltas"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.down.0": torch.randn(32, 32)})

    # Duplicate (layer, expert, part) with distinct prefixes raises ValueError
    with pytest.raises(ValueError, match="duplicate expert_deltas key"):
        infer_expert_deltas_spec(
            {
                **_lr_entry("model.", 5, 0, rank=8),
                "expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8, 32),
            }
        )

    # Mixed low ranks raise ValueError
    with pytest.raises(ValueError, match="mixed expert_deltas ranks"):
        infer_expert_deltas_spec(
            {
                "model.expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8, 32),
                "model.expert_deltas.deltas.L5.down_A.0": torch.randn(4, 32),
            }
        )
    with pytest.raises(ValueError, match="mixed expert_deltas ranks"):
        infer_expert_deltas_spec(
            {
                "model.expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8, 32),
                "model.expert_deltas.deltas.L5.gate_up_B.0": torch.randn(64, 4),
            }
        )
    # Mixed full-rank + low-rank raises ValueError
    with pytest.raises(ValueError, match="mixed expert_deltas ranks"):
        infer_expert_deltas_spec(
            {
                "model.expert_deltas.deltas.L5.gate_up.0": torch.randn(64, 32),
                "model.expert_deltas.deltas.L5.down_A.0": torch.randn(8, 32),
            }
        )
    # Malformed non-2D or zero-rank tensor raises ValueError
    with pytest.raises(ValueError, match="expected 2D"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.gate_up_A.0": torch.randn(8)})
    with pytest.raises(ValueError, match="invalid low-rank"):
        infer_expert_deltas_spec({"model.expert_deltas.deltas.L5.gate_up_A.0": torch.empty(0, 32)})


def test_fold_expert_deltas_warn_non_float_toggle(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    from qloop.model.experts import fold_expert_deltas_state_into_base_

    monkeypatch.setattr(logging.getLogger("qloop"), "propagate", True)
    model = build_toy(seed=7)
    # Replace layer 0 experts with non-float placeholder (no plain float gate_up_proj/down_proj)
    orig_exp = model.model.layers[0].mlp.experts
    orig_exp.gate_up_proj = torch.nn.Parameter(
        torch.zeros_like(orig_exp.gate_up_proj, dtype=torch.uint8),
        requires_grad=False,
    )
    orig_exp.down_proj = torch.nn.Parameter(
        torch.zeros_like(orig_exp.down_proj, dtype=torch.uint8),
        requires_grad=False,
    )
    saved = {
        "model.expert_deltas.deltas.L0.gate_up.0": torch.randn(128, 32),
        "model.expert_deltas.deltas.L0.down.0": torch.randn(32, 64),
    }

    with caplog.at_level(logging.WARNING, logger="qloop"):
        folded_silent = fold_expert_deltas_state_into_base_(model, saved, warn_non_float=False)
    assert folded_silent == set()
    assert not any("skipping fold of expert" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="qloop"):
        folded_warn = fold_expert_deltas_state_into_base_(model, saved, warn_non_float=True)
    assert folded_warn == set()
    assert any("skipping fold of expert 0 into non-float base weights" in rec.message for rec in caplog.records)


# ============================================================================
# Vectorized zero-host-sync / CUDAGraph-safe static decode path tests
# ============================================================================


def _make_nvfp4_experts_for_static_test(orig_experts: torch.nn.Module) -> torch.nn.Module:
    """Wrap `ToyExperts` fused float weights into buffer-backed NVFP4 experts."""
    import torch.nn.functional as F

    from qloop.model.quant_autograd import dequantize_nvfp4_tensor, quantize_nvfp4_tensor

    class _NVFP4Experts(torch.nn.Module):
        def __init__(self, gu: torch.Tensor, dn: torch.Tensor, group_size: int = 16) -> None:
            super().__init__()
            self.num_experts = int(gu.shape[0])
            self.intermediate_size = int(dn.shape[2])
            self.hidden_size = int(dn.shape[1])
            self.group_size = int(group_size)
            self.global_scale_mode = "divisor"
            gu_p, gu_s, gu_gs = quantize_nvfp4_tensor(
                gu.detach().float(), group_size=self.group_size, global_scale_mode=self.global_scale_mode
            )
            dn_p, dn_s, dn_gs = quantize_nvfp4_tensor(
                dn.detach().float(), group_size=self.group_size, global_scale_mode=self.global_scale_mode
            )
            self.register_buffer("gate_up_proj_packed", gu_p)
            self.register_buffer("gate_up_proj_scale", gu_s)
            self.register_buffer("gate_up_proj_global_scale", gu_gs)
            self.register_buffer("down_proj_packed", dn_p)
            self.register_buffer("down_proj_scale", dn_s)
            self.register_buffer("down_proj_global_scale", dn_gs)

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for e in torch.unique(top_k_index).tolist():
                eid = int(e)
                tok, slot = (top_k_index == eid).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                gu = dequantize_nvfp4_tensor(
                    self.gate_up_proj_packed[eid],
                    self.gate_up_proj_scale[eid],
                    self.gate_up_proj_global_scale,
                    dtype=hidden_states.dtype,
                    group_size=self.group_size,
                    global_scale_mode=self.global_scale_mode,
                )
                dn = dequantize_nvfp4_tensor(
                    self.down_proj_packed[eid],
                    self.down_proj_scale[eid],
                    self.down_proj_global_scale,
                    dtype=hidden_states.dtype,
                    group_size=self.group_size,
                    global_scale_mode=self.global_scale_mode,
                )
                gate, up = F.linear(hidden_states[tok], gu).chunk(2, dim=-1)
                y = F.linear(F.silu(gate) * up, dn)
                out.index_add_(0, tok, y * top_k_weights[tok, slot, None].to(hidden_states.dtype))
            return out

    return _NVFP4Experts(orig_experts.gate_up_proj, orig_experts.down_proj, group_size=16)


@pytest.mark.parametrize("base_kind", ["float", "nvfp4"])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
@pytest.mark.parametrize("rank,alpha", [(0, None), (8, 16.0)])
@pytest.mark.parametrize("n_tokens", [1, 4, 8])
def test_delta_static_exact_parity_with_sparse_delta(
    base_kind: str,
    dtype: torch.dtype,
    tol: float,
    rank: int,
    alpha: float | None,
    n_tokens: int,
) -> None:
    """`_delta_static()` matches sparse `_delta()` across dtypes, ranks, token counts, hit counts, and NVFP4."""
    from qloop.model.experts import RouteInfo
    from qloop.model.quant_autograd import auto_dequant_expert_fn

    layer = 5
    hot_experts = [0, 2, 5]  # cold experts: 1, 3, 4, 6, 7
    model = build_toy(seed=17)
    if base_kind == "nvfp4":
        model.model.layers[layer].mlp.experts = _make_nvfp4_experts_for_static_test(
            model.model.layers[layer].mlp.experts
        )
    else:
        model = model.to(dtype=dtype)

    dequant_calls = 0

    def _counting_dequant(exp_mod: torch.nn.Module, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal dequant_calls
        dequant_calls += 1
        return auto_dequant_expert_fn(exp_mod, e)

    deltas = HotExpertDeltas(
        model,
        {layer: hot_experts},
        rank=rank,
        alpha=alpha,
        dtype=dtype,
        dequant_fn=_counting_dequant if base_kind == "nvfp4" else None,
    )
    assert deltas.cudagraph_safe_decode is True
    if rank > 0:
        assert deltas.scale == pytest.approx(2.0)

    # Zero-init deltas produce exact zero from `_delta_static()`
    gen = torch.Generator().manual_seed(100 + n_tokens)
    x = torch.randn(n_tokens, 32, generator=gen, dtype=dtype)
    probs = torch.softmax(torch.randn(n_tokens, 8, generator=gen, dtype=dtype), dim=-1)
    top_w0 = torch.tensor([[0.6, 0.4]] * n_tokens, dtype=dtype)
    top_idx0 = torch.tensor([[0, 2]] * n_tokens, dtype=torch.long)
    with torch.no_grad():
        zero_out = deltas._delta_static(layer, x, RouteInfo(probs, top_w0, top_idx0))
    assert torch.equal(zero_out, torch.zeros_like(x))

    # Randomize all delta parameters (including B matrices) so deltas have strong non-zero effect
    _randomize(deltas.parameters(), scale=0.25, seed=31)

    # Test patterns covering 0 hot hits, 1 hot hit, and multiple (2) hot hits
    if n_tokens == 1:
        patterns = [
            torch.tensor([[1, 3]], dtype=torch.long),  # 0 hot hits
            torch.tensor([[2, 4]], dtype=torch.long),  # 1 hot hit
            torch.tensor([[0, 5]], dtype=torch.long),  # 2 hot hits
        ]
    else:
        rows = [
            [1, 3],  # token 0: 0 hot hits
            [2, 4],  # token 1: 1 hot hit
            [0, 5],  # token 2: 2 hot hits (multiple)
            [5, 6],  # token 3: 1 hot hit
            [7, 1],  # token 4: 0 hot hits
            [2, 0],  # token 5: 2 hot hits (multiple)
            [3, 5],  # token 6: 1 hot hit
            [0, 2],  # token 7: 2 hot hits (multiple)
        ]
        patterns = [torch.tensor(rows[:n_tokens], dtype=torch.long)]

    # Clear cache & reset dequant counter to verify cache reuse across calls
    deltas.clear_static_cache()
    dequant_calls = 0

    for idx_i, top_idx in enumerate(patterns):
        w_raw = torch.rand(n_tokens, 2, generator=gen, dtype=dtype) + 0.1
        top_w = w_raw / w_raw.sum(dim=-1, keepdim=True)
        route = RouteInfo(probs, top_w, top_idx)

        before_static = dequant_calls
        with torch.no_grad():
            got_static = deltas._delta_static(layer, x, route)
        if base_kind == "nvfp4":
            # Static path populates cache once on first call (K=3 dequants) and does 0 dequants on hits
            expected_delta_dequants = len(hot_experts) if idx_i == 0 else 0
            assert (dequant_calls - before_static) == expected_delta_dequants, (
                f"expected {expected_delta_dequants} dequants in _delta_static on pattern {idx_i}, "
                f"got {dequant_calls - before_static}"
            )

        # Force sparse `_delta()` via grad-enabled mode (must NOT touch `_static_base_cache`)
        cache_before_sparse = dict(deltas._static_base_cache)
        with torch.enable_grad():
            got_sparse = deltas._delta(layer, x.detach(), route)
        assert deltas._static_base_cache == cache_before_sparse
        got_sparse = torch.zeros_like(x) if got_sparse is None else got_sparse.detach()

        max_diff = float((got_static - got_sparse).abs().max().item())
        assert max_diff < tol, (
            f"parity mismatch base={base_kind} dtype={dtype} rank={rank} N={n_tokens} "
            f"pattern={idx_i}: max_diff={max_diff:.3e} >= {tol:.1e}"
        )


@pytest.mark.parametrize("rank,alpha", [(0, None), (8, 16.0)])
def test_delta_static_live_inplace_updates_merge_invalidation_and_zero_train_cache(
    rank: int,
    alpha: float | None,
) -> None:
    """Verify live in-place updates, `merge_into_base_()` invalidation, dtype eviction, and zero train cache."""
    model = build_toy(seed=23).double()
    ref = copy.deepcopy(model)
    hot = {2: [0, 1], 5: [0, 2, 7]}
    deltas = attach_hot_expert_deltas(model, hot, rank=rank, alpha=alpha, dtype=torch.float64)
    _randomize(deltas.parameters(), scale=0.2, seed=41)

    # 1. Training (`torch.is_grad_enabled()`) MUST NEVER populate `_static_base_cache` (0 bytes overhead!)
    ids_train = _ids(b=1, t=6, seed=9)
    model.train()
    out_tr = model(ids_train).logits
    assert deltas._static_base_cache == {}, "grad-enabled forward must never populate _static_base_cache"
    out_tr.square().mean().backward()
    assert deltas._static_base_cache == {}, "backward must never populate _static_base_cache"
    model.zero_grad(set_to_none=True)

    # 2. Long-prompt prefill (`N > _STATIC_DECODE_MAX_TOKENS`) under `no_grad` MUST NOT populate `_static_base_cache`
    ids_prefill = _ids(b=1, t=HotExpertDeltas._STATIC_DECODE_MAX_TOKENS + 4, seed=10)
    model.eval()
    with torch.no_grad():
        _ = model(ids_prefill).logits
    assert deltas._static_base_cache == {}, "long prefill must stay on sparse path with 0 static cache"

    # 3. Short decode (`N <= _STATIC_DECODE_MAX_TOKENS`) under `no_grad` populates `_static_base_cache`
    ids_dec = _ids(b=2, t=2, seed=11)  # N=4 <= 16
    with torch.no_grad():
        logits_before = model(ids_dec).logits.clone()
    assert set(deltas._static_base_cache.keys()) == {
        (2, torch.device("cpu"), torch.float64),
        (5, torch.device("cpu"), torch.float64),
    }
    cached_ptrs = {
        k: (v[0].data_ptr(), v[1].data_ptr(), v[2].data_ptr()) for k, v in deltas._static_base_cache.items()
    }

    # 4. In-place parameter update (`p.data.add_` / optimizer step) reflects LIVE without clearing `_static_base_cache`
    with torch.no_grad():
        for p in deltas.parameters():
            p.data.add_(0.15)
        logits_after_inplace = model(ids_dec).logits.clone()

    # Base cache entries were reused (not invalidated) while output changed and matches merged reference
    assert {
        k: (v[0].data_ptr(), v[1].data_ptr(), v[2].data_ptr()) for k, v in deltas._static_base_cache.items()
    } == cached_ptrs
    assert not torch.allclose(logits_after_inplace, logits_before, atol=1e-4)

    ref_copy = copy.deepcopy(ref)
    _merge_into_copy(ref_copy, deltas)
    with torch.no_grad():
        want_after_inplace = ref_copy(ids_dec).logits
    torch.testing.assert_close(logits_after_inplace, want_after_inplace, rtol=1e-10, atol=1e-10)

    # 5. Stale `(device, dtype)` eviction in `_get_static_base`: never accumulates multiple entries for one layer
    _ = deltas._get_static_base(2, torch.device("cpu"), torch.float32)
    layer2_keys = [k for k in deltas._static_base_cache if k[0] == 2]
    assert layer2_keys == [(2, torch.device("cpu"), torch.float32)]

    # 6. `merge_into_base_()` MUST invalidate `_static_base_cache` and stay accurate even while still attached
    deltas.merge_into_base_()
    assert deltas._static_base_cache == {}, "merge_into_base_() must clear _static_base_cache"
    with torch.no_grad():
        logits_post_merge = model(ids_dec).logits
    torch.testing.assert_close(logits_post_merge, want_after_inplace, rtol=1e-10, atol=1e-10)
    assert len(deltas._static_base_cache) == len(hot)

    # 7. `_load_from_state_dict()`, `_apply()` (`.to()`), and `detach()` all clear `_static_base_cache`
    deltas.load_state_dict(deltas.state_dict())
    assert deltas._static_base_cache == {}

    with torch.no_grad():
        _ = model(ids_dec).logits
    assert len(deltas._static_base_cache) == len(hot)
    deltas.to(dtype=torch.float64)
    assert deltas._static_base_cache == {}

    with torch.no_grad():
        _ = model(ids_dec).logits
    assert len(deltas._static_base_cache) == len(hot)
    deltas.detach()
    assert deltas._static_base_cache == {}


@pytest.mark.parametrize("rank,alpha", [(0, None), (8, 16.0)])
def test_delta_static_zero_host_sync_ops_on_cache_hit(rank: int, alpha: float | None) -> None:
    """`_delta_static()` executes zero host-sync ops (`nonzero`, `.item()`, `unique`) on cache hit."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from qloop.model.experts import RouteInfo

    model = build_toy(seed=29)
    deltas = HotExpertDeltas(model, {5: [0, 2, 5]}, rank=rank, alpha=alpha)
    _randomize(deltas.parameters(), scale=0.2, seed=53)
    x = torch.randn(4, 32)
    probs = torch.softmax(torch.randn(4, 8), dim=-1)
    top_w, top_idx = probs.topk(2, dim=-1)
    route = RouteInfo(probs, top_w, top_idx)

    # Warmup populates `_static_base_cache`
    with torch.no_grad():
        _ = deltas._delta_static(5, x, route)

    forbidden: list[str] = []

    class _NoHostSyncMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if any(bad in name for bad in ("nonzero", "_local_scalar_dense", "unique")):
                forbidden.append(name)
            return func(*args, **(kwargs or {}))

    with torch.no_grad(), _NoHostSyncMode():
        out = deltas._delta_static(5, x, route)

    assert forbidden == [], f"host-sync ops detected inside _delta_static: {forbidden}"
    assert out.shape == x.shape and torch.isfinite(out).all()


@pytest.mark.parametrize("rank,alpha", [(0, None), (8, 16.0)])
def test_full_forward_loop_hot_expert_deltas_zero_host_sync_ops(
    rank: int,
    alpha: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full `ToyForCausalLM` + `LoopController(num_passes=2, per_pass_router=True)` + `HotExpertDeltas` forward
    executes zero host-sync / dynamic-shape / CPU-copy ops across the entire hook chain."""
    import types

    from torch.utils._python_dispatch import TorchDispatchMode

    from qloop.infer.engine import _toy_experts_graph_safe_forward
    from qloop.model import experts as experts_mod
    from qloop.model.loop import LoopSpec

    model = build_toy(seed=29)
    spec = LoopSpec(
        prelude_end=4,
        core_end=12,
        num_passes=2,
        target_virtual_layers=24,
        per_pass_router=True,
        router_adapter_rank=4,
        router_repel_init=1.0,
    )
    ctl = apply_loop(model, spec)
    _randomize(ctl.trainable_parameters(), scale=0.25, seed=41)

    hot = {0: [0, 1], 5: [0, 2, 5], 13: [3, 4]}  # prelude + core (runs twice) + coda
    deltas = attach_hot_expert_deltas(model, hot, rank=rank, alpha=alpha)
    _randomize(deltas.parameters(), scale=0.2, seed=53)

    seen_exp: set[int] = set()
    for mod in model.modules():
        if type(mod).__name__ == "ToyExperts" and id(mod) not in seen_exp:
            seen_exp.add(id(mod))
            mod.forward = types.MethodType(_toy_experts_graph_safe_forward, mod)  # type: ignore[method-assign]

    model.eval()
    ids = _ids(b=1, t=2, seed=13)

    # Eager warmup populates `_is_probs`, `ctl._is_probs_cache`, and `_static_base_cache`
    with torch.no_grad():
        _ = model(ids).logits
    assert set(deltas._is_probs.keys()) == set(hot.keys())
    assert len(deltas._static_base_cache) == len(hot)

    parse_calls = 0
    static_calls = 0
    describe_calls = 0
    orig_parse = experts_mod.parse_router_output
    orig_delta_static = deltas._delta_static
    orig_describe = experts_mod.describe

    def _spy_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(*args, **kwargs)

    def _spy_delta_static(*args, **kwargs):
        nonlocal static_calls
        static_calls += 1
        return orig_delta_static(*args, **kwargs)

    def _spy_describe(*args, **kwargs):
        nonlocal describe_calls
        describe_calls += 1
        return orig_describe(*args, **kwargs)

    monkeypatch.setattr(experts_mod, "parse_router_output", _spy_parse)
    monkeypatch.setattr(deltas, "_delta_static", _spy_delta_static)
    monkeypatch.setattr(experts_mod, "describe", _spy_describe)

    forbidden: list[str] = []

    class _StrictGraphSafeMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            kw = kwargs or {}
            if (
                name in ("aten._local_scalar_dense.default", "aten.nonzero.default", "aten.masked_select.default")
                or any(bad in name for bad in ("_local_scalar_dense", "nonzero", "masked_select", "unique"))
            ):
                forbidden.append(name)
            elif "_to_copy" in name:
                target_dev = kw.get("device")
                if target_dev is not None and torch.device(target_dev).type == "cpu":
                    forbidden.append(f"{name}(device={target_dev})")
            return func(*args, **kw)

    with torch.no_grad(), _StrictGraphSafeMode():
        logits = model(ids).logits

    assert forbidden == [], f"host-sync / graph-unsafe ops detected in full forward: {forbidden}"
    # Layer 0 (1x) + core layer 5 (2 passes -> 2x) + layer 13 (1x) = 4 router/delta invocations
    assert parse_calls == 4, f"expected 4 parse_router_output calls, got {parse_calls}"
    assert static_calls == 4, f"expected 4 _delta_static calls, got {static_calls}"
    assert describe_calls == 0, f"describe() must never run on parse_router_output happy path (got {describe_calls})"
    assert logits.shape == (1, 2, model.config.vocab_size) and torch.isfinite(logits).all()

    # Error path in `parse_router_output` still formats `outputs=...` via `describe()`
    with pytest.raises(AssertionError, match=r"num_experts=8.*outputs="):
        orig_parse(torch.randn(2, 5), 8, 2, True)
    assert describe_calls == 1


def test_debug_describe_skips_sync_while_cuda_graph_capturing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`debug.describe()` skips `.item()` / `isfinite` during CUDA Graph capture and reports full stats otherwise."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from qloop.debug import describe

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    t_nan = torch.tensor([[1.0, -2.5], [0.5, float("nan")]], dtype=torch.float32)
    t_cuda = t_nan.as_subclass(_FakeCudaTensor)
    t_cuda_grad = torch.tensor([1.0, -3.0], dtype=torch.float32, requires_grad=True).as_subclass(_FakeCudaTensor)

    sync_ops: list[str] = []

    class _NoSyncOrStatsMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if any(bad in name for bad in ("_local_scalar_dense", "isfinite")):
                sync_ops.append(name)
            return func(*args, **(kwargs or {}))

    # 1. While CUDA Graph capturing: zero `.item()` / `isfinite` ops, tagged `(capturing)`
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with _NoSyncOrStatsMode():
        desc_cap = describe(t_cuda)
        desc_cap_grad = describe(t_cuda_grad)

    assert sync_ops == [], f"describe() executed sync/stats ops during CUDA Graph capture: {sync_ops}"
    assert "Tensor(2, 2) float32" in desc_cap and "(capturing)" in desc_cap
    assert "absmax=" not in desc_cap and "mean=" not in desc_cap and "NONFINITE=" not in desc_cap
    assert "grad" in desc_cap_grad and "(capturing)" in desc_cap_grad

    # 2. When NOT capturing: full stats are reported normally (both CUDA-flagged and plain CPU tensors)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    desc_normal_cuda = describe(t_cuda)
    desc_normal_cpu = describe(t_nan)
    desc_finite = describe(torch.tensor([1.0, -3.0], dtype=torch.float32))

    for d in (desc_normal_cuda, desc_normal_cpu):
        assert "Tensor(2, 2) float32" in d
        assert "(capturing)" not in d
        assert "absmax=" in d and "mean=" in d and "NONFINITE=1" in d
    assert "absmax=3" in desc_finite and "mean=-1" in desc_finite and "NONFINITE" not in desc_finite


def test_delta_static_cudagraph_capture_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA Graph capture refuses unsafe `_delta()`, cold `_get_static_base()`, and cold `_gate_hook()`."""
    from qloop.model.experts import RouteInfo

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    layer = 5
    model = build_toy(seed=31)
    deltas = HotExpertDeltas(model, {layer: [0, 2, 5]}, rank=4, alpha=8.0)

    def _make_route(n: int) -> RouteInfo:
        probs = torch.softmax(torch.randn(n, 8), dim=-1)
        top_w, top_idx = probs.topk(2, dim=-1)
        return RouteInfo(probs, top_w, top_idx)

    # 1. `_delta()` refuses capture when `cudagraph_safe_decode=False` (explicit override)
    deltas.cudagraph_safe_decode = False
    x4 = _fake_cuda(torch.randn(4, 32))
    with torch.no_grad(), pytest.raises(RuntimeError, match="unavailable during CUDA Graph capture"):
        deltas._delta(layer, x4, _make_route(4))
    deltas.cudagraph_safe_decode = None

    # 2. `_delta()` refuses capture when `K > _STATIC_DECODE_MAX_HOT` (K=33)
    wide_model = build_toy(seed=32, num_experts=40)
    wide_deltas = HotExpertDeltas(wide_model, {layer: list(range(33))}, rank=4, alpha=8.0)
    assert wide_deltas.cudagraph_safe_decode is False
    wide_probs = torch.softmax(torch.randn(4, 40), dim=-1)
    wide_tw, wide_ti = wide_probs.topk(2, dim=-1)
    with torch.no_grad(), pytest.raises(RuntimeError, match="unavailable during CUDA Graph capture"):
        wide_deltas._delta(layer, x4, RouteInfo(wide_probs, wide_tw, wide_ti))

    # 3. `_delta()` refuses capture when `N > _STATIC_DECODE_MAX_TOKENS` (N=17)
    n_over = HotExpertDeltas._STATIC_DECODE_MAX_TOKENS + 1
    x_over = _fake_cuda(torch.randn(n_over, 32))
    with torch.no_grad(), pytest.raises(RuntimeError, match="unavailable during CUDA Graph capture"):
        deltas._delta(layer, x_over, _make_route(n_over))

    # 4. `_delta()` refuses capture when `torch.is_grad_enabled()` is True
    with torch.enable_grad(), pytest.raises(RuntimeError, match="unavailable during CUDA Graph capture"):
        deltas._delta(layer, x4, _make_route(4))

    # 5. `_get_static_base()` refuses cold cache miss during capture WITHOUT evicting existing cache entries
    warm_entry = deltas._get_static_base(layer, torch.device("cpu"), torch.float32)
    existing_key = (layer, torch.device("cpu"), torch.float32)
    assert deltas._static_base_cache[existing_key] is warm_entry

    base_weight_calls = 0
    orig_base_weights = deltas.base_weights

    def _spy_base_weights(lyr: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal base_weight_calls
        base_weight_calls += 1
        return orig_base_weights(lyr, e)

    monkeypatch.setattr(deltas, "base_weights", _spy_base_weights)
    with pytest.raises(RuntimeError, match="_static_base_cache miss"):
        deltas._get_static_base(layer, torch.device("cuda"), torch.bfloat16)
    assert base_weight_calls == 0, "capture miss must fail before touching base_weights/dequant"
    assert list(deltas._static_base_cache.keys()) == [existing_key]
    assert deltas._static_base_cache[existing_key] is warm_entry

    # 6. `_gate_hook()` refuses cold `_is_probs` during capture before calling `_looks_like_probs`
    assert layer not in deltas._is_probs
    looks_called = False

    def _boom_looks(_t: torch.Tensor | None) -> bool:
        nonlocal looks_called
        looks_called = True
        return False

    monkeypatch.setattr("qloop.model.experts._looks_like_probs", _boom_looks)
    gate_hook = deltas._gate_hook(layer)
    fake_router_out = _fake_cuda(torch.randn(4, 8))
    with pytest.raises(RuntimeError, match="_is_probs is uninitialized during CUDA Graph capture"):
        gate_hook(model.model.layers[layer].mlp.gate, (), fake_router_out)
    assert looks_called is False
    assert layer not in deltas._is_probs


@pytest.mark.parametrize("rank,alpha", [(0, None), (8, 16.0)])
def test_delta_static_mixed_bf16_fp32_parity_and_empty_tokens(
    rank: int,
    alpha: float | None,
) -> None:
    """Mixed `bf16` hidden `x` + `fp32` `HotExpertDeltas` + `fp32` `route.top_w` parity, plus `N=0` & empty hot."""
    from qloop.model.experts import RouteInfo

    layer = 5
    hot_experts = [0, 2, 5]
    model = build_toy(seed=37).to(dtype=torch.bfloat16)
    deltas = HotExpertDeltas(model, {layer: hot_experts}, rank=rank, alpha=alpha, dtype=torch.float32)
    _randomize(deltas.parameters(), scale=0.25, seed=61)
    assert all(p.dtype == torch.float32 for p in deltas.parameters())

    gen = torch.Generator().manual_seed(77)
    x_bf16 = torch.randn(4, 32, generator=gen, dtype=torch.bfloat16)
    probs_fp32 = torch.softmax(torch.randn(4, 8, generator=gen, dtype=torch.float32), dim=-1)
    top_w_fp32 = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.55, 0.45], [0.8, 0.2]], dtype=torch.float32)
    top_idx = torch.tensor([[1, 3], [2, 4], [0, 5], [5, 0]], dtype=torch.long)
    route = RouteInfo(probs_fp32, top_w_fp32, top_idx)

    with torch.no_grad():
        got_static = deltas._delta_static(layer, x_bf16, route)
    assert got_static.dtype == torch.bfloat16
    assert got_static.shape == x_bf16.shape

    with torch.enable_grad():
        got_sparse = deltas._delta(layer, x_bf16.detach(), route)
    assert got_sparse is not None
    got_sparse = got_sparse.detach()
    assert got_sparse.dtype == torch.bfloat16
    max_diff = float((got_static.float() - got_sparse.float()).abs().max().item())
    assert max_diff < 1e-4, f"mixed bf16/fp32 parity mismatch (rank={rank}): max_diff={max_diff:.3e}"

    # N == 0 empty token batch
    x_empty = torch.empty(0, 32, dtype=torch.bfloat16)
    empty_route = RouteInfo(
        torch.empty(0, 8, dtype=torch.float32),
        torch.empty(0, 2, dtype=torch.float32),
        torch.empty(0, 2, dtype=torch.long),
    )
    with torch.no_grad():
        out_empty = deltas._delta_static(layer, x_empty, empty_route)
    assert out_empty.shape == (0, 32)
    assert out_empty.dtype == torch.bfloat16

    # Empty hot expert list for a layer returns exact zero
    deltas.hot[layer] = []
    with torch.no_grad():
        out_no_hot = deltas._delta_static(layer, x_bf16, route)
    assert torch.equal(out_no_hot, torch.zeros_like(x_bf16))
