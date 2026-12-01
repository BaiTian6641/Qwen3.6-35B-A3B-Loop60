"""Fast, deterministic pure-CPU unit tests for Phase-3 `ZipfianTieredMoEEngram` & `AnchoredMoEEngramBank`.

Verifies all contracts in `src/qloop/memory/engram.py`:
  1. Strict Coda `>= 36` guard (`Spark-X2.6` `S2`) raising `ValueError` unless `allow_coda=True`.
  2. Step-0 exact `torch.equal` (`max_abs_diff == 0.0`) with `gamma=0`, even under non-zero weights
     and active inputs, plus finite non-zero Step-0 `gamma.grad` and full-graph gradient flow.
  3. All 5 stability shields individually:
       (a) Shield 2: `min_active_pos` prefix suppression (`exact 0.0` on `t < min_active_pos`).
       (b) Shield 3: DeepSeek Signed-Sqrt RMSNorm QK gate finite, bounded in `(0, 1)`, monotonic,
           and differentiable with finite gradients.
       (c) Shield 4: `WISE` activation scope gate (`exact 0.0` on orthogonal general tokens +
           `state_dict` reload parity) and relative norm cap (`||delta|| / ||h|| <= 0.03 + 1e-6`
           even under huge weights).
       (d) Shield 5: Independent Sigmoid + positive `s_null` strictly satisfies `0 <= sum g_hat < 1`
           across `N_user in {0, 4, 8, 16}` x `top_k in {1, 2, 4, 8}`, produces exact `0.0` when
           all scores `<= tau` (no NaN/div-by-zero), isolates experts `>= N_user`, enforces module
           dropout (`p=0.15`), and samples Matryoshka nested slices during `elastic_training=True`.
  4. Causal N-gram hashing (`2`-gram, `3`-gram, `skip-2`-gram) strict causality (`0.0` diff at `<= t`
     when mutating `input_ids[:, t+1:]`), `export_ngram_cues()` executing zero SwiGLU experts, and
     `rollback_conv_state(keep_tokens)` matching exact recomputed prefix (`max_diff < 1e-6`) across
     all rejection points `keep_tokens in 0..K`.
  5. Exact `2048`-D parameter formulas for Compact (`1.25B / +0.529B`), Native-Grain
     (`1.25B / +0.379B`), Full Spark-X (`1.89B / +0.945B`), `12 KiB/anchor` `conv1d(k=4)` state,
     and exact `sum(p.numel())` parity against live instantiated modules.
"""
from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F

import qloop.memory as qmem
from qloop.config import load_config
from qloop.memory.engram import (
    DEFAULT_CORE_LOOP_SPEC,
    AnchoredMoEEngramBank,
    EngramConfig,
    EngramSMFTracker,
    ZipfianTieredMoEEngram,
    compute_causal_ngram_hashes,
    signed_sqrt,
)
from qloop.model.engram_mount import EngramMountConfig, install_engram
from qloop.model.loop import LoopSpec, apply_loop, sha256_frozen_experts
from qloop.model.toy import build_toy
from qloop.train.optim import build_param_groups
from qloop.train.stack import build_stack
from qloop.train.trainer import LMTrainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _toy_config(**overrides: object) -> EngramConfig:
    base: dict[str, object] = {
        "d_model": 32,
        "anchor_layers": (15, 19),
        "num_passes": 2,
        "num_experts": 16,
        "top_k": 4,
        "moe_intermediate_size": 24,
        "shared_intermediate_size": 32,
        "tier1a_buckets": 128,
        "tier1b_buckets": 256,
        "tier1_dim": 16,
        "conv_kernel_size": 4,
        "gamma_init": 0.0,
        "scope_threshold": 0.65,
        "max_rel_delta_norm": 0.03,
        "router_threshold": 0.1,
        "module_drop_prob": 0.15,
        "elastic_training": False,
        "seed": 2026,
    }
    base.update(overrides)
    return EngramConfig(**base)  # type: ignore[arg-type]


def _activate_nonzero_weights(bank: AnchoredMoEEngramBank, *, scale: float = 1.0, gamma_val: float = 1.0) -> None:
    """Populate Tier-1 embeddings, conv1d weights, and `gamma` with deterministic non-zero values."""
    gen = torch.Generator(device="cpu").manual_seed(777)
    with torch.no_grad():
        bank.tier1.tier1a_embed.weight.normal_(0.0, scale, generator=gen)
        bank.tier1.tier1b_embed.weight.normal_(0.0, scale, generator=gen)
        for lyr in bank.anchor_layers:
            anc = bank.anchor(lyr)
            anc.conv1d.weight.normal_(0.0, scale, generator=gen)
            anc.gamma.fill_(gamma_val)


# ==============================================================================
# 1. Coda >= 36 Guard & Config Validation
# ==============================================================================
def test_coda_guard_and_config_validation():
    default_cfg = EngramConfig()
    assert default_cfg.anchor_layers == (15, 19, 23, 27, 31, 35)
    assert EngramConfig.from_loop_spec(DEFAULT_CORE_LOOP_SPEC).anchor_layers == (15, 19, 23, 27, 31, 35)

    # Coda layers >= 36 MUST raise ValueError unless `allow_coda=True`
    for bad_layers in ((36,), (39,), (15, 19, 39)):
        with pytest.raises(ValueError, match="Coda anchor layers"):
            _toy_config(anchor_layers=bad_layers)

    # LoopSpec override also enforces custom coda boundary
    custom_spec = LoopSpec(prelude_end=4, core_end=20, num_passes=2, target_virtual_layers=32)
    with pytest.raises(ValueError, match="Coda anchor layers"):
        AnchoredMoEEngramBank(_toy_config(anchor_layers=(15, 23)), loop_spec=custom_spec)

    # Explicit opt-in via `allow_coda=True` succeeds
    coda_ok = _toy_config(anchor_layers=(15, 39), allow_coda=True)
    bank_coda = AnchoredMoEEngramBank(coda_ok)
    assert bank_coda.has_layer(39)
    assert not bank_coda.has_layer(35)

    # `from_dict` and invalid hyperparameter guards
    parsed = EngramConfig.from_dict({"d_model": 32, "anchor_layers": [15, 19], "top_k": 4})
    assert parsed.anchor_layers == (15, 19)
    with pytest.raises(ValueError, match="unknown engram"):
        EngramConfig.from_dict({"not_a_real_engram_field": 123})
    with pytest.raises(ValueError, match="top_k"):
        _toy_config(num_experts=8, top_k=9)
    with pytest.raises(ValueError, match="min_active_pos"):
        _toy_config(min_active_pos=-1)
    with pytest.raises(ValueError, match="module_drop_prob"):
        _toy_config(module_drop_prob=1.5)
    with pytest.raises(ValueError, match="max_rel_delta_norm"):
        _toy_config(max_rel_delta_norm=0.0)


# ==============================================================================
# 2. Shield 1: Step-0 Exact Identity (`gamma=0`) & Clean Autograd Flow
# ==============================================================================
def test_step0_exact_identity_and_grad_flow():
    torch.manual_seed(101)
    cfg = _toy_config(d_model=32, num_experts=16, top_k=4, gamma_init=0.0)
    bank = AnchoredMoEEngramBank(cfg)

    # Verify strict Step-0 zero initializations
    assert torch.equal(bank.tier1.tier1a_embed.weight, torch.zeros_like(bank.tier1.tier1a_embed.weight))
    assert torch.equal(bank.tier1.tier1b_embed.weight, torch.zeros_like(bank.tier1.tier1b_embed.weight))
    assert torch.equal(bank.anchor(15).conv1d.weight, torch.zeros_like(bank.anchor(15).conv1d.weight))
    assert torch.equal(bank.anchor(15).gamma, torch.zeros_like(bank.anchor(15).gamma))

    # Even with LARGE non-zero Tier-1, conv1d, router, and expert weights, `gamma=0` MUST be exact `0.0`!
    _activate_nonzero_weights(bank, scale=3.0, gamma_val=0.0)
    bank.eval()

    ids = torch.randint(0, 50_000, (2, 8), dtype=torch.long)
    for dt in (torch.float32, torch.bfloat16, torch.float64):
        h = torch.randn(2, 8, cfg.d_model, dtype=dt) * 2.5
        for p_idx in range(cfg.num_passes):
            delta = bank(15, h, input_ids=ids, pass_idx=p_idx)
            assert delta.dtype == dt
            assert torch.equal(delta, torch.zeros_like(h))
            assert float(delta.abs().max().item()) == 0.0
            assert torch.equal(h + delta, h)

    # Step-0 backward pass (`gamma == 0.0`): `gamma.grad` must be finite & non-zero, zero NaNs anywhere!
    bank.train()
    h_grad = torch.randn(2, 6, cfg.d_model, dtype=torch.float32, requires_grad=True)
    ids_grad = torch.randint(0, 50_000, (2, 6), dtype=torch.long)
    delta0 = bank(15, h_grad, input_ids=ids_grad, pass_idx=0, force_module_drop=False)
    assert torch.equal(delta0, torch.zeros_like(h_grad))
    loss0 = (h_grad + delta0).square().sum()
    loss0.backward()
    g_grad = bank.anchor(15).gamma.grad
    assert g_grad is not None
    assert torch.isfinite(g_grad).all()
    assert abs(float(g_grad[0].item())) > 1e-6
    for name, p in bank.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite Step-0 grad on {name}"

    # Step-1 full-graph gradient flow once `gamma != 0`
    bank.zero_grad(set_to_none=True)
    with torch.no_grad():
        bank.anchor(15).gamma.fill_(0.25)
    h1 = torch.randn(2, 6, cfg.d_model, dtype=torch.float32, requires_grad=True)
    delta1 = bank(15, h1, input_ids=ids_grad, pass_idx=0, force_module_drop=False)
    assert float(delta1.abs().max().item()) > 0.0
    delta1.square().sum().backward()
    anc = bank.anchor(15)
    for required_param in (
        bank.tier1.tier1a_embed.weight,
        bank.tier1.tier1b_embed.weight,
        anc.key_proj.weight,
        anc.val_proj.weight,
        anc.rmsnorm_q.weight,
        anc.rmsnorm_k.weight,
        anc.conv1d.weight,
        anc.router.weight,
        anc.router.bias,
        anc.s_null_raw,
        anc.routed_gate_proj,
        anc.shared_down_proj.weight,
        anc.gamma,
    ):
        assert required_param.grad is not None
        assert torch.isfinite(required_param.grad).all()
        assert float(required_param.grad.abs().max().item()) > 0.0


# ==============================================================================
# 3a. Shield 2: Prompt-Prefix Suppression (`min_active_pos`)
# ==============================================================================
def test_shield2_min_active_pos_prefix_suppression():
    torch.manual_seed(202)
    cfg = _toy_config(d_model=32, min_active_pos=4)
    bank = AnchoredMoEEngramBank(cfg)
    _activate_nonzero_weights(bank, scale=1.0, gamma_val=0.5)
    bank.eval()

    h = torch.randn(2, 10, cfg.d_model)
    ids = torch.randint(0, 1000, (2, 10))
    delta, aux = bank(15, h, input_ids=ids, return_aux=True)

    # Prefix positions `[0..3]` receive EXACT `0.0`; active positions `[4..9]` are non-zero
    assert torch.equal(delta[:, :4], torch.zeros_like(delta[:, :4]))
    assert bool((~aux.active_pos_mask[:, :4]).all())
    assert bool(aux.active_pos_mask[:, 4:].all())
    assert float(delta[:, 4:].norm(dim=-1).min().item()) > 0.0

    # Explicit `positions` tensor override (e.g., incremental decode token positions)
    pos_custom = torch.tensor([[1, 3, 4, 9], [0, 5, 2, 12]], dtype=torch.long)
    delta_pos = bank(15, h[:, :4], input_ids=ids[:, :4], positions=pos_custom)
    suppressed = pos_custom < 4
    active = pos_custom >= 4
    assert torch.equal(delta_pos[suppressed], torch.zeros_like(delta_pos[suppressed]))
    assert float(delta_pos[active].norm(dim=-1).min().item()) > 0.0


# ==============================================================================
# 3b. Shield 3: DeepSeek Signed-Sqrt RMSNorm Query-Key Gate (`arXiv:2601.07372`)
# ==============================================================================
def test_shield3_signed_sqrt_rmsnorm_qk_gate():
    torch.manual_seed(303)
    # Signed-sqrt properties: odd symmetry, exact zero, matches sign(x)*sqrt(|x|), smooth finite grad at 0
    x_probe = torch.tensor([-9.0, -0.25, 0.0, 0.25, 9.0], dtype=torch.float64, requires_grad=True)
    y_probe = signed_sqrt(x_probe, eps=1e-6)
    assert float(y_probe[2].item()) == 0.0
    assert torch.allclose(y_probe, -y_probe.flip(0), atol=1e-12)
    expected = torch.sign(x_probe.detach()) * torch.sqrt(x_probe.detach().abs())
    assert float((y_probe.detach() - expected).abs().max().item()) < 1e-6
    y_probe.sum().backward()
    assert x_probe.grad is not None and torch.isfinite(x_probe.grad).all()
    assert float(x_probe.grad[2].item()) > 0.0

    # QK gate finiteness, strict `(0, 1)` bounds, alignment monotonicity, and gradients
    cfg = _toy_config(d_model=48, tier1_dim=24)
    anc = ZipfianTieredMoEEngram(cfg, anchor_layer=15, own_tier1=True)
    anc.eval()

    e_cue = torch.randn(2, 5, cfg.tier1_dim, requires_grad=True)
    with torch.no_grad():
        k_aligned = F.linear(e_cue, anc.key_proj.weight)
    h_aligned = k_aligned.detach().clone().requires_grad_(True)
    h_anti = (-k_aligned.detach()).clone().requires_grad_(True)
    h_huge = (k_aligned.detach() * 1e5).clone().requires_grad_(True)

    alpha_pos, gv_pos = anc.compute_qk_gate(h_aligned, e_cue)
    alpha_neg, gv_neg = anc.compute_qk_gate(h_anti, e_cue)
    alpha_huge, gv_huge = anc.compute_qk_gate(h_huge, e_cue)

    for alpha_t, gv_t in ((alpha_pos, gv_pos), (alpha_neg, gv_neg), (alpha_huge, gv_huge)):
        assert torch.isfinite(alpha_t).all() and torch.isfinite(gv_t).all()
        assert bool(((alpha_t > 0.0) & (alpha_t < 1.0)).all())

    assert float(alpha_pos.mean().item()) > 0.85
    assert float(alpha_neg.mean().item()) < 0.15
    assert bool((alpha_pos > alpha_neg).all())

    # Gradients flow cleanly through both `h` and `e_cue` and QK parameters
    (gv_pos.square().sum() + alpha_pos.sum()).backward()
    assert h_aligned.grad is not None and torch.isfinite(h_aligned.grad).all()
    assert float(h_aligned.grad.abs().max().item()) > 0.0
    assert e_cue.grad is not None and torch.isfinite(e_cue.grad).all()
    assert float(e_cue.grad.abs().max().item()) > 0.0
    assert anc.key_proj.weight.grad is not None and float(anc.key_proj.weight.grad.abs().max().item()) > 0.0
    assert anc.val_proj.weight.grad is not None and float(anc.val_proj.weight.grad.abs().max().item()) > 0.0


# ==============================================================================
# 3c. Shield 4: WISE Activation Scope Gate + Relative Norm Cap (`<= 0.03`)
# ==============================================================================
def test_shield4_wise_scope_gate_and_relative_norm_cap():
    torch.manual_seed(404)
    d_model = 64
    cfg = _toy_config(d_model=d_model, scope_threshold=0.65, max_rel_delta_norm=0.03)
    bank = AnchoredMoEEngramBank(cfg)
    _activate_nonzero_weights(bank, scale=1.0, gamma_val=1.0)
    bank.eval()

    # Construct cleanly separated orthogonal subspaces: `[:32]` = general tokens, `[32:]` = domain tokens
    h_general = torch.zeros(2, 6, d_model)
    h_general[..., :32] = torch.randn(2, 6, 32)
    h_domain = torch.zeros(2, 6, d_model)
    h_domain[..., 32:] = F.normalize(torch.randn(2, 6, 32), dim=-1) * 4.0

    # Register domain prototypes -> general tokens are strictly orthogonal (`cos == 0 < 0.65`)
    bank.register_scope_prototypes(15, h_domain.reshape(-1, d_model))
    ids = torch.randint(0, 1000, (2, 6))

    delta_gen, aux_gen = bank(15, h_general, input_ids=ids, return_aux=True)
    delta_dom, aux_dom = bank(15, h_domain, input_ids=ids, return_aux=True)
    assert torch.equal(delta_gen, torch.zeros_like(h_general))
    assert bool((~aux_gen.in_scope_mask).all())
    assert bool(aux_dom.in_scope_mask.all())
    assert float(delta_dom.norm(dim=-1).min().item()) > 0.0

    # Verify `state_dict` -> `load_state_dict` round-trip preserves dynamic `scope_prototypes` buffer
    sd = {k: v.clone() for k, v in bank.state_dict().items()}
    reloaded = AnchoredMoEEngramBank(cfg)
    reloaded.load_state_dict(sd)
    reloaded.eval()
    assert torch.equal(reloaded(15, h_general, input_ids=ids), torch.zeros_like(h_general))
    assert torch.equal(reloaded(15, h_domain, input_ids=ids), delta_dom)

    # Clear prototypes -> reverts cleanly to unrestricted pass-through
    bank.clear_scope_prototypes(15)
    assert float(bank(15, h_general, input_ids=ids).norm(dim=-1).min().item()) > 0.0

    # Relative norm cap `||delta|| / ||h|| <= 0.03 + 1e-6` even under HUGE weights (`1e4`) and `gamma=100`!
    with torch.no_grad():
        anc = bank.anchor(15)
        anc.routed_down_proj.mul_(1e4)
        anc.shared_down_proj.weight.mul_(1e4)
        anc.gamma.fill_(100.0)
    h_stress = torch.randn(3, 8, d_model) * 3.0
    ids_stress = torch.randint(0, 1000, (3, 8))
    delta_capped, aux_capped = bank(15, h_stress, input_ids=ids_stress, return_aux=True)
    ratios = delta_capped.norm(dim=-1) / h_stress.norm(dim=-1)
    assert torch.isfinite(delta_capped).all()
    assert bool((ratios <= 0.03 + 1e-6).all()), f"max ratio {float(ratios.max().item())} exceeded 0.03 + 1e-6"
    assert bool((ratios > 0.029).all()), "expected huge weights to saturate the 0.03 norm cap"
    assert float(aux_capped.pre_cap_rel_norm.min().item()) > 1.0
    assert float(aux_capped.post_cap_rel_norm.max().item()) <= 0.03 + 1e-6


# ==============================================================================
# 3d. Shield 5: Independent Sigmoid + `s_null` + Matryoshka + Module Dropout
# ==============================================================================
def test_shield5_independent_sigmoid_null_sink_matryoshka_and_dropout():
    torch.manual_seed(505)
    cfg = _toy_config(
        d_model=32,
        num_experts=16,
        top_k=8,
        router_threshold=0.1,
        module_drop_prob=0.15,
        elastic_training=True,
    )
    anc = ZipfianTieredMoEEngram(cfg, anchor_layer=15, own_tier1=True)
    with torch.no_grad():
        anc.gamma.fill_(0.5)
    anc.eval()

    h = torch.randn(2, 10, cfg.d_model)
    ids = torch.randint(0, 1000, (2, 10))

    # Sweep `N_user in {0, 4, 8, 16}` x `top_k in {1, 2, 4, 8}` including adversarial huge logits & tiny `s_null_raw`
    for s_null_raw_val, router_bias_val in ((0.0, 0.0), (-100.0, 50.0)):
        with torch.no_grad():
            anc.s_null_raw.fill_(s_null_raw_val)
            anc.router.bias.fill_(router_bias_val)
        for n_user in (0, 4, 8, 16):
            for k_val in (1, 2, 4, 8):
                delta, aux = anc(h, input_ids=ids, active_experts=n_user, active_top_k=k_val, return_aux=True)
                g_sum = aux.route.full_weights.sum(dim=-1)
                assert aux.route.full_weights.shape == (2, 10, n_user)
                assert float(aux.route.s_null.item()) > 0.0
                assert torch.isfinite(delta).all()
                assert torch.isfinite(g_sum).all()
                assert bool((aux.route.full_weights >= 0.0).all())
                assert bool(((g_sum >= 0.0) & (g_sum < 1.0)).all()), (
                    f"sum g_hat violated [0, 1) for N={n_user}, K={k_val}: max={float(g_sum.max().item())}"
                )
                assert torch.allclose(g_sum, aux.route.total_gate.squeeze(-1), atol=1e-6)
                if n_user == 0:
                    assert torch.equal(delta, torch.zeros_like(h))
                    assert float(g_sum.abs().max().item()) == 0.0

    # Strict Matryoshka prefix isolation: corrupting experts `>= 8` with NaN MUST NOT affect `active_experts=8`!
    with torch.no_grad():
        anc.s_null_raw.fill_(0.0)
        anc.router.bias.fill_(1.0)
    ref_n8 = anc(h, input_ids=ids, active_experts=8, active_top_k=4).clone()
    saved_tail = anc.routed_down_proj[8:].clone()
    with torch.no_grad():
        anc.routed_down_proj[8:].fill_(float("nan"))
    out_n8 = anc(h, input_ids=ids, active_experts=8, active_top_k=4)
    assert torch.equal(out_n8, ref_n8)
    with torch.no_grad():
        anc.routed_down_proj[8:].copy_(saved_tail)

    # All scores `<= tau`: MUST yield exact `0.0` (zero NaN / zero div-by-zero!)
    with torch.no_grad():
        anc.router.bias.fill_(-30.0)
    delta_below, aux_below = anc(h, input_ids=ids, active_experts=16, active_top_k=4, return_aux=True)
    assert torch.isfinite(delta_below).all()
    assert torch.equal(delta_below, torch.zeros_like(h))
    assert torch.equal(aux_below.route.full_weights, torch.zeros_like(aux_below.route.full_weights))
    assert float(aux_below.route.total_gate.abs().max().item()) == 0.0

    # Training module dropout (`p=0.15`) + Elastic Matryoshka sampling (`elastic_training=True`)
    with torch.no_grad():
        anc.router.bias.fill_(1.0)
    anc.train()
    h_big = torch.randn(400, 4, cfg.d_model)
    ids_big = torch.randint(0, 1000, (400, 4))
    delta_tr, aux_tr = anc(h_big, input_ids=ids_big, active_experts=16, active_top_k=4, return_aux=True)
    drop_frac = float((~aux_tr.module_keep_mask).float().mean().item())
    assert 0.08 < drop_frac < 0.25, f"expected ~0.15 module drop rate, got {drop_frac}"
    dropped_rows = (~aux_tr.module_keep_mask.squeeze(-1).squeeze(-1))
    assert torch.equal(delta_tr[dropped_rows], torch.zeros_like(delta_tr[dropped_rows]))

    # Elastic Matryoshka prefix sampling draws diverse nested `(N_batch, K_batch)` during `train()`
    seen_n: set[int] = set()
    seen_k: set[int] = set()
    for _ in range(40):
        _, aux_el = anc(h[:1, :2], input_ids=ids[:1, :2], force_module_drop=False, return_aux=True)
        seen_n.add(aux_el.route.active_experts)
        seen_k.add(aux_el.route.active_top_k)
        assert aux_el.route.active_top_k <= min(cfg.top_k, aux_el.route.active_experts)
    assert len(seen_n) >= 2 and len(seen_k) >= 2

    # In `eval()` mode, never drops and deterministically uses full `(num_experts, top_k)`
    anc.eval()
    _, aux_ev = anc(h_big[:8], input_ids=ids_big[:8], return_aux=True)
    assert bool(aux_ev.module_keep_mask.all())
    assert aux_ev.route.active_experts == cfg.num_experts
    assert aux_ev.route.active_top_k == cfg.top_k


# ==============================================================================
# 4. Causal N-Gram Hashing & `O(1)` `rollback_conv_state()` Speculative Rejection
# ==============================================================================
def test_causal_ngram_hashing_and_conv1d_speculative_rollback():
    torch.manual_seed(606)
    cfg = _toy_config(d_model=32, anchor_layers=(15, 19), min_active_pos=3, conv_kernel_size=4)
    bank = AnchoredMoEEngramBank(cfg)
    _activate_nonzero_weights(bank, scale=0.8, gamma_val=0.4)
    bank.eval()

    bsz, seq_len = 2, 12
    h = torch.randn(bsz, seq_len, cfg.d_model)
    ids = torch.randint(0, 248_070, (bsz, seq_len), dtype=torch.long)

    # 4a. Strict causality across every prefix cut `t`: mutating `ids[:, t+1:]` produces exact `0.0` diff
    # on N-gram hashes, `export_ngram_cues()`, and causal `conv1d` features, and `< 1e-7` (<= 1 ULP BLAS
    # batch-tiling) on full routed SwiGLU output!
    anc15 = bank.anchor(15)
    base_hashes = compute_causal_ngram_hashes(ids, cfg.tier1a_buckets, cfg.tier1b_buckets)
    base_cues = bank.export_ngram_cues(ids)
    _, base_gv = anc15.compute_qk_gate(h, base_cues)
    base_conv = anc15._apply_causal_conv1d(
        base_gv,
        pass_idx=0,
        use_conv_cache=False,
        conv_state=None,
        token_window=None,
        pos_start=0,
        cache_dtype=h.dtype,
    )
    base_out = bank(15, h, input_ids=ids)

    for t in range(seq_len - 1):
        ids_mut = ids.clone()
        ids_mut[:, t + 1 :] = (ids_mut[:, t + 1 :] + 13_337) % 248_070
        mut_hashes = compute_causal_ngram_hashes(ids_mut, cfg.tier1a_buckets, cfg.tier1b_buckets)
        for bh, mh in zip(base_hashes, mut_hashes):
            assert torch.equal(bh[:, : t + 1], mh[:, : t + 1])
        mut_cues = bank.export_ngram_cues(ids_mut)
        assert torch.equal(base_cues[:, : t + 1], mut_cues[:, : t + 1])
        _, mut_gv = anc15.compute_qk_gate(h, mut_cues)
        mut_conv = anc15._apply_causal_conv1d(
            mut_gv,
            pass_idx=0,
            use_conv_cache=False,
            conv_state=None,
            token_window=None,
            pos_start=0,
            cache_dtype=h.dtype,
        )
        assert torch.equal(base_conv[:, : t + 1], mut_conv[:, : t + 1])
        mut_out = bank(15, h, input_ids=ids_mut)
        assert float((base_out[:, : t + 1] - mut_out[:, : t + 1]).abs().max().item()) < 1e-7

    # 4b. Speculative draft verification & `O(1)` `rollback_conv_state(keep_tokens)` across ALL `keep in 0..K`
    t_pre, k_draft, t_cont = 6, 5, 4
    h_pre = torch.randn(bsz, t_pre, cfg.d_model)
    ids_pre = torch.randint(0, 248_070, (bsz, t_pre), dtype=torch.long)

    h_draft = torch.randn(bsz, k_draft, cfg.d_model)
    ids_draft = torch.randint(0, 248_070, (bsz, k_draft), dtype=torch.long)

    h_cont = torch.randn(bsz, t_cont, cfg.d_model)
    ids_cont = torch.randint(0, 248_070, (bsz, t_cont), dtype=torch.long)

    for keep in range(k_draft + 1):
        bank.reset_conv_state()
        # Step 1: Prefill prefix
        out_pre_p0 = bank(15, h_pre, input_ids=ids_pre, pass_idx=0, use_conv_cache=True)
        out_pre_p1 = bank(15, h_pre * 0.9, input_ids=ids_pre, pass_idx=1, use_conv_cache=True)
        # Step 2: Parallel verification of `K` draft tokens (trailing `K - keep` tokens will be rejected!)
        out_draft_p0 = bank(15, h_draft, input_ids=ids_draft, pass_idx=0, use_conv_cache=True)
        out_draft_p1 = bank(15, h_draft * 0.9, input_ids=ids_draft, pass_idx=1, use_conv_cache=True)
        # Step 3: O(1) speculative rejection rollback across both passes!
        bank.rollback_conv_state(keep, layer_idx=15)
        st0 = bank.anchor(15).get_conv_state(0)
        assert st0 is not None
        assert st0.conv_buffer.shape == (bsz, cfg.d_model, cfg.conv_kernel_size - 1)
        assert st0.pos_cursor == t_pre + keep
        # Step 4: Real continuation after accepted prefix
        out_cont_p0 = bank(15, h_cont, input_ids=ids_cont, pass_idx=0, use_conv_cache=True)
        out_cont_p1 = bank(15, h_cont * 0.9, input_ids=ids_cont, pass_idx=1, use_conv_cache=True)

        # Compare against exact monolithic recomputation on `[prefix, draft[:keep], continuation]`
        h_exact = torch.cat([h_pre, h_draft[:, :keep], h_cont], dim=1)
        ids_exact = torch.cat([ids_pre, ids_draft[:, :keep], ids_cont], dim=1)
        ref_p0 = bank(15, h_exact, input_ids=ids_exact, pass_idx=0, use_conv_cache=False)
        ref_p1 = bank(15, h_exact * 0.9, input_ids=ids_exact, pass_idx=1, use_conv_cache=False)

        streamed_p0 = torch.cat([out_pre_p0, out_draft_p0[:, :keep], out_cont_p0], dim=1)
        streamed_p1 = torch.cat([out_pre_p1, out_draft_p1[:, :keep], out_cont_p1], dim=1)
        diff_p0 = float((streamed_p0 - ref_p0).abs().max().item())
        diff_p1 = float((streamed_p1 - ref_p1).abs().max().item())
        assert diff_p0 < 1e-6, f"keep={keep} pass-0 rollback max_diff={diff_p0} >= 1e-6"
        assert diff_p1 < 1e-6, f"keep={keep} pass-1 rollback max_diff={diff_p1} >= 1e-6"

    # Out-of-range rollback guard
    with pytest.raises(ValueError, match="keep_tokens"):
        bank.rollback_conv_state(999, layer_idx=15)

    # Multi-anchor bank-wide rollback (`layer_idx=None`), live `bf16` state bytes, empty/zero-norm safety
    bank.reset_conv_state()
    h_bf16 = torch.randn(1, 5, cfg.d_model, dtype=torch.bfloat16)
    ids_bf16 = torch.randint(0, 1000, (1, 5), dtype=torch.long)
    _ = bank(15, h_bf16, input_ids=ids_bf16, use_conv_cache=True)
    _ = bank(19, h_bf16, input_ids=ids_bf16, use_conv_cache=True)
    rolled_all = bank.rollback_conv_state(2)
    assert isinstance(rolled_all, dict) and set(rolled_all.keys()) == {15, 19}
    st_bf16 = bank.anchor(15).conv_state
    assert st_bf16 is not None and st_bf16.dtype == torch.bfloat16
    assert st_bf16.numel() * st_bf16.element_size() == bank.conv_state_bytes_per_anchor(batch_size=1, dtype_bytes=2)

    # Zero-norm tokens & empty `T=0` sequence produce exact `0.0` with finite zero-NaN gradients
    h_zero = torch.zeros(2, 4, cfg.d_model, dtype=torch.float32, requires_grad=True)
    out_zero = bank(15, h_zero, input_ids=ids_pre[:, :4])
    assert torch.equal(out_zero, torch.zeros_like(h_zero))
    out_zero.sum().backward()
    assert h_zero.grad is not None and torch.isfinite(h_zero.grad).all()
    assert torch.equal(bank(15, torch.empty(2, 0, cfg.d_model)), torch.empty(2, 0, cfg.d_model))


# ==============================================================================
# 5. `export_ngram_cues` (Zero-SwiGLU) & Exact `2048`-D Parameter/State Formulas
# ==============================================================================
def test_export_ngram_cues_zero_swiglu_and_exact_2048d_formulas():
    torch.manual_seed(707)
    cfg_toy = _toy_config(d_model=32, anchor_layers=(15, 19, 23))
    bank_toy = AnchoredMoEEngramBank(cfg_toy)
    _activate_nonzero_weights(bank_toy, scale=0.5, gamma_val=0.2)

    # Confirm `export_ngram_cues()` NEVER triggers any anchor/router/conv/shared-SwiGLU module!
    fired: list[str] = []
    handles = []
    for lyr in cfg_toy.anchor_layers:
        anc = bank_toy.anchor(lyr)
        for sub_name, sub_mod in (
            (f"L{lyr}.anchor", anc),
            (f"L{lyr}.router", anc.router),
            (f"L{lyr}.conv1d", anc.conv1d),
            (f"L{lyr}.shared_gate", anc.shared_gate_proj),
        ):
            handles.append(
                sub_mod.register_forward_hook(lambda _m, _i, _o, tag=sub_name: fired.append(tag))
            )
    try:
        ids = torch.randint(0, 1000, (2, 7))
        cues = bank_toy.export_ngram_cues(ids)
        assert cues.shape == (2, 7, cfg_toy.tier1_dim)
        assert float(cues.abs().max().item()) > 0.0
        assert fired == [], f"export_ngram_cues unexpectedly executed SwiGLU/anchor hooks: {fired}"
    finally:
        for handle in handles:
            handle.remove()

    # Exact parameter-count parity between closed-form `param_summary()` and live `sum(p.numel())`!
    actual_bank_params = sum(p.numel() for p in bank_toy.parameters())
    assert bank_toy.param_summary()["total_params"] == actual_bank_params

    standalone = ZipfianTieredMoEEngram(cfg_toy, anchor_layer=15, own_tier1=True)
    assert standalone.param_summary()["total_params"] == sum(p.numel() for p in standalone.parameters())
    assert bank_toy.anchor(15).param_summary()["total_params"] == sum(
        p.numel() for p in bank_toy.anchor(15).parameters()
    )

    # Exact `2048`-D closed-form formula verification across all 3 verified presets (zero 7 GB alloc!)
    compact = EngramConfig.compact()
    native = EngramConfig.native_grain()
    spark_x = EngramConfig.full_spark_x()

    s_compact = compact.param_summary()
    s_native = native.param_summary()
    s_spark = spark_x.param_summary()

    # Compact: 32/6/1024/1024 -> `1.25B` MoE total / `+0.529B` active (12 virtual visits)
    assert s_compact["num_anchors"] == 6 and s_compact["num_virtual_visits"] == 12
    assert math.isclose(s_compact["moe_total_params_b"], 1.246101702, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_compact["moe_total_params_b"]), 2) == 1.25
    assert math.isclose(s_compact["moe_active_params_b"], 0.529269132, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_compact["moe_active_params_b"]), 3) == 0.529
    assert math.isclose(float(s_compact["nvfp4_moe_gib"]), 0.6528, abs_tol=1e-3)

    # Native-Grain: 64/8/512/1024 -> `1.25B` MoE total / `+0.379B` active
    assert math.isclose(s_native["moe_total_params_b"], 1.246495110, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_native["moe_total_params_b"]), 2) == 1.25
    assert math.isclose(s_native["moe_active_params_b"], 0.379061004, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_native["moe_active_params_b"]), 3) == 0.379
    assert math.isclose(float(s_native["nvfp4_moe_gib"]), 0.6530, abs_tol=1e-3)

    # Full Spark-X: 32/7/1536/2048 -> `1.89B` MoE total / `+0.945B` active (`0.085 GB` shared + `0.446 GB` routed)
    assert math.isclose(s_spark["moe_total_params_b"], 1.887830214, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_spark["moe_total_params_b"]), 2) == 1.89
    assert math.isclose(s_spark["moe_active_params_b"], 0.944505228, rel_tol=0.0, abs_tol=1e-9)
    assert round(float(s_spark["moe_active_params_b"]), 3) == 0.945
    assert s_spark["shared_active_params"] == 150_994_944
    assert s_spark["routed_active_params"] == 792_723_456
    assert math.isclose(float(s_spark["nvfp4_shared_active_gb"]), 0.08493, abs_tol=1e-4)
    assert math.isclose(float(s_spark["nvfp4_routed_active_gb"]), 0.44591, abs_tol=1e-4)
    assert math.isclose(float(s_spark["nvfp4_moe_gib"]), 0.9890, abs_tol=1e-3)

    # Exact `12 KiB/anchor` `conv1d(k=4)` rolling state (`3 * 2048 * 2 B = 12,288 B`, `72 KiB` total across 6 anchors)
    for preset_cfg, summary in ((compact, s_compact), (native, s_native), (spark_x, s_spark)):
        assert preset_cfg.conv_state_bytes_per_anchor() == 12_288
        assert preset_cfg.conv_state_bytes() == 73_728
        assert summary["conv_state_bytes_per_anchor"] == 12_288
        assert summary["conv_state_kib_per_anchor"] == 12.0
        assert summary["conv_state_bytes_total"] == 73_728


# ==============================================================================
# 6. Single-GPU Presets (`lora_matched`, `blackwell_sparse`, `blackwell_early_core`) & `from_dict`
# ==============================================================================
def test_single_gpu_presets_from_dict_and_exports():
    # Verify `qloop.memory` re-exports all `engram.py` symbols including `EngramSMFTracker`
    for sym in (
        "AnchoredMoEEngramBank",
        "EngramConfig",
        "EngramConvState",
        "EngramForwardAux",
        "EngramRouteOutput",
        "EngramSMFTracker",
        "Tier1NgramTable",
        "ZipfianTieredMoEEngram",
        "compute_causal_ngram_hashes",
        "signed_sqrt",
    ):
        assert hasattr(qmem, sym) and sym in qmem.__all__

    # 1. `lora_matched`: ~20.25M MoE total, ~25.58M total, +3.74M active at d=1
    lm = EngramConfig.lora_matched()
    assert (lm.num_experts, lm.top_k, lm.moe_intermediate_size, lm.shared_intermediate_size) == (16, 2, 32, 32)
    assert (lm.tier1a_buckets, lm.tier1b_buckets, lm.tier1_dim) == (4096, 12288, 128)
    s_lm = lm.param_summary(num_passes=1)
    assert math.isclose(s_lm["moe_total_params"] / 1e6, 20.250726, abs_tol=1e-6)
    assert math.isclose(s_lm["total_params"] / 1e6, 25.579634, abs_tol=1e-5)
    assert math.isclose(s_lm["moe_active_params"] / 1e6, 3.735654, abs_tol=1e-6)

    # 2. `blackwell_sparse`: ~311.82M MoE total, ~334.98M total, ~0.18 GiB NVFP4
    bs = EngramConfig.blackwell_sparse()
    assert (bs.num_experts, bs.top_k, bs.moe_intermediate_size, bs.shared_intermediate_size) == (32, 4, 256, 256)
    assert (bs.tier1a_buckets, bs.tier1b_buckets, bs.tier1_dim) == (16384, 49152, 256)
    s_bs = bs.param_summary()
    assert math.isclose(s_bs["moe_total_params"] / 1e6, 311.820486, abs_tol=1e-6)
    assert math.isclose(s_bs["total_params"] / 1e6, 334.975186, abs_tol=1e-5)
    nvfp4_total_gib = (s_bs["total_params"] * 0.5625) / float(1024**3)
    assert 0.16 <= nvfp4_total_gib <= 0.19

    # 3. `blackwell_early_core`: Layer-2 early lexical offload + core boundaries, strictly excluding Coda >= 36
    bec = EngramConfig.blackwell_early_core()
    assert bec.anchor_layers == (2, 15, 19, 23, 27, 31, 35)
    assert all(lyr < 36 for lyr in bec.anchor_layers)
    assert (bec.num_experts, bec.top_k, bec.moe_intermediate_size, bec.shared_intermediate_size) == (32, 4, 256, 256)

    # 4. `from_dict({"preset": ...})` resolution, overrides, `to_dict()` round-trip, and unknown preset guard
    parsed_lm = EngramConfig.from_dict(
        {"preset": "lora_matched", "use_aux_free_balance": True, "num_passes": 1, "balance_update_rate": 2e-3}
    )
    assert parsed_lm.num_experts == 16 and parsed_lm.top_k == 2
    assert parsed_lm.use_aux_free_balance is True
    assert parsed_lm.num_passes == 1
    assert parsed_lm.balance_update_rate == pytest.approx(2e-3)
    assert EngramConfig.from_dict(parsed_lm.to_dict()) == parsed_lm

    parsed_bec = EngramConfig.from_dict({"preset": "blackwell_early_core", "d_model": 64})
    assert parsed_bec.anchor_layers == (2, 15, 19, 23, 27, 31, 35)
    assert parsed_bec.d_model == 64

    with pytest.raises(ValueError, match="unknown engram preset"):
        EngramConfig.from_dict({"preset": "nonexistent_preset_xyz"})
    with pytest.raises(ValueError, match="unknown engram"):
        EngramConfig.from_dict({"preset": "lora_matched", "bogus_key": 1})
    with pytest.raises(ValueError, match="balance_update_rate"):
        _toy_config(balance_update_rate=-0.01)
    with pytest.raises(ValueError, match="balance_bias_clamp"):
        _toy_config(balance_bias_clamp=-1.0)


# ==============================================================================
# 7. Shield 6: Auxiliary-Loss-Free Dynamic Load-Balance Bias (`arXiv:2408.15664`)
# ==============================================================================
def test_shield6_aux_free_load_balance_bias():
    torch.manual_seed(808)
    cfg = _toy_config(
        d_model=32,
        anchor_layers=(15, 19),
        num_experts=8,
        top_k=2,
        router_threshold=0.1,
        use_aux_free_balance=True,
        balance_update_rate=0.1,
        balance_bias_clamp=0.5,
    )
    bank = AnchoredMoEEngramBank(cfg)
    anc = bank.anchor(15)
    bank.eval()

    # Non-gradient buffer initialized to zeros and NOT counted in `.parameters()`
    assert anc.router_load_bias.shape == (8,)
    assert anc.router_load_bias.dtype == torch.float32
    assert not anc.router_load_bias.requires_grad
    assert torch.equal(anc.router_load_bias, torch.zeros(8))
    assert bank.param_summary()["total_params"] == sum(p.numel() for p in bank.parameters())

    # Force imbalanced routing: experts 0 & 1 always have slightly higher sigmoid score than 2..7
    with torch.no_grad():
        anc.router.weight.zero_()
        anc.router.bias.copy_(torch.tensor([0.8, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]))

    x = torch.randn(4, 6, cfg.d_model)
    ro0 = anc.route(x)
    # `_last_route` is detached (zero autograd graph leak)
    assert anc._last_route is not None
    assert anc._last_route.top_weights.grad_fn is None and not anc._last_route.top_weights.requires_grad
    assert bool(((ro0.top_indices == 0) | (ro0.top_indices == 1)).all())

    # Capture exact output weights when experts (0, 1) are selected with zero bias
    w_ref = ro0.top_weights.clone()

    # Apply 1 balance update -> overloaded experts (0, 1) decrease by -0.1, underloaded (2..7) increase by +0.1
    anc.update_load_balance_bias(ro0)
    assert torch.allclose(anc.router_load_bias[:2], torch.full((2,), -0.1), atol=1e-6)
    assert torch.allclose(anc.router_load_bias[2:], torch.full((6,), +0.1), atol=1e-6)

    # Small bias that keeps same selected experts MUST NOT alter output routing weights!
    with torch.no_grad():
        anc.router_load_bias.copy_(torch.tensor([0.05, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    ro_same = anc.route(x)
    assert torch.equal(ro_same.top_indices, ro0.top_indices)
    assert torch.equal(ro_same.top_weights, w_ref), "router_load_bias must NEVER alter output routing weight values"

    # Repeated updates shift routing load away from experts (0, 1) and respect clamp `[-0.5, +0.5]`
    with torch.no_grad():
        anc.router_load_bias.zero_()
    for _ in range(10):
        ro_step = anc.route(x)
        anc.update_load_balance_bias(ro_step)
    assert float(anc.router_load_bias.abs().max().item()) <= cfg.balance_bias_clamp + 1e-6
    ro_shifted = anc.route(x)
    assert not bool(((ro_shifted.top_indices == 0) | (ro_shifted.top_indices == 1)).all()), (
        "aux-free balance bias should shift selection to underloaded experts"
    )

    # CRITICAL: positive bias MUST NEVER wake up zeroed `s_i <= tau` or null-sink tokens, and
    # `update_load_balance_bias` MUST be an exact no-op when zero active tokens exist!
    with torch.no_grad():
        anc.router.bias.fill_(-30.0)  # all sigmoid probs << 0.1 -> s_thresh == 0
        anc.router_load_bias.fill_(0.5)
    bias_before = anc.router_load_bias.clone()
    ro_dead = anc.route(x)
    assert torch.equal(ro_dead.top_weights, torch.zeros_like(ro_dead.top_weights))
    assert float(ro_dead.total_gate.abs().max().item()) == 0.0
    anc.update_load_balance_bias(ro_dead)
    assert torch.equal(anc.router_load_bias, bias_before), "zero active tokens must be a strict no-op"

    # Mixed active/inactive experts: negative bias on active experts must NEVER swap in zeroed inactive experts
    with torch.no_grad():
        anc.router.bias.copy_(torch.tensor([0.5, 0.4, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0]))
        anc.router_load_bias.copy_(torch.tensor([-0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]))
    ro_mix = anc.route(x)
    assert bool(((ro_mix.top_indices == 0) | (ro_mix.top_indices == 1)).all())
    assert bool((ro_mix.top_weights > 0.0).all())

    # Bank-level `update_load_balance_bias()` updates all active anchors cleanly
    with torch.no_grad():
        anc.router.bias.copy_(torch.tensor([0.8, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]))
        anc.router_load_bias.zero_()
        bank.anchor(19).router_load_bias.zero_()
    ids = torch.randint(0, 1000, (4, 6))
    _ = bank(15, x, input_ids=ids)
    _ = bank(19, x, input_ids=ids)
    updated_map = bank.update_load_balance_bias()
    assert set(updated_map.keys()) == {15, 19}
    assert float(bank.anchor(15).router_load_bias.abs().max().item()) > 0.0


# ==============================================================================
# 8. Anti-Collapse `EngramSMFTracker` (TF-IDF Sparse Grad Mask + Freq Reg Loss)
# ==============================================================================
def test_smf_tracker_sparse_grad_mask_and_frequency_reg_loss():
    torch.manual_seed(909)
    cfg = _toy_config(
        d_model=32,
        anchor_layers=(15, 19),
        num_experts=8,
        top_k=4,
        tier1a_buckets=64,
        tier1b_buckets=128,
        tier1_dim=16,
        elastic_training=False,
        module_drop_prob=0.0,
    )
    bank = AnchoredMoEEngramBank(cfg)
    _activate_nonzero_weights(bank, scale=0.4, gamma_val=0.5)
    bank.train()

    tracker = EngramSMFTracker.from_bank(bank, capture_ref=True)
    assert tracker.ref_state is not None

    # Exact TF-IDF formula check: `TF(i) * log((B + 1) / (df(i) + 1))`
    bc = torch.tensor([4.0, 4.0, 0.0, 2.0])
    df = torch.tensor([0.0, 5.0, 0.0, 9.0])
    scores = tracker.compute_tfidf_scores(bc, df, bg_batches=9)
    expected = torch.tensor(
        [
            4.0 * math.log(10.0 / 1.0),
            4.0 * math.log(10.0 / 6.0),
            0.0,
            2.0 * math.log(10.0 / 10.0),
        ]
    )
    assert torch.allclose(scores, expected, atol=1e-6)

    # Record 5 background batches heavily hitting tokens [1..12] and experts [0, 1, 2, 3]
    bg_ids = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4], [5, 6, 7, 8, 5, 6, 7, 8]], dtype=torch.long)
    for _ in range(5):
        tracker.record_background_batch(
            bank,
            bg_ids,
            expert_usage_by_layer={15: [0, 1, 2, 3], 19: [0, 1, 2, 3]},
        )
    assert tracker.bg_batches == 5
    # Presence counted ONCE per batch despite repeated tokens inside `bg_ids`
    assert float(tracker.bg_tier1a_df.max().item()) == 5.0
    assert torch.equal(tracker.bg_expert_df[15][:4], torch.full((4,), 5.0))
    assert torch.equal(tracker.bg_expert_df[15][4:], torch.zeros(4))

    # Forward + backward on domain batch activating ALL 8 experts (bias ensures experts 4..7 active too)
    with torch.no_grad():
        for lyr in bank.anchor_layers:
            bank.anchor(lyr).router.bias.fill_(1.5)
    # Domain batch mixes background tokens + novel domain tokens [50..65]
    dom_ids = torch.tensor([[1, 2, 50, 51, 52, 53, 54, 55], [3, 4, 56, 57, 58, 59, 60, 61]], dtype=torch.long)
    h = torch.randn(2, 8, cfg.d_model)
    target = torch.randn_like(h)
    d15 = bank(15, h, input_ids=dom_ids, force_module_drop=False)
    d19 = bank(19, h + d15, input_ids=dom_ids, force_module_drop=False)
    # Directional loss retains full tangent gradient even when Shield 4b norm-caps delta
    loss = (d15 * target).sum() + (d19 * target).sum()
    loss.backward()

    # Capture weights before step
    before = {n: p.detach().clone() for n, p in bank.named_parameters()}
    opt = torch.optim.SGD(list(bank.parameters()), lr=0.1)

    report = tracker.apply_sparse_grad_mask(
        bank,
        input_ids=dom_ids,
        top_t_tier1a=4,
        top_t_tier1b=6,
        top_k_experts=2,
        freeze_shared_and_router=True,
    )
    assert report["tier1a_updated"] <= 4
    assert report["tier1a_updated"] + report["tier1a_zeroed"] == cfg.tier1a_buckets
    assert report["tier1b_updated"] <= 6
    assert report["tier1b_updated"] + report["tier1b_zeroed"] == cfg.tier1b_buckets
    assert report["experts_updated_total"] + report["experts_zeroed_total"] == len(bank.anchor_layers) * cfg.num_experts

    sel_1a = set(report["tier1a_selected_indices"])
    sel_1b = set(report["tier1b_selected_indices"])
    assert len(sel_1a) == report["tier1a_updated"] > 0
    assert len(sel_1b) == report["tier1b_updated"] > 0

    # Verify EXACT 0.0 gradients on every un-selected Tier-1 row, routed expert slice, and shared/router/qk_conv
    g1a = bank.tier1.tier1a_embed.weight.grad
    g1b = bank.tier1.tier1b_embed.weight.grad
    assert g1a is not None and g1b is not None
    for row in range(cfg.tier1a_buckets):
        if row not in sel_1a:
            assert float(g1a[row].abs().max().item()) == 0.0
    for row in range(cfg.tier1b_buckets):
        if row not in sel_1b:
            assert float(g1b[row].abs().max().item()) == 0.0

    for lyr in bank.anchor_layers:
        anc = bank.anchor(lyr)
        sel_e = set(report["selected_experts_by_layer"][lyr])
        assert len(sel_e) == report["experts_updated_by_layer"][lyr] > 0
        # High-DF background experts (0..3) have IDF=0, so rare experts (4..7) MUST be preferred if routed!
        for e in range(cfg.num_experts):
            if e not in sel_e:
                for p in (anc.routed_gate_proj, anc.routed_up_proj, anc.routed_down_proj):
                    assert p.grad is not None
                    assert float(p.grad[e].abs().max().item()) == 0.0
        for p in (
            anc.shared_gate_proj.weight,
            anc.shared_up_proj.weight,
            anc.shared_down_proj.weight,
            anc.router.weight,
            anc.router.bias,
            anc.s_null_raw,
            anc.key_proj.weight,
            anc.val_proj.weight,
            anc.conv1d.weight,
        ):
            if p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0

    # Take SGD step -> EXACT 0.0 weight delta on ALL un-selected rows/experts/frozen modules, non-zero on selected!
    opt.step()
    w1a_now = bank.tier1.tier1a_embed.weight.detach()
    w1a_ref = before["tier1.tier1a_embed.weight"]
    for row in range(cfg.tier1a_buckets):
        diff = float((w1a_now[row] - w1a_ref[row]).abs().max())
        if row in sel_1a:
            assert diff > 0.0
        else:
            assert diff == 0.0
    w1b_now = bank.tier1.tier1b_embed.weight.detach()
    w1b_ref = before["tier1.tier1b_embed.weight"]
    for row in range(cfg.tier1b_buckets):
        diff = float((w1b_now[row] - w1b_ref[row]).abs().max())
        if row in sel_1b:
            assert diff > 0.0
        else:
            assert diff == 0.0
    for lyr in bank.anchor_layers:
        anc = bank.anchor(lyr)
        sel_e = set(report["selected_experts_by_layer"][lyr])
        for pname in ("routed_gate_proj", "routed_up_proj", "routed_down_proj"):
            cur_p = getattr(anc, pname).detach()
            ref_p = before[f"anchors.L{lyr}.{pname}"]
            for e in range(cfg.num_experts):
                diff = float((cur_p[e] - ref_p[e]).abs().max())
                if e not in sel_e:
                    assert diff == 0.0
        # Selected experts received non-zero update on at least one routed projection
        for e in sel_e:
            max_sel_diff = max(
                float((getattr(anc, pn).detach()[e] - before[f"anchors.L{lyr}.{pn}"][e]).abs().max())
                for pn in ("routed_gate_proj", "routed_up_proj", "routed_down_proj")
            )
            assert max_sel_diff > 0.0
        assert torch.equal(anc.shared_down_proj.weight.detach(), before[f"anchors.L{lyr}.shared_down_proj.weight"])
        assert torch.equal(anc.router.weight.detach(), before[f"anchors.L{lyr}.router.weight"])

    # `frequency_reg_loss`: exact zero at ref, strictly monotonic in `df_bg` and displacement, finite grads
    ref_snap = bank.snapshot_slots(include_tier1=True, include_scope=False)
    ref_sd = {k: v.detach().clone() for k, v in bank.state_dict().items()}
    reg0_snap = tracker.frequency_reg_loss(bank, ref_snap, lam=1e-2)
    reg0_sd = tracker.frequency_reg_loss(bank, ref_sd, lam=1e-2)
    assert float(reg0_snap.item()) == 0.0
    assert float(reg0_sd.item()) == 0.0

    # Perturb expert 4 (`df_bg == 0`) -> exact 0.0 frequency penalty
    with torch.no_grad():
        bank.anchor(15).routed_down_proj[4].add_(1.0)
    assert float(tracker.frequency_reg_loss(bank, ref_snap, lam=1e-2).item()) == 0.0

    # Perturb expert 0 (`df_bg == 5`) by delta=1.0 -> exact `lam * log(1 + 5) * numel`
    bank.restore_slots(ref_snap)
    with torch.no_grad():
        bank.anchor(15).routed_down_proj[0].add_(1.0)
    reg_e0 = tracker.frequency_reg_loss(bank, ref_snap, lam=1e-2)
    expected_reg = 1e-2 * math.log(1.0 + 5.0) * float(bank.anchor(15).routed_down_proj[0].numel())
    assert math.isclose(float(reg_e0.item()), expected_reg, rel_tol=1e-5)
    assert math.isclose(float(tracker.frequency_reg_loss(bank, ref_sd, lam=1e-2).item()), expected_reg, rel_tol=1e-5)

    # Monotonic in `lam`, displacement, and `df_bg`, with clean gradients
    reg_2x_lam = tracker.frequency_reg_loss(bank, ref_snap, lam=2e-2)
    assert float(reg_2x_lam.item()) > float(reg_e0.item())
    bank.zero_grad(set_to_none=True)
    reg_e0.backward()
    g_e0 = bank.anchor(15).routed_down_proj.grad
    assert g_e0 is not None and torch.isfinite(g_e0).all()
    assert float(g_e0[0].abs().min().item()) > 0.0
    assert float(g_e0[4].abs().max().item()) == 0.0


# ==============================================================================
# 9. Transactional Slot Snapshot & Bit-Exact Rollback (`GUARD G4` Tier-3)
# ==============================================================================
def test_transactional_snapshot_and_restore_slots_bit_exact():
    torch.manual_seed(1010)
    cfg = _toy_config(d_model=32, anchor_layers=(15, 19), num_experts=8, top_k=2, use_aux_free_balance=True)
    bank = AnchoredMoEEngramBank(cfg)
    _activate_nonzero_weights(bank, scale=0.6, gamma_val=0.4)
    ids = torch.randint(0, 500, (2, 6))
    h = torch.randn(2, 6, cfg.d_model)
    # Register in-scope prototypes matching `h` so layer 15 produces non-zero baseline output
    bank.register_scope_prototypes(15, h.reshape(-1, cfg.d_model)[:4])
    with torch.no_grad():
        bank.anchor(15).router_load_bias.copy_(torch.linspace(-0.3, 0.3, 8))
    bank.eval()

    out15_before = bank(15, h, input_ids=ids).clone()
    out19_before = bank(19, h, input_ids=ids).clone()
    assert float(out15_before.abs().max().item()) > 0.0
    full_snap = bank.snapshot_slots()
    ref_params = {n: p.detach().clone() for n, p in bank.named_parameters()}
    ref_proto15 = bank.anchor(15).scope_prototypes.clone()
    ref_bias15 = bank.anchor(15).router_load_bias.clone()

    # Mutate everything including Tier-1, experts, bias, and scope_prototypes (different row count!)
    with torch.no_grad():
        for p in bank.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        bank.anchor(15).router_load_bias.fill_(1.5)
    bank.register_scope_prototypes(15, torch.randn(5, cfg.d_model), replace=True)
    bank.register_scope_prototypes(19, torch.randn(2, cfg.d_model), replace=True)
    assert not torch.equal(bank(15, h, input_ids=ids), out15_before)

    # Full transactional restore -> bit-exact `0.0` max_abs_diff everywhere!
    bank.restore_slots(full_snap)
    for n, p in bank.named_parameters():
        assert float((p.detach() - ref_params[n]).abs().max().item()) == 0.0
    assert torch.equal(bank.anchor(15).scope_prototypes, ref_proto15)
    assert bank.anchor(19).scope_prototypes.shape == (0, cfg.d_model)
    assert torch.equal(bank.anchor(15).router_load_bias, ref_bias15)
    assert torch.equal(bank(15, h, input_ids=ids), out15_before)
    assert torch.equal(bank(19, h, input_ids=ids), out19_before)

    # Partial transactional slice snapshot: ONLY layer 15 experts `[1, 3]` + scope (exclude Tier-1 & layer 19)
    partial_snap = bank.snapshot_slots(layer_ids=[15], expert_ids=[1, 3], include_tier1=False, include_scope=True)
    with torch.no_grad():
        bank.tier1.tier1a_embed.weight.add_(2.0)
        bank.anchor(15).routed_down_proj.add_(1.0)
        bank.anchor(15).router_load_bias.add_(0.25)
        bank.anchor(19).routed_down_proj.add_(1.0)
    bank.clear_scope_prototypes(15)
    mutated_t1a = bank.tier1.tier1a_embed.weight.detach().clone()
    mutated_e2 = bank.anchor(15).routed_down_proj.detach()[2].clone()
    mutated_l19 = bank.anchor(19).routed_down_proj.detach().clone()

    bank.restore_slots(partial_snap)
    # Snapshotted slices `[1, 3]` and `scope_prototypes` on layer 15 are bit-exact `0.0` restored
    ref_down15 = ref_params["anchors.L15.routed_down_proj"]
    for e in (1, 3):
        diff_e = float((bank.anchor(15).routed_down_proj.detach()[e] - ref_down15[e]).abs().max())
        assert diff_e == 0.0
        assert float((bank.anchor(15).router_load_bias[e] - ref_bias15[e]).abs().item()) == 0.0
    assert torch.equal(bank.anchor(15).scope_prototypes, ref_proto15)
    # Un-snapshotted slices (Tier-1, layer 15 expert 2, layer 19) stay untouched!
    assert torch.equal(bank.tier1.tier1a_embed.weight.detach(), mutated_t1a)
    assert torch.equal(bank.anchor(15).routed_down_proj.detach()[2], mutated_e2)
    assert torch.equal(bank.anchor(19).routed_down_proj.detach(), mutated_l19)


# ==============================================================================
# 10. `install_engram`, `build_stack` (`d=1` & `d=2` looped), Checkpoints & `s2_3` YAML
# ==============================================================================
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_install_engram_step0_identity_grads_and_lifecycle(dtype: torch.dtype):
    torch.manual_seed(1111)
    model = build_toy(seed=0).to(dtype=dtype)
    for p in model.parameters():
        p.requires_grad_(False)
    ids = torch.randint(4, 90, (2, 10))
    labels = ids.clone()
    sha_before = sha256_frozen_experts(model)

    model.eval()
    with torch.no_grad():
        base_logits_eval = model(input_ids=ids).logits.clone()
    model.train()
    base_logits_train = model(input_ids=ids).logits.detach().clone()

    engram_cfg = _toy_config(
        d_model=32,
        anchor_layers=(7, 11),
        num_passes=1,
        num_experts=8,
        top_k=2,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        use_aux_free_balance=True,
        module_drop_prob=0.0,
    )
    mgr = install_engram(model, engram_cfg)
    for p in mgr.bank.parameters():
        p.requires_grad_(True)

    # Zero mutation to frozen experts
    assert sha256_frozen_experts(model) == sha_before

    # Count `export_ngram_cues` invocations -> MUST execute ONCE per forward pass across both anchors!
    cue_calls = 0
    orig_export = mgr.bank.export_ngram_cues

    def _counted_export(*a, **kw):
        nonlocal cue_calls
        cue_calls += 1
        return orig_export(*a, **kw)

    mgr.bank.export_ngram_cues = _counted_export  # type: ignore[method-assign]

    # Step-0 exact `torch.equal` in both eval and train
    model.eval()
    with torch.no_grad():
        eval_logits = model(input_ids=ids).logits
    assert torch.equal(eval_logits, base_logits_eval)
    assert cue_calls == 1

    model.train()
    out0 = model(input_ids=ids, labels=labels)
    assert torch.equal(out0.logits.detach(), base_logits_train)
    assert cue_calls == 2

    # Step-0 backward: strictly non-zero finite `gamma.grad` across every anchor!
    out0.loss.backward()
    for lyr in (7, 11):
        g_grad = mgr.bank.anchor(lyr).gamma.grad
        assert g_grad is not None and torch.isfinite(g_grad).all()
        assert float(g_grad.abs().sum().item()) > 0.0

    # Step 1 updates `gamma`, then Step 2 flows grads into Tier-1, QK, router, and experts!
    opt = torch.optim.SGD(list(mgr.bank.parameters()), lr=0.2)
    opt.step()
    opt.zero_grad()
    assert mgr.stats()["engram/gamma_abs_mean"] > 0.0

    out1 = model(input_ids=ids, labels=labels)
    out1.loss.backward()
    assert mgr.bank.tier1.tier1a_embed.weight.grad is not None
    assert float(mgr.bank.tier1.tier1a_embed.weight.grad.abs().sum().item()) > 0.0
    assert mgr.bank.anchor(7).routed_down_proj.grad is not None
    assert float(mgr.bank.anchor(7).routed_down_proj.grad.abs().sum().item()) > 0.0
    mgr.update_load_balance_biases()
    assert sha256_frozen_experts(model) == sha_before

    # `inputs_embeds`-only call clears stale `input_ids` and succeeds cleanly
    model.eval()
    with torch.no_grad():
        emb = model.model.embed_tokens(ids)
        emb_out = model.model(inputs_embeds=emb).last_hidden_state
    assert torch.isfinite(emb_out).all()
    assert mgr._current_input_ids is None

    # `set_enabled(False)` and idempotent `remove()` restore exact unmodified base logits
    with torch.no_grad():
        active_logits = model(input_ids=ids).logits.clone()
    assert not torch.equal(active_logits, base_logits_eval)

    mgr.set_enabled(False)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base_logits_eval)

    mgr.set_enabled(True)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, active_logits)

    mgr.remove()
    mgr.remove()  # idempotent
    assert not hasattr(model.model, "engram")
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base_logits_eval)


def test_build_stack_engram_d1_and_d2_looped_checkpoint_roundtrip(tmp_path):
    # 1. `d=1` stack with `LMTrainer` E2E + `optim` lr_mult + `sha256_frozen_experts` + checkpoint reload parity
    cfg_d1 = {
        "seed": 0,
        "stage": "s2_3_d1_engram_toy",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": False},
        "gdn2": {"enabled": False},
        "hssd": {"enabled": False},
        "lsa": {"enabled": False},
        "experts": {"enabled": False},
        "d1_lora": {"enabled": False},
        "engram": {
            "enabled": True,
            "preset": "lora_matched",
            "anchor_layers": [7, 11],
            "num_passes": 1,
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "use_aux_free_balance": True,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
        "train": {
            "steps": 2,
            "grad_accum": 1,
            "micro_batch": 1,
            "log_every": 1,
            "ckpt_every": 2,
            "eval_every": 2,
            "sha256_frozen_experts": True,
            "train_engram": True,
            "trainable": [r"self_attn\.(q_norm|k_norm)", r"input_layernorm|post_attention_layernorm"],
            "allowed_groups": ["engram", "attention", "norms"],
            "optim": {"lr": 1.0e-3, "warmup_steps": 1, "lr_mult": {"engram": 20.0}},
        },
        "data": {
            "seq_len": 32,
            "sources": [{"name": "toy_cot", "weight": 0.6}, {"name": "toy_text", "weight": 0.4}],
        },
        "eval_quick": {"n_batches": 1, "depths": [1]},
        "_meta_": {"config_path": "inline"},
    }
    tr = LMTrainer(cfg_d1, str(tmp_path / "run_d1"))
    st = tr.stack
    assert st.loop is None and st.d1_lora is None and st.engram is not None
    assert st.frozen_experts_sha256 is not None

    engram_names = [n for n in st.named_trainable if n.startswith("engram.")]
    assert engram_names and all(st.named_trainable[n].requires_grad for n in engram_names)
    groups = build_param_groups(list(st.named_trainable.items()), cfg_d1["train"]["optim"])
    eng_groups = [g for g in groups if any(n.startswith("engram.") for n in g["names"])]
    assert eng_groups and all(g["lr_mult"] == 20.0 for g in eng_groups)

    sha_before = sha256_frozen_experts(st.model)
    assert sha_before == st.frozen_experts_sha256
    tr.train()
    assert sha256_frozen_experts(st.model) == sha_before == st.verify_frozen_experts()
    assert st.stats()["engram/gamma_abs_mean"] > 0.0

    probe_ids = torch.randint(4, 90, (2, 16))
    st.model.eval()
    with torch.no_grad():
        expected_logits = st.model(input_ids=probe_ids).logits.clone()

    saved_params = st.checkpoint_params()
    smeta = st.describe()
    assert isinstance(smeta.get("engram"), dict) and smeta["engram"]["preset"] == "lora_matched"

    fresh_d1 = build_stack(cfg_d1)
    counts = fresh_d1.restore_checkpoint(saved_params, strict=True, prior_stack_meta=smeta)
    assert counts["trainable"] == len(st.named_trainable)
    assert sha256_frozen_experts(fresh_d1.model) == sha_before
    fresh_d1.model.eval()
    with torch.no_grad():
        assert torch.equal(fresh_d1.model(input_ids=probe_ids).logits, expected_logits)

    # Freeze policies: `allowed_groups` excluding `"engram"` or `train_engram: false` keeps engram frozen
    cfg_excl = {
        **cfg_d1,
        "train": {"trainable": [r"input_layernorm"], "allowed_groups": ["norms"]},
    }
    st_excl = build_stack(cfg_excl)
    assert st_excl.engram is not None
    assert any(n.startswith("engram.") for n in st_excl.named_all)
    assert not any(n.startswith("engram.") for n in st_excl.named_trainable)

    cfg_off = {
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": False},
        "train": {"trainable": [r"input_layernorm"], "allowed_groups": ["norms"]},
    }
    st_off = build_stack(cfg_off)
    assert st_off.engram is None and st_off.describe()["engram"] is None
    st_off.restore_checkpoint({}, strict=False, prior_stack_meta={"engram": smeta["engram"]})
    assert st_off.carried_engram_cfg is not None
    assert st_off.describe()["engram"]["preset"] == "lora_matched"

    # 2. `d=2` looped stack (with `loop.checkpoint=True` non-reentrant checkpointing + prelude Layer-2 anchor!)
    cfg_d2 = {
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {
            "enabled": True,
            "prelude_end": 4,
            "core_end": 12,
            "num_passes": 2,
            "target_virtual_layers": 24,
            "gate_init": 0.25,  # non-zero loop gate so pass-2 receives gradients directly on Step 0
            "checkpoint": True,
        },
        "engram": {
            "enabled": True,
            "preset": "lora_matched",
            "anchor_layers": [2, 7, 11],  # Layer 2 in prelude (`r=0`), Layers 7 & 11 in core (`r=1, 2`)
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "use_aux_free_balance": True,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
        "train": {
            "sha256_frozen_experts": True,
            "train_engram": True,
            "train_loop_adapters": True,
            "trainable": [r"input_layernorm"],
            "allowed_groups": ["engram", "norms"],
        },
    }
    st_d2 = build_stack(cfg_d2)
    assert st_d2.loop is not None and st_d2.engram is not None
    assert st_d2.engram.cfg.num_passes == 2
    assert st_d2.engram._loop_controller is st_d2.loop
    sha_d2 = st_d2.verify_frozen_experts()

    # Step-0 exact bit-identity vs same looped stack with engram disabled
    st_d2.model.eval()
    st_d2.engram.set_enabled(False)
    with torch.no_grad():
        base_d2_logits = st_d2.model(input_ids=probe_ids).logits.clone()
    st_d2.engram.set_enabled(True)
    with torch.no_grad():
        step0_d2_logits = st_d2.model(input_ids=probe_ids).logits
    assert torch.equal(step0_d2_logits, base_d2_logits)

    # Backward through non-reentrant checkpointed `d=2` loop:
    # Core anchors (7, 11) MUST get finite non-zero grads on BOTH pass 0 (`gamma[0]`) AND pass 1 (`gamma[1]`),
    # while prelude anchor (2) gets finite non-zero grad on `gamma[0]`!
    st_d2.model.train()
    out_d2 = st_d2.model(input_ids=probe_ids, labels=probe_ids)
    out_d2.loss.backward()
    for core_lyr in (7, 11):
        g_core = st_d2.engram.bank.anchor(core_lyr).gamma.grad
        assert g_core is not None and torch.isfinite(g_core).all()
        assert abs(float(g_core[0].item())) > 0.0, f"pass-0 gamma grad zero on core layer {core_lyr}"
        assert abs(float(g_core[1].item())) > 0.0, f"pass-1 gamma grad zero on core layer {core_lyr}"
    g_pre = st_d2.engram.bank.anchor(2).gamma.grad
    assert g_pre is not None and torch.isfinite(g_pre).all()
    assert abs(float(g_pre[0].item())) > 0.0

    # Take an SGD step, run another backward to verify `tier1` grads survive checkpoint recomputation!
    opt_d2 = torch.optim.SGD(list(st_d2.named_trainable.values()), lr=0.2)
    opt_d2.step()
    opt_d2.zero_grad()
    out_d2_step2 = st_d2.model(input_ids=probe_ids, labels=probe_ids)
    out_d2_step2.loss.backward()
    assert st_d2.engram.bank.tier1.tier1a_embed.weight.grad is not None
    assert float(st_d2.engram.bank.tier1.tier1a_embed.weight.grad.abs().sum().item()) > 0.0
    assert st_d2.verify_frozen_experts() == sha_d2

    # Checkpoint round-trip parity on looped `d=2` stack
    st_d2.model.eval()
    with torch.no_grad():
        exp_d2_logits = st_d2.model(input_ids=probe_ids).logits.clone()
    fresh_d2 = build_stack(cfg_d2)
    fresh_d2.restore_checkpoint(st_d2.checkpoint_params(), strict=True, prior_stack_meta=st_d2.describe())
    fresh_d2.model.eval()
    with torch.no_grad():
        assert torch.equal(fresh_d2.model(input_ids=probe_ids).logits, exp_d2_logits)


def test_s2_3_d1_moe_engram_control_stage_config():
    cfg_path = os.path.join(ROOT, "configs", "stages", "s2_3_d1_moe_engram_control.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        raw_text = f.read()
    assert "HBM" not in raw_text, "stage config must use GDDR7 ECC / VRAM wording, never HBM"
    assert "GDDR7 ECC" in raw_text

    cfg = load_config(cfg_path)
    assert cfg.stage == "s2_3_d1_moe_engram_control"
    assert cfg.stage_type == "lm"
    assert cfg.run.name == "s2_3_d1_moe_engram_control"
    assert cfg.model.name == "unsloth/Qwen3.6-35B-A3B-NVFP4"

    assert cfg.loop.enabled is False
    assert cfg.gdn2.enabled is False
    assert cfg.hssd.enabled is False
    assert cfg.lsa.enabled is False
    assert cfg.experts.enabled is False
    assert cfg.d1_lora.enabled is False

    assert cfg.engram.enabled is True
    assert cfg.engram.preset == "lora_matched"
    assert cfg.engram.use_aux_free_balance is True
    mcfg = EngramMountConfig.from_dict(dict(cfg.engram))
    mcfg.validate(num_layers=40, hidden_size=2048)
    ps = mcfg.engram.param_summary()
    assert math.isclose(ps["moe_total_params"] / 1e6, 20.250726, abs_tol=1e-6)
    assert math.isclose(ps["moe_active_params"] / 1e6, 3.735654, abs_tol=1e-6)

    assert cfg.train.sha256_frozen_experts is True
    assert cfg.train.train_engram is True
    assert cfg.train.train_d1_lora is False
    assert "engram" in cfg.train.allowed_groups
    assert dict(cfg.train.optim.lr_mult) == {"engram": 20.0}

    src_names = [s["name"] for s in cfg.data.sources]
    assert not any("opus46" in n.lower() for n in src_names)
    assert sum(float(s["weight"]) for s in cfg.data.sources) == pytest.approx(1.0)
    assert list(cfg.eval_quick.depths) == [1]


# ==============================================================================
# 11. Verifier Regression Guards: Buffer Round-Trip, Post-Loop Auto-Detect & Conv Cache
# ==============================================================================
def test_stack_checkpoint_roundtrip_preserves_engram_buffers_and_passthrough():
    torch.manual_seed(1212)
    cfg = {
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": False},
        "engram": {
            "enabled": True,
            "preset": "lora_matched",
            "anchor_layers": [7, 11],
            "num_passes": 1,
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "use_aux_free_balance": True,
            "balance_update_rate": 0.25,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
        "train": {
            "sha256_frozen_experts": True,
            "train_engram": True,
            "trainable": [r"input_layernorm"],
            "allowed_groups": ["engram", "norms"],
        },
    }
    st = build_stack(cfg)
    assert st.engram is not None
    _activate_nonzero_weights(st.engram.bank, scale=0.4, gamma_val=0.4)

    # Skew router biases so Shield-6 update produces strongly non-zero `router_load_bias`
    with torch.no_grad():
        for lyr in (7, 11):
            anc = st.engram.bank.anchor(lyr)
            anc.router.weight.zero_()
            anc.router.bias.copy_(torch.linspace(0.9, 0.2, anc.config.num_experts))

    probe_ids = torch.randint(4, 90, (2, 10))
    st.model.eval()
    with torch.no_grad():
        _ = st.model(input_ids=probe_ids)
    st.engram.update_load_balance_biases()
    assert float(st.engram.bank.anchor(7).router_load_bias.abs().max().item()) > 0.0

    # Register variable-shape WISE `scope_prototypes` on layer 7 (3 rows) and leave layer 11 empty (0 rows)
    with torch.no_grad():
        h_probe = st.parts.text_model.embed_tokens(probe_ids).reshape(-1, 32)
    st.engram.bank.register_scope_prototypes(7, h_probe[:3])
    assert st.engram.bank.anchor(7).scope_prototypes.shape == (3, 32)
    assert st.engram.bank.anchor(11).scope_prototypes.shape == (0, 32)

    with torch.no_grad():
        expected_logits = st.model(input_ids=probe_ids).logits.clone()
    ref_bias7 = st.engram.bank.anchor(7).router_load_bias.clone()
    ref_proto7 = st.engram.bank.anchor(7).scope_prototypes.clone()

    saved = st.checkpoint_params()
    assert "engram.anchors.L7.router_load_bias" in saved
    assert "engram.anchors.L7.scope_prototypes" in saved
    assert "engram.anchors.L11.router_load_bias" in saved
    assert "engram.anchors.L11.scope_prototypes" in saved

    # Full reload into a fresh stack restores buffers + variable-shape `scope_prototypes` + exact logits!
    fresh = build_stack(cfg)
    assert fresh.engram is not None
    counts = fresh.restore_checkpoint(saved, strict=True, prior_stack_meta=st.describe())
    assert counts["trainable"] == len(st.named_trainable)
    assert counts["buffers"] == 4
    assert torch.equal(fresh.engram.bank.anchor(7).router_load_bias, ref_bias7)
    assert torch.equal(fresh.engram.bank.anchor(7).scope_prototypes, ref_proto7)
    assert fresh.engram.bank.anchor(11).scope_prototypes.shape == (0, 32)
    fresh.model.eval()
    with torch.no_grad():
        assert torch.equal(fresh.model(input_ids=probe_ids).logits, expected_logits)

    # Backward compatibility: legacy checkpoint WITHOUT `engram.*` buffer keys still loads under `strict=True`
    legacy_saved = {
        k: v
        for k, v in saved.items()
        if not (k.endswith(".router_load_bias") or k.endswith(".scope_prototypes"))
    }
    fresh_legacy = build_stack(cfg)
    c_legacy = fresh_legacy.restore_checkpoint(legacy_saved, strict=True, prior_stack_meta=st.describe())
    assert c_legacy["trainable"] == len(st.named_trainable)
    assert c_legacy["buffers"] == 0

    # When `self.engram is None`, `engram.*` buffer keys are preserved into `passthrough_tensors`
    cfg_no_eng = {
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": False},
        "train": {"trainable": [r"input_layernorm"], "allowed_groups": ["norms"]},
    }
    st_off = build_stack(cfg_no_eng)
    st_off.restore_checkpoint(saved, strict=False, prior_stack_meta=st.describe())
    assert "engram.anchors.L7.router_load_bias" in st_off.passthrough_tensors
    assert "engram.anchors.L7.scope_prototypes" in st_off.passthrough_tensors
    assert torch.equal(st_off.passthrough_tensors["engram.anchors.L7.router_load_bias"], ref_bias7.cpu())
    assert torch.equal(st_off.passthrough_tensors["engram.anchors.L7.scope_prototypes"], ref_proto7.cpu())


def test_install_engram_post_loop_autodetects_controller_and_pass_stack_fallback(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(1313)
    model = build_toy(seed=0)
    spec = LoopSpec(
        prelude_end=4,
        core_end=12,
        num_passes=2,
        target_virtual_layers=24,
        gate_init=0.25,
        checkpoint=True,
    )
    ctl = apply_loop(model, spec)
    for p in model.parameters():
        p.requires_grad_(False)

    # Call `install_engram(model, cfg)` WITHOUT `loop_controller=` on an already-looped model!
    mgr = install_engram(
        model,
        {
            "preset": "lora_matched",
            "anchor_layers": [2, 7, 11],
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
    )
    assert mgr._loop_controller is ctl
    assert mgr._loop_spec is spec
    assert mgr.cfg.num_passes == 2
    assert mgr._phys_layers is ctl._orig["layers"]
    for p in mgr.bank.parameters():
        p.requires_grad_(True)

    ids = torch.randint(4, 90, (2, 12))
    model.train()
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()

    # Core layers (7, 11) MUST get non-zero finite grads on BOTH Pass 1 (`gamma[0]`) and Pass 2 (`gamma[1]`)!
    for lyr in (7, 11):
        g = mgr.bank.anchor(lyr).gamma.grad
        assert g is not None and torch.isfinite(g).all()
        assert abs(float(g[0].item())) > 0.0, f"L{lyr} pass-0 gamma.grad was zero"
        assert abs(float(g[1].item())) > 0.0, f"L{lyr} pass-1 gamma.grad was zero"
    g2 = mgr.bank.anchor(2).gamma.grad
    assert g2 is not None and abs(float(g2[0].item())) > 0.0

    # Verify `_resolve_pass_idx` fallback (`ctl is None`) unwinds recorded passes in LIFO reverse order during backward
    import qloop.model.engram_mount as em_mod

    mgr._loop_controller = None
    mgr._visit_counts.clear()
    mgr._pass_stack_by_layer.clear()
    monkeypatch.setattr(em_mod, "_in_backward", lambda: False)
    assert mgr._resolve_pass_idx(7) == 0
    assert mgr._resolve_pass_idx(7) == 1
    assert mgr._pass_stack_by_layer[7] == [0, 1]

    monkeypatch.setattr(em_mod, "_in_backward", lambda: True)
    assert mgr._resolve_pass_idx(7) == 1
    assert mgr._resolve_pass_idx(7) == 0


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float64, 1e-12)])
def test_install_engram_use_conv_cache_chunked_decode_and_rollback_parity(dtype: torch.dtype, tol: float):
    torch.manual_seed(1414)
    model = build_toy(seed=0).to(dtype=dtype).eval()
    mgr = install_engram(
        model,
        {
            "enabled": True,
            "use_conv_cache": True,
            "preset": "lora_matched",
            "anchor_layers": [7, 11],
            "num_passes": 1,
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
    )
    _activate_nonzero_weights(mgr.bank, scale=0.6, gamma_val=0.4)
    mgr.bank.eval()

    ids = torch.randint(4, 90, (2, 8))
    # 1. Full 8-token monolithic forward
    mgr.reset_conv_state()
    with torch.no_grad():
        full_logits = model(input_ids=ids, use_cache=False).logits.clone()

    # 2. Chunked 5 + 3 incremental decode with `use_conv_cache=True`
    mgr.reset_conv_state()
    with torch.no_grad():
        out_p1 = model(input_ids=ids[:, :5], use_cache=True)
        st7 = mgr.bank.anchor(7).get_conv_state(0)
        assert st7 is not None and st7.prev_tokens is not None
        assert torch.equal(st7.prev_tokens, ids[:, 3:5])
        out_p2 = model(input_ids=ids[:, 5:], past_key_values=out_p1.past_key_values, use_cache=True)

    diff_prefix = float((out_p1.logits - full_logits[:, :5]).abs().max().item())
    diff_suffix = float((out_p2.logits - full_logits[:, 5:]).abs().max().item())
    assert diff_prefix < tol, f"chunked prefix max_diff={diff_prefix} >= {tol} in {dtype}"
    assert diff_suffix < tol, f"chunked suffix max_diff={diff_suffix} >= {tol} in {dtype}"

    # 3. Speculative rollback via `mgr.rollback_conv_state(keep=1)` restores exact `prev_tokens` & continuation!
    mgr.reset_conv_state()
    ids_draft = torch.randint(4, 90, (2, 3))
    ids_cont = torch.randint(4, 90, (2, 2))
    ids_accepted = torch.cat([ids[:, :5], ids_draft[:, :1], ids_cont], dim=1)
    with torch.no_grad():
        # Reference monolithic pass on `[prefix(5), draft[:1], cont(2)]`
        mgr.reset_conv_state()
        ref_logits = model(input_ids=ids_accepted, use_cache=False).logits.clone()

        # Streamed pass with draft rejection (`keep=1` of 3 draft tokens)
        mgr.reset_conv_state()
        _ = model(input_ids=ids[:, :5], use_cache=False)
        _ = model(input_ids=ids_draft, use_cache=False)
        mgr.rollback_conv_state(1)
        st7_rb = mgr.bank.anchor(7).get_conv_state(0)
        assert st7_rb is not None and st7_rb.prev_tokens is not None
        assert torch.equal(st7_rb.prev_tokens, torch.cat([ids[:, 4:5], ids_draft[:, :1]], dim=1))
        assert st7_rb.pos_cursor == 6

    # Verify exact single-step conv+ngram cues after rollback match monolithic accepted sequence
    cues_rb = mgr.bank.export_ngram_cues(ids_cont, prev_tokens=st7_rb.prev_tokens)
    cues_ref = mgr.bank.export_ngram_cues(ids_accepted)[:, 6:]
    assert torch.equal(cues_rb, cues_ref)
    assert torch.isfinite(ref_logits).all()


# ==============================================================================
# 12. Activation-Checkpoint (`use_reentrant=False`) Discrete-Routing Replay
# ==============================================================================
def _configure_boundary_router(mod: ZipfianTieredMoEEngram, *, top_k: int) -> torch.Tensor:
    """Configure `mod.router` + construct a recomputation jitter vector that flips BOTH:
      - a top-k tie-break boundary on dim 0 (expert `top_k - 1` vs `top_k`), and
      - a `router_threshold` boundary on dim 1 (expert `n_exp - 1` crossing `tau` when dim 2 suppresses tie pair).
    """
    tau = float(mod.config.router_threshold)
    tau_logit = math.log(tau / (1.0 - tau))
    d_model = mod.config.d_model
    n_exp = mod.config.num_experts

    with torch.no_grad():
        mod.router.weight.zero_()
        mod.router.bias.fill_(-6.0)
        # Experts 0..top_k-2 active cleanly; expert `top_k - 1` and expert `top_k` sit right on a tie boundary
        # controlled by feature dim 0 (and suppressible via feature dim 2) so tiny jitter swaps top-k winners.
        for e in range(top_k - 1):
            mod.router.bias[e] = 1.5
        mod.router.bias[top_k - 1] = 0.5
        mod.router.bias[top_k] = 0.5
        mod.router.weight[top_k - 1, 0] = 1.0
        mod.router.weight[top_k, 0] = -1.0
        mod.router.weight[top_k - 1, 2] = -6.0
        mod.router.weight[top_k, 2] = -6.0

        # Feature dim 1 controls expert `n_exp - 1` right on `router_threshold` (`sigmoid(tau_logit) == tau`)
        mod.router.bias[n_exp - 1] = tau_logit
        mod.router.weight[n_exp - 1, 1] = 1.0

        if mod.config.use_aux_free_balance:
            mod.router_load_bias.zero_()

    # Jitter flips sign on dim 0 (swapping top-k tie-break) and pushes dim 1 across `tau`
    jitter = torch.zeros(d_model, dtype=torch.float32)
    jitter[0] = -2e-5
    jitter[1] = -2e-5
    return jitter


@pytest.mark.parametrize("use_aux_free_balance", [False, True])
def test_standalone_engram_checkpoint_replay_survives_recompute_jitter(use_aux_free_balance: bool):
    from torch.utils.checkpoint import CheckpointError, checkpoint

    from qloop.memory.engram import _in_backward

    torch.manual_seed(2026)
    cfg = _toy_config(
        d_model=32,
        num_experts=8,
        top_k=2,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        router_threshold=0.25,
        use_aux_free_balance=use_aux_free_balance,
        module_drop_prob=0.0,
        elastic_training=False,
        gamma_init=0.35,
    )
    mod = ZipfianTieredMoEEngram(cfg, anchor_layer=15, own_tier1=True)
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(101)
        assert mod.tier1 is not None
        mod.tier1.tier1a_embed.weight.normal_(0.0, 0.01, generator=gen)
        mod.tier1.tier1b_embed.weight.normal_(0.0, 0.01, generator=gen)
        mod.conv1d.weight.normal_(0.0, 0.01, generator=gen)
    jitter_vec = _configure_boundary_router(mod, top_k=cfg.top_k)

    # Confirm `_ckpt_route_stack` is non-persistent and excluded from `state_dict()`
    assert all("_ckpt_route_stack" not in k for k in mod.state_dict())

    bsz, seq_len = 2, 8
    gen_in = torch.Generator(device="cpu").manual_seed(202)
    h_base = torch.randn((bsz, seq_len, cfg.d_model), generator=gen_in) * 0.25
    ids = torch.randint(0, 64, (bsz, seq_len), generator=gen_in)
    e_ngram = mod.export_ngram_cues(ids).detach()

    # Align `moe_in = h + lex_feat(h)` precisely onto BOTH the top-k tie-break (token 0) and `tau` threshold (token 1)
    with torch.no_grad():
        h_base[:, 2:, 0] = 0.5
        h_base[:, 2:, 1] = -0.5
        h_base[:, 2:, 2] = 0.0
        for _ in range(4):
            _, gated_v = mod.compute_qk_gate(h_base, e_ngram)
            lex_est = mod._apply_causal_conv1d(
                gated_v,
                pass_idx=0,
                use_conv_cache=False,
                conv_state=None,
                token_window=None,
                pos_start=0,
                cache_dtype=h_base.dtype,
            )
            # Token 0: dim 2 = 0 so experts 1 & 2 tie at dim 0 == 0; put moe_in[:, 0, 0] = +1e-5
            h_base[:, 0, 0] = -lex_est[:, 0, 0] + 1e-5
            h_base[:, 0, 2] = -lex_est[:, 0, 2]
            # Token 1: dim 2 = +1 suppresses experts 1 & 2 below tau; put moe_in[:, 1, 1] = +1e-5 right above tau
            h_base[:, 1, 1] = -lex_est[:, 1, 1] + 1e-5
            h_base[:, 1, 2] = -lex_est[:, 1, 2] + 1.0

        # Confirm our jitter actually flips both top-k selection AND active threshold mask on true `h + lex_feat(h)`
        _, gv_fwd = mod.compute_qk_gate(h_base, e_ngram)
        lex_fwd = mod._apply_causal_conv1d(
            gv_fwd,
            pass_idx=0,
            use_conv_cache=False,
            conv_state=None,
            token_window=None,
            pos_start=0,
            cache_dtype=h_base.dtype,
        )
        _, gv_jit = mod.compute_qk_gate(h_base + jitter_vec, e_ngram)
        lex_jit = mod._apply_causal_conv1d(
            gv_jit,
            pass_idx=0,
            use_conv_cache=False,
            conv_state=None,
            token_window=None,
            pos_start=0,
            cache_dtype=h_base.dtype,
        )
        ro_fwd = mod.route(h_base + lex_fwd)
        ro_jit = mod.route(h_base + jitter_vec + lex_jit)
        assert not torch.equal(ro_fwd.top_indices, ro_jit.top_indices)
        assert not torch.equal(ro_fwd.top_weights > 0.0, ro_jit.top_weights > 0.0)

    # 1. Negative control: prove that WITHOUT cached replay decisions, recomputation jitter raises `CheckpointError`!
    mod.train()
    h_neg = h_base.clone().requires_grad_(True)
    recompute_seen = {"count": 0}

    def _ckpt_fn_with_jitter(x: torch.Tensor) -> torch.Tensor:
        if _in_backward():
            recompute_seen["count"] += 1
            x = x + jitter_vec.to(device=x.device, dtype=x.dtype)
        return mod(x, e_ngram=e_ngram, pass_idx=0)

    out_neg = checkpoint(_ckpt_fn_with_jitter, h_neg, use_reentrant=False)
    assert len(mod._ckpt_route_stack.get(0, ())) == 1
    mod.clear_checkpoint_cache()
    assert not mod._ckpt_route_stack
    with pytest.raises(CheckpointError):
        out_neg.square().sum().backward()
    assert recompute_seen["count"] == 1
    mod.zero_grad(set_to_none=True)

    # 2. Exact uncheckpointed reference (zero jitter) for gradient parity verification
    h_ref = h_base.clone().requires_grad_(True)
    out_ref = mod(h_ref, e_ngram=e_ngram, pass_idx=0)
    assert not mod._ckpt_route_stack  # plain forward never stashes checkpoint decisions
    out_ref.square().sum().backward()
    ref_h_grad = h_ref.grad.detach().clone()
    ref_param_grads = {
        name: p.grad.detach().clone()
        for name, p in mod.named_parameters()
        if p.grad is not None
    }
    mod.zero_grad(set_to_none=True)

    # 3. Checkpointed forward+backward WITH recomputation jitter -> ZERO `CheckpointError` + exact gradient parity!
    recompute_seen["count"] = 0
    h_ckpt = h_base.clone().requires_grad_(True)
    out_ckpt = checkpoint(_ckpt_fn_with_jitter, h_ckpt, use_reentrant=False)
    assert torch.equal(out_ckpt.detach(), out_ref.detach())
    assert len(mod._ckpt_route_stack.get(0, ())) == 1
    fwd_last_route = mod._last_route
    assert fwd_last_route is not None

    out_ckpt.square().sum().backward()
    assert recompute_seen["count"] == 1
    assert not mod._ckpt_route_stack, "_ckpt_route_stack must be empty after backward"
    assert mod._last_route is fwd_last_route, "backward recomputation must not overwrite _last_route"

    assert h_ckpt.grad is not None and torch.isfinite(h_ckpt.grad).all()
    assert torch.allclose(h_ckpt.grad, ref_h_grad, atol=1e-4, rtol=1e-3)
    for name, ref_g in ref_param_grads.items():
        p = dict(mod.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"missing/non-finite grad on {name}"
        assert torch.allclose(p.grad, ref_g, atol=1e-4, rtol=1e-3), f"grad mismatch on {name}"


@pytest.mark.parametrize("module_drop_prob", [0.0, 0.15])
def test_elastic_training_checkpoint_replay_survives_recompute_jitter(module_drop_prob: float):
    from torch.utils.checkpoint import checkpoint

    from qloop.memory.engram import _in_backward

    torch.manual_seed(3030)
    cfg = _toy_config(
        d_model=32,
        num_experts=8,
        top_k=4,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        router_threshold=0.25,
        use_aux_free_balance=True,
        module_drop_prob=module_drop_prob,
        elastic_training=True,
        matryoshka_expert_tiers=(0, 2, 4, 8),
        gamma_init=0.35,
    )
    mod = ZipfianTieredMoEEngram(cfg, anchor_layer=15, own_tier1=True)
    jitter_vec = _configure_boundary_router(mod, top_k=2)
    mod.train()

    bsz, seq_len = 2, 8
    e_ngram = torch.zeros((bsz, seq_len, cfg.tier1_dim), dtype=torch.float32)

    # Exercise multiple random Matryoshka `(N_user, K_eff)` draws (including 0, 2, 4, 8) under recompute jitter
    seen_pairs: set[tuple[int, int]] = set()
    for step in range(16):
        torch.manual_seed(4000 + step)
        h = torch.randn((bsz, seq_len, cfg.d_model)) * 0.25
        h[:, 0, 0] = 1e-5
        h[:, 0, 2] = 0.0
        h[:, 1, 1] = 1e-5
        h[:, 1, 2] = 1.0
        h[:, 2:, 2] = 0.0
        h.requires_grad_(True)

        def _fn(x: torch.Tensor) -> torch.Tensor:
            if _in_backward():
                x = x + jitter_vec.to(device=x.device, dtype=x.dtype)
            return mod(x, e_ngram=e_ngram, pass_idx=0)

        out = checkpoint(_fn, h, use_reentrant=False)
        assert mod._last_route is not None
        seen_pairs.add((mod._last_route.active_experts, mod._last_route.active_top_k))
        assert len(mod._ckpt_route_stack.get(0, ())) == 1

        out.square().sum().backward()
        assert not mod._ckpt_route_stack
        assert h.grad is not None and torch.isfinite(h.grad).all()
        for p in mod.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        mod.zero_grad(set_to_none=True)

    assert len(seen_pairs) >= 3, f"expected diverse elastic Matryoshka slices, saw {seen_pairs}"


def test_looped_d2_checkpoint_engram_mount_jitter_replay_cleanup_and_invariants():
    from torch.utils.checkpoint import CheckpointError

    from qloop.memory.engram import _in_backward

    torch.manual_seed(5050)
    model = build_toy(seed=7)
    spec = LoopSpec(
        prelude_end=4,
        core_end=12,
        num_passes=2,
        target_virtual_layers=24,
        gate_init=0.25,
        checkpoint=True,
        checkpoint_every=1,
        checkpoint_coda=True,
    )
    ctl = apply_loop(model, spec)
    for p in model.parameters():
        p.requires_grad_(False)
    sha_before = sha256_frozen_experts(model, include_shared=False)

    probe_ids = torch.randint(4, 90, (2, 12))
    model.eval()
    anchor_layers = (2, 7, 11)  # prelude L2 + core L7, L11
    captured_h: dict[int, torch.Tensor] = {}
    cap_hooks = []
    for lyr in anchor_layers:
        def _cap(_m: torch.nn.Module, _i: tuple[object, ...], out: object, _lyr: int = lyr) -> None:
            t = out[0] if isinstance(out, tuple) else out
            assert isinstance(t, torch.Tensor)
            captured_h[_lyr] = t.detach().clone()

        cap_hooks.append(ctl._orig["layers"][lyr].register_forward_hook(_cap))
    with torch.no_grad():
        base_logits_d2 = model(input_ids=probe_ids).logits.detach().clone()
    for ch in cap_hooks:
        ch.remove()

    # Register a 1-ULP-style backward-only jitter hook BEFORE `install_engram` on anchor physical layers
    # (simulating CUDA `Qwen3_5MoeExperts` `index_add_` nondeterminism immediately before Engram's hook).
    jitter_fired: dict[int, int] = {lyr: 0 for lyr in anchor_layers}
    jitter_hooks = []

    def _make_bwd_jitter_hook(lyr: int):
        def _hook(_mod: torch.nn.Module, _inp: tuple[object, ...], out: object) -> object:
            if not _in_backward():
                return None
            jitter_fired[lyr] += 1
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            assert isinstance(h, torch.Tensor)
            delta = torch.zeros_like(h)
            delta[..., 0] = -2e-4
            h_jit = h + delta
            return (h_jit, *out[1:]) if is_tuple else h_jit

        return _hook

    for lyr in anchor_layers:
        jitter_hooks.append(ctl._orig["layers"][lyr].register_forward_hook(_make_bwd_jitter_hook(lyr)))

    try:
        mgr = install_engram(
            model,
            {
                "enabled": True,
                "preset": "lora_matched",
                "anchor_layers": list(anchor_layers),
                "num_passes": 2,
                "coda_start": spec.core_end,
                "num_experts": 8,
                "top_k": 2,
                "moe_intermediate_size": 16,
                "shared_intermediate_size": 16,
                "tier1a_buckets": 64,
                "tier1b_buckets": 128,
                "tier1_dim": 16,
                "router_threshold": 0.25,
                "use_aux_free_balance": True,
                "module_drop_prob": 0.0,
                "elastic_training": False,
                "gamma_init": 0.0,
            },
            loop_spec=spec,
            loop_controller=ctl,
        )
        for p in mgr.bank.parameters():
            p.requires_grad_(True)

        # Calibrate each anchor's router right onto token 0's real dim-0 activation so `-2e-4` jitter flips
        # a real top-k routing boundary on the looped `d=2` backbone!
        with torch.no_grad():
            for lyr in anchor_layers:
                anc = mgr.bank.anchor(lyr)
                h0_val = float(captured_h[lyr][0, 0, 0].item())
                anc.router.weight.zero_()
                anc.router.bias.fill_(-6.0)
                anc.router.bias[0] = 1.5
                # Tie between expert 1 (`+(x - (h0_val - 1e-4))`) and expert 2 (`-(x - (h0_val - 1e-4))`):
                # At forward `x = h0_val`, expert 1 wins by `+2e-4`; after `-2e-4` jitter, expert 2 wins by `+2e-4`!
                pivot = h0_val - 1e-4
                anc.router.weight[1, 0] = 1.0
                anc.router.bias[1] = 0.5 - pivot
                anc.router.weight[2, 0] = -1.0
                anc.router.bias[2] = 0.5 + pivot
                anc.router_load_bias.zero_()

        # 1. Step-0 exact bit-identity (`gamma == 0.0` -> `torch.equal`) + `sha256_frozen_experts` invariance
        model.eval()
        with torch.no_grad():
            step0_logits = model(input_ids=probe_ids).logits
        assert torch.equal(step0_logits, base_logits_d2)
        assert sha256_frozen_experts(model, include_shared=False) == sha_before
        for lyr in anchor_layers:
            assert not mgr.bank.anchor(lyr)._ckpt_route_stack

        # 2. Negative control: prove clearing replay cache on looped `d=2` triggers `CheckpointError` under jitter!
        model.train()
        out_neg = model(input_ids=probe_ids, labels=probe_ids)
        mgr.bank.clear_checkpoint_cache()
        with pytest.raises(CheckpointError):
            out_neg.loss.backward()
        model.zero_grad(set_to_none=True)
        for lyr in anchor_layers:
            jitter_fired[lyr] = 0

        # 3. Full Step-0 (`gamma == 0.0`) train forward+backward under d=2 checkpointing + backward jitter
        out0 = model(input_ids=probe_ids, labels=probe_ids)
        # Forward stashed 1 entry on prelude L2 (`pass_idx=0`), and 1 entry each on core L7/L11 (`pass_idx=0, 1`)
        assert len(mgr.bank.anchor(2)._ckpt_route_stack.get(0, ())) == 1
        for core_lyr in (7, 11):
            assert len(mgr.bank.anchor(core_lyr)._ckpt_route_stack.get(0, ())) == 1
            assert len(mgr.bank.anchor(core_lyr)._ckpt_route_stack.get(1, ())) == 1

        # Snapshot forward `_last_route` to verify backward recomputation does NOT clobber it!
        fwd_routes_before_bwd = {
            lyr: (
                mgr.bank.anchor(lyr)._last_route.top_indices.clone(),
                mgr.bank.anchor(lyr)._last_route.top_weights.clone(),
            )
            for lyr in anchor_layers
            if mgr.bank.anchor(lyr)._last_route is not None
        }
        assert len(fwd_routes_before_bwd) == len(anchor_layers)

        out0.loss.backward()

        # Backward jitter hook ran on prelude L2 (1x) and core L7/L11 (2x each: Pass 2 + Pass 1)
        assert jitter_fired[2] == 1
        assert jitter_fired[7] == 2
        assert jitter_fired[11] == 2

        # All checkpoint route stacks completely drained after backward
        for lyr in anchor_layers:
            assert not mgr.bank.anchor(lyr)._ckpt_route_stack, f"L{lyr} stack leaked after backward"

        # Forward `_last_route` preserved bit-exact (not clobbered by Pass 1 recomputation!)
        for lyr, (exp_idx, exp_w) in fwd_routes_before_bwd.items():
            cur_ro = mgr.bank.anchor(lyr)._last_route
            assert cur_ro is not None
            assert torch.equal(cur_ro.top_indices, exp_idx)
            assert torch.equal(cur_ro.top_weights, exp_w)

        # Finite non-zero gradients on Step-0 `gamma` across prelude (pass 0) and core (pass 0 & pass 1)
        for core_lyr in (7, 11):
            g = mgr.bank.anchor(core_lyr).gamma.grad
            assert g is not None and torch.isfinite(g).all()
            assert abs(float(g[0].item())) > 0.0 and abs(float(g[1].item())) > 0.0
        g2 = mgr.bank.anchor(2).gamma.grad
        assert g2 is not None and torch.isfinite(g2).all() and abs(float(g2[0].item())) > 0.0

        # 4. Active non-zero `gamma` forward+backward also succeeds cleanly with jitter
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for lyr in anchor_layers:
                mgr.bank.anchor(lyr).gamma.fill_(0.25)
        out1 = model(input_ids=probe_ids, labels=probe_ids)
        out1.loss.backward()
        for lyr in anchor_layers:
            assert not mgr.bank.anchor(lyr)._ckpt_route_stack
        assert sha256_frozen_experts(model, include_shared=False) == sha_before

        # 5. Skipped backward cleanup: `release_graph()`, next-forward `_text_model_pre_hook`, and `remove()`
        _ = model(input_ids=probe_ids)
        assert any(mgr.bank.anchor(lyr)._ckpt_route_stack for lyr in anchor_layers)
        mgr.release_graph()
        for lyr in anchor_layers:
            assert not mgr.bank.anchor(lyr)._ckpt_route_stack

        # Skipped backward without `release_graph()` is also cleaned before the next forward (no stale accumulation)
        _ = model(input_ids=probe_ids)
        _ = model(input_ids=probe_ids)
        assert len(mgr.bank.anchor(2)._ckpt_route_stack.get(0, ())) == 1
        assert len(mgr.bank.anchor(7)._ckpt_route_stack.get(0, ())) == 1
        assert len(mgr.bank.anchor(7)._ckpt_route_stack.get(1, ())) == 1

        # `remove()` clears checkpoint cache cleanly
        mgr.remove()
        for lyr in anchor_layers:
            assert not mgr.bank.anchor(lyr)._ckpt_route_stack
        assert sha256_frozen_experts(model, include_shared=False) == sha_before
    finally:
        for h in jitter_hooks:
            h.remove()


def test_engram_mount_embed_pre_hook_no_ref_cycle_with_gc_disabled():
    """Verify `_embed_pre_hook` uses `weakref` so `e_ngram` cues free immediately without cyclic GC."""
    import gc
    import weakref

    torch.manual_seed(6060)
    model = build_toy(seed=7)
    for p in model.parameters():
        p.requires_grad_(False)

    mgr = install_engram(
        model,
        {
            "enabled": True,
            "anchor_layers": [2, 6],
            "num_passes": 1,
            "coda_start": 12,
            "num_experts": 4,
            "top_k": 2,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 16,
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "gamma_init": 0.25,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
    )
    for p in mgr.bank.parameters():
        p.requires_grad_(True)

    probe_ids = torch.randint(4, 90, (2, 10))
    model.train()

    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        # 1. Normal grad-enabled forward + backward: `cues` must be reclaimed immediately on `del out`
        out = model(input_ids=probe_ids, labels=probe_ids)
        cues = mgr._cached_e_ngram
        assert cues is not None and cues.requires_grad
        cues_ref = weakref.ref(cues)
        del cues
        assert cues_ref() is not None

        out.loss.backward()
        assert mgr._cached_e_ngram is None
        del out
        assert cues_ref() is None, "e_ngram tensor leaked a strong reference cycle (requires cyclic GC!)"

        # 2. Skipped backward + `release_graph()`: also frees immediately without cyclic GC
        out2 = model(input_ids=probe_ids, labels=probe_ids)
        cues2 = mgr._cached_e_ngram
        assert cues2 is not None and cues2.requires_grad
        cues_ref2 = weakref.ref(cues2)
        del cues2
        mgr.release_graph()
        del out2
        assert cues_ref2() is None, "e_ngram tensor leaked after release_graph() with GC disabled"
    finally:
        if was_enabled:
            gc.enable()
        mgr.remove()
