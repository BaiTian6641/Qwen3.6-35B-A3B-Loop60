"""End-to-end CPU tests for Stage U5 Continual Memory Pipeline (`MoE-Engram` + `SMF` + Cluster-`WISE` + `GUARD G4`).

Exercises the full stack on a `64L`-style looped `d=2` `ToyForCausalLM` (`LoopController(num_passes=2)` +
mounted `AnchoredMoEEngramBank` + `FailureLedger` -> `FailureLedgerRuleProposer` -> `LSANLGuardOuterLoop` ->
`EngramGuardPipeline`), verifying:
  1. Multi-task continual memory session at `d=2`: SMF-masked Engram updates, calibrated cluster-`WISE`
     prototype registration with high in-domain pass rate + high out-of-domain rejection, bounded general-domain
     drift, JSON-serializable `ContinualSessionReport`, and exact `frozen_experts_intact == True`.
  2. Adversarial `Soft-HURT` violations (both during `graduate_to_engram` and during post-WISE calibration
     re-verification) trigger atomic transactional rollback with exact `0.0` (`torch.equal`) restoration of
     Tier-1 embeddings, routed/shared expert weights, `router_load_bias`, `scope_prototypes`, AND
     `scope_threshold`.
  3. `collect_anchor_hiddens` leak-free hook & state cleanup on exception, `d=1` vs `d=2` loop pass fidelity,
     auto-mount on `d=1` models, and frozen expert SHA-256 tamper detection.
  4. Production Blackwell config `configs/stages/s5_fuse_a_engram_guard_g4.yaml` loads cleanly via
     `load_config(...)` and `EngramGuardPipelineConfig.from_stage_config(...)` with all hard constraints met.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from qloop.config import load_config
from qloop.memory import (
    AnchoredMoEEngramBank,
    EngramConfig,
    FailureLedgerRuleProposer,
    KVBlobConfig,
    KVMemBlob,
    LSANLGuardOuterLoop,
    SplitHorizonKVBlobStore,
)
from qloop.memory.engram_pipeline import (
    ContinualSessionReport,
    ContinualTaskSpec,
    EngramGuardPipeline,
    EngramGuardPipelineConfig,
    collect_anchor_hiddens,
)
from qloop.model.engram_mount import EngramMountConfig, install_engram
from qloop.model.loop import LoopController, LoopSpec, apply_loop, sha256_frozen_experts
from qloop.model.toy import ToyForCausalLM, build_toy
from qloop.train.sirsi import (
    REGRET_NEWLY_HURT,
    REGRET_UNSOLVED_CHRONIC,
    TAG_LOOP_DEGENERATION,
    FailureLedger,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_looped_d2_toy(
    *,
    seed: int = 2026,
    hidden_size: int = 64,
    vocab_size: int = 128,
    structure_domain_subspaces: bool = True,
) -> tuple[ToyForCausalLM, LoopController, LoopSpec]:
    """Build a `64L`-style looped `d=2` `ToyForCausalLM` (`[0,4) x1 + [4,12) x2 + [12,16) x1 = 24L`).

    When `structure_domain_subspaces=True`, initializes disjoint vocabulary slices into clean orthogonal
    subspaces (with modest residual attenuation so domain structure propagates cleanly through `d=2`
    early+core layers), mirroring domain-distinct representations on real backbones.
    """
    model = build_toy(
        seed=seed,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=16,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_heads=4,
        linear_head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=24,
    )

    if structure_domain_subspaces:
        gen = torch.Generator(device="cpu").manual_seed(seed + 17)
        with torch.no_grad():
            # Keep residual blocks gentle so distinct token subspaces stay well-separated across L2, L7, L11
            for layer in model.model.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.o_proj.weight.mul_(0.08)
                if hasattr(layer, "linear_attn"):
                    layer.linear_attn.out_proj.weight.mul_(0.08)
                layer.mlp.experts.down_proj.mul_(0.08)
                layer.mlp.shared_expert.down_proj.weight.mul_(0.08)

            # Construct orthogonal subspaces for Task 1 ([4..23]), Task 2 ([24..43]), and General OOD ([64..127])
            d1 = hidden_size // 3
            d2 = hidden_size // 3
            d3 = hidden_size - d1 - d2
            emb = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)

            # 4 task-1 cluster centers in [:d1]
            q1, _ = torch.linalg.qr(torch.randn((d1, 4), generator=gen))
            for tok in range(4, 24):
                c = q1[:, (tok - 4) % 4]
                noise = torch.randn(d1, generator=gen) * 0.06
                emb[tok, :d1] = F.normalize(c + noise, dim=-1) * 3.0

            # 4 task-2 cluster centers in [d1 : d1+d2]
            q2, _ = torch.linalg.qr(torch.randn((d2, 4), generator=gen))
            for tok in range(24, 44):
                c = q2[:, (tok - 24) % 4]
                noise = torch.randn(d2, generator=gen) * 0.06
                emb[tok, d1 : d1 + d2] = F.normalize(c + noise, dim=-1) * 3.0

            # General / out-of-domain tokens strictly in the orthogonal complement [d1+d2 :]
            for tok in range(64, vocab_size):
                v = torch.randn(d3, generator=gen)
                emb[tok, d1 + d2 :] = F.normalize(v, dim=-1) * 3.0

            # Special/misc tokens [0..3] and [44..63]
            for tok in list(range(0, 4)) + list(range(44, 64)):
                v = torch.randn(d3, generator=gen)
                emb[tok, d1 + d2 :] = F.normalize(v, dim=-1) * 3.0

            model.model.embed_tokens.weight.copy_(emb)

    spec = LoopSpec(
        prelude_end=4,
        core_end=12,
        num_passes=2,
        target_virtual_layers=24,
        gate_init=0.25,
        checkpoint=True,
    )
    ctl = apply_loop(model, spec)
    return model, ctl, spec


def _mount_early_core_engram(
    model: ToyForCausalLM,
    ctl: LoopController,
    spec: LoopSpec,
    *,
    scope_threshold: float = 0.55,
    balance_update_rate: float = 0.1,
) -> Any:
    return install_engram(
        model,
        {
            "enabled": True,
            "preset": "blackwell_early_core",
            "d_model": int(model.config.hidden_size),
            "anchor_layers": [2, 7, 11],  # early prelude L2 + core full-attention L7, L11 (no Coda >= 12)
            "num_passes": 2,
            "coda_start": spec.core_end,
            "num_experts": 16,
            "top_k": 4,
            "moe_intermediate_size": 24,
            "shared_intermediate_size": 24,
            "tier1a_buckets": 128,
            "tier1b_buckets": 256,
            "tier1_dim": 16,
            "use_aux_free_balance": True,
            "balance_update_rate": balance_update_rate,
            "scope_threshold": scope_threshold,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
        loop_spec=spec,
        loop_controller=ctl,
    )


def _snapshot_bank_full(bank: AnchoredMoEEngramBank) -> dict[str, Any]:
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()},
        "bank_scope_threshold": float(bank.config.scope_threshold),
        "anchor_scope_thresholds": {
            int(lyr): float(bank.anchor(lyr).config.scope_threshold)
            for lyr in bank.anchor_layers
        },
    }


def _assert_bank_exact_equal(bank: AnchoredMoEEngramBank, snap: dict[str, Any]) -> None:
    cur_sd = bank.state_dict()
    expected_sd: dict[str, torch.Tensor] = snap["state_dict"]
    assert set(cur_sd.keys()) == set(expected_sd.keys())
    for k, exp_t in expected_sd.items():
        act_t = cur_sd[k].detach().cpu()
        assert act_t.shape == exp_t.shape, f"shape drift on {k}: {act_t.shape} != {exp_t.shape}"
        assert torch.equal(act_t, exp_t), f"non-zero drift on {k}"
    assert float(bank.config.scope_threshold) == snap["bank_scope_threshold"]
    for lyr, exp_thr in snap["anchor_scope_thresholds"].items():
        assert float(bank.anchor(lyr).config.scope_threshold) == exp_thr


def _make_domain_batches(
    low_tok: int,
    high_tok: int,
    *,
    n_batches: int = 3,
    batch_size: int = 2,
    seq_len: int = 16,
    seed: int = 0,
) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randint(low_tok, high_tok, (batch_size, seq_len), dtype=torch.long, generator=gen)
        for _ in range(n_batches)
    ]


# ==============================================================================
# 1. End-to-End Multi-Task Continual Session at d=2 (64L-Style Looped Model)
# ==============================================================================
def test_e2e_continual_session_d2_looped_with_failure_ledger_smf_wise_and_guard_g4(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    model, ctl, spec = _build_looped_d2_toy(seed=2026, hidden_size=64, vocab_size=128)
    mgr = _mount_early_core_engram(model, ctl, spec, scope_threshold=0.55)
    bank = mgr.bank

    # Pre-warm Tier-1 embeddings slightly so Step-2 SMF gradients flow strongly across Tier-1 & routed experts
    with torch.no_grad():
        gen_w = torch.Generator(device="cpu").manual_seed(303)
        bank.tier1.tier1a_embed.weight.normal_(0.0, 0.15, generator=gen_w)
        bank.tier1.tier1b_embed.weight.normal_(0.0, 0.15, generator=gen_w)
        for lyr in bank.anchor_layers:
            bank.anchor(lyr).router.bias.fill_(0.5)

    kv_cfg = KVBlobConfig(
        num_global_layers=2,
        num_kv_heads=2,
        head_dim=64,
        rotary_dim=32,
        blob_tokens=8,
        index_dim=32,
        salience_threshold=0.25,
        graduation_hits=2,
        graduation_min_stability=0.65,
    )
    kv_store = SplitHorizonKVBlobStore(config=kv_cfg)
    pipe_cfg = EngramGuardPipelineConfig(
        wise_num_clusters=4,
        wise_max_iters=12,
        wise_target_recall=0.95,
        wise_min_threshold=0.35,
        wise_max_threshold=0.85,
        graduation_min_hits=2,
        graduation_min_stability=0.65,
        soft_hurt_lambda=2.0,
        max_hurt_frac=0.05,
        smf_topk_frac=0.25,
        freq_reg_lambda=1e-3,
        rollback_on_hurt=True,
        engram_lr=0.15,
        engram_steps=4,
        engram_max_grad_norm=1.0,
        update_load_balance_bias=True,
        enforce_frozen_experts_sha=True,
        active_passes=2,
    )
    guard_loop = LSANLGuardOuterLoop(
        kv_store,
        engram_bank=bank,
        config=pipe_cfg.to_guard_outer_config(),
    )
    proposer = FailureLedgerRuleProposer(max_proposals=4)

    pipeline = EngramGuardPipeline(
        model,
        config=pipe_cfg,
        engram_mount=mgr,
        guard_loop=guard_loop,
        rule_proposer=proposer,
        loop_controller=ctl,
    )
    sha_init = sha256_frozen_experts(model, include_shared=False)
    assert pipeline.initial_frozen_experts_sha256 == sha_init

    # Build FailureLedgers for Task 1 (math) and Task 2 (code), including a held-out forbidden gate ID
    ledger1 = FailureLedger(str(tmp_path / "ledger_t1.jsonl"))
    ledger1.record(
        step=1,
        task_id="train_math_1",
        tags=[REGRET_NEWLY_HURT],
        reward=0.0,
        loop_onset_char=None,
        prompt="TRAIN_MATH_PROMPT",
        bad_completion="wrong",
        domain="math",
        regret_kind=REGRET_NEWLY_HURT,
        prev_pass_rate=1.0,
        regret_weight=2.5,
    )
    ledger1.record(
        step=1,
        task_id="gate_0",
        tags=[TAG_LOOP_DEGENERATION],
        reward=0.0,
        loop_onset_char=40,
        prompt="FORBIDDEN_HELDOUT_GATE_TEXT",
        bad_completion="loop",
        domain="secret_gate",
        regret_kind=REGRET_NEWLY_HURT,
        regret_weight=4.0,
    )

    ledger2 = FailureLedger(str(tmp_path / "ledger_t2.jsonl"))
    ledger2.record(
        step=2,
        task_id="train_code_1",
        tags=[TAG_LOOP_DEGENERATION],
        reward=0.0,
        loop_onset_char=64,
        prompt="TRAIN_CODE_PROMPT",
        bad_completion="repeat repeat",
        domain="code",
        regret_kind=REGRET_UNSOLVED_CHRONIC,
        regret_weight=2.0,
    )

    t1_batches = _make_domain_batches(4, 24, n_batches=3, batch_size=2, seq_len=16, seed=10)
    t2_batches = _make_domain_batches(24, 44, n_batches=3, batch_size=2, seq_len=16, seed=20)
    ood_batches = _make_domain_batches(64, 128, n_batches=4, batch_size=2, seq_len=16, seed=30)

    baseline_items = {f"gate_{i}": (1.0 if i < 6 else 0.0) for i in range(10)}
    bench_map = {f"gate_{i}": ("math" if i < 5 else "code") for i in range(10)}
    forbidden_ids = set(baseline_items.keys())

    # Capture pre-session shared/router weights to confirm SMF keeps them frozen (exact 0.0 drift)
    pre_shared_router = {
        (lyr, name): p.detach().cpu().clone()
        for lyr in bank.anchor_layers
        for name, p in (
            ("shared_down", bank.anchor(lyr).shared_down_proj.weight),
            ("router_w", bank.anchor(lyr).router.weight),
            ("router_b", bank.anchor(lyr).router.bias),
        )
    }

    tasks = [
        ContinualTaskSpec(
            task_id="task1_math",
            in_domain_batches=t1_batches,
            failure_records=ledger1,
            forbidden_item_ids=forbidden_ids,
            domain="math",
            kv_eval_fn=lambda _b: {**guard_loop.baseline_items, "gate_6": 1.0},
            eval_fn=lambda _b, _bank: {**guard_loop.baseline_items, "gate_7": 1.0},
            hits_to_harden=2,
            now=1.0,
        ),
        ContinualTaskSpec(
            task_id="task2_code",
            in_domain_batches=t2_batches,
            failure_records=ledger2,
            forbidden_item_ids=forbidden_ids,
            domain="code",
            kv_eval_fn=lambda _b: {**guard_loop.baseline_items, "gate_8": 1.0},
            eval_fn=lambda _b, _bank: {**guard_loop.baseline_items, "gate_9": 1.0},
            hits_to_harden=2,
            now=2.0,
        ),
    ]

    report = pipeline.run_continual_session(
        tasks,
        baseline_items=baseline_items,
        out_domain_batches=ood_batches,
        bench_map=bench_map,
        active_passes=2,
    )

    assert isinstance(report, ContinualSessionReport)
    assert report.num_tasks == 2
    assert report.active_passes == 2
    assert report.anchor_layers == (2, 7, 11)
    assert report.guard_g4_promotions == 2
    assert report.guard_g4_rollbacks == 0
    assert report.guard_g4_rejections == 0
    assert report.kv_proposals_promoted == 2
    assert report.frozen_experts_intact is True
    assert report.initial_frozen_experts_sha256 == sha_init
    assert report.final_frozen_experts_sha256 == sha_init
    assert sha256_frozen_experts(model, include_shared=False) == sha_init

    # Forbidden held-out gate item must NEVER appear in admitted rule metadata
    for meta in guard_loop.admitted_rule_meta.values():
        assert "secret_gate" not in str(meta)
        assert "FORBIDDEN_HELDOUT_GATE_TEXT" not in str(meta)

    # Both tasks promoted and updated Engram gamma / routed slots / Shield-6 load bias
    for tr in report.task_reports:
        assert tr.promoted is True
        assert tr.rolled_back is False
        assert tr.frozen_experts_intact is True
        assert tr.smf_stats["steps"] >= 4
        assert tr.smf_stats["experts_zeroed_total"] > 0
        assert tr.smf_stats["tier1a_zeroed"] > 0
        assert len(tr.wise_calibration) == 3  # L2, L7, L11 all calibrated

    # Verify Engram gamma moved on both pass 0 and pass 1 for core anchors (7, 11) and pass 0 for prelude L2
    for core_lyr in (7, 11):
        g = bank.anchor(core_lyr).gamma.detach()
        assert float(g[0].abs().item()) > 0.0
        assert float(g[1].abs().item()) > 0.0
    assert float(bank.anchor(2).gamma.detach()[0].abs().item()) > 0.0

    # Verify SMF kept shared_down and router weights bit-exact untouched
    for (lyr, name), before_t in pre_shared_router.items():
        anc = bank.anchor(lyr)
        cur_t = (
            anc.shared_down_proj.weight
            if name == "shared_down"
            else (anc.router.weight if name == "router_w" else anc.router.bias)
        )
        assert torch.equal(cur_t.detach().cpu(), before_t), f"SMF failed to freeze {name} on L{lyr}"

    # Verify cluster-WISE prototypes accumulated across Task 1 + Task 2 (4 + 4 = 8 prototypes/anchor)
    for lyr in (2, 7, 11):
        protos = bank.anchor(lyr).scope_prototypes
        assert protos.shape == (8, 64), f"expected 8 accumulated cluster prototypes on L{lyr}, got {protos.shape}"
        assert torch.allclose(protos.norm(dim=-1), torch.ones(8), atol=1e-5)

    # High in-domain pass rate AND high out-of-domain rejection rate across anchors!
    assert report.wise_in_domain_pass_rate is not None
    assert report.wise_out_domain_reject_rate is not None
    assert report.wise_in_domain_pass_rate >= 0.90, f"low in-domain pass rate: {report.wise_in_domain_pass_rate}"
    assert report.wise_out_domain_reject_rate >= 0.90, f"low OOD reject rate: {report.wise_out_domain_reject_rate}"

    # General-domain drift must be near-zero thanks to calibrated cluster-WISE OOD rejection!
    assert abs(report.general_domain_drift) < 1e-4, f"general drift too high: {report.general_domain_drift}"
    assert report.general_max_logit_diff < 1e-4, f"general logit drift too high: {report.general_max_logit_diff}"

    # JSON round-trip check on `ContinualSessionReport.to_dict()`
    payload = report.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["num_tasks"] == 2
    assert decoded["guard_g4_promotions"] == 2
    assert decoded["frozen_experts_intact"] is True
    assert decoded["final_baseline_items"]["gate_9"] == 1.0


# ==============================================================================
# 2. Adversarial Soft-HURT Violations -> Exact 0.0 (`torch.equal`) Rollback
# ==============================================================================
def test_adversarial_soft_hurt_triggers_exact_zero_transactional_rollback_both_stages() -> None:
    torch.manual_seed(707)
    model, ctl, spec = _build_looped_d2_toy(seed=707, hidden_size=64, vocab_size=128)
    mgr = _mount_early_core_engram(model, ctl, spec, scope_threshold=0.55, balance_update_rate=0.25)
    bank = mgr.bank

    # Seed non-trivial initial state (non-zero Tier-1, gamma, router_load_bias, and variable-shape prototypes)
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(909)
        bank.tier1.tier1a_embed.weight.normal_(0.0, 0.20, generator=gen)
        bank.tier1.tier1b_embed.weight.normal_(0.0, 0.20, generator=gen)
        for lyr in bank.anchor_layers:
            anc = bank.anchor(lyr)
            anc.gamma.fill_(0.12)
            anc.router_load_bias.normal_(0.0, 0.15, generator=gen)
        # Pre-seed L2 with 2 prototypes, L7 with 1 prototype, leave L11 empty (0 prototypes)
        bank.register_scope_prototypes(2, F.normalize(torch.randn(2, 64, generator=gen), dim=-1))
        bank.register_scope_prototypes(7, F.normalize(torch.randn(1, 64, generator=gen), dim=-1))
        # Give L7 a distinct initial per-anchor scope_threshold to verify per-anchor exact restoration!
        bank.config.scope_threshold = 0.55
        bank.anchor(7).config = EngramConfig.from_dict(bank.config.to_dict())
        bank.anchor(7).config.scope_threshold = 0.61

    kv_cfg = KVBlobConfig(
        num_global_layers=2,
        num_kv_heads=2,
        head_dim=64,
        rotary_dim=32,
        blob_tokens=8,
        index_dim=32,
        salience_threshold=0.25,
        graduation_hits=1,
        graduation_min_stability=0.5,
    )
    kv_store = SplitHorizonKVBlobStore(config=kv_cfg)
    pipe_cfg = EngramGuardPipelineConfig(
        wise_num_clusters=4,
        graduation_min_hits=1,
        graduation_min_stability=0.5,
        soft_hurt_lambda=2.0,
        max_hurt_frac=0.05,
        smf_topk_frac=0.25,
        rollback_on_hurt=True,
        engram_lr=0.15,
        engram_steps=3,
        active_passes=2,
    )
    pipeline = EngramGuardPipeline(
        model,
        config=pipe_cfg,
        engram_mount=mgr,
        kv_store=kv_store,
        loop_controller=ctl,
    )

    base_scores = {f"m{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    pipeline.guard_loop.initialize_baseline(base_scores, bench_map={f"m{i}": "aime" for i in range(20)})

    t_batches = _make_domain_batches(4, 24, n_batches=2, batch_size=2, seq_len=12, seed=41)
    ood_batches = _make_domain_batches(64, 128, n_batches=2, batch_size=2, seq_len=12, seed=42)
    probe_ids = t_batches[0]

    # Reference logits & full bank snapshot before adversarial attacks
    model.eval()
    with torch.no_grad():
        ref_logits = model(input_ids=probe_ids).logits.detach().clone()
    snap_before = _snapshot_bank_full(bank)
    sha_before = sha256_frozen_experts(model, include_shared=False)

    # ------------------------------------------------------------------
    # Attack A: Adversarial Soft-HURT violation DURING `graduate_to_engram`
    # ------------------------------------------------------------------
    blob_a = pipeline._synthesize_task_blob("adv_grad_stage", now=1.0)
    assert kv_store.admit(blob_a) is True
    kv_store.record_hit(blob_a.blob_id, now=1.5)

    def _adversarial_compile(_blob: KVMemBlob, cur_bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            cur_bank.tier1.tier1a_embed.weight.add_(0.75)
            cur_bank.tier1.tier1b_embed.weight.sub_(0.50)
            for lyr in cur_bank.anchor_layers:
                anc = cur_bank.anchor(lyr)
                anc.routed_gate_proj[0].add_(0.90)
                anc.routed_up_proj[1].sub_(0.60)
                anc.routed_down_proj[2].add_(0.40)
                anc.gamma.fill_(0.88)
                anc.router_load_bias.add_(0.45)
                cur_bank.register_scope_prototypes(lyr, F.normalize(torch.randn(3, 64), dim=-1))
                anc.config.scope_threshold = 0.79
            cur_bank.config.scope_threshold = 0.81
        return {"anchor_layers": cur_bank.anchor_layers, "expert_ids": (0, 1, 2)}

    res_a = pipeline.run_guarded_graduation_step(
        compile_fn=_adversarial_compile,
        eval_fn=lambda _b, _bank: {**base_scores, "m0": 0.0, "m1": 0.0, "m10": 1.0},  # 2 hurt vs 1 fixed -> reject!
        in_domain_batches=t_batches,
        out_domain_batches=ood_batches,
        candidate_blobs=[blob_a],
        now=2.0,
    )
    assert res_a.promoted is False
    assert res_a.rolled_back is True
    assert res_a.rollback_stage == "graduate_to_engram"
    assert res_a.max_rollback_diff == 0.0
    assert res_a.frozen_experts_intact is True
    assert res_a.frozen_experts_sha256 == sha_before
    _assert_bank_exact_equal(bank, snap_before)
    assert kv_store.blobs[blob_a.blob_id].header.is_active(2.0) is True
    assert pipeline.guard_loop.baseline_items == base_scores
    with torch.no_grad():
        assert torch.equal(model(input_ids=probe_ids).logits, ref_logits)

    # ------------------------------------------------------------------
    # Attack B: `graduate_to_engram` ACCEPTS, then post-WISE Calibration violates Soft-HURT!
    # Must roll back atomically to PRE-STEP snapshot (0.0 diff on weights, bias, prototypes, AND scope_threshold)!
    # ------------------------------------------------------------------
    blob_b = pipeline._synthesize_task_blob("adv_wise_stage", now=3.0)
    assert kv_store.admit(blob_b) is True
    kv_store.record_hit(blob_b.blob_id, now=3.5)

    res_b = pipeline.run_guarded_graduation_step(
        # Uses default SMF + EngramEdit compile_fn on real d=2 model!
        eval_fn=lambda _b, _bank: {**base_scores, "m10": 1.0},  # Step 2 accepts!
        post_wise_eval_fn=lambda _bank: {**base_scores, "m0": 0.0, "m1": 0.0, "m10": 1.0},  # Step 3 rejects!
        in_domain_batches=t_batches,
        out_domain_batches=ood_batches,
        candidate_blobs=[blob_b],
        calibrate_wise=True,
        now=4.0,
    )
    assert res_b.promoted is False
    assert res_b.rolled_back is True
    assert res_b.rollback_stage == "wise_calibration"
    assert res_b.max_rollback_diff == 0.0
    assert res_b.post_wise_outcome is not None
    assert res_b.post_wise_outcome.promoted is False
    assert res_b.post_wise_outcome.newly_hurt_ids == ("m0", "m1")
    assert res_b.frozen_experts_intact is True
    assert res_b.frozen_experts_sha256 == sha_before
    assert len(res_b.wise_calibration) == 3  # Calibration DID run and mutate thresholds/prototypes before rollback!

    # Bit-exact 0.0 (`torch.equal`) restoration of Tier-1, experts, router_load_bias, scope_prototypes, scope_threshold!
    _assert_bank_exact_equal(bank, snap_before)
    assert bank.anchor(2).scope_prototypes.shape == (2, 64)
    assert bank.anchor(7).scope_prototypes.shape == (1, 64)
    assert bank.anchor(11).scope_prototypes.shape == (0, 64)
    assert bank.config.scope_threshold == 0.55
    assert bank.anchor(7).config.scope_threshold == 0.61
    # KV blob un-tombstoned & baseline scores restored atomically!
    assert kv_store.blobs[blob_b.blob_id].header.is_active(4.0) is True
    assert blob_b.blob_id not in kv_store.graph.supersession_edges
    assert pipeline.guard_loop.baseline_items == base_scores
    with torch.no_grad():
        assert torch.equal(model(input_ids=probe_ids).logits, ref_logits)

    # ------------------------------------------------------------------
    # Attack C: Exception raised during post-WISE evaluation -> exact 0.0 rollback + re-raise
    # ------------------------------------------------------------------
    def _crashing_post_wise(_bank: AnchoredMoEEngramBank) -> dict[str, float]:
        raise RuntimeError("post-wise eval failure")

    with pytest.raises(RuntimeError, match="post-wise eval failure"):
        pipeline.run_guarded_graduation_step(
            eval_fn=lambda _b, _bank: {**base_scores, "m10": 1.0},
            post_wise_eval_fn=_crashing_post_wise,
            in_domain_batches=t_batches,
            out_domain_batches=ood_batches,
            candidate_blobs=[blob_b],
            calibrate_wise=True,
            now=5.0,
        )
    _assert_bank_exact_equal(bank, snap_before)
    assert kv_store.blobs[blob_b.blob_id].header.is_active(5.0) is True
    assert pipeline.guard_loop.baseline_items == base_scores
    with torch.no_grad():
        assert torch.equal(model(input_ids=probe_ids).logits, ref_logits)

    # ------------------------------------------------------------------
    # Continual session mixing promoted + adversarial rolled-back tasks
    # ------------------------------------------------------------------
    t2_batches = _make_domain_batches(24, 44, n_batches=2, batch_size=2, seq_len=12, seed=43)
    sess = pipeline.run_continual_session(
        [
            ContinualTaskSpec(
                task_id="mix_t1_ok",
                in_domain_batches=t_batches,
                eval_fn=lambda _b, _bank: {**pipeline.guard_loop.baseline_items, "m10": 1.0},
                now=6.0,
            ),
            ContinualTaskSpec(
                task_id="mix_t2_adv_rollback",
                in_domain_batches=t2_batches,
                eval_fn=lambda _b, _bank: {**pipeline.guard_loop.baseline_items, "m0": 0.0, "m1": 0.0},
                now=7.0,
            ),
        ],
        baseline_items=base_scores,
        out_domain_batches=ood_batches,
        active_passes=2,
    )
    assert sess.num_tasks == 2
    assert sess.guard_g4_promotions == 1
    assert sess.guard_g4_rollbacks == 1
    assert sess.task_reports[0].promoted is True
    assert sess.task_reports[1].promoted is False
    assert sess.task_reports[1].rolled_back is True
    assert sess.task_reports[1].max_rollback_diff == 0.0
    assert sess.task1_forgetting == 0.0
    assert sess.frozen_experts_intact is True


# ==============================================================================
# 3. `collect_anchor_hiddens` Exception Safety, d=1/d=2 Fidelity, & SHA Guard
# ==============================================================================
def test_collect_anchor_hiddens_no_hook_leak_d1_d2_and_frozen_expert_tamper_guard() -> None:
    torch.manual_seed(313)
    model, ctl, spec = _build_looped_d2_toy(seed=313, hidden_size=32, vocab_size=97, structure_domain_subspaces=False)
    mgr = _mount_early_core_engram(model, ctl, spec)
    bank = mgr.bank
    for p in model.parameters():
        p.requires_grad_(False)
    sha0 = sha256_frozen_experts(model, include_shared=False)

    ids = torch.randint(4, 90, (2, 10), dtype=torch.long)
    mask = torch.ones((2, 10), dtype=torch.long)
    mask[:, -2:] = 0  # 16 valid tokens per batch

    # d=1 vs d=2 visit counts: prelude L2 visited 1x always; core L7, L11 visited 1x at d=1 and 2x at d=2!
    h_d1 = collect_anchor_hiddens(model, bank, [{"input_ids": ids, "attention_mask": mask}], active_passes=1)
    assert h_d1[2].shape == (16, 32)
    assert h_d1[7].shape == (16, 32)
    assert h_d1[11].shape == (16, 32)
    assert ctl.active_passes == 2  # restored cleanly!

    h_d2 = collect_anchor_hiddens(model, bank, [{"input_ids": ids, "attention_mask": mask}], active_passes=2)
    assert h_d2[2].shape == (16, 32)
    assert h_d2[7].shape == (32, 32)
    assert h_d2[11].shape == (32, 32)
    assert ctl.active_passes == 2

    # Record hook counts on every physical layer before an exception-throwing forward
    phys_layers = ctl._orig["layers"]
    hook_counts_before = [len(lyr._forward_hooks) for lyr in phys_layers]

    def _boom_hook(_mod: Any, _inp: Any, _out: Any) -> None:
        raise RuntimeError("synthetic mid-forward crash")

    crash_handle = phys_layers[9].register_forward_hook(_boom_hook)
    model.train()
    try:
        with pytest.raises(RuntimeError, match="synthetic mid-forward crash"):
            collect_anchor_hiddens(model, bank, [ids], active_passes=1)
    finally:
        crash_handle.remove()

    # Zero leaked hooks, restored `model.training`, restored `active_passes`, intact frozen experts!
    assert [len(lyr._forward_hooks) for lyr in phys_layers] == hook_counts_before
    assert model.training is True
    assert ctl.active_passes == 2
    assert sha256_frozen_experts(model, include_shared=False) == sha0

    # Non-looped `40L`-style `d=1` auto-mount + SHA tamper guard
    d1_model = build_toy(seed=11, hidden_size=32, num_hidden_layers=16)
    d1_pipe = EngramGuardPipeline(
        d1_model,
        config=EngramGuardPipelineConfig(
            engram_cfg={
                "enabled": True,
                "preset": "blackwell_sparse",
                "d_model": 32,
                "anchor_layers": [7, 11],
                "num_passes": 1,
                "coda_start": 12,
                "num_experts": 8,
                "top_k": 2,
                "moe_intermediate_size": 16,
                "shared_intermediate_size": 16,
                "tier1a_buckets": 64,
                "tier1b_buckets": 128,
                "tier1_dim": 8,
                "module_drop_prob": 0.0,
                "elastic_training": False,
            },
            enforce_frozen_experts_sha=True,
        ),
    )
    ok, _ = d1_pipe.verify_frozen_experts()
    assert ok is True

    # Tamper a frozen routed expert -> pipeline MUST catch it and raise RuntimeError!
    with torch.no_grad():
        d1_model.model.layers[0].mlp.experts.down_proj[0, 0, 0].add_(1.0)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        d1_pipe.verify_frozen_experts()
    d1_pipe.detach()


# ==============================================================================
# 4. Production Blackwell Stage Config (`configs/stages/s5_fuse_a_engram_guard_g4.yaml`)
# ==============================================================================
def test_s5_fuse_a_engram_guard_g4_stage_config() -> None:
    cfg_path = os.path.join(ROOT, "configs", "stages", "s5_fuse_a_engram_guard_g4.yaml")
    raw_text = Path(cfg_path).read_text(encoding="utf-8")

    # Hard constraints: ZERO HBM mentions, explicit 96 GB GDDR7 ECC, ZERO opus46_* sources
    assert "HBM" not in raw_text, "stage config must write '96 GB GDDR7 ECC', never 'HBM'"
    assert "96 GB GDDR7 ECC" in raw_text
    assert "opus46" not in raw_text.lower()

    cfg = load_config(cfg_path)
    assert cfg.stage == "s5_fuse_a_engram_guard_g4"
    assert cfg.stage_type == "lm"
    assert cfg.run.name == "s5_fuse_a_engram_guard_g4"
    assert cfg.model.name == "unsloth/Qwen3.6-35B-A3B-NVFP4"

    # Builds on winning Stage U1 `v2@300` (`runs/s2_v4_opt_ab_loop_unlock_v2`, 64L d=2)
    assert cfg.train.init_from == "runs/s2_v4_opt_ab_loop_unlock_v2"
    assert cfg.train.steps == 300
    assert cfg.train.micro_batch == 1
    assert cfg.train.grad_accum == 8
    assert cfg.train.micro_batch * cfg.train.grad_accum * cfg.data.seq_len == 65_536
    assert cfg.train.prefetch_batches == 16
    assert cfg.train.log_every == 5
    assert cfg.train.ckpt_every == 50
    assert cfg.train.eval_every == 50
    assert cfg.loop.enabled is True
    assert cfg.loop.prelude_end == 12
    assert cfg.loop.core_end == 36
    assert cfg.loop.num_passes == 2
    assert cfg.loop.target_virtual_layers == 64
    assert list(cfg.loop.bridge_init) == pytest.approx([0.05, 0.80, 0.15])
    assert cfg.loop.bridge_anchor_max_start == pytest.approx(0.40)
    assert cfg.loop.bridge_anchor_max_end == pytest.approx(0.40)
    assert cfg.loop.bridge_anchor_aux_weight == pytest.approx(0.05)
    assert cfg.loop.gate_floor_start == pytest.approx(0.02)
    assert cfg.loop.gate_floor_end == pytest.approx(0.02)
    assert cfg.loop.gate_init == pytest.approx(-2.0)
    assert cfg.loop.capture_pass_hiddens is False
    assert cfg.loop.checkpoint_every == 1
    assert cfg.loop.checkpoint_coda is True
    assert cfg.gdn2.enabled is True
    assert cfg.gdn2.checkpoint_segments is False
    assert cfg.gdn2.fla_segment_len == 0
    assert cfg.lsa.enabled is True
    assert cfg.experts.enabled is False

    # 100% frozen base + GDN-2 + D-LSA + loop_adapters + NVFP4 MoE experts; ONLY Engram trainable
    assert cfg.train.sha256_frozen_experts is True
    assert list(cfg.train.trainable) == []
    assert cfg.train.train_loop_adapters is False
    assert cfg.train.train_gdn2 is False
    assert cfg.train.train_lsa is False
    assert cfg.train.train_engram is True
    assert list(cfg.train.allowed_groups) == ["engram"]

    # `engram:` section
    assert cfg.engram.enabled is True
    assert cfg.engram.preset == "blackwell_early_core"
    assert cfg.engram.use_aux_free_balance is True
    assert cfg.engram.scope_threshold == pytest.approx(0.55)
    assert cfg.engram.wise_num_clusters == 8

    # `guard_g4:` section
    assert cfg.guard_g4.graduation_min_hits == 2
    assert cfg.guard_g4.graduation_min_stability == pytest.approx(0.65)
    assert cfg.guard_g4.soft_hurt_lambda == pytest.approx(2.0)
    assert cfg.guard_g4.max_hurt_frac == pytest.approx(0.05)
    assert cfg.guard_g4.smf_topk_frac == pytest.approx(0.15)
    assert cfg.guard_g4.rollback_on_hurt is True

    # Pipeline config parser cleanly strips `wise_num_clusters` and validates `blackwell_early_core` on 40L/2048D 64L!
    pipe_cfg = EngramGuardPipelineConfig.from_stage_config(cfg)
    assert pipe_cfg.wise_num_clusters == 8
    assert pipe_cfg.graduation_min_hits == 2
    assert pipe_cfg.graduation_min_stability == pytest.approx(0.65)
    assert pipe_cfg.soft_hurt_lambda == pytest.approx(2.0)
    assert pipe_cfg.max_hurt_frac == pytest.approx(0.05)
    assert pipe_cfg.smf_topk_frac == pytest.approx(0.15)
    assert pipe_cfg.rollback_on_hurt is True
    assert pipe_cfg.enforce_frozen_experts_sha is True
    assert pipe_cfg.active_passes == 2

    mcfg = EngramMountConfig.from_dict(pipe_cfg.engram_cfg)  # type: ignore[arg-type]
    spec_64l = LoopSpec(prelude_end=12, core_end=36, num_passes=2, target_virtual_layers=64)
    mcfg.validate(num_layers=40, loop_spec=spec_64l, hidden_size=2048)
    assert mcfg.engram.anchor_layers == (2, 15, 19, 23, 27, 31, 35)
    assert mcfg.engram.use_aux_free_balance is True
    assert mcfg.engram.scope_threshold == pytest.approx(0.55)

    # Data sources clean-room check (8K packing + human-voice/reasoning mix + full Nov-2026 decontamination)
    from qloop.data.mixture import resolve_source_spec
    from qloop.data.registry import eval_specs_for_group

    assert cfg.data.seq_len == 8192
    src_weights = {s["name"]: float(s["weight"]) for s in cfg.data.sources}
    assert src_weights == {
        "aya_human_zh_en": pytest.approx(0.30),
        "nemotron_chat": pytest.approx(0.20),
        "nemotron_post": pytest.approx(0.20),
        "openthoughts3": pytest.approx(0.15),
        "finepdfs_mix": pytest.approx(0.15),
    }
    assert not any("opus46" in n.lower() for n in src_weights)
    for src in cfg.data.sources:
        spec = resolve_source_spec(dict(src))
        assert spec.role in ("sft", "pretrain")
    assert sum(float(s["weight"]) for s in cfg.data.sources) == pytest.approx(1.0)
    assert math.isclose(sum(float(s["weight"]) for s in cfg.data.sources), 1.0, abs_tol=1e-9)

    expected_decontam_groups = [
        "aime_2026",
        "hmmt_2026",
        "apex_math",
        "gpqa",
        "hle",
        "livecodebench",
        "terminal_bench",
        "hfe",
        "human_presence",
        "mmlu_pro",
        "frames",
        "browsecomp",
        "arc_agi_2",
        "kernelbench",
    ]
    assert len(expected_decontam_groups) == 14
    assert "mrcr" not in expected_decontam_groups
    assert cfg.data.decontaminate.enabled is True
    assert cfg.data.decontaminate.ngram == 13
    assert cfg.data.decontaminate.on_missing == "warn"
    assert list(cfg.data.decontaminate.groups) == expected_decontam_groups
    for g in expected_decontam_groups:
        assert eval_specs_for_group(g), f"missing eval specs for decontamination group {g!r}"
    assert list(cfg.eval_quick.depths) == [1, 2]

    # Direct `EngramMountConfig.from_dict(cfg["engram"])` ignores pipeline-only `wise_*` metadata
    # while still rejecting genuinely unknown typos.
    direct_mcfg = EngramMountConfig.from_dict(cfg["engram"])
    direct_mcfg.validate(num_layers=40, loop_spec=spec_64l, hidden_size=2048)
    assert direct_mcfg.enabled is True
    assert direct_mcfg.engram.anchor_layers == (2, 15, 19, 23, 27, 31, 35)
    assert direct_mcfg.engram.scope_threshold == pytest.approx(0.55)
    with pytest.raises(ValueError, match="unknown engram"):
        EngramMountConfig.from_dict({**dict(cfg["engram"]), "unknown_typo_key": 123})
    with pytest.raises(ValueError, match="unknown engram"):
        EngramMountConfig.from_dict({**dict(cfg["engram"]), "wise_typo_key": 123})


def test_memory_package_exports_engram_pipeline_symbols() -> None:
    """`qloop.memory` cleanly exports Stage U5 Engram pipeline symbols without circular imports."""
    import qloop.memory as qmem

    expected = (
        "EngramGuardPipeline",
        "EngramGuardPipelineConfig",
        "ContinualTaskSpec",
        "ContinualTaskReport",
        "ContinualSessionReport",
        "GuardedGraduationStepResult",
        "collect_anchor_hiddens",
    )
    for name in expected:
        assert name in qmem.__all__
        assert getattr(qmem, name) is not None


# ==============================================================================
# 5. Stage U1 -> U5 `init_from` (no `engram.*` keys) Checkpoint Restoration
# ==============================================================================
def test_stage_u1_to_u5_init_from_checkpoint_without_engram_keys(tmp_path: Path) -> None:
    """Restoring a Stage U1-style checkpoint (`loop_adapters.*`, ZERO `engram.*` keys) into a Stage U5 stack
    (`engram.enabled=True`, `strict=False`, `allowed_groups=["engram"]`) succeeds cleanly, preserves Step-0
    `gamma_init=0.0` bit-exact outputs at `d=1` and `d=2`, and leaves ONLY `engram.*` trainable."""
    from qloop.config import Cfg
    from qloop.train.checkpoint import CheckpointManager
    from qloop.train.stack import build_stack
    from qloop.train.trainer import LMTrainer

    torch.manual_seed(2026)
    base_loop_cfg: dict[str, Any] = {
        "enabled": True,
        "prelude_end": 4,
        "core_end": 12,
        "num_passes": 2,
        "target_virtual_layers": 24,
        "bridge_init": [0.05, 0.80, 0.15],
        "bridge_rank": 16,
        "bridge_mode": "subspace",
        "gate_mode": "softplus_floor",
        "gate_floor_start": 0.02,
        "gate_floor_end": 0.02,
        "gate_init": -2.0,
        "attn_adapter_rank": 8,
        "step_embedding": True,
        "per_pass_router": True,
        "router_adapter_rank": 8,
        "write_mask": True,
        "checkpoint": True,
    }
    base_gdn2_cfg: dict[str, Any] = {"enabled": True, "rank": 8, "chunk_size": 16, "backend": "auto"}
    base_lsa_cfg: dict[str, Any] = {
        "enabled": True,
        "mode": "sparse",
        "index_dim": 8,
        "pool": 2,
        "block_size": 16,
        "avg_bucket_keys": 4,
        "max_bucket_keys": 8,
        "num_select": 4,
        "window": 16,
        "sinks": 4,
    }
    model_cfg: dict[str, Any] = {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 2026}}

    # 1. Build & perturb a Stage U1-style stack (`loop_adapters.*` trained, NO `engram.*`)
    u1_cfg: dict[str, Any] = {
        "stage": "s2_v4_opt_ab_loop_unlock_v2",
        "model": model_cfg,
        "loop": dict(base_loop_cfg),
        "gdn2": dict(base_gdn2_cfg),
        "lsa": dict(base_lsa_cfg),
        "train": {
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": True,
            "train_gdn2": False,
            "train_lsa": False,
            "allowed_groups": ["loop_adapters"],
        },
    }
    st_u1 = build_stack(u1_cfg)
    assert st_u1.loop is not None and st_u1.engram is None
    loop_keys = [n for n in st_u1.named_trainable if n.startswith("loop_adapters.")]
    assert loop_keys and len(loop_keys) == len(st_u1.named_trainable)

    # Simulate trained U1 loop adapter weights so restoration measurably changes d=2 outputs
    with torch.no_grad():
        for idx, k in enumerate(sorted(loop_keys)):
            st_u1.named_trainable[k].add_(0.03 * ((idx % 5) + 1))

    u1_saved = st_u1.checkpoint_params()
    u1_meta = st_u1.describe()
    assert any(k.startswith("loop_adapters.") for k in u1_saved)
    assert not any(k.startswith("engram.") for k in u1_saved)
    assert u1_meta["engram"] is None

    probe_ids = torch.randint(4, 90, (2, 16))
    st_u1.model.eval()
    with torch.no_grad():
        st_u1.loop.set_active_passes(1)
        u1_logits_d1 = st_u1.model(input_ids=probe_ids).logits.clone()
        st_u1.loop.set_active_passes(2)
        u1_logits_d2 = st_u1.model(input_ids=probe_ids).logits.clone()

    u1_dir = tmp_path / "runs" / "s2_v4_opt_ab_loop_unlock_v2"
    CheckpointManager(str(u1_dir), keep_last=1).save(
        step=300,
        params=u1_saved,
        optim_state=None,
        state={"stage": "s2_v4_opt_ab_loop_unlock_v2", "stack": u1_meta},
    )

    # 2. Build Stage U5 stack (`engram.enabled=True`, `gamma_init=0.0`, `allowed_groups=["engram"]`)
    u5_cfg: dict[str, Any] = {
        "stage": "s5_fuse_a_engram_guard_g4",
        "stage_type": "lm",
        "model": model_cfg,
        "loop": dict(base_loop_cfg),
        "gdn2": dict(base_gdn2_cfg),
        "lsa": dict(base_lsa_cfg),
        "engram": {
            "enabled": True,
            "preset": "blackwell_early_core",
            "anchor_layers": [2, 7, 11],
            "num_passes": 2,
            "gamma_init": 0.0,
            "num_experts": 16,
            "top_k": 4,
            "moe_intermediate_size": 24,
            "shared_intermediate_size": 24,
            "tier1a_buckets": 64,
            "tier1b_buckets": 128,
            "tier1_dim": 16,
            "use_aux_free_balance": True,
            "scope_threshold": 0.55,
            "wise_num_clusters": 8,
            "module_drop_prob": 0.0,
            "elastic_training": False,
        },
        "train": {
            "init_from": str(u1_dir),
            "resume": False,
            "steps": 1,
            "micro_batch": 1,
            "grad_accum": 1,
            "log_every": 1,
            "ckpt_every": 1,
            "eval_every": 1,
            "sha256_frozen_experts": True,
            "trainable": [],
            "train_loop_adapters": False,
            "train_gdn2": False,
            "train_lsa": False,
            "train_d1_lora": False,
            "train_engram": True,
            "allowed_groups": ["engram"],
            "optim": {"lr": 1.0e-4, "warmup_steps": 1, "lr_mult": {"engram": 10.0}},
        },
        "data": {
            "seq_len": 32,
            "sources": [{"name": "toy_text", "weight": 1.0}],
        },
        "eval_quick": {"n_batches": 1, "depths": [1, 2]},
        "_meta_": {"config_path": "inline"},
    }

    st_u5 = build_stack(u5_cfg)
    assert st_u5.loop is not None and st_u5.engram is not None

    # Before restoring U1 weights, d=2 logits differ from the trained Stage U1 model
    st_u5.model.eval()
    with torch.no_grad():
        st_u5.loop.set_active_passes(2)
        unrestored_d2 = st_u5.model(input_ids=probe_ids).logits.clone()
    assert not torch.equal(unrestored_d2, u1_logits_d2)

    # `strict=True` must fail on missing `engram.*` keys; `strict=False` (`init_from`) restores cleanly
    with pytest.raises(RuntimeError, match="engram\\."):
        st_u5.restore_checkpoint(u1_saved, strict=True, prior_stack_meta=u1_meta)

    counts = st_u5.restore_checkpoint(u1_saved, strict=False, prior_stack_meta=u1_meta)
    assert counts["trainable"] == 0
    assert counts["carried"] == len(u1_saved)
    assert counts["passthrough"] == 0
    assert counts["buffers"] == 0
    assert st_u5.verify_frozen_experts() == st_u5.frozen_experts_sha256

    # All Stage U1 `loop_adapters.*` restored bit-exact into frozen carried params
    for k in loop_keys:
        assert torch.equal(st_u5.named_all[k], u1_saved[k])
        assert st_u5.named_all[k].requires_grad is False

    # Strictly ONLY `engram.*` parameters are trainable when `allowed_groups=["engram"]`
    assert st_u5.named_trainable
    assert all(n.startswith("engram.") for n in st_u5.named_trainable)
    assert all(p.requires_grad for p in st_u5.named_trainable.values())
    assert [n for n, p in st_u5.named_all.items() if p.requires_grad and not n.startswith("engram.")] == []

    # Step-0 `gamma_init=0.0` preserves bit-exact Stage U1 outputs at BOTH d=1 and d=2
    for lyr in st_u5.engram.bank.anchor_layers:
        assert torch.all(st_u5.engram.bank.anchor(lyr).gamma == 0.0)
    st_u5.model.eval()
    with torch.no_grad():
        st_u5.loop.set_active_passes(1)
        assert torch.equal(st_u5.model(input_ids=probe_ids).logits, u1_logits_d1)
        st_u5.loop.set_active_passes(2)
        assert torch.equal(st_u5.model(input_ids=probe_ids).logits, u1_logits_d2)

    # 3. End-to-end `LMTrainer` `train.init_from` warm-start from Stage U1 run directory
    u5_dir = tmp_path / "runs" / "s5_fuse_a_engram_guard_g4"
    tr = LMTrainer(Cfg(u5_cfg), str(u5_dir))
    tr.maybe_resume()
    assert tr.resume_mode == "init_from"
    assert tr.stack.loop is not None and tr.stack.engram is not None
    assert tr.stack.named_trainable
    assert all(n.startswith("engram.") for n in tr.stack.named_trainable)
    assert [n for n, p in tr.stack.named_all.items() if p.requires_grad and not n.startswith("engram.")] == []
    assert tr.stack.verify_frozen_experts() == tr.stack.frozen_experts_sha256

    tr.stack.model.eval()
    with torch.no_grad():
        tr.stack.loop.set_active_passes(1)
        assert torch.equal(tr.stack.model(input_ids=probe_ids).logits, u1_logits_d1)
        tr.stack.loop.set_active_passes(2)
        assert torch.equal(tr.stack.model(input_ids=probe_ids).logits, u1_logits_d2)
