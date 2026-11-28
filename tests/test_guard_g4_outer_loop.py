"""Comprehensive CPU tests for `GUARD G4` Unified Dual-Loop `LSA-NL` Fast Outer Loop Controller."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from qloop.memory import (
    AnchoredMoEEngramBank,
    EngramConfig,
    EngramSMFTracker,
    EpisodicSideMemoryBank,
    ESMConfig,
    ESMLedgerEntry,
    FailureLedgerRuleProposer,
    GuardEngramGraduationResult,
    GuardGraduationResult,
    GuardOuterConfig,
    GuardProposalResult,
    KVBlobConfig,
    KVMemBlob,
    LSANLGuardOuterLoop,
    ReflectiveRuleProposal,
    SoftHurtGateConfig,
    SoftHurtOutcome,
    SplitHorizonKVBlobStore,
    evaluate_soft_hurt,
    pack_kv_blob,
)
from qloop.memory.guard_outer import _max_tensor_tree_diff
from qloop.train.sirsi import (
    REGRET_NEWLY_HURT,
    REGRET_PINNED_PASS,
    REGRET_UNSOLVED_CHRONIC,
    REGRET_UNSOLVED_NOVEL,
    TAG_LOOP_DEGENERATION,
    FailureLedger,
    TaskRegretTracker,
)


def _make_kv_cfg(**overrides: Any) -> KVBlobConfig:
    defaults: dict[str, Any] = {
        "num_global_layers": 2,
        "num_kv_heads": 2,
        "head_dim": 128,
        "rotary_dim": 64,
        "blob_tokens": 8,
        "index_dim": 32,
        "salience_threshold": 0.25,
        "dedup_cos_threshold": 0.90,
        "min_retention": 0.15,
        "initial_stability": 1.0,
        "hardening_factor": 2.0,
        "graduation_hits": 2,
        "graduation_min_stability": 4.0,
    }
    defaults.update(overrides)
    return KVBlobConfig(**defaults)


def _make_blob(
    blob_id: str,
    centroid_dir: torch.Tensor,
    *,
    cfg: KVBlobConfig,
    t_created: float = 0.0,
    salience: float = 0.85,
    tags: tuple[str, ...] = (),
    with_gdn2: bool = False,
) -> KVMemBlob:
    k = torch.randn(cfg.num_global_layers, cfg.num_kv_heads, cfg.blob_tokens, cfg.head_dim)
    v = torch.randn_like(k)
    c_mat = F.normalize(centroid_dir.float(), dim=-1).unsqueeze(0).expand(cfg.num_global_layers, -1).contiguous()
    blob = pack_kv_blob(
        k,
        v,
        blob_id=blob_id,
        config=cfg,
        coarse_centroid=c_mat,
        t_created=t_created,
        t_valid=t_created,
        salience=salience,
        topic_tags=tags,
    )
    if with_gdn2:
        blob.gdn2_recurrent_states = {0: torch.randn(1, 2, 8, 8, dtype=torch.float32)}
        blob.gdn2_conv_states = {0: torch.randn(1, 16, 4, dtype=torch.float32)}
    return blob


def _make_esm_bank(d_model: int = 32, r_hidden: int = 96, layers: tuple[int, ...] = (15, 19)) -> EpisodicSideMemoryBank:
    cfg = ESMConfig(
        d_model=d_model,
        r_hidden=r_hidden,
        anchor_layers=layers,
        scope_threshold=0.65,
        ridge_alpha=1e-4,
        max_rel_delta_norm=0.03,
        seed=2026,
    )
    return EpisodicSideMemoryBank(cfg)


# ==============================================================================
# 1. `Soft-HURT` Math Edge Cases (100% Parity with `G1` in `src/qloop/train/rl.py`)
# ==============================================================================


def test_soft_hurt_math_clamping_asymmetry_caps_and_bootstrap() -> None:
    cfg = SoftHurtGateConfig(
        lambda_hurt=2.0,
        min_soft_hurt=0.0,
        max_hurt_frac=0.05,
        max_bench_drop=0.025,
        pass_threshold=0.5,
    )

    # 1a. Empty baseline -> bootstrap promotes cleanly and populates pinned_passed_ids
    boot = evaluate_soft_hurt(
        {},
        {"a0": 1.0, "a1": 0.0, "a2": 1.7},
        cfg=cfg,
        bench_map={"a0": "m", "a1": "m", "a2": "m"},
    )
    assert isinstance(boot, SoftHurtOutcome)
    assert boot.promoted is True
    assert boot.n_items == 3
    assert boot.gain_mean == 0.0 and boot.hurt_mean == 0.0 and boot.soft_hurt_score == 0.0
    assert boot.pinned_passed_ids == ("a0", "a2")
    assert boot.newly_hurt_ids == () and boot.newly_fixed_ids == ()
    assert boot.bench_deltas == {"m": 0.0}
    assert boot.rejection_reasons == ()

    # 1b. Clamping `[0, 1]`: bonus score > 1.0 (e.g., speedup 1.8) cannot mask a regression, negative clamped to 0
    base_clamp = {"i0": 1.0, "i1": 1.0, "i2": 0.0, "i3": 0.0}
    cand_clamp = {"i0": 1.8, "i1": 0.0, "i2": -0.5, "i3": 0.0}
    out_clamp = evaluate_soft_hurt(base_clamp, cand_clamp, cfg=cfg)
    assert out_clamp.promoted is False
    assert out_clamp.gain_mean == pytest.approx(0.0)
    assert out_clamp.hurt_mean == pytest.approx(0.25)
    assert out_clamp.soft_hurt_score == pytest.approx(-0.5)
    assert out_clamp.newly_hurt_ids == ("i1",)
    assert out_clamp.pinned_passed_ids == ("i0",)

    # 1c. Asymmetric lambda_hurt=2.0 rejects even when RAW mean increases!
    # 100 items: 3 fixed (+0.03), 2 hurt (-0.02) => raw delta = +0.01 > 0, hurt_frac = 0.02 <= 0.05,
    # BUT soft_hurt = 0.03 - 2.0 * 0.02 = -0.01 < 0 -> REJECTED!
    base_100 = {f"t{i}": (1.0 if i < 50 else 0.0) for i in range(100)}
    cand_raw_up = dict(base_100)
    cand_raw_up["t50"] = cand_raw_up["t51"] = cand_raw_up["t52"] = 1.0
    cand_raw_up["t0"] = cand_raw_up["t1"] = 0.0
    out_asym = evaluate_soft_hurt(base_100, cand_raw_up, cfg=cfg)
    assert out_asym.promoted is False
    assert out_asym.gain_mean == pytest.approx(0.03)
    assert out_asym.hurt_mean == pytest.approx(0.02)
    assert out_asym.hurt_frac == pytest.approx(0.02)
    assert out_asym.soft_hurt_score == pytest.approx(-0.01)
    assert out_asym.newly_hurt_ids == ("t0", "t1")
    assert out_asym.newly_fixed_ids == ("t50", "t51", "t52")
    assert any("soft_hurt_non_positive" in r for r in out_asym.rejection_reasons)

    # 1d. Exact zero tie with hurt > 0 (2 fixed, 1 hurt => soft_hurt = 0.0) -> REJECTED (G1 parity!)
    base_20 = {f"a{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    cand_tie = {**base_20, "a0": 0.0, "a10": 1.0, "a11": 1.0}
    out_tie = evaluate_soft_hurt(base_20, cand_tie, cfg=cfg)
    assert out_tie.promoted is False
    assert out_tie.soft_hurt_score == pytest.approx(0.0)
    assert any("soft_hurt_non_positive" in r for r in out_tie.rejection_reasons)

    # 1e. `max_hurt_frac` rejection despite positive `soft_hurt_score`:
    # 20 items: 6 fixed (+0.30), 2 hurt (-0.10) => soft_hurt = +0.10 > 0, BUT hurt_frac = 0.10 > 0.05 -> REJECTED
    cand_hf = {**base_20, "a0": 0.0, "a1": 0.0, "a10": 1.0, "a11": 1.0, "a12": 1.0, "a13": 1.0, "a14": 1.0, "a15": 1.0}
    out_hf = evaluate_soft_hurt(base_20, cand_hf, cfg=cfg)
    assert out_hf.promoted is False
    assert out_hf.soft_hurt_score == pytest.approx(0.10)
    assert out_hf.hurt_frac == pytest.approx(0.10)
    assert any("hurt_frac_exceeded" in r for r in out_hf.rejection_reasons)

    # 1f. `max_bench_drop` rejection despite positive overall `soft_hurt_score` and `hurt_frac <= 0.05`:
    # bench_a (10 items): +4 fixed (+0.40); bench_b (10 items): -1 hurt (-0.10 > 0.025)
    bench_map = {**{f"a{i}": "bench_a" for i in range(10)}, **{f"b{i}": "bench_b" for i in range(10)}}
    base_2b = {
        **{f"a{i}": (1.0 if i < 5 else 0.0) for i in range(10)},
        **{f"b{i}": (1.0 if i < 5 else 0.0) for i in range(10)},
    }
    cand_bdrop = {**base_2b, "a5": 1.0, "a6": 1.0, "a7": 1.0, "a8": 1.0, "b0": 0.0}
    out_bdrop = evaluate_soft_hurt(base_2b, cand_bdrop, cfg=cfg, bench_map=bench_map)
    assert out_bdrop.promoted is False
    assert out_bdrop.soft_hurt_score == pytest.approx(0.10)
    assert out_bdrop.hurt_frac == pytest.approx(0.05)
    assert out_bdrop.bench_deltas["bench_a"] == pytest.approx(0.40)
    assert out_bdrop.bench_deltas["bench_b"] == pytest.approx(-0.10)
    assert out_bdrop.max_bench_drop_seen == pytest.approx(0.10)
    assert any("bench_drop_exceeded" in r and "bench_b" in r for r in out_bdrop.rejection_reasons)

    # 1g. JSON-serializable diff dict & no-common-items guard
    diff = out_bdrop.to_diff_dict()
    assert json.loads(json.dumps(diff))["newly_hurt_ids"] == ["b0"]
    out_disjoint = evaluate_soft_hurt({"x0": 1.0}, {"y0": 1.0}, cfg=cfg)
    assert out_disjoint.promoted is False
    assert out_disjoint.rejection_reasons == ("no_common_items",)


# ==============================================================================
# 2. Tier-1 `propose_kv_rule`: Promote, GDN-2 Preservation, Salience & Soft-HURT Reject
# ==============================================================================


def test_tier1_propose_kv_rule_promote_gdn2_salience_and_soft_hurt_reject() -> None:
    torch.manual_seed(7)
    kv_cfg = _make_kv_cfg(salience_threshold=0.30)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    loop = LSANLGuardOuterLoop(store, config=GuardOuterConfig())

    base_scores = {f"q{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    bench_map = {f"q{i}": ("math" if i < 10 else "code") for i in range(20)}
    loop.initialize_baseline(base_scores, bench_map=bench_map)
    assert len(loop.pinned_passed) == 10

    basis = torch.eye(32, dtype=torch.float32)

    # 2a. Seed an initial active blob so we can test `supersede_ids` and `semantic_links`
    blob_v1 = _make_blob("rule_v1", basis[0], cfg=kv_cfg, t_created=1.0, salience=0.80, tags=("algebra",))
    blob_anchor = _make_blob("anchor_rule", basis[1], cfg=kv_cfg, t_created=1.0, salience=0.80, tags=("number_theory",))
    assert store.admit(blob_v1) is True
    assert store.admit(blob_anchor) is True

    # 2b. Promotion with GDN-2 states + supersede_ids + semantic_links
    blob_v2 = _make_blob(
        "rule_v2",
        basis[0] + 0.05 * basis[2],
        cfg=kv_cfg,
        t_created=2.0,
        salience=0.90,
        tags=("algebra", "verified"),
        with_gdn2=True,
    )
    assert blob_v2.gdn2_recurrent_states is not None and blob_v2.gdn2_conv_states is not None
    rec_snap = blob_v2.gdn2_recurrent_states[0].clone()
    conv_snap = blob_v2.gdn2_conv_states[0].clone()

    cand_good = {**base_scores, "q10": 1.0, "q11": 1.0}
    res_ok = loop.propose_kv_rule(
        blob_v2,
        eval_fn=lambda _b: cand_good,
        supersede_ids=("rule_v1",),
        semantic_links=(("anchor_rule", 0.77),),
        rule_meta={"source": "outer_test", "prompt": "SECRET_PROMPT_MUST_NOT_LEAK"},
        now=2.5,
    )
    assert isinstance(res_ok, GuardProposalResult)
    assert res_ok.promoted is True and res_ok.admitted is True
    assert res_ok.has_gdn2_state is True
    assert res_ok.superseded_ids == ("rule_v1",)
    assert res_ok.semantic_links_added == (("anchor_rule", 0.77),)
    assert "prompt" not in res_ok.rule_meta
    assert "rule_v2" in store.blobs
    # GDN-2 recurrent & conv states preserved bit-identically!
    stored_v2 = store.blobs["rule_v2"]
    assert stored_v2.gdn2_recurrent_states is not None and stored_v2.gdn2_conv_states is not None
    assert torch.equal(stored_v2.gdn2_recurrent_states[0], rec_snap)
    assert torch.equal(stored_v2.gdn2_conv_states[0], conv_snap)
    # Supersession tombstoned rule_v1 and semantic link added in DLMG
    assert store.blobs["rule_v1"].header.is_active(2.5) is False
    assert store.graph.semantic_edges["rule_v2"]["anchor_rule"] == pytest.approx(0.77)
    assert loop.baseline_items["q10"] == 1.0 and loop.baseline_items["q11"] == 1.0
    assert {"q10", "q11"}.issubset(loop.pinned_passed)
    assert len(loop.history) == 1

    # 2c. Salience-gate rejection: Soft-HURT passes, but salience < 0.30 -> admitted=False, baseline UNCHANGED!
    blob_low_sal = _make_blob("low_sal_rule", basis[3], cfg=kv_cfg, t_created=3.0, salience=0.10)
    cand_low_sal = {**loop.baseline_items, "q12": 1.0}
    baseline_before = dict(loop.baseline_items)
    pinned_before = set(loop.pinned_passed)
    history_len_before = len(loop.history)

    res_sal = loop.propose_kv_rule(blob_low_sal, eval_fn=lambda _b: cand_low_sal, now=3.0)
    assert res_sal.outcome.promoted is True
    assert res_sal.admitted is False
    assert res_sal.promoted is False
    assert res_sal.rejection_reasons == ("kv_salience_rejected",)
    assert "low_sal_rule" not in store.blobs
    assert loop.baseline_items == baseline_before
    assert loop.pinned_passed == pinned_before
    assert len(loop.history) == history_len_before

    # 2d. Soft-HURT rejection: kv_store & baseline untouched; newly_hurt_ids tracked in regret_tracker & history
    blob_bad = _make_blob("regressing_rule", basis[4], cfg=kv_cfg, t_created=4.0, salience=0.95)
    cand_bad = {**loop.baseline_items, "q0": 0.0, "q1": 0.0, "q13": 1.0}
    store_ids_before = set(store.blobs.keys())
    res_bad = loop.propose_kv_rule(blob_bad, eval_fn=lambda _b: cand_bad, now=4.0)
    assert res_bad.promoted is False and res_bad.admitted is False
    assert res_bad.outcome.promoted is False
    assert res_bad.outcome.newly_hurt_ids == ("q0", "q1")
    assert set(store.blobs.keys()) == store_ids_before
    assert loop.baseline_items == baseline_before
    assert len(loop.history) == history_len_before + 1
    assert loop.regret_tracker.states["q0"].last_pass_rate == 0.0
    assert loop.regret_tracker.states["q0"].best_pass_rate == 1.0
    assert loop.regret_tracker.states["q1"].last_pass_rate == 0.0


# ==============================================================================
# 3. Tier-2 `graduate_kv_to_esm`: Real `ESM` Promote, Multi-Layer Rollback, Exception Safety
# ==============================================================================


def test_tier2_graduate_kv_to_esm_promote_rollback_and_exception_safety() -> None:
    torch.manual_seed(2026)
    d_model = 32
    r_hidden = 96
    kv_cfg = _make_kv_cfg(graduation_hits=2, graduation_min_stability=4.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    esm_bank = _make_esm_bank(d_model=d_model, r_hidden=r_hidden, layers=(15, 19))

    # Protect general-corpus subspace on both layers
    h_general = torch.zeros(12, d_model, dtype=torch.float32)
    h_general[:, :16] = torch.randn(12, 16)
    for lyr in (15, 19):
        esm_bank.register_general_subspace(lyr, h_general, energy_threshold=0.995)

    loop = LSANLGuardOuterLoop(
        store,
        esm_bank=esm_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=4),
    )
    base_scores = {f"m{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    loop.initialize_baseline(base_scores, bench_map={f"m{i}": "aime" for i in range(20)})

    # Require esm_bank error check on a bankless controller
    no_esm_loop = LSANLGuardOuterLoop(store)
    with pytest.raises(ValueError, match="esm_bank"):
        no_esm_loop.graduate_kv_to_esm(compile_fn=lambda _b, _e: [], eval_fn=lambda _b, _e: base_scores)

    basis = torch.eye(32, dtype=torch.float32)
    b_promote = _make_blob("grad_good", basis[0], cfg=kv_cfg, t_created=0.0, salience=0.90, tags=("calculus",))
    b_reject = _make_blob("grad_bad", basis[1], cfg=kv_cfg, t_created=0.0, salience=0.85, tags=("geometry",))
    b_crash = _make_blob("grad_crash", basis[2], cfg=kv_cfg, t_created=0.0, salience=0.80, tags=("algebra",))

    assert store.admit(b_promote) is True
    assert store.admit(b_reject) is True
    assert store.admit(b_crash) is True

    # Harden all three so they qualify for graduation (`hits >= 2, stability >= 4.0`)
    for bid in ("grad_good", "grad_bad", "grad_crash"):
        store.record_hit(bid, now=1.0)
        store.record_hit(bid, now=2.0)

    def _compile_multi_layer(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> list[tuple[int, ESMLedgerEntry]]:
        entries: list[tuple[int, ESMLedgerEntry]] = []
        for idx, lyr in enumerate((15, 19)):
            h_trig = torch.zeros(3, d_model, dtype=torch.float32)
            h_trig[:, 16:] = F.normalize(torch.randn(3, 16), dim=-1) * 10.0
            y_tgt = F.normalize(torch.randn(3, d_model), dim=-1) * 0.15
            entry, leak = bank.compile_nullspace_ridge(
                lyr, h_trig, y_tgt, entry_id=f"{blob.blob_id}_L{lyr}_{idx}"
            )
            assert leak < 1e-12
            entries.append((lyr, entry))
        return entries

    # 3a. Promotion case: graduate ONLY `grad_good` first (via graduation_max_per_cycle=1, highest salience)
    loop.config.graduation_max_per_cycle = 1
    res_prom_list = loop.graduate_kv_to_esm(
        compile_fn=_compile_multi_layer,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "m10": 1.0, "m11": 1.0},
        now=3.0,
    )
    assert len(res_prom_list) == 1
    res_prom = res_prom_list[0]
    assert isinstance(res_prom, GuardGraduationResult)
    assert res_prom.blob_id == "grad_good"
    assert res_prom.promoted is True
    assert res_prom.superseded_in_kv is True
    assert res_prom.max_post_leakage < 1e-12
    assert len(res_prom.compiled_entries) == 2
    assert res_prom.rolled_back_entries == ()
    # Blob tombstoned in kv_store, ESM weights retained, graduated_rules populated
    assert store.blobs["grad_good"].header.is_active(3.0) is False
    assert store.blobs["grad_good"].header.is_active() is False
    assert float(esm_bank.anchor(15).w_down.abs().max()) > 0.0
    assert float(esm_bank.anchor(19).w_down.abs().max()) > 0.0
    assert len(loop.graduated_rules) == 1
    assert loop.baseline_items["m10"] == 1.0 and loop.baseline_items["m11"] == 1.0

    # Snapshot ESM weights & basis across BOTH layers before rejection test
    snap_w15 = esm_bank.anchor(15).w_down.detach().clone()
    snap_w19 = esm_bank.anchor(19).w_down.detach().clone()
    snap_b15 = esm_bank.anchor(15).active_basis.detach().clone()
    snap_b19 = esm_bank.anchor(19).active_basis.detach().clone()
    snap_p15 = esm_bank.anchor(15).scope_prototypes.detach().clone()
    snap_p19 = esm_bank.anchor(19).scope_prototypes.detach().clone()

    # 3b. Rejection case: `grad_bad` is next highest salience; multi-layer ESM write MUST roll back `< 1e-6`!
    res_rej_list = loop.graduate_kv_to_esm(
        compile_fn=_compile_multi_layer,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "m0": 0.0, "m1": 0.0, "m12": 1.0},
        now=4.0,
    )
    assert len(res_rej_list) == 1
    res_rej = res_rej_list[0]
    assert res_rej.blob_id == "grad_bad"
    assert res_rej.promoted is False
    assert res_rej.superseded_in_kv is False
    # Rolled back in exact reverse order!
    assert res_rej.rolled_back_entries == tuple(reversed(res_rej.compiled_entries))
    assert float((esm_bank.anchor(15).w_down - snap_w15).abs().max()) < 1e-6
    assert float((esm_bank.anchor(19).w_down - snap_w19).abs().max()) < 1e-6
    assert torch.equal(esm_bank.anchor(15).active_basis, snap_b15)
    assert torch.equal(esm_bank.anchor(19).active_basis, snap_b19)
    assert torch.equal(esm_bank.anchor(15).scope_prototypes, snap_p15)
    assert torch.equal(esm_bank.anchor(19).scope_prototypes, snap_p19)
    # Rejected blob stays ACTIVE in kv_store
    assert store.blobs["grad_bad"].header.is_active(4.0) is True
    assert loop.baseline_items["m0"] == 1.0

    # 3c. Exception-in-`eval_fn` safety: MUST still roll back multi-layer ESM cleanly before propagating!
    # Give `grad_crash` an extra hit so it sorts ahead of `grad_bad`
    store.record_hit("grad_crash", now=4.5)

    def _exploding_eval(_b: KVMemBlob, _e: EpisodicSideMemoryBank) -> dict[str, float]:
        raise ValueError("synthetic eval failure mid-graduation")

    with pytest.raises(ValueError, match="synthetic eval failure"):
        loop.graduate_kv_to_esm(
            compile_fn=_compile_multi_layer,
            eval_fn=_exploding_eval,
            now=5.0,
        )

    assert float((esm_bank.anchor(15).w_down - snap_w15).abs().max()) < 1e-6
    assert float((esm_bank.anchor(19).w_down - snap_w19).abs().max()) < 1e-6
    assert torch.equal(esm_bank.anchor(15).active_basis, snap_b15)
    assert torch.equal(esm_bank.anchor(19).active_basis, snap_b19)
    assert store.blobs["grad_crash"].header.is_active(5.0) is True
    assert loop.history[-1]["kind"] == "esm_graduation_exception_rollback"
    assert loop.history[-1]["blob_id"] == "grad_crash"
    assert loop.history[-1]["error_type"] == "ValueError"
    # General-corpus tokens STILL suffer exact 0.0 WISE drift after promote + rollback + crash-rollback
    assert torch.equal(esm_bank(15, h_general), torch.zeros_like(h_general))
    assert torch.equal(esm_bank(19, h_general), torch.zeros_like(h_general))


def test_tier2_graduate_partial_compile_and_malformed_eval_rollback() -> None:
    torch.manual_seed(303)
    d_model = 32
    r_hidden = 96
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    esm_bank = _make_esm_bank(d_model=d_model, r_hidden=r_hidden, layers=(15, 19))

    # Pre-seed an existing promoted entry on layer 15 so rollback must preserve prior state cleanly
    h_pre = F.normalize(torch.randn(2, d_model), dim=-1) * 8.0
    y_pre = F.normalize(torch.randn(2, d_model), dim=-1) * 0.10
    esm_bank.compile_nullspace_ridge(15, h_pre, y_pre, entry_id="pre_existing_L15")

    loop = LSANLGuardOuterLoop(
        store,
        esm_bank=esm_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=1),
    )
    loop.initialize_baseline({"m0": 1.0, "m1": 0.0}, bench_map={"m0": "aime", "m1": "aime"})

    basis = torch.eye(32, dtype=torch.float32)
    b_target = _make_blob("b_partial", basis[0], cfg=kv_cfg, t_created=0.0, salience=0.90)
    assert store.admit(b_target) is True
    store.record_hit("b_partial", now=1.0)

    snap_w15 = esm_bank.anchor(15).w_down.detach().clone()
    snap_w19 = esm_bank.anchor(19).w_down.detach().clone()
    snap_b15 = esm_bank.anchor(15).active_basis.detach().clone()
    snap_b19 = esm_bank.anchor(19).active_basis.detach().clone()
    snap_p15 = esm_bank.anchor(15).scope_prototypes.detach().clone()
    snap_p19 = esm_bank.anchor(19).scope_prototypes.detach().clone()
    active_l15_before = [e.entry_id for e in esm_bank.anchor(15).ledger if e.active]
    active_l19_before = [e.entry_id for e in esm_bank.anchor(19).ledger if e.active]

    # (a) Partial multi-layer `compile_fn` crash: layer 15 compiles, layer 19 raises before returning
    def _partial_crashing_compile(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> list[tuple[int, ESMLedgerEntry]]:
        h_trig = F.normalize(torch.randn(2, d_model), dim=-1) * 8.0
        y_tgt = F.normalize(torch.randn(2, d_model), dim=-1) * 0.10
        bank.compile_nullspace_ridge(15, h_trig, y_tgt, entry_id=f"{blob.blob_id}_L15_partial")
        raise RuntimeError("layer 19 compile failed mid-transaction")

    with pytest.raises(RuntimeError, match="layer 19 compile failed"):
        loop.graduate_kv_to_esm(
            compile_fn=_partial_crashing_compile,
            eval_fn=lambda _b, _e: {"m0": 1.0, "m1": 1.0},
            now=2.0,
        )

    assert float((esm_bank.anchor(15).w_down - snap_w15).abs().max()) < 1e-6
    assert float((esm_bank.anchor(19).w_down - snap_w19).abs().max()) < 1e-6
    assert torch.equal(esm_bank.anchor(15).active_basis, snap_b15)
    assert torch.equal(esm_bank.anchor(19).active_basis, snap_b19)
    assert torch.equal(esm_bank.anchor(15).scope_prototypes, snap_p15)
    assert torch.equal(esm_bank.anchor(19).scope_prototypes, snap_p19)
    assert [e.entry_id for e in esm_bank.anchor(15).ledger if e.active] == active_l15_before
    assert [e.entry_id for e in esm_bank.anchor(19).ledger if e.active] == active_l19_before
    assert store.blobs["b_partial"].header.is_active(2.0) is True
    assert loop.history[-1]["kind"] == "esm_graduation_exception_rollback"
    assert loop.history[-1]["rolled_back_entries"] == [[15, "b_partial_L15_partial"]]

    # (b) Malformed `eval_fn` payloads (`None` and non-numeric score) roll back multi-layer writes cleanly
    compile_counter = {"n": 0}

    def _ok_multi_compile(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> list[tuple[int, ESMLedgerEntry]]:
        compile_counter["n"] += 1
        tag = compile_counter["n"]
        out: list[tuple[int, ESMLedgerEntry]] = []
        for lyr in (15, 19):
            h_trig = F.normalize(torch.randn(2, d_model), dim=-1) * 8.0
            y_tgt = F.normalize(torch.randn(2, d_model), dim=-1) * 0.10
            entry, _ = bank.compile_nullspace_ridge(lyr, h_trig, y_tgt, entry_id=f"{blob.blob_id}_L{lyr}_m{tag}")
            out.append((lyr, entry))
        return out

    with pytest.raises(AttributeError):
        loop.graduate_kv_to_esm(
            compile_fn=_ok_multi_compile,
            eval_fn=lambda _b, _e: None,  # type: ignore[arg-type,return-value]
            now=3.0,
        )

    assert float((esm_bank.anchor(15).w_down - snap_w15).abs().max()) < 1e-6
    assert float((esm_bank.anchor(19).w_down - snap_w19).abs().max()) < 1e-6
    assert [e.entry_id for e in esm_bank.anchor(15).ledger if e.active] == active_l15_before
    assert [e.entry_id for e in esm_bank.anchor(19).ledger if e.active] == active_l19_before
    assert store.blobs["b_partial"].header.is_active(3.0) is True

    with pytest.raises(ValueError):
        loop.graduate_kv_to_esm(
            compile_fn=_ok_multi_compile,
            eval_fn=lambda _b, _e: {"m0": "not_a_number", "m1": 1.0},  # type: ignore[arg-type,return-value]
            now=4.0,
        )

    assert float((esm_bank.anchor(15).w_down - snap_w15).abs().max()) < 1e-6
    assert float((esm_bank.anchor(19).w_down - snap_w19).abs().max()) < 1e-6
    assert torch.equal(esm_bank.anchor(15).active_basis, snap_b15)
    assert torch.equal(esm_bank.anchor(19).active_basis, snap_b19)
    assert torch.equal(esm_bank.anchor(15).scope_prototypes, snap_p15)
    assert torch.equal(esm_bank.anchor(19).scope_prototypes, snap_p19)
    assert [e.entry_id for e in esm_bank.anchor(15).ledger if e.active] == active_l15_before
    assert [e.entry_id for e in esm_bank.anchor(19).ledger if e.active] == active_l19_before
    assert store.blobs["b_partial"].header.is_active(4.0) is True


# ==============================================================================
# 4. Tier-3 `export_slow_inner_bundle` + `state_dict` / `load_state_dict` Round-Trip
# ==============================================================================


def test_tier3_export_slow_inner_bundle_and_state_dict_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(99)
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    esm_bank = _make_esm_bank(d_model=32, r_hidden=64, layers=(15,))
    engram_bank = AnchoredMoEEngramBank(
        EngramConfig(
            d_model=32,
            anchor_layers=(15,),
            tier1a_buckets=16,
            tier1b_buckets=16,
            tier1_dim=8,
            num_experts=2,
            top_k=1,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
        )
    )
    tracker = TaskRegretTracker()
    cfg = GuardOuterConfig(
        soft_hurt=SoftHurtGateConfig(lambda_hurt=2.0, max_hurt_frac=0.25, max_bench_drop=0.25),
        graduation_max_per_cycle=2,
        graduation_min_hits=1,
        graduation_min_stability=2.0,
        chronic_fail_streak=2,
    )
    loop = LSANLGuardOuterLoop(
        store,
        esm_bank=esm_bank,
        engram_bank=engram_bank,
        config=cfg,
        regret_tracker=tracker,
    )

    # Baseline: i0..i3 pass, i4 & i5 fail (seen once -> consec_fails=1)
    bench_map = {f"i{k}": ("math" if k < 3 else "code") for k in range(6)}
    loop.initialize_baseline({"i0": 1.0, "i1": 1.0, "i2": 1.0, "i3": 1.0, "i4": 0.0, "i5": 0.0}, bench_map=bench_map)

    basis = torch.eye(32, dtype=torch.float32)
    b1 = _make_blob("kv_rule_1", basis[0], cfg=kv_cfg, t_created=1.0, salience=0.9, tags=("math",))
    # Promote b1: i4 fixed (0 -> 1), i5 stays 0 (consec_fails -> 2 => chronic unsolved!)
    res1 = loop.propose_kv_rule(
        b1,
        eval_fn=lambda _b: {"i0": 1.0, "i1": 1.0, "i2": 1.0, "i3": 1.0, "i4": 1.0, "i5": 0.0},
        rule_meta={"topic": "modular_arith", "prompt": "NEVER_SERIALIZE_THIS_EVAL_PROMPT"},
        now=1.5,
    )
    assert res1.promoted is True

    # Reject b2 which hurts i0 -> tracked as newly_hurt
    b2 = _make_blob("kv_rule_bad", basis[1], cfg=kv_cfg, t_created=2.0, salience=0.9)
    res2 = loop.propose_kv_rule(
        b2,
        eval_fn=lambda _b: {"i0": 0.0, "i1": 1.0, "i2": 1.0, "i3": 1.0, "i4": 1.0, "i5": 0.0},
        now=2.0,
    )
    assert res2.promoted is False

    # Harden b1 and graduate it to ESM (single `(layer_idx, entry)` tuple return format!)
    store.record_hit("kv_rule_1", now=2.5)

    def _compile_single(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> tuple[int, ESMLedgerEntry]:
        h_trig = F.normalize(torch.randn(2, 32), dim=-1) * 8.0
        y_tgt = F.normalize(torch.randn(2, 32), dim=-1) * 0.10
        entry, _ = bank.compile_nullspace_ridge(15, h_trig, y_tgt, entry_id=f"esm_{blob.blob_id}")
        return (15, entry)

    grads = loop.graduate_kv_to_esm(
        compile_fn=_compile_single,
        eval_fn=lambda _b, _e: {"i0": 1.0, "i1": 1.0, "i2": 1.0, "i3": 1.0, "i4": 1.0, "i5": 0.0},
        now=3.0,
    )
    assert len(grads) == 1 and grads[0].promoted is True

    # Export slow-inner bundle and verify contamination firewall + contents
    bundle_dir = tmp_path / "slow_inner_bundle"
    bundle = loop.export_slow_inner_bundle(bundle_dir)
    state_path = Path(bundle["state_path"])
    queue_path = Path(bundle["queue_path"])
    assert state_path.exists() and queue_path.exists()

    state_raw = state_path.read_text(encoding="utf-8")
    queue_raw = queue_path.read_text(encoding="utf-8")
    assert "NEVER_SERIALIZE_THIS_EVAL_PROMPT" not in state_raw
    assert "NEVER_SERIALIZE_THIS_EVAL_PROMPT" not in queue_raw

    state_json = json.loads(state_raw)
    assert state_json["counts"]["promoted_kv"] == 1
    assert state_json["counts"]["rejected_kv"] == 1
    assert state_json["counts"]["promoted_esm"] == 1
    assert state_json["esm_bank_stats"]["shard_mib"] == pytest.approx(esm_bank.shard_mib())
    assert state_json["engram_bank_stats"]["anchor_layers"] == [15]
    assert state_json["kv_store_stats"]["tombstoned_blobs"] == 1
    assert state_json["baseline_summary"]["n_items"] == 6

    q_rows = [json.loads(line) for line in queue_raw.splitlines() if line.strip()]
    assert len(q_rows) == bundle["n_queue_records"]
    by_type = {(r["record_type"], r["item_id"]): r for r in q_rows}
    assert ("graduated_rule", "kv_rule_1") in by_type
    assert ("newly_hurt_item", "i0") in by_type
    assert ("chronic_unsolved_item", "i5") in by_type
    assert by_type[("newly_hurt_item", "i0")]["regret_bucket"] == REGRET_NEWLY_HURT
    assert by_type[("chronic_unsolved_item", "i5")]["regret_bucket"] == REGRET_UNSOLVED_CHRONIC
    assert by_type[("graduated_rule", "kv_rule_1")]["regret_bucket"] == REGRET_PINNED_PASS
    # Queue is strictly sorted by descending priority
    priorities = [r["priority"] for r in q_rows]
    assert priorities == sorted(priorities, reverse=True)

    # Full `state_dict` / `load_state_dict` JSON round-trip
    sd = loop.state_dict()
    sd_roundtrip = json.loads(json.dumps(sd))
    loop2 = LSANLGuardOuterLoop(SplitHorizonKVBlobStore(config=kv_cfg), esm_bank=esm_bank)
    loop2.load_state_dict(sd_roundtrip)
    assert loop2.state_dict() == sd
    assert loop2.baseline_items == loop.baseline_items
    assert loop2.pinned_passed == loop.pinned_passed
    assert loop2.bench_map == loop.bench_map
    assert loop2.graduated_rules == loop.graduated_rules
    assert loop2.regret_tracker.state_dict() == loop.regret_tracker.state_dict()


def test_config_validation_bootstrap_and_graduation_overrides() -> None:
    torch.manual_seed(123)
    with pytest.raises(ValueError, match="lambda_hurt"):
        SoftHurtGateConfig(lambda_hurt=-0.1)
    with pytest.raises(ValueError, match="max_hurt_frac"):
        SoftHurtGateConfig(max_hurt_frac=1.5)
    with pytest.raises(ValueError, match="graduation_max_per_cycle"):
        GuardOuterConfig(graduation_max_per_cycle=0)
    with pytest.raises(ValueError, match="unknown"):
        GuardOuterConfig.from_dict({"bad_key": 1})

    # `min_soft_hurt > 0` blocks zero-gain ties AND sub-threshold positive soft_hurt
    strict_cfg = SoftHurtGateConfig(lambda_hurt=2.0, min_soft_hurt=0.05)
    base = {f"k{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    assert evaluate_soft_hurt(base, base, cfg=strict_cfg).promoted is False
    assert evaluate_soft_hurt(base, {**base, "k10": 1.0}, cfg=strict_cfg).promoted is True  # +0.05 == min_soft_hurt

    # Bootstrap `propose_kv_rule` without prior `initialize_baseline`, then override looser graduation thresholds
    kv_cfg = _make_kv_cfg(graduation_hits=10, graduation_min_stability=100.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    esm_bank = _make_esm_bank(d_model=32, r_hidden=64, layers=(15,))
    outer_cfg = GuardOuterConfig(graduation_min_hits=1, graduation_min_stability=2.0)
    loop = LSANLGuardOuterLoop(store, esm_bank=esm_bank, config=outer_cfg)

    basis = torch.eye(32, dtype=torch.float32)
    b0 = _make_blob("boot_rule", basis[0], cfg=kv_cfg, t_created=0.0, salience=0.9)
    res_boot = loop.propose_kv_rule(b0, eval_fn=lambda _b: {"x0": 1.0, "x1": 0.0}, now=1.0)
    assert res_boot.promoted is True and res_boot.admitted is True
    assert loop.baseline_items == {"x0": 1.0, "x1": 0.0}
    assert loop.pinned_passed == {"x0"}

    # Single hit gives hit_count=1, stability=2.0 — below kv_cfg (10, 100.0), but matches outer_cfg override!
    store.record_hit("boot_rule", now=1.5)
    assert store.select_for_graduation() == []

    def _compile(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> tuple[int, ESMLedgerEntry]:
        h_t = F.normalize(torch.randn(2, 32), dim=-1) * 8.0
        y_t = F.normalize(torch.randn(2, 32), dim=-1) * 0.1
        entry, _ = bank.compile_nullspace_ridge(15, h_t, y_t, entry_id=f"esm_{blob.blob_id}")
        return (15, entry)

    grads = loop.graduate_kv_to_esm(
        compile_fn=_compile,
        eval_fn=lambda _b, _e: {"x0": 1.0, "x1": 1.0},
        now=2.0,
    )
    assert len(grads) == 1 and grads[0].promoted is True
    # Original `kv_store.config` graduation thresholds MUST be restored cleanly!
    assert store.config.graduation_hits == 10
    assert store.config.graduation_min_stability == 100.0
    # Graduated blob is excluded from retrieval and cleanly garbage-collected on forgetting cycle
    assert store.retrieve(basis[0], top_k=4, now=2.0) == []
    evicted = store.run_forgetting_cycle(now=2.0)
    assert evicted == ["boot_rule"]


# ==============================================================================
# 5. Tier-3 `graduate_to_engram`: Promotion, Exact `0.0` Rollback, Crash Safety
# ==============================================================================


def _make_engram_bank(
    d_model: int = 32,
    layers: tuple[int, ...] = (15, 19),
    num_experts: int = 4,
    top_k: int = 2,
) -> AnchoredMoEEngramBank:
    return AnchoredMoEEngramBank(
        EngramConfig(
            d_model=d_model,
            anchor_layers=layers,
            tier1a_buckets=16,
            tier1b_buckets=16,
            tier1_dim=8,
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            scope_threshold=0.5,
            seed=2026,
        )
    )


def _snapshot_module_tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _assert_state_dict_bit_identical(module: torch.nn.Module, snap: dict[str, torch.Tensor]) -> None:
    cur = module.state_dict()
    assert set(cur.keys()) == set(snap.keys())
    for k, expected in snap.items():
        actual = cur[k].detach().cpu()
        assert actual.shape == expected.shape, f"shape mismatch for {k}: {actual.shape} != {expected.shape}"
        assert torch.equal(actual, expected), f"tensor drift for {k}"


def test_tier3_graduate_to_engram_promote_supersede_bundle_and_state_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(404)
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    engram_bank = _make_engram_bank(d_model=32, layers=(15, 19), num_experts=4, top_k=2)

    # Bankless controller must raise ValueError
    with pytest.raises(ValueError, match="engram_bank"):
        LSANLGuardOuterLoop(store).graduate_to_engram(
            compile_fn=lambda _b, _e: None,
            eval_fn=lambda _b, _e: {"m0": 1.0},
        )

    loop = LSANLGuardOuterLoop(
        store,
        engram_bank=engram_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=2, graduation_min_hits=1, graduation_min_stability=2.0),
    )
    base_scores = {f"m{i}": (1.0 if i < 6 else 0.0) for i in range(10)}
    bench_map = {f"m{i}": ("math" if i < 5 else "code") for i in range(10)}
    loop.initialize_baseline(base_scores, bench_map=bench_map)

    basis = torch.eye(32, dtype=torch.float32)
    b1 = _make_blob("engram_rule_1", basis[0], cfg=kv_cfg, t_created=1.0, salience=0.92, tags=("algebra",))
    b2 = _make_blob("engram_rule_2", basis[1], cfg=kv_cfg, t_created=1.5, salience=0.88, tags=("code",))
    res1 = loop.propose_kv_rule(
        b1,
        eval_fn=lambda _b: {**base_scores, "m6": 1.0},
        rule_meta={"topic": "mod_arith", "prompt": "SECRET_HELD_OUT_PROMPT_DO_NOT_LEAK"},
        now=1.0,
    )
    assert res1.promoted is True
    assert store.admit(b2) is True
    store.record_hit("engram_rule_1", now=2.0)
    store.record_hit("engram_rule_2", now=2.0)

    def _compile_explicit(blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.tier1.tier1a_embed.weight[0].add_(0.25)
            bank.anchor(15).routed_down_proj[1].add_(0.15)
            bank.anchor(19).routed_down_proj[3].add_(-0.12)
            bank.anchor(15).gamma.fill_(0.05)
            bank.anchor(19).gamma.fill_(0.04)
            bank.register_scope_prototypes(15, F.normalize(torch.randn(1, 32), dim=-1))
            bank.register_scope_prototypes(19, F.normalize(torch.randn(1, 32), dim=-1))
        return {"anchor_layers": (15, 19), "expert_ids": (1, 3), "blob": blob.blob_id}

    # Graduate only `engram_rule_1` via explicit `candidate_blobs`
    grads = loop.graduate_to_engram(
        compile_fn=_compile_explicit,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "m7": 1.0},
        candidate_blobs=[b1],
        now=3.0,
    )
    assert len(grads) == 1
    g1 = grads[0]
    assert isinstance(g1, GuardEngramGraduationResult)
    assert g1.blob_id == "engram_rule_1"
    assert g1.promoted is True
    assert g1.rolled_back is False
    assert g1.superseded_in_kv is True
    assert g1.max_rollback_diff == 0.0
    assert g1.anchor_layers == (15, 19)
    assert g1.expert_ids == (1, 3)
    assert g1.rejection_reasons == ()
    assert g1.to_dict()["kind"] == "engram_graduation"

    # KV blob tombstoned with "engram:..." supersession tag; Engram weights & scope_prototypes retained
    assert store.blobs["engram_rule_1"].header.is_active(3.0) is False
    assert store.graph.supersession_edges["engram_rule_1"].startswith("engram:")
    assert engram_bank.anchor(15).scope_prototypes.shape == (1, 32)
    assert engram_bank.anchor(19).scope_prototypes.shape == (1, 32)
    assert loop.baseline_items["m7"] == 1.0
    assert len(loop.graduated_engram_rules) == 1

    # Auto-selection + compile_fn returning None infers mutated layers & experts cleanly
    def _compile_inferred(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> None:
        with torch.no_grad():
            bank.anchor(19).routed_up_proj[2].add_(0.20)
            bank.register_scope_prototypes(19, F.normalize(torch.randn(1, 32), dim=-1))

    grads2 = loop.graduate_to_engram(
        compile_fn=_compile_inferred,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "m8": 1.0},
        now=4.0,
    )
    assert len(grads2) == 1
    assert grads2[0].blob_id == "engram_rule_2"
    assert grads2[0].promoted is True
    assert grads2[0].anchor_layers == (19,)
    assert grads2[0].expert_ids == (2,)
    assert engram_bank.anchor(19).scope_prototypes.shape == (2, 32)

    # Export slow-inner bundle: engram_stats populated + strict contamination firewall
    bundle = loop.export_slow_inner_bundle(tmp_path / "engram_bundle")
    state_raw = Path(bundle["state_path"]).read_text(encoding="utf-8")
    queue_raw = Path(bundle["queue_path"]).read_text(encoding="utf-8")
    assert "SECRET_HELD_OUT_PROMPT_DO_NOT_LEAK" not in state_raw
    assert "SECRET_HELD_OUT_PROMPT_DO_NOT_LEAK" not in queue_raw

    state_json = json.loads(state_raw)
    assert state_json["counts"]["promoted_engram"] == 2
    assert state_json["counts"]["rejected_engram"] == 0
    assert state_json["counts"]["rollback_engram"] == 0
    assert state_json["counts"]["graduated_engram_rules"] == 2
    assert state_json["engram_stats"]["attached"] is True
    assert state_json["engram_stats"]["promoted_engram"] == 2
    assert state_json["engram_stats"]["anchor_layers"] == [15, 19]
    assert state_json["engram_stats"]["scope_prototype_counts"] == {"L15": 1, "L19": 2}
    assert len(state_json["graduated_engram_rules"]) == 2

    q_rows = [json.loads(line) for line in queue_raw.splitlines() if line.strip()]
    engram_q = [r for r in q_rows if r["record_type"] == "graduated_engram_rule"]
    assert {r["blob_id"] for r in engram_q} == {"engram_rule_1", "engram_rule_2"}

    # Full `state_dict` / `load_state_dict` JSON round-trip preserves engram counters & rules
    sd = loop.state_dict()
    sd_rt = json.loads(json.dumps(sd))
    loop2 = LSANLGuardOuterLoop(SplitHorizonKVBlobStore(config=kv_cfg), engram_bank=engram_bank)
    loop2.load_state_dict(sd_rt)
    assert loop2.state_dict() == sd
    assert loop2.graduated_engram_rules == loop.graduated_engram_rules
    assert loop2._promoted_engram_count == 2


def test_tier3_graduate_to_engram_soft_hurt_rejection_exact_zero_rollback_and_slot_api() -> None:
    torch.manual_seed(505)
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    engram_bank = _make_engram_bank(d_model=32, layers=(15, 19), num_experts=4, top_k=2)

    # Pre-seed layer 15 with 2 scope prototypes ([2, 32]) while layer 19 stays empty ([0, 32])
    engram_bank.register_scope_prototypes(15, F.normalize(torch.randn(2, 32), dim=-1))
    # Prime rolling conv state on layer 15 to verify non-persistent conv cache preservation
    h_probe = torch.randn(1, 4, 32)
    ids_probe = torch.randint(0, 100, (1, 4))
    engram_bank(15, h_probe, input_ids=ids_probe, use_conv_cache=True)
    conv_buf_before = engram_bank.anchor(15).conv_state
    assert conv_buf_before is not None
    conv_buf_snap = conv_buf_before.detach().clone()

    loop = LSANLGuardOuterLoop(
        store,
        engram_bank=engram_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=1, graduation_min_hits=1, graduation_min_stability=2.0),
    )
    base_scores = {f"m{i}": (1.0 if i < 10 else 0.0) for i in range(20)}
    loop.initialize_baseline(base_scores, bench_map={f"m{i}": "aime" for i in range(20)})

    basis = torch.eye(32, dtype=torch.float32)
    b_rej = _make_blob("engram_rej", basis[0], cfg=kv_cfg, t_created=1.0, salience=0.90)
    assert store.admit(b_rej) is True
    store.record_hit("engram_rej", now=2.0)

    sd_before = _snapshot_module_tensors(engram_bank)
    p15_before = engram_bank.anchor(15).scope_prototypes.detach().clone()
    p19_before = engram_bank.anchor(19).scope_prototypes.detach().clone()
    assert p15_before.shape == (2, 32) and p19_before.shape == (0, 32)

    def _compile_mutating(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.tier1.tier1a_embed.weight.add_(0.75)
            bank.tier1.tier1b_embed.weight.mul_(1.5)
            bank.anchor(15).routed_gate_proj[0].add_(1.25)
            bank.anchor(15).routed_down_proj[0].sub_(0.85)
            bank.anchor(15).gamma.fill_(0.22)
            bank.anchor(19).routed_up_proj[2].add_(0.60)
            bank.anchor(19).gamma.fill_(0.18)
            # Resize scope_prototypes on BOTH layers (non-empty->expanded & empty->non-empty)
            bank.register_scope_prototypes(15, F.normalize(torch.randn(2, 32), dim=-1))
            bank.register_scope_prototypes(19, F.normalize(torch.randn(3, 32), dim=-1))
            assert bank.anchor(15).scope_prototypes.shape == (4, 32)
            assert bank.anchor(19).scope_prototypes.shape == (3, 32)
        return {"anchor_layers": (15, 19), "expert_ids": (0, 2)}

    # Reject under Soft-HURT: 2 pinned items hurt, 1 fixed -> soft_hurt < 0
    res_list = loop.graduate_to_engram(
        compile_fn=_compile_mutating,
        eval_fn=lambda _b, _e: {**base_scores, "m0": 0.0, "m1": 0.0, "m10": 1.0},
        now=3.0,
    )
    assert len(res_list) == 1
    res = res_list[0]
    assert res.promoted is False
    assert res.rolled_back is True
    assert res.superseded_in_kv is False
    assert res.max_rollback_diff == 0.0
    assert res.anchor_layers == (15, 19)
    assert res.expert_ids == (0, 2)
    assert res.outcome.newly_hurt_ids == ("m0", "m1")

    # Bit-exact 0.0 restoration of ALL parameters, buffers, variable-shape scope_prototypes, and conv state!
    _assert_state_dict_bit_identical(engram_bank, sd_before)
    assert torch.equal(engram_bank.anchor(15).scope_prototypes, p15_before)
    assert torch.equal(engram_bank.anchor(19).scope_prototypes, p19_before)
    conv_buf_after = engram_bank.anchor(15).conv_state
    assert conv_buf_after is not None and torch.equal(conv_buf_after, conv_buf_snap)
    assert store.blobs["engram_rej"].header.is_active(3.0) is True
    assert loop.baseline_items["m0"] == 1.0 and loop.baseline_items["m1"] == 1.0
    assert loop.regret_tracker.states["m0"].last_pass_rate == 0.0
    assert loop._rejected_engram_count == 1
    assert loop._rollback_engram_count == 1

    # Verify delegation to `snapshot_slots` / `restore_slots` on a duck-typed slot-only bank (no state_dict!)
    class _SlotOnlyEngramBank:
        def __init__(self) -> None:
            self.anchor_layers = (15, 19)
            self.weights = {15: torch.ones(2, 4), 19: torch.full((2, 4), 2.0)}
            self.scope_prototypes = {15: torch.empty((0, 4))}
            self.snapshot_calls = 0
            self.restore_calls = 0

        def snapshot_slots(self) -> dict[str, Any]:
            self.snapshot_calls += 1
            return {
                "weights": {k: v.detach().cpu().clone() for k, v in self.weights.items()},
                "scope": {k: v.detach().cpu().clone() for k, v in self.scope_prototypes.items()},
            }

        def restore_slots(self, snap: dict[str, Any]) -> None:
            self.restore_calls += 1
            self.weights = {k: v.detach().cpu().clone() for k, v in snap["weights"].items()}
            self.scope_prototypes = {k: v.detach().cpu().clone() for k, v in snap["scope"].items()}

    slot_bank = _SlotOnlyEngramBank()
    slot_loop = LSANLGuardOuterLoop(
        store,
        engram_bank=slot_bank,
        config=GuardOuterConfig(graduation_min_hits=1, graduation_min_stability=2.0),
    )
    slot_loop.initialize_baseline(base_scores)

    def _mutate_slot_bank(_b: KVMemBlob, bank: _SlotOnlyEngramBank) -> dict[str, Any]:
        bank.weights[15].add_(9.0)
        bank.scope_prototypes[15] = torch.ones((2, 4))
        return {"anchor_layers": (15,), "expert_ids": (0,)}

    slot_res = slot_loop.graduate_to_engram(
        compile_fn=_mutate_slot_bank,
        eval_fn=lambda _b, _e: {**base_scores, "m0": 0.0},
        candidate_blobs=[b_rej],
        now=4.0,
    )
    assert slot_bank.snapshot_calls >= 1 and slot_bank.restore_calls == 1
    assert slot_res[0].promoted is False
    assert slot_res[0].rolled_back is True
    assert slot_res[0].max_rollback_diff == 0.0
    assert torch.equal(slot_bank.weights[15], torch.ones(2, 4))
    assert slot_bank.scope_prototypes[15].shape == (0, 4)


def test_tier3_graduate_to_engram_partial_compile_and_malformed_eval_crash_zero_rollback() -> None:
    torch.manual_seed(606)
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    engram_bank = _make_engram_bank(d_model=32, layers=(15, 19), num_experts=4, top_k=2)

    # Pre-seed layer 15 with non-empty prototype & non-zero gamma in eval() mode so forward output is deterministic
    engram_bank.eval()
    with torch.no_grad():
        engram_bank.anchor(15).gamma.fill_(0.05)
        engram_bank.anchor(19).gamma.fill_(0.05)
    proto15 = F.normalize(torch.randn(1, 32), dim=-1)
    engram_bank.register_scope_prototypes(15, proto15)

    # Align h_test with proto15 so both layer 15 (in-scope) and layer 19 (unrestricted) produce non-zero outputs
    h_test = proto15.unsqueeze(0).expand(1, 5, 32).contiguous() + 0.05 * torch.randn(1, 5, 32)
    ids_test = torch.randint(0, 100, (1, 5))
    with torch.no_grad():
        out15_before = engram_bank(15, h_test, input_ids=ids_test).detach().clone()
        out19_before = engram_bank(19, h_test, input_ids=ids_test).detach().clone()
    assert float(out15_before.abs().max()) > 0.0
    assert float(out19_before.abs().max()) > 0.0

    loop = LSANLGuardOuterLoop(
        store,
        engram_bank=engram_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=1, graduation_min_hits=1, graduation_min_stability=2.0),
    )
    loop.initialize_baseline({"m0": 1.0, "m1": 0.0}, bench_map={"m0": "aime", "m1": "aime"})

    basis = torch.eye(32, dtype=torch.float32)
    b_crash = _make_blob("engram_crash", basis[0], cfg=kv_cfg, t_created=0.0, salience=0.90)
    assert store.admit(b_crash) is True
    store.record_hit("engram_crash", now=1.0)

    sd_before = _snapshot_module_tensors(engram_bank)
    p15_before = engram_bank.anchor(15).scope_prototypes.detach().clone()
    p19_before = engram_bank.anchor(19).scope_prototypes.detach().clone()

    # (a) Partial multi-anchor `compile_fn` crash: mutates tier1 + L15 + L15 scope_prototypes, then crashes on L19!
    def _partial_crash(_b: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.tier1.tier1a_embed.weight[0].add_(5.0)
            bank.anchor(15).routed_down_proj[0].add_(2.5)
            bank.anchor(15).gamma.fill_(0.99)
            bank.register_scope_prototypes(15, F.normalize(torch.randn(2, 32), dim=-1))
            bank.register_scope_prototypes(19, F.normalize(torch.randn(1, 32), dim=-1))
        raise RuntimeError("anchor L19 compile crashed mid-transaction")

    with pytest.raises(RuntimeError, match="anchor L19 compile crashed"):
        loop.graduate_to_engram(
            compile_fn=_partial_crash,
            eval_fn=lambda _b, _e: {"m0": 1.0, "m1": 1.0},
            now=2.0,
        )

    _assert_state_dict_bit_identical(engram_bank, sd_before)
    assert torch.equal(engram_bank.anchor(15).scope_prototypes, p15_before)
    assert torch.equal(engram_bank.anchor(19).scope_prototypes, p19_before)
    assert store.blobs["engram_crash"].header.is_active(2.0) is True
    assert loop.history[-1]["kind"] == "engram_graduation_exception_rollback"
    assert loop.history[-1]["max_rollback_diff"] == 0.0
    assert loop.history[-1]["error_type"] == "RuntimeError"
    assert loop._rejected_engram_count == 1 and loop._rollback_engram_count == 1

    # (b) Malformed `eval_fn` returning `None` (AttributeError) -> exact 0.0 rollback
    def _ok_multi_compile(_b: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.anchor(15).routed_down_proj[1].add_(1.0)
            bank.anchor(19).routed_down_proj[2].sub_(1.0)
            bank.register_scope_prototypes(19, F.normalize(torch.randn(2, 32), dim=-1))
        return {"anchor_layers": (15, 19), "expert_ids": (1, 2)}

    with pytest.raises(AttributeError):
        loop.graduate_to_engram(
            compile_fn=_ok_multi_compile,
            eval_fn=lambda _b, _e: None,  # type: ignore[arg-type,return-value]
            now=3.0,
        )
    _assert_state_dict_bit_identical(engram_bank, sd_before)
    assert store.blobs["engram_crash"].header.is_active(3.0) is True
    assert loop.history[-1]["kind"] == "engram_graduation_exception_rollback"
    assert loop.history[-1]["max_rollback_diff"] == 0.0
    assert loop.history[-1]["error_type"] == "AttributeError"

    # (c) Malformed `eval_fn` returning non-numeric score (ValueError) -> exact 0.0 rollback
    with pytest.raises(ValueError):
        loop.graduate_to_engram(
            compile_fn=_ok_multi_compile,
            eval_fn=lambda _b, _e: {"m0": "bad_float", "m1": 1.0},  # type: ignore[arg-type,return-value]
            now=4.0,
        )
    _assert_state_dict_bit_identical(engram_bank, sd_before)
    assert torch.equal(engram_bank.anchor(15).scope_prototypes, p15_before)
    assert torch.equal(engram_bank.anchor(19).scope_prototypes, p19_before)
    assert store.blobs["engram_crash"].header.is_active(4.0) is True
    assert loop._rejected_engram_count == 3 and loop._rollback_engram_count == 3

    # Exact bit-identical forward pass outputs after all 3 crashed transactions
    with torch.no_grad():
        assert torch.equal(engram_bank(15, h_test, input_ids=ids_test), out15_before)
        assert torch.equal(engram_bank(19, h_test, input_ids=ids_test), out19_before)


def test_tier3_graduate_to_engram_slot_subclass_nan_corruption_and_conv_leak_rollback() -> None:
    """Regression test for real `AnchoredMoEEngramBank` subclass with `snapshot_slots`/`restore_slots`:
    1. Non-slot `NaN` corruption (e.g. `gamma = NaN`) is NEVER swallowed by `max(0.0, nan)` and rolls back to `0.0`.
    2. Initially-empty `_conv_states` populated during a rejected/crashed transaction are wiped clean on rollback.
    """
    torch.manual_seed(616)

    # Direct unit verification of `_max_tensor_tree_diff` NaN handling
    t_fin = torch.zeros(3)
    t_nan = torch.tensor([0.0, float("nan"), 0.0])
    assert _max_tensor_tree_diff({"a": t_fin, "b": t_fin}, {"a": t_fin, "b": t_nan}) == float("inf")
    assert _max_tensor_tree_diff({"s": 0.0}, {"s": float("nan")}) == float("inf")
    assert _max_tensor_tree_diff({"a": torch.tensor([float("inf")])}, {"a": torch.tensor([float("inf")])}) == 0.0

    class _SlotAwareEngramBank(AnchoredMoEEngramBank):
        """Real `AnchoredMoEEngramBank` subclass snapshotting Tier-1, routed experts, and `scope_prototypes` only."""

        def __init__(self, config: EngramConfig) -> None:
            super().__init__(config)
            self.snapshot_calls = 0
            self.restore_calls = 0

        def snapshot_slots(self) -> dict[str, Any]:
            self.snapshot_calls += 1
            return {
                "tier1a": self.tier1.tier1a_embed.weight.detach().cpu().clone(),
                "tier1b": self.tier1.tier1b_embed.weight.detach().cpu().clone(),
                "anchors": {
                    lyr: {
                        "gate": self.anchor(lyr).routed_gate_proj.detach().cpu().clone(),
                        "up": self.anchor(lyr).routed_up_proj.detach().cpu().clone(),
                        "down": self.anchor(lyr).routed_down_proj.detach().cpu().clone(),
                        "scope": self.anchor(lyr).scope_prototypes.detach().cpu().clone(),
                    }
                    for lyr in self.anchor_layers
                },
            }

        @torch.no_grad()
        def restore_slots(self, snapshot: dict[str, Any]) -> None:
            self.restore_calls += 1
            self.tier1.tier1a_embed.weight.copy_(snapshot["tier1a"].to(self.tier1.tier1a_embed.weight.device))
            self.tier1.tier1b_embed.weight.copy_(snapshot["tier1b"].to(self.tier1.tier1b_embed.weight.device))
            for lyr, sl in snapshot["anchors"].items():
                anc = self.anchor(lyr)
                anc.routed_gate_proj.copy_(sl["gate"].to(anc.routed_gate_proj.device))
                anc.routed_up_proj.copy_(sl["up"].to(anc.routed_up_proj.device))
                anc.routed_down_proj.copy_(sl["down"].to(anc.routed_down_proj.device))
                anc.register_buffer("scope_prototypes", sl["scope"].to(anc.scope_prototypes.device).clone())

    engram_bank = _SlotAwareEngramBank(
        EngramConfig(
            d_model=32,
            anchor_layers=(15, 19),
            tier1a_buckets=16,
            tier1b_buckets=16,
            tier1_dim=8,
            num_experts=4,
            top_k=2,
            moe_intermediate_size=16,
            shared_intermediate_size=16,
            scope_threshold=0.5,
            seed=2026,
        )
    )
    engram_bank.eval()
    assert engram_bank.anchor(15)._conv_states == {}
    assert engram_bank.anchor(19)._conv_states == {}

    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    loop = LSANLGuardOuterLoop(
        store,
        engram_bank=engram_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=1, graduation_min_hits=1, graduation_min_stability=2.0),
    )
    base_scores = {"m0": 1.0, "m1": 1.0, "m2": 0.0, "m3": 0.0}
    loop.initialize_baseline(base_scores, bench_map={k: "aime" for k in base_scores})

    basis = torch.eye(32, dtype=torch.float32)
    blob = _make_blob("slot_reg_blob", basis[0], cfg=kv_cfg, t_created=0.0, salience=0.90)
    assert store.admit(blob) is True
    store.record_hit("slot_reg_blob", now=1.0)

    sd_before = _snapshot_module_tensors(engram_bank)
    h_probe = torch.randn(1, 4, 32)
    ids_probe = torch.randint(0, 100, (1, 4))

    # Case 1: `compile_fn` corrupts non-slot `gamma` to `NaN` + mutates slots & scope_prototypes -> Soft-HURT reject
    def _compile_nan_corrupt(_b: KVMemBlob, bank: _SlotAwareEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.anchor(15).routed_down_proj[0].add_(0.5)
            bank.register_scope_prototypes(15, F.normalize(torch.randn(2, 32), dim=-1))
            bank.anchor(15).gamma.fill_(float("nan"))
        return {"anchor_layers": (15,), "expert_ids": (0,)}

    res_nan = loop.graduate_to_engram(
        compile_fn=_compile_nan_corrupt,
        eval_fn=lambda _b, _e: {**base_scores, "m0": 0.0},
        now=2.0,
    )
    assert len(res_nan) == 1
    assert res_nan[0].promoted is False
    assert res_nan[0].rolled_back is True
    assert res_nan[0].max_rollback_diff == 0.0
    assert engram_bank.restore_calls == 1
    assert not bool(torch.isnan(engram_bank.anchor(15).gamma).any().item())
    _assert_state_dict_bit_identical(engram_bank, sd_before)

    # Case 2: Slot-only mutation (so `restore_slots` succeeds without `load_state_dict`) + `use_conv_cache=True`
    # populates previously-empty `_conv_states` on BOTH anchors -> rollback MUST wipe `_conv_states` back to `{}`!
    def _compile_slot_only_with_conv(_b: KVMemBlob, bank: _SlotAwareEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.anchor(15).routed_down_proj[1].add_(0.3)
            bank.anchor(19).routed_up_proj[2].sub_(0.2)
            bank(15, h_probe, input_ids=ids_probe, use_conv_cache=True)
            bank(19, h_probe, input_ids=ids_probe, use_conv_cache=True)
            assert len(bank.anchor(15)._conv_states) == 1
            assert len(bank.anchor(19)._conv_states) == 1
        return {"anchor_layers": (15, 19), "expert_ids": (1, 2)}

    res_conv = loop.graduate_to_engram(
        compile_fn=_compile_slot_only_with_conv,
        eval_fn=lambda _b, _e: {**base_scores, "m1": 0.0},
        now=3.0,
    )
    assert len(res_conv) == 1
    assert res_conv[0].promoted is False
    assert res_conv[0].rolled_back is True
    assert res_conv[0].max_rollback_diff == 0.0
    assert engram_bank.restore_calls == 2
    assert engram_bank.anchor(15)._conv_states == {}
    assert engram_bank.anchor(19)._conv_states == {}
    _assert_state_dict_bit_identical(engram_bank, sd_before)

    # Case 3: Crash during `eval_fn` after both `NaN` non-slot corruption and conv cache population -> clean rollback
    with pytest.raises(RuntimeError, match="eval boom"):
        loop.graduate_to_engram(
            compile_fn=_compile_nan_corrupt,
            eval_fn=lambda _b, bank: (
                bank(19, h_probe, input_ids=ids_probe, use_conv_cache=True),
                (_ for _ in ()).throw(RuntimeError("eval boom")),
            ),
            now=4.0,
        )
    assert engram_bank.restore_calls == 3
    assert not bool(torch.isnan(engram_bank.anchor(15).gamma).any().item())
    assert engram_bank.anchor(15)._conv_states == {}
    assert engram_bank.anchor(19)._conv_states == {}
    _assert_state_dict_bit_identical(engram_bank, sd_before)


# ==============================================================================
# 6. `FailureLedgerRuleProposer` & Full End-to-End `GUARD G4` Outer-Loop Pipeline
# ==============================================================================


def test_failure_ledger_rule_proposer_dominance_firewall_cap_and_dedup(tmp_path: Path) -> None:
    ledger_path = tmp_path / "sirsi_failures.jsonl"
    ledger = FailureLedger(str(ledger_path))

    # 1x NEWLY_HURT (single failure must STILL strictly dominate high-volume lower tiers!)
    ledger.record(
        step=10,
        task_id="math_hurt_0",
        tags=["ALL_FAIL"],
        reward=0.0,
        loop_onset_char=None,
        prompt="TRAIN_RAW_PROMPT_MUST_NOT_LEAK",
        bad_completion="BAD_RAW_COMPLETION_MUST_NOT_LEAK",
        domain="math",
        regret_kind=REGRET_NEWLY_HURT,
        prev_pass_rate=1.0,
        regret_weight=3.0,
        regressed_checks=["check_mod_invariant"],
    )
    # 6x LOOP_DEGENERATION on code
    for i in range(6):
        ledger.record(
            step=11 + i,
            task_id=f"code_loop_{i}",
            tags=[TAG_LOOP_DEGENERATION],
            reward=0.0,
            loop_onset_char=180 + i,
            prompt="RAW_CODE_PROMPT",
            bad_completion="repeat repeat repeat",
            domain="code",
            regret_kind=REGRET_UNSOLVED_NOVEL,
            regret_weight=1.0,
        )
    # 8x UNSOLVED_CHRONIC on logic
    for i in range(8):
        ledger.record(
            step=20 + i,
            task_id=f"logic_chr_{i}",
            tags=["ALL_FAIL"],
            reward=0.0,
            loop_onset_char=None,
            prompt="RAW_LOGIC_PROMPT",
            bad_completion="wrong",
            domain="logic",
            regret_kind=REGRET_UNSOLVED_CHRONIC,
            regret_weight=0.5,
        )
    # 12x UNSOLVED_NOVEL on chemistry
    for i in range(12):
        ledger.record(
            step=30 + i,
            task_id=f"chem_nov_{i}",
            tags=["ALL_FAIL"],
            reward=0.0,
            loop_onset_char=None,
            prompt="RAW_CHEM_PROMPT",
            bad_completion="wrong",
            domain="chemistry",
            regret_kind=REGRET_UNSOLVED_NOVEL,
            regret_weight=1.0,
        )
    # 3x FORBIDDEN held-out gate benchmark entries (highest severity, MUST be 100% excluded!)
    for i in range(3):
        ledger.record(
            step=40 + i,
            task_id=f"heldout_aime_{i}",
            tags=[TAG_LOOP_DEGENERATION],
            reward=0.0,
            loop_onset_char=64,
            prompt="SECRET_HELDOUT_GATE_PROMPT",
            bad_completion="SECRET_HELDOUT_COMPLETION",
            domain="secret_gate_bench",
            regret_kind=REGRET_NEWLY_HURT,
            prev_pass_rate=1.0,
            regret_weight=4.0,
        )

    forbidden = {"heldout_aime_0", "heldout_aime_1", "heldout_aime_2"}
    proposer = FailureLedgerRuleProposer(max_rule_chars=140, max_proposals=8)

    # Identical output whether reading from JSONL path, FailureLedger instance, or list[dict]
    props_from_path = proposer.propose(ledger_path, forbidden_item_ids=forbidden)
    props_from_ledger = proposer.propose(ledger, forbidden_item_ids=forbidden)
    props_from_rows = proposer.propose(ledger.read_recent(limit=100), forbidden_item_ids=forbidden)
    assert props_from_path == props_from_ledger == props_from_rows
    assert len(props_from_path) == 4
    assert all(isinstance(p, ReflectiveRuleProposal) for p in props_from_path)

    # Strict GUARD Proposition 1 dominance: NEWLY_HURT > LOOP_DEGENERATION > UNSOLVED_CHRONIC > UNSOLVED_NOVEL
    assert [p.pathology_tag for p in props_from_path] == [
        REGRET_NEWLY_HURT,
        TAG_LOOP_DEGENERATION,
        REGRET_UNSOLVED_CHRONIC,
        REGRET_UNSOLVED_NOVEL,
    ]
    scores = [p.priority_score for p in props_from_path]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] > scores[2] > scores[3]

    # Strict contamination firewall & anti-bloat `[iff <trigger>] ...` char cap
    serialized_all = json.dumps([p.to_dict() for p in props_from_path])
    for secret in (
        "heldout_aime_0",
        "heldout_aime_1",
        "heldout_aime_2",
        "secret_gate_bench",
        "SECRET_HELDOUT_GATE_PROMPT",
        "TRAIN_RAW_PROMPT_MUST_NOT_LEAK",
        "BAD_RAW_COMPLETION_MUST_NOT_LEAK",
    ):
        assert secret not in serialized_all

    for p in props_from_path:
        assert p.rule_text.startswith("[iff ")
        assert "] " in p.rule_text
        assert len(p.rule_text) <= 140
        assert 0.0 < p.estimated_salience <= 1.0
        assert not (set(p.source_task_ids) & forbidden)

    # Deduplication against admitted signatures & rule_ids
    proposer.mark_admitted(props_from_path[0])
    remaining = proposer.propose(
        ledger_path,
        forbidden_item_ids=forbidden,
        admitted_signatures={props_from_path[1].signature},
    )
    assert [p.pathology_tag for p in remaining] == [REGRET_UNSOLVED_CHRONIC, REGRET_UNSOLVED_NOVEL]

    # TaskRegretTracker enrichment upgrades an untagged regressed task to NEWLY_HURT
    tracker = TaskRegretTracker()
    tracker.classify_and_update("geo_regressed", 1.0)
    tracker.classify_and_update("geo_regressed", 0.0)
    enriched = FailureLedgerRuleProposer(max_rule_chars=320).propose(
        [
            {"task_id": "geo_regressed", "tags": ["ALL_FAIL"], "reward": 0.0, "domain": "geometry"},
            {"task_id": "alg_novel", "tags": ["ALL_FAIL"], "reward": 0.0, "domain": "algebra"},
        ],
        regret_tracker=tracker,
    )
    assert len(enriched) == 2
    assert enriched[0].pathology_tag == REGRET_NEWLY_HURT
    assert enriched[0].source_task_ids == ("geo_regressed",)
    assert enriched[1].pathology_tag == REGRET_UNSOLVED_NOVEL
    assert enriched[0].priority_score > enriched[1].priority_score

    # Tag-free `REGRET_PINNED_PASS` passing row (`reward > 0`) is cleanly skipped (zero spurious proposals)
    non_fail = FailureLedgerRuleProposer(max_rule_chars=320).propose(
        [
            {
                "task_id": "already_good_0",
                "tags": [],
                "reward": 1.0,
                "domain": "math",
                "regret_kind": REGRET_PINNED_PASS,
            }
        ]
    )
    assert non_fail == []


def test_end_to_end_failure_ledger_to_kv_esm_and_moe_engram_pipeline(tmp_path: Path) -> None:
    torch.manual_seed(707)
    d_model = 32
    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    esm_bank = _make_esm_bank(d_model=d_model, r_hidden=64, layers=(15, 19))
    engram_bank = _make_engram_bank(d_model=d_model, layers=(15, 19), num_experts=4, top_k=2)

    h_general = torch.zeros(10, d_model, dtype=torch.float32)
    h_general[:, :16] = torch.randn(10, 16)
    for lyr in (15, 19):
        esm_bank.register_general_subspace(lyr, h_general, energy_threshold=0.995)

    loop = LSANLGuardOuterLoop(
        store,
        esm_bank=esm_bank,
        engram_bank=engram_bank,
        config=GuardOuterConfig(
            soft_hurt=SoftHurtGateConfig(lambda_hurt=2.0, max_hurt_frac=0.10, max_bench_drop=0.10),
            graduation_max_per_cycle=4,
            graduation_min_hits=1,
            graduation_min_stability=2.0,
        ),
    )

    # Held-out gate benchmark items (strictly forbidden for FailureLedger rule synthesis!)
    gate_scores = {f"gate_{i}": (1.0 if i < 6 else 0.0) for i in range(10)}
    gate_bench = {f"gate_{i}": ("math" if i < 5 else "code") for i in range(10)}
    loop.initialize_baseline(gate_scores, bench_map=gate_bench)
    forbidden_gate_ids = set(gate_scores.keys())

    # 1. Record failures into real FailureLedger JSONL (2 train domains + 1 leaked held-out ID to filter out)
    ledger_path = tmp_path / "train_failures.jsonl"
    ledger = FailureLedger(str(ledger_path))
    ledger.record(
        step=1,
        task_id="train_math_1",
        tags=["ALL_FAIL"],
        reward=0.0,
        loop_onset_char=None,
        prompt="TRAIN_MATH_PROMPT",
        bad_completion="wrong",
        domain="math",
        regret_kind=REGRET_NEWLY_HURT,
        prev_pass_rate=1.0,
        regret_weight=3.0,
    )
    ledger.record(
        step=2,
        task_id="train_code_1",
        tags=[TAG_LOOP_DEGENERATION],
        reward=0.0,
        loop_onset_char=120,
        prompt="TRAIN_CODE_PROMPT",
        bad_completion="loop loop loop",
        domain="code",
        regret_kind=REGRET_UNSOLVED_NOVEL,
        regret_weight=1.0,
    )
    ledger.record(
        step=3,
        task_id="gate_0",
        tags=[TAG_LOOP_DEGENERATION],
        reward=0.0,
        loop_onset_char=32,
        prompt="HELDOUT_GATE_SECRET_TEXT",
        bad_completion="bad",
        domain="gate_secret",
        regret_kind=REGRET_NEWLY_HURT,
        prev_pass_rate=1.0,
        regret_weight=4.0,
    )

    basis = torch.eye(32, dtype=torch.float32)
    blob_idx = {"n": 0}

    def _encode_proposal(prop: ReflectiveRuleProposal) -> KVMemBlob:
        idx = blob_idx["n"]
        blob_idx["n"] += 1
        return _make_blob(
            prop.rule_id,
            basis[idx],
            cfg=kv_cfg,
            t_created=1.0 + idx,
            salience=prop.estimated_salience,
            tags=prop.topic_tags,
        )

    # First proposal (NEWLY_HURT math) improves gate_6 -> promoted; second (LOOP code) hurts gate_0 -> rejected!
    def _eval_kv_proposal(blob: KVMemBlob) -> dict[str, float]:
        if "math" in blob.blob_id:
            return {**loop.baseline_items, "gate_6": 1.0}
        return {**loop.baseline_items, "gate_0": 0.0, "gate_1": 0.0}

    prop_results = loop.propose_rules_from_failure_ledger(
        ledger_path,
        encode_blob_fn=_encode_proposal,
        eval_fn=_eval_kv_proposal,
        forbidden_item_ids=forbidden_gate_ids,
        now=2.0,
    )
    assert len(prop_results) == 2
    assert prop_results[0].promoted is True and prop_results[0].admitted is True
    assert prop_results[0].rule_meta["pathology_tag"] == REGRET_NEWLY_HURT
    assert prop_results[0].rule_meta["rule_text"].startswith("[iff ")
    assert prop_results[1].promoted is False and prop_results[1].admitted is False
    assert prop_results[1].rule_meta["pathology_tag"] == TAG_LOOP_DEGENERATION

    admitted_id = prop_results[0].blob_id
    assert admitted_id in store.blobs
    assert prop_results[1].blob_id not in store.blobs

    # Re-running immediately deduplicates the already-admitted math rule automatically
    rerun_results = loop.propose_rules_from_failure_ledger(
        ledger_path,
        encode_blob_fn=_encode_proposal,
        eval_fn=_eval_kv_proposal,
        forbidden_item_ids=forbidden_gate_ids,
        now=2.5,
    )
    assert len(rerun_results) == 1
    assert rerun_results[0].rule_meta["pathology_tag"] == TAG_LOOP_DEGENERATION
    assert rerun_results[0].promoted is False

    # 2. Harden admitted KV blob and graduate Tier-1 -> Tier-2 ESM under Soft-HURT
    store.record_hit(admitted_id, now=3.0)

    def _compile_esm(blob: KVMemBlob, bank: EpisodicSideMemoryBank) -> tuple[int, ESMLedgerEntry]:
        h_t = torch.zeros(2, d_model, dtype=torch.float32)
        h_t[:, 16:] = F.normalize(torch.randn(2, 16), dim=-1) * 10.0
        y_t = F.normalize(torch.randn(2, d_model), dim=-1) * 0.12
        entry, leak = bank.compile_nullspace_ridge(15, h_t, y_t, entry_id=f"esm_{blob.blob_id}")
        assert leak < 1e-12
        return (15, entry)

    esm_grads = loop.graduate_kv_to_esm(
        compile_fn=_compile_esm,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "gate_7": 1.0},
        now=4.0,
    )
    assert len(esm_grads) == 1 and esm_grads[0].promoted is True
    assert store.graph.supersession_edges[admitted_id].startswith("esm:")
    assert torch.equal(esm_bank(15, h_general), torch.zeros_like(h_general))

    # 3. Consolidate into Tier-3 MoE-Engram under Soft-HURT
    def _compile_engram(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
        with torch.no_grad():
            bank.anchor(15).routed_down_proj[0].add_(0.10)
            bank.anchor(19).routed_down_proj[1].add_(0.08)
            bank.anchor(15).gamma.fill_(0.04)
            bank.register_scope_prototypes(15, F.normalize(torch.randn(1, d_model), dim=-1))
        return {"anchor_layers": (15, 19), "expert_ids": (0, 1)}

    engram_grads = loop.graduate_to_engram(
        compile_fn=_compile_engram,
        eval_fn=lambda _b, _e: {**loop.baseline_items, "gate_8": 1.0},
        candidate_blobs=[store.blobs[admitted_id]],
        now=5.0,
    )
    assert len(engram_grads) == 1 and engram_grads[0].promoted is True
    assert engram_grads[0].superseded_in_kv is True
    assert engram_grads[0].max_rollback_diff == 0.0
    assert store.graph.supersession_edges[admitted_id].startswith("engram:")
    assert loop.baseline_items["gate_6"] == 1.0
    assert loop.baseline_items["gate_7"] == 1.0
    assert loop.baseline_items["gate_8"] == 1.0

    # 4. Export slow-inner bundle & verify contamination firewall + state_dict persistence
    bundle = loop.export_slow_inner_bundle(tmp_path / "e2e_bundle")
    state_raw = Path(bundle["state_path"]).read_text(encoding="utf-8")
    queue_raw = Path(bundle["queue_path"]).read_text(encoding="utf-8")
    for secret in ("HELDOUT_GATE_SECRET_TEXT", "TRAIN_MATH_PROMPT", "TRAIN_CODE_PROMPT", "gate_secret"):
        assert secret not in state_raw
        assert secret not in queue_raw

    state_json = json.loads(state_raw)
    assert state_json["counts"]["promoted_kv"] == 1
    assert state_json["counts"]["promoted_esm"] == 1
    assert state_json["counts"]["promoted_engram"] == 1
    assert state_json["engram_stats"]["promoted_engram"] == 1
    assert state_json["engram_stats"]["graduated_engram_rules"] == 1

    sd = loop.state_dict()
    loop_restored = LSANLGuardOuterLoop(
        SplitHorizonKVBlobStore(config=kv_cfg),
        esm_bank=esm_bank,
        engram_bank=engram_bank,
    )
    loop_restored.load_state_dict(json.loads(json.dumps(sd)))
    assert loop_restored.state_dict() == sd


def test_real_engram_bank_native_snapshot_slots_with_smf_and_guard_g4() -> None:
    """Cross-branch integration: real `lora_matched` `AnchoredMoEEngramBank` + `EngramSMFTracker` + `GUARD G4`.

    Verifies:
      1. Native `snapshot_slots`/`restore_slots` on real `AnchoredMoEEngramBank` during promotion with
         SMF TF-IDF sparse gradient masking (exact `0.0` drift on unselected buckets/experts/shared weights).
      2. `Soft-HURT` rejection achieves bit-exact `0.0` rollback via native `restore_slots` alone
         (without falling back to `load_state_dict`) and wipes leaked `_conv_states`.
      3. Non-slot `NaN` corruption outside `snapshot_slots` triggers the `state_dict` fallback rollback
         and restores bit-exact `0.0` state.
    """
    torch.manual_seed(20261128)
    cfg = EngramConfig.lora_matched(
        d_model=64,
        anchor_layers=(15, 19),
        tier1a_buckets=64,
        tier1b_buckets=128,
        tier1_dim=16,
    )
    engram_bank = AnchoredMoEEngramBank(cfg)
    assert engram_bank.config.num_experts == 16
    assert engram_bank.config.top_k == 2
    assert engram_bank.anchor_layers == (15, 19)

    # Activate non-zero Tier-1, routed/shared projections, and gamma so real backward gradients flow cleanly
    with torch.no_grad():
        engram_bank.tier1.tier1a_embed.weight.normal_(0.0, 0.25)
        engram_bank.tier1.tier1b_embed.weight.normal_(0.0, 0.25)
        for lyr in engram_bank.anchor_layers:
            anc = engram_bank.anchor(lyr)
            anc.gamma.fill_(0.25)
            anc.routed_down_proj.normal_(0.0, 0.15)
            anc.shared_down_proj.weight.normal_(0.0, 0.15)
            anc.router.bias.fill_(1.0)

    # Attach a persistent non-slot buffer (present in `state_dict()`, outside `snapshot_slots()`)
    probe_init = torch.tensor([1.0, -2.0, 3.0, 4.0], dtype=torch.float32)
    engram_bank.register_buffer("non_slot_guard_probe", probe_init.clone())
    engram_bank.eval()

    # Initialize `EngramSMFTracker` and record background corpus document frequencies
    smf = EngramSMFTracker.from_bank(engram_bank, capture_ref=True)
    bg_ids = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4], [5, 6, 7, 8, 5, 6, 7, 8]], dtype=torch.long)
    for _ in range(4):
        smf.record_background_batch(
            engram_bank,
            bg_ids,
            expert_usage_by_layer={15: [0, 1, 2, 3], 19: [0, 1, 2, 3]},
        )
    assert smf.bg_batches == 4

    kv_cfg = _make_kv_cfg(graduation_hits=1, graduation_min_stability=2.0)
    store = SplitHorizonKVBlobStore(config=kv_cfg)
    loop = LSANLGuardOuterLoop(
        store,
        engram_bank=engram_bank,
        config=GuardOuterConfig(graduation_max_per_cycle=2, graduation_min_hits=1, graduation_min_stability=2.0),
    )
    base_scores = {f"m{i}": (1.0 if i < 6 else 0.0) for i in range(10)}
    bench_map = {f"m{i}": ("math" if i < 5 else "code") for i in range(10)}
    loop.initialize_baseline(base_scores, bench_map=bench_map)

    basis = torch.eye(32, dtype=torch.float32)
    b_promo = _make_blob("smf_engram_promo", basis[0], cfg=kv_cfg, t_created=1.0, salience=0.92, tags=("math",))
    b_reject = _make_blob("smf_engram_reject", basis[1], cfg=kv_cfg, t_created=1.5, salience=0.88, tags=("code",))
    assert store.admit(b_promo) is True
    assert store.admit(b_reject) is True
    store.record_hit("smf_engram_promo", now=2.0)
    store.record_hit("smf_engram_reject", now=2.0)

    dom_ids = torch.tensor([[1, 2, 40, 41, 42, 43, 44, 45], [3, 4, 46, 47, 48, 49, 50, 51]], dtype=torch.long)
    h_dom = torch.randn(2, 8, cfg.d_model)
    target_dom = torch.randn_like(h_dom)

    with (
        patch.object(engram_bank, "snapshot_slots", wraps=engram_bank.snapshot_slots) as snap_spy,
        patch.object(engram_bank, "restore_slots", wraps=engram_bank.restore_slots) as restore_spy,
        patch.object(engram_bank, "load_state_dict", wraps=engram_bank.load_state_dict) as load_sd_spy,
    ):
        # ------------------------------------------------------------------
        # Phase 1: Promotion via SMF TF-IDF sparse gradient update + Shield 6
        # ------------------------------------------------------------------
        pre_promo_params = {n: p.detach().clone() for n, p in engram_bank.named_parameters()}
        smf_report_box: dict[str, Any] = {}

        def _compile_smf_promote(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
            bank.zero_grad(set_to_none=True)
            d15 = bank(15, h_dom, input_ids=dom_ids, force_module_drop=False)
            d19 = bank(19, h_dom + d15, input_ids=dom_ids, force_module_drop=False)
            loss = (d15 * target_dom).sum() + (d19 * target_dom).sum() + smf.frequency_reg_loss(bank, lam=1e-2)
            loss.backward()
            report = smf.apply_sparse_grad_mask(
                bank,
                input_ids=dom_ids,
                top_t_tier1a=4,
                top_t_tier1b=6,
                top_k_experts=2,
                freeze_shared_and_router=True,
            )
            smf_report_box.update(report)
            with torch.no_grad():
                for p in bank.parameters():
                    if p.grad is not None:
                        p.sub_(0.1 * p.grad)
                bank.update_load_balance_bias()
                bank.register_scope_prototypes(15, F.normalize(torch.randn(1, cfg.d_model), dim=-1))
            bank.zero_grad(set_to_none=True)
            sel_experts = sorted(
                {e for exps in report["selected_experts_by_layer"].values() for e in exps}
            )
            return {"anchor_layers": (15, 19), "expert_ids": sel_experts}

        promo_res = loop.graduate_to_engram(
            compile_fn=_compile_smf_promote,
            eval_fn=lambda _b, _e: {**loop.baseline_items, "m6": 1.0},
            candidate_blobs=[b_promo],
            now=3.0,
        )
        assert len(promo_res) == 1
        r_promo = promo_res[0]
        assert isinstance(r_promo, GuardEngramGraduationResult)
        assert r_promo.promoted is True
        assert r_promo.rolled_back is False
        assert r_promo.superseded_in_kv is True
        assert r_promo.max_rollback_diff == 0.0
        assert r_promo.anchor_layers == (15, 19)
        assert len(r_promo.expert_ids) >= 1
        assert snap_spy.call_count == 1
        assert restore_spy.call_count == 0
        assert load_sd_spy.call_count == 0
        assert store.blobs["smf_engram_promo"].header.is_active(3.0) is False
        assert engram_bank.anchor(15).scope_prototypes.shape == (1, cfg.d_model)

        # Verify SMF exact 0.0 drift outside selected Tier-1 buckets and selected routed experts
        sel_1a = set(smf_report_box["tier1a_selected_indices"])
        sel_1b = set(smf_report_box["tier1b_selected_indices"])
        assert len(sel_1a) > 0 and len(sel_1b) > 0
        w1a_now = engram_bank.tier1.tier1a_embed.weight.detach()
        w1a_ref = pre_promo_params["tier1.tier1a_embed.weight"]
        for row in range(cfg.tier1a_buckets):
            diff = float((w1a_now[row] - w1a_ref[row]).abs().max())
            if row in sel_1a:
                assert diff > 0.0
            else:
                assert diff == 0.0
        for lyr in engram_bank.anchor_layers:
            anc = engram_bank.anchor(lyr)
            sel_e = set(smf_report_box["selected_experts_by_layer"][lyr])
            assert len(sel_e) > 0
            for pname in ("routed_gate_proj", "routed_up_proj", "routed_down_proj"):
                cur_p = getattr(anc, pname).detach()
                ref_p = pre_promo_params[f"anchors.L{lyr}.{pname}"]
                for eid in range(cfg.num_experts):
                    if eid not in sel_e:
                        assert torch.equal(cur_p[eid], ref_p[eid])
            assert torch.equal(
                anc.shared_down_proj.weight.detach(),
                pre_promo_params[f"anchors.L{lyr}.shared_down_proj.weight"],
            )
            assert torch.equal(
                anc.router.weight.detach(),
                pre_promo_params[f"anchors.L{lyr}.router.weight"],
            )

        # ------------------------------------------------------------------
        # Phase 2: Soft-HURT rejection -> native `restore_slots` exact 0.0 rollback
        # ------------------------------------------------------------------
        sd_before_rej = _snapshot_module_tensors(engram_bank)
        assert engram_bank.anchor(15)._conv_states == {}
        assert engram_bank.anchor(19)._conv_states == {}

        def _compile_smf_reject(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
            bank.zero_grad(set_to_none=True)
            d15 = bank(15, h_dom, input_ids=dom_ids, use_conv_cache=True, force_module_drop=False)
            d19 = bank(19, h_dom + d15, input_ids=dom_ids, use_conv_cache=True, force_module_drop=False)
            loss = (d15 * target_dom).sum() + (d19 * target_dom).sum()
            loss.backward()
            smf.apply_sparse_grad_mask(
                bank,
                input_ids=dom_ids,
                top_t_tier1a=4,
                top_t_tier1b=6,
                top_k_experts=2,
                freeze_shared_and_router=True,
            )
            with torch.no_grad():
                for p in bank.parameters():
                    if p.grad is not None:
                        p.sub_(0.2 * p.grad)
                bank.anchor(15).gamma.fill_(0.75)
                bank.anchor(19).router_load_bias.add_(0.05)
                bank.register_scope_prototypes(15, F.normalize(torch.randn(2, cfg.d_model), dim=-1))
                bank.register_scope_prototypes(19, F.normalize(torch.randn(1, cfg.d_model), dim=-1))
            bank.zero_grad(set_to_none=True)
            assert len(bank.anchor(15)._conv_states) > 0
            assert len(bank.anchor(19)._conv_states) > 0
            return {"anchor_layers": (15, 19), "expert_ids": (0, 1)}

        rej_res = loop.graduate_to_engram(
            compile_fn=_compile_smf_reject,
            eval_fn=lambda _b, _e: {**loop.baseline_items, "m0": 0.0, "m1": 0.0},
            candidate_blobs=[b_reject],
            now=4.0,
        )
        assert len(rej_res) == 1
        r_rej = rej_res[0]
        assert r_rej.promoted is False
        assert r_rej.rolled_back is True
        assert r_rej.superseded_in_kv is False
        assert r_rej.max_rollback_diff == 0.0
        assert snap_spy.call_count == 2
        assert restore_spy.call_count == 1
        assert load_sd_spy.call_count == 0
        _assert_state_dict_bit_identical(engram_bank, sd_before_rej)
        assert engram_bank.anchor(15)._conv_states == {}
        assert engram_bank.anchor(19)._conv_states == {}
        assert store.blobs["smf_engram_reject"].header.is_active(4.0) is True

        # ------------------------------------------------------------------
        # Phase 3: Non-slot `NaN` corruption -> `state_dict` fallback exact 0.0 rollback
        # ------------------------------------------------------------------
        def _compile_non_slot_nan(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
            with torch.no_grad():
                bank.tier1.tier1a_embed.weight[0].add_(3.0)
                bank.anchor(15).routed_down_proj[0].add_(1.5)
                bank.anchor(15).gamma.fill_(float("nan"))
                bank.register_scope_prototypes(19, F.normalize(torch.randn(2, cfg.d_model), dim=-1))
                # Corrupt persistent non-slot buffer outside `snapshot_slots()` to `NaN`
                bank.non_slot_guard_probe.fill_(float("nan"))
            return {"anchor_layers": (15, 19), "expert_ids": (0,)}

        nan_res = loop.graduate_to_engram(
            compile_fn=_compile_non_slot_nan,
            eval_fn=lambda _b, _e: {**loop.baseline_items, "m0": 0.0},
            candidate_blobs=[b_reject],
            now=5.0,
        )
        assert len(nan_res) == 1
        r_nan = nan_res[0]
        assert r_nan.promoted is False
        assert r_nan.rolled_back is True
        assert r_nan.superseded_in_kv is False
        assert r_nan.max_rollback_diff == 0.0
        assert snap_spy.call_count == 3
        assert restore_spy.call_count == 2
        assert load_sd_spy.call_count == 1
        assert bool(torch.isfinite(engram_bank.non_slot_guard_probe).all().item())
        assert torch.equal(engram_bank.non_slot_guard_probe, probe_init)
        assert bool(torch.isfinite(engram_bank.anchor(15).gamma).all().item())
        _assert_state_dict_bit_identical(engram_bank, sd_before_rej)
        assert store.blobs["smf_engram_reject"].header.is_active(5.0) is True



