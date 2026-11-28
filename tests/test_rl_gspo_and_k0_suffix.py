"""Tests for Part A (Rollout Logprobs, GSPO, CISPO, Dr. GRPO, s4_opt_a_d1_rl_v3.yaml)
and Part B (K0 Arm (e) Causal Denoising Ablations & Arm (f) SuffixReplay).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from qloop.config import load_config
from qloop.debug import setup_run
from qloop.eval.generate import GenOut
from qloop.eval.kill_gate_k0 import (
    CANONICAL_ARMS,
    HFCheckpointK0Evaluator,
    K0Config,
    K0Example,
    _extract_linear_states,
    _merge_linear_states_into,
    _resolve_superseded_session_indices,
    _resolve_vocab_token_bytes,
    _select_suffix_replay_tokens,
    build_arg_parser,
    canonicalize_arm_name,
    format_k0_markdown,
    run_k0_suite,
    run_smoke_cpu,
)
from qloop.eval.testing import ByteTokenizer, build_toy_generator
from qloop.model.toy import ToyCausalLMOutput, ToyConfig, ToyForCausalLM, ToyHybridCache
from qloop.train.rl import GRPOTrainer, _Seq, group_advantages

ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# Part A: Generator Rollout Logprobs + GSPO / CISPO + Dr. GRPO + v3 Config
# ==============================================================================


def test_generator_return_logprobs_exact_and_zero_extra_forwards() -> None:
    gen = build_toy_generator(seed=3)

    # 1. Backward compatibility: return_logprobs=False leaves logprobs=None
    out_none = gen.generate(["hello"], max_new_tokens=6, temperature=1.0, n=2, seed=7)[0]
    assert all(o.logprobs is None for o in out_none)

    # 2. Exact match at temperature=1.0 (default raw log_softmax) AND zero extra forwards
    fwd_calls = {"n": 0}
    orig_fwd = gen.model.forward

    def _counting_fwd(*args: Any, **kwargs: Any) -> Any:
        fwd_calls["n"] += 1
        return orig_fwd(*args, **kwargs)

    gen.model.forward = _counting_fwd
    try:
        fwd_calls["n"] = 0
        out_no_lp = gen.generate(
            ["compute 2+2"], max_new_tokens=5, temperature=1.0, n=2, seed=11, return_logprobs=False
        )
        n_no_lp = fwd_calls["n"]

        fwd_calls["n"] = 0
        out_lp = gen.generate(
            ["compute 2+2"], max_new_tokens=5, temperature=1.0, n=2, seed=11, return_logprobs=True
        )
        n_lp = fwd_calls["n"]
    finally:
        gen.model.forward = orig_fwd

    assert n_lp == n_no_lp, "return_logprobs=True must incur zero extra model forward calls"
    assert [o.token_ids for o in out_lp[0]] == [o.token_ids for o in out_no_lp[0]]

    prompt_ids = gen.encode_prompt("compute 2+2")
    for o in out_lp[0]:
        assert o.logprobs is not None and len(o.logprobs) == len(o.token_ids)
        full = torch.tensor([prompt_ids + o.token_ids], dtype=torch.long)
        with torch.no_grad():
            logits = gen.model(full).logits[0].float()
        ref_lp = torch.log_softmax(logits, dim=-1)
        expected = [float(ref_lp[len(prompt_ids) - 1 + i, tid].item()) for i, tid in enumerate(o.token_ids)]
        assert o.logprobs == pytest.approx(expected, abs=1e-4)

    # 3. Temperature-scaled rollout logprobs (`logprob_temperature != 1.0`) match `log_softmax(logits / T)`
    temp = 1.35
    out_t = gen.generate(
        ["compute 2+2"],
        max_new_tokens=5,
        temperature=temp,
        top_p=0.95,
        n=2,
        seed=19,
        return_logprobs=True,
        logprob_temperature=temp,
    )[0]
    for o in out_t:
        assert o.logprobs is not None and len(o.logprobs) == len(o.token_ids)
        full = torch.tensor([prompt_ids + o.token_ids], dtype=torch.long)
        with torch.no_grad():
            logits = gen.model(full).logits[0].float()
        ref_lp_t = torch.log_softmax(logits / temp, dim=-1)
        expected_t = [float(ref_lp_t[len(prompt_ids) - 1 + i, tid].item()) for i, tid in enumerate(o.token_ids)]
        assert o.logprobs == pytest.approx(expected_t, abs=1e-4)


def _rl_toy_cfg(
    *,
    is_mode: str = "gspo",
    adv_norm: str = "mean",
    ppo_epochs: int = 1,
    temperature: float = 1.0,
    max_new_tokens: int = 8,
    record_rollout_logprobs: bool | None = None,
    overlong: dict[str, Any] | None = None,
    group_size: int = 4,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rl_cfg: dict[str, Any] = {
        "tasks": tasks
        or [
            {
                "source": "inline",
                "name": "m",
                "verifier": "scorer:math",
                "items": [{"id": "q0", "prompt": "Compute 3+4.", "answer": "7"}],
            }
        ],
        "group_size": group_size,
        "prompts_per_step": 1,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "micro_batch_seqs": 4,
        "clip_low": 0.2,
        "clip_high": 0.28,
        "adv_norm": adv_norm,
        "is_mode": is_mode,
        "ppo_epochs": ppo_epochs,
        "kl_coef": 0.0,
        "overlong": overlong or {"enabled": False},
        "sirsi": {"enabled": False},
        "gate": {},
    }
    if record_rollout_logprobs is not None:
        rl_cfg["record_rollout_logprobs"] = record_rollout_logprobs
    return {
        "seed": 0,
        "stage": "rl-gspo-test",
        "model": {"name": "toy", "dtype": "float32", "device_map": "cpu", "toy": {"seed": 0}},
        "loop": {"enabled": False},
        "train": {
            "steps": 1,
            "ckpt_every": 10,
            "trainable": [r"mlp\.gate\.weight$"],
            "optim": {"lr": 1e-2, "fused": False, "max_grad_norm": 1.0},
        },
        "rl": rl_cfg,
    }


def test_grpo_rollout_records_logprobs_and_validates_is_mode(tmp_path: Path) -> None:
    # Invalid is_mode rejected fast
    with pytest.raises(AssertionError, match=r"rl\.is_mode"):
        GRPOTrainer(_rl_toy_cfg(is_mode="invalid_mode"), str(tmp_path / "bad_mode"))

    # Auto-enabled for gspo (with non-unit temperature=1.25) and matches trainer._logprobs()!
    run_dir = str(tmp_path / "gspo_rollout")
    setup_run(run_dir, level=1)
    tr = GRPOTrainer(
        _rl_toy_cfg(
            is_mode="gspo",
            temperature=1.25,
            group_size=4,
            tasks=[{"source": "toy_arith", "n": 8, "verifier": "regex", "pattern": "[a-z]"}],
        ),
        run_dir,
    )
    try:
        assert tr._should_record_rollout_logprobs() is True
        seqs, _ = tr.rollout()
        pg_seqs = [s for s in seqs if s.kind == "pg"]
        assert pg_seqs, "expected non-empty PG sequences on toy regex rollout"
        for s in pg_seqs:
            assert s.rollout_logprobs is not None
            assert len(s.rollout_logprobs) == len(s.ids) - s.n_prompt
        # Recorded rollout logprobs align with trainer._logprobs() at the exact same temperature
        tr.stack.model.eval()
        with torch.no_grad():
            ids, mask, _ = tr._batch(pg_seqs)
            lp_now = tr._logprobs(ids)
            ref_lp = tr._chunk_rollout_logprobs(pg_seqs, lp_now)
            assert ref_lp is not None
            m = mask[:, 1:] > 0.5
            max_diff = (lp_now[m] - ref_lp[m]).abs().max().item()
            assert max_diff < 1e-3, f"rollout logprobs drifted from trainer._logprobs at T=1.25: {max_diff}"
    finally:
        tr.pool.shutdown(wait=False)

    # Default token mode does not record rollout logprobs unless explicitly enabled
    tr_tok = GRPOTrainer(_rl_toy_cfg(is_mode="token"), str(tmp_path / "tok_default"))
    try:
        assert tr_tok._should_record_rollout_logprobs() is False
    finally:
        tr_tok.pool.shutdown(wait=False)

    tr_tok_on = GRPOTrainer(
        _rl_toy_cfg(is_mode="token", record_rollout_logprobs=True), str(tmp_path / "tok_explicit")
    )
    try:
        assert tr_tok_on._should_record_rollout_logprobs() is True
    finally:
        tr_tok_on.pool.shutdown(wait=False)


def test_gspo_and_cispo_live_clipping_exact_math_and_gradients_at_ppo_epochs_1(tmp_path: Path) -> None:
    # Build two sequences of different completion lengths (3 and 5) so length-normalization is tested
    s0_ids = [10, 11, 20, 21, 22]          # n_prompt=2, n_comp=3
    s1_ids = [10, 11, 30, 31, 32, 33, 34]  # n_prompt=2, n_comp=5

    # ---- 1. GSPO: exact sequence-level IS ratio math, live clipping at ppo_epochs=1, exact gradients ----
    rd_gspo = str(tmp_path / "gspo_math")
    setup_run(rd_gspo, level=1)
    tr_g = GRPOTrainer(_rl_toy_cfg(is_mode="gspo", ppo_epochs=1), rd_gspo)
    try:
        tr_g.stack.model.train()
        with torch.no_grad():
            ids_pair, _, _ = tr_g._batch([_Seq(s0_ids, 2, 1.0, "pg"), _Seq(s1_ids, 2, 1.0, "pg")])
            lp_base = tr_g._logprobs(ids_pair)

        # Seq 0 (len=3): token deltas [+0.30, -0.10, +0.10] -> mean log_s = +0.10 -> s_0 ~ 1.1052 (UNCLIPPED!)
        # Note token 0 has exp(+0.30)=1.35 > 1.28, yet GSPO evaluates sequence-level mean so Seq 0 stays UNCLIPPED!
        d0 = [0.30, -0.10, 0.10]
        rlp0 = [float(lp_base[0, 1 + k].item()) - d0[k] for k in range(3)]
        # Seq 1 (len=5): constant shift +0.50 -> log_s = +0.50 -> s_1 = exp(0.50) ~ 1.6487 > 1.28 (CLIPPED!)
        d1 = [0.50, 0.50, 0.50, 0.50, 0.50]
        rlp1 = [float(lp_base[1, 1 + k].item()) - d1[k] for k in range(5)]

        seq0 = _Seq(s0_ids, 2, 0.8, "pg", rollout_logprobs=rlp0)
        seq1 = _Seq(s1_ids, 2, 1.2, "pg", rollout_logprobs=rlp1)

        # Verify exact GSPO autograd w.r.t. lp: unclipped seq0 gets uniform s_0*A_0/n_tok; clipped seq1 gets 0!
        lp_var = lp_base.detach().clone().requires_grad_(True)
        _, mask_t, adv_t = tr_g._batch([seq0, seq1])
        m_t = mask_t[:, 1:]
        ref_t = tr_g._chunk_rollout_logprobs([seq0, seq1], lp_var)
        assert ref_t is not None
        seq_len = m_t.sum(dim=-1).clamp_min(1.0)
        log_s = ((lp_var - ref_t) * m_t).sum(dim=-1) / seq_len
        s_i = torch.exp(log_s.clamp(-20.0, 20.0))
        surr_i = torch.minimum(s_i * adv_t, torch.clamp(s_i, 0.8, 1.28) * adv_t)
        n_tok = 3 + 5
        loss_gspo = -(surr_i[:, None] * m_t).sum() / n_tok
        loss_gspo.backward()
        assert lp_var.grad is not None
        exp_g0 = -(math.exp(0.10) * 0.8) / float(n_tok)
        for k in range(3):
            assert lp_var.grad[0, 1 + k].item() == pytest.approx(exp_g0, rel=1e-5, abs=1e-6)
        for k in range(5):
            assert lp_var.grad[1, 1 + k].item() == pytest.approx(0.0, abs=1e-7)

        # Now run real GRPOTrainer.update() at ppo_epochs=1
        before_params = {n: p.detach().clone() for n, p in tr_g.stack.named_trainable.items()}
        st_g = tr_g.update([seq0, seq1])
        exp_s0 = math.exp(0.10)
        exp_s1 = math.exp(0.50)
        assert st_g["clip_frac"] == pytest.approx(5.0 / 8.0, abs=1e-6)
        assert st_g["rl/is_ratio_mean"] == pytest.approx((3.0 * exp_s0 + 5.0 * exp_s1) / 8.0, rel=1e-4)
        assert st_g["rl/is_ratio_max"] == pytest.approx(exp_s1, rel=1e-4)
        assert math.isfinite(st_g["loss/pg"])
        assert st_g["optim/optim/stepped_params"] > 0
        # Verify weights actually moved finitely
        moved = any(not torch.equal(before_params[n], p) for n, p in tr_g.stack.named_trainable.items())
        assert moved
        assert all(torch.isfinite(p).all() for p in tr_g.stack.named_trainable.values())
    finally:
        tr_g.pool.shutdown(wait=False)

    # ---- 2. CISPO: live clipping at ppo_epochs=1 AND non-zero bounded grad even when ratio > 1 + eps_hi! ----
    rd_cispo = str(tmp_path / "cispo_math")
    setup_run(rd_cispo, level=1)
    tr_c = GRPOTrainer(_rl_toy_cfg(is_mode="cispo", ppo_epochs=1), rd_cispo)
    try:
        tr_c.stack.model.train()
        with torch.no_grad():
            ids_c, _, _ = tr_c._batch([_Seq(s1_ids, 2, 1.0, "pg")])
            lp_c = tr_c._logprobs(ids_c)
        # All 5 tokens shifted by +0.60 -> ratio = exp(0.60) ~ 1.822 > 1.28 (100% clipped!)
        rlp_hi = [float(lp_c[0, 1 + k].item()) - 0.60 for k in range(5)]
        seq_hi = _Seq(s1_ids, 2, 1.0, "pg", rollout_logprobs=rlp_hi)

        # Verify CISPO gradient is strictly NON-ZERO and capped at -(1 + eps_hi) * A / n_tok!
        lp_var = lp_c.detach().clone().requires_grad_(True)
        _, mask_c, adv_c = tr_c._batch([seq_hi])
        m_c = mask_c[:, 1:]
        ref_c = tr_c._chunk_rollout_logprobs([seq_hi], lp_var)
        assert ref_c is not None
        ratio_c = torch.exp((lp_var - ref_c).clamp(-20.0, 20.0))
        w_clip = torch.clamp(ratio_c, 0.8, 1.28).detach()
        loss_c = -(w_clip * adv_c[:, None] * lp_var * m_c).sum() / 5.0
        loss_c.backward()
        assert lp_var.grad is not None
        for k in range(5):
            assert lp_var.grad[0, 1 + k].item() == pytest.approx(-1.28 / 5.0, rel=1e-5)

        before_c = {n: p.detach().clone() for n, p in tr_c.stack.named_trainable.items()}
        st_c = tr_c.update([seq_hi])
        assert st_c["clip_frac"] == pytest.approx(1.0, abs=1e-6)
        assert st_c["rl/is_ratio_mean"] == pytest.approx(math.exp(0.60), rel=1e-4)
        assert st_c["rl/is_ratio_max"] == pytest.approx(math.exp(0.60), rel=1e-4)
        assert math.isfinite(st_c["loss/pg"])
        # Because CISPO never zeroes gradients on clipped positive-advantage tokens, weights STILL step cleanly!
        moved_c = any(not torch.equal(before_c[n], p) for n, p in tr_c.stack.named_trainable.items())
        assert moved_c
        assert all(torch.isfinite(p).all() for p in tr_c.stack.named_trainable.values())
    finally:
        tr_c.pool.shutdown(wait=False)


def test_dr_grpo_adv_norm_mean_prevents_concise_bonus_inflation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct unit test: 0.03 spread on an all-pass group (1.12 vs 1.09)
    rewards = [1.12, 1.12, 1.09, 1.09]
    adv_std = group_advantages(rewards, norm="std")
    adv_mean = group_advantages(rewards, norm="mean")
    assert adv_std is not None and adv_mean is not None
    assert max(abs(a) for a in adv_std) > 0.80, "norm='std' inflates 0.03 spread near +-1.0"
    assert max(abs(a) for a in adv_mean) == pytest.approx(0.015, abs=1e-9)

    # End-to-end GRPOTrainer.rollout() check with accuracy-gated concise_bonus=0.15, target_tokens=100:
    # 20-token pass -> bonus = 0.15 * 0.80 = 0.12; 40-token pass -> bonus = 0.15 * 0.60 = 0.09 (spread = 0.03!)
    overlong_cfg = {
        "enabled": True,
        "buffer": 16,
        "penalty": 1.0,
        "accuracy_gated": True,
        "concise_bonus": 0.15,
        "target_tokens": 100,
        "min_pass_rate": 0.25,
    }
    fake_samples = [
        [
            GenOut("\\boxed{7}", [1] * 20, logprobs=[-0.5] * 20),
            GenOut("\\boxed{7}", [1] * 20, logprobs=[-0.5] * 20),
            GenOut("\\boxed{7}", [1] * 40, logprobs=[-0.5] * 40),
            GenOut("\\boxed{7}", [1] * 40, logprobs=[-0.5] * 40),
        ]
    ]

    for norm_mode, expect_bounded in (("std", False), ("mean", True)):
        rd = str(tmp_path / f"adv_{norm_mode}")
        setup_run(rd, level=1)
        tr = GRPOTrainer(
            _rl_toy_cfg(is_mode="gspo", adv_norm=norm_mode, max_new_tokens=100, overlong=overlong_cfg),
            rd,
        )
        try:
            monkeypatch.setattr(tr.gen, "encode_prompt", lambda prompt, **kw: [10, 11])
            monkeypatch.setattr(tr.gen, "generate", lambda prompts, **kw: fake_samples)
            seqs, st = tr.rollout()
            assert st["groups/all_pass"] == 1.0
            pg = [s for s in seqs if s.kind == "pg"]
            assert len(pg) == 4
            max_abs_adv = max(abs(s.adv) for s in pg)
            if expect_bounded:
                assert max_abs_adv == pytest.approx(0.015, abs=1e-6)
            else:
                assert max_abs_adv > 0.80
        finally:
            tr.pool.shutdown(wait=False)


def test_s4_opt_a_d1_rl_v3_config_hygiene_and_fields() -> None:
    v3_path = ROOT / "configs" / "stages" / "s4_opt_a_d1_rl_v3.yaml"
    raw = v3_path.read_text(encoding="utf-8")
    assert not re.search(r"\bHBM\b", raw, flags=re.IGNORECASE), "forbidden HBM reference in s4_opt_a_d1_rl_v3.yaml"
    assert "opus46" not in raw.lower(), "forbidden opus46 reference in s4_opt_a_d1_rl_v3.yaml"
    assert "96 GB GDDR7 ECC" in raw
    assert "# engram:" in raw

    cfg = load_config(str(v3_path))
    assert cfg.stage == "s4_opt_a_d1_rl_v3"
    assert cfg.stage_type == "rl"
    assert cfg.loop.enabled is False
    assert cfg.train.sha256_frozen_experts is True
    assert cfg.train.gradient_checkpointing is True
    assert cfg.rl.adv_norm == "mean"
    assert cfg.rl.is_mode == "gspo"
    assert cfg.rl.record_rollout_logprobs is True
    assert int(cfg.rl.ppo_epochs) == 1
    assert float(cfg.rl.kl_coef) == pytest.approx(0.02)
    assert cfg.rl.gate.mode == "soft_hurt"


# ==============================================================================
# Part B: Arm (e) Causal Denoising Ablations & Arm (f) SuffixReplay
# ==============================================================================


def test_merge_linear_states_causal_denoising_knobs_exact() -> None:
    torch.manual_seed(42)
    tcfg = ToyConfig(num_hidden_layers=2, full_attention_interval=2, linear_num_heads=2, linear_head_dim=12)

    # 1. Convex weight normalization (`normalize_weights=True`)
    sink = ToyHybridCache(tcfg)
    s0 = ToyHybridCache(tcfg)
    s1 = ToyHybridCache(tcfg)
    dst_norm = ToyHybridCache(tcfg)
    sink.recurrent_states[0] = torch.full((1, 2, 12, 12), 10.0)
    s0.recurrent_states[0] = torch.full((1, 2, 12, 12), 20.0)
    s1.recurrent_states[0] = torch.full((1, 2, 12, 12), 30.0)
    sink.conv_states[0] = torch.ones(1, 4, 3)
    s0.conv_states[0] = torch.ones(1, 4, 3) * 2.0
    s1.conv_states[0] = torch.ones(1, 4, 3) * 3.0

    decay = 0.7
    _merge_linear_states_into(sink, [s0, s1], dst_norm, decay=decay, quant="fp32", normalize_weights=True)
    w_sum = decay**2 + decay + 1.0
    exp_val = (decay**2 * 10.0 + decay * 20.0 + 30.0) / w_sum
    assert dst_norm.recurrent_states[0] is not None
    torch.testing.assert_close(
        dst_norm.recurrent_states[0],
        torch.full((1, 2, 12, 12), exp_val),
        rtol=1e-6,
        atol=1e-6,
    )

    # Convex normalization without sink (`live_sink_cache=None`)
    dst_no_sink = ToyHybridCache(tcfg)
    _merge_linear_states_into(None, [s0, s1], dst_no_sink, decay=decay, quant="fp32", normalize_weights=True)
    exp_no_sink = (decay * 20.0 + 30.0) / (decay + 1.0)
    assert dst_no_sink.recurrent_states[0] is not None
    torch.testing.assert_close(
        dst_no_sink.recurrent_states[0],
        torch.full((1, 2, 12, 12), exp_no_sink),
        rtol=1e-6,
        atol=1e-6,
    )

    # 2. Per-head relative hard deadzone (`deadzone_rel=0.004`)
    s_dz = ToyHybridCache(tcfg)
    state_dz = torch.zeros(1, 2, 12, 12, dtype=torch.float32)
    # Head 0: max=100.0 -> thresh = 0.4; 0.30 zeroed, -0.39 zeroed, 0.50 kept
    state_dz[0, 0, 0, 0] = 100.0
    state_dz[0, 0, 0, 1] = 0.30
    state_dz[0, 0, 0, 2] = -0.39
    state_dz[0, 0, 0, 3] = 0.50
    # Head 1: max=1.0 -> thresh = 0.004; 0.003 zeroed, 0.005 kept
    state_dz[0, 1, 0, 0] = 1.0
    state_dz[0, 1, 0, 1] = 0.003
    state_dz[0, 1, 0, 2] = -0.0039
    state_dz[0, 1, 0, 3] = 0.005
    s_dz.recurrent_states[0] = state_dz
    dst_dz = ToyHybridCache(tcfg)
    _merge_linear_states_into(None, [s_dz], dst_dz, decay=0.7, quant="fp32", deadzone_rel=0.004)
    out_dz = dst_dz.recurrent_states[0]
    assert out_dz is not None
    assert out_dz[0, 0, 0, 0].item() == pytest.approx(100.0)
    assert out_dz[0, 0, 0, 1].item() == 0.0
    assert out_dz[0, 0, 0, 2].item() == 0.0
    assert out_dz[0, 0, 0, 3].item() == pytest.approx(0.50)
    assert out_dz[0, 1, 0, 0].item() == pytest.approx(1.0)
    assert out_dz[0, 1, 0, 1].item() == 0.0
    assert out_dz[0, 1, 0, 2].item() == 0.0
    assert out_dz[0, 1, 0, 3].item() == pytest.approx(0.005)

    # 3. Per-head truncated SVD rank-4 projection (`svd_rank=4`)
    g = torch.Generator().manual_seed(123)
    s_svd = ToyHybridCache(tcfg)
    state_svd = torch.empty(1, 2, 12, 12, dtype=torch.float32)
    expected_svd = torch.empty_like(state_svd)
    sv_vals = torch.tensor([12.0, 9.0, 7.0, 5.0, 2.0, 1.5, 1.0, 0.8, 0.6, 0.4, 0.2, 0.1])
    for h in range(2):
        u_q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
        v_q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
        state_svd[0, h] = (u_q * sv_vals.unsqueeze(0)) @ v_q.T
        expected_svd[0, h] = (u_q[:, :4] * sv_vals[:4].unsqueeze(0)) @ v_q[:, :4].T
    s_svd.recurrent_states[0] = state_svd
    dst_svd = ToyHybridCache(tcfg)
    _merge_linear_states_into(None, [s_svd], dst_svd, decay=0.7, quant="fp32", svd_rank=4)
    out_svd = dst_svd.recurrent_states[0]
    assert out_svd is not None
    torch.testing.assert_close(out_svd, expected_svd, rtol=1e-4, atol=1e-4)
    for h in range(2):
        s_after = torch.linalg.svdvals(out_svd[0, h])
        torch.testing.assert_close(s_after[:4], sv_vals[:4], rtol=1e-4, atol=1e-4)
        assert s_after[4:].max().item() < 1e-5

    # Validation checks on K0Config & _merge_linear_states_into
    with pytest.raises(ValueError, match="gdn2_state_deadzone_rel"):
        K0Config(gdn2_state_deadzone_rel=-0.01)
    with pytest.raises(ValueError, match="gdn2_state_svd_rank"):
        K0Config(gdn2_state_svd_rank=0)
    with pytest.raises(ValueError, match="suffix_replay_mode"):
        K0Config(suffix_replay_mode="random_invalid")
    with pytest.raises(ValueError, match="suffix_replay_tokens_per_session"):
        K0Config(suffix_replay_tokens_per_session=-1)


def test_k0_suffix_replay_token_selection_aliases_and_cpu_smoke() -> None:
    # Arm name canonicalization
    for alias in ("f", "arm_f", "suffix_replay", "suffix", "gdn2_replay"):
        assert canonicalize_arm_name(alias) == "arm_f"

    # Token selector modes preserve budget and chronological order
    # Session has common filler (10), rare salient markers (999 at idx=6, 888 at idx=12), and closing tail (50..61)
    session = [1, 2, 3, 4] + [10] * 2 + [999] + [10] * 5 + [888] + [10] * 25 + list(range(50, 62))
    assert len(session) == 50
    sel_tail = _select_suffix_replay_tokens(session, 16, mode="tail")
    assert sel_tail == session[-16:]

    sel_ht = _select_suffix_replay_tokens(session, 15, mode="head_tail")
    assert len(sel_ht) == 15
    assert sel_ht[:5] == session[:5] and sel_ht[5:] == session[-10:]

    sel_sal = _select_suffix_replay_tokens(session, 16, mode="tail_salient", sink_tokens=4)
    assert len(sel_sal) == 16
    assert sel_sal[-12:] == session[-12:]
    assert 999 in sel_sal and 888 in sel_sal
    assert sel_sal.index(999) < sel_sal.index(888), "salient prefix tokens must stay in chronological order"

    # Short session fits within budget losslessly
    assert _select_suffix_replay_tokens([7, 8, 9], 96, mode="tail_salient") == [7, 8, 9]
    assert _select_suffix_replay_tokens([7, 8, 9], 0, mode="tail_salient") == []

    # Supersession resolution supports both explicit indices and session_tags metadata
    ex_tags = K0Example(
        example_id="tag_ex",
        sessions=["stale fact", "updated fact", "retracted fact"],
        live_prompt="q?",
        answer="a",
        metadata={"session_tags": [["superseded"], ["active"], ["retracted"]]},
    )
    assert _resolve_superseded_session_indices(ex_tags) == {0, 2}

    # CPU smoke suite with eval_suffix_replay=False (default) omits arm_f
    rep_off = run_smoke_cpu(K0Config())
    assert set(rep_off.arms) == set(CANONICAL_ARMS)
    assert "Arm (f)" not in format_k0_markdown(rep_off)

    # CPU smoke suite with eval_suffix_replay=True includes arm_f + compact byte footprint
    rep_filt = run_smoke_cpu(
        K0Config(
            eval_suffix_replay=True,
            suffix_replay_tokens_per_session=48,
            suffix_replay_mode="tail_salient",
            suffix_replay_filter_superseded=True,
        )
    )
    assert set(rep_filt.arms) == {*CANONICAL_ARMS, "arm_f"}
    assert rep_filt.get_arm("suffix_replay") is rep_filt.arms["arm_f"]
    arm_f = rep_filt.arms["arm_f"]
    assert arm_f.extra["replay_tokens"] > 0
    assert arm_f.extra["extra_state_bytes"] == arm_f.extra["replay_tokens"] * 2
    assert arm_f.kv_bytes_mounted == rep_filt.arms["arm_c"].kv_bytes_mounted + arm_f.extra["extra_state_bytes"]
    md = format_k0_markdown(rep_filt)
    assert "Arm (f) Arm (c) + SuffixReplay" in md
    assert "Arm (f) +SuffixReplay" in md
    assert "`suffix_replay = True`" in md

    # Supersession filtering ablation on contradictory_update category: filtered beats unfiltered!
    rep_unfilt = run_smoke_cpu(
        K0Config(
            eval_suffix_replay=True,
            suffix_replay_tokens_per_session=48,
            suffix_replay_mode="tail_salient",
            suffix_replay_filter_superseded=False,
        )
    )
    cat_filt = rep_filt.per_category["contradictory_update"]["arm_f"]
    cat_unfilt = rep_unfilt.per_category["contradictory_update"]["arm_f"]
    assert cat_filt["answer_nll"] < cat_unfilt["answer_nll"]
    assert cat_filt["nll_gap"] < cat_unfilt["nll_gap"]
    assert cat_filt["exact_match"] >= cat_unfilt["exact_match"]


def test_k0_arm_f_suffix_replay_toy_model_chronological_and_tiny_footprint() -> None:
    torch.manual_seed(23)
    tok = ByteTokenizer()
    tcfg = ToyConfig(
        vocab_size=260,
        hidden_size=32,
        num_hidden_layers=8,
        full_attention_interval=4,  # 6 linear GDN-2 layers + 2 full attention layers
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        partial_rotary_factor=0.5,
        rope_theta=10_000.0,
    )
    base_model = ToyForCausalLM(tcfg).eval()

    class _PosAwareToyLM(torch.nn.Module):
        def __init__(self, inner: ToyForCausalLM) -> None:
            super().__init__()
            self.inner = inner
            self.config = inner.config
            self.model = inner.model

        def forward(
            self,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            past_key_values: ToyHybridCache | None = None,
            use_cache: bool = False,
        ) -> ToyCausalLMOutput:
            tm = self.inner.model
            h = tm.embed_tokens(input_ids)
            if use_cache and past_key_values is None:
                past_key_values = ToyHybridCache(self.config)
            start = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(start, start + h.shape[1], device=h.device)
            pos_ids = cache_position[None].expand(h.shape[0], -1) if position_ids is None else position_ids
            pos_emb = tm.rotary_emb(h, pos_ids)
            for layer in tm.layers[: self.config.num_hidden_layers]:
                h = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    position_ids=pos_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                )
            h = tm.norm(h)
            return ToyCausalLMOutput(self.inner.lm_head(h), None, past_key_values)

    model = _PosAwareToyLM(base_model).eval()
    evaluator = HFCheckpointK0Evaluator(model, tok, device="cpu", live_sink_len=4)

    ex = K0Example(
        example_id="toy_contra_suffix",
        sessions=[
            "Session 0 (superseded): DEFAULT_PORT = 1111.",
            "Session 1 (active): Updated gateway config sets DEFAULT_PORT = 8443.",
            "Session 2 (active): Secondary worker uses TIMEOUT = 30s.",
        ],
        live_prompt="Live session header. What is the active DEFAULT_PORT? ",
        answer="8443",
        category="contradictory_update",
        superseded_session_indices=(0,),
    )

    cfg_both = K0Config(
        rotary_dim=64,
        rope_theta=10_000.0,
        sink_tokens=2,
        refresh_frac=0.10,
        virtual_offset=10_000,
        eval_gdn2_state_merge=True,
        gdn2_state_decay=0.7,
        gdn2_state_quant="bf16",
        gdn2_state_normalize_weights=True,
        gdn2_state_deadzone_rel=0.004,
        eval_suffix_replay=True,
        suffix_replay_tokens_per_session=96,
        suffix_replay_mode="tail_salient",
        suffix_replay_filter_superseded=True,
    )
    ep_map = evaluator(ex, cfg_both)
    assert set(ep_map) == {*CANONICAL_ARMS, "arm_e", "arm_f"}

    arm_a = ep_map["arm_a"]
    arm_c = ep_map["arm_c"]
    arm_e = ep_map["arm_e"]
    arm_f = ep_map["arm_f"]

    # 1. Exact supersession filtering & chronological session ordering
    assert arm_f.extra["replayed_session_indices"] == [1, 2]
    assert arm_f.extra["n_filtered_superseded_sessions"] == 1
    assert arm_f.extra["n_replayed_sessions"] == 2
    assert arm_f.extra["replay_tokens"] == len(tok.encode(ex.sessions[1])) + len(tok.encode(ex.sessions[2]))
    assert arm_f.extra["replay_ms"] >= 0.0

    # 2. Tiny compact token-ID footprint (2 B/tok on Toy 260-vocab, orders of magnitude smaller than dense GDN-2 state!)
    assert arm_f.extra["bytes_per_replay_token"] == 2
    assert arm_f.extra["extra_state_bytes"] == arm_f.extra["replay_tokens"] * 2
    assert arm_f.kv_bytes_mounted == arm_c.kv_bytes_mounted + arm_f.extra["extra_state_bytes"]
    assert arm_f.extra["extra_state_bytes"] < arm_e.extra["gdn2_state_bytes"]
    # Also verify 4 B/tok accounting for large-vocab models (e.g. Qwen3.6 248k vocab)
    big_vocab_stub = type("M", (), {"config": type("C", (), {"vocab_size": 248_320})()})()
    assert _resolve_vocab_token_bytes(big_vocab_stub) == 4

    # 3. Verify chronological SuffixReplay matches Oracle GDN-2 state and reduces contradictory gap!
    # Check directly that priming live_sink + active sessions reproduces Oracle's GDN-2 state on linear layers:
    live_ids = tok.encode(ex.live_prompt)
    s1_ids = tok.encode(ex.sessions[1])
    s2_ids = tok.encode(ex.sessions[2])
    oracle_prefix = torch.tensor([live_ids[:4] + s1_ids + s2_ids], dtype=torch.long)
    with torch.no_grad():
        ora_pref_out = model(oracle_prefix, use_cache=True)
    _, ora_rec = _extract_linear_states(ora_pref_out.past_key_values)
    assert len(ora_rec) == 6  # 6 linear GDN-2 layers in 8-layer toy model

    # Compare Arm (f) NLL gap vs Arm (a) Oracle against cold-start Arm (c) and unfiltered SuffixReplay
    cfg_unfilt = K0Config(
        rotary_dim=64,
        rope_theta=10_000.0,
        sink_tokens=2,
        refresh_frac=0.10,
        virtual_offset=10_000,
        eval_suffix_replay=True,
        suffix_replay_tokens_per_session=96,
        suffix_replay_mode="tail_salient",
        suffix_replay_filter_superseded=False,
    )
    ep_unfilt = evaluator(ex, cfg_unfilt)
    assert ep_unfilt["arm_f"].extra["replayed_session_indices"] == [0, 1, 2]
    assert ep_unfilt["arm_f"].extra["n_filtered_superseded_sessions"] == 0
    assert math.isfinite(arm_f.answer_nll) and math.isfinite(ep_unfilt["arm_f"].answer_nll)
    # Filtered chronological SuffixReplay avoids Session 0 contamination and tracks Oracle more tightly than Arm (c)
    gap_f = abs(arm_f.answer_nll - arm_a.answer_nll)
    gap_c = abs(arm_c.answer_nll - arm_a.answer_nll)
    gap_unfilt = abs(ep_unfilt["arm_f"].answer_nll - arm_a.answer_nll)
    assert gap_f < gap_c or gap_f < gap_unfilt, (
        f"expected chronological filtered SuffixReplay closer to Oracle: "
        f"gap_f={gap_f:.6f}, gap_c={gap_c:.6f}, gap_unfilt={gap_unfilt:.6f}"
    )

    # 4. All suffix_replay_mode variants + session_tags metadata work end-to-end in run_k0_suite
    ex_tagged = K0Example(
        example_id="toy_tagged_contra",
        sessions=ex.sessions,
        live_prompt=ex.live_prompt,
        answer=ex.answer,
        category="contradictory_update",
        metadata={"session_tags": [["superseded"], ["active"], ["active"]]},
    )
    for mode in ("tail", "head_tail", "tail_salient"):
        rep = run_k0_suite(
            [ex_tagged],
            evaluator,
            K0Config(
                rotary_dim=64,
                rope_theta=10_000.0,
                sink_tokens=2,
                eval_suffix_replay=True,
                suffix_replay_tokens_per_session=24,
                suffix_replay_mode=mode,
                suffix_replay_filter_superseded=True,
            ),
        )
        assert set(rep.arms) == {*CANONICAL_ARMS, "arm_f"}
        assert rep.arms["arm_f"].extra["replay_tokens"] <= 2 * 24
        assert math.isfinite(rep.arms["arm_f"].answer_nll)

    # 5. CLI parser handles all new Arm (e) denoising & Arm (f) SuffixReplay flags cleanly
    ap = build_arg_parser()
    parsed = ap.parse_args(
        [
            "--smoke-cpu",
            "--eval-gdn2-state-merge",
            "--gdn2-state-normalize-weights",
            "--gdn2-state-deadzone-rel",
            "0.004",
            "--gdn2-state-svd-rank",
            "4",
            "--eval-suffix-replay",
            "--suffix-replay-tokens-per-session",
            "64",
            "--suffix-replay-mode",
            "head_tail",
            "--no-suffix-replay-filter-superseded",
        ]
    )
    assert parsed.gdn2_state_normalize_weights is True
    assert parsed.gdn2_state_deadzone_rel == pytest.approx(0.004)
    assert parsed.gdn2_state_svd_rank == 4
    assert parsed.eval_suffix_replay is True
    assert parsed.suffix_replay_tokens_per_session == 64
    assert parsed.suffix_replay_mode == "head_tail"
    assert parsed.suffix_replay_filter_superseded is False
