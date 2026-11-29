"""CPU unit tests for calibrated cluster-centroid `WISE` scope prototypes in `MoE-Engram`."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import qloop.memory as qmem
import qloop.memory.engram as qengram
from qloop.memory import (
    AnchoredMoEEngramBank,
    EngramConfig,
    ZipfianTieredMoEEngram,
    build_cluster_scope_prototypes,
    calibrate_scope_threshold,
)


def _toy_config(**overrides: object) -> EngramConfig:
    base: dict[str, object] = {
        "d_model": 64,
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


def _activate_layer_weights(layer: ZipfianTieredMoEEngram, *, scale: float = 1.0, gamma_val: float = 1.0) -> None:
    gen = torch.Generator(device="cpu").manual_seed(777 + layer.anchor_layer)
    with torch.no_grad():
        if layer.tier1 is not None:
            layer.tier1.tier1a_embed.weight.normal_(0.0, scale, generator=gen)
            layer.tier1.tier1b_embed.weight.normal_(0.0, scale, generator=gen)
        layer.conv1d.weight.normal_(0.0, scale, generator=gen)
        layer.gamma.fill_(gamma_val)


def _activate_bank_weights(bank: AnchoredMoEEngramBank, *, scale: float = 1.0, gamma_val: float = 1.0) -> None:
    gen = torch.Generator(device="cpu").manual_seed(888)
    with torch.no_grad():
        bank.tier1.tier1a_embed.weight.normal_(0.0, scale, generator=gen)
        bank.tier1.tier1b_embed.weight.normal_(0.0, scale, generator=gen)
        for lyr in bank.anchor_layers:
            _activate_layer_weights(bank.anchor(lyr), scale=scale, gamma_val=gamma_val)


def _sample_multi_cluster_subspaces(
    *,
    d_model: int = 64,
    num_clusters: int = 8,
    tokens_per_cluster: int = 24,
    noise_std: float = 0.08,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `num_clusters` orthogonal in-domain clusters in `[:d_model//2]` and orthogonal OOD in `[d_model//2:]`."""
    half = d_model // 2
    assert num_clusters <= half
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Orthogonal cluster centers strictly inside the first half of coordinates
    centers = torch.zeros((num_clusters, d_model), dtype=torch.float32)
    q_in, _ = torch.linalg.qr(torch.randn((half, num_clusters), generator=gen))
    centers[:, :half] = q_in.T  # [num_clusters, half], pairwise orthogonal unit vectors

    # Sample in-domain tokens around each cluster center (confined to the in-domain subspace)
    in_chunks: list[torch.Tensor] = []
    for c_idx in range(num_clusters):
        noise = torch.zeros((tokens_per_cluster, d_model), dtype=torch.float32)
        noise[:, :half] = torch.randn((tokens_per_cluster, half), generator=gen) * noise_std
        scale = 1.5 + torch.rand((tokens_per_cluster, 1), generator=gen) * 2.5
        in_chunks.append((centers[c_idx].unsqueeze(0) + noise) * scale)
    in_flat = torch.cat(in_chunks, dim=0)
    perm = torch.randperm(in_flat.shape[0], generator=gen)
    in_flat = in_flat[perm]

    # Sample out-of-domain tokens strictly in the orthogonal complement `[half:]`
    out_flat = torch.zeros_like(in_flat)
    out_flat[:, half:] = torch.randn((in_flat.shape[0], d_model - half), generator=gen) * 3.0
    return centers, in_flat, out_flat


def test_multi_cluster_wise_fixes_single_mean_over_gating_and_zeros_ood():
    d_model = 64
    num_clusters = 8
    centers, in_cal_flat, out_cal_flat = _sample_multi_cluster_subspaces(
        d_model=d_model, num_clusters=num_clusters, tokens_per_cluster=24, noise_std=0.07, seed=101
    )
    _, _, out_eval_flat = _sample_multi_cluster_subspaces(
        d_model=d_model, num_clusters=num_clusters, tokens_per_cluster=20, noise_std=0.07, seed=202
    )
    # Re-generate eval around the exact same `centers` so eval tests held-out draws from the same task clusters
    gen_eval = torch.Generator(device="cpu").manual_seed(303)
    half = d_model // 2
    in_eval_chunks: list[torch.Tensor] = []
    for c_idx in range(num_clusters):
        noise = torch.zeros((20, d_model), dtype=torch.float32)
        noise[:, :half] = torch.randn((20, half), generator=gen_eval) * 0.07
        in_eval_chunks.append((centers[c_idx].unsqueeze(0) + noise) * 2.5)
    in_eval = torch.cat(in_eval_chunks, dim=0).view(4, 40, d_model)
    out_eval = out_eval_flat.view(4, 40, d_model)
    in_cal = in_cal_flat.view(4, 48, d_model)
    out_cal = out_cal_flat.view(4, 48, d_model)

    # Confirm the live 35B failure mode: a single whole-document mean has < 0.5 cosine with every cluster!
    single_mean = F.normalize(in_cal_flat.mean(dim=0, keepdim=True), dim=-1)
    mean_cos_to_clusters = (centers @ single_mean.T).squeeze(-1)
    assert float(mean_cos_to_clusters.max().item()) < 0.5, (
        f"expected single mean cosine < 0.5, got {mean_cos_to_clusters.tolist()}"
    )
    in_eval_u = F.normalize(in_eval.reshape(-1, d_model), dim=-1)
    single_mean_pass_at_085 = float(((in_eval_u @ single_mean.T).squeeze(-1) >= 0.85).float().mean().item())
    assert single_mean_pass_at_085 < 0.05

    # Standalone single-anchor `ZipfianTieredMoEEngram`: cluster prototypes + calibrated threshold
    cfg = _toy_config(d_model=d_model, scope_threshold=0.85)
    layer = ZipfianTieredMoEEngram(cfg, anchor_layer=15, own_tier1=True)
    _activate_layer_weights(layer, scale=1.0, gamma_val=1.0)
    layer.eval()

    protos = layer.register_scope_clusters(in_cal, num_clusters=num_clusters, max_iters=12, seed=0, replace=True)
    assert protos.shape == (num_clusters, d_model)
    assert protos.dtype == torch.float32
    assert torch.allclose(protos.norm(dim=-1), torch.ones(num_clusters), atol=1e-5)

    cal = calibrate_scope_threshold(in_cal, out_cal, protos, target_recall=0.95)
    expected_keys = {
        "recommended_threshold",
        "in_domain_pass_rate",
        "out_domain_reject_rate",
        "in_p05",
        "out_p95",
        "in_median",
        "out_median",
    }
    assert set(cal.keys()) == expected_keys
    assert all(isinstance(v, float) and math.isfinite(v) for v in cal.values())
    assert 0.35 <= cal["recommended_threshold"] <= 0.85
    assert cal["in_domain_pass_rate"] >= 0.95
    assert cal["out_domain_reject_rate"] == 1.0
    assert cal["in_p05"] > cal["out_p95"]

    layer.config.scope_threshold = cal["recommended_threshold"]
    ids = torch.randint(0, 1000, (4, 40), dtype=torch.long)

    delta_in, aux_in = layer(in_eval, input_ids=ids, return_aux=True)
    delta_out, aux_out = layer(out_eval, input_ids=ids, return_aux=True)

    in_pass_rate = float(aux_in.in_scope_mask.float().mean().item())
    assert in_pass_rate >= 0.95, f"expected >= 95% in-domain pass-through, got {in_pass_rate:.4f}"
    assert float(delta_in[aux_in.in_scope_mask].norm(dim=-1).min().item()) > 0.0

    # Orthogonal out-of-domain tokens MUST receive exact 0.0 (`torch.equal`) residual output!
    assert torch.equal(delta_out, torch.zeros_like(out_eval))
    assert bool((~aux_out.in_scope_mask).all())

    # Verify the same end-to-end flow through `AnchoredMoEEngramBank.register_scope_clusters`
    bank_cfg = _toy_config(d_model=d_model, scope_threshold=cal["recommended_threshold"])
    bank = AnchoredMoEEngramBank(bank_cfg)
    _activate_bank_weights(bank, scale=1.0, gamma_val=1.0)
    bank.eval()

    bank_protos = bank.register_scope_clusters(15, in_cal, num_clusters=num_clusters, max_iters=12, seed=0)
    assert torch.equal(bank_protos, protos)
    bank_delta_in, bank_aux_in = bank(15, in_eval, input_ids=ids, return_aux=True)
    bank_delta_out, bank_aux_out = bank(15, out_eval, input_ids=ids, return_aux=True)
    assert float(bank_aux_in.in_scope_mask.float().mean().item()) >= 0.95
    assert float(bank_delta_in[bank_aux_in.in_scope_mask].norm(dim=-1).min().item()) > 0.0
    assert torch.equal(bank_delta_out, torch.zeros_like(out_eval))
    assert bool((~bank_aux_out.in_scope_mask).all())


def test_build_cluster_scope_prototypes_determinism_dtypes_and_3d_parity():
    torch.manual_seed(11)
    h_3d = torch.randn(3, 20, 48, dtype=torch.float32, requires_grad=True)
    h_2d = h_3d.detach().reshape(-1, 48)

    p1 = build_cluster_scope_prototypes(h_3d, num_clusters=6, max_iters=12, seed=7)
    p2 = build_cluster_scope_prototypes(h_3d, num_clusters=6, max_iters=12, seed=7)
    p_from_2d = build_cluster_scope_prototypes(h_2d, num_clusters=6, max_iters=12, seed=7)

    assert not p1.requires_grad
    assert p1.shape == (6, 48)
    assert p1.dtype == torch.float32
    assert torch.isfinite(p1).all()
    assert torch.allclose(p1.norm(dim=-1), torch.ones(6), atol=1e-5)
    assert torch.equal(p1, p2)
    assert torch.equal(p1, p_from_2d)

    # Negative and large seeds map cleanly modulo `valid_n` and remain deterministic
    p_neg_a = build_cluster_scope_prototypes(h_2d, num_clusters=6, seed=-5)
    p_neg_b = build_cluster_scope_prototypes(h_2d, num_clusters=6, seed=-5)
    assert torch.equal(p_neg_a, p_neg_b)

    # Works seamlessly on bf16 / fp64 inputs and returns float32 unit prototypes
    for dt in (torch.bfloat16, torch.float64):
        p_dt = build_cluster_scope_prototypes(h_2d.to(dtype=dt), num_clusters=5, seed=0)
        assert p_dt.shape == (5, 48)
        assert p_dt.dtype == torch.float32
        assert torch.allclose(p_dt.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_build_cluster_scope_prototypes_edge_cases():
    d = 32
    # Empty tensors (2D & 3D)
    empty_2d = build_cluster_scope_prototypes(torch.empty((0, d), dtype=torch.float32), num_clusters=8)
    assert empty_2d.shape == (0, d) and empty_2d.dtype == torch.float32
    empty_3d = build_cluster_scope_prototypes(torch.empty((2, 0, d), dtype=torch.bfloat16), num_clusters=8)
    assert empty_3d.shape == (0, d) and empty_3d.dtype == torch.float32

    # All-zero / sub-1e-12 / NaN / Inf rows -> empty (0, D)
    degenerate = torch.zeros((6, d), dtype=torch.float32)
    degenerate[1, 0] = 1e-14
    degenerate[2, 0] = float("nan")
    degenerate[3, 0] = float("inf")
    out_deg = build_cluster_scope_prototypes(degenerate, num_clusters=4)
    assert out_deg.shape == (0, d) and out_deg.dtype == torch.float32

    # Mixed valid + zero-norm rows with valid_n < num_clusters -> returns exact valid unit rows
    torch.manual_seed(22)
    mixed = torch.zeros((7, d), dtype=torch.float32)
    mixed[1] = torch.randn(d) * 5.0
    mixed[4] = torch.randn(d) * 0.2
    mixed[6] = torch.randn(d) * 10.0
    out_small = build_cluster_scope_prototypes(mixed, num_clusters=8)
    expected_small = F.normalize(mixed[[1, 4, 6]], dim=-1)
    assert out_small.shape == (3, d)
    assert torch.allclose(out_small, expected_small, atol=1e-6)

    # Duplicate + antipodal vectors (forces empty-cluster / zero-norm centroid re-seeding without NaN)
    base_a = F.normalize(torch.ones((1, d)), dim=-1)
    base_b = -base_a
    dup_anti = torch.cat([base_a.repeat(8, 1), base_b.repeat(8, 1)], dim=0)
    out_reseed = build_cluster_scope_prototypes(dup_anti, num_clusters=6, max_iters=12, seed=0)
    assert out_reseed.shape == (6, d)
    assert torch.isfinite(out_reseed).all()
    assert torch.allclose(out_reseed.norm(dim=-1), torch.ones(6), atol=1e-5)

    # `max_iters=0` returns deterministic farthest-point centroids directly
    p_iter0 = build_cluster_scope_prototypes(torch.randn(20, d), num_clusters=4, max_iters=0, seed=3)
    assert p_iter0.shape == (4, d)
    assert torch.allclose(p_iter0.norm(dim=-1), torch.ones(4), atol=1e-5)

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError, match="num_clusters"):
        build_cluster_scope_prototypes(torch.randn(10, d), num_clusters=0)
    with pytest.raises(ValueError, match="num_clusters"):
        build_cluster_scope_prototypes(torch.randn(10, d), num_clusters=-2)
    with pytest.raises(ValueError, match="max_iters"):
        build_cluster_scope_prototypes(torch.randn(10, d), max_iters=-1)
    with pytest.raises(ValueError, match="2D"):
        build_cluster_scope_prototypes(torch.randn(d))
    with pytest.raises(ValueError, match="2D"):
        build_cluster_scope_prototypes(torch.randn(1, 2, 3, d))


def test_calibrate_scope_threshold_cases_and_validation():
    d = 32
    proto = torch.zeros((1, d), dtype=torch.float32)
    proto[0, 0] = 1.0

    # Helper creating unit vectors with exact cosine `c` against `e_0`
    def _vecs_with_cos(cos_vals: list[float]) -> torch.Tensor:
        out = torch.zeros((len(cos_vals), d), dtype=torch.float32)
        for i, c in enumerate(cos_vals):
            out[i, 0] = c
            out[i, 1] = math.sqrt(max(0.0, 1.0 - c * c))
        return out

    # 1. Clean separation: q_in ~ 0.80, q_out ~ 0.20 -> midpoint ~ 0.50
    in_sep = _vecs_with_cos([0.80 + 0.001 * i for i in range(100)])
    out_sep = _vecs_with_cos([0.05 + 0.0015 * i for i in range(100)])
    res_sep = calibrate_scope_threshold(in_sep, out_sep, proto, target_recall=0.95)
    assert 0.45 <= res_sep["recommended_threshold"] <= 0.55
    assert res_sep["in_domain_pass_rate"] == 1.0
    assert res_sep["out_domain_reject_rate"] == 1.0

    # 2. Overlapping distributions (`q_out >= q_in`): falls back to `q_in` (not pushed above `q_in`)
    in_ov = _vecs_with_cos([0.55 + 0.002 * i for i in range(100)])
    out_ov = _vecs_with_cos([0.50 + 0.003 * i for i in range(100)])
    res_ov = calibrate_scope_threshold(in_ov, out_ov, proto.squeeze(0), target_recall=0.95)
    assert math.isclose(res_ov["recommended_threshold"], res_ov["in_p05"], rel_tol=1e-5, abs_tol=1e-5)
    assert res_ov["in_domain_pass_rate"] >= 0.95

    # 3. Lower and upper clamping (`[min_threshold, max_threshold]`)
    in_low = _vecs_with_cos([0.25] * 20)
    out_low = _vecs_with_cos([0.0] * 20)
    res_low = calibrate_scope_threshold(in_low, out_low, proto, min_threshold=0.35, max_threshold=0.85)
    assert math.isclose(res_low["recommended_threshold"], 0.35, abs_tol=1e-6)

    in_high = _vecs_with_cos([0.98] * 20)
    out_high = _vecs_with_cos([0.92] * 20)
    res_high = calibrate_scope_threshold(in_high, out_high, proto, min_threshold=0.35, max_threshold=0.85)
    assert math.isclose(res_high["recommended_threshold"], 0.85, abs_tol=1e-6)

    # 4. Zero-norm padded rows are filtered cleanly
    in_padded = torch.cat([in_sep, torch.zeros((10, d))], dim=0)
    out_padded = torch.cat([out_sep, torch.zeros((10, d))], dim=0)
    res_pad = calibrate_scope_threshold(in_padded, out_padded, proto)
    assert math.isclose(res_pad["recommended_threshold"], res_sep["recommended_threshold"], abs_tol=1e-6)

    # 5. Validation errors
    with pytest.raises(ValueError, match="target_recall"):
        calibrate_scope_threshold(in_sep, out_sep, proto, target_recall=1.5)
    with pytest.raises(ValueError, match="min_threshold"):
        calibrate_scope_threshold(in_sep, out_sep, proto, min_threshold=0.8, max_threshold=0.4)
    with pytest.raises(ValueError, match="prototypes"):
        calibrate_scope_threshold(in_sep, out_sep, torch.zeros((0, d)))
    with pytest.raises(ValueError, match="in_domain_hidden"):
        calibrate_scope_threshold(torch.zeros((5, d)), out_sep, proto)
    with pytest.raises(ValueError, match="out_domain_hidden"):
        calibrate_scope_threshold(in_sep, torch.zeros((5, d)), proto)
    with pytest.raises(ValueError, match="match prototypes dim"):
        calibrate_scope_threshold(torch.randn(4, d + 1), out_sep, proto)


def test_register_scope_clusters_append_replace_and_snapshot_restore_roundtrip():
    d_model = 64
    cfg = _toy_config(d_model=d_model, anchor_layers=(15, 19), scope_threshold=0.5)
    bank = AnchoredMoEEngramBank(cfg)
    _activate_bank_weights(bank, scale=0.8, gamma_val=0.7)
    bank.eval()

    _, h_task_a, h_ood = _sample_multi_cluster_subspaces(
        d_model=d_model, num_clusters=6, tokens_per_cluster=16, noise_std=0.05, seed=55
    )
    _, h_task_b, _ = _sample_multi_cluster_subspaces(
        d_model=d_model, num_clusters=4, tokens_per_cluster=16, noise_std=0.05, seed=66
    )

    # Register 6 clusters on L15, then append 4 more (`replace=False`) -> 10 prototypes
    p_a = bank.register_scope_clusters(15, h_task_a, num_clusters=6, seed=0, replace=True)
    assert p_a.shape == (6, d_model)
    p_ab = bank.register_scope_clusters(15, h_task_b, num_clusters=4, seed=1, replace=False)
    assert p_ab.shape == (10, d_model)
    assert torch.equal(p_ab[:6], p_a)

    # Also register 4 clusters on L19
    p_19 = bank.register_scope_clusters(19, h_task_b, num_clusters=4, seed=2, replace=True)
    assert p_19.shape == (4, d_model)

    # Wrong feature dimension raises ValueError
    with pytest.raises(ValueError, match="d_model"):
        bank.register_scope_clusters(15, torch.randn(10, d_model + 4))

    ids = torch.randint(0, 500, (2, 12), dtype=torch.long)
    h_in = h_task_a[:24].view(2, 12, d_model)
    h_out = h_ood[:24].view(2, 12, d_model)

    out15_ref = bank(15, h_in, input_ids=ids).clone()
    out15_ood_ref = bank(15, h_out, input_ids=ids).clone()
    assert float(out15_ref.abs().max().item()) > 0.0
    assert torch.equal(out15_ood_ref, torch.zeros_like(h_out))

    # Full `snapshot_slots` -> mutate/replace prototypes & weights -> `restore_slots` bit-exact round-trip
    snap = bank.snapshot_slots(include_tier1=True, include_scope=True)
    proto15_saved = bank.anchor(15).scope_prototypes.clone()
    proto19_saved = bank.anchor(19).scope_prototypes.clone()

    bank.register_scope_clusters(15, h_ood, num_clusters=3, seed=9, replace=True)
    bank.clear_scope_prototypes(19)
    assert bank.anchor(15).scope_prototypes.shape == (3, d_model)
    assert bank.anchor(19).scope_prototypes.shape == (0, d_model)
    assert torch.equal(bank(15, h_in, input_ids=ids), torch.zeros_like(h_in))

    bank.restore_slots(snap)
    assert torch.equal(bank.anchor(15).scope_prototypes, proto15_saved)
    assert torch.equal(bank.anchor(19).scope_prototypes, proto19_saved)
    assert torch.equal(bank(15, h_in, input_ids=ids), out15_ref)
    assert torch.equal(bank(15, h_out, input_ids=ids), torch.zeros_like(h_out))

    # `state_dict` / `load_state_dict` round-trip also preserves dynamic cluster prototype count
    sd = {k: v.clone() for k, v in bank.state_dict().items()}
    reloaded = AnchoredMoEEngramBank(cfg)
    reloaded.load_state_dict(sd)
    reloaded.eval()
    assert torch.equal(reloaded.anchor(15).scope_prototypes, proto15_saved)
    assert torch.equal(reloaded(15, h_in, input_ids=ids), out15_ref)
    assert torch.equal(reloaded(15, h_out, input_ids=ids), torch.zeros_like(h_out))


def test_public_exports_and_default_config_preserved():
    assert "build_cluster_scope_prototypes" in qengram.__all__
    assert "calibrate_scope_threshold" in qengram.__all__
    assert "build_cluster_scope_prototypes" in qmem.__all__
    assert "calibrate_scope_threshold" in qmem.__all__
    assert qmem.build_cluster_scope_prototypes is build_cluster_scope_prototypes
    assert qmem.calibrate_scope_threshold is calibrate_scope_threshold
    # Default `EngramConfig.scope_threshold` preserved untouched
    assert EngramConfig().scope_threshold == 0.65
