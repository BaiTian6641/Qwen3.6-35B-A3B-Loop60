"""Wave 2.3 tests: D-LSA `sm_120` split Triton kernels, pair-union packing, LSE merge, and safe Ring SDPA."""
from __future__ import annotations

import contextlib
import math
from typing import Any, ClassVar

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from qloop.model import lsa as lsa_mod
from qloop.model.lsa import (
    LSAConfig,
    LSAIndexer,
    _build_pair_union_mem_table,
    _build_sparse_mem_table,
    _compute_sparse_valid_lens,
    _dense_lower_right_causal_attention,
    _exact_lse_merge,
    _probe_cudnn_ring_sdpa_mode,
    _public_cudnn_sdpa_context,
    _RingLowerRightCausalFlashAttn,
    _should_use_w2_dlsa_split,
    _supports_cudnn_ring_sdpa,
    _TritonSparseGatherAttnFn,
)


class _ZeroHostSyncGuard(TorchDispatchMode):
    """Fail if any ATen op triggers a GPU->CPU scalar sync or dynamic-shape nonzero."""

    FORBIDDEN_OPS: ClassVar[set[str]] = {
        "_local_scalar_dense",
        "item",
        "nonzero",
        "masked_select",
    }

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        op_name = getattr(getattr(func, "_schema", None), "name", str(func))
        short = op_name.split("::")[-1].split(".")[0]
        if short in self.FORBIDDEN_OPS:
            self.violations.append(op_name)
        return func(*args, **(kwargs or {}))


class _NoRawCudnnBackwardGuard(TorchDispatchMode):
    """Fail immediately before execution if private ATen cuDNN backward is ever dispatched."""

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        op_name = getattr(getattr(func, "_schema", None), "name", str(func))
        short = op_name.split("::")[-1].split(".")[0]
        if short == "_scaled_dot_product_cudnn_attention_backward":
            raise AssertionError(f"Forbidden unstable private ATen op dispatched: {op_name}")
        return func(*args, **(kwargs or {}))


def _forbid_raw_cudnn_aten_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Poison private ATen cuDNN ops so any direct Python invocation fails loudly instead of segfaulting."""

    def _forbid_fwd(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Forbidden direct call to torch.ops.aten._scaled_dot_product_cudnn_attention")

    def _forbid_bwd(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Forbidden direct call to torch.ops.aten._scaled_dot_product_cudnn_attention_backward")

    if hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", _forbid_fwd)
    if hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention_backward"):
        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention_backward", _forbid_bwd)


def _dense_sparse_gather_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mem_idx: torch.Tensor,
    *,
    q_base_pos: int,
    win: int,
    ns: int,
    scaling: float,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for `_TritonSparseGatherAttnFn` (window U sinks U mem_idx)."""
    b, g, _hg, tq, _dh = q.shape
    tk = k.shape[2]
    dev = q.device
    qf = q.float()
    kf = k.float()
    vf = v.float()

    qpos = torch.arange(q_base_pos, q_base_pos + tq, device=dev)
    kpos = torch.arange(tk, device=dev)
    win_lo = qpos - win + 1
    m_win = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] >= win_lo[:, None])
    ns_eff = min(ns, tk)
    m_sink = (kpos[None, :] < ns_eff) & (kpos[None, :] < win_lo[:, None]) & (kpos[None, :] <= qpos[:, None])
    allow = (m_win | m_sink)[None, None, :, :].expand(b, g, tq, tk).clone()

    if mem_idx.shape[-1] > 0:
        valid_b = (mem_idx >= 0) & (mem_idx < tk)
        safe_idx = torch.where(valid_b, mem_idx, torch.zeros_like(mem_idx)).long()
        allow.scatter_(-1, safe_idx, valid_b | allow.gather(-1, safe_idx))

    scores = torch.einsum("bghqd,bgkd->bghqk", qf, kf) * scaling
    mask_5d = allow[:, :, None, :, :]
    has_any = mask_5d.any(dim=-1, keepdim=True)
    scores_masked = torch.where(mask_5d, scores, torch.where(has_any, float("-inf"), 0.0))
    attn = torch.softmax(scores_masked, dim=-1)
    attn = torch.where(has_any, attn, torch.zeros_like(attn))
    out = torch.einsum("bghqk,bgkd->bghqd", attn, vf)
    return out.to(q.dtype)


def _dense_lower_right_causal_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    past_len: int,
    scale: float,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for lower-right causal attention (`Tk = past_len + Tq`)."""
    _b, h, tq, _dh = q.shape
    g, tk = k.shape[1], k.shape[2]
    assert tk == past_len + tq
    k_rep = k.repeat_interleave(h // g, dim=1) if g != h else k
    v_rep = v.repeat_interleave(h // g, dim=1) if g != h else v
    qpos = torch.arange(past_len, tk, device=q.device)
    kpos = torch.arange(tk, device=q.device)
    mask = kpos[None, :] <= qpos[:, None]
    scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k_rep.float()) * scale
    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", attn, v_rep.float())
    return out.to(q.dtype)


def _make_mock_flash_sdpa_ops(*, lse_4d: bool) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Create exact float32-backed CPU mocks for ATen FlashAttention2 forward & backward."""
    calls: list[dict[str, Any]] = []

    def _compute_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        scale: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _b, hq, tq, dh = q.shape
        hk, tk = k.shape[1], k.shape[2]
        if hk != hq:
            raise RuntimeError(f"FA2 mock requires expanded KV heads: got k.shape[1]={hk} != q.shape[1]={hq}")
        sc = float(dh ** -0.5) if scale is None else float(scale)
        scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * sc
        if is_causal:
            qi = torch.arange(tq, device=q.device)[:, None]
            ki = torch.arange(tk, device=q.device)[None, :]
            scores = scores.masked_fill(ki > qi, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        p = torch.exp(scores - lse.unsqueeze(-1))
        o = torch.einsum("bhqk,bhkd->bhqd", p, v.float()).to(q.dtype)
        return o, lse

    def _compute_bwd(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        is_causal: bool,
        scale: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _b, hq, tq, dh = q.shape
        hk, tk = k.shape[1], k.shape[2]
        if hk != hq:
            raise RuntimeError(f"FA2 mock bwd requires expanded KV heads: {hk} != {hq}")
        sc = float(dh ** -0.5) if scale is None else float(scale)
        lse_3d = lse.squeeze(-1) if lse.ndim == 4 else lse
        scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * sc
        if is_causal:
            qi = torch.arange(tq, device=q.device)[:, None]
            ki = torch.arange(tk, device=q.device)[None, :]
            scores = scores.masked_fill(ki > qi, float("-inf"))
        p = torch.exp(scores - lse_3d.unsqueeze(-1))
        if is_causal:
            qi = torch.arange(tq, device=q.device)[:, None]
            ki = torch.arange(tk, device=q.device)[None, :]
            p = torch.where(ki > qi, torch.zeros_like(p), p)
        delta = (out.float() * grad_out.float()).sum(dim=-1, keepdim=True)
        dp = torch.einsum("bhqd,bhkd->bhqk", grad_out.float(), v.float())
        ds = p * (dp - delta)
        dq = (torch.einsum("bhqk,bhkd->bhqd", ds, k.float()) * sc).to(q.dtype)
        dk = (torch.einsum("bhqk,bhqd->bhkd", ds, q.float()) * sc).to(k.dtype)
        dv = torch.einsum("bhqk,bhqd->bhkd", p, grad_out.float()).to(v.dtype)
        return dq, dk, dv

    def mock_fa_fwd(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        return_debug_mask: bool = False,
        *,
        scale: float | None = None,
    ) -> tuple[Any, ...]:
        assert dropout_p == 0.0 and not return_debug_mask
        calls.append({"op": "fa_fwd", "k_heads": int(key.shape[1]), "is_causal": bool(is_causal)})
        o, lse = _compute_fwd(query, key, value, is_causal, scale)
        if lse_4d:
            lse = lse.unsqueeze(-1).contiguous()
        seed = torch.zeros((), dtype=torch.int64, device=query.device)
        offset = torch.zeros((), dtype=torch.int64, device=query.device)
        return (o, lse, None, None, int(query.shape[2]), int(key.shape[2]), seed, offset, None)

    def mock_fa_bwd(
        grad_out: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor,
        logsumexp: torch.Tensor,
        cum_seq_q: Any,
        cum_seq_k: Any,
        max_q: int,
        max_k: int,
        dropout_p: float,
        is_causal: bool,
        philox_seed: Any,
        philox_offset: Any,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert cum_seq_q is None and cum_seq_k is None and dropout_p == 0.0
        assert max_q == int(query.shape[2]) and max_k == int(key.shape[2])
        assert (logsumexp.ndim == 4) == lse_4d
        calls.append({"op": "fa_bwd", "k_heads": int(key.shape[1]), "is_causal": bool(is_causal)})
        return _compute_bwd(grad_out, query, key, value, out, logsumexp, is_causal, scale)

    return mock_fa_fwd, mock_fa_bwd, calls


# ============================================================================ CPU unit tests


def test_exact_lse_merge_math_and_edge_cases() -> None:
    torch.manual_seed(2026)
    b, g, hg, tq, dh = 2, 2, 8, 17, 32
    k1_len, k2_len = 23, 19
    scale = dh ** -0.5

    q = torch.randn(b, g, hg, tq, dh)
    k1 = torch.randn(b, g, k1_len, dh)
    v1 = torch.randn(b, g, k1_len, dh)
    k2 = torch.randn(b, g, k2_len, dh)
    v2 = torch.randn(b, g, k2_len, dh)

    s1 = torch.einsum("bghqd,bgkd->bghqk", q, k1) * scale
    s2 = torch.einsum("bghqd,bgkd->bghqk", q, k2) * scale
    lse1 = torch.logsumexp(s1, dim=-1)
    lse2 = torch.logsumexp(s2, dim=-1)
    o1 = torch.einsum("bghqk,bgkd->bghqd", torch.softmax(s1, dim=-1), v1)
    o2 = torch.einsum("bghqk,bgkd->bghqd", torch.softmax(s2, dim=-1), v2)

    s_all = torch.cat([s1, s2], dim=-1)
    v_all = torch.cat([v1, v2], dim=2)
    lse_ref = torch.logsumexp(s_all, dim=-1)
    o_ref = torch.einsum("bghqk,bgkd->bghqd", torch.softmax(s_all, dim=-1), v_all)

    o_m, lse_m = _exact_lse_merge(o1, lse1, o2, lse2)
    assert torch.allclose(o_m, o_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_m, lse_ref, atol=1e-5, rtol=1e-5)

    # Edge cases: empty A, empty B, both empty, extreme LSE gap, bf16 preservation
    empty_lse = torch.full_like(lse1, -1e30)
    zero_o = torch.zeros_like(o1)
    o_only_a, lse_only_a = _exact_lse_merge(o1, lse1, zero_o, empty_lse)
    assert torch.allclose(o_only_a, o1, atol=1e-6)
    assert torch.allclose(lse_only_a, lse1, atol=1e-6)

    o_only_b, lse_only_b = _exact_lse_merge(zero_o, empty_lse, o2, lse2)
    assert torch.allclose(o_only_b, o2, atol=1e-6)
    assert torch.allclose(lse_only_b, lse2, atol=1e-6)

    o_empty, lse_empty = _exact_lse_merge(zero_o, empty_lse, zero_o, empty_lse)
    assert torch.isfinite(o_empty).all() and (o_empty == 0).all()
    assert torch.isfinite(lse_empty).all() and (lse_empty <= -1e29).all()

    o_ext, lse_ext = _exact_lse_merge(
        o1.bfloat16(), torch.full_like(lse1, 80.0), o2.bfloat16(), torch.full_like(lse2, -80.0)
    )
    assert o_ext.dtype == torch.bfloat16
    assert torch.isfinite(o_ext).all() and torch.isfinite(lse_ext).all()
    assert torch.allclose(o_ext.float(), o1.bfloat16().float(), atol=1e-3)


def test_compute_sparse_valid_lens_packing_holes_and_zero_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    tk = 100
    mc = torch.tensor(
        [
            [
                [
                    [5, 10, 20, -1, -1, -1],      # prefix-packed -> 3
                    [5, -1, 10, 12, -1, -1],      # interior -1 hole -> 4 (never drops 10 or 12!)
                    [-1, -1, -1, -1, -1, -1],     # empty -> 0
                    [0, 1, 2, 3, 4, 99],          # full -> 6
                    [7, 100, 105, 42, -5, -1],    # out-of-range >= tk + interior valid -> 4
                ]
            ]
        ],
        dtype=torch.int32,
    )

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() forbidden")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() forbidden")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            vl = _compute_sparse_valid_lens(mc, tk)
    assert guard.violations == []
    assert vl.dtype == torch.int32
    assert vl.shape == (1, 1, 5)
    assert vl[0, 0].tolist() == [3, 4, 0, 6, 4]

    # Empty L_PACK == 0 and empty TQ == 0
    vl_empty_l = _compute_sparse_valid_lens(torch.empty((2, 2, 7, 0), dtype=torch.int32), tk)
    assert vl_empty_l.shape == (2, 2, 7) and (vl_empty_l == 0).all()
    vl_empty_t = _compute_sparse_valid_lens(torch.empty((2, 2, 0, 8), dtype=torch.int32), tk)
    assert vl_empty_t.shape == (2, 2, 0)


def test_build_sparse_mem_table_packing_and_disjoint_invariants() -> None:
    torch.manual_seed(303)
    cfg = LSAConfig(
        mode="sparse",
        index_dim=16,
        rotary_dim=4,
        pool=2,
        block_size=16,
        avg_bucket_keys=4,
        max_bucket_keys=8,
        num_select=3,
        window=16,
        sinks=4,
        query_chunk=16,
        distill_weight=0.0,
    )
    b, g, hg, tk, dh = 1, 2, 4, 96, 16
    ix = LSAIndexer(g * hg, g, dh, cfg, layer_id=0)
    q = torch.randn(b, g * hg, tk, dh)
    k = torch.randn(b, g, tk, dh)
    qpos = torch.arange(tk)
    with torch.no_grad():
        index = ix.build(k)
        qz = ix.query_latent(q, pass_idx=1)
        mem = _build_sparse_mem_table(
            qz, qpos, index, ix, tk=tk, q_base_pos=0, cur_pass=1, record_tail_len=16, record_stats=False
        )
        vl = _compute_sparse_valid_lens(mem, tk)

    assert mem.dtype == torch.int32
    assert mem.shape[:3] == (b, g, tk)
    w = cfg.resolved_window()
    ns = min(cfg.sinks, tk)
    for bi in range(b):
        for gi in range(g):
            for ti in range(tk):
                row = mem[bi, gi, ti].tolist()
                vlen = int(vl[bi, gi, ti].item())
                # All entries >= vlen must be invalid
                assert all(x < 0 or x >= tk for x in row[vlen:])
                valid_keys = [x for x in row if 0 <= x < tk]
                # Strictly unique, sorted ascending, strictly disjoint from sinks (< ns) & window (>= ti - w + 1)
                assert valid_keys == sorted(set(valid_keys))
                win_lo = ti - w + 1
                assert all(ns <= x < win_lo for x in valid_keys)


@pytest.mark.parametrize("tq", [1, 2, 3, 17, 32])
def test_pair_union_mem_table_exactness_and_zero_sync(tq: int, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(100 + tq)
    b, g, l_pack, tk = 2, 2, 12, 80
    mc = torch.full((b, g, tq, l_pack), -1, dtype=torch.int32)

    for bi in range(b):
        for gi in range(g):
            for ti in range(tq):
                mode = (bi * 7 + gi * 3 + ti) % 5
                if mode == 0:
                    # Empty row
                    continue
                if mode == 1 and ti > 0:
                    # Identical keys to previous row (100% overlap!)
                    mc[bi, gi, ti] = mc[bi, gi, ti - 1]
                    continue
                n_k = int(torch.randint(1, l_pack + 1, (1,)).item())
                keys = torch.randperm(tk)[:n_k].to(torch.int32)
                if mode == 2 and n_k < l_pack:
                    # Unsorted with interior -1 hole!
                    mc[bi, gi, ti, : n_k // 2] = keys[: n_k // 2]
                    mc[bi, gi, ti, n_k // 2 + 1 : n_k + 1] = keys[n_k // 2 :]
                else:
                    mc[bi, gi, ti, :n_k] = keys.sort().values

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() forbidden")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() forbidden")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            u_packed, u_len = _build_pair_union_mem_table(mc, tk)
    assert guard.violations == []
    n_pairs = (tq + 1) // 2
    assert u_packed.shape == (b, g, n_pairs, 2 * l_pack)
    assert u_len.shape == (b, g, n_pairs) and u_len.dtype == torch.int32

    for bi in range(b):
        for gi in range(g):
            for pi in range(n_pairs):
                q0 = 2 * pi
                q1 = q0 + 1
                s0 = {int(x) for x in mc[bi, gi, q0].tolist() if 0 <= x < tk}
                s1 = {int(x) for x in mc[bi, gi, q1].tolist() if 0 <= x < tk} if q1 < tq else set()
                ul = int(u_len[bi, gi, pi].item())
                u_row = u_packed[bi, gi, pi].tolist()
                assert ul == len(s0 | s1)
                # Tightly packed: [0..ul-1] all valid & strictly ascending, [ul..] all -1
                assert all(x >= 0 for x in u_row[:ul])
                assert all(x == -1 for x in u_row[ul:])
                decoded_keys = [x >> 2 for x in u_row[:ul]]
                assert decoded_keys == sorted(s0 | s1)
                rec_s0 = {x >> 2 for x in u_row[:ul] if (x & 1) != 0}
                rec_s1 = {x >> 2 for x in u_row[:ul] if (x & 2) != 0}
                assert rec_s0 == s0
                assert rec_s1 == s1


def test_split_mode_env_toggle_and_decode_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QLOOP_W2_DLSA_SPLIT", raising=False)
    assert _should_use_w2_dlsa_split(1) is False
    assert _should_use_w2_dlsa_split(15) is False
    assert _should_use_w2_dlsa_split(16) is True
    assert _should_use_w2_dlsa_split(512) is True

    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "0")
    assert _should_use_w2_dlsa_split(1) is False
    assert _should_use_w2_dlsa_split(16) is False
    assert _should_use_w2_dlsa_split(512) is False

    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "1")
    assert _should_use_w2_dlsa_split(1) is False  # TQ==1 always keeps single-launch decode fast path
    assert _should_use_w2_dlsa_split(2) is True
    assert _should_use_w2_dlsa_split(17) is True


def test_split_ws_and_pair_union_algorithm_exact_parity_cpu() -> None:
    """Verify exact mathematical equivalence of split WS + 2Q pair-union fwd/bwd math vs dense reference."""
    torch.manual_seed(777)
    b, g, hg, tq, tk, dh = 1, 2, 8, 17, 64, 32
    q_base, win, ns = 40, 12, 4
    scale = dh ** -0.5

    q = torch.randn(b, g, hg, tq, dh)
    k = torch.randn(b, g, tk, dh)
    v = torch.randn(b, g, tk, dh)

    # Build synthetic disjoint bucket mem_idx with empty, partial, and overlapping consecutive rows
    mem = torch.full((b, g, tq, 10), -1, dtype=torch.int32)
    for bi in range(b):
        for gi in range(g):
            for ti in range(tq):
                win_lo = q_base + ti - win + 1
                if win_lo > ns and ti % 4 != 0:
                    cands = torch.arange(ns, win_lo, dtype=torch.int32)
                    pick = cands[::2][: min(6, len(cands[::2]))]
                    mem[bi, gi, ti, : len(pick)] = pick

    # Reference
    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    o_ref = _dense_sparse_gather_reference(q_ref, k_ref, v_ref, mem, q_base_pos=q_base, win=win, ns=ns, scaling=scale)
    grad_out = torch.randn_like(o_ref)
    o_ref.backward(grad_out)

    # Split WS forward + Pair-Union bucket forward + Exact LSE merge
    qpos = torch.arange(q_base, q_base + tq)
    kpos = torch.arange(tk)
    win_lo = qpos - win + 1
    m_ws = ((kpos[None, :] <= qpos[:, None]) & (kpos[None, :] >= win_lo[:, None])) | (
        (kpos[None, :] < ns) & (kpos[None, :] < win_lo[:, None]) & (kpos[None, :] <= qpos[:, None])
    )
    s_all = torch.einsum("bghqd,bgkd->bghqk", q, k) * scale
    s_ws = s_all.masked_fill(~m_ws[None, None, None], float("-inf"))
    lse_ws = torch.logsumexp(s_ws, dim=-1)
    o_ws = torch.einsum("bghqk,bgkd->bghqd", torch.softmax(s_ws, dim=-1), v)

    u_packed, u_len = _build_pair_union_mem_table(mem, tk)
    o_bkt = torch.zeros_like(o_ws)
    lse_bkt = torch.full_like(lse_ws, -1e30)
    for bi in range(b):
        for gi in range(g):
            for pi in range(u_len.shape[-1]):
                ul = int(u_len[bi, gi, pi].item())
                if ul == 0:
                    continue
                packed = u_packed[bi, gi, pi, :ul]
                kids = (packed >> 2).long()
                tags = packed & 3
                ku = k[bi, gi, kids]
                vu = v[bi, gi, kids]
                for sub, bit in ((0, 1), (1, 2)):
                    qi = 2 * pi + sub
                    if qi >= tq:
                        continue
                    valid_k = (tags & bit) != 0
                    if not bool(valid_k.any()):
                        continue
                    sc = torch.einsum("hd,kd->hk", q[bi, gi, :, qi], ku) * scale
                    sc = sc.masked_fill(~valid_k[None, :], float("-inf"))
                    lse_bkt[bi, gi, :, qi] = torch.logsumexp(sc, dim=-1)
                    o_bkt[bi, gi, :, qi] = torch.einsum("hk,kd->hd", torch.softmax(sc, dim=-1), vu)

    o_tot, lse_tot = _exact_lse_merge(o_ws, lse_ws, o_bkt, lse_bkt)
    assert torch.allclose(o_tot, o_ref, atol=1e-5, rtol=1e-5)

    # Split backward using LSE_tot & Delta_tot
    delta_tot = (o_tot * grad_out).sum(dim=-1)
    p_ws = torch.where(m_ws[None, None, None], torch.exp(s_all - lse_tot.unsqueeze(-1)), torch.zeros_like(s_all))
    dp_all = torch.einsum("bghqd,bgkd->bghqk", grad_out, v)
    ds_ws = torch.where(m_ws[None, None, None], p_ws * (dp_all - delta_tot.unsqueeze(-1)), torch.zeros_like(s_all))
    dq_tot = torch.einsum("bghqk,bgkd->bghqd", ds_ws, k) * scale
    dk_tot = torch.einsum("bghqk,bghqd->bgkd", ds_ws, q) * scale
    dv_tot = torch.einsum("bghqk,bghqd->bgkd", p_ws, grad_out)

    for bi in range(b):
        for gi in range(g):
            for pi in range(u_len.shape[-1]):
                ul = int(u_len[bi, gi, pi].item())
                if ul == 0:
                    continue
                packed = u_packed[bi, gi, pi, :ul]
                kids = (packed >> 2).long()
                tags = packed & 3
                ku = k[bi, gi, kids]
                vu = v[bi, gi, kids]
                for sub, bit in ((0, 1), (1, 2)):
                    qi = 2 * pi + sub
                    if qi >= tq:
                        continue
                    valid_k = (tags & bit) != 0
                    if not bool(valid_k.any()):
                        continue
                    sc = torch.einsum("hd,kd->hk", q[bi, gi, :, qi], ku) * scale
                    dp = torch.einsum("hd,kd->hk", grad_out[bi, gi, :, qi], vu)
                    p_b = torch.where(valid_k[None, :], torch.exp(sc - lse_tot[bi, gi, :, qi, None]), 0.0)
                    ds_b = torch.where(valid_k[None, :], p_b * (dp - delta_tot[bi, gi, :, qi, None]), 0.0)
                    dq_tot[bi, gi, :, qi] += torch.einsum("hk,kd->hd", ds_b, ku) * scale
                    dk_tot[bi, gi].index_add_(0, kids, torch.einsum("hk,hd->kd", ds_b, q[bi, gi, :, qi]) * scale)
                    dv_tot[bi, gi].index_add_(0, kids, torch.einsum("hk,hd->kd", p_b, grad_out[bi, gi, :, qi]))

    assert q_ref.grad is not None and k_ref.grad is not None and v_ref.grad is not None
    assert torch.allclose(dq_tot, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dk_tot, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dv_tot, v_ref.grad, atol=1e-5, rtol=1e-5)


def test_cudnn_ring_sdpa_probe_gates_and_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_raw_cudnn_aten_ops(monkeypatch)
    lsa_mod._CUDNN_RING_SDPA_CACHE.clear()
    # CPU device always returns False
    assert _supports_cudnn_ring_sdpa(torch.device("cpu"), torch.bfloat16, 256) is False

    # Env override "0" disables even on mocked sm_120 CUDA device
    fake_cuda_dev = type("_FakeDev", (), {"type": "cuda", "index": 0})()
    monkeypatch.setenv("QLOOP_W2_RING_CUDNN", "0")
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 256) is False

    # In auto mode, cc < (9, 0) (e.g. Ampere sm_80) returns False
    monkeypatch.setenv("QLOOP_W2_RING_CUDNN", "auto")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0))
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 256) is False

    # Disabled cudnn_sdp_enabled() returns False even on sm_120
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 256) is False

    # Invalid head dim (> 256, non-multiple of 8, or <= 0) or fp32 returns False
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.float32, 256) is False
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 264) is False
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 12) is False
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 0) is False

    # Probe uses ONLY safe public forward `sdpa_kernel([CUDNN_ATTENTION])` + `F.scaled_dot_product_attention`
    # and NEVER invokes raw ATen cuDNN forward/backward ops.
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        torch, "zeros", lambda shape, *a, device=None, **kw: orig_zeros(shape, *a, device="cpu", **kw)
    )
    kernel_calls: list[list[Any]] = []
    sdpa_calls: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def _mock_sdpa_kernel(backends: Any, **_kw: Any) -> Any:
        kernel_calls.append(list(backends))
        yield

    def _mock_sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Any = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
    ) -> torch.Tensor:
        sdpa_calls.append(
            {"q_shape": tuple(q.shape), "attn_mask": attn_mask, "dropout_p": dropout_p, "is_causal": is_causal}
        )
        assert k.shape == q.shape and v.shape == q.shape and scale is not None
        return orig_zeros(q.shape, dtype=q.dtype)

    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", _mock_sdpa_kernel)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _mock_sdpa)
    lsa_mod._CUDNN_RING_SDPA_CACHE.clear()
    with _NoRawCudnnBackwardGuard():
        mode1 = _probe_cudnn_ring_sdpa_mode(fake_cuda_dev, torch.bfloat16, 64)
    assert mode1 == "public_fwd"
    assert kernel_calls == [[torch.nn.attention.SDPBackend.CUDNN_ATTENTION]]
    assert len(sdpa_calls) == 1
    assert sdpa_calls[0]["is_causal"] is True and sdpa_calls[0]["attn_mask"] is None
    assert sdpa_calls[0]["dropout_p"] == 0.0
    # Second call hits cache with zero extra probe calls
    mode2 = _probe_cudnn_ring_sdpa_mode(fake_cuda_dev, torch.bfloat16, 64)
    assert mode2 == "public_fwd" and len(sdpa_calls) == 1 and len(kernel_calls) == 1

    # When public forward cuDNN SDPA raises RuntimeError, probe cleanly returns None and caches it
    def _boom_sdpa(*_a: Any, **_kw: Any) -> torch.Tensor:
        raise RuntimeError("No viable cuDNN kernel")

    monkeypatch.setattr(F, "scaled_dot_product_attention", _boom_sdpa)
    lsa_mod._CUDNN_RING_SDPA_CACHE.clear()
    assert _probe_cudnn_ring_sdpa_mode(fake_cuda_dev, torch.bfloat16, 64) is None
    assert _supports_cudnn_ring_sdpa(fake_cuda_dev, torch.bfloat16, 64) is False
    lsa_mod._CUDNN_RING_SDPA_CACHE.clear()


@pytest.mark.parametrize("lse_4d", [False, True])
def test_ring_lower_right_causal_cudnn_and_fallback_cpu_mock(
    lse_4d: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_RingLowerRightCausalFlashAttn` uses FA2 fwd+bwd (never raw ATen cuDNN) and safe public sdpa_kernel."""
    _forbid_raw_cudnn_aten_ops(monkeypatch)
    monkeypatch.setenv("QLOOP_W2_RING_CUDNN", "1")
    torch.manual_seed(404 + int(lse_4d))
    b, h, g, tq, past_len, dh = 2, 8, 2, 12, 20, 16
    tk = past_len + tq
    scale = dh ** -0.5

    q_ref = torch.randn(b, h, tq, dh, dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn(b, g, tk, dh, dtype=torch.float32, requires_grad=True)
    v_ref = torch.randn(b, g, tk, dh, dtype=torch.float32, requires_grad=True)
    out_ref = _dense_lower_right_causal_reference(q_ref, k_ref, v_ref, past_len=past_len, scale=scale)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    mock_fa_fwd, mock_fa_bwd, fa_calls = _make_mock_flash_sdpa_ops(lse_4d=lse_4d)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", mock_fa_fwd)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention_backward", mock_fa_bwd)

    q_f = q_ref.detach().clone().requires_grad_(True)
    k_f = k_ref.detach().clone().requires_grad_(True)
    v_f = v_ref.detach().clone().requires_grad_(True)
    with _NoRawCudnnBackwardGuard():
        out_f = _RingLowerRightCausalFlashAttn.apply(q_f, k_f, v_f, past_len, scale, 8)  # multi-chunk prefix!
        out_f.backward(grad_out)

    assert any(c["op"] == "fa_fwd" for c in fa_calls)
    assert any(c["op"] == "fa_bwd" for c in fa_calls)
    assert all(c["k_heads"] == (h // g) for c in fa_calls)
    assert torch.allclose(out_f, out_ref, atol=1e-5, rtol=1e-5)
    assert q_f.grad is not None and k_f.grad is not None and v_f.grad is not None
    assert torch.allclose(q_f.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_f.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_f.grad, v_ref.grad, atol=1e-5, rtol=1e-5)

    # Safe public `sdpa_kernel` context prefers cuDNN with full FA2/Efficient/Math fallback
    seen_ctx: list[tuple[list[Any], bool]] = []

    @contextlib.contextmanager
    def _record_sdpa_kernel(backends: Any, set_priority: bool = False) -> Any:
        seen_ctx.append((list(backends), bool(set_priority)))
        yield

    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", _record_sdpa_kernel)
    with _public_cudnn_sdpa_context():
        pass
    assert seen_ctx == [
        (
            [
                torch.nn.attention.SDPBackend.CUDNN_ATTENTION,
                torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
                torch.nn.attention.SDPBackend.MATH,
            ],
            True,
        )
    ]

    # `_dense_lower_right_causal_attention` parity in both grad and no_grad modes (past_len > 0 and past_len == 0)
    q_d = q_ref.detach().clone().requires_grad_(True)
    k_d = k_ref.detach().clone().requires_grad_(True)
    v_d = v_ref.detach().clone().requires_grad_(True)
    with _NoRawCudnnBackwardGuard():
        out_d, _ = _dense_lower_right_causal_attention(q_d, k_d, v_d, scaling=scale)
        out_d.transpose(1, 2).backward(grad_out)
    assert torch.allclose(out_d.transpose(1, 2), out_ref, atol=1e-5, rtol=1e-5)
    assert q_d.grad is not None and k_d.grad is not None and v_d.grad is not None
    assert torch.allclose(q_d.grad, q_ref.grad, atol=1e-5, rtol=1e-5)

    with torch.no_grad(), _NoRawCudnnBackwardGuard():
        out_ng, _ = _dense_lower_right_causal_attention(q_ref.detach(), k_ref.detach(), v_ref.detach(), scaling=scale)
        out_zero_past, _ = _dense_lower_right_causal_attention(
            q_ref.detach(), k_ref[:, :, past_len:].detach(), v_ref[:, :, past_len:].detach(), scaling=scale
        )
    assert torch.allclose(out_ng.transpose(1, 2), out_ref, atol=1e-5, rtol=1e-5)
    out_zero_ref = _dense_lower_right_causal_reference(
        q_ref.detach(), k_ref[:, :, past_len:].detach(), v_ref[:, :, past_len:].detach(), past_len=0, scale=scale
    )
    assert torch.allclose(out_zero_past.transpose(1, 2), out_zero_ref, atol=1e-5, rtol=1e-5)


# ============================================================================ CUDA / Triton sm_120 parity tests


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2.3 Triton D-LSA parity")
@pytest.mark.parametrize("tq", [1, 17, 128, 512])
@pytest.mark.parametrize("q_base_pos", [0, 256])
@pytest.mark.parametrize("has_buckets", [False, True])
def test_cuda_w2_dlsa_split_vs_legacy_and_ref_fwd_bwd(
    tq: int,
    q_base_pos: int,
    has_buckets: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact fwd + bwd (dQ, dK, dV) parity at Qwen3.6 geometry (HG=8, D_HEAD=256) across split, legacy, and ref."""
    torch.manual_seed(120 + tq + q_base_pos + int(has_buckets))
    b, g, hg, dh = 1, 2, 8, 256
    tk = q_base_pos + tq
    win = 128
    ns = min(32, tk)
    scaling = dh ** -0.5

    q_base_t = torch.randn(b, g, hg, tq, dh, device="cuda", dtype=torch.bfloat16)
    k_base_t = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)
    v_base_t = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)

    if has_buckets:
        cfg = LSAConfig(
            mode="sparse",
            index_dim=32,
            rotary_dim=64,
            pool=4,
            block_size=64,
            avg_bucket_keys=8,
            max_bucket_keys=32,
            num_select=8,
            window=win,
            sinks=ns,
            max_selected_keys=128,
            query_chunk=128,
        )
        ix = LSAIndexer(g * hg, g, dh, cfg, layer_id=0).cuda()
        qpos_all = torch.arange(q_base_pos, tk, device="cuda")
        with torch.no_grad():
            index = ix.build(k_base_t)
            qz_all = ix.query_latent(q_base_t.reshape(b, g * hg, tq, dh), pass_idx=1)
            mem_idx = _build_sparse_mem_table(
                qz_all,
                qpos_all,
                index,
                ix,
                tk=tk,
                q_base_pos=q_base_pos,
                cur_pass=1,
                record_tail_len=16,
                record_stats=False,
            )
    else:
        mem_idx = torch.empty((b, g, tq, 0), device="cuda", dtype=torch.int32)

    grad_out = torch.randn_like(q_base_t)

    # 1) Dense PyTorch reference
    q_ref = q_base_t.clone().requires_grad_(True)
    k_ref = k_base_t.clone().requires_grad_(True)
    v_ref = v_base_t.clone().requires_grad_(True)
    out_ref = _dense_sparse_gather_reference(
        q_ref, k_ref, v_ref, mem_idx, q_base_pos=q_base_pos, win=win, ns=ns, scaling=scaling
    )
    out_ref.backward(grad_out)

    # 2) Legacy unified Triton (QLOOP_W2_DLSA_SPLIT=0)
    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "0")
    q_leg = q_base_t.clone().requires_grad_(True)
    k_leg = k_base_t.clone().requires_grad_(True)
    v_leg = v_base_t.clone().requires_grad_(True)
    out_leg = _TritonSparseGatherAttnFn.apply(q_leg, k_leg, v_leg, mem_idx, q_base_pos, win, ns, scaling)
    out_leg.backward(grad_out)

    # 3) Wave 2.3 Split Triton (QLOOP_W2_DLSA_SPLIT=1; TQ==1 automatically runs decode fast path)
    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "1")
    q_w2 = q_base_t.clone().requires_grad_(True)
    k_w2 = k_base_t.clone().requires_grad_(True)
    v_w2 = v_base_t.clone().requires_grad_(True)
    out_w2 = _TritonSparseGatherAttnFn.apply(q_w2, k_w2, v_w2, mem_idx, q_base_pos, win, ns, scaling)
    out_w2.backward(grad_out)

    for cmp_name, o_b, dq_b, dk_b, dv_b in [
        ("vs_ref", out_ref, q_ref.grad, k_ref.grad, v_ref.grad),
        ("vs_legacy", out_leg, q_leg.grad, k_leg.grad, v_leg.grad),
    ]:
        for label, a, bt in [
            ("out", out_w2, o_b),
            ("dq", q_w2.grad, dq_b),
            ("dk", k_w2.grad, dk_b),
            ("dv", v_w2.grad, dv_b),
        ]:
            assert a is not None and bt is not None
            assert torch.isfinite(a).all(), f"Non-finite {label} ({cmp_name})"
            af, bf = a.float().flatten(), bt.float().flatten()
            if bf.norm().item() < 1e-6:
                assert (af - bf).abs().max().item() < 1e-3, f"{label} ({cmp_name}) zero-norm mismatch"
            else:
                cos = F.cosine_similarity(af, bf, dim=0).item()
                assert cos > 0.9995, f"{label} ({cmp_name}) cosine similarity too low: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave 2.3 bucket edge cases")
@pytest.mark.parametrize("hg", [8, 16])
def test_cuda_w2_dlsa_bucket_edge_cases_and_hg16_fallback(hg: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 0-bucket rows, partial+trailing -1 rows, interior -1 holes, full rows, and both 2Q (HG=8) & 1Q (HG=16)."""
    torch.manual_seed(919 + hg)
    b, g, tq, tk, dh = 1, 2, 19, 384, 256
    q_base, win, ns = 256, 64, 16
    l_pack = 64
    scaling = dh ** -0.5

    q_t = torch.randn(b, g, hg, tq, dh, device="cuda", dtype=torch.bfloat16)
    k_t = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)
    v_t = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)

    # Disjoint history region for all queries: [ns=16, q_base - win + 1 = 193)
    mem = torch.full((b, g, tq, l_pack), -1, device="cuda", dtype=torch.int32)
    for bi in range(b):
        for gi in range(g):
            for ti in range(tq):
                hist_hi = q_base + ti - win + 1
                pool = torch.arange(ns, hist_hi, device="cuda", dtype=torch.int32)
                pat = ti % 6
                if pat == 0:
                    # 0 valid keys (tests paired 0 + non-empty AND empty + empty!)
                    continue
                if pat == 1:
                    # Partial valid keys with trailing -1 padding
                    mem[bi, gi, ti, :11] = pool[:11]
                elif pat == 2:
                    # Interior -1 holes
                    mem[bi, gi, ti, :7] = pool[10:17]
                    mem[bi, gi, ti, 12:25] = pool[30:43]
                elif pat == 3:
                    # Identical to ti-1 (100% overlap in pair!)
                    mem[bi, gi, ti] = mem[bi, gi, ti - 1]
                elif pat == 4:
                    # Full L_PACK keys
                    mem[bi, gi, ti] = pool[5 : 5 + l_pack]
                else:
                    # Disjoint keys from previous row (0% overlap)
                    mem[bi, gi, ti, :16] = pool[-16:]

    grad_out = torch.randn_like(q_t)

    q_ref = q_t.clone().requires_grad_(True)
    k_ref = k_t.clone().requires_grad_(True)
    v_ref = v_t.clone().requires_grad_(True)
    out_ref = _dense_sparse_gather_reference(
        q_ref, k_ref, v_ref, mem, q_base_pos=q_base, win=win, ns=ns, scaling=scaling
    )
    out_ref.backward(grad_out)

    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "1")
    q_w2 = q_t.clone().requires_grad_(True)
    k_w2 = k_t.clone().requires_grad_(True)
    v_w2 = v_t.clone().requires_grad_(True)
    out_w2 = _TritonSparseGatherAttnFn.apply(q_w2, k_w2, v_w2, mem, q_base, win, ns, scaling)
    out_w2.backward(grad_out)

    for label, a, bt in [
        ("out", out_w2, out_ref),
        ("dq", q_w2.grad, q_ref.grad),
        ("dk", k_w2.grad, k_ref.grad),
        ("dv", v_w2.grad, v_ref.grad),
    ]:
        assert a is not None and bt is not None and torch.isfinite(a).all()
        cos = F.cosine_similarity(a.float().flatten(), bt.float().flatten(), dim=0).item()
        assert cos > 0.9995, f"HG={hg} {label} cosine too low: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for zero-sync Triton verification")
@pytest.mark.parametrize("tq", [1, 64])
def test_cuda_w2_dlsa_split_zero_host_syncs(tq: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ZERO GPU->CPU host syncs in Wave 2.3 split forward + backward and TQ==1 decode fast path."""
    torch.manual_seed(808 + tq)
    b, g, hg, dh = 1, 2, 8, 256
    q_base, win, ns = 256, 64, 16
    tk = q_base + tq
    scaling = dh ** -0.5

    q = torch.randn(b, g, hg, tq, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mem = torch.full((b, g, tq, 64), -1, device="cuda", dtype=torch.int32)
    mem[:, :, :, :16] = torch.arange(ns, ns + 16, device="cuda", dtype=torch.int32)
    grad_out = torch.randn_like(q)

    monkeypatch.setenv("QLOOP_W2_DLSA_SPLIT", "1")
    # Warmup Triton JIT compilation before sync guard
    out_w = _TritonSparseGatherAttnFn.apply(q, k, v, mem, q_base, win, ns, scaling)
    out_w.backward(grad_out)
    q.grad = k.grad = v.grad = None

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.item() forbidden in Wave 2.3 Triton D-LSA")

    def _forbid_tolist(self: torch.Tensor) -> Any:
        raise AssertionError("Tensor.tolist() forbidden in Wave 2.3 Triton D-LSA")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        mp.setattr(torch.Tensor, "tolist", _forbid_tolist)
        with _ZeroHostSyncGuard() as guard:
            out = _TritonSparseGatherAttnFn.apply(q, k, v, mem, q_base, win, ns, scaling)
            out.backward(grad_out)
    assert guard.violations == [], f"Unexpected host sync ops: {guard.violations}"
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cuDNN vs FA2 Ring SDPA parity")
@pytest.mark.parametrize("prefix_chunk", [256, 65536])
def test_cuda_ring_lower_right_causal_cudnn_vs_flash_vs_ref(
    prefix_chunk: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify crash-free `_probe_cudnn_ring_sdpa_mode`, Ring-FA2 fwd+bwd, and `no_grad` parity on CUDA."""
    _forbid_raw_cudnn_aten_ops(monkeypatch)
    torch.manual_seed(512 + prefix_chunk)
    b, h, g, tq, past_len, dh = 1, 16, 2, 128, 384, 256
    tk = past_len + tq
    scale = dh ** -0.5

    q_base = torch.randn(b, h, tq, dh, device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)
    v_base = torch.randn(b, g, tk, dh, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn_like(q_base)

    # Dense exact reference
    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    out_ref = _dense_lower_right_causal_reference(q_ref, k_ref, v_ref, past_len=past_len, scale=scale)
    out_ref.backward(grad_out)

    with _NoRawCudnnBackwardGuard():
        # FA2 Ring path (`QLOOP_W2_RING_CUDNN=0`)
        lsa_mod._CUDNN_RING_SDPA_CACHE.clear()
        monkeypatch.setenv("QLOOP_W2_RING_CUDNN", "0")
        assert _probe_cudnn_ring_sdpa_mode(q_base.device, q_base.dtype, dh) is None
        q_fa = q_base.clone().requires_grad_(True)
        k_fa = k_base.clone().requires_grad_(True)
        v_fa = v_base.clone().requires_grad_(True)
        out_fa = _RingLowerRightCausalFlashAttn.apply(q_fa, k_fa, v_fa, past_len, scale, prefix_chunk)
        out_fa.backward(grad_out)

        # `QLOOP_W2_RING_CUDNN=1`: probe runs ONLY safe public forward SDPA (never private cuDNN bwd!),
        # and autograd Ring attention stays on rock-solid FA2 fwd+bwd with zero crashes across chunks.
        lsa_mod._CUDNN_RING_SDPA_CACHE.clear()
        monkeypatch.setenv("QLOOP_W2_RING_CUDNN", "1")
        probed_mode = _probe_cudnn_ring_sdpa_mode(q_base.device, q_base.dtype, dh)
        assert probed_mode in (None, "public_fwd")
        q_cu = q_base.clone().requires_grad_(True)
        k_cu = k_base.clone().requires_grad_(True)
        v_cu = v_base.clone().requires_grad_(True)
        out_cu = _RingLowerRightCausalFlashAttn.apply(q_cu, k_cu, v_cu, past_len, scale, prefix_chunk)
        out_cu.backward(grad_out)

        # `_dense_lower_right_causal_attention` parity in both `no_grad` (O(1) mask ring + public cuDNN past_len=0)
        # and grad-enabled modes.
        with torch.no_grad():
            out_ng_ring, _ = _dense_lower_right_causal_attention(q_base, k_base, v_base, scaling=scale)
            out_ng_self, _ = _dense_lower_right_causal_attention(
                q_base, k_base[:, :, past_len:], v_base[:, :, past_len:], scaling=scale
            )
        q_dg = q_base.clone().requires_grad_(True)
        k_dg = k_base.clone().requires_grad_(True)
        v_dg = v_base.clone().requires_grad_(True)
        out_dg, _ = _dense_lower_right_causal_attention(q_dg, k_dg, v_dg, scaling=scale)
        out_dg.transpose(1, 2).backward(grad_out)

    for cmp_name, o_b, dq_b, dk_b, dv_b in [
        ("vs_ref", out_ref, q_ref.grad, k_ref.grad, v_ref.grad),
        ("vs_fa2", out_fa, q_fa.grad, k_fa.grad, v_fa.grad),
    ]:
        for label, a, bt in [
            ("out", out_cu, o_b),
            ("dq", q_cu.grad, dq_b),
            ("dk", k_cu.grad, dk_b),
            ("dv", v_cu.grad, dv_b),
        ]:
            assert a is not None and bt is not None and torch.isfinite(a).all()
            cos = F.cosine_similarity(a.float().flatten(), bt.float().flatten(), dim=0).item()
            assert cos > 0.9995, f"Ring SDPA {label} ({cmp_name}) cosine too low: {cos}"
            assert math.isfinite(cos)

    out_self_ref = _dense_lower_right_causal_reference(
        q_base, k_base[:, :, past_len:], v_base[:, :, past_len:], past_len=0, scale=scale
    )
    for label, a, bt in [
        ("dense_no_grad_ring", out_ng_ring.transpose(1, 2), out_ref),
        ("dense_no_grad_self", out_ng_self.transpose(1, 2), out_self_ref),
        ("dense_grad_ring_out", out_dg.transpose(1, 2), out_ref),
        ("dense_grad_ring_dq", q_dg.grad, q_ref.grad),
        ("dense_grad_ring_dk", k_dg.grad, k_ref.grad),
        ("dense_grad_ring_dv", v_dg.grad, v_ref.grad),
    ]:
        assert a is not None and bt is not None and torch.isfinite(a).all()
        cos = F.cosine_similarity(a.float().flatten(), bt.float().flatten(), dim=0).item()
        assert cos > 0.9995, f"Dense lower-right {label} cosine too low: {cos}"
        assert math.isfinite(cos)
