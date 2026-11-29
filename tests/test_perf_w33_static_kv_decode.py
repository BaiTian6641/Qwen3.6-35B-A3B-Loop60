"""Wave 3.3 Slice A tests: Static-KV / FP8-KV write & T=1 decode kernels, StaticLSABucketBuffer, and lsa_attention."""
from __future__ import annotations

import math
from typing import Any, ClassVar

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from qloop.infer.engine import _FP8Slot
from qloop.model import lsa as lsa_mod
from qloop.model.loop import SharedKVView
from qloop.model.lsa import (
    LSAConfig,
    LSAIndexer,
    LSAManager,
    StaticLSABucketBuffer,
    _choose_static_decode_num_splits,
    _make_attn_pkv_pre_hook,
    _pytorch_static_kv_decode_attention,
    _resolve_active_static_pkv,
    _unwrap_pkv_for_cache,
    lsa_attention,
    static_kv_decode_attention,
    static_kv_write_inplace,
)

_HAS_FP8 = hasattr(torch, "float8_e4m3fn")
_FP8_DTYPE = getattr(torch, "float8_e4m3fn", torch.int8)
_CUDA_AVAILABLE = torch.cuda.is_available()


class _ZeroHostSyncGuard(TorchDispatchMode):
    """Fail if any ATen op triggers a GPU->CPU scalar sync or dynamic-shape nonzero/masked_select."""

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


def _eager_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scaling: float | None = None,
) -> torch.Tensor:
    """Exact float32 SDPA reference: `q [B,H,1,D]`, `k/v [B,G,Tk,D]` -> `[B,1,H,D]`."""
    _b, h, tq, dh = q.shape
    assert tq == 1
    g = k.shape[1]
    sc = dh ** -0.5 if scaling is None else float(scaling)
    k_rep = k.repeat_interleave(h // g, dim=1) if g != h else k
    v_rep = v.repeat_interleave(h // g, dim=1) if g != h else v
    scores = torch.einsum("bhqd,bhkd->bhqk", q.float(), k_rep.float()) * sc
    attn = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", attn, v_rep.float())
    return out.transpose(1, 2).contiguous().to(q.dtype)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _quantize_kv_static_fp8(
    k: torch.Tensor,
    v: torch.Tensor,
    max_len: int,
    *,
    poison_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[B,G,T,D]` K/V into `[B,G,max_len,D]` float8_e4m3fn + `[B,G,max_len,1]` float32 scale buffers."""
    b, g, t, d = k.shape
    dev = k.device
    k_buf = torch.zeros((b, g, max_len, d), device=dev, dtype=_FP8_DTYPE)
    v_buf = torch.zeros((b, g, max_len, d), device=dev, dtype=_FP8_DTYPE)
    k_scale = torch.ones((b, g, max_len, 1), device=dev, dtype=torch.float32)
    v_scale = torch.ones((b, g, max_len, 1), device=dev, dtype=torch.float32)

    kf = k.float()
    vf = v.float()
    ks = (kf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    vs = (vf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    kq = (kf / ks).clamp(-448.0, 448.0).to(_FP8_DTYPE)
    vq = (vf / vs).clamp(-448.0, 448.0).to(_FP8_DTYPE)

    if t > 0:
        k_buf[:, :, :t, :].view(torch.uint8).copy_(kq.view(torch.uint8))
        v_buf[:, :, :t, :].view(torch.uint8).copy_(vq.view(torch.uint8))
        k_scale[:, :, :t, :].copy_(ks)
        v_scale[:, :, :t, :].copy_(vs)

    if poison_tail and t < max_len:
        # 0x7F is NaN in float8_e4m3fn; also poison scales with NaN & +Inf
        k_buf[:, :, t:, :].view(torch.uint8).fill_(0x7F)
        v_buf[:, :, t:, :].view(torch.uint8).fill_(0x7F)
        k_scale[:, :, t:, :].fill_(float("nan"))
        v_scale[:, :, t:, :].fill_(float("inf"))

    return k_buf, v_buf, k_scale, v_scale


def _pack_kv_static_native(
    k: torch.Tensor,
    v: torch.Tensor,
    max_len: int,
    *,
    poison_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, g, t, d = k.shape
    k_buf = torch.zeros((b, g, max_len, d), device=k.device, dtype=k.dtype)
    v_buf = torch.zeros((b, g, max_len, d), device=v.device, dtype=v.dtype)
    if t > 0:
        k_buf[:, :, :t, :].copy_(k)
        v_buf[:, :, :t, :].copy_(v)
    if poison_tail and t < max_len:
        k_buf[:, :, t:, :].fill_(float("nan"))
        v_buf[:, :, t:, :].fill_(float("inf"))
    return k_buf, v_buf


class _MockStaticHybridCache:
    """Minimal duck-typed StaticQuantizedHybridCache matching Wave 3.3 Slice A/B contract."""

    is_static_hybrid_cache = True

    def __init__(
        self,
        k_bufs: dict[int, torch.Tensor],
        v_bufs: dict[int, torch.Tensor],
        valid_len: torch.Tensor,
        *,
        k_scales: dict[int, torch.Tensor | None] | None = None,
        v_scales: dict[int, torch.Tensor | None] | None = None,
        lsa_slots: dict[int, StaticLSABucketBuffer | None] | None = None,
        unpadded_decode: bool = True,
        max_cache_len: int | None = None,
    ) -> None:
        self._k_bufs = k_bufs
        self._v_bufs = v_bufs
        self._k_scales = k_scales or {}
        self._v_scales = v_scales or {}
        self._lsa_slots = lsa_slots or {}
        self.valid_len = valid_len
        self.unpadded_decode = unpadded_decode
        first_k = next(iter(k_bufs.values()))
        self.max_cache_len = int(first_k.shape[2]) if max_cache_len is None else int(max_cache_len)

    def get_static_kv_buffers(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        li = int(layer_idx)
        return (
            self._k_bufs[li],
            self._v_bufs[li],
            self._k_scales.get(li),
            self._v_scales.get(li),
            self.valid_len,
        )

    def get_static_lsa_slot(self, layer_idx: int) -> StaticLSABucketBuffer | None:
        return self._lsa_slots.get(int(layer_idx))


# ============================================================================ 1. static_kv_write_inplace


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pos_shape", [(), (1,)])
def test_static_kv_write_inplace_native_sequential_and_zero_sync(
    dtype: torch.dtype, pos_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(11)
    b, g, max_len, d = 2, 2, 16, 64
    k_buf = torch.full((b, g, max_len, d), float("nan"), dtype=dtype)
    v_buf = torch.full((b, g, max_len, d), float("nan"), dtype=dtype)
    k_ptr, v_ptr = k_buf.data_ptr(), v_buf.data_ptr()

    ks_ref = torch.randn(b, g, 10, d, dtype=dtype)
    vs_ref = torch.randn(b, g, 10, d, dtype=dtype)

    guard = _ZeroHostSyncGuard()
    with guard:
        for t in range(10):
            pos = torch.tensor(t, dtype=torch.int64).reshape(pos_shape)
            static_kv_write_inplace(
                ks_ref[:, :, t : t + 1, :],
                vs_ref[:, :, t : t + 1, :],
                k_buf,
                v_buf,
                pos,
            )

    assert not guard.violations, f"Unexpected host sync ops: {guard.violations}"
    assert k_buf.data_ptr() == k_ptr and v_buf.data_ptr() == v_ptr
    assert torch.equal(k_buf[:, :, :10, :], ks_ref)
    assert torch.equal(v_buf[:, :, :10, :], vs_ref)
    assert torch.isnan(k_buf[:, :, 10:, :]).all()
    assert torch.isnan(v_buf[:, :, 10:, :]).all()


@pytest.mark.skipif(not _HAS_FP8, reason="requires torch.float8_e4m3fn")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
def test_static_kv_write_inplace_fp8_parity_vs_fp8slot_and_zero_sync(in_dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    b, g, max_len, d = 2, 3, 20, 128
    k_buf = torch.zeros((b, g, max_len, d), dtype=_FP8_DTYPE)
    v_buf = torch.zeros((b, g, max_len, d), dtype=_FP8_DTYPE)
    k_scale = torch.zeros((b, g, max_len, 1), dtype=torch.float32)
    v_scale = torch.zeros((b, g, max_len, 1), dtype=torch.float32)
    ptrs = (k_buf.data_ptr(), v_buf.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr())

    ks = torch.randn(b, g, 12, d, dtype=in_dtype) * 2.5
    vs = torch.randn(b, g, 12, d, dtype=in_dtype) * 1.7
    # Edge cases: all-zero token, tiny-magnitude token, large-magnitude token
    ks[:, :, 0, :].zero_()
    vs[:, :, 0, :].zero_()
    ks[:, :, 1, :].fill_(1e-6)
    vs[:, :, 2, :].mul_(100.0)

    guard = _ZeroHostSyncGuard()
    with guard:
        for t in range(12):
            pos = torch.tensor([t], dtype=torch.int64)
            static_kv_write_inplace(
                ks[:, :, t : t + 1, :],
                vs[:, :, t : t + 1, :],
                k_buf,
                v_buf,
                pos,
                k_scale=k_scale,
                v_scale=v_scale,
            )

    assert not guard.violations, f"Unexpected host sync ops: {guard.violations}"
    assert (k_buf.data_ptr(), v_buf.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr()) == ptrs

    # Exact formula verification
    kf = ks.float()
    vf = vs.float()
    exp_ks = (kf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    exp_vs = (vf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    exp_kq = (kf / exp_ks).clamp(-448.0, 448.0).to(_FP8_DTYPE)
    exp_vq = (vf / exp_vs).clamp(-448.0, 448.0).to(_FP8_DTYPE)
    assert torch.allclose(k_scale[:, :, :12, :], exp_ks, atol=0.0, rtol=0.0)
    assert torch.allclose(v_scale[:, :, :12, :], exp_vs, atol=0.0, rtol=0.0)
    assert torch.equal(k_buf[:, :, :12, :].view(torch.uint8), exp_kq.view(torch.uint8))
    assert torch.equal(v_buf[:, :, :12, :].view(torch.uint8), exp_vq.view(torch.uint8))

    # Parity vs _FP8Slot.from_float dequantization on standard dynamic range tokens (t >= 2)
    k_slot = _FP8Slot.from_float(ks[:, :, 2:12, :])
    v_slot = _FP8Slot.from_float(vs[:, :, 2:12, :])
    k_deq_static = k_buf[:, :, 2:12, :].float() * k_scale[:, :, 2:12, :]
    v_deq_static = v_buf[:, :, 2:12, :].float() * v_scale[:, :, 2:12, :]
    k_deq_slot = k_slot.dequantize(torch.float32)
    v_deq_slot = v_slot.dequantize(torch.float32)
    assert _cosine(k_deq_static, k_deq_slot) > 0.9999
    assert _cosine(v_deq_static, v_deq_slot) > 0.9999
    # Scales differ only by float32 vs float16 rounding (~0.02%), so relative diff is tiny and static is <= slot error
    assert (k_deq_static - k_deq_slot).abs().mean() < 5e-3
    v_rel = ((v_deq_static - v_deq_slot).abs() / v_deq_slot.abs().clamp_min(1.0)).mean()
    assert v_rel < 2e-3
    assert (k_deq_static - ks[:, :, 2:12, :].float()).abs().mean() <= (
        (k_deq_slot - ks[:, :, 2:12, :].float()).abs().mean() + 1e-4
    )
    # All-zero slot stays exact zero
    assert torch.equal(k_buf[:, :, 0, :].float() * k_scale[:, :, 0, :], torch.zeros(b, g, d))


# ============================================================================ 2. static_kv_decode_attention (Dense)


@pytest.mark.parametrize("b", [1, 3, 8])
@pytest.mark.parametrize("dh", [128, 256])
@pytest.mark.parametrize("valid_len", [1, 17, 256, 513, 1024])
def test_static_kv_decode_dense_native_parity_and_poisoned_tail(b: int, dh: int, valid_len: int) -> None:
    torch.manual_seed(100 + b * 31 + dh + valid_len)
    g, h, max_len = 2, 16, 2048
    q = torch.randn(b, h, 1, dh, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)
    vlen_t = torch.tensor([valid_len], dtype=torch.int32)

    guard = _ZeroHostSyncGuard()
    with guard:
        out = static_kv_decode_attention(q, k_buf, v_buf, vlen_t)

    assert not guard.violations, f"Unexpected host sync ops: {guard.violations}"
    assert out.shape == (b, 1, h, dh)
    assert out.dtype == q.dtype
    assert torch.isfinite(out).all(), "Poisoned NaN/Inf beyond valid_len leaked into output!"

    ref = _eager_sdpa_ref(q, k, v)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
    assert _cosine(out, ref) > 0.99995


@pytest.mark.skipif(not _HAS_FP8, reason="requires torch.float8_e4m3fn")
@pytest.mark.parametrize("b", [1, 3])
@pytest.mark.parametrize("dh", [128, 256])
@pytest.mark.parametrize("valid_len", [1, 17, 256, 513, 1024])
def test_static_kv_decode_dense_fp8_parity_and_poisoned_tail(b: int, dh: int, valid_len: int) -> None:
    torch.manual_seed(200 + b * 17 + dh + valid_len)
    g, h, max_len = 2, 16, 2048
    q = torch.randn(b, h, 1, dh, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
    vlen_t = torch.tensor([valid_len], dtype=torch.int32)

    guard = _ZeroHostSyncGuard()
    with guard:
        out = static_kv_decode_attention(q, k_buf, v_buf, vlen_t, k_scale=k_scale, v_scale=v_scale)

    assert not guard.violations, f"Unexpected host sync ops: {guard.violations}"
    assert out.shape == (b, 1, h, dh)
    assert out.dtype == q.dtype
    assert torch.isfinite(out).all(), "Poisoned FP8 NaN/Inf beyond valid_len leaked into output!"

    # Exact reference against dequantized valid slice
    k_deq = k_buf[:, :, :valid_len, :].float() * k_scale[:, :, :valid_len, :]
    v_deq = v_buf[:, :, :valid_len, :].float() * v_scale[:, :, :valid_len, :]
    ref_deq = _eager_sdpa_ref(q, k_deq, v_deq)
    assert torch.allclose(out.float(), ref_deq.float(), atol=1e-2, rtol=1e-2)
    assert _cosine(out, ref_deq) > 0.99995

    # Also close to unquantized bf16 SDPA
    ref_orig = _eager_sdpa_ref(q, k, v)
    assert _cosine(out, ref_orig) > 0.995


def test_static_kv_decode_dense_edge_cases_and_split_heuristic() -> None:
    # valid_len == 0 produces clean finite zeros
    q = torch.randn(2, 16, 1, 64, dtype=torch.float32)
    k_buf = torch.full((2, 2, 128, 64), float("nan"), dtype=torch.float32)
    v_buf = torch.full((2, 2, 128, 64), float("nan"), dtype=torch.float32)
    out = static_kv_decode_attention(q, k_buf, v_buf, torch.tensor([0], dtype=torch.int32))
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))

    # HG = 24 (> 16) and HG = 1
    for g, h in ((4, 4), (2, 48)):
        q_h = torch.randn(1, h, 1, 64, dtype=torch.float32)
        k_h = torch.randn(1, g, 45, 64, dtype=torch.float32)
        v_h = torch.randn(1, g, 45, 64, dtype=torch.float32)
        kb, vb = _pack_kv_static_native(k_h, v_h, 128, poison_tail=True)
        out_h = static_kv_decode_attention(q_h, kb, vb, torch.tensor([45], dtype=torch.int64))
        ref_h = _eager_sdpa_ref(q_h, k_h, v_h)
        assert torch.allclose(out_h, ref_h, atol=1e-5, rtol=1e-5)

    # Split heuristic stays in [1, 32]
    assert _choose_static_decode_num_splits(1, 2, 2048, 32) == 32
    assert _choose_static_decode_num_splits(1, 2, 32, 32) == 1
    assert 1 <= _choose_static_decode_num_splits(8, 2, 2048, 32) <= 32
    assert 1 <= _choose_static_decode_num_splits(64, 2, 2048, 32) <= 32


# ============================================================================ 3. StaticLSABucketBuffer + Sparse Decode


def _make_lsa_indexer(
    *,
    h: int = 16,
    g: int = 2,
    dh: int = 64,
    block_size: int = 256,
    window: int = 512,
    sinks: int = 64,
    num_select: int = 16,
    search: str = "flat",
    num_query_passes: int = 1,
) -> LSAIndexer:
    cfg = LSAConfig(
        mode="sparse",
        index_dim=32,
        index_on="nope",
        rotary_dim=dh // 4,
        pool=4,
        block_size=block_size,
        avg_bucket_keys=8,
        max_bucket_keys=32,
        num_select=num_select,
        window=window,
        sinks=sinks,
        search=search,
        max_selected_keys=4096,
        num_query_passes=num_query_passes,
    )
    return LSAIndexer(h, g, dh, cfg, layer_id=0)


def test_static_lsa_bucket_buffer_incremental_sync_exact_parity_and_ptrs() -> None:
    torch.manual_seed(303)
    b, g, h, dh = 2, 2, 16, 64
    block_size, max_len = 256, 2048
    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=512, sinks=64)
    buf = StaticLSABucketBuffer.from_indexer(idx, batch_size=b, max_cache_len=max_len, device="cpu")
    orig_ptrs = (
        buf.centroids.data_ptr(),
        buf.active.data_ptr(),
        buf.members.data_ptr(),
        buf.slot_end.data_ptr(),
        buf.n_active_blocks.data_ptr(),
    )

    k_full = torch.randn(b, g, 1500, dh, dtype=torch.float32)
    k_buf, _ = _pack_kv_static_native(k_full, k_full, max_len, poison_tail=True)

    # Incremental sync across multiple block boundaries
    for seq_len in (100, 255, 256, 500, 512, 768, 1024, 1500):
        buf.sync_from_static_kv(idx, k_buf, None, seq_len)

    nb = 1500 // block_size
    spb = idx.cfg.slots_per_block()
    s_act = nb * spb
    assert buf.synced_blocks == nb
    assert int(buf.n_active_blocks.item()) == nb

    # Exact match vs one-shot LSAIndexer.build()
    eager_index = idx.build(k_full)
    assert eager_index is not None
    assert torch.allclose(buf.centroids[:, :, :s_act, :], eager_index.centroids, atol=1e-6, rtol=1e-6)
    assert torch.equal(buf.active[:, :, :s_act], eager_index.active)
    assert torch.equal(buf.members[:, :, :s_act, :].long(), eager_index.members)
    assert torch.equal(buf.slot_end[:s_act].long(), eager_index.slot_end)
    assert (buf.slot_end[s_act:] == max_len + 1).all()
    assert (buf.members[:, :, s_act:, :] == -1).all()

    # Reset preserves all tensor memory addresses
    buf.reset()
    assert (
        buf.centroids.data_ptr(),
        buf.active.data_ptr(),
        buf.members.data_ptr(),
        buf.slot_end.data_ptr(),
        buf.n_active_blocks.data_ptr(),
    ) == orig_ptrs
    assert buf.synced_blocks == 0
    assert int(buf.n_active_blocks.item()) == 0
    assert (buf.members == -1).all()
    assert (buf.slot_end == max_len + 1).all()


@pytest.mark.skipif(not _HAS_FP8, reason="requires torch.float8_e4m3fn")
def test_static_lsa_bucket_buffer_fp8_dequant_dtype_exact_cluster_parity() -> None:
    """FP8 sync with `dequant_dtype=bf16` matches eager `LSAIndexer.build((k_buf*k_scale).to(bf16))` bit-for-bit."""
    torch.manual_seed(404 + 700 + 1000)
    b, g, h, dh = 2, 2, 16, 64
    valid_len, max_len, block_size = 700, 2048, 256
    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=512, sinks=64, num_select=16)

    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    k_buf, _, k_scale, _ = _quantize_kv_static_fp8(k, k, max_len, poison_tail=True)
    k_ref = (k_buf[:, :, :valid_len, :].float() * k_scale[:, :, :valid_len, :]).to(torch.bfloat16)

    lsa_buf = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device="cpu")
    lsa_buf.sync_from_static_kv(idx, k_buf, k_scale, valid_len, dequant_dtype=torch.bfloat16)

    eager_index = idx.build(k_ref)
    assert eager_index is not None
    s_act = (valid_len // block_size) * idx.cfg.slots_per_block()
    assert torch.equal(lsa_buf.active[:, :, :s_act], eager_index.active)
    assert torch.equal(lsa_buf.members[:, :, :s_act, :].long(), eager_index.members)
    assert torch.equal(lsa_buf.centroids[:, :, :s_act, :], eager_index.centroids)


@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("valid_len", [1, 128, 512, 513, 700, 1024, 1500])
def test_static_kv_decode_sparse_dlsa_parity_vs_eager_lsa_attention(
    use_fp8: bool, valid_len: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if use_fp8 and not _HAS_FP8:
        pytest.skip("requires torch.float8_e4m3fn")
    torch.manual_seed(404 + valid_len + (1000 if use_fp8 else 0))

    b, g, h, dh = 2, 2, 16, 64
    max_len = 2048
    window, sinks, block_size = 512, 64, 256
    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=window, sinks=sinks, num_select=16)
    mod = nn.Module()
    mod.lsa_indexer = idx
    mod.layer_idx = 0
    mod.eval()

    def _dense_ref(_m: nn.Module, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor, _mask: Any, **kw: Any) -> Any:
        return _eager_sdpa_ref(q_, k_, v_, scaling=kw.get("scaling")), None

    monkeypatch.setattr(lsa_mod, "_DENSE_FN", [_dense_ref])

    q = torch.randn(b, h, 1, dh, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)

    if use_fp8:
        k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
        # Eager reference sees exact dequantized FP8 KV slice [0..valid_len)
        k_ref = (k_buf[:, :, :valid_len, :].float() * k_scale[:, :, :valid_len, :]).to(q.dtype)
        v_ref = (v_buf[:, :, :valid_len, :].float() * v_scale[:, :, :valid_len, :]).to(q.dtype)
    else:
        k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)
        k_scale = v_scale = None
        k_ref, v_ref = k, v

    lsa_buf = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device="cpu")
    lsa_buf.sync_from_static_kv(idx, k_buf, k_scale, valid_len, dequant_dtype=q.dtype)
    vlen_t = torch.tensor([valid_len], dtype=torch.int32)

    guard = _ZeroHostSyncGuard()
    with torch.no_grad(), guard:
        mem_idx = lsa_buf.select_mem_idx_graph_safe(idx, q, vlen_t, cur_pass=1)
        out = static_kv_decode_attention(
            q,
            k_buf,
            v_buf,
            vlen_t,
            k_scale=k_scale,
            v_scale=v_scale,
            mem_idx=mem_idx,
            window=window,
            sinks=sinks,
        )

    assert not guard.violations, f"Unexpected host sync ops: {guard.violations}"
    assert out.shape == (b, 1, h, dh)
    assert out.dtype == q.dtype
    assert torch.isfinite(out).all(), "Poisoned NaN/Inf leaked in sparse decode!"

    # Verify zero duplicate token indices in mem_idx
    for bi in range(b):
        for gi in range(g):
            pos_ids = mem_idx[bi, gi][mem_idx[bi, gi] >= 0].tolist()
            assert len(pos_ids) == len(set(pos_ids)), f"Duplicate token indices found in mem_idx: {pos_ids}"
            if valid_len <= window:
                assert len(pos_ids) == 0, "Expected zero selected bucket tokens when valid_len <= window"

    with torch.no_grad():
        ref_out, _ = lsa_attention(mod, q, k_ref, v_ref)

    assert torch.allclose(out.float(), ref_out.float(), atol=1.5e-2, rtol=1.5e-2)
    assert _cosine(out, ref_out) > 0.9999


def test_static_kv_decode_sparse_sinks_zero_token_zero_no_scatter_race() -> None:
    """Regression test: sinks=0 with valid token 0 and -1 padding in mem_idx must include token 0."""
    torch.manual_seed(55)
    b, g, h, dh, max_len = 1, 1, 4, 32, 64
    valid_len = 32
    q = torch.randn(b, h, 1, dh, dtype=torch.float32)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.float32)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.float32)
    # Give token 0 a huge score & distinctive value so omitting it is immediately obvious
    k[:, :, 0, :] = q[:, 0, 0, :] * 10.0
    v[:, :, 0, :] = 100.0
    k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)

    # mem_idx has valid token 0 followed by multiple -1 entries
    mem_idx = torch.tensor([[[0, -1, -1, 3, -1]]], dtype=torch.int32)
    out = static_kv_decode_attention(
        q, k_buf, v_buf, torch.tensor([valid_len], dtype=torch.int32), mem_idx=mem_idx, window=8, sinks=0
    )
    # Reference attending over {0, 3} U [24..32)
    keep = [0, 3, *range(24, 32)]
    ref = _eager_sdpa_ref(q, k[:, :, keep, :], v[:, :, keep, :])
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_static_lsa_bucket_buffer_tree_search_parity() -> None:
    """Verify static-shape tree search matches eager LSAIndexer.slot_scores(search='tree')."""
    torch.manual_seed(77)
    b, g, h, dh = 1, 2, 8, 32
    # Small block_size=32, tree_group=2, tree_beam=2 with 10 blocks -> ng=5 > tree_beam=2 exercises tree pruning!
    cfg = LSAConfig(
        mode="sparse",
        index_dim=16,
        index_on="all",
        pool=4,
        block_size=32,
        avg_bucket_keys=8,
        max_bucket_keys=16,
        num_select=8,
        window=64,
        sinks=8,
        search="tree",
        tree_group=2,
        tree_beam=2,
        max_selected_keys=1024,
    )
    idx = LSAIndexer(h, g, dh, cfg, layer_id=0)
    valid_len = 340  # 10 full blocks
    max_len = 512
    q = torch.randn(b, h, 1, dh, dtype=torch.float32)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.float32)
    k_buf, _ = _pack_kv_static_native(k, k, max_len)

    lsa_buf = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device="cpu")
    lsa_buf.sync_from_static_kv(idx, k_buf, None, valid_len)

    guard = _ZeroHostSyncGuard()
    with torch.no_grad(), guard:
        mem_static = lsa_buf.select_mem_idx_graph_safe(idx, q, torch.tensor([valid_len], dtype=torch.int32))
    assert not guard.violations

    eager_index = idx.build(k)
    assert eager_index is not None
    qz = idx.query_latent(q)
    qpos = torch.tensor([valid_len - 1])
    scores = idx.slot_scores(qz, eager_index, qpos)
    kk = min(cfg.num_select, scores.shape[-1])
    top = scores.topk(kk, dim=-1)
    mk = eager_index.members.shape[-1]
    flat_sel = top.indices.reshape(b, g, kk, 1).expand(b, g, kk, mk)
    mem_eager = eager_index.members.gather(2, flat_sel)
    mem_eager = torch.where(
        torch.isfinite(top.values.squeeze(2)).unsqueeze(-1), mem_eager, torch.full_like(mem_eager, -1)
    )
    mem_eager = mem_eager.reshape(b, g, kk * mk)

    for gi in range(g):
        s_set = set(mem_static[0, gi][mem_static[0, gi] >= 0].tolist())
        e_set = set(mem_eager[0, gi][mem_eager[0, gi] >= 0].tolist())
        assert s_set == e_set


# ============================================================================ 4. lsa_attention() Integration


@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_lsa_attention_static_cache_integration_sharedkv_and_mask(
    use_fp8: bool, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if use_fp8 and not _HAS_FP8:
        pytest.skip("requires torch.float8_e4m3fn")
    torch.manual_seed(505 + (100 if use_fp8 else 0) + (10 if mode == "sparse" else 0))

    b, g, h, dh = 2, 2, 16, 64
    max_len = 1024
    valid_len = 700
    window, sinks, block_size = 512, 64, 256

    cfg = LSAConfig(
        mode=mode,
        index_dim=32,
        index_on="nope",
        rotary_dim=dh // 4,
        pool=4,
        block_size=block_size,
        avg_bucket_keys=8,
        max_bucket_keys=32,
        num_select=12,
        window=window,
        sinks=sinks,
        max_selected_keys=4096,
        num_query_passes=2,
    )
    idx = LSAIndexer(h, g, dh, cfg, layer_id=3)
    mod = nn.Module()
    mod.lsa_indexer = idx
    mod.layer_idx = 3
    mod.eval()

    # Poison _ensure_attn_kv_dtype to PROVE the static-KV fast path returns BEFORE full-KV dequantization!
    def _forbid_ensure(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_ensure_attn_kv_dtype must NOT be called on static-KV T=1 decode fast path")

    monkeypatch.setattr(lsa_mod, "_ensure_attn_kv_dtype", _forbid_ensure)

    q = torch.randn(b, h, 1, dh, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16)

    if use_fp8:
        k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
        k_deq = k_buf[:, :, :valid_len, :].float() * k_scale[:, :, :valid_len, :]
        v_deq = v_buf[:, :, :valid_len, :].float() * v_scale[:, :, :valid_len, :]
    else:
        k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)
        k_scale = v_scale = None
        k_deq, v_deq = k, v

    lsa_slot: StaticLSABucketBuffer | None = None
    if mode == "sparse":
        lsa_slot = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device="cpu")
        lsa_slot.sync_from_static_kv(idx, k_buf, k_scale, valid_len, dequant_dtype=q.dtype)

    vlen_t = torch.tensor([valid_len], dtype=torch.int32)
    static_cache = _MockStaticHybridCache(
        {3: k_buf},
        {3: v_buf},
        vlen_t,
        k_scales={3: k_scale},
        v_scales={3: v_scale},
        lsa_slots={3: lsa_slot},
        unpadded_decode=True,
        max_cache_len=max_len,
    )

    # Verify SharedKVView unwrapping via _unwrap_pkv_for_cache & _make_attn_pkv_pre_hook
    shared_view = SharedKVView(static_cache, stash={}, record=False)
    unwrapped, ok = _unwrap_pkv_for_cache(shared_view)
    assert ok and unwrapped is static_cache

    pre_hook = _make_attn_pkv_pre_hook(idx)
    pre_hook(mod, (), {"past_key_values": shared_view})

    # Synthetic HF static-cache 4D causal mask [B, 1, 1, max_len] (bypassed cleanly because unpadded_decode=True)
    hf_causal_mask = torch.zeros((b, 1, 1, max_len), dtype=q.dtype)
    hf_causal_mask[:, :, :, valid_len:] = torch.finfo(q.dtype).min

    with torch.no_grad():
        # Pass 1 via pre-hook recorded _active_pkv (without past_key_values in kwargs, matching HF attention_interface)
        idx.set_current_pass(1)
        out_hook, w_hook = lsa_attention(mod, q, k_buf, v_buf, attention_mask=hf_causal_mask)
        assert w_hook is None

        # Pass 2 via explicit SharedKVView in kwargs
        idx.set_current_pass(2)
        out_kw, _ = lsa_attention(mod, q, k_buf, v_buf, attention_mask=hf_causal_mask, past_key_values=shared_view)

    # Compute exact reference for Pass 1 and Pass 2
    if mode == "dense":
        ref_p1 = _eager_sdpa_ref(q, k_deq, v_deq)
        ref_p2 = ref_p1
    else:
        assert lsa_slot is not None
        mem_p1 = lsa_slot.select_mem_idx_graph_safe(idx, q, vlen_t, cur_pass=1)
        mem_p2 = lsa_slot.select_mem_idx_graph_safe(idx, q, vlen_t, cur_pass=2)
        ref_p1 = static_kv_decode_attention(
            q, k_buf, v_buf, vlen_t, k_scale=k_scale, v_scale=v_scale, mem_idx=mem_p1, window=window, sinks=sinks
        )
        ref_p2 = static_kv_decode_attention(
            q, k_buf, v_buf, vlen_t, k_scale=k_scale, v_scale=v_scale, mem_idx=mem_p2, window=window, sinks=sinks
        )

    assert torch.allclose(out_hook.float(), ref_p1.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_kw.float(), ref_p2.float(), atol=1e-5, rtol=1e-5)


def test_lsa_attention_static_cache_guardrails_fallthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mask guardrail (unpadded_decode=False) and sparse-without-slot guardrail (> window)."""
    torch.manual_seed(606)
    b, g, h, dh = 1, 2, 8, 32
    valid_len = 600
    max_len = 1024
    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=256, window=512, sinks=64)
    mod = nn.Module()
    mod.lsa_indexer = idx
    mod.layer_idx = 0
    mod.eval()

    dense_calls: list[int] = []

    def _mock_dense(_m: nn.Module, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor, _mask: Any, **kw: Any) -> Any:
        dense_calls.append(1)
        return _eager_sdpa_ref(q_, k_, v_, scaling=kw.get("scaling")), None

    monkeypatch.setattr(lsa_mod, "_DENSE_FN", [_mock_dense])

    q = torch.randn(b, h, 1, dh, dtype=torch.float32)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.float32)
    v = torch.randn(b, g, valid_len, dh, dtype=torch.float32)
    k_buf, v_buf = _pack_kv_static_native(k, v, max_len)
    vlen_t = torch.tensor([valid_len], dtype=torch.int32)

    # Case A: sparse mode with lsa_slot=None and max_cache_len=1024 > window=512 must NOT silently run dense fast path!
    cache_no_slot = _MockStaticHybridCache(
        {0: k_buf}, {0: v_buf}, vlen_t, lsa_slots={0: None}, unpadded_decode=True, max_cache_len=max_len
    )
    called_static: list[int] = []
    orig_static_fn = lsa_mod.static_kv_decode_attention

    def _spy_static(*a: Any, **kw: Any) -> torch.Tensor:
        called_static.append(1)
        return orig_static_fn(*a, **kw)

    monkeypatch.setattr(lsa_mod, "static_kv_decode_attention", _spy_static)

    with torch.no_grad():
        out_sparse_fallback, _ = lsa_attention(mod, q, k, v, past_key_values=cache_no_slot)
    assert len(called_static) == 0, "Sparse mode without lsa_slot and max_cache_len > window must fall through!"
    assert out_sparse_fallback.shape == (b, 1, h, dh)

    # Case B: sparse mode with lsa_slot=None and max_cache_len=512 <= window=512 CAN safely use dense fast path!
    cache_short = _MockStaticHybridCache(
        {0: k_buf[:, :, :512, :]},
        {0: v_buf[:, :, :512, :]},
        torch.tensor([300], dtype=torch.int32),
        lsa_slots={0: None},
        unpadded_decode=True,
        max_cache_len=512,
    )
    with torch.no_grad():
        out_short, _ = lsa_attention(mod, q, k_buf[:, :, :512, :], v_buf[:, :, :512, :], past_key_values=cache_short)
    assert len(called_static) == 1
    assert torch.allclose(out_short, _eager_sdpa_ref(q, k[:, :, :300, :], v[:, :, :300, :]), atol=1e-5, rtol=1e-5)

    # Case C: dense mode with attention_mask != None and unpadded_decode=False must fall through to masked dense!
    idx.cfg.mode = "dense"
    cache_padded = _MockStaticHybridCache(
        {0: k_buf}, {0: v_buf}, vlen_t, unpadded_decode=False, max_cache_len=max_len
    )
    mask = torch.zeros((b, 1, 1, valid_len), dtype=torch.float32)
    with torch.no_grad():
        lsa_attention(mod, q, k, v, attention_mask=mask, past_key_values=cache_padded)
    assert len(called_static) == 1
    assert len(dense_calls) == 1


@pytest.mark.skipif(not _HAS_FP8, reason="requires torch.float8_e4m3fn")
def test_lsa_attention_static_fp8_fallthrough_preserves_scales_and_masks_poisoned_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for #865 Finding 1: raw FP8 k_buf/v_buf with poisoned 0x7F/NaN tail on fallthrough."""
    torch.manual_seed(617)
    b, g, h, dh = 2, 2, 16, 64
    valid_len = 700
    max_len = 1024
    window, sinks, block_size = 512, 64, 256

    def _masked_dense_ref(
        _m: nn.Module,
        q_: torch.Tensor,
        k_: torch.Tensor,
        v_: torch.Tensor,
        mask_: torch.Tensor | None,
        **kw: Any,
    ) -> tuple[torch.Tensor, None]:
        sc = q_.shape[-1] ** -0.5 if kw.get("scaling") is None else float(kw["scaling"])
        k_rep = k_.repeat_interleave(q_.shape[1] // k_.shape[1], dim=1)
        v_rep = v_.repeat_interleave(q_.shape[1] // v_.shape[1], dim=1)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_.float(), k_rep.float()) * sc
        if mask_ is not None:
            scores = scores + mask_.float()
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", attn, v_rep.float())
        return out.transpose(1, 2).contiguous().to(q_.dtype), None

    monkeypatch.setattr(lsa_mod, "_DENSE_FN", [_masked_dense_ref])

    # Non-unit magnitude so dropping k_scale/v_scale is immediately huge (v_max ~ 180 vs raw FP8 448)!
    q = torch.randn(b, h, 1, dh, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16) * 1.5
    v = torch.randn(b, g, valid_len, dh, dtype=torch.bfloat16) * 50.0
    k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
    k_deq = (k_buf[:, :, :valid_len, :].float() * k_scale[:, :, :valid_len, :]).to(q.dtype)
    v_deq = (v_buf[:, :, :valid_len, :].float() * v_scale[:, :, :valid_len, :]).to(q.dtype)
    vlen_t = torch.tensor([valid_len], dtype=torch.int32)

    # (a) unpadded_decode=False + 4D attention_mask (masking left-pad [0..8) and tail [valid_len..max_len))
    idx_dense = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=window, sinks=sinks)
    idx_dense.cfg.mode = "dense"
    mod_dense = nn.Module()
    mod_dense.lsa_indexer = idx_dense
    mod_dense.layer_idx = 0
    mod_dense.eval()

    cache_masked = _MockStaticHybridCache(
        {0: k_buf},
        {0: v_buf},
        vlen_t,
        k_scales={0: k_scale},
        v_scales={0: v_scale},
        unpadded_decode=False,
        max_cache_len=max_len,
    )
    mask_full = torch.zeros((b, 1, 1, max_len), dtype=q.dtype)
    mask_full[:, :, :, :8] = -1e4
    mask_full[:, :, :, valid_len:] = -1e4

    guard = _ZeroHostSyncGuard()
    with torch.no_grad(), guard:
        out_masked, _ = lsa_attention(
            mod_dense, q, k_buf, v_buf, attention_mask=mask_full, past_key_values=cache_masked
        )
    assert not guard.violations, f"Masked static fallthrough must remain zero-sync: {guard.violations}"
    assert torch.isfinite(out_masked).all(), "Poisoned 0x7F/NaN tail leaked on unpadded_decode=False fallthrough!"
    ref_masked, _ = _masked_dense_ref(mod_dense, q, k_deq, v_deq, mask_full[:, :, :, :valid_len])
    assert torch.allclose(out_masked.float(), ref_masked.float(), atol=5e-2, rtol=1e-2)
    assert _cosine(out_masked, ref_masked) > 0.9999

    # (b) sparse mode with lsa_slot=None (max_cache_len=1024 > window=512) & raw FP8 k_buf/v_buf
    idx_sparse = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=window, sinks=sinks, num_select=16)
    mod_sparse = nn.Module()
    mod_sparse.lsa_indexer = idx_sparse
    mod_sparse.layer_idx = 0
    mod_sparse.eval()

    cache_no_slot = _MockStaticHybridCache(
        {0: k_buf},
        {0: v_buf},
        vlen_t,
        k_scales={0: k_scale},
        v_scales={0: v_scale},
        lsa_slots={0: None},
        unpadded_decode=True,
        max_cache_len=max_len,
    )
    with torch.no_grad():
        out_sp_fall, _ = lsa_attention(mod_sparse, q, k_buf, v_buf, past_key_values=cache_no_slot)
        ref_sp_eager, _ = lsa_attention(mod_sparse, q, k_deq, v_deq)
    assert torch.isfinite(out_sp_fall).all(), "Poisoned FP8 tail leaked on sparse-no-slot fallthrough!"
    assert torch.allclose(out_sp_fall.float(), ref_sp_eager.float(), atol=1e-2, rtol=1e-2)
    assert _cosine(out_sp_fall, ref_sp_eager) > 0.99995

    # (c) sparse mode with per_head_select=True & raw FP8 k_buf/v_buf
    cfg_ph = LSAConfig(
        mode="sparse",
        index_dim=32,
        index_on="nope",
        rotary_dim=dh // 4,
        pool=4,
        block_size=block_size,
        avg_bucket_keys=8,
        max_bucket_keys=32,
        num_select=12,
        window=window,
        sinks=sinks,
        per_head_select=True,
        max_selected_keys=4096,
    )
    idx_ph = LSAIndexer(h, g, dh, cfg_ph, layer_id=0)
    mod_ph = nn.Module()
    mod_ph.lsa_indexer = idx_ph
    mod_ph.layer_idx = 0
    mod_ph.eval()
    with torch.no_grad():
        out_ph_fall, _ = lsa_attention(mod_ph, q, k_buf, v_buf, past_key_values=cache_no_slot)
        ref_ph_eager, _ = lsa_attention(mod_ph, q, k_deq, v_deq)
    assert torch.isfinite(out_ph_fall).all()
    assert torch.allclose(out_ph_fall.float(), ref_ph_eager.float(), atol=1e-2, rtol=1e-2)
    assert _cosine(out_ph_fall, ref_ph_eager) > 0.99995

    # (d) Tq > 1 (query.shape[2] == 4) fallthrough with raw FP8 k_buf/v_buf & poisoned tail
    q_multi = torch.randn(b, h, 4, dh, dtype=torch.bfloat16)
    with torch.no_grad():
        out_multi, _ = lsa_attention(mod_dense, q_multi, k_buf, v_buf, past_key_values=cache_no_slot)
        ref_multi, _ = lsa_attention(mod_dense, q_multi, k_deq, v_deq)
    assert torch.isfinite(out_multi).all()
    assert out_multi.shape == (b, 4, h, dh)
    assert torch.allclose(out_multi.float(), ref_multi.float(), atol=5e-2, rtol=1e-2)
    assert _cosine(out_multi, ref_multi) > 0.9999


def test_lsa_manager_clear_cache_and_uninstall_clears_active_pkv_ref() -> None:
    """Regression test for #865 Finding 2: idx._active_pkv is authoritative and _active_pkv_ref is cleared."""
    idx = _make_lsa_indexer(h=8, g=2, dh=32, block_size=64, window=128, sinks=16)
    mod_indexed = nn.Module()
    mod_indexed.lsa_indexer = idx
    mod_indexed.layer_idx = 0
    object.__setattr__(idx, "_owners", [mod_indexed])

    mod_unindexed = nn.Module()
    mod_unindexed.layer_idx = 1

    k_buf = torch.zeros((1, 2, 64, 32), dtype=torch.float32)
    static_cache = _MockStaticHybridCache({0: k_buf, 1: k_buf}, {0: k_buf, 1: k_buf}, torch.tensor([8]))

    h_idx = mod_indexed.register_forward_pre_hook(_make_attn_pkv_pre_hook(idx), with_kwargs=True)
    h_unidx = mod_unindexed.register_forward_pre_hook(_make_attn_pkv_pre_hook(None), with_kwargs=True)

    # Trigger pre-hooks directly
    _make_attn_pkv_pre_hook(idx)(mod_indexed, (), {"past_key_values": static_cache})
    _make_attn_pkv_pre_hook(None)(mod_unindexed, (), {"past_key_values": static_cache})
    assert _resolve_active_static_pkv(mod_indexed, idx, {}) is static_cache
    assert _resolve_active_static_pkv(mod_unindexed, None, {}) is static_cache

    # Even if mod_indexed._active_pkv_ref were stale, clearing idx._active_pkv alone invalidates resolution
    idx._active_pkv = (None, None, False)
    assert _resolve_active_static_pkv(mod_indexed, idx, {}) is None

    # Restore and test LSAManager.clear_cache() + uninstall() on BOTH indexed & non-indexed hooked modules
    _make_attn_pkv_pre_hook(idx)(mod_indexed, (), {"past_key_values": static_cache})
    _make_attn_pkv_pre_hook(None)(mod_unindexed, (), {"past_key_values": static_cache})
    mgr = LSAManager(
        nn.Module(),
        idx.cfg,
        {0: idx},
        prev_impl="sdpa",
        set_impl=lambda _n: None,
        hooks=[h_idx, h_unidx],
        hooked_modules=[mod_indexed, mod_unindexed],
    )
    mgr.clear_cache()
    assert _resolve_active_static_pkv(mod_indexed, idx, {}) is None
    assert _resolve_active_static_pkv(mod_unindexed, None, {}) is None
    assert getattr(mod_indexed, "_active_pkv_ref", None) is None
    assert getattr(mod_unindexed, "_active_pkv_ref", None) is None

    # Re-populate then uninstall -> removes _active_pkv_ref from BOTH modules cleanly
    _make_attn_pkv_pre_hook(idx)(mod_indexed, (), {"past_key_values": static_cache})
    _make_attn_pkv_pre_hook(None)(mod_unindexed, (), {"past_key_values": static_cache})
    mgr.uninstall()
    assert not hasattr(mod_indexed, "lsa_indexer")
    assert not hasattr(mod_indexed, "_active_pkv_ref")
    assert not hasattr(mod_unindexed, "_active_pkv_ref")


# ============================================================================ 5. CUDA + Triton + CUDAGraph Tests


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires CUDA GPU")
@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("dh", [64, 128, 256])
def test_cuda_triton_static_kv_write_parity(use_fp8: bool, dh: int) -> None:
    torch.manual_seed(701 + dh + (100 if use_fp8 else 0))
    dev = torch.device("cuda")
    b, g, max_len = 3, 2, 64
    ks = torch.randn(b, g, 12, dh, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(b, g, 12, dh, device=dev, dtype=torch.bfloat16)

    if use_fp8:
        k_tri = torch.zeros((b, g, max_len, dh), device=dev, dtype=_FP8_DTYPE)
        v_tri = torch.zeros((b, g, max_len, dh), device=dev, dtype=_FP8_DTYPE)
        ks_tri = torch.zeros((b, g, max_len, 1), device=dev, dtype=torch.float32)
        vs_tri = torch.zeros((b, g, max_len, 1), device=dev, dtype=torch.float32)
    else:
        k_tri = torch.zeros((b, g, max_len, dh), device=dev, dtype=torch.bfloat16)
        v_tri = torch.zeros((b, g, max_len, dh), device=dev, dtype=torch.bfloat16)
        ks_tri = vs_tri = None

    for t in range(12):
        pos = torch.tensor([t], device=dev, dtype=torch.int64)
        static_kv_write_inplace(
            ks[:, :, t : t + 1, :],
            vs[:, :, t : t + 1, :],
            k_tri,
            v_tri,
            pos,
            k_scale=ks_tri,
            v_scale=vs_tri,
        )

    if use_fp8:
        assert ks_tri is not None and vs_tri is not None
        k_deq = k_tri[:, :, :12, :].float() * ks_tri[:, :, :12, :]
        v_deq = v_tri[:, :, :12, :].float() * vs_tri[:, :, :12, :]
        k_slot = _FP8Slot.from_float(ks).dequantize(torch.float32)
        v_slot = _FP8Slot.from_float(vs).dequantize(torch.float32)
        assert _cosine(k_deq, k_slot) > 0.9999
        assert _cosine(v_deq, v_slot) > 0.9999
    else:
        assert torch.equal(k_tri[:, :, :12, :], ks)
        assert torch.equal(v_tri[:, :, :12, :], vs)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires CUDA GPU")
@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("dh", [128, 256])
@pytest.mark.parametrize("hg", [1, 8, 24])
@pytest.mark.parametrize("valid_len", [0, 1, 17, 256, 513, 1024])
def test_cuda_triton_static_kv_decode_dense_splitkv_parity(
    use_fp8: bool, dh: int, hg: int, valid_len: int
) -> None:
    torch.manual_seed(801 + dh + hg * 13 + valid_len + (1000 if use_fp8 else 0))
    dev = torch.device("cuda")
    b, g, max_len = 2, 2, 2048
    h = g * hg
    q = torch.randn(b, h, 1, dh, device=dev, dtype=torch.bfloat16)
    k = torch.randn(b, g, max(valid_len, 1), dh, device=dev, dtype=torch.bfloat16)[:, :, :valid_len, :]
    v = torch.randn(b, g, max(valid_len, 1), dh, device=dev, dtype=torch.bfloat16)[:, :, :valid_len, :]

    if use_fp8:
        k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
    else:
        k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)
        k_scale = v_scale = None

    vlen_t = torch.tensor([valid_len], device=dev, dtype=torch.int32)
    sc = dh ** -0.5

    out_triton = static_kv_decode_attention(q, k_buf, v_buf, vlen_t, k_scale=k_scale, v_scale=v_scale, scaling=sc)
    out_pt = _pytorch_static_kv_decode_attention(
        q, k_buf, v_buf, vlen_t, k_scale=k_scale, v_scale=v_scale, scaling=sc
    )

    assert torch.isfinite(out_triton).all(), "Triton Split-KV leaked poisoned NaN/Inf beyond valid_len!"
    max_abs = float((out_triton.float() - out_pt.float()).abs().max())
    assert max_abs < 1e-2, f"Dense Split-KV max_abs={max_abs:.5f} (fp8={use_fp8}, dh={dh}, hg={hg}, vlen={valid_len})"
    if valid_len > 0:
        assert _cosine(out_triton, out_pt) > 0.9999


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires CUDA GPU")
@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize("dh", [128, 256])
@pytest.mark.parametrize("valid_len", [1, 256, 512, 700, 1024, 1500])
def test_cuda_triton_static_kv_decode_sparse_dlsa_parity(use_fp8: bool, dh: int, valid_len: int) -> None:
    torch.manual_seed(901 + dh + valid_len + (1000 if use_fp8 else 0))
    dev = torch.device("cuda")
    b, g, h, max_len = 2, 2, 16, 2048
    window, sinks, block_size = 512, 64, 256
    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=window, sinks=sinks, num_select=16).to(dev)

    q = torch.randn(b, h, 1, dh, device=dev, dtype=torch.bfloat16)
    k = torch.randn(b, g, valid_len, dh, device=dev, dtype=torch.bfloat16)
    v = torch.randn(b, g, valid_len, dh, device=dev, dtype=torch.bfloat16)

    if use_fp8:
        k_buf, v_buf, k_scale, v_scale = _quantize_kv_static_fp8(k, v, max_len, poison_tail=True)
    else:
        k_buf, v_buf = _pack_kv_static_native(k, v, max_len, poison_tail=True)
        k_scale = v_scale = None

    lsa_buf = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device=dev)
    lsa_buf.sync_from_static_kv(idx, k_buf, k_scale, valid_len, dequant_dtype=q.dtype)
    vlen_t = torch.tensor([valid_len], device=dev, dtype=torch.int32)
    sc = dh ** -0.5

    with torch.no_grad():
        mem_idx = lsa_buf.select_mem_idx_graph_safe(idx, q, vlen_t, cur_pass=1)
        out_triton = static_kv_decode_attention(
            q,
            k_buf,
            v_buf,
            vlen_t,
            k_scale=k_scale,
            v_scale=v_scale,
            scaling=sc,
            mem_idx=mem_idx,
            window=window,
            sinks=sinks,
        )
        out_pt = _pytorch_static_kv_decode_attention(
            q,
            k_buf,
            v_buf,
            vlen_t,
            k_scale=k_scale,
            v_scale=v_scale,
            scaling=sc,
            mem_idx=mem_idx,
            window=window,
            sinks=sinks,
        )

    assert torch.isfinite(out_triton).all(), "Triton sparse D-LSA leaked poisoned NaN/Inf!"
    max_abs = float((out_triton.float() - out_pt.float()).abs().max())
    assert max_abs < 1e-2, f"Sparse Triton max_abs={max_abs:.5f} (fp8={use_fp8}, dh={dh}, vlen={valid_len})"
    assert _cosine(out_triton, out_pt) > 0.9999


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires CUDA GPU")
@pytest.mark.parametrize("use_fp8", [False, True])
def test_cuda_graph_capture_and_multistep_replay_crossing_window(use_fp8: bool) -> None:
    """Capture ONE CUDA Graph (write + select_mem_idx + sparse decode) and replay valid_len 1 -> 800."""
    torch.manual_seed(1234 + (500 if use_fp8 else 0))
    dev = torch.device("cuda")
    b, g, h, dh = 1, 2, 16, 128
    max_len = 1024
    window, sinks, block_size = 512, 64, 256
    total_steps = 800
    sc = dh ** -0.5

    idx = _make_lsa_indexer(h=h, g=g, dh=dh, block_size=block_size, window=window, sinks=sinks, num_select=16).to(dev)
    lsa_buf = StaticLSABucketBuffer(idx, batch_size=b, max_cache_len=max_len, device=dev)

    # Static GPU buffers with fixed addresses across capture & replay
    static_q = torch.zeros((b, h, 1, dh), device=dev, dtype=torch.bfloat16)
    static_k_new = torch.zeros((b, g, 1, dh), device=dev, dtype=torch.bfloat16)
    static_v_new = torch.zeros((b, g, 1, dh), device=dev, dtype=torch.bfloat16)
    cache_pos = torch.zeros((1,), device=dev, dtype=torch.int64)
    valid_len = torch.ones((1,), device=dev, dtype=torch.int32)

    if use_fp8:
        k_buf = torch.zeros((b, g, max_len, dh), device=dev, dtype=_FP8_DTYPE)
        v_buf = torch.zeros((b, g, max_len, dh), device=dev, dtype=_FP8_DTYPE)
        k_scale: torch.Tensor | None = torch.ones((b, g, max_len, 1), device=dev, dtype=torch.float32)
        v_scale: torch.Tensor | None = torch.ones((b, g, max_len, 1), device=dev, dtype=torch.float32)
    else:
        k_buf = torch.zeros((b, g, max_len, dh), device=dev, dtype=torch.bfloat16)
        v_buf = torch.zeros((b, g, max_len, dh), device=dev, dtype=torch.bfloat16)
        k_scale = v_scale = None

    def _decode_step() -> torch.Tensor:
        static_kv_write_inplace(
            static_k_new, static_v_new, k_buf, v_buf, cache_pos, k_scale=k_scale, v_scale=v_scale
        )
        mem_idx = lsa_buf.select_mem_idx_graph_safe(idx, static_q, valid_len, cur_pass=1)
        return static_kv_decode_attention(
            static_q,
            k_buf,
            v_buf,
            valid_len,
            k_scale=k_scale,
            v_scale=v_scale,
            scaling=sc,
            mem_idx=mem_idx,
            window=window,
            sinks=sinks,
        )

    # Warmup on dedicated capture stream, then capture ONCE!
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            cache_pos.fill_(0)
            valid_len.fill_(1)
            _ = _decode_step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), torch.no_grad():
        static_out = _decode_step()

    # Reset all buffers in-place (ZERO recapture!) and poison tail to verify bounds during replay
    lsa_buf.reset()
    if use_fp8:
        assert k_scale is not None and v_scale is not None
        k_buf.view(torch.uint8).fill_(0x7F)
        v_buf.view(torch.uint8).fill_(0x7F)
        k_scale.fill_(float("nan"))
        v_scale.fill_(float("inf"))
    else:
        k_buf.fill_(float("nan"))
        v_buf.fill_(float("inf"))

    all_q = torch.randn(b, h, total_steps, dh, device=dev, dtype=torch.bfloat16)
    all_k = torch.randn(b, g, total_steps, dh, device=dev, dtype=torch.bfloat16)
    all_v = torch.randn(b, g, total_steps, dh, device=dev, dtype=torch.bfloat16)

    # Replay 800 steps with ZERO graph recapture, crossing block boundaries (256, 512, 768) & window (512)!
    check_steps = {1, 17, 256, 511, 512, 513, 576, 650, 768, 799, 800}
    with torch.no_grad():
        for step in range(total_steps):
            vlen_py = step + 1
            static_q.copy_(all_q[:, :, step : step + 1, :])
            static_k_new.copy_(all_k[:, :, step : step + 1, :])
            static_v_new.copy_(all_v[:, :, step : step + 1, :])
            cache_pos.fill_(step)
            valid_len.fill_(vlen_py)

            graph.replay()

            if vlen_py in check_steps:
                got = static_out.clone()
                assert torch.isfinite(got).all(), f"NaN/Inf during CUDAGraph replay at valid_len={vlen_py}"
                mem_ref = lsa_buf.select_mem_idx_graph_safe(idx, static_q, valid_len, cur_pass=1)
                ref = _pytorch_static_kv_decode_attention(
                    static_q,
                    k_buf,
                    v_buf,
                    valid_len,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    scaling=sc,
                    mem_idx=mem_ref,
                    window=window,
                    sinks=sinks,
                )
                max_abs = float((got.float() - ref.float()).abs().max())
                assert max_abs < 1e-2, f"CUDAGraph parity mismatch at valid_len={vlen_py}: max_abs={max_abs:.5f}"
                assert _cosine(got, ref) > 0.9999

            # Incrementally sync newly completed block after decode step (identical to engine.py contract)
            if vlen_py % block_size == 0:
                lsa_buf.sync_from_static_kv(idx, k_buf, k_scale, vlen_py, dequant_dtype=static_q.dtype)

    assert lsa_buf.synced_blocks == total_steps // block_size
    assert math.isfinite(float(static_out.float().norm().item()))
