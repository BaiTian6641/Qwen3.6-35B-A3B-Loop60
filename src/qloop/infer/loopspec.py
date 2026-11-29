"""Stage U3: `LoopSpec` (`arXiv:2609.17184`) + `Floodgates` (`arXiv:2611.33896`) Serving Engine.

Self-speculative `d=1 -> d=2` serving over a single `OptimizedLoopInferenceEngine` weight graph:
  * **Zero extra draft weights:** Uses the model's own `draft_passes` (default `d=1`, 40L) pass as
    the speculative drafter and verifies in ONE parallel `verify_passes` (default `d=2`, 64L)
    forward pass over `[pending_tok, x_1, ..., x_k]`.
  * **100% lossless `exact_loopspec` mode:** Greedy exact matching (`temperature == 0`) and
    Leviathan/Chen rejection sampling (`temperature > 0`) with free bonus token emission on full
    acceptance, adaptive draft length `gamma in [min_gamma, max_gamma]`, and bit-exact hybrid
    recurrent+KV rollback/commit-replay on partial rejection.
  * **`Floodgates` `selective_depth` mode:** Entropy- & confidence-gated token-level depth
    escalation (`H(p_{d=1}) <= entropy_threshold` and `max(p_{d=1}) >= confidence_threshold` ->
    commit `d=1`; else restore `(pos, S_pos)` and escalate to `d=2`).
  * **Compact hybrid snapshot/rollback (`snapshot_hybrid_state`, `restore_hybrid_state`,
    `crop_hybrid_cache`):** Snapshots ONLY compact recurrent/conv states (`conv_states`,
    `recurrent_states`, optional `cache.engram_conv_states` / `AnchoredMoEEngramBank` conv states)
    — NEVER deep-copying full-attention KV tensors — and crops KV caches + clears `lsa_manager`
    index caches in sync.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..model.introspect import FULL, attention_module, find_children
from .engine import OptimizedLoopInferenceEngine, QuantizedHybridCache, _sample_next_token

_VALID_MODES: tuple[str, ...] = ("exact_loopspec", "selective_depth")


# ============================================================================ configs & telemetry

@dataclass
class LoopSpecConfig:
    """Configuration for `LoopSpecEngine` (`exact_loopspec` and `selective_depth` modes)."""

    draft_passes: int = 1
    verify_passes: int = 2
    gamma: int = 4
    min_gamma: int = 1
    max_gamma: int = 8
    adaptive_gamma: bool = True
    mode: str = "exact_loopspec"            # "exact_loopspec" | "selective_depth"
    entropy_threshold: float = 0.65
    confidence_threshold: float = 0.85
    reuse_d1_prefix: bool = True            # selective_depth: reuse d=1 prelude+core hidden state on escalation
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 128
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None

    def validate(self) -> None:
        dp = int(self.draft_passes)
        vp = int(self.verify_passes)
        if not (1 <= dp < vp):
            raise ValueError(
                f"draft_passes and verify_passes must satisfy 1 <= draft_passes < verify_passes, "
                f"got draft_passes={self.draft_passes}, verify_passes={self.verify_passes}"
            )
        min_g = int(self.min_gamma)
        max_g = int(self.max_gamma)
        g = int(self.gamma)
        if min_g < 1:
            raise ValueError(f"min_gamma must be >= 1, got {self.min_gamma}")
        if max_g < min_g:
            raise ValueError(f"max_gamma ({self.max_gamma}) must be >= min_gamma ({self.min_gamma})")
        if not (min_g <= g <= max_g):
            raise ValueError(f"gamma ({self.gamma}) must be in [min_gamma={min_g}, max_gamma={max_g}]")
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode!r}")
        ent = float(self.entropy_threshold)
        if not math.isfinite(ent) or ent < 0.0:
            raise ValueError(f"entropy_threshold must be finite and >= 0, got {self.entropy_threshold}")
        conf = float(self.confidence_threshold)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"confidence_threshold must be finite and in [0, 1], got {self.confidence_threshold}")
        temp = float(self.temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature}")
        if int(self.top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        tp = float(self.top_p)
        if not math.isfinite(tp) or not (0.0 < tp <= 1.0):
            raise ValueError(f"top_p must be finite and in (0, 1], got {self.top_p}")
        if int(self.max_new_tokens) < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}")


@dataclass
class LoopSpecMetrics:
    """Telemetry for `LoopSpecEngine` speculative and selective-depth generation runs."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    mode: str = "exact_loopspec"
    draft_passes: int = 1
    verify_passes: int = 2
    draft_steps: int = 0
    verify_steps: int = 0
    commit_replay_steps: int = 0
    total_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    bonus_tokens: int = 0
    acceptance_rate: float = 0.0
    mean_accepted_per_verify: float = 0.0
    d1_only_tokens: int = 0
    d2_escalated_tokens: int = 0
    d1_prefix_reused_steps: int = 0
    effective_passes_per_token: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


@dataclass
class LoopSpecResult:
    """Output of `LoopSpecEngine.generate`, supporting attribute and dict access."""

    text: str
    token_ids: list[int]
    prompt_token_ids: list[int] = field(default_factory=list)
    finish_reason: str = "length"
    stop_token_id: int | None = None
    metrics: LoopSpecMetrics = field(default_factory=LoopSpecMetrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "token_ids": list(self.token_ids),
            "prompt_token_ids": list(self.prompt_token_ids),
            "finish_reason": self.finish_reason,
            "stop_token_id": self.stop_token_id,
            "metrics": self.metrics.to_dict(),
        }

    def keys(self) -> tuple[str, ...]:
        return ("text", "token_ids", "prompt_token_ids", "finish_reason", "stop_token_id", "metrics")

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if hasattr(self.metrics, key):
            return getattr(self.metrics, key)
        raise KeyError(key)


# ============================================================================ hybrid state snapshot & rollback

@dataclass
class HybridStateSnapshot:
    """Compact snapshot of hybrid recurrent/conv states (ZERO full-attention KV tensor copies)."""

    seq_len: int
    conv_states: list[Any] | None = None
    recurrent_states: list[Any] | None = None
    layer_conv_states: dict[int, Any] = field(default_factory=dict)
    layer_recurrent_states: dict[int, Any] = field(default_factory=dict)
    cache_engram_conv_states: Any = None
    has_cache_engram_conv_states: bool = False
    engram_bank_conv_states: dict[str, dict[int, Any]] = field(default_factory=dict)


def _clone_compact_state(obj: Any) -> Any:
    """Clone a compact recurrent/conv state object (Tensor, `HSSDCacheState`, `EngramConvState`, etc.)."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    clone_fn = getattr(obj, "clone", None)
    if callable(clone_fn):
        return clone_fn()
    if isinstance(obj, list):
        return [_clone_compact_state(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_compact_state(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _clone_compact_state(v) for k, v in obj.items()}
    if hasattr(obj, "__len__") and hasattr(obj, "__getitem__") and not isinstance(obj, (str, bytes)):
        try:
            return [_clone_compact_state(obj[i]) for i in range(len(obj))]
        except (TypeError, KeyError, IndexError):
            pass
    return obj


def _extract_layer_state_attr(layer: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        val = getattr(layer, name, None)
        if val is not None:
            return _clone_compact_state(val)
    return None


def _restore_layer_state_attr(layer: Any, names: tuple[str, ...], val: Any) -> None:
    cloned = _clone_compact_state(val)
    for name in names:
        if not hasattr(layer, name):
            continue
        cur = getattr(layer, name, None)
        if isinstance(cur, list) and isinstance(cloned, list):
            cur[:] = cloned
            return
        if (
            cur is not None
            and isinstance(cloned, list)
            and hasattr(cur, "__len__")
            and hasattr(cur, "__setitem__")
            and len(cur) == len(cloned)
        ):
            for i, item in enumerate(cloned):
                cur[i] = item
            return
        try:
            setattr(layer, name, cloned)
            return
        except AttributeError:
            continue


def cache_seq_len(cache: Any) -> int:
    """Return the current KV/sequence length of `ToyHybridCache`, `QuantizedHybridCache`, or HF `Cache`."""
    if cache is None:
        return 0
    get_len = getattr(cache, "get_seq_length", None)
    if callable(get_len):
        try:
            val = get_len()
            if val is not None:
                return int(val)
        except (TypeError, ValueError, IndexError):
            pass
    k_slots = getattr(cache, "_k_slots", None)
    if isinstance(k_slots, (list, tuple)):
        for sl in k_slots:
            if sl is not None and hasattr(sl, "seq_len"):
                return int(sl.seq_len)
    kc = getattr(cache, "key_cache", None)
    if isinstance(kc, (list, tuple)):
        for t in kc:
            if isinstance(t, torch.Tensor):
                return int(t.shape[-2])
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple, nn.ModuleList)):
        for lyr in layers:
            k_t = getattr(lyr, "keys", None)
            if isinstance(k_t, torch.Tensor):
                return int(k_t.shape[-2])
    rec = getattr(cache, "recurrent_states", None)
    if isinstance(rec, (list, tuple)):
        for rs in rec:
            sc = getattr(rs, "step_count", None)
            if isinstance(sc, torch.Tensor) and sc.numel() > 0:
                return int(sc.max().item())
    return 0


def _truncate_lsa_cache(
    lsa_manager: Any,
    target_len: int,
    *,
    cache: Any = None,
    layer_ids: set[int] | None = None,
) -> None:
    """Smart O(1) D-LSA `BucketIndex` rollback preservation.

    Completed blocks `[0 .. (target_len // block_size) * block_size)` are immutable under causal
    attention and NEVER depend on rolled-back suffix tokens `>= target_len`. Instead of wiping the
    entire `128K-1M` `BucketIndex` on every draft-verify rollback:
      * Entries with `last_tk <= target_len` and `n_blocks <= valid_blocks` stay untouched.
      * Entries with `n_blocks <= valid_blocks` and `last_tk > target_len` keep their full
        assembled `BucketIndex` intact and only reset `last_tk = target_len` so the next decode
        step (`tk > target_len`) hits in O(1).
      * Entries where `target_len` crossed below a `block_size` boundary (`n_blocks > valid_blocks`)
        slice cached block tensors to `valid_blocks` in O(1) (or evict if `valid_blocks == 0`),
        ensuring zero stale keys beyond `target_len` can ever be returned.
    """
    target = max(0, int(target_len))
    indexers = getattr(lsa_manager, "indexers", None)
    if not isinstance(indexers, dict):
        clear_fn = getattr(lsa_manager, "clear_cache", None)
        if callable(clear_fn):
            clear_fn()
        return

    cache_id = id(cache) if cache is not None else None
    for lid, ix in indexers.items():
        if layer_ids is not None and int(lid) not in layer_ids:
            continue
        ix_cache = getattr(ix, "_cache", None)
        bs = int(getattr(getattr(ix, "cfg", None), "block_size", 0) or 0)
        if not isinstance(ix_cache, dict) or bs <= 0:
            if isinstance(ix_cache, dict):
                ix_cache.clear()
            last_sel = getattr(ix, "last_selected_buckets", None)
            if isinstance(last_sel, dict):
                last_sel.clear()
            continue

        valid_blocks = target // bs
        for lkey, ent in list(ix_cache.items()):
            # Leave cached indices belonging to other live cache objects untouched
            if (
                cache_id is not None
                and isinstance(lkey, tuple)
                and len(lkey) >= 2
                and lkey[0] == "pkv"
                and lkey[1] != cache_id
            ):
                owner_ref = getattr(ent, "owner_ref", None)
                owner = owner_ref() if callable(owner_ref) else None
                if owner is not None and owner is not cache:
                    continue

            ent_last_tk = int(getattr(ent, "last_tk", 0))
            ent_n_blocks = int(getattr(ent, "n_blocks", 0))
            if ent_last_tk <= target and ent_n_blocks <= valid_blocks:
                continue

            if isinstance(lkey, tuple) and lkey and lkey[0] in ("loop", "tensor"):
                del ix_cache[lkey]
                continue

            if valid_blocks == 0:
                del ix_cache[lkey]
                continue

            if ent_n_blocks <= valid_blocks:
                # Rollback stayed strictly within the unclustered tail: all cached blocks are immutable!
                ent.last_tk = target
                ent.k_ident = (-1, -1)
                ent.loop_ctx_ref = None
                continue

            # Target crossed below a `block_size` boundary: slice cached blocks in O(1) to `valid_blocks`
            labels = getattr(ent, "labels", None)
            slot_labels = getattr(ent, "slot_labels", None)
            slot_counts = getattr(ent, "slot_counts", None)
            unit_members = getattr(ent, "unit_members", None)
            if (
                isinstance(labels, torch.Tensor)
                and labels.ndim == 4
                and labels.shape[2] >= valid_blocks
                and isinstance(slot_labels, torch.Tensor)
                and isinstance(slot_counts, torch.Tensor)
                and isinstance(unit_members, torch.Tensor)
            ):
                ent.n_blocks = valid_blocks
                ent.last_tk = target
                ent.k_ident = (-1, -1)
                ent.loop_ctx_ref = None
                ent.labels = labels[:, :, :valid_blocks]
                ent.slot_labels = slot_labels[:, :, :valid_blocks]
                ent.slot_counts = slot_counts[:, :, :valid_blocks]
                ent.unit_members = unit_members[:, :, :valid_blocks]
                cent = getattr(ent, "centroids", None)
                if isinstance(cent, torch.Tensor) and cent.ndim == 5 and cent.shape[2] >= valid_blocks:
                    ent.centroids = cent[:, :, :valid_blocks]
                else:
                    ent.centroids = None
                ent.assembled = None
            else:
                del ix_cache[lkey]

        last_sel = getattr(ix, "last_selected_buckets", None)
        if isinstance(last_sel, dict):
            last_sel.clear()


def crop_hybrid_cache(
    cache: Any,
    target_len: int,
    *,
    lsa_manager: Any = None,
    preserve_lsa_cache: bool = True,
) -> None:
    """Crop full-attention KV caches back to `target_len` tokens and reconcile `lsa_manager` cache if present.

    Safely supports `QuantizedHybridCache` (including FP8 / Block-64 Hadamard INT4 O(1) slot cropping),
    `ToyHybridCache` (safe truncation of `key_cache`/`value_cache`), `HSSDHybridCache`, and HF `Cache`.
    Does NOT clobber recurrent/conv states on `QuantizedHybridCache` when `target_len == 0`.
    When `preserve_lsa_cache=True` (default), completed D-LSA `BucketIndex` blocks within
    `[0 .. (target_len // block_size) * block_size)` are preserved in O(1) instead of being wiped.
    """
    target = max(0, int(target_len))

    if cache is not None:
        if isinstance(cache, QuantizedHybridCache):
            if target == 0:
                for i in range(cache.num_layers):
                    cache._k_slots[i] = None
                    cache._v_slots[i] = None
                    cache.key_cache[i] = None
                    cache.value_cache[i] = None
            else:
                cache.crop(target)
                # Ensure every layer slot is <= target even if `first_full` was already <= target
                for i in range(cache.num_layers):
                    if cache._kv_seq_len(i) > target:
                        cache._crop_layer(i, target)
        elif hasattr(cache, "crop") and callable(cache.crop):
            cache.crop(target)
        else:
            cropped_kv = False
            for attr in ("key_cache", "value_cache"):
                seq = getattr(cache, attr, None)
                if isinstance(seq, list):
                    cropped_kv = True
                    for i, t in enumerate(seq):
                        if isinstance(t, torch.Tensor):
                            if target == 0:
                                seq[i] = None
                            elif t.shape[-2] > target:
                                seq[i] = t[..., :target, :]
            if not cropped_kv:
                layers = getattr(cache, "layers", None)
                if isinstance(layers, (list, tuple, nn.ModuleList)):
                    for lyr in layers:
                        lyr_crop = getattr(lyr, "crop", None)
                        if callable(lyr_crop):
                            lyr_crop(target)
                            continue
                        for attr in ("keys", "values"):
                            t = getattr(lyr, attr, None)
                            if isinstance(t, torch.Tensor):
                                if target == 0:
                                    setattr(lyr, attr, None)
                                elif t.shape[-2] > target:
                                    setattr(lyr, attr, t[..., :target, :])
            if isinstance(getattr(cache, "_seen_tokens", None), int):
                cache._seen_tokens = min(int(cache._seen_tokens), target)

    if lsa_manager is not None:
        if preserve_lsa_cache:
            _truncate_lsa_cache(lsa_manager, target, cache=cache)
        else:
            clear_fn = getattr(lsa_manager, "clear_cache", None)
            if callable(clear_fn):
                clear_fn()


def snapshot_hybrid_state(
    cache: Any,
    *,
    engram_bank: Any = None,
) -> HybridStateSnapshot:
    """Snapshot ONLY compact recurrent/conv states (NEVER full-attention KV tensors)."""
    seq_len = cache_seq_len(cache)
    conv_states: list[Any] | None = None
    recurrent_states: list[Any] | None = None
    layer_conv_states: dict[int, Any] = {}
    layer_recurrent_states: dict[int, Any] = {}
    cache_engram_conv: Any = None
    has_cache_engram = False
    engram_bank_conv: dict[str, dict[int, Any]] = {}

    if cache is not None:
        raw_conv = getattr(cache, "conv_states", None)
        if isinstance(raw_conv, (list, tuple)):
            conv_states = [_clone_compact_state(x) for x in raw_conv]

        raw_rec = getattr(cache, "recurrent_states", None)
        if isinstance(raw_rec, (list, tuple)):
            recurrent_states = [_clone_compact_state(x) for x in raw_rec]

        # Fallback for HF >= 5.24 caches storing states solely on `cache.layers[i]`
        if conv_states is None and recurrent_states is None:
            layers = getattr(cache, "layers", None)
            if isinstance(layers, (list, tuple, nn.ModuleList)):
                for idx, lyr in enumerate(layers):
                    cs = _extract_layer_state_attr(lyr, ("conv_states", "conv_state"))
                    if cs is not None:
                        layer_conv_states[idx] = cs
                    rs = _extract_layer_state_attr(lyr, ("recurrent_states", "recurrent_state"))
                    if rs is not None:
                        layer_recurrent_states[idx] = rs

        if hasattr(cache, "engram_conv_states"):
            has_cache_engram = True
            cache_engram_conv = _clone_compact_state(cache.engram_conv_states)

    if engram_bank is not None:
        anchors = getattr(engram_bank, "anchors", None)
        if anchors is not None and hasattr(anchors, "items"):
            for key, anc in anchors.items():
                cs_map = getattr(anc, "_conv_states", None)
                engram_bank_conv[str(key)] = (
                    {int(p): _clone_compact_state(st) for p, st in cs_map.items()}
                    if isinstance(cs_map, dict)
                    else {}
                )
        elif hasattr(engram_bank, "_conv_states"):
            cs_map = getattr(engram_bank, "_conv_states", None)
            engram_bank_conv["__self__"] = (
                {int(p): _clone_compact_state(st) for p, st in cs_map.items()}
                if isinstance(cs_map, dict)
                else {}
            )

    return HybridStateSnapshot(
        seq_len=seq_len,
        conv_states=conv_states,
        recurrent_states=recurrent_states,
        layer_conv_states=layer_conv_states,
        layer_recurrent_states=layer_recurrent_states,
        cache_engram_conv_states=cache_engram_conv,
        has_cache_engram_conv_states=has_cache_engram,
        engram_bank_conv_states=engram_bank_conv,
    )


def restore_hybrid_state(
    cache: Any,
    snapshot: HybridStateSnapshot,
    *,
    target_len: int | None = None,
    engram_bank: Any = None,
    lsa_manager: Any = None,
    preserve_lsa_cache: bool = False,
) -> None:
    """Crop full-attention KV caches to `target_len` (default `snapshot.seq_len`), restore compact
    recurrent/conv/Engram states from `snapshot` (preserving `snapshot` immutably for reuse),
    and reconcile `lsa_manager` index caches (preserving unaffected blocks when `preserve_lsa_cache=True`).
    """
    crop_len = snapshot.seq_len if target_len is None else int(target_len)
    # Crop KV FIRST so `crop(0)` on any cache cannot wipe restored recurrent/conv states.
    crop_hybrid_cache(
        cache,
        crop_len,
        lsa_manager=lsa_manager,
        preserve_lsa_cache=preserve_lsa_cache,
    )

    if cache is not None:
        if snapshot.conv_states is not None:
            restored_conv = [_clone_compact_state(x) for x in snapshot.conv_states]
            target_conv = getattr(cache, "conv_states", None)
            if isinstance(target_conv, list):
                target_conv[:] = restored_conv
            else:
                cache.conv_states = restored_conv

        if snapshot.recurrent_states is not None:
            restored_rec = [_clone_compact_state(x) for x in snapshot.recurrent_states]
            target_rec = getattr(cache, "recurrent_states", None)
            if isinstance(target_rec, list):
                target_rec[:] = restored_rec
            else:
                cache.recurrent_states = restored_rec

        if snapshot.layer_conv_states or snapshot.layer_recurrent_states:
            layers = getattr(cache, "layers", None)
            if isinstance(layers, (list, tuple, nn.ModuleList)):
                for idx, val in snapshot.layer_conv_states.items():
                    if 0 <= idx < len(layers):
                        _restore_layer_state_attr(layers[idx], ("conv_states", "conv_state"), val)
                for idx, val in snapshot.layer_recurrent_states.items():
                    if 0 <= idx < len(layers):
                        _restore_layer_state_attr(layers[idx], ("recurrent_states", "recurrent_state"), val)

        if snapshot.has_cache_engram_conv_states:
            restored_ec = _clone_compact_state(snapshot.cache_engram_conv_states)
            cur_ec = getattr(cache, "engram_conv_states", None)
            if isinstance(cur_ec, dict) and isinstance(restored_ec, dict):
                cur_ec.clear()
                cur_ec.update(restored_ec)
            elif isinstance(cur_ec, list) and isinstance(restored_ec, list):
                cur_ec[:] = restored_ec
            else:
                cache.engram_conv_states = restored_ec

    if engram_bank is not None and snapshot.engram_bank_conv_states:
        anchors = getattr(engram_bank, "anchors", None)
        if anchors is not None and hasattr(anchors, "items"):
            for key, anc in anchors.items():
                skey = str(key)
                if skey in snapshot.engram_bank_conv_states:
                    anc._conv_states = {
                        int(p): _clone_compact_state(st)
                        for p, st in snapshot.engram_bank_conv_states[skey].items()
                    }
        elif "__self__" in snapshot.engram_bank_conv_states and hasattr(engram_bank, "_conv_states"):
            engram_bank._conv_states = {
                int(p): _clone_compact_state(st)
                for p, st in snapshot.engram_bank_conv_states["__self__"].items()
            }


def _can_restore_coda_slots(cache: Any, coda_vidxs: Sequence[int]) -> bool:
    """Return True iff `cache` supports per-slot KV + recurrent/conv rollback on `coda_vidxs`."""
    if not coda_vidxs:
        return True
    if cache is None:
        return False
    if isinstance(cache, QuantizedHybridCache):
        return all(0 <= idx < cache.num_layers for idx in coda_vidxs)
    kc = getattr(cache, "key_cache", None)
    vc = getattr(cache, "value_cache", None)
    if (
        not isinstance(getattr(type(cache), "key_cache", None), property)
        and isinstance(kc, list)
        and isinstance(vc, list)
    ):
        return all(0 <= idx < len(kc) and 0 <= idx < len(vc) for idx in coda_vidxs)
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple, nn.ModuleList)):
        return all(0 <= idx < len(layers) for idx in coda_vidxs)
    return False


def _restore_coda_slots(
    cache: Any,
    snapshot: HybridStateSnapshot,
    target_len: int,
    coda_vidxs: Sequence[int],
    *,
    lsa_manager: Any = None,
    coda_phys_layers: set[int] | None = None,
) -> bool:
    """Roll back ONLY coda cache slots (`vidx in coda_vidxs`) to `(target_len, snapshot[vidx])`.

    Prelude and Pass-1..draft_p KV & recurrent/conv states remain untouched so `selective_depth`
    escalation can resume directly from the cached Pass-1 exit hidden state (`h_draft_exit`).
    """
    if not _can_restore_coda_slots(cache, coda_vidxs):
        return False
    target = max(0, int(target_len))

    if cache is not None and coda_vidxs:
        if isinstance(cache, QuantizedHybridCache):
            for idx in coda_vidxs:
                if target == 0:
                    cache._k_slots[idx] = None
                    cache._v_slots[idx] = None
                    cache.key_cache[idx] = None
                    cache.value_cache[idx] = None
                elif cache._kv_seq_len(idx) > target:
                    cache._crop_layer(idx, target)
        else:
            kc = getattr(cache, "key_cache", None)
            vc = getattr(cache, "value_cache", None)
            if (
                not isinstance(getattr(type(cache), "key_cache", None), property)
                and isinstance(kc, list)
                and isinstance(vc, list)
            ):
                for idx in coda_vidxs:
                    for seq in (kc, vc):
                        t = seq[idx]
                        if isinstance(t, torch.Tensor):
                            if target == 0:
                                seq[idx] = None
                            elif t.shape[-2] > target:
                                seq[idx] = t[..., :target, :]
            else:
                layers = getattr(cache, "layers", None)
                if isinstance(layers, (list, tuple, nn.ModuleList)):
                    for idx in coda_vidxs:
                        lyr = layers[idx]
                        lyr_crop = getattr(lyr, "crop", None)
                        if callable(lyr_crop):
                            lyr_crop(target)
                            continue
                        for attr in ("keys", "values"):
                            t = getattr(lyr, attr, None)
                            if isinstance(t, torch.Tensor):
                                if target == 0:
                                    setattr(lyr, attr, None)
                                elif t.shape[-2] > target:
                                    setattr(lyr, attr, t[..., :target, :])

        # Restore compact conv/recurrent states ONLY on `coda_vidxs`
        if snapshot.conv_states is not None:
            target_conv = getattr(cache, "conv_states", None)
            if isinstance(target_conv, list):
                for idx in coda_vidxs:
                    if 0 <= idx < len(target_conv) and idx < len(snapshot.conv_states):
                        target_conv[idx] = _clone_compact_state(snapshot.conv_states[idx])
        if snapshot.recurrent_states is not None:
            target_rec = getattr(cache, "recurrent_states", None)
            if isinstance(target_rec, list):
                for idx in coda_vidxs:
                    if 0 <= idx < len(target_rec) and idx < len(snapshot.recurrent_states):
                        target_rec[idx] = _clone_compact_state(snapshot.recurrent_states[idx])
        if snapshot.layer_conv_states or snapshot.layer_recurrent_states:
            layers = getattr(cache, "layers", None)
            if isinstance(layers, (list, tuple, nn.ModuleList)):
                for idx in coda_vidxs:
                    if idx in snapshot.layer_conv_states and 0 <= idx < len(layers):
                        _restore_layer_state_attr(layers[idx], ("conv_states", "conv_state"),
                                                  snapshot.layer_conv_states[idx])
                    if idx in snapshot.layer_recurrent_states and 0 <= idx < len(layers):
                        _restore_layer_state_attr(layers[idx], ("recurrent_states", "recurrent_state"),
                                                  snapshot.layer_recurrent_states[idx])

    if lsa_manager is not None and coda_phys_layers:
        _truncate_lsa_cache(lsa_manager, target, cache=cache, layer_ids=coda_phys_layers)

    return True


# ============================================================================ sampling & uncertainty helpers

def _logits_to_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert `[V]` logits to a float32 probability vector matching `engine._sample_next_token`."""
    scores = logits.detach().float().reshape(-1)
    if temperature <= 0.0:
        probs = torch.zeros_like(scores)
        probs[int(scores.argmax(dim=-1).item())] = 1.0
        return probs

    scores = scores / float(temperature)
    vocab = int(scores.shape[-1])
    if top_k > 0 and top_k < vocab:
        kth = torch.topk(scores, int(top_k), dim=-1).values[-1]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs_sorted, dim=-1)
        drop_sorted = cumprobs - probs_sorted > float(top_p)
        drop_sorted[0] = False
        sorted_logits = sorted_logits.masked_fill(drop_sorted, float("-inf"))
        scores = torch.empty_like(scores).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = float(probs.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        probs = torch.zeros_like(scores)
        probs[int(logits.detach().float().reshape(-1).argmax(dim=-1).item())] = 1.0
        return probs
    return probs / total


def _entropy_and_confidence(logits: torch.Tensor, *, temperature: float = 0.0) -> tuple[float, float]:
    """Compute Shannon entropy `H(p)` (nats) and top-1 confidence `max(p)` from `[V]` logits."""
    scores = logits.detach().float().reshape(-1)
    if temperature > 0.0:
        scores = scores / float(temperature)
    log_p = F.log_softmax(scores, dim=-1)
    p = log_p.exp()
    terms = torch.where(p > 0.0, p * log_p, torch.zeros_like(p))
    entropy = float((-terms.sum(dim=-1)).clamp_min(0.0).item())
    confidence = float(p.amax(dim=-1).item())
    return entropy, confidence


def _sample_from_probs(
    probs: torch.Tensor,
    *,
    generator: torch.Generator | None,
    rng_device: torch.device,
) -> int:
    p_rng = probs if probs.device == rng_device else probs.to(device=rng_device)
    return int(torch.multinomial(p_rng, num_samples=1, generator=generator).item())


# ============================================================================ LoopSpecEngine

class LoopSpecEngine:
    """Self-speculative `d=1 -> d=2` (`LoopSpec`) and selective-depth (`Floodgates`) serving engine."""

    def __init__(
        self,
        engine: OptimizedLoopInferenceEngine,
        cfg: LoopSpecConfig | None = None,
        *,
        engram_bank: Any = None,
    ) -> None:
        self.engine = engine
        self.cfg = cfg if cfg is not None else LoopSpecConfig()
        self.cfg.validate()

        ctl = engine.loop_controller
        if ctl is None:
            raise ValueError("LoopSpecEngine requires engine.loop_controller is not None")
        max_p = int(ctl.spec.num_passes)
        dp = int(self.cfg.draft_passes)
        vp = int(self.cfg.verify_passes)
        if not (1 <= dp < vp <= max_p):
            raise ValueError(
                f"LoopSpecEngine requires 1 <= draft_passes < verify_passes <= num_passes ({max_p}), "
                f"got draft_passes={dp}, verify_passes={vp}"
            )

        self.engram_bank = (
            engram_bank
            if engram_bank is not None
            else (
                getattr(engine, "engram_bank", None)
                or getattr(engine.backbone, "engram_bank", None)
                or getattr(engine.text_model, "engram_bank", None)
                or getattr(engine.text_model, "engram", None)
                or getattr(engine.outer_model, "engram_bank", None)
            )
        )

    def _decode_text(self, generated: list[int], finish_reason: str) -> str:
        tok = self.engine.tokenizer
        if tok is None or not hasattr(tok, "decode"):
            return ""
        decode_ids = generated[:-1] if (finish_reason == "stop" and generated) else generated
        tok_len = getattr(tok, "vocab_size", None)
        if hasattr(tok, "__len__"):
            tok_len = max(int(tok_len or 0), len(tok))
        if isinstance(tok_len, int) and tok_len > 0:
            decode_ids = [tid for tid in decode_ids if 0 <= tid < tok_len]
        return str(tok.decode(decode_ids, skip_special_tokens=True))

    def _resolve_stops(self, stop_token_ids: Sequence[int] | None, *, ignore_eos: bool) -> set[int]:
        if ignore_eos:
            return set()
        merged: list[int] = [int(t) for t in self.cfg.stop_token_ids]
        if stop_token_ids is not None:
            merged.extend(int(t) for t in stop_token_ids)
        return self.engine._resolve_stop_ids(merged if merged else None)

    @torch.no_grad()
    def generate(
        self,
        prompt: str | Sequence[int] | torch.Tensor,
        *,
        max_new_tokens: int | None = None,
        gamma: int | None = None,
        mode: str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        entropy_threshold: float | None = None,
        confidence_threshold: float | None = None,
        reuse_d1_prefix: bool | None = None,
        stop_token_ids: Sequence[int] | None = None,
        prefill_chunk_size: int | None = None,
        seed: int | None = None,
        ignore_eos: bool = False,
        engram_bank: Any = None,
    ) -> LoopSpecResult:
        """Generate tokens using self-speculative `exact_loopspec` or `Floodgates` `selective_depth`."""
        eng = self.engine
        cfg = self.cfg
        bank = self.engram_bank if engram_bank is None else engram_bank

        use_mode = str(cfg.mode if mode is None else mode)
        if use_mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {use_mode!r}")

        n_new = int(cfg.max_new_tokens if max_new_tokens is None else max_new_tokens)
        if n_new < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {n_new}")

        temp = float(cfg.temperature if temperature is None else temperature)
        tk = int(cfg.top_k if top_k is None else top_k)
        tp = float(cfg.top_p if top_p is None else top_p)
        ent_thresh = float(cfg.entropy_threshold if entropy_threshold is None else entropy_threshold)
        conf_thresh = float(cfg.confidence_threshold if confidence_threshold is None else confidence_threshold)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {temp}")
        if tk < 0:
            raise ValueError(f"top_k must be >= 0, got {tk}")
        if not math.isfinite(tp) or not (0.0 < tp <= 1.0):
            raise ValueError(f"top_p must be finite and in (0, 1], got {tp}")
        if not math.isfinite(ent_thresh) or ent_thresh < 0.0:
            raise ValueError(f"entropy_threshold must be finite and >= 0, got {ent_thresh}")
        if not math.isfinite(conf_thresh) or not (0.0 <= conf_thresh <= 1.0):
            raise ValueError(f"confidence_threshold must be finite and in [0, 1], got {conf_thresh}")

        init_gamma = int(cfg.gamma if gamma is None else gamma)
        if init_gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {init_gamma}")
        min_g = min(int(cfg.min_gamma), init_gamma)
        max_g = max(int(cfg.max_gamma), init_gamma)

        draft_p = int(cfg.draft_passes)
        verify_p = int(cfg.verify_passes)
        stops = self._resolve_stops(stop_token_ids, ignore_eos=ignore_eos)
        use_seed = cfg.seed if seed is None else seed

        device = eng.device
        rng_device = device if device.type == "cuda" else torch.device("cpu")
        gen_rng: torch.Generator | None = None
        if use_seed is not None and temp > 0.0:
            gen_rng = torch.Generator(device=rng_device.type)
            gen_rng.manual_seed(int(use_seed))

        prev_passes = eng.active_passes
        try:
            prompt_ids_2d = eng._encode_prompt(prompt).to(device)
            if prompt_ids_2d.shape[0] != 1:
                raise ValueError(f"LoopSpecEngine.generate expects batch_size == 1, got {prompt_ids_2d.shape[0]}")
            prompt_len = int(prompt_ids_2d.shape[1])

            eng._sync_device()
            t0 = time.perf_counter()

            # Prefill prompt at verify_passes (d=2)
            eng.set_active_passes(verify_p)
            logits_last, cache, _ = eng.prefill(
                prompt_ids_2d,
                chunk_size=prefill_chunk_size,
            )

            eng._sync_device()
            t_prefill_end = time.perf_counter()
            prefill_ms = (t_prefill_end - t0) * 1000.0

            generated: list[int] = []
            finish_reason = "length"
            hit_stop_id: int | None = None

            draft_steps = 0
            verify_steps = 0
            commit_replay_steps = 0
            total_draft_tokens = 0
            accepted_draft_tokens = 0
            bonus_tokens = 0
            d1_only_tokens = 0
            d2_escalated_tokens = 0
            d1_prefix_reused_steps = 0
            use_reuse_prefix = bool(cfg.reuse_d1_prefix if reuse_d1_prefix is None else reuse_d1_prefix)

            if n_new > 0:
                if temp <= 0.0:
                    first_tok = int(logits_last[0, -1, :].float().argmax(dim=-1).item())
                else:
                    # Use engine's exact sampling helper on the rng_device for parity
                    logits_for_sample = (
                        logits_last if logits_last.device == rng_device else logits_last.to(device=rng_device)
                    )
                    first_tok = int(
                        _sample_next_token(
                            logits_for_sample,
                            temperature=temp,
                            top_k=tk,
                            top_p=tp,
                            generator=gen_rng,
                        ).item()
                    )
                generated.append(first_tok)
                pending_tok = first_tok
                if first_tok in stops:
                    finish_reason = "stop"
                    hit_stop_id = first_tok

                if use_mode == "exact_loopspec":
                    cur_gamma = init_gamma
                    while len(generated) < n_new and finish_reason != "stop":
                        k_budget = min(cur_gamma, n_new - len(generated))
                        if k_budget <= 0:
                            break

                        pos = cache_seq_len(cache)
                        snap = snapshot_hybrid_state(cache, engram_bank=bank)

                        # 1) Draft up to k_budget tokens sequentially at draft_passes (d=1)
                        eng.set_active_passes(draft_p)
                        draft_tokens: list[int] = []
                        draft_probs: list[torch.Tensor] = []
                        cur_in = pending_tok
                        for _ in range(k_budget):
                            step_ids = torch.tensor([[cur_in]], dtype=torch.long, device=device)
                            tm_out, cache, _ = eng._run_text_model_step(
                                step_ids,
                                cache,
                                allow_mor_early_exit=False,
                            )
                            h_last = tm_out.last_hidden_state[:, -1:, :]
                            logits_d = eng._project_last_logits(h_last, is_decode=True)
                            del tm_out
                            draft_steps += 1

                            if temp <= 0.0:
                                tok_x = int(logits_d[0, -1, :].float().argmax(dim=-1).item())
                            else:
                                q_prob = _logits_to_probs(logits_d[0, -1, :], temperature=temp, top_k=tk, top_p=tp)
                                tok_x = _sample_from_probs(q_prob, generator=gen_rng, rng_device=rng_device)
                                draft_probs.append(q_prob)

                            draft_tokens.append(tok_x)
                            total_draft_tokens += 1
                            cur_in = tok_x
                            if tok_x in stops:
                                break

                        k = len(draft_tokens)

                        # 2) Restore (pos, S_pos): crop KV to pos + restore compact recurrent/conv states
                        # Preserve immutable completed D-LSA blocks within [0 .. (pos // block_size) * block_size).
                        restore_hybrid_state(
                            cache,
                            snap,
                            target_len=pos,
                            engram_bank=bank,
                            lsa_manager=eng.lsa_manager,
                            preserve_lsa_cache=True,
                        )

                        # 3) Parallel verify at verify_passes (d=2) on [pending_tok, x_1, ..., x_k]
                        eng.set_active_passes(verify_p)
                        verify_ids = torch.tensor([[pending_tok, *draft_tokens]], dtype=torch.long, device=device)
                        tm_out, cache, _ = eng._run_text_model_step(
                            verify_ids,
                            cache,
                            allow_mor_early_exit=False,
                        )
                        verify_logits = eng.lm_head(tm_out.last_hidden_state)  # [1, k+1, V]
                        del tm_out
                        verify_steps += 1

                        # 4) Lossless acceptance
                        accepted_now = 0
                        rejected = False
                        corrected_tok: int | None = None

                        for i in range(k):
                            x_i = draft_tokens[i]
                            p_logits_i = verify_logits[0, i, :]
                            if temp <= 0.0:
                                target_tok = int(p_logits_i.float().argmax(dim=-1).item())
                                if target_tok == x_i:
                                    accepted_now += 1
                                    accepted_draft_tokens += 1
                                    generated.append(x_i)
                                    if x_i in stops:
                                        finish_reason = "stop"
                                        hit_stop_id = x_i
                                        break
                                else:
                                    rejected = True
                                    corrected_tok = target_tok
                                    break
                            else:
                                p_prob = _logits_to_probs(p_logits_i, temperature=temp, top_k=tk, top_p=tp)
                                q_prob = draft_probs[i]
                                p_x = float(p_prob[x_i].item())
                                q_x = float(q_prob[x_i].item())
                                accept_prob = min(1.0, p_x / max(q_x, 1e-12))
                                u = float(torch.rand((), generator=gen_rng, device=rng_device).item())
                                if u < accept_prob:
                                    accepted_now += 1
                                    accepted_draft_tokens += 1
                                    generated.append(x_i)
                                    if x_i in stops:
                                        finish_reason = "stop"
                                        hit_stop_id = x_i
                                        break
                                else:
                                    rejected = True
                                    diff = (p_prob - q_prob).clamp_min(0.0)
                                    diff_sum = float(diff.sum().item())
                                    res_prob = (diff / diff_sum) if diff_sum > 1e-12 else p_prob
                                    corrected_tok = _sample_from_probs(
                                        res_prob,
                                        generator=gen_rng,
                                        rng_device=rng_device,
                                    )
                                    break

                        if not rejected and finish_reason != "stop":
                            # All k draft tokens accepted with ZERO rollback! Cache is already at exact S_{pos + k + 1}.
                            if len(generated) < n_new:
                                bonus_logits = verify_logits[0, k, :]
                                if temp <= 0.0:
                                    bonus_tok = int(bonus_logits.float().argmax(dim=-1).item())
                                else:
                                    p_bonus = _logits_to_probs(bonus_logits, temperature=temp, top_k=tk, top_p=tp)
                                    bonus_tok = _sample_from_probs(
                                        p_bonus,
                                        generator=gen_rng,
                                        rng_device=rng_device,
                                    )
                                generated.append(bonus_tok)
                                bonus_tokens += 1
                                if bonus_tok in stops:
                                    finish_reason = "stop"
                                    hit_stop_id = bonus_tok
                                pending_tok = bonus_tok
                        elif rejected:
                            assert corrected_tok is not None
                            generated.append(corrected_tok)
                            if corrected_tok in stops:
                                finish_reason = "stop"
                                hit_stop_id = corrected_tok

                            # Always roll back rejected suffix; replay accepted prefix if continuing
                            restore_hybrid_state(
                                cache,
                                snap,
                                target_len=pos,
                                engram_bank=bank,
                                lsa_manager=eng.lsa_manager,
                                preserve_lsa_cache=True,
                            )
                            if len(generated) < n_new and finish_reason != "stop":
                                commit_seq = [pending_tok, *draft_tokens[:accepted_now]]
                                commit_ids = torch.tensor([commit_seq], dtype=torch.long, device=device)
                                eng.set_active_passes(verify_p)
                                tm_commit, cache, _ = eng._run_text_model_step(
                                    commit_ids,
                                    cache,
                                    allow_mor_early_exit=False,
                                )
                                del tm_commit
                                commit_replay_steps += 1
                                pending_tok = corrected_tok

                        # 5) Smooth adaptive gamma update
                        if cfg.adaptive_gamma:
                            if not rejected and accepted_now == k:
                                cur_gamma = min(max_g, cur_gamma + 1)
                            elif accepted_now == 0:
                                cur_gamma = max(min_g, cur_gamma - 1)

                else:
                    # mode == "selective_depth" (Floodgates / entropy-gated selective depth escalation)
                    ctl = eng.loop_controller
                    vlayers = getattr(eng.text_model, "layers", None)
                    prefix_handles: list[Any] = []
                    cap_state: dict[str, Any] = {"active": False, "h_exit": None, "layer_args": {}}
                    draft_exit_vidx: int | None = None
                    escalate_vidxs: list[int] = []
                    coda_vidxs: list[int] = []
                    coda_phys: set[int] = set()
                    can_reuse_prefix = False

                    if (
                        use_reuse_prefix
                        and ctl is not None
                        and isinstance(vlayers, nn.ModuleList)
                        and len(vlayers) == len(ctl.schedule)
                        and all(getattr(vl, "slot", None) is not None for vl in vlayers)
                        and not hasattr(cache, "engram_conv_states")
                    ):
                        engram_coda_conflict = False
                        if bank is not None:
                            anchors = getattr(bank, "anchors", None)
                            if anchors is None or not hasattr(anchors, "keys"):
                                engram_coda_conflict = True
                            else:
                                for akey in anchors:
                                    try:
                                        if int(akey) >= int(ctl.spec.core_end):
                                            engram_coda_conflict = True
                                            break
                                    except (TypeError, ValueError):
                                        engram_coda_conflict = True
                                        break
                        if not engram_coda_conflict:
                            exits = [s.vidx for s in ctl.schedule if s.r == draft_p and s.exit]
                            coda_vidxs = [s.vidx for s in ctl.schedule if s.r == 0 and s.phys >= ctl.spec.core_end]
                            coda_phys = {s.phys for s in ctl.schedule if s.r == 0 and s.phys >= ctl.spec.core_end}
                            escalate_vidxs = [
                                s.vidx
                                for s in ctl.schedule
                                if (draft_p < s.r <= verify_p) or (s.r == 0 and s.phys >= ctl.spec.core_end)
                            ]
                            if (
                                len(exits) == 1
                                and escalate_vidxs
                                and _can_restore_coda_slots(cache, coda_vidxs)
                            ):
                                draft_exit_vidx = exits[0]
                                can_reuse_prefix = True

                    if can_reuse_prefix:
                        assert ctl is not None and isinstance(vlayers, nn.ModuleList) and draft_exit_vidx is not None

                        def _cap_exit(_m: nn.Module, _i: Any, out: Any) -> None:
                            if cap_state["active"]:
                                cap_state["h_exit"] = out[0] if isinstance(out, tuple) else out

                        prefix_handles.append(vlayers[draft_exit_vidx].register_forward_hook(_cap_exit))

                        for ev_idx in escalate_vidxs:

                            def _cap_layer_args(
                                _m: nn.Module,
                                args: tuple[Any, ...],
                                kwargs: dict[str, Any],
                                _v: int = ev_idx,
                            ) -> None:
                                if cap_state["active"]:
                                    cap_state["layer_args"][_v] = (args[1:], dict(kwargs))

                            prefix_handles.append(
                                vlayers[ev_idx].register_forward_pre_hook(_cap_layer_args, with_kwargs=True)
                            )

                        if ctl.spec.kv_share and ctl.spec.num_passes > 1:
                            orig_layers = ctl._orig.get("layers", ())
                            layer_types = ctl.parts.layer_types
                            for phys in range(ctl.spec.prelude_end, ctl.spec.core_end):
                                if phys < len(layer_types) and layer_types[phys] == FULL and phys < len(orig_layers):
                                    attn_m = attention_module(orig_layers[phys], FULL)
                                    found = find_children(attn_m, list(ctl.spec.kv_proj_names))
                                    for kv_name, kv_mod in found.items():

                                        def _cap_kv(
                                            _m: nn.Module,
                                            _i: Any,
                                            out: torch.Tensor,
                                            _p: int = phys,
                                            _n: str = kv_name,
                                        ) -> None:
                                            if cap_state["active"] and ctl._cur is not None and ctl._cur[1] == 1:
                                                ctl.ctx.kv_stash[(_p, _n)] = out

                                        prefix_handles.append(kv_mod.register_forward_hook(_cap_kv))

                    try:
                        while len(generated) < n_new and finish_reason != "stop":
                            pos = cache_seq_len(cache)
                            snap = snapshot_hybrid_state(cache, engram_bank=bank)

                            # Run d=draft_p probe on pending_tok
                            eng.set_active_passes(draft_p)
                            step_ids = torch.tensor([[pending_tok]], dtype=torch.long, device=device)
                            cap_state["h_exit"] = None
                            cap_state["layer_args"].clear()
                            cap_state["active"] = can_reuse_prefix
                            try:
                                tm_out, cache, _ = eng._run_text_model_step(
                                    step_ids,
                                    cache,
                                    allow_mor_early_exit=False,
                                )
                            finally:
                                cap_state["active"] = False
                            logits_d1 = eng._project_last_logits(tm_out.last_hidden_state[:, -1:, :], is_decode=True)
                            del tm_out
                            draft_steps += 1

                            ent, max_p = _entropy_and_confidence(logits_d1[0, -1, :], temperature=temp)
                            if ent <= ent_thresh and max_p >= conf_thresh:
                                # Confident: commit draft_p directly
                                d1_only_tokens += 1
                                chosen_logits = logits_d1[0, -1, :]
                            else:
                                # Uncertain: escalate to verify_p (reusing prelude+core pass-1 when supported!)
                                h_prefix = (
                                    ctl.ctx.pass_exit_h.get(draft_p)
                                    if (ctl is not None and draft_p in ctl.ctx.pass_exit_h)
                                    else cap_state["h_exit"]
                                )
                                fast_ok = (
                                    can_reuse_prefix
                                    and ctl is not None
                                    and isinstance(vlayers, nn.ModuleList)
                                    and isinstance(h_prefix, torch.Tensor)
                                    and all(ev_idx in cap_state["layer_args"] for ev_idx in escalate_vidxs)
                                    and _restore_coda_slots(
                                        cache,
                                        snap,
                                        pos,
                                        coda_vidxs,
                                        lsa_manager=eng.lsa_manager,
                                        coda_phys_layers=coda_phys,
                                    )
                                )
                                if fast_ok:
                                    assert ctl is not None and isinstance(vlayers, nn.ModuleList)
                                    assert isinstance(h_prefix, torch.Tensor)
                                    eng.set_active_passes(verify_p)
                                    ctl._sync_cache_last_linear(cache)
                                    h_cur: torch.Tensor = h_prefix
                                    for ev_idx in escalate_vidxs:
                                        l_args, l_kw = cap_state["layer_args"][ev_idx]
                                        l_out = vlayers[ev_idx](h_cur, *l_args, **l_kw)
                                        h_cur = l_out[0] if isinstance(l_out, tuple) else l_out
                                    norm_mod = getattr(eng.text_model, "norm", None)
                                    if callable(norm_mod):
                                        h_cur = norm_mod(h_cur)
                                    logits_d2 = eng._project_last_logits(h_cur[:, -1:, :], is_decode=True)
                                    verify_steps += 1
                                    d2_escalated_tokens += 1
                                    d1_prefix_reused_steps += 1
                                    chosen_logits = logits_d2[0, -1, :]
                                else:
                                    restore_hybrid_state(
                                        cache,
                                        snap,
                                        target_len=pos,
                                        engram_bank=bank,
                                        lsa_manager=eng.lsa_manager,
                                        preserve_lsa_cache=True,
                                    )
                                    eng.set_active_passes(verify_p)
                                    tm_out2, cache, _ = eng._run_text_model_step(
                                        step_ids,
                                        cache,
                                        allow_mor_early_exit=False,
                                    )
                                    logits_d2 = eng._project_last_logits(
                                        tm_out2.last_hidden_state[:, -1:, :],
                                        is_decode=True,
                                    )
                                    del tm_out2
                                    verify_steps += 1
                                    d2_escalated_tokens += 1
                                    chosen_logits = logits_d2[0, -1, :]

                            cap_state["h_exit"] = None
                            cap_state["layer_args"].clear()

                            if temp <= 0.0:
                                nxt_tok = int(chosen_logits.float().argmax(dim=-1).item())
                            else:
                                p_next = _logits_to_probs(chosen_logits, temperature=temp, top_k=tk, top_p=tp)
                                nxt_tok = _sample_from_probs(p_next, generator=gen_rng, rng_device=rng_device)

                            generated.append(nxt_tok)
                            pending_tok = nxt_tok
                            if nxt_tok in stops:
                                finish_reason = "stop"
                                hit_stop_id = nxt_tok
                    finally:
                        for hdl in prefix_handles:
                            hdl.remove()

            eng._sync_device()
            t_end = time.perf_counter()
            decode_ms = (t_end - t_prefill_end) * 1000.0
            total_ms = (t_end - t0) * 1000.0

            decode_s = max(decode_ms / 1000.0, 1e-9)
            n_gen = len(generated)
            n_decode_toks = max(n_gen - 1, 0)
            decode_rate_toks = max(n_gen - 1, 1) if n_gen > 1 else n_gen
            decode_tok_s = round(decode_rate_toks / decode_s, 2) if n_gen > 0 else 0.0

            acc_rate = (accepted_draft_tokens / total_draft_tokens) if total_draft_tokens > 0 else 0.0
            mean_acc_per_verify = (
                (accepted_draft_tokens / verify_steps)
                if (use_mode == "exact_loopspec" and verify_steps > 0)
                else 0.0
            )

            if use_mode == "selective_depth":
                sel_total = d1_only_tokens + d2_escalated_tokens
                if sel_total > 0:
                    eff_passes = (d1_only_tokens * draft_p + d2_escalated_tokens * verify_p) / float(sel_total)
                else:
                    eff_passes = float(verify_p) if n_gen > 0 else 0.0
            elif n_decode_toks > 0:
                eff_passes = (
                    draft_steps * draft_p + (verify_steps + commit_replay_steps) * verify_p
                ) / float(n_decode_toks)
            else:
                eff_passes = float(verify_p) if n_gen > 0 else 0.0

            metrics = LoopSpecMetrics(
                prompt_tokens=prompt_len,
                generated_tokens=n_gen,
                mode=use_mode,
                draft_passes=draft_p,
                verify_passes=verify_p,
                draft_steps=draft_steps,
                verify_steps=verify_steps,
                commit_replay_steps=commit_replay_steps,
                total_draft_tokens=total_draft_tokens,
                accepted_draft_tokens=accepted_draft_tokens,
                bonus_tokens=bonus_tokens,
                acceptance_rate=round(acc_rate, 4),
                mean_accepted_per_verify=round(mean_acc_per_verify, 4),
                d1_only_tokens=d1_only_tokens,
                d2_escalated_tokens=d2_escalated_tokens,
                d1_prefix_reused_steps=d1_prefix_reused_steps,
                effective_passes_per_token=round(eff_passes, 4),
                prefill_ms=round(prefill_ms, 3),
                decode_ms=round(decode_ms, 3),
                total_ms=round(total_ms, 3),
                decode_tok_s=decode_tok_s,
            )

            return LoopSpecResult(
                text=self._decode_text(generated, finish_reason),
                token_ids=generated,
                prompt_token_ids=[int(x) for x in prompt_ids_2d[0].tolist()],
                finish_reason=finish_reason,
                stop_token_id=hit_stop_id,
                metrics=metrics,
            )
        finally:
            eng.set_active_passes(prev_passes)


__all__ = [
    "HybridStateSnapshot",
    "LoopSpecConfig",
    "LoopSpecEngine",
    "LoopSpecMetrics",
    "LoopSpecResult",
    "cache_seq_len",
    "crop_hybrid_cache",
    "restore_hybrid_state",
    "snapshot_hybrid_state",
]
