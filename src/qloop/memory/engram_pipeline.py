"""Stage U5 Continual Memory Pipeline (`MoE-Engram` + `SMF` + Calibrated Cluster-`WISE` + `GUARD G4`).

Orchestrates end-to-end continual memory consolidation on top of a 100% frozen `64L (d=2)` or
`40L (d=1)` backbone while enforcing bit-exact transactional rollback and zero expert drift:

  1. **Frozen-Backbone Mount & SHA-256 Enforcement:** Reuses an already-mounted
     `AnchoredMoEEngramBank` / `EngramMountManager` or mounts one via `install_engram()`, freezes
     all non-Engram parameters, and enforces `sha256_frozen_experts(model, include_shared=False)`
     before and after every graduation step and continual session.
  2. **Leak-Free Anchor Hidden Capture (`collect_anchor_hiddens`):** Captures per-anchor pre-Engram
     hidden states across `d=1` or looped `d>=2` virtual passes via `prepend=True` forward hooks
     with guaranteed hook/mode/pass/conv-state cleanup on exceptions.
  3. **Transactional Guarded Graduation (`run_guarded_graduation_step`):**
       * Captures a complete pre-step transactional snapshot (`engram_bank.snapshot_slots()`
         including `scope_prototypes`, full `state_dict` parity guard, bank + per-anchor
         `scope_threshold`, `_conv_states`, and `guard_loop` / `kv_store` state).
       * Executes `LSANLGuardOuterLoop.graduate_to_engram(...)` with `EngramSMFTracker` TF-IDF
         sparse gradient masking + `EngramEdit` frequency-weighted L2 regularization + `Soft-HURT`
         asymmetric monotonic gating.
       * On promotion (`promoted=True`), optionally registers spherical k-means cluster-`WISE`
         prototypes (`register_scope_clusters(..., num_clusters=cfg.wise_num_clusters)`) and
         calibrates per-anchor `scope_threshold` via `calibrate_scope_threshold(...)`, then
         re-verifies `Soft-HURT` on baseline items — rolling back atomically to the pre-step
         snapshot (`0.0` diff across Tier-1, experts, `router_load_bias`, `scope_prototypes`, and
         `scope_threshold`) if calibration violates `Soft-HURT`.
       * Re-verifies `sha256_frozen_experts(model, include_shared=False)`.
  4. **Continual Session Runner (`run_continual_session`):** Runs multi-task continual memory
     sessions (`FailureLedger` -> `FailureLedgerRuleProposer` -> Tier-1 `KV-Mem` -> Tier-3
     `MoE-Engram` + Calibrated Cluster-`WISE` + `GUARD G4`) and returns a JSON-serializable
     `ContinualSessionReport`.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qloop.model.engram_mount import (
    EngramMountConfig,
    EngramMountManager,
    _resolve_parts_and_physical_layers,
    install_engram,
)
from qloop.model.loop import LoopSpec, sha256_frozen_experts
from qloop.train.sirsi import FailureLedger

from .engram import (
    AnchoredMoEEngramBank,
    EngramConfig,
    EngramSMFTracker,
    calibrate_scope_threshold,
    compute_causal_ngram_hashes,
)
from .guard_outer import (
    FailureLedgerRuleProposer,
    GuardEngramGraduationResult,
    GuardOuterConfig,
    GuardProposalResult,
    LSANLGuardOuterLoop,
    ReflectiveRuleProposal,
    SoftHurtGateConfig,
    SoftHurtOutcome,
    _clamp01,
    _max_tensor_tree_diff,
    evaluate_soft_hurt,
)
from .kv_blob import KVBlobConfig, KVMemBlob, SplitHorizonKVBlobStore, pack_kv_blob

_PIPELINE_ONLY_ENGRAM_KEYS: frozenset[str] = frozenset(
    {
        "wise_num_clusters",
        "wise_max_iters",
        "wise_seed",
        "wise_target_recall",
        "wise_min_threshold",
        "wise_max_threshold",
        "wise_replace_prototypes",
    }
)


def _strip_pipeline_engram_keys(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a clean copy of an `engram:` config dict without pipeline-only keys."""
    if not raw:
        return {}
    return {str(k): v for k, v in raw.items() if str(k) not in _PIPELINE_ONLY_ENGRAM_KEYS}


def _model_embed_device(model: nn.Module, parts: Any | None = None) -> torch.device:
    if parts is not None:
        emb = getattr(getattr(parts, "text_model", None), "embed_tokens", None)
        if emb is not None and hasattr(emb, "weight") and isinstance(emb.weight, torch.Tensor):
            return emb.weight.device
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _normalize_batches(batches: Sequence[Any] | torch.Tensor | None) -> list[Any]:
    if batches is None:
        return []
    if isinstance(batches, torch.Tensor):
        return [batches]
    return list(batches)


def _unpack_batch(
    batch: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Normalize a tensor / mapping / tuple batch into `(input_ids, attention_mask, labels)`."""
    attention_mask: torch.Tensor | None = None
    labels: torch.Tensor | None = None

    if isinstance(batch, torch.Tensor):
        input_ids = batch
    elif isinstance(batch, Mapping):
        if "input_ids" not in batch:
            raise KeyError("mapping batch must contain 'input_ids'")
        input_ids = batch["input_ids"]
        raw_mask = batch.get("attention_mask")
        if isinstance(raw_mask, torch.Tensor):
            attention_mask = raw_mask
        raw_labels = batch.get("labels")
        if isinstance(raw_labels, torch.Tensor):
            labels = raw_labels
    elif isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
        input_ids = batch[0]
        if len(batch) > 1 and isinstance(batch[1], torch.Tensor):
            attention_mask = batch[1]
        if len(batch) > 2 and isinstance(batch[2], torch.Tensor):
            labels = batch[2]
    else:
        raise TypeError(f"unsupported token batch type: {type(batch).__name__}")

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    elif input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 1D [T] or 2D [B, T], got shape {tuple(input_ids.shape)}")
    input_ids = input_ids.to(device=device, dtype=torch.long)

    if attention_mask is not None:
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        attention_mask = attention_mask.to(device=device)

    if labels is None:
        labels = input_ids.clone()
        if attention_mask is not None and attention_mask.shape == labels.shape:
            labels = labels.masked_fill(attention_mask == 0, -100)
    else:
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        labels = labels.to(device=device, dtype=torch.long)

    return input_ids, attention_mask, labels


def _compute_causal_lm_loss(out: Any, labels: torch.Tensor) -> torch.Tensor:
    loss = getattr(out, "loss", None)
    if isinstance(loss, torch.Tensor):
        return loss
    logits = getattr(out, "logits", out)
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise TypeError("model output must expose .loss or 3D [B, T, V] .logits")
    if logits.shape[1] < 2:
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


def _snapshot_conv_states(bank: Any) -> dict[int, dict[int, Any]]:
    conv_snap: dict[int, dict[int, Any]] = {}
    if not callable(getattr(bank, "anchor", None)):
        return conv_snap
    for lyr in getattr(bank, "anchor_layers", ()):
        anc = bank.anchor(int(lyr))
        raw_cs = getattr(anc, "_conv_states", None)
        if isinstance(raw_cs, dict):
            conv_snap[int(lyr)] = {
                int(p): (st.clone() if hasattr(st, "clone") else st) for p, st in raw_cs.items()
            }
    return conv_snap


def _restore_conv_states(bank: Any, conv_snap: Mapping[int, Mapping[int, Any]]) -> None:
    if not callable(getattr(bank, "anchor", None)):
        return
    for lyr, per_pass in conv_snap.items():
        anc = bank.anchor(int(lyr))
        raw_cs = getattr(anc, "_conv_states", None)
        if isinstance(raw_cs, dict):
            raw_cs.clear()
            for p_idx, st in per_pass.items():
                raw_cs[int(p_idx)] = st.clone() if hasattr(st, "clone") else st


@torch.no_grad()
def snapshot_engram_pipeline_state(bank: AnchoredMoEEngramBank) -> dict[str, Any]:
    """Capture a full transactional CPU snapshot of `bank` including `scope_prototypes` & `scope_threshold`."""
    slot_snap = bank.snapshot_slots(include_tier1=True, include_scope=True)
    sd_snap = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
    bank_scope_threshold = float(bank.config.scope_threshold)
    anchor_scope_thresholds: dict[int, float] = {}
    anchor_shares_bank_cfg: dict[int, bool] = {}
    for lyr in bank.anchor_layers:
        anc = bank.anchor(int(lyr))
        anchor_scope_thresholds[int(lyr)] = float(anc.config.scope_threshold)
        anchor_shares_bank_cfg[int(lyr)] = anc.config is bank.config
    return {
        "slot_snap": slot_snap,
        "sd_snap": sd_snap,
        "bank_scope_threshold": bank_scope_threshold,
        "anchor_scope_thresholds": anchor_scope_thresholds,
        "anchor_shares_bank_cfg": anchor_shares_bank_cfg,
        "conv_snap": _snapshot_conv_states(bank),
    }


@torch.no_grad()
def restore_engram_pipeline_state(
    bank: AnchoredMoEEngramBank,
    snapshot: Mapping[str, Any],
) -> float:
    """Atomically restore `bank` to `snapshot` and return exact `max_rollback_diff` (`0.0` when bit-exact)."""
    bank.restore_slots(snapshot["slot_snap"])

    sd_snap: Mapping[str, torch.Tensor] = snapshot["sd_snap"]
    cur_sd = {k: v.detach().cpu() for k, v in bank.state_dict().items()}
    if _max_tensor_tree_diff(sd_snap, cur_sd) > 0.0:
        for mod_name, mod in bank.named_modules():
            bufs = getattr(mod, "_buffers", None)
            if not isinstance(bufs, dict):
                continue
            for buf_name, cur_buf in list(bufs.items()):
                full_key = f"{mod_name}.{buf_name}" if mod_name else buf_name
                if full_key not in sd_snap or not isinstance(cur_buf, torch.Tensor):
                    continue
                saved = sd_snap[full_key]
                if cur_buf.shape != saved.shape:
                    mod.register_buffer(
                        buf_name,
                        saved.to(device=cur_buf.device, dtype=cur_buf.dtype).clone(),
                    )
        bank.load_state_dict(dict(sd_snap), strict=True)

    bank_thresh = float(snapshot["bank_scope_threshold"])
    anc_thresholds: Mapping[int, float] = snapshot["anchor_scope_thresholds"]
    anc_shared: Mapping[int, bool] = snapshot["anchor_shares_bank_cfg"]
    bank.config.scope_threshold = bank_thresh
    for lyr in bank.anchor_layers:
        anc = bank.anchor(int(lyr))
        if anc_shared.get(int(lyr), False):
            anc.config = bank.config
        else:
            anc.config.scope_threshold = float(anc_thresholds[int(lyr)])

    _restore_conv_states(bank, snapshot.get("conv_snap") or {})

    post_sd = {k: v.detach().cpu() for k, v in bank.state_dict().items()}
    max_diff = _max_tensor_tree_diff(sd_snap, post_sd)
    max_diff = max(max_diff, abs(float(bank.config.scope_threshold) - bank_thresh))
    for lyr in bank.anchor_layers:
        anc = bank.anchor(int(lyr))
        max_diff = max(max_diff, abs(float(anc.config.scope_threshold) - float(anc_thresholds[int(lyr)])))
    return float(max_diff)


def _get_anchor_scope_thresholds(bank: AnchoredMoEEngramBank) -> dict[int, float]:
    return {int(lyr): float(bank.anchor(int(lyr)).config.scope_threshold) for lyr in bank.anchor_layers}


def _call_eval_adapter(
    fn: Callable[..., Mapping[str, float]],
    *,
    blob: KVMemBlob | None,
    bank: AnchoredMoEEngramBank,
) -> Mapping[str, float]:
    """Call `eval_fn` supporting 0-arg `()`, 1-arg `(bank)`, or 2-arg `(blob, bank)` signatures."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if has_varargs or len(pos_params) >= 2:
        if blob is not None:
            return fn(blob, bank)
        return fn(None, bank)
    if len(pos_params) == 1:
        return fn(bank)
    return fn()


def _attach_existing_bank_hooks(
    model: nn.Module,
    bank: AnchoredMoEEngramBank,
    *,
    loop_controller: Any = None,
    use_conv_cache: bool = False,
) -> list[Any]:
    """Mount an already-constructed `AnchoredMoEEngramBank` onto physical anchor layers via forward hooks."""
    parts, phys_layers, resolved_ctl = _resolve_parts_and_physical_layers(
        model, loop_controller=loop_controller
    )
    tm = parts.text_model
    state: dict[str, Any] = {
        "input_ids": None,
        "e_ngram": None,
        "visit_counts": {},
    }
    handles: list[Any] = []

    def _tm_pre(_mod: nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        state["input_ids"] = None
        state["e_ngram"] = None
        state["visit_counts"].clear()

    def _tm_post(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
        if not torch.is_grad_enabled():
            state["e_ngram"] = None

    def _embed_pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        state["e_ngram"] = None
        if args and isinstance(args[0], torch.Tensor) and not args[0].is_floating_point():
            ids = args[0].detach()
            state["input_ids"] = ids
            state["e_ngram"] = bank.export_ngram_cues(ids)
        else:
            state["input_ids"] = None

    def _resolve_pass(layer_idx: int) -> int:
        if resolved_ctl is not None:
            cur = getattr(resolved_ctl, "_cur", None)
            if cur is not None and len(cur) >= 2:
                return min(max(0, int(cur[1]) - 1), bank.config.num_passes - 1)
        if bank.config.num_passes <= 1:
            return 0
        cnt = int(state["visit_counts"].get(layer_idx, 0))
        state["visit_counts"][layer_idx] = cnt + 1
        return min(cnt, bank.config.num_passes - 1)

    def _make_layer_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
            is_tuple = isinstance(out, tuple)
            if is_tuple:
                if not out or not isinstance(out[0], torch.Tensor):
                    return None
                h = out[0]
            elif isinstance(out, torch.Tensor):
                h = out
            else:
                return None
            p_idx = _resolve_pass(layer_idx)
            cues = state["e_ngram"]
            if cues is not None and not (
                (h.ndim == 3 and cues.ndim == 3 and cues.shape[:2] == h.shape[:2])
                or (h.ndim == 2 and cues.ndim == 2 and cues.shape[0] == h.shape[0])
            ):
                cues = None
            ids = state["input_ids"] if use_conv_cache else None
            delta = bank(
                layer_idx,
                h,
                input_ids=ids,
                e_ngram=cues,
                pass_idx=p_idx,
                use_conv_cache=use_conv_cache,
            )
            h_out = h + delta.to(device=h.device, dtype=h.dtype)
            return (h_out, *out[1:]) if is_tuple else h_out

        return _hook

    handles.append(tm.register_forward_pre_hook(_tm_pre, with_kwargs=True))
    handles.append(tm.register_forward_hook(_tm_post))
    handles.append(tm.embed_tokens.register_forward_pre_hook(_embed_pre))
    for lyr in bank.anchor_layers:
        handles.append(phys_layers[int(lyr)].register_forward_hook(_make_layer_hook(int(lyr))))
    tm.engram = bank
    return handles


@torch.no_grad()
def collect_anchor_hiddens(
    model: nn.Module,
    engram_bank: AnchoredMoEEngramBank,
    token_batches: Sequence[Any] | torch.Tensor,
    *,
    active_passes: int | None = None,
    loop_controller: Any = None,
    output_device: torch.device | str = "cpu",
) -> dict[int, torch.Tensor]:
    """Capture per-anchor pre-Engram hidden states cleanly via forward hooks without leaking hooks.

    Supports both non-looped (`d=1`) and looped (`d>=2`, `LoopController`) backbones, never mutates
    model weights or Engram conv caches, and always removes all hooks and restores `model.training`
    and `loop_controller.active_passes` even if an exception occurs mid-forward.
    """
    parts, phys_layers, detected_ctl = _resolve_parts_and_physical_layers(
        model, loop_controller=loop_controller
    )
    anchor_layers = tuple(int(lyr) for lyr in engram_bank.anchor_layers)
    n_phys = len(phys_layers)
    oob = [lyr for lyr in anchor_layers if not (0 <= lyr < n_phys)]
    if oob:
        raise ValueError(f"anchor_layers {oob} out of bounds for model with {n_phys} physical layers")

    d_model = int(engram_bank.config.d_model)
    out_dev = torch.device(output_device)
    batches = _normalize_batches(token_batches)
    if not batches:
        return {
            lyr: torch.empty((0, d_model), dtype=torch.float32, device=out_dev)
            for lyr in anchor_layers
        }

    embed_dev = _model_embed_device(model, parts)
    collected: dict[int, list[torch.Tensor]] = {lyr: [] for lyr in anchor_layers}
    active_mask_box: list[torch.Tensor | None] = [None]
    handles: list[Any] = []

    def _make_capture_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            h_t = out[0] if isinstance(out, tuple) else out
            if not isinstance(h_t, torch.Tensor) or h_t.numel() == 0:
                return None
            h_det = h_t.detach()
            mask = active_mask_box[0]
            if h_det.ndim == 3:
                if mask is not None and mask.ndim == 2 and tuple(mask.shape) == tuple(h_det.shape[:2]):
                    flat = h_det[mask.to(device=h_det.device, dtype=torch.bool)]
                else:
                    flat = h_det.reshape(-1, h_det.shape[-1])
            elif h_det.ndim == 2:
                flat = h_det
            else:
                flat = h_det.reshape(-1, h_det.shape[-1])
            if flat.numel() > 0:
                collected[layer_idx].append(flat.to(device=out_dev, dtype=torch.float32))
            return None

        return _hook

    was_training = model.training
    orig_active_passes = (
        int(detected_ctl.active_passes)
        if (detected_ctl is not None and active_passes is not None)
        else None
    )
    conv_snap = _snapshot_conv_states(engram_bank)

    try:
        for lyr in anchor_layers:
            mod = phys_layers[lyr]
            hook_fn = _make_capture_hook(lyr)
            try:
                handle = mod.register_forward_hook(hook_fn, prepend=True)
            except TypeError:
                handle = mod.register_forward_hook(hook_fn)
            handles.append(handle)

        model.eval()
        if detected_ctl is not None and active_passes is not None:
            detected_ctl.set_active_passes(int(active_passes))

        for batch in batches:
            input_ids, attention_mask, _ = _unpack_batch(batch, embed_dev)
            active_mask_box[0] = attention_mask
            if attention_mask is not None:
                model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                model(input_ids=input_ids)
    finally:
        active_mask_box[0] = None
        for handle in handles:
            handle.remove()
        handles.clear()
        _restore_conv_states(engram_bank, conv_snap)
        if detected_ctl is not None and orig_active_passes is not None:
            detected_ctl.set_active_passes(orig_active_passes)
        model.train(was_training)

    return {
        lyr: (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.empty((0, d_model), dtype=torch.float32, device=out_dev)
        )
        for lyr, chunks in collected.items()
    }


@dataclass
class EngramGuardPipelineConfig:
    """Configuration for `EngramGuardPipeline` (Stage U5 `MoE-Engram` + `SMF` + Cluster-`WISE` + `GUARD G4`)."""

    # Engram mount/preset configuration (used only if mounting a fresh bank)
    engram_cfg: EngramConfig | EngramMountConfig | dict[str, Any] | None = None
    use_conv_cache: bool = False

    # Calibrated cluster-WISE scope prototypes
    calibrate_wise: bool = True
    wise_num_clusters: int = 8
    wise_max_iters: int = 12
    wise_seed: int = 0
    wise_target_recall: float = 0.95
    wise_min_threshold: float = 0.35
    wise_max_threshold: float = 0.85
    wise_replace_prototypes: bool = False

    # GUARD G4 Soft-HURT & Outer Loop thresholds
    graduation_min_hits: int = 2
    graduation_min_stability: float = 0.65
    graduation_max_per_cycle: int = 4
    soft_hurt_lambda: float = 2.0
    min_soft_hurt: float = 0.0
    max_hurt_frac: float = 0.05
    max_bench_drop: float = 0.025
    pass_threshold: float = 0.5
    rollback_on_hurt: bool = True
    chronic_fail_streak: int = 2

    # SMF TF-IDF sparse gradient masking + EngramEdit frequency regularization
    smf_topk_frac: float = 0.15
    smf_top_t_tier1a: int | None = None
    smf_top_t_tier1b: int | None = None
    smf_top_k_experts: int | None = None
    smf_freeze_shared_and_router: bool = True
    freq_reg_lambda: float = 1e-3

    # Default inner Engram consolidation hyperparameters
    engram_lr: float = 5e-2
    engram_steps: int = 4
    engram_max_grad_norm: float = 1.0
    update_load_balance_bias: bool = True

    # Frozen expert SHA-256 verification & loop depth control
    enforce_frozen_experts_sha: bool = True
    include_shared_in_sha: bool = False
    active_passes: int | None = None

    def __post_init__(self) -> None:
        self.use_conv_cache = bool(self.use_conv_cache)
        self.calibrate_wise = bool(self.calibrate_wise)
        self.wise_num_clusters = int(self.wise_num_clusters)
        self.wise_max_iters = int(self.wise_max_iters)
        self.wise_seed = int(self.wise_seed)
        self.wise_target_recall = float(self.wise_target_recall)
        self.wise_min_threshold = float(self.wise_min_threshold)
        self.wise_max_threshold = float(self.wise_max_threshold)
        self.wise_replace_prototypes = bool(self.wise_replace_prototypes)

        self.graduation_min_hits = int(self.graduation_min_hits)
        self.graduation_min_stability = float(self.graduation_min_stability)
        self.graduation_max_per_cycle = int(self.graduation_max_per_cycle)
        self.soft_hurt_lambda = float(self.soft_hurt_lambda)
        self.min_soft_hurt = float(self.min_soft_hurt)
        self.max_hurt_frac = float(self.max_hurt_frac)
        self.max_bench_drop = float(self.max_bench_drop)
        self.pass_threshold = float(self.pass_threshold)
        self.rollback_on_hurt = bool(self.rollback_on_hurt)
        self.chronic_fail_streak = int(self.chronic_fail_streak)

        self.smf_topk_frac = float(self.smf_topk_frac)
        if self.smf_top_t_tier1a is not None:
            self.smf_top_t_tier1a = int(self.smf_top_t_tier1a)
        if self.smf_top_t_tier1b is not None:
            self.smf_top_t_tier1b = int(self.smf_top_t_tier1b)
        if self.smf_top_k_experts is not None:
            self.smf_top_k_experts = int(self.smf_top_k_experts)
        self.smf_freeze_shared_and_router = bool(self.smf_freeze_shared_and_router)
        self.freq_reg_lambda = float(self.freq_reg_lambda)

        self.engram_lr = float(self.engram_lr)
        self.engram_steps = int(self.engram_steps)
        self.engram_max_grad_norm = float(self.engram_max_grad_norm)
        self.update_load_balance_bias = bool(self.update_load_balance_bias)

        self.enforce_frozen_experts_sha = bool(self.enforce_frozen_experts_sha)
        self.include_shared_in_sha = bool(self.include_shared_in_sha)
        if self.active_passes is not None:
            self.active_passes = int(self.active_passes)

        self.validate()

    def validate(self) -> None:
        if self.wise_num_clusters < 1:
            raise ValueError(f"wise_num_clusters must be >= 1, got {self.wise_num_clusters}")
        if self.wise_max_iters < 0:
            raise ValueError(f"wise_max_iters must be >= 0, got {self.wise_max_iters}")
        if not math.isfinite(self.wise_target_recall) or not (0.0 <= self.wise_target_recall <= 1.0):
            raise ValueError(f"wise_target_recall must be in [0, 1], got {self.wise_target_recall}")
        if not (0.0 <= self.wise_min_threshold <= self.wise_max_threshold <= 1.0):
            raise ValueError(
                f"wise_min_threshold/wise_max_threshold must satisfy 0 <= min <= max <= 1, "
                f"got ({self.wise_min_threshold}, {self.wise_max_threshold})"
            )
        if not math.isfinite(self.smf_topk_frac) or not (0.0 < self.smf_topk_frac <= 1.0):
            raise ValueError(f"smf_topk_frac must be in (0, 1], got {self.smf_topk_frac}")
        for name, val in (
            ("smf_top_t_tier1a", self.smf_top_t_tier1a),
            ("smf_top_t_tier1b", self.smf_top_t_tier1b),
            ("smf_top_k_experts", self.smf_top_k_experts),
        ):
            if val is not None and val < 1:
                raise ValueError(f"{name} must be >= 1 when specified, got {val}")
        if not math.isfinite(self.freq_reg_lambda) or self.freq_reg_lambda < 0.0:
            raise ValueError(f"freq_reg_lambda must be finite and >= 0, got {self.freq_reg_lambda}")
        if not math.isfinite(self.engram_lr) or self.engram_lr <= 0.0:
            raise ValueError(f"engram_lr must be finite and > 0, got {self.engram_lr}")
        if self.engram_steps < 1:
            raise ValueError(f"engram_steps must be >= 1, got {self.engram_steps}")
        if not math.isfinite(self.engram_max_grad_norm) or self.engram_max_grad_norm < 0.0:
            raise ValueError(f"engram_max_grad_norm must be finite and >= 0, got {self.engram_max_grad_norm}")
        if self.active_passes is not None and self.active_passes < 1:
            raise ValueError(f"active_passes must be >= 1 when specified, got {self.active_passes}")
        # Validate nested GUARD G4 / Soft-HURT configs
        self.to_guard_outer_config().validate()

    def to_soft_hurt_config(self) -> SoftHurtGateConfig:
        return SoftHurtGateConfig(
            lambda_hurt=self.soft_hurt_lambda,
            min_soft_hurt=self.min_soft_hurt,
            max_hurt_frac=self.max_hurt_frac,
            max_bench_drop=self.max_bench_drop,
            pass_threshold=self.pass_threshold,
        )

    def to_guard_outer_config(self) -> GuardOuterConfig:
        return GuardOuterConfig(
            soft_hurt=self.to_soft_hurt_config(),
            graduation_max_per_cycle=self.graduation_max_per_cycle,
            graduation_min_hits=self.graduation_min_hits,
            graduation_min_stability=self.graduation_min_stability,
            rollback_esm_on_reject=self.rollback_on_hurt,
            rollback_engram_on_reject=self.rollback_on_hurt,
            chronic_fail_streak=self.chronic_fail_streak,
        )

    def to_dict(self) -> dict[str, Any]:
        engram_val: Any = None
        if isinstance(self.engram_cfg, (EngramConfig, EngramMountConfig)):
            engram_val = self.engram_cfg.to_dict()
        elif isinstance(self.engram_cfg, Mapping):
            engram_val = dict(self.engram_cfg)
        return {
            "engram_cfg": engram_val,
            "use_conv_cache": bool(self.use_conv_cache),
            "calibrate_wise": bool(self.calibrate_wise),
            "wise_num_clusters": int(self.wise_num_clusters),
            "wise_max_iters": int(self.wise_max_iters),
            "wise_seed": int(self.wise_seed),
            "wise_target_recall": float(self.wise_target_recall),
            "wise_min_threshold": float(self.wise_min_threshold),
            "wise_max_threshold": float(self.wise_max_threshold),
            "wise_replace_prototypes": bool(self.wise_replace_prototypes),
            "graduation_min_hits": int(self.graduation_min_hits),
            "graduation_min_stability": float(self.graduation_min_stability),
            "graduation_max_per_cycle": int(self.graduation_max_per_cycle),
            "soft_hurt_lambda": float(self.soft_hurt_lambda),
            "min_soft_hurt": float(self.min_soft_hurt),
            "max_hurt_frac": float(self.max_hurt_frac),
            "max_bench_drop": float(self.max_bench_drop),
            "pass_threshold": float(self.pass_threshold),
            "rollback_on_hurt": bool(self.rollback_on_hurt),
            "chronic_fail_streak": int(self.chronic_fail_streak),
            "smf_topk_frac": float(self.smf_topk_frac),
            "smf_top_t_tier1a": self.smf_top_t_tier1a,
            "smf_top_t_tier1b": self.smf_top_t_tier1b,
            "smf_top_k_experts": self.smf_top_k_experts,
            "smf_freeze_shared_and_router": bool(self.smf_freeze_shared_and_router),
            "freq_reg_lambda": float(self.freq_reg_lambda),
            "engram_lr": float(self.engram_lr),
            "engram_steps": int(self.engram_steps),
            "engram_max_grad_norm": float(self.engram_max_grad_norm),
            "update_load_balance_bias": bool(self.update_load_balance_bias),
            "enforce_frozen_experts_sha": bool(self.enforce_frozen_experts_sha),
            "include_shared_in_sha": bool(self.include_shared_in_sha),
            "active_passes": self.active_passes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | EngramGuardPipelineConfig | None) -> EngramGuardPipelineConfig:
        if isinstance(d, cls):
            return d
        raw = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(raw) - known
        if bad:
            raise ValueError(f"unknown engram_pipeline.* keys {sorted(bad)}; valid: {sorted(known)}")
        return cls(**raw)

    @classmethod
    def from_stage_config(cls, cfg: Mapping[str, Any]) -> EngramGuardPipelineConfig:
        """Build `EngramGuardPipelineConfig` directly from a stage YAML (`load_config(...)`)."""
        engram_raw = dict(cfg.get("engram") or {})
        guard_raw = dict(cfg.get("guard_g4") or {})
        train_raw = dict(cfg.get("train") or {})
        loop_raw = dict(cfg.get("loop") or {})

        kwargs: dict[str, Any] = {}
        for k in _PIPELINE_ONLY_ENGRAM_KEYS:
            if k in engram_raw:
                kwargs[k] = engram_raw.pop(k)

        if "use_conv_cache" in engram_raw:
            kwargs["use_conv_cache"] = bool(engram_raw["use_conv_cache"])
        if engram_raw:
            kwargs["engram_cfg"] = _strip_pipeline_engram_keys(engram_raw)

        known = {f.name for f in fields(cls)}
        for k, v in guard_raw.items():
            if k in known:
                kwargs[k] = v
            elif k == "lambda_hurt":
                kwargs["soft_hurt_lambda"] = v
            else:
                raise ValueError(f"unknown guard_g4.* key {k!r}")

        if "sha256_frozen_experts" in train_raw:
            kwargs["enforce_frozen_experts_sha"] = bool(train_raw["sha256_frozen_experts"])
        if bool(loop_raw.get("enabled", False)) and loop_raw.get("num_passes") is not None:
            kwargs.setdefault("active_passes", int(loop_raw["num_passes"]))

        return cls(**kwargs)


@dataclass(frozen=True)
class GuardedGraduationStepResult:
    """Result of one transactional `EngramGuardPipeline.run_guarded_graduation_step(...)` call."""

    promoted: bool
    rolled_back: bool
    rollback_stage: str | None
    max_rollback_diff: float
    graduation_results: tuple[GuardEngramGraduationResult, ...]
    smf_stats: dict[str, Any]
    wise_calibration: dict[int, dict[str, float]]
    scope_thresholds_before: dict[int, float]
    scope_thresholds_after: dict[int, float]
    post_wise_outcome: SoftHurtOutcome | None
    frozen_experts_sha256: str
    frozen_experts_intact: bool
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": bool(self.promoted),
            "rolled_back": bool(self.rolled_back),
            "rollback_stage": self.rollback_stage,
            "max_rollback_diff": float(self.max_rollback_diff),
            "graduation_results": [r.to_dict() for r in self.graduation_results],
            "smf_stats": dict(self.smf_stats),
            "wise_calibration": {
                str(lyr): {str(k): float(v) for k, v in cal.items()}
                for lyr, cal in sorted(self.wise_calibration.items())
            },
            "scope_thresholds_before": {
                str(lyr): float(v) for lyr, v in sorted(self.scope_thresholds_before.items())
            },
            "scope_thresholds_after": {
                str(lyr): float(v) for lyr, v in sorted(self.scope_thresholds_after.items())
            },
            "post_wise_outcome": None if self.post_wise_outcome is None else self.post_wise_outcome.to_diff_dict(),
            "frozen_experts_sha256": str(self.frozen_experts_sha256),
            "frozen_experts_intact": bool(self.frozen_experts_intact),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass
class ContinualTaskSpec:
    """Specification for one sequential task in `EngramGuardPipeline.run_continual_session(...)`."""

    task_id: str
    in_domain_batches: Sequence[Any] | torch.Tensor
    eval_batches: Sequence[Any] | torch.Tensor | None = None
    eval_fn: Callable[..., Mapping[str, float]] | None = None
    post_wise_eval_fn: Callable[..., Mapping[str, float]] | None = None
    compile_fn: Callable[[KVMemBlob, AnchoredMoEEngramBank], Any] | None = None
    failure_records: Sequence[Mapping[str, Any]] | str | Path | FailureLedger | None = None
    candidate_blobs: Sequence[KVMemBlob] | None = None
    kv_eval_fn: Callable[[KVMemBlob], Mapping[str, float]] | None = None
    encode_blob_fn: Callable[[ReflectiveRuleProposal], KVMemBlob] | None = None
    forbidden_item_ids: Iterable[str] | None = None
    domain: str | None = None
    bench_map: Mapping[str, str] | None = None
    calibrate_wise: bool | None = None
    hits_to_harden: int | None = None
    now: float | None = None

    @classmethod
    def from_obj(cls, obj: ContinualTaskSpec | Mapping[str, Any]) -> ContinualTaskSpec:
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            known = {f.name for f in fields(cls)}
            bad = set(obj) - known
            if bad:
                raise ValueError(f"unknown ContinualTaskSpec keys {sorted(bad)}; valid: {sorted(known)}")
            return cls(**dict(obj))
        raise TypeError(f"expected ContinualTaskSpec or Mapping, got {type(obj).__name__}")


@dataclass(frozen=True)
class ContinualTaskReport:
    """Per-task continual acquisition, retention, drift, WISE, and GUARD G4 report."""

    task_id: str
    step_index: int
    promoted: bool
    rolled_back: bool
    rollback_stage: str | None
    max_rollback_diff: float
    loss_before: float
    loss_after: float
    acquisition_gain: float
    task1_loss_after_task: float
    task1_forgetting: float
    general_loss_after_task: float | None
    general_loss_drift: float
    general_max_logit_diff: float
    wise_in_domain_pass_rate: float | None
    wise_out_domain_reject_rate: float | None
    wise_calibration: dict[int, dict[str, float]]
    scope_thresholds: dict[int, float]
    smf_stats: dict[str, Any]
    kv_proposals_promoted: int
    kv_proposals_rejected: int
    frozen_experts_intact: bool
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": str(self.task_id),
            "step_index": int(self.step_index),
            "promoted": bool(self.promoted),
            "rolled_back": bool(self.rolled_back),
            "rollback_stage": self.rollback_stage,
            "max_rollback_diff": float(self.max_rollback_diff),
            "loss_before": float(self.loss_before),
            "loss_after": float(self.loss_after),
            "acquisition_gain": float(self.acquisition_gain),
            "task1_loss_after_task": float(self.task1_loss_after_task),
            "task1_forgetting": float(self.task1_forgetting),
            "general_loss_after_task": (
                None if self.general_loss_after_task is None else float(self.general_loss_after_task)
            ),
            "general_loss_drift": float(self.general_loss_drift),
            "general_max_logit_diff": float(self.general_max_logit_diff),
            "wise_in_domain_pass_rate": (
                None if self.wise_in_domain_pass_rate is None else float(self.wise_in_domain_pass_rate)
            ),
            "wise_out_domain_reject_rate": (
                None if self.wise_out_domain_reject_rate is None else float(self.wise_out_domain_reject_rate)
            ),
            "wise_calibration": {
                str(lyr): {str(k): float(v) for k, v in cal.items()}
                for lyr, cal in sorted(self.wise_calibration.items())
            },
            "scope_thresholds": {str(lyr): float(v) for lyr, v in sorted(self.scope_thresholds.items())},
            "smf_stats": dict(self.smf_stats),
            "kv_proposals_promoted": int(self.kv_proposals_promoted),
            "kv_proposals_rejected": int(self.kv_proposals_rejected),
            "frozen_experts_intact": bool(self.frozen_experts_intact),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class ContinualSessionReport:
    """JSON-serializable end-to-end report for `EngramGuardPipeline.run_continual_session(...)`."""

    num_tasks: int
    task_reports: tuple[ContinualTaskReport, ...]
    mean_acquisition_gain: float
    task1_id: str | None
    task1_initial_loss: float | None
    task1_post_task1_loss: float | None
    task1_final_loss: float | None
    task1_forgetting: float
    task1_retention: float
    general_initial_loss: float | None
    general_final_loss: float | None
    general_domain_drift: float
    general_max_logit_diff: float
    wise_in_domain_pass_rate: float | None
    wise_out_domain_reject_rate: float | None
    wise_per_anchor_rates: dict[int, dict[str, float]]
    guard_g4_promotions: int
    guard_g4_rollbacks: int
    guard_g4_rejections: int
    kv_proposals_promoted: int
    kv_proposals_rejected: int
    initial_frozen_experts_sha256: str
    final_frozen_experts_sha256: str
    frozen_experts_intact: bool
    anchor_layers: tuple[int, ...]
    active_passes: int | None
    final_baseline_items: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_tasks": int(self.num_tasks),
            "task_reports": [t.to_dict() for t in self.task_reports],
            "mean_acquisition_gain": float(self.mean_acquisition_gain),
            "task1_id": self.task1_id,
            "task1_initial_loss": None if self.task1_initial_loss is None else float(self.task1_initial_loss),
            "task1_post_task1_loss": (
                None if self.task1_post_task1_loss is None else float(self.task1_post_task1_loss)
            ),
            "task1_final_loss": None if self.task1_final_loss is None else float(self.task1_final_loss),
            "task1_forgetting": float(self.task1_forgetting),
            "task1_retention": float(self.task1_retention),
            "general_initial_loss": None if self.general_initial_loss is None else float(self.general_initial_loss),
            "general_final_loss": None if self.general_final_loss is None else float(self.general_final_loss),
            "general_domain_drift": float(self.general_domain_drift),
            "general_max_logit_diff": float(self.general_max_logit_diff),
            "wise_in_domain_pass_rate": (
                None if self.wise_in_domain_pass_rate is None else float(self.wise_in_domain_pass_rate)
            ),
            "wise_out_domain_reject_rate": (
                None if self.wise_out_domain_reject_rate is None else float(self.wise_out_domain_reject_rate)
            ),
            "wise_per_anchor_rates": {
                str(lyr): {str(k): float(v) for k, v in rates.items()}
                for lyr, rates in sorted(self.wise_per_anchor_rates.items())
            },
            "guard_g4_promotions": int(self.guard_g4_promotions),
            "guard_g4_rollbacks": int(self.guard_g4_rollbacks),
            "guard_g4_rejections": int(self.guard_g4_rejections),
            "kv_proposals_promoted": int(self.kv_proposals_promoted),
            "kv_proposals_rejected": int(self.kv_proposals_rejected),
            "initial_frozen_experts_sha256": str(self.initial_frozen_experts_sha256),
            "final_frozen_experts_sha256": str(self.final_frozen_experts_sha256),
            "frozen_experts_intact": bool(self.frozen_experts_intact),
            "anchor_layers": [int(lyr) for lyr in self.anchor_layers],
            "active_passes": None if self.active_passes is None else int(self.active_passes),
            "final_baseline_items": {str(k): float(v) for k, v in sorted(self.final_baseline_items.items())},
        }


class EngramGuardPipeline:
    """End-to-end Stage U5 Continual Memory Orchestrator (`MoE-Engram` + `SMF` + Cluster-`WISE` + `GUARD G4`)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        config: EngramGuardPipelineConfig | Mapping[str, Any] | None = None,
        engram_mount: EngramMountManager | None = None,
        engram_bank: AnchoredMoEEngramBank | None = None,
        guard_loop: LSANLGuardOuterLoop | None = None,
        kv_store: SplitHorizonKVBlobStore | None = None,
        smf_tracker: EngramSMFTracker | None = None,
        rule_proposer: FailureLedgerRuleProposer | None = None,
        loop_spec: LoopSpec | None = None,
        loop_controller: Any = None,
        freeze_backbone: bool = True,
    ) -> None:
        self.model = model
        if config is None:
            self.config = EngramGuardPipelineConfig()
        elif isinstance(config, EngramGuardPipelineConfig):
            self.config = config
        elif isinstance(config, Mapping):
            if "guard_g4" in config or "engram" in config:
                self.config = EngramGuardPipelineConfig.from_stage_config(config)
            else:
                self.config = EngramGuardPipelineConfig.from_dict(config)
        else:
            raise TypeError(f"config must be EngramGuardPipelineConfig, Mapping, or None; got {type(config).__name__}")

        parts, phys_layers, detected_ctl = _resolve_parts_and_physical_layers(
            model, loop_controller=loop_controller
        )
        self.parts = parts
        self._phys_layers = phys_layers
        self.loop_controller = detected_ctl
        self.loop_spec = loop_spec if loop_spec is not None else getattr(detected_ctl, "spec", None)

        # Mount or reuse `AnchoredMoEEngramBank`
        self.engram_mount: EngramMountManager | None = engram_mount
        self._owned_mount: bool = False
        self._custom_hooks: list[Any] = []
        existing_on_model = getattr(parts.text_model, "engram", None)

        if engram_mount is not None:
            if engram_bank is not None and engram_mount.bank is not engram_bank:
                raise ValueError("provided engram_bank does not match engram_mount.bank")
            self.engram_bank = engram_mount.bank
        elif engram_bank is not None:
            self.engram_bank = engram_bank
            if existing_on_model is not engram_bank:
                if existing_on_model is not None:
                    raise RuntimeError(
                        "model already has a different engram bank mounted on text_model.engram"
                    )
                self._custom_hooks = _attach_existing_bank_hooks(
                    model,
                    engram_bank,
                    loop_controller=detected_ctl,
                    use_conv_cache=self.config.use_conv_cache,
                )
        elif isinstance(existing_on_model, AnchoredMoEEngramBank):
            self.engram_bank = existing_on_model
        else:
            mount_raw: EngramConfig | EngramMountConfig | dict[str, Any] | None = self.config.engram_cfg
            if isinstance(mount_raw, Mapping):
                mount_raw = _strip_pipeline_engram_keys(mount_raw)
            self.engram_mount = install_engram(
                model,
                mount_raw,
                loop_spec=self.loop_spec,
                loop_controller=detected_ctl,
            )
            self.engram_bank = self.engram_mount.bank
            self._owned_mount = True

        # Enforce strict freeze of backbone parameters while keeping Engram trainable
        engram_param_ids = {id(p) for p in self.engram_bank.parameters()}
        if freeze_backbone:
            for p in self.model.parameters():
                if id(p) not in engram_param_ids:
                    p.requires_grad_(False)
        for p in self.engram_bank.parameters():
            p.requires_grad_(True)

        # Record baseline frozen routed MoE experts SHA-256 checksum
        self.initial_frozen_experts_sha256: str = sha256_frozen_experts(
            self.model,
            include_shared=self.config.include_shared_in_sha,
        )

        # Wire Tier-1 KV-Mem store & GUARD G4 outer loop
        if guard_loop is not None:
            if guard_loop.engram_bank is None:
                guard_loop.engram_bank = self.engram_bank
            elif guard_loop.engram_bank is not self.engram_bank:
                raise ValueError("guard_loop.engram_bank does not match pipeline engram_bank")
            if kv_store is not None and guard_loop.kv_store is not kv_store:
                raise ValueError("provided kv_store does not match guard_loop.kv_store")
            self.guard_loop = guard_loop
            self.kv_store = guard_loop.kv_store
        else:
            if kv_store is None:
                kv_cfg = KVBlobConfig(
                    num_global_layers=2,
                    num_kv_heads=2,
                    head_dim=64,
                    rotary_dim=32,
                    blob_tokens=8,
                    index_dim=32,
                    salience_threshold=0.25,
                    graduation_hits=self.config.graduation_min_hits,
                    graduation_min_stability=self.config.graduation_min_stability,
                )
                kv_store = SplitHorizonKVBlobStore(config=kv_cfg)
            self.kv_store = kv_store
            self.guard_loop = LSANLGuardOuterLoop(
                self.kv_store,
                engram_bank=self.engram_bank,
                config=self.config.to_guard_outer_config(),
            )

        # Wire SMF TF-IDF tracker + EngramEdit reference anchor
        if smf_tracker is None:
            self.smf_tracker = EngramSMFTracker.from_bank(self.engram_bank, capture_ref=True)
        else:
            self.smf_tracker = smf_tracker
            if self.smf_tracker.ref_state is None:
                self.smf_tracker.capture_reference(self.engram_bank)

        self.rule_proposer = (
            rule_proposer
            if rule_proposer is not None
            else FailureLedgerRuleProposer(chronic_fail_streak=self.guard_loop.config.chronic_fail_streak)
        )

        # Accumulated per-anchor calibration hidden states from accepted continual tasks (CPU float32)
        self._accepted_in_domain_hiddens: dict[int, list[torch.Tensor]] = {
            int(lyr): [] for lyr in self.engram_bank.anchor_layers
        }
        self._max_cached_tokens_per_anchor: int = 8192

    # ------------------------------------------------------------------ lifecycle & integrity
    def detach(self) -> None:
        """Remove any hooks owned directly by this pipeline instance."""
        if self._owned_mount and self.engram_mount is not None:
            self.engram_mount.remove()
            self._owned_mount = False
        if self._custom_hooks:
            for h in self._custom_hooks:
                h.remove()
            self._custom_hooks.clear()
            if getattr(self.parts.text_model, "engram", None) is self.engram_bank:
                delattr(self.parts.text_model, "engram")

    def verify_frozen_experts(self, *, raise_on_mismatch: bool | None = None) -> tuple[bool, str]:
        """Verify `sha256_frozen_experts(model, include_shared=...)` matches initial baseline."""
        cur_sha = sha256_frozen_experts(
            self.model,
            include_shared=self.config.include_shared_in_sha,
        )
        intact = cur_sha == self.initial_frozen_experts_sha256
        should_raise = self.config.enforce_frozen_experts_sha if raise_on_mismatch is None else bool(raise_on_mismatch)
        if not intact and should_raise:
            raise RuntimeError(
                f"frozen routed MoE experts SHA-256 mismatch: expected {self.initial_frozen_experts_sha256}, "
                f"got {cur_sha}"
            )
        return intact, cur_sha

    def _effective_active_passes(self, active_passes: int | None) -> int | None:
        return self.config.active_passes if active_passes is None else int(active_passes)

    def collect_anchor_hiddens(
        self,
        token_batches: Sequence[Any] | torch.Tensor,
        *,
        active_passes: int | None = None,
        output_device: torch.device | str = "cpu",
    ) -> dict[int, torch.Tensor]:
        """Capture per-anchor pre-Engram hidden states for `token_batches` cleanly via hooks."""
        return collect_anchor_hiddens(
            self.model,
            self.engram_bank,
            token_batches,
            active_passes=self._effective_active_passes(active_passes),
            loop_controller=self.loop_controller,
            output_device=output_device,
        )

    @torch.no_grad()
    def record_background_batches(
        self,
        token_batches: Sequence[Any] | torch.Tensor,
        *,
        active_passes: int | None = None,
    ) -> int:
        """Populate `smf_tracker` background document frequencies across Tier-1 buckets and routed experts."""
        batches = _normalize_batches(token_batches)
        if not batches:
            return self.smf_tracker.bg_batches

        embed_dev = _model_embed_device(self.model, self.parts)
        was_training = self.model.training
        eff_passes = self._effective_active_passes(active_passes)
        orig_passes = (
            int(self.loop_controller.active_passes)
            if (self.loop_controller is not None and eff_passes is not None)
            else None
        )
        conv_snap = _snapshot_conv_states(self.engram_bank)
        try:
            self.model.eval()
            if self.loop_controller is not None and eff_passes is not None:
                self.loop_controller.set_active_passes(eff_passes)
            for batch in batches:
                input_ids, attention_mask, _ = _unpack_batch(batch, embed_dev)
                if attention_mask is not None:
                    self.model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    self.model(input_ids=input_ids)
                self.smf_tracker.record_background_batch(self.engram_bank, input_ids)
        finally:
            _restore_conv_states(self.engram_bank, conv_snap)
            if self.loop_controller is not None and orig_passes is not None:
                self.loop_controller.set_active_passes(orig_passes)
            self.model.train(was_training)
        return self.smf_tracker.bg_batches

    # ------------------------------------------------------------------ reflective rules -> KV-Mem
    def _default_encode_blob(self, proposal: ReflectiveRuleProposal, *, now: float = 0.0) -> KVMemBlob:
        kv_cfg = self.kv_store.config
        digest = hashlib.sha256(f"{proposal.rule_id}|{proposal.signature}".encode()).digest()
        seed_int = int.from_bytes(digest[:8], "little") & 0x7FFFFFFF
        gen = torch.Generator(device="cpu").manual_seed(seed_int)
        k = torch.randn(
            kv_cfg.num_global_layers,
            kv_cfg.num_kv_heads,
            kv_cfg.blob_tokens,
            kv_cfg.head_dim,
            generator=gen,
        )
        v = torch.randn(
            kv_cfg.num_global_layers,
            kv_cfg.num_kv_heads,
            kv_cfg.blob_tokens,
            kv_cfg.head_dim,
            generator=gen,
        )
        c_dir = F.normalize(torch.randn(kv_cfg.index_dim, generator=gen), dim=-1)
        c_mat = c_dir.unsqueeze(0).expand(kv_cfg.num_global_layers, -1).contiguous()
        salience = max(float(proposal.estimated_salience), float(kv_cfg.salience_threshold) + 0.05)
        return pack_kv_blob(
            k,
            v,
            blob_id=proposal.rule_id,
            config=kv_cfg,
            coarse_centroid=c_mat,
            t_created=float(now),
            t_valid=float(now),
            salience=salience,
            topic_tags=proposal.topic_tags,
        )

    def _synthesize_task_blob(self, task_id: str, *, topic_tags: tuple[str, ...] = (), now: float = 0.0) -> KVMemBlob:
        proposal = ReflectiveRuleProposal(
            rule_id=f"task_blob_{task_id}",
            trigger_condition=f"task={task_id}",
            rule_text=f"[iff task={task_id}] Consolidate verified continual memory trace.",
            pathology_tag="CONTINUAL_TASK",
            source_task_ids=(str(task_id),),
            priority_score=100.0,
            topic_tags=topic_tags or (str(task_id),),
            estimated_salience=0.90,
        )
        return self._default_encode_blob(proposal, now=now)

    def propose_rules_from_failure_ledger(
        self,
        records: Sequence[Mapping[str, Any]] | str | Path | FailureLedger,
        *,
        eval_fn: Callable[[KVMemBlob], Mapping[str, float]],
        encode_blob_fn: Callable[[ReflectiveRuleProposal], KVMemBlob] | None = None,
        forbidden_item_ids: Iterable[str] | None = None,
        bench_map: Mapping[str, str] | None = None,
        now: float | None = None,
        max_proposals: int | None = None,
    ) -> list[GuardProposalResult]:
        """Synthesize rules via `FailureLedgerRuleProposer` and gate into Tier-1 `KV-Mem`."""
        t_now = 0.0 if now is None else float(now)
        eff_encode = (
            encode_blob_fn
            if encode_blob_fn is not None
            else (lambda prop: self._default_encode_blob(prop, now=t_now))
        )
        return self.guard_loop.propose_rules_from_failure_ledger(
            records,
            encode_blob_fn=eff_encode,
            eval_fn=eval_fn,
            proposer=self.rule_proposer,
            forbidden_item_ids=forbidden_item_ids,
            bench_map=bench_map,
            now=now,
            max_proposals=max_proposals,
        )

    # ------------------------------------------------------------------ SMF + EngramEdit consolidation
    def _resolve_smf_budgets(
        self,
        input_ids: torch.Tensor,
    ) -> tuple[int, int, int]:
        cfg = self.engram_bank.config
        frac = self.config.smf_topk_frac
        idx_2g, idx_3g, idx_s2 = compute_causal_ngram_hashes(
            input_ids,
            cfg.tier1a_buckets,
            cfg.tier1b_buckets,
        )
        n_act_1a = int(torch.unique(idx_2g.detach().reshape(-1)).numel())
        n_act_1b = int(
            torch.unique(torch.cat([idx_3g.detach().reshape(-1), idx_s2.detach().reshape(-1)], dim=0)).numel()
        )

        if self.config.smf_top_t_tier1a is not None:
            top_t_1a = int(self.config.smf_top_t_tier1a)
        else:
            top_t_1a = max(
                1,
                min(
                    math.ceil(frac * cfg.tier1a_buckets),
                    math.ceil(frac * max(n_act_1a, 1)),
                ),
            )

        if self.config.smf_top_t_tier1b is not None:
            top_t_1b = int(self.config.smf_top_t_tier1b)
        else:
            top_t_1b = max(
                1,
                min(
                    math.ceil(frac * cfg.tier1b_buckets),
                    math.ceil(frac * max(n_act_1b, 1)),
                ),
            )

        if self.config.smf_top_k_experts is not None:
            top_k_e = int(self.config.smf_top_k_experts)
        else:
            top_k_e = max(1, math.ceil(frac * cfg.num_experts))
            if frac < 1.0 and cfg.num_experts > 1:
                top_k_e = min(top_k_e, cfg.num_experts - 1)

        return top_t_1a, top_t_1b, top_k_e

    def _build_default_smf_compile_fn(
        self,
        in_domain_batches: Sequence[Any] | torch.Tensor | None,
        *,
        active_passes: int | None,
        smf_stats_sink: dict[str, Any],
    ) -> Callable[[KVMemBlob, AnchoredMoEEngramBank], dict[str, Any]]:
        batches = _normalize_batches(in_domain_batches)
        if not batches:
            raise ValueError("in_domain_batches must be non-empty when compile_fn is not supplied")

        embed_dev = _model_embed_device(self.model, self.parts)
        eff_passes = self._effective_active_passes(active_passes)

        def _compile(_blob: KVMemBlob, bank: AnchoredMoEEngramBank) -> dict[str, Any]:
            if self.smf_tracker.ref_state is None:
                self.smf_tracker.capture_reference(bank)

            was_model_training = self.model.training
            was_bank_training = bank.training
            orig_passes = (
                int(self.loop_controller.active_passes)
                if (self.loop_controller is not None and eff_passes is not None)
                else None
            )

            # Save existing WISE thresholds so inner gradient updates can learn new task slots even
            # after prior tasks registered scope prototypes, then restore immediately before eval.
            saved_bank_thresh = float(bank.config.scope_threshold)
            saved_anc_thresh = {
                int(lyr): float(bank.anchor(int(lyr)).config.scope_threshold)
                for lyr in bank.anchor_layers
            }
            saved_anc_shared = {
                int(lyr): (bank.anchor(int(lyr)).config is bank.config)
                for lyr in bank.anchor_layers
            }

            all_selected_experts: set[int] = set()
            last_smf_report: dict[str, Any] = {}
            loss_trace: list[float] = []
            freq_trace: list[float] = []

            any_gamma_zero = any(
                float(bank.anchor(int(lyr)).gamma.detach().abs().max().item()) == 0.0
                for lyr in bank.anchor_layers
            )
            num_steps = max(self.config.engram_steps, 2 if any_gamma_zero else 1)

            try:
                bank.config.scope_threshold = 0.0
                for lyr in bank.anchor_layers:
                    bank.anchor(int(lyr)).config.scope_threshold = 0.0

                self.model.eval()
                bank.eval()
                if self.loop_controller is not None and eff_passes is not None:
                    self.loop_controller.set_active_passes(eff_passes)

                with torch.enable_grad():
                    for step_i in range(num_steps):
                        batch = batches[step_i % len(batches)]
                        input_ids, attention_mask, labels = _unpack_batch(batch, embed_dev)

                        bank.zero_grad(set_to_none=True)
                        if attention_mask is not None:
                            out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        else:
                            out = self.model(input_ids=input_ids, labels=labels)
                        lm_loss = _compute_causal_lm_loss(out, labels)

                        if self.config.freq_reg_lambda > 0.0:
                            freq_loss = self.smf_tracker.frequency_reg_loss(
                                bank, lam=self.config.freq_reg_lambda
                            ).to(device=lm_loss.device, dtype=lm_loss.dtype)
                        else:
                            freq_loss = lm_loss.new_zeros(())
                        total_loss = lm_loss + freq_loss
                        total_loss.backward()

                        top_t_1a, top_t_1b, top_k_e = self._resolve_smf_budgets(input_ids)
                        smf_rep = self.smf_tracker.apply_sparse_grad_mask(
                            bank,
                            input_ids=input_ids,
                            top_t_tier1a=top_t_1a,
                            top_t_tier1b=top_t_1b,
                            top_k_experts=top_k_e,
                            freeze_shared_and_router=self.config.smf_freeze_shared_and_router,
                        )
                        last_smf_report = smf_rep
                        for exp_list in smf_rep.get("selected_experts_by_layer", {}).values():
                            all_selected_experts.update(int(e) for e in exp_list)

                        grad_params = [p for p in bank.parameters() if p.grad is not None]
                        if self.config.engram_max_grad_norm > 0.0 and grad_params:
                            torch.nn.utils.clip_grad_norm_(grad_params, self.config.engram_max_grad_norm)

                        # Pure sparse SGD (no momentum / weight decay) preserves exact 0.0 drift on SMF-masked slots!
                        lr = float(self.config.engram_lr)
                        with torch.no_grad():
                            for p in grad_params:
                                assert p.grad is not None
                                p.sub_(lr * p.grad)
                            if self.config.update_load_balance_bias and bank.config.use_aux_free_balance:
                                bank.update_load_balance_bias()

                        bank.zero_grad(set_to_none=True)
                        loss_trace.append(float(lm_loss.detach().item()))
                        freq_trace.append(float(freq_loss.detach().item()))
            finally:
                bank.zero_grad(set_to_none=True)
                bank.config.scope_threshold = saved_bank_thresh
                for lyr in bank.anchor_layers:
                    anc = bank.anchor(int(lyr))
                    if saved_anc_shared[int(lyr)]:
                        anc.config = bank.config
                    else:
                        anc.config.scope_threshold = saved_anc_thresh[int(lyr)]
                if self.loop_controller is not None and orig_passes is not None:
                    self.loop_controller.set_active_passes(orig_passes)
                if self.loop_controller is not None and callable(getattr(self.loop_controller, "release_graph", None)):
                    self.loop_controller.release_graph()
                if self.engram_mount is not None and callable(getattr(self.engram_mount, "release_graph", None)):
                    self.engram_mount.release_graph()
                self.model.train(was_model_training)
                bank.train(was_bank_training)

            smf_stats_sink.clear()
            smf_stats_sink.update(
                {
                    "steps": int(num_steps),
                    "lm_loss_start": float(loss_trace[0]) if loss_trace else 0.0,
                    "lm_loss_end": float(loss_trace[-1]) if loss_trace else 0.0,
                    "freq_reg_loss_end": float(freq_trace[-1]) if freq_trace else 0.0,
                    "bg_batches": int(self.smf_tracker.bg_batches),
                    **{
                        k: v
                        for k, v in last_smf_report.items()
                        if k
                        not in (
                            "tier1a_selected_indices",
                            "tier1b_selected_indices",
                            "selected_experts_by_layer",
                        )
                    },
                    "selected_experts": sorted(all_selected_experts),
                }
            )
            return {
                "anchor_layers": tuple(int(lyr) for lyr in bank.anchor_layers),
                "expert_ids": tuple(sorted(all_selected_experts)),
            }

        return _compile

    # ------------------------------------------------------------------ Cluster-WISE calibration & telemetry
    @torch.no_grad()
    def _register_and_calibrate_wise(
        self,
        in_domain_h: Mapping[int, torch.Tensor],
        out_domain_h: Mapping[int, torch.Tensor] | None,
    ) -> dict[int, dict[str, float]]:
        cal_by_layer: dict[int, dict[str, float]] = {}
        bank = self.engram_bank

        for lyr in bank.anchor_layers:
            lyr_i = int(lyr)
            h_in = in_domain_h.get(lyr_i)
            if h_in is None or h_in.numel() == 0:
                continue

            protos = bank.register_scope_clusters(
                lyr_i,
                h_in,
                num_clusters=self.config.wise_num_clusters,
                max_iters=self.config.wise_max_iters,
                seed=self.config.wise_seed,
                replace=self.config.wise_replace_prototypes,
            )

            h_out = None if out_domain_h is None else out_domain_h.get(lyr_i)
            if h_out is not None and h_out.numel() > 0 and protos.shape[0] > 0:
                prev_chunks = self._accepted_in_domain_hiddens.get(lyr_i, [])
                if not self.config.wise_replace_prototypes and prev_chunks:
                    cal_in = torch.cat([*prev_chunks, h_in], dim=0)
                else:
                    cal_in = h_in
                cal = calibrate_scope_threshold(
                    cal_in,
                    h_out,
                    protos,
                    target_recall=self.config.wise_target_recall,
                    min_threshold=self.config.wise_min_threshold,
                    max_threshold=self.config.wise_max_threshold,
                )
                anc = bank.anchor(lyr_i)
                if anc.config is bank.config:
                    anc.config = copy.copy(bank.config)
                anc.config.scope_threshold = float(cal["recommended_threshold"])
                cal_by_layer[lyr_i] = cal

        if cal_by_layer:
            mean_thresh = sum(c["recommended_threshold"] for c in cal_by_layer.values()) / float(len(cal_by_layer))
            bank.config.scope_threshold = float(mean_thresh)
        return cal_by_layer

    def _record_accepted_in_domain_hiddens(self, in_domain_h: Mapping[int, torch.Tensor]) -> None:
        cap = self._max_cached_tokens_per_anchor
        for lyr in self.engram_bank.anchor_layers:
            lyr_i = int(lyr)
            h_in = in_domain_h.get(lyr_i)
            if h_in is None or h_in.numel() == 0:
                continue
            h_cpu = h_in.detach().to(device="cpu", dtype=torch.float32)
            if self.config.wise_replace_prototypes:
                self._accepted_in_domain_hiddens[lyr_i] = [h_cpu[-cap:]]
            else:
                chunks = self._accepted_in_domain_hiddens.setdefault(lyr_i, [])
                chunks.append(h_cpu)
                total = sum(int(c.shape[0]) for c in chunks)
                if total > cap:
                    cat = torch.cat(chunks, dim=0)
                    self._accepted_in_domain_hiddens[lyr_i] = [cat[-cap:]]

    @torch.no_grad()
    def measure_wise_scope_rates(
        self,
        in_domain_h: Mapping[int, torch.Tensor] | None,
        out_domain_h: Mapping[int, torch.Tensor] | None,
    ) -> tuple[float | None, float | None, dict[int, dict[str, float]]]:
        """Measure actual Shield-4a cluster-`WISE` pass/reject rates across all anchors."""
        per_anchor: dict[int, dict[str, float]] = {}
        in_rates: list[float] = []
        out_rates: list[float] = []

        def _scope_pass_rate(anc: Any, h_2d: torch.Tensor) -> float:
            dev = anc.scope_prototypes.device
            h_3d = h_2d.detach().to(device=dev, dtype=torch.float32).unsqueeze(0)
            h_sq = h_3d.square().sum(dim=-1, keepdim=True)
            h_norm = torch.sqrt(h_sq.clamp(min=1e-24))
            h_norm_exact = torch.where(h_sq > 0.0, h_norm, torch.zeros_like(h_norm))
            mask = anc._compute_scope_mask(h_3d, h_norm_exact)
            return float(mask.float().mean().item())

        for lyr in self.engram_bank.anchor_layers:
            lyr_i = int(lyr)
            anc = self.engram_bank.anchor(lyr_i)
            entry: dict[str, float] = {
                "scope_threshold": float(anc.config.scope_threshold),
                "num_prototypes": float(anc.scope_prototypes.shape[0]),
            }
            if in_domain_h is not None and lyr_i in in_domain_h and in_domain_h[lyr_i].numel() > 0:
                pr = _scope_pass_rate(anc, in_domain_h[lyr_i])
                entry["in_domain_pass_rate"] = pr
                in_rates.append(pr)
            if out_domain_h is not None and lyr_i in out_domain_h and out_domain_h[lyr_i].numel() > 0:
                rr = 1.0 - _scope_pass_rate(anc, out_domain_h[lyr_i])
                entry["out_domain_reject_rate"] = rr
                out_rates.append(rr)
            per_anchor[lyr_i] = entry

        mean_in = sum(in_rates) / float(len(in_rates)) if in_rates else None
        mean_out = sum(out_rates) / float(len(out_rates)) if out_rates else None
        return mean_in, mean_out, per_anchor

    # ------------------------------------------------------------------ transactional guarded step
    def _snapshot_kv_and_guard(self, candidate_blobs: Sequence[KVMemBlob] | None) -> dict[str, Any]:
        blob_t_invalid: dict[str, float | None] = {
            bid: b.header.t_invalid for bid, b in self.kv_store.blobs.items()
        }
        node_t_invalid: dict[str, float | None] = {
            nid: n.t_invalid for nid, n in self.kv_store.graph.nodes.items()
        }
        cand_t_invalid: list[tuple[KVMemBlob, float | None]] = (
            [(b, b.header.t_invalid) for b in candidate_blobs] if candidate_blobs is not None else []
        )
        return {
            "guard_state": copy.deepcopy(self.guard_loop.state_dict()),
            "blob_t_invalid": blob_t_invalid,
            "node_t_invalid": node_t_invalid,
            "supersession_edges": dict(self.kv_store.graph.supersession_edges),
            "cand_t_invalid": cand_t_invalid,
        }

    def _restore_kv_and_guard(self, snap: Mapping[str, Any]) -> None:
        self.guard_loop.load_state_dict(snap["guard_state"])
        for bid, prev_inv in snap["blob_t_invalid"].items():
            if bid in self.kv_store.blobs:
                self.kv_store.blobs[bid].header.t_invalid = prev_inv
        for nid, prev_inv in snap["node_t_invalid"].items():
            if nid in self.kv_store.graph.nodes:
                self.kv_store.graph.nodes[nid].t_invalid = prev_inv
        self.kv_store.graph.supersession_edges.clear()
        self.kv_store.graph.supersession_edges.update(snap["supersession_edges"])
        for blob, prev_inv in snap["cand_t_invalid"]:
            blob.header.t_invalid = prev_inv

    def run_guarded_graduation_step(
        self,
        *,
        eval_fn: Callable[..., Mapping[str, float]],
        in_domain_batches: Sequence[Any] | torch.Tensor | None = None,
        out_domain_batches: Sequence[Any] | torch.Tensor | None = None,
        compile_fn: Callable[[KVMemBlob, AnchoredMoEEngramBank], Any] | None = None,
        post_wise_eval_fn: Callable[..., Mapping[str, float]] | None = None,
        candidate_blobs: Sequence[KVMemBlob] | None = None,
        bench_map: Mapping[str, str] | None = None,
        calibrate_wise: bool | None = None,
        active_passes: int | None = None,
        now: float | None = None,
    ) -> GuardedGraduationStepResult:
        """Execute one atomic `GUARD G4` Engram graduation + Cluster-`WISE` calibration + SHA-256 verification step."""
        bank = self.engram_bank
        pre_snap = snapshot_engram_pipeline_state(bank)
        pre_guard_kv_snap = self._snapshot_kv_and_guard(candidate_blobs)
        pre_baseline_items = dict(self.guard_loop.baseline_items)
        thresholds_before = _get_anchor_scope_thresholds(bank)

        smf_stats: dict[str, Any] = {}
        eff_compile_fn = (
            compile_fn
            if compile_fn is not None
            else self._build_default_smf_compile_fn(
                in_domain_batches,
                active_passes=active_passes,
                smf_stats_sink=smf_stats,
            )
        )

        def _wrapped_eval(blob: KVMemBlob, cur_bank: AnchoredMoEEngramBank) -> Mapping[str, float]:
            return _call_eval_adapter(eval_fn, blob=blob, bank=cur_bank)

        eff_calibrate = self.config.calibrate_wise if calibrate_wise is None else bool(calibrate_wise)
        eff_passes = self._effective_active_passes(active_passes)
        eff_bench_map = self.guard_loop._resolve_bench_map(bench_map)

        try:
            grad_results = self.guard_loop.graduate_to_engram(
                compile_fn=eff_compile_fn,
                eval_fn=_wrapped_eval,
                bench_map=bench_map,
                now=now,
                candidate_blobs=candidate_blobs,
            )
        except BaseException:
            restore_engram_pipeline_state(bank, pre_snap)
            self._restore_kv_and_guard(pre_guard_kv_snap)
            raise

        if not grad_results:
            intact, cur_sha = self.verify_frozen_experts()
            return GuardedGraduationStepResult(
                promoted=False,
                rolled_back=False,
                rollback_stage=None,
                max_rollback_diff=0.0,
                graduation_results=(),
                smf_stats=smf_stats,
                wise_calibration={},
                scope_thresholds_before=thresholds_before,
                scope_thresholds_after=_get_anchor_scope_thresholds(bank),
                post_wise_outcome=None,
                frozen_experts_sha256=cur_sha,
                frozen_experts_intact=intact,
                rejection_reasons=("no_graduation_candidates",),
            )

        promoted_results = [r for r in grad_results if r.promoted]
        if not promoted_results:
            # Ensure bit-exact restoration including `scope_threshold` even if custom `compile_fn` mutated it
            rolled_back = any(r.rolled_back for r in grad_results)
            max_rb_diff = max((float(r.max_rollback_diff) for r in grad_results), default=0.0)
            if self.config.rollback_on_hurt:
                max_rb_diff = max(max_rb_diff, restore_engram_pipeline_state(bank, pre_snap))
                rolled_back = True
            intact, cur_sha = self.verify_frozen_experts()
            reasons = tuple(reason for r in grad_results for reason in r.rejection_reasons)
            return GuardedGraduationStepResult(
                promoted=False,
                rolled_back=rolled_back,
                rollback_stage="graduate_to_engram" if rolled_back else None,
                max_rollback_diff=float(max_rb_diff),
                graduation_results=tuple(grad_results),
                smf_stats=smf_stats,
                wise_calibration={},
                scope_thresholds_before=thresholds_before,
                scope_thresholds_after=_get_anchor_scope_thresholds(bank),
                post_wise_outcome=None,
                frozen_experts_sha256=cur_sha,
                frozen_experts_intact=intact,
                rejection_reasons=reasons,
            )

        # Step 3: Optional calibrated Cluster-WISE registration + threshold calibration + Soft-HURT re-verification
        wise_cal: dict[int, dict[str, float]] = {}
        post_wise_outcome: SoftHurtOutcome | None = None
        in_batches_norm = _normalize_batches(in_domain_batches)
        out_batches_norm = _normalize_batches(out_domain_batches)

        if eff_calibrate and in_batches_norm:
            try:
                in_h = self.collect_anchor_hiddens(in_batches_norm, active_passes=eff_passes)
                out_h = (
                    self.collect_anchor_hiddens(out_batches_norm, active_passes=eff_passes)
                    if out_batches_norm
                    else None
                )
                wise_cal = self._register_and_calibrate_wise(in_h, out_h)

                # Re-verify Soft-HURT against pre-step baseline items after WISE calibration!
                last_blob_id = promoted_results[-1].blob_id
                last_blob = self.kv_store.blobs.get(last_blob_id)
                if last_blob is None and candidate_blobs:
                    last_blob = next((b for b in candidate_blobs if b.blob_id == last_blob_id), candidate_blobs[-1])
                recheck_fn = post_wise_eval_fn if post_wise_eval_fn is not None else eval_fn
                raw_post = _call_eval_adapter(recheck_fn, blob=last_blob, bank=bank)
                post_clamped = {str(k): _clamp01(v) for k, v in raw_post.items()}
                post_wise_outcome = evaluate_soft_hurt(
                    pre_baseline_items,
                    post_clamped,
                    cfg=self.guard_loop.config.soft_hurt,
                    bench_map=eff_bench_map,
                )
            except BaseException as exc:
                max_rb_diff = restore_engram_pipeline_state(bank, pre_snap)
                self._restore_kv_and_guard(pre_guard_kv_snap)
                self.guard_loop._rejected_engram_count += 1
                self.guard_loop._rollback_engram_count += 1
                self.guard_loop.history.append(
                    {
                        "kind": "engram_wise_calibration_exception_rollback",
                        "max_rollback_diff": float(max_rb_diff),
                        "error_type": type(exc).__name__,
                    }
                )
                raise

            if not post_wise_outcome.promoted:
                rolled_back = False
                max_rb_diff = 0.0
                if self.config.rollback_on_hurt:
                    max_rb_diff = restore_engram_pipeline_state(bank, pre_snap)
                    self._restore_kv_and_guard(pre_guard_kv_snap)
                    rolled_back = True
                    self.guard_loop._rollback_engram_count += 1
                self.guard_loop._rejected_engram_count += 1
                self.guard_loop._record_rejected_hurt_ids(post_clamped, post_wise_outcome.newly_hurt_ids)
                self.guard_loop.history.append(
                    {
                        "kind": "engram_wise_calibration_rollback",
                        "rolled_back": bool(rolled_back),
                        "max_rollback_diff": float(max_rb_diff),
                        "rejection_reasons": list(post_wise_outcome.rejection_reasons),
                        "outcome": post_wise_outcome.to_diff_dict(),
                    }
                )
                intact, cur_sha = self.verify_frozen_experts()
                return GuardedGraduationStepResult(
                    promoted=False,
                    rolled_back=rolled_back,
                    rollback_stage="wise_calibration" if rolled_back else None,
                    max_rollback_diff=float(max_rb_diff),
                    graduation_results=tuple(grad_results),
                    smf_stats=smf_stats,
                    wise_calibration=wise_cal,
                    scope_thresholds_before=thresholds_before,
                    scope_thresholds_after=_get_anchor_scope_thresholds(bank),
                    post_wise_outcome=post_wise_outcome,
                    frozen_experts_sha256=cur_sha,
                    frozen_experts_intact=intact,
                    rejection_reasons=post_wise_outcome.rejection_reasons,
                )

            # Post-WISE Soft-HURT verified: commit accepted calibration hiddens & update baseline scores
            self._record_accepted_in_domain_hiddens(in_h)
            self.guard_loop._record_promoted_scores(post_clamped, post_wise_outcome)

        intact, cur_sha = self.verify_frozen_experts()
        return GuardedGraduationStepResult(
            promoted=True,
            rolled_back=False,
            rollback_stage=None,
            max_rollback_diff=0.0,
            graduation_results=tuple(grad_results),
            smf_stats=smf_stats,
            wise_calibration=wise_cal,
            scope_thresholds_before=thresholds_before,
            scope_thresholds_after=_get_anchor_scope_thresholds(bank),
            post_wise_outcome=post_wise_outcome,
            frozen_experts_sha256=cur_sha,
            frozen_experts_intact=intact,
            rejection_reasons=(),
        )

    # ------------------------------------------------------------------ model loss & logit drift evaluation
    @torch.no_grad()
    def _eval_batches_loss_and_logits(
        self,
        batches: Sequence[Any],
        *,
        active_passes: int | None = None,
        capture_logits: bool = False,
    ) -> tuple[float, list[torch.Tensor]]:
        if not batches:
            return 0.0, []
        embed_dev = _model_embed_device(self.model, self.parts)
        was_training = self.model.training
        eff_passes = self._effective_active_passes(active_passes)
        orig_passes = (
            int(self.loop_controller.active_passes)
            if (self.loop_controller is not None and eff_passes is not None)
            else None
        )
        conv_snap = _snapshot_conv_states(self.engram_bank)
        losses: list[float] = []
        logits_list: list[torch.Tensor] = []
        try:
            self.model.eval()
            if self.loop_controller is not None and eff_passes is not None:
                self.loop_controller.set_active_passes(eff_passes)
            for batch in batches:
                input_ids, attention_mask, labels = _unpack_batch(batch, embed_dev)
                if attention_mask is not None:
                    out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                else:
                    out = self.model(input_ids=input_ids, labels=labels)
                lm_loss = _compute_causal_lm_loss(out, labels)
                losses.append(float(lm_loss.detach().item()))
                if capture_logits:
                    logits = getattr(out, "logits", None)
                    if isinstance(logits, torch.Tensor):
                        logits_list.append(logits.detach().to(device="cpu", dtype=torch.float32).clone())
        finally:
            _restore_conv_states(self.engram_bank, conv_snap)
            if self.loop_controller is not None and orig_passes is not None:
                self.loop_controller.set_active_passes(orig_passes)
            self.model.train(was_training)
        mean_loss = sum(losses) / float(len(losses))
        return mean_loss, logits_list

    # ------------------------------------------------------------------ continual session runner
    def run_continual_session(
        self,
        tasks: Sequence[ContinualTaskSpec | Mapping[str, Any]],
        *,
        baseline_items: Mapping[str, float] | None = None,
        out_domain_batches: Sequence[Any] | torch.Tensor | None = None,
        bench_map: Mapping[str, str] | None = None,
        eval_fn: Callable[..., Mapping[str, float]] | None = None,
        active_passes: int | None = None,
        record_background: bool = True,
    ) -> ContinualSessionReport:
        """Run a multi-task continual memory session and return a JSON-serializable `ContinualSessionReport`."""
        task_specs = [ContinualTaskSpec.from_obj(t) for t in tasks]
        eff_passes = self._effective_active_passes(active_passes)

        if baseline_items is not None:
            self.guard_loop.initialize_baseline(baseline_items, bench_map=bench_map)
        elif bench_map is not None:
            for k, v in bench_map.items():
                self.guard_loop.bench_map[str(k)] = str(v)

        out_batches = _normalize_batches(out_domain_batches)
        if out_batches and record_background and self.smf_tracker.bg_batches == 0:
            self.record_background_batches(out_batches, active_passes=eff_passes)

        # Baseline general-domain loss & logits before any continual updates
        general_initial_loss: float | None = None
        general_init_logits: list[torch.Tensor] = []
        if out_batches:
            general_initial_loss, general_init_logits = self._eval_batches_loss_and_logits(
                out_batches,
                active_passes=eff_passes,
                capture_logits=True,
            )

        task1_spec = task_specs[0] if task_specs else None
        task1_raw_batches = (
            (task1_spec.eval_batches if task1_spec.eval_batches is not None else task1_spec.in_domain_batches)
            if task1_spec is not None
            else None
        )
        task1_eval_batches = _normalize_batches(task1_raw_batches)
        task1_initial_loss: float | None = (
            self._eval_batches_loss_and_logits(task1_eval_batches, active_passes=eff_passes)[0]
            if task1_eval_batches
            else None
        )
        task1_post_task1_loss: float | None = None

        task_reports: list[ContinualTaskReport] = []
        accepted_in_batches_all: list[Any] = []
        total_promotions = 0
        total_rollbacks = 0
        total_rejections = 0
        total_kv_promoted = 0
        total_kv_rejected = 0

        for idx, spec in enumerate(task_specs):
            t_now = float(idx + 1) if spec.now is None else float(spec.now)
            in_batches = _normalize_batches(spec.in_domain_batches)
            eval_batches = _normalize_batches(spec.eval_batches) if spec.eval_batches is not None else in_batches
            loss_before, _ = self._eval_batches_loss_and_logits(eval_batches, active_passes=eff_passes)

            kv_promoted = 0
            kv_rejected = 0
            step_candidate_blobs: list[KVMemBlob] | None = (
                list(spec.candidate_blobs) if spec.candidate_blobs is not None else None
            )

            # Optional FailureLedger -> FailureLedgerRuleProposer -> Tier-1 KV-Mem admission
            if spec.failure_records is not None:
                kv_eval = spec.kv_eval_fn
                if kv_eval is None:
                    base_snap = dict(self.guard_loop.baseline_items)
                    kv_eval = lambda _b, _bs=base_snap: _bs  # noqa: E731
                prop_results = self.propose_rules_from_failure_ledger(
                    spec.failure_records,
                    eval_fn=kv_eval,
                    encode_blob_fn=spec.encode_blob_fn,
                    forbidden_item_ids=spec.forbidden_item_ids,
                    bench_map=spec.bench_map or bench_map,
                    now=t_now,
                )
                admitted_blobs: list[KVMemBlob] = []
                for pr in prop_results:
                    if pr.promoted and pr.admitted:
                        kv_promoted += 1
                        blob_obj = self.kv_store.blobs.get(pr.blob_id)
                        if blob_obj is not None:
                            admitted_blobs.append(blob_obj)
                    else:
                        kv_rejected += 1
                total_kv_promoted += kv_promoted
                total_kv_rejected += kv_rejected

                # Harden admitted blobs if requested (or ensure readiness for graduation)
                target_hits = (
                    int(spec.hits_to_harden)
                    if spec.hits_to_harden is not None
                    else int(self.config.graduation_min_hits)
                )
                for b_idx, blob_obj in enumerate(admitted_blobs):
                    for h_i in range(max(0, target_hits - blob_obj.header.hit_count)):
                        self.kv_store.record_hit(blob_obj.blob_id, now=t_now + 0.01 * (b_idx + h_i + 1))

                if step_candidate_blobs is None and admitted_blobs:
                    step_candidate_blobs = admitted_blobs

            # If neither failure_records nor explicit candidate_blobs produced a ready blob,
            # synthesize and harden a task-scoped KVMemBlob so every continual task runs the full gate.
            if step_candidate_blobs is None:
                ready = self.guard_loop._select_graduation_candidates(now=t_now)
                if not ready:
                    synth_blob = self._synthesize_task_blob(
                        spec.task_id,
                        topic_tags=(spec.domain,) if spec.domain else (spec.task_id,),
                        now=t_now,
                    )
                    if self.kv_store.admit(synth_blob):
                        for h_i in range(max(1, self.config.graduation_min_hits)):
                            self.kv_store.record_hit(synth_blob.blob_id, now=t_now + 0.01 * (h_i + 1))
                        step_candidate_blobs = [synth_blob]
                    else:
                        step_candidate_blobs = [synth_blob]

            # Resolve task evaluator (explicit task eval_fn -> session eval_fn -> loss-based default)
            eff_eval_fn = spec.eval_fn if spec.eval_fn is not None else eval_fn
            if eff_eval_fn is None:
                eff_eval_fn = self._make_default_loss_eval_fn(
                    task_id=spec.task_id,
                    eval_batches=eval_batches,
                    loss_before=loss_before,
                    out_batches=out_batches,
                    general_initial_loss=general_initial_loss,
                    active_passes=eff_passes,
                )

            step_res = self.run_guarded_graduation_step(
                eval_fn=eff_eval_fn,
                in_domain_batches=in_batches,
                out_domain_batches=out_batches if out_batches else None,
                compile_fn=spec.compile_fn,
                post_wise_eval_fn=spec.post_wise_eval_fn,
                candidate_blobs=step_candidate_blobs,
                bench_map=spec.bench_map or bench_map,
                calibrate_wise=spec.calibrate_wise,
                active_passes=eff_passes,
                now=t_now + 0.5,
            )

            if step_res.promoted:
                total_promotions += 1
                accepted_in_batches_all.extend(in_batches)
            else:
                total_rejections += 1
                if step_res.rolled_back:
                    total_rollbacks += 1

            loss_after, _ = self._eval_batches_loss_and_logits(eval_batches, active_passes=eff_passes)
            acquisition_gain = float(loss_before - loss_after)

            # Task-1 retention & forgetting tracking
            if idx == 0:
                task1_loss_now = loss_after
                task1_post_task1_loss = loss_after
                task1_forgetting = 0.0
            else:
                task1_loss_now, _ = self._eval_batches_loss_and_logits(
                    task1_eval_batches, active_passes=eff_passes
                )
                ref_t1 = task1_post_task1_loss if task1_post_task1_loss is not None else task1_loss_now
                task1_forgetting = max(0.0, float(task1_loss_now - ref_t1))

            # General-domain drift tracking
            general_loss_now: float | None = None
            general_loss_drift = 0.0
            general_max_logit_diff = 0.0
            if out_batches:
                general_loss_now, cur_gen_logits = self._eval_batches_loss_and_logits(
                    out_batches,
                    active_passes=eff_passes,
                    capture_logits=True,
                )
                if general_initial_loss is not None:
                    general_loss_drift = float(general_loss_now - general_initial_loss)
                for ref_l, cur_l in zip(general_init_logits, cur_gen_logits):
                    if ref_l.shape == cur_l.shape and ref_l.numel() > 0:
                        diff = float((cur_l - ref_l).abs().max().item())
                        general_max_logit_diff = max(general_max_logit_diff, diff)

            # Measure live Cluster-WISE pass/reject rates on this task's in-domain vs out-of-domain states
            in_h_eval = self.collect_anchor_hiddens(in_batches, active_passes=eff_passes) if in_batches else None
            out_h_eval = self.collect_anchor_hiddens(out_batches, active_passes=eff_passes) if out_batches else None
            wise_in_rate, wise_out_rate, _ = self.measure_wise_scope_rates(in_h_eval, out_h_eval)

            task_reports.append(
                ContinualTaskReport(
                    task_id=str(spec.task_id),
                    step_index=idx,
                    promoted=bool(step_res.promoted),
                    rolled_back=bool(step_res.rolled_back),
                    rollback_stage=step_res.rollback_stage,
                    max_rollback_diff=float(step_res.max_rollback_diff),
                    loss_before=float(loss_before),
                    loss_after=float(loss_after),
                    acquisition_gain=acquisition_gain,
                    task1_loss_after_task=float(task1_loss_now),
                    task1_forgetting=float(task1_forgetting),
                    general_loss_after_task=general_loss_now,
                    general_loss_drift=float(general_loss_drift),
                    general_max_logit_diff=float(general_max_logit_diff),
                    wise_in_domain_pass_rate=wise_in_rate,
                    wise_out_domain_reject_rate=wise_out_rate,
                    wise_calibration=step_res.wise_calibration,
                    scope_thresholds=step_res.scope_thresholds_after,
                    smf_stats=step_res.smf_stats,
                    kv_proposals_promoted=kv_promoted,
                    kv_proposals_rejected=kv_rejected,
                    frozen_experts_intact=bool(step_res.frozen_experts_intact),
                    rejection_reasons=step_res.rejection_reasons,
                )
            )

        # Final session-level summary metrics
        intact, final_sha = self.verify_frozen_experts()
        mean_acq = (
            sum(r.acquisition_gain for r in task_reports) / float(len(task_reports))
            if task_reports
            else 0.0
        )

        task1_final_loss = task_reports[-1].task1_loss_after_task if task_reports else task1_initial_loss
        final_t1_forgetting = task_reports[-1].task1_forgetting if task_reports else 0.0
        if (
            task1_initial_loss is not None
            and task1_post_task1_loss is not None
            and task1_final_loss is not None
            and (task1_initial_loss - task1_post_task1_loss) > 1e-8
        ):
            t1_gain = task1_initial_loss - task1_post_task1_loss
            t1_retained = task1_initial_loss - task1_final_loss
            task1_retention = min(1.0, max(0.0, float(t1_retained / t1_gain)))
        else:
            task1_retention = float(math.exp(-max(0.0, final_t1_forgetting)))

        general_final_loss = task_reports[-1].general_loss_after_task if task_reports else general_initial_loss
        general_domain_drift = task_reports[-1].general_loss_drift if task_reports else 0.0
        general_max_logit_diff = task_reports[-1].general_max_logit_diff if task_reports else 0.0

        # Cumulative Cluster-WISE rates over all accepted tasks vs out-of-domain batches
        final_in_h = (
            self.collect_anchor_hiddens(accepted_in_batches_all, active_passes=eff_passes)
            if accepted_in_batches_all
            else None
        )
        final_out_h = (
            self.collect_anchor_hiddens(out_batches, active_passes=eff_passes)
            if out_batches
            else None
        )
        final_wise_in, final_wise_out, final_wise_per_anchor = self.measure_wise_scope_rates(
            final_in_h, final_out_h
        )

        return ContinualSessionReport(
            num_tasks=len(task_reports),
            task_reports=tuple(task_reports),
            mean_acquisition_gain=float(mean_acq),
            task1_id=None if task1_spec is None else str(task1_spec.task_id),
            task1_initial_loss=task1_initial_loss,
            task1_post_task1_loss=task1_post_task1_loss,
            task1_final_loss=task1_final_loss,
            task1_forgetting=float(final_t1_forgetting),
            task1_retention=float(task1_retention),
            general_initial_loss=general_initial_loss,
            general_final_loss=general_final_loss,
            general_domain_drift=float(general_domain_drift),
            general_max_logit_diff=float(general_max_logit_diff),
            wise_in_domain_pass_rate=final_wise_in,
            wise_out_domain_reject_rate=final_wise_out,
            wise_per_anchor_rates=final_wise_per_anchor,
            guard_g4_promotions=int(total_promotions),
            guard_g4_rollbacks=int(total_rollbacks),
            guard_g4_rejections=int(total_rejections),
            kv_proposals_promoted=int(total_kv_promoted),
            kv_proposals_rejected=int(total_kv_rejected),
            initial_frozen_experts_sha256=self.initial_frozen_experts_sha256,
            final_frozen_experts_sha256=final_sha,
            frozen_experts_intact=bool(intact),
            anchor_layers=tuple(int(lyr) for lyr in self.engram_bank.anchor_layers),
            active_passes=eff_passes,
            final_baseline_items={str(k): float(v) for k, v in sorted(self.guard_loop.baseline_items.items())},
        )

    def _make_default_loss_eval_fn(
        self,
        *,
        task_id: str,
        eval_batches: Sequence[Any],
        loss_before: float,
        out_batches: Sequence[Any],
        general_initial_loss: float | None,
        active_passes: int | None,
    ) -> Callable[[KVMemBlob, AnchoredMoEEngramBank], dict[str, float]]:
        def _default_eval(_blob: KVMemBlob, _bank: AnchoredMoEEngramBank) -> dict[str, float]:
            scores = dict(self.guard_loop.baseline_items)
            cur_loss, _ = self._eval_batches_loss_and_logits(eval_batches, active_passes=active_passes)
            task_key = f"task:{task_id}"
            gain = max(0.0, float(loss_before - cur_loss))
            scores[task_key] = _clamp01(1.0 if gain > 0.0 else scores.get(task_key, 0.0))

            if out_batches and general_initial_loss is not None:
                gen_loss, _ = self._eval_batches_loss_and_logits(out_batches, active_passes=active_passes)
                gen_drift = max(0.0, float(gen_loss - general_initial_loss))
                # Penalize any baseline general items if general-domain loss drifted materially (> 0.05)
                if gen_drift > 0.05:
                    for k, v in list(scores.items()):
                        if k != task_key and v >= self.config.pass_threshold:
                            scores[k] = _clamp01(v - min(1.0, gen_drift))
            return scores

        return _default_eval


__all__ = [
    "ContinualSessionReport",
    "ContinualTaskReport",
    "ContinualTaskSpec",
    "EngramGuardPipeline",
    "EngramGuardPipelineConfig",
    "GuardedGraduationStepResult",
    "collect_anchor_hiddens",
    "restore_engram_pipeline_state",
    "snapshot_engram_pipeline_state",
]
