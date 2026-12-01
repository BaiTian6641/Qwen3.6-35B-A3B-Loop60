"""Forward-hook mount for `AnchoredMoEEngramBank` (sparse conditional memory replacement for `d1_lora`).

Mounts `AnchoredMoEEngramBank` onto physical core/early anchor layers of any Qwen3.6 / toy backbone
via lightweight forward hooks — zero modifications to frozen base weights or `sha256_frozen_experts`:
  * Captures current-batch `input_ids` via a pre-hook on `parts.text_model.embed_tokens` (and clears
    runtime slots safely in `text_model` pre/post hooks so `inputs_embeds`-only calls never see stale IDs).
  * Precomputes shared causal Tier-1 lexical cues `e_ngram = bank.export_ngram_cues(input_ids)` ONCE per
    forward pass (recomputing cleanly per checkpoint frame during `use_reentrant=False` backward).
  * Attaches residual post-forward hooks `h_out = h + delta` onto each physical anchor layer `L` in
    `bank.anchor_layers`, working seamlessly for both `d=1` (`loop_controller=None`, `pass_idx=0`) and
    `d>=2` looped models (`loop_controller._cur` pass resolution across prelude/core/checkpointing).
  * Preserves exact Step-0 bit-identity (`gamma_init = 0.0` -> `torch.equal`), finite non-zero Step-0
    `gamma.grad`, and exact `sha256_frozen_experts` invariance.
"""
from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from qloop.memory.engram import AnchoredMoEEngramBank, EngramConfig

from .introspect import ModelParts, inspect_model
from .loop import LoopSpec, _in_backward

log = logging.getLogger("qloop")


def _module_device(mod: nn.Module, default: torch.device) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    for val in vars(mod).values():
        if isinstance(val, torch.Tensor):
            return val.device
    return default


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


@dataclass
class EngramMountConfig:
    """Configuration wrapper for mounting `AnchoredMoEEngramBank` via `install_engram()`."""

    enabled: bool = False
    preset: str | None = None
    engram: EngramConfig = field(default_factory=EngramConfig)
    use_conv_cache: bool = False
    _explicit_keys: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> EngramMountConfig:
        raw = dict(d or {})
        enabled = bool(raw.pop("enabled", False))
        use_conv_cache = bool(raw.pop("use_conv_cache", False))
        for key in _PIPELINE_ONLY_ENGRAM_KEYS:
            raw.pop(key, None)
        preset_val = raw.get("preset")
        preset = None if preset_val is None else str(preset_val)
        explicit = frozenset(k for k in raw if k != "preset")
        engram_cfg = EngramConfig.from_dict(raw)
        return cls(
            enabled=enabled,
            preset=preset,
            engram=engram_cfg,
            use_conv_cache=use_conv_cache,
            _explicit_keys=explicit,
        )

    def validate(
        self,
        *,
        num_layers: int | None = None,
        loop_spec: LoopSpec | None = None,
        hidden_size: int | None = None,
    ) -> None:
        self.engram.validate(loop_spec=loop_spec)
        if num_layers is not None:
            oob = [lyr for lyr in self.engram.anchor_layers if not (0 <= lyr < int(num_layers))]
            if oob:
                raise ValueError(
                    f"engram anchor_layers {oob} out of bounds for model with {num_layers} physical layers"
                )
        if hidden_size is not None and self.engram.d_model != int(hidden_size):
            raise ValueError(
                f"engram d_model={self.engram.d_model} does not match model hidden_size={hidden_size}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "preset": self.preset,
            "use_conv_cache": bool(self.use_conv_cache),
            **self.engram.to_dict(),
        }


def _resolve_parts_and_physical_layers(
    model: nn.Module,
    loop_controller: Any = None,
) -> tuple[ModelParts, nn.ModuleList, Any]:
    if loop_controller is not None:
        parts = getattr(loop_controller, "parts", None)
        orig = getattr(loop_controller, "_orig", None)
        orig_layers = orig.get("layers") if isinstance(orig, dict) else None
        if isinstance(parts, ModelParts) and isinstance(orig_layers, nn.ModuleList):
            return parts, orig_layers, loop_controller

    parts = inspect_model(model)
    detected_ctl: Any = None
    for layer in parts.layers:
        ctl_cand = getattr(layer, "_ctl", None)
        if ctl_cand is not None:
            detected_ctl = ctl_cand
            break
    if detected_ctl is not None:
        ctl_parts = getattr(detected_ctl, "parts", None)
        orig = getattr(detected_ctl, "_orig", None)
        orig_layers = orig.get("layers") if isinstance(orig, dict) else None
        if isinstance(ctl_parts, ModelParts) and isinstance(orig_layers, nn.ModuleList):
            return ctl_parts, orig_layers, detected_ctl
    return parts, parts.layers, loop_controller


def _resolve_mount_config(
    cfg: EngramConfig | EngramMountConfig | dict[str, Any] | None,
    *,
    parts: ModelParts,
    num_phys_layers: int,
    loop_spec: LoopSpec | None,
) -> EngramMountConfig:
    model_hidden = getattr(parts.text_config, "hidden_size", None)
    if cfg is None:
        raw_dict: dict[str, Any] = {"enabled": True}
        if model_hidden is not None:
            raw_dict["d_model"] = int(model_hidden)
        if loop_spec is not None:
            raw_dict["num_passes"] = int(loop_spec.num_passes)
            raw_dict["coda_start"] = int(loop_spec.core_end)
        mount_cfg = EngramMountConfig.from_dict(raw_dict)
    elif isinstance(cfg, EngramConfig):
        mount_cfg = EngramMountConfig(enabled=True, preset=None, engram=cfg)
    elif isinstance(cfg, EngramMountConfig):
        mount_cfg = cfg
    elif isinstance(cfg, dict):
        raw_dict = dict(cfg)
        if "d_model" not in raw_dict and model_hidden is not None:
            raw_dict["d_model"] = int(model_hidden)
        if loop_spec is not None:
            if "num_passes" not in raw_dict:
                raw_dict["num_passes"] = int(loop_spec.num_passes)
            if "coda_start" not in raw_dict:
                raw_dict["coda_start"] = int(loop_spec.core_end)
        mount_cfg = EngramMountConfig.from_dict(raw_dict)
    else:
        raise TypeError(
            f"cfg must be EngramConfig, EngramMountConfig, dict, or None; got {type(cfg).__name__}"
        )

    mount_cfg.validate(
        num_layers=num_phys_layers,
        loop_spec=loop_spec,
        hidden_size=None if model_hidden is None else int(model_hidden),
    )
    return mount_cfg


class EngramMountManager:
    """Forward-hook manager attaching `AnchoredMoEEngramBank` to physical backbone layers."""

    def __init__(
        self,
        model: nn.Module,
        cfg: EngramConfig | EngramMountConfig | dict[str, Any] | None = None,
        *,
        loop_spec: LoopSpec | None = None,
        loop_controller: Any = None,
    ) -> None:
        parts, phys_layers, resolved_ctl = _resolve_parts_and_physical_layers(
            model, loop_controller=loop_controller
        )
        eff_spec = loop_spec if loop_spec is not None else getattr(resolved_ctl, "spec", None)
        tm = parts.text_model
        if getattr(tm, "engram", None) is not None:
            raise RuntimeError("engram is already installed on this model; call remove() first")

        self.parts: ModelParts = parts
        self._phys_layers: nn.ModuleList = phys_layers
        self._loop_spec: LoopSpec | None = eff_spec
        self._loop_controller: Any = resolved_ctl
        self.mount_cfg: EngramMountConfig = _resolve_mount_config(
            cfg,
            parts=parts,
            num_phys_layers=len(phys_layers),
            loop_spec=eff_spec,
        )
        self.cfg: EngramConfig = self.mount_cfg.engram
        self.enabled: bool = True
        self._removed: bool = False
        self._hooks: list[Any] = []

        # Non-persistent per-forward runtime slots (never leak autograd graphs across steps)
        self._current_input_ids: torch.Tensor | None = None
        self._cached_e_ngram: torch.Tensor | None = None
        self._visit_counts: dict[int, int] = {}
        self._last_pass_by_layer: dict[int, int] = {}
        self._pass_stack_by_layer: dict[int, list[int]] = {}

        ref = tm.embed_tokens.weight
        bank_dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        self.bank = AnchoredMoEEngramBank(self.cfg, loop_spec=eff_spec)
        self.bank.tier1.to(device=ref.device, dtype=bank_dtype)
        for lyr in self.bank.anchor_layers:
            lyr_dev = _module_device(phys_layers[lyr], ref.device)
            self.bank.anchor(lyr).to(device=lyr_dev, dtype=bank_dtype)

        # Register lightweight lifecycle & residual hooks
        self._hooks.append(tm.register_forward_pre_hook(self._text_model_pre_hook, with_kwargs=True))
        self._hooks.append(tm.register_forward_hook(self._text_model_post_hook))
        self._hooks.append(tm.embed_tokens.register_forward_pre_hook(self._embed_pre_hook))
        for lyr in self.bank.anchor_layers:
            self._hooks.append(phys_layers[lyr].register_forward_hook(self._make_layer_hook(lyr)))

        tm.engram = self.bank
        log.info(
            "engram installed: anchors=%s passes=%d experts=%d top_k=%d aux_free_balance=%s hooks=%d params=%d (%.3fM)",
            self.bank.anchor_layers,
            self.cfg.num_passes,
            self.cfg.num_experts,
            self.cfg.top_k,
            self.cfg.use_aux_free_balance,
            len(self._hooks),
            self.param_count(),
            self.param_count() / 1e6,
        )

    def attach_loop_controller(self, loop_controller: Any) -> None:
        """Link a `LoopController` created after `install_engram()` so virtual pass index resolves via `_cur`."""
        self._loop_controller = loop_controller
        if loop_controller is not None:
            spec = getattr(loop_controller, "spec", None)
            if spec is not None:
                self._loop_spec = spec

    # ------------------------------------------------------------------ hooks
    def _text_model_pre_hook(self, _mod: nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        if _in_backward():
            return
        self._current_input_ids = None
        self._cached_e_ngram = None
        self._visit_counts.clear()
        self._last_pass_by_layer.clear()
        self._pass_stack_by_layer.clear()
        self.bank.clear_checkpoint_cache()

    def _text_model_post_hook(self, _mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
        if _in_backward():
            return
        # Under no_grad / eval, drop cached cues immediately. Under grad-enabled forward, keep
        # `_cached_e_ngram` (computed once at `embed_tokens` outside any layer checkpoint frame)
        # alive so non-reentrant checkpoint recomputation sees the exact same tensor and saved-tensor
        # sequence as original forward; cleared automatically once backward finishes or on next forward.
        if not torch.is_grad_enabled():
            self._cached_e_ngram = None

    def _conv_cache_prev_tokens(self) -> torch.Tensor | None:
        if not self.mount_cfg.use_conv_cache or not self.bank.anchor_layers:
            return None
        st0 = self.bank.anchor(self.bank.anchor_layers[0]).get_conv_state(0)
        return None if st0 is None else st0.prev_tokens

    def _embed_pre_hook(self, _mod: nn.Module, args: tuple[Any, ...]) -> None:
        if _in_backward():
            return
        self._cached_e_ngram = None
        if args and isinstance(args[0], torch.Tensor) and not args[0].is_floating_point():
            ids = args[0].detach()
            self._current_input_ids = ids
            if self.enabled:
                prev_tokens = self._conv_cache_prev_tokens()
                cues = self.bank.export_ngram_cues(ids, prev_tokens=prev_tokens)
                self._cached_e_ngram = cues
                if cues.requires_grad:
                    cues_ref = weakref.ref(cues)

                    def _clear_after_bwd(
                        _grad: torch.Tensor, _ref: weakref.ref[torch.Tensor] = cues_ref
                    ) -> None:
                        target = _ref()
                        if target is not None and self._cached_e_ngram is target:
                            self._cached_e_ngram = None

                    cues.register_hook(_clear_after_bwd)
        else:
            self._current_input_ids = None

    def release_graph(self) -> None:
        """Drop any cached autograd-connected `e_ngram` reference (e.g. if backward is skipped)."""
        self._cached_e_ngram = None
        self.bank.clear_checkpoint_cache()

    def _resolve_pass_idx(self, layer_idx: int) -> int:
        ctl = self._loop_controller
        if ctl is not None:
            cur = getattr(ctl, "_cur", None)
            if cur is not None and len(cur) >= 2:
                r = int(cur[1])
                p_idx = max(0, r - 1)
                return min(p_idx, self.cfg.num_passes - 1)
        if self.cfg.num_passes <= 1:
            return 0
        if _in_backward():
            stack = self._pass_stack_by_layer.get(layer_idx)
            if stack:
                return stack.pop()
            return self._last_pass_by_layer.get(layer_idx, 0)
        cnt = self._visit_counts.get(layer_idx, 0)
        self._visit_counts[layer_idx] = cnt + 1
        p_idx = min(cnt, self.cfg.num_passes - 1)
        self._last_pass_by_layer[layer_idx] = p_idx
        self._pass_stack_by_layer.setdefault(layer_idx, []).append(p_idx)
        return p_idx

    def _matching_input_ids(self, h: torch.Tensor) -> torch.Tensor | None:
        ids = self._current_input_ids
        if ids is None:
            return None
        if h.ndim == 3:
            if ids.ndim == 2 and ids.shape == (h.shape[0], h.shape[1]):
                return ids
            return None
        if h.ndim == 2:
            if ids.ndim == 1 and ids.shape[0] == h.shape[0]:
                return ids
            return None
        return None

    def _resolve_e_ngram(self, h: torch.Tensor) -> torch.Tensor | None:
        cues = self._cached_e_ngram
        if cues is not None:
            if h.ndim == 3 and cues.ndim == 3 and cues.shape[:2] == (h.shape[0], h.shape[1]):
                return cues
            if h.ndim == 2 and cues.ndim == 2 and cues.shape[0] == h.shape[0]:
                return cues
            return None

        ids = self._matching_input_ids(h)
        if ids is None:
            return None

        cues = self.bank.export_ngram_cues(ids, prev_tokens=self._conv_cache_prev_tokens())
        if not _in_backward():
            self._cached_e_ngram = cues
        return cues

    def _make_layer_hook(self, layer_idx: int):
        def hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
            if not self.enabled:
                return None
            is_tuple = isinstance(out, tuple)
            if is_tuple:
                if not out or not isinstance(out[0], torch.Tensor):
                    return None
                h = out[0]
            elif isinstance(out, torch.Tensor):
                h = out
            else:
                return None

            pass_idx = self._resolve_pass_idx(layer_idx)
            e_ngram = self._resolve_e_ngram(h)
            use_conv_cache = self.mount_cfg.use_conv_cache
            cache_ids = self._matching_input_ids(h) if use_conv_cache else None
            delta = self.bank(
                layer_idx,
                h,
                input_ids=cache_ids,
                e_ngram=e_ngram,
                pass_idx=pass_idx,
                use_conv_cache=use_conv_cache,
            )
            h_out = h + delta.to(device=h.device, dtype=h.dtype)
            return (h_out, *out[1:]) if is_tuple else h_out

        return hook

    # ------------------------------------------------------------------ public API
    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset_conv_state(self, layer_idx: int | None = None, *, pass_idx: int | None = None) -> None:
        self.bank.reset_conv_state(layer_idx=layer_idx, pass_idx=pass_idx)

    @torch.no_grad()
    def rollback_conv_state(
        self,
        keep_tokens: int,
        *,
        layer_idx: int | None = None,
        pass_idx: int | None = None,
    ) -> Any:
        return self.bank.rollback_conv_state(keep_tokens, layer_idx=layer_idx, pass_idx=pass_idx)

    def remove(self) -> None:
        if self._removed:
            return
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._current_input_ids = None
        self._cached_e_ngram = None
        self._visit_counts.clear()
        self._last_pass_by_layer.clear()
        self._pass_stack_by_layer.clear()
        self.bank.clear_checkpoint_cache()
        tm = self.parts.text_model
        if getattr(tm, "engram", None) is self.bank:
            delattr(tm, "engram")
        self.enabled = False
        self._removed = True

    def param_count(self) -> int:
        return sum(p.numel() for p in self.bank.parameters())

    @torch.no_grad()
    def update_load_balance_biases(self) -> dict[int, torch.Tensor]:
        """Apply Shield-6 load-balance bias updates across all anchors when `use_aux_free_balance=True`."""
        if not self.cfg.use_aux_free_balance:
            return {}
        return self.bank.update_load_balance_bias()

    def stats(self) -> dict[str, float]:
        gamma_abs_sum = 0.0
        gamma_el = 0
        gamma_max = 0.0
        active_fracs: list[float] = []
        mean_gates: list[float] = []
        bias_abs_sum = 0.0
        bias_el = 0
        bias_max = 0.0

        with torch.no_grad():
            for lyr in self.bank.anchor_layers:
                anc = self.bank.anchor(lyr)
                g_abs = anc.gamma.detach().float().abs()
                gamma_abs_sum += float(g_abs.sum().item())
                gamma_el += int(g_abs.numel())
                gamma_max = max(gamma_max, float(g_abs.max().item()) if g_abs.numel() else 0.0)

                ro = anc._last_route
                if ro is not None and ro.total_gate.numel() > 0:
                    tg = ro.total_gate.detach().float()
                    active_fracs.append(float((tg > 0.0).float().mean().item()))
                    mean_gates.append(float(tg.mean().item()))

                if self.cfg.use_aux_free_balance:
                    b_abs = anc.router_load_bias.detach().float().abs()
                    bias_abs_sum += float(b_abs.sum().item())
                    bias_el += int(b_abs.numel())
                    bias_max = max(bias_max, float(b_abs.max().item()) if b_abs.numel() else 0.0)

        out: dict[str, float] = {
            "engram/gamma_abs_mean": gamma_abs_sum / max(gamma_el, 1),
            "engram/gamma_max": gamma_max,
            "engram/n_anchors": float(len(self.bank.anchor_layers)),
            "engram/n_hooks": float(len(self._hooks)),
            "engram/n_params": float(self.param_count()),
        }
        if active_fracs:
            out["engram/active_token_frac"] = sum(active_fracs) / len(active_fracs)
            out["engram/mean_total_gate"] = sum(mean_gates) / len(mean_gates)
        if self.cfg.use_aux_free_balance:
            out["engram/load_bias_abs_mean"] = bias_abs_sum / max(bias_el, 1)
            out["engram/load_bias_max"] = bias_max
        return out

    def describe(self) -> dict[str, Any]:
        return {
            **self.mount_cfg.to_dict(),
            "enabled": True,
            "active": bool(self.enabled),
            "n_hooks": len(self._hooks),
            "n_params": self.param_count(),
            "param_summary": self.bank.param_summary(),
        }


def install_engram(
    model: nn.Module,
    cfg: EngramConfig | EngramMountConfig | dict[str, Any] | None = None,
    *,
    loop_spec: LoopSpec | None = None,
    loop_controller: Any = None,
) -> EngramMountManager:
    """Install `AnchoredMoEEngramBank` residual hooks onto physical anchor layers of `model`."""
    return EngramMountManager(
        model,
        cfg,
        loop_spec=loop_spec,
        loop_controller=loop_controller,
    )


__all__ = [
    "EngramMountConfig",
    "EngramMountManager",
    "install_engram",
]
