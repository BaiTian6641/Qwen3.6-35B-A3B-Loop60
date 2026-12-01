"""Assemble the full trainable stack from a config, in the only order that is correct:

    load base (frozen)  ->  D-LSA indexers  ->  hot-expert deltas  ->  stable names
    ->  freeze policy on base params  ->  loop wrap (64 virtual layers)  ->  trainable dict

Stable parameter names are recorded *before* loop wrapping (wrapping renames core/coda layers),
so checkpoints and optimizer state are portable across loop configs.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import nn

from ..debug import register_nonfinite_hooks, require, stage
from ..model.d1_lora import D1LoRAConfig, D1LoRAManager, install_d1_lora
from ..model.engram_mount import EngramMountManager, install_engram
from ..model.experts import (
    ExpertStats,
    HotExpertDeltas,
    attach_hot_expert_deltas,
    fold_expert_deltas_state_into_base_,
    freeze_all_but,
    infer_expert_deltas_spec,
)
from ..model.gdn2 import GDN2Manager, install_gdn2
from ..model.hssd import HSSDConfig, HSSDHandle, apply_hssd
from ..model.introspect import ModelParts, inspect_model
from ..model.loading import load_model
from ..model.loop import LoopController, LoopSpec, _is_expert_param_path, apply_loop, sha256_frozen_experts
from ..model.lsa import LSAConfig, LSAManager, install_lsa
from .checkpoint import collect_trainable, stable_names

log = logging.getLogger("qloop")


@dataclass
class Stack:
    model: nn.Module
    tokenizer: Any
    parts: ModelParts
    loop: LoopController | None = None
    gdn2: GDN2Manager | None = None
    hssd: HSSDHandle | None = None
    lsa: LSAManager | None = None
    deltas: HotExpertDeltas | None = None
    named_trainable: dict[str, nn.Parameter] = field(default_factory=dict)
    named_all: dict[str, nn.Parameter] = field(default_factory=dict)
    carried_params: dict[str, nn.Parameter] = field(default_factory=dict)
    passthrough_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    carried_gdn2_cfg: dict[str, Any] | None = None
    carried_hssd_cfg: dict[str, Any] | None = None
    carried_lsa_cfg: dict[str, Any] | None = None
    frozen_experts_sha256: str | None = None
    frozen_routed_experts_sha256: str | None = None
    _folded_experts: set[tuple[int, int]] = field(default_factory=set)
    load_info: dict[str, Any] = field(default_factory=dict)
    hot_map: dict[int, list[int]] | None = None
    d1_lora: D1LoRAManager | None = None
    carried_d1_lora_cfg: dict[str, Any] | None = None
    engram: EngramMountManager | None = None
    carried_engram_cfg: dict[str, Any] | None = None

    @property
    def device(self) -> torch.device:
        return self.parts.text_model.embed_tokens.weight.device

    @property
    def lm_head_weight(self) -> torch.Tensor:
        require(self.parts.lm_head is not None, "model has no lm_head")
        return self.parts.lm_head.weight

    def hidden(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if position_ids is not None:
            kw["position_ids"] = position_ids
        return self.parts.text_model(**kw).last_hidden_state

    def aux_losses(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if self.loop is not None:
            a = self.loop.aux_loss()
            if a is not None:
                out["loop_aux"] = a
        if self.hssd is not None:
            out["hssd_budget"] = self.hssd.aux_loss()
        if self.lsa is not None:
            a = self.lsa.aux_loss()
            if a is not None:
                out["lsa_kl"] = a
        return out

    def stats(self) -> dict[str, float]:
        s: dict[str, float] = {}
        if self.loop is not None:
            s.update(self.loop.stats())
        if self.gdn2 is not None:
            s.update(self.gdn2.stats())
        if self.hssd is not None:
            s.update(self.hssd.stats())
        if self.lsa is not None:
            s.update(self.lsa.stats())
        if self.d1_lora is not None:
            s.update(self.d1_lora.stats())
        if self.engram is not None:
            s.update(self.engram.stats())
        return s

    def verify_frozen_experts(self) -> str:
        digest = sha256_frozen_experts(self.model)
        if self.frozen_experts_sha256 is not None:
            require(
                digest == self.frozen_experts_sha256,
                "frozen MoE expert parameters mutated during stage",
                expected=self.frozen_experts_sha256,
                actual=digest,
            )
        if self.frozen_routed_experts_sha256 is not None:
            routed_digest = sha256_frozen_experts(self.model, include_shared=False)
            require(
                routed_digest == self.frozen_routed_experts_sha256,
                "frozen routed MoE expert parameters mutated during stage",
                expected=self.frozen_routed_experts_sha256,
                actual=routed_digest,
            )
        return digest

    def checkpoint_params(self) -> dict[str, torch.Tensor]:
        """Cumulative diff relative to the pristine HF base model (`passthrough + carried + trainable + buffers`)."""
        out: dict[str, torch.Tensor] = dict(self.passthrough_tensors)
        for k, p in self.carried_params.items():
            out[k] = p.detach()
        out.update(collect_trainable(self.named_trainable))
        if self.engram is not None:
            for bname, buf in self.engram.bank.named_buffers():
                out[f"engram.{bname}"] = buf.detach()
        return out

    def _is_active_subsystem_param(self, name: str) -> bool:
        if self.loop is not None and (name.startswith("loop_adapters.") or ".loop_adapters." in name):
            return True
        if self.gdn2 is not None and (name.startswith("gdn2_adapter.") or ".gdn2_adapter." in name):
            return True
        if self.lsa is not None and (name.startswith("lsa_indexer.") or ".lsa_indexer." in name):
            return True
        if self.d1_lora is not None and (name.startswith("d1_lora.") or ".d1_lora." in name):
            return True
        return bool(self.engram is not None and (name.startswith("engram.") or ".engram." in name))

    def restore_checkpoint(
        self,
        saved: dict[str, torch.Tensor],
        *,
        strict: bool = True,
        expert_delta_scale: float = 1.0,
        prior_stack_meta: dict[str, Any] | None = None,
        drop_inactive_loop_adapters: bool = False,
    ) -> dict[str, int]:
        """Restore `saved` across both active trainables and frozen prior-stage adaptations."""
        if prior_stack_meta:
            if self.gdn2 is None and isinstance(prior_stack_meta.get("gdn2"), dict):
                self.carried_gdn2_cfg = dict(prior_stack_meta["gdn2"])
            if self.hssd is None and isinstance(prior_stack_meta.get("hssd"), dict):
                self.carried_hssd_cfg = dict(prior_stack_meta["hssd"])
            if self.lsa is None and isinstance(prior_stack_meta.get("lsa"), dict):
                self.carried_lsa_cfg = dict(prior_stack_meta["lsa"])
            if self.d1_lora is None and isinstance(prior_stack_meta.get("d1_lora"), dict):
                self.carried_d1_lora_cfg = dict(prior_stack_meta["d1_lora"])
            if self.engram is None and isinstance(prior_stack_meta.get("engram"), dict):
                self.carried_engram_cfg = dict(prior_stack_meta["engram"])
            if self.deltas is None and prior_stack_meta.get("expert_delta_scale") is not None:
                expert_delta_scale = float(prior_stack_meta["expert_delta_scale"])
        if strict:
            missing = [n for n, p in self.named_trainable.items() if p.requires_grad and n not in saved]
            if missing:
                raise RuntimeError(
                    f"checkpoint mismatch: missing={missing[:10]} (+{max(0, len(missing) - 10)}). "
                    "Did the loop/LSA/expert config change? use strict=false to load partially."
                )
        lookup = self.named_all or self.named_trainable
        engram_buffers: dict[str, tuple[nn.Module, str, torch.Tensor]] = {}
        if self.engram is not None:
            for bname, buf in self.engram.bank.named_buffers():
                full_key = f"engram.{bname}"
                if "." in bname:
                    parent_path, attr = bname.rsplit(".", 1)
                    owner = self.engram.bank.get_submodule(parent_path)
                else:
                    owner, attr = self.engram.bank, bname
                engram_buffers[full_key] = (owner, attr, buf)
        n_train = 0
        n_buffers = 0
        n_pruned = 0
        n_dropped_loop = 0
        carried_shared_expert = False
        prev_passthrough = dict(self.passthrough_tensors)
        try:
            with torch.no_grad():
                for n, t in saved.items():
                    if n in lookup:
                        p = lookup[n]
                        t_use = t
                        if p.shape != t.shape:
                            if (
                                not strict
                                and n.startswith("loop_adapters.")
                                and t.ndim == p.ndim
                                and t.shape[1:] == p.shape[1:]
                                and t.shape[0] > p.shape[0]
                            ):
                                t_use = t[: p.shape[0]]
                                log.info(
                                    "sliced loop_adapters param %s from %s -> %s",
                                    n,
                                    tuple(t.shape),
                                    tuple(p.shape),
                                )
                            else:
                                raise RuntimeError(
                                    f"shape mismatch for {n}: model {tuple(p.shape)} vs ckpt {tuple(t.shape)}"
                                )
                        p.copy_(t_use.to(p.device, p.dtype))
                        if n in self.named_trainable:
                            n_train += 1
                        else:
                            self.carried_params[n] = p
                            if _is_expert_param_path(n, include_shared=True) and not _is_expert_param_path(
                                n, include_shared=False
                            ):
                                carried_shared_expert = True
                    elif n in engram_buffers:
                        owner, attr, cur_buf = engram_buffers[n]
                        if attr == "scope_prototypes":
                            if t.ndim != 2 or t.shape[-1] != cur_buf.shape[-1]:
                                raise RuntimeError(
                                    f"shape mismatch for {n}: expected [M, {cur_buf.shape[-1]}], "
                                    f"got ckpt {tuple(t.shape)}"
                                )
                            setattr(owner, attr, t.detach().to(device=cur_buf.device, dtype=cur_buf.dtype).clone())
                        else:
                            if cur_buf.shape != t.shape:
                                raise RuntimeError(
                                    f"shape mismatch for {n}: model {tuple(cur_buf.shape)} vs ckpt {tuple(t.shape)}"
                                )
                            cur_buf.copy_(t.to(device=cur_buf.device, dtype=cur_buf.dtype))
                        n_buffers += 1
                    else:
                        if strict and not self.named_all:
                            raise RuntimeError(f"checkpoint mismatch: unexpected key {n!r}")
                        if not strict and self._is_active_subsystem_param(n):
                            n_pruned += 1
                            continue
                        if (
                            not strict
                            and drop_inactive_loop_adapters
                            and self.loop is None
                            and (n.startswith("loop_adapters.") or ".loop_adapters." in n)
                        ):
                            n_dropped_loop += 1
                            continue
                        self.passthrough_tensors[n] = t.detach().to("cpu")

                if self.loop is not None and self.loop.spec.gate_clamp is not None and not strict:
                    lo, hi = float(self.loop.spec.gate_clamp[0]), float(self.loop.spec.gate_clamp[1])
                    self.loop.adapters.gates.clamp_(lo, hi)

            if n_pruned > 0:
                log.info("skipped %d pruned active-subsystem tensor(s) from checkpoint passthrough", n_pruned)
            if n_dropped_loop > 0:
                log.info("dropped %d inactive loop_adapters.* tensor(s) from checkpoint passthrough", n_dropped_loop)

            if self.frozen_routed_experts_sha256 is not None:
                routed_digest = sha256_frozen_experts(self.model, include_shared=False)
                require(
                    routed_digest == self.frozen_routed_experts_sha256,
                    "frozen routed MoE expert parameters mutated during checkpoint restore",
                    expected=self.frozen_routed_experts_sha256,
                    actual=routed_digest,
                )

            pre_hot, _pre_rank, _pre_grouped = infer_expert_deltas_spec(
                self.passthrough_tensors,
                skip=self._folded_experts,
            )
            folded = (
                fold_expert_deltas_state_into_base_(
                    self.model,
                    self.passthrough_tensors,
                    scale=expert_delta_scale,
                    skip=self._folded_experts,
                    warn_non_float=(self.deltas is not None),
                )
                if pre_hot
                else set()
            )
            self._folded_experts |= folded

            n_attached_experts = 0
            remaining_hot, inferred_rank, grouped = (
                infer_expert_deltas_spec(self.passthrough_tensors, skip=self._folded_experts)
                if pre_hot
                else ({}, 0, {})
            )
            if remaining_hot and self.deltas is None:
                alpha = (float(inferred_rank) * float(expert_delta_scale)) if inferred_rank > 0 else None
                deltas = attach_hot_expert_deltas(
                    self.model,
                    remaining_hot,
                    rank=inferred_rank,
                    alpha=alpha,
                )
                try:
                    ref = self.parts.text_model.embed_tokens.weight
                    ddt = torch.float32 if ref.dtype != torch.float64 else ref.dtype
                    deltas.to(device=ref.device, dtype=ddt)
                    to_restore: list[tuple[str, nn.Parameter, torch.Tensor]] = []
                    for (layer, e), parts in grouped.items():
                        ld = deltas.deltas[f"L{layer}"]
                        ekey = str(e)
                        for part, (orig_key, tensor) in parts.items():
                            pd = getattr(ld, part, None)
                            require(
                                isinstance(pd, nn.ParameterDict) and ekey in pd,
                                f"unexpected expert_deltas part {part!r} for layer {layer} expert {e}",
                                key=orig_key,
                            )
                            p = pd[ekey]
                            if p.shape != tensor.shape:
                                raise RuntimeError(
                                    f"shape mismatch for {orig_key}: model {tuple(p.shape)} "
                                    f"vs ckpt {tuple(tensor.shape)}"
                                )
                            to_restore.append((orig_key, p, tensor))
                    with torch.no_grad():
                        for p in deltas.parameters():
                            p.requires_grad_(False)
                        for orig_key, p, tensor in to_restore:
                            p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                            self.carried_params[orig_key] = p
                            self.named_all[orig_key] = p
                            self.passthrough_tensors.pop(orig_key, None)
                except Exception:
                    deltas.detach()
                    if getattr(self.parts.text_model, "expert_deltas", None) is deltas:
                        delattr(self.parts.text_model, "expert_deltas")
                    raise
                self.deltas = deltas
                self.hot_map = remaining_hot
                n_attached_experts = sum(len(v) for v in remaining_hot.values())
                log.info(
                    "attached %d carried hot-expert deltas across %d quantized layer(s) (rank=%s, scale=%g)",
                    n_attached_experts,
                    len(remaining_hot),
                    inferred_rank or "full",
                    deltas.scale,
                )
        except Exception:
            self.passthrough_tensors = prev_passthrough
            raise
        if self.deltas is not None:
            self.deltas.clear_checkpoint_cache()

        if self.frozen_experts_sha256 is not None or self.frozen_routed_experts_sha256 is not None:
            if folded:
                if self.frozen_experts_sha256 is not None:
                    self.frozen_experts_sha256 = sha256_frozen_experts(self.model)
                    self.load_info["frozen_experts_sha256"] = self.frozen_experts_sha256
                if self.frozen_routed_experts_sha256 is not None:
                    self.frozen_routed_experts_sha256 = sha256_frozen_experts(self.model, include_shared=False)
                    self.load_info["frozen_routed_experts_sha256"] = self.frozen_routed_experts_sha256
            elif carried_shared_expert and self.frozen_routed_experts_sha256 is not None:
                if self.frozen_experts_sha256 is not None:
                    self.frozen_experts_sha256 = sha256_frozen_experts(self.model)
                    self.load_info["frozen_experts_sha256"] = self.frozen_experts_sha256
                log.info(
                    "refreshed frozen_experts_sha256 after restoring prior-stage carried shared_expert weights "
                    "(routed experts SHA-256 verified unchanged)"
                )
            else:
                self.verify_frozen_experts()
        return {
            "trainable": n_train,
            "carried": len(self.carried_params),
            "passthrough": len(self.passthrough_tensors),
            "folded_experts": len(folded),
            "attached_experts": n_attached_experts,
            "buffers": n_buffers,
        }

    def describe(self) -> dict[str, Any]:
        hssd_desc: dict[str, Any] | None = None
        if self.hssd is not None:
            hssd_desc = {**asdict(self.hssd.cfg), "mu_max": list(self.hssd.cfg.mu_max)}
        elif self.carried_hssd_cfg is not None:
            hssd_desc = dict(self.carried_hssd_cfg)
        return {
            "loop": None if self.loop is None else self.loop.spec.__dict__,
            "gdn2": (asdict(self.gdn2.cfg) if self.gdn2 is not None else self.carried_gdn2_cfg),
            "hssd": hssd_desc,
            "lsa": (self.lsa.cfg.__dict__ if self.lsa is not None else self.carried_lsa_cfg),
            "d1_lora": (self.d1_lora.describe() if self.d1_lora is not None else self.carried_d1_lora_cfg),
            "engram": (self.engram.describe() if self.engram is not None else self.carried_engram_cfg),
            "hot_experts": None if self.hot_map is None else {str(k): v for k, v in self.hot_map.items()},
            "expert_delta_scale": None if self.deltas is None else self.deltas.scale,
            "frozen_experts_sha256": self.frozen_experts_sha256,
            "frozen_routed_experts_sha256": self.frozen_routed_experts_sha256,
            "n_trainable": sum(p.numel() for p in self.named_trainable.values()),
        }


def _parse_hot_layer_filters(
    ecfg: dict[str, Any],
) -> tuple[int | None, int | None, set[int] | None]:
    raw_min = ecfg.get("layer_min")
    raw_max = ecfg.get("layer_max")
    raw_layers = ecfg.get("layers")

    lmin: int | None = None
    if raw_min is not None:
        require(
            isinstance(raw_min, int) and not isinstance(raw_min, bool),
            "experts.layer_min must be an int",
            layer_min=raw_min,
        )
        lmin = int(raw_min)
        require(lmin >= 0, "experts.layer_min must be >= 0", layer_min=lmin)

    lmax: int | None = None
    if raw_max is not None:
        require(
            isinstance(raw_max, int) and not isinstance(raw_max, bool),
            "experts.layer_max must be an int",
            layer_max=raw_max,
        )
        lmax = int(raw_max)
        require(lmax > 0, "experts.layer_max must be > 0", layer_max=lmax)

    if lmin is not None and lmax is not None:
        require(
            lmin < lmax,
            "experts.layer_min must be < experts.layer_max",
            layer_min=lmin,
            layer_max=lmax,
        )

    explicit: set[int] | None = None
    if raw_layers is not None:
        require(
            isinstance(raw_layers, (list, tuple, set)) and not isinstance(raw_layers, (str, bytes)),
            "experts.layers must be a list of ints",
            layers=raw_layers,
        )
        require(
            all(isinstance(x, int) and not isinstance(x, bool) for x in raw_layers),
            "experts.layers entries must be ints",
            layers=raw_layers,
        )
        explicit = {int(x) for x in raw_layers}
        require(bool(explicit), "experts.layers must be non-empty", layers=raw_layers)
        require(
            all(x >= 0 for x in explicit),
            "experts.layers entries must be >= 0",
            layers=sorted(explicit),
        )

    return lmin, lmax, explicit


def _hot_map(ecfg: dict[str, Any]) -> dict[int, list[int]]:
    from ..hub import resolve_run_path

    lmin, lmax, explicit = _parse_hot_layer_filters(ecfg)
    has_filter = lmin is not None or lmax is not None or explicit is not None

    def _keep_layer(layer: int) -> bool:
        if lmin is not None and layer < lmin:
            return False
        if lmax is not None and layer >= lmax:
            return False
        return explicit is None or layer in explicit

    hm_path = resolve_run_path(ecfg.get("hot_map_path"))
    if hm_path:
        import json

        with open(hm_path, encoding="utf-8") as f:
            raw = json.load(f)
        hot = {int(k): [int(e) for e in v] for k, v in raw.items()}
    else:
        path = resolve_run_path(ecfg.get("stats_path"))
        require(
            bool(path) and os.path.exists(path),
            "experts.enabled needs experts.stats_path (run `qloop scan-experts`) or experts.hot_map_path",
            stats_path=path,
        )
        assert path is not None
        stats = ExpertStats.from_json(path)
        sel: dict[str, Any] = {"by": ecfg.get("by", "affinity"), "per_pass": ecfg.get("per_pass", "union")}
        if ecfg.get("per_layer_k") is not None:
            sel["per_layer_k"] = int(ecfg["per_layer_k"])
        elif ecfg.get("mass") is not None:
            sel["mass"] = float(ecfg["mass"])
        else:
            sel["fraction"] = float(ecfg.get("fraction", 0.1))
        if has_filter:
            sel["layers"] = [lyr for lyr in stats.layers() if _keep_layer(lyr)]
        hot = stats.select_hot(**sel)

    if not has_filter:
        return hot
    return {lyr: exps for lyr, exps in hot.items() if _keep_layer(lyr) and exps}


def _enable_gradient_checkpointing(model: nn.Module, text_model: nn.Module) -> bool:
    """Enable non-reentrant gradient checkpointing and input grads on a non-looped model."""
    target: nn.Module | None = None
    for cand in (model, text_model):
        if callable(getattr(cand, "gradient_checkpointing_enable", None)):
            target = cand
            break
    if target is None:
        log.warning(
            "train.gradient_checkpointing=true requested, but neither %s nor %s implements "
            "gradient_checkpointing_enable(); skipping",
            type(model).__name__,
            type(text_model).__name__,
        )
        return False

    try:
        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        target.gradient_checkpointing_enable()

    input_grads_enabled = False
    for cand in (model, text_model):
        enable_fn = getattr(cand, "enable_input_require_grads", None)
        if callable(enable_fn):
            try:
                enable_fn()
                input_grads_enabled = True
                break
            except NotImplementedError:
                continue

    if not input_grads_enabled:
        embed = getattr(text_model, "embed_tokens", None)
        if isinstance(embed, nn.Module):
            if not getattr(embed, "_qloop_input_grad_hook", False):
                def _make_inputs_require_grad(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if (
                        torch.is_grad_enabled()
                        and isinstance(out, torch.Tensor)
                        and out.is_floating_point()
                        and not out.requires_grad
                    ):
                        out.requires_grad_(True)

                embed.register_forward_hook(_make_inputs_require_grad)
                embed._qloop_input_grad_hook = True  # type: ignore[attr-defined]
            input_grads_enabled = True

    log.info(
        "gradient checkpointing enabled on %s (use_reentrant=False, input_require_grads=%s)",
        type(target).__name__,
        input_grads_enabled,
    )
    return True


def build_stack(cfg: dict[str, Any]) -> Stack:
    mcfg = dict(cfg.get("model") or {"name": "toy"})
    with stage("model:load"):
        model, tok, info = load_model(mcfg)
    st = Stack(model, tok, inspect_model(model), load_info=info)

    gcfg = dict(cfg.get("gdn2") or {})
    gdn2_on = bool(gcfg.pop("enabled", False))
    hcfg = dict(cfg.get("hssd") or {})
    hssd_on = bool(hcfg.pop("enabled", False))
    if hssd_on:
        if gdn2_on:
            log.info("both hssd.enabled and gdn2.enabled are true; using Track-B HSSD v3 (skipping GDN-2)")
        with stage("model:hssd"):
            st.hssd = apply_hssd(model, HSSDConfig.from_dict(hcfg))
    elif gdn2_on:
        with stage("model:gdn2"):
            st.gdn2 = install_gdn2(model, gcfg)

    loop_cfg = dict(cfg.get("loop") or {})
    loop_on = bool(loop_cfg.pop("enabled", False))
    loop_spec_pre = LoopSpec.from_dict(loop_cfg) if loop_on else None

    lcfg = dict(cfg.get("lsa") or {})
    if lcfg.pop("enabled", False):
        raw_nqp = lcfg.get("num_query_passes")
        if loop_spec_pre is not None and (raw_nqp == "auto" or (isinstance(raw_nqp, int) and int(raw_nqp) > 1)):
            lcfg["num_query_passes"] = (
                int(loop_spec_pre.num_passes)
                if raw_nqp == "auto"
                else max(int(raw_nqp), int(loop_spec_pre.num_passes))
            )
        with stage("model:lsa"):
            st.lsa = install_lsa(model, LSAConfig.from_dict(lcfg))

    ecfg = dict(cfg.get("experts") or {})
    if ecfg.get("enabled", False):
        with stage("model:expert-deltas"):
            st.hot_map = _hot_map(ecfg)
            n_hot = sum(len(v) for v in st.hot_map.values())
            log.info("hot experts: %d across %d layers", n_hot, len(st.hot_map))
            st.deltas = attach_hot_expert_deltas(model, st.hot_map, rank=int(ecfg.get("rank", 0)),
                                                 alpha=ecfg.get("alpha"))
            ref = st.parts.text_model.embed_tokens.weight
            st.deltas.to(device=ref.device, dtype=torch.float32 if ref.dtype != torch.float64 else ref.dtype)

    names = stable_names(model)
    tcfg = dict(cfg.get("train") or {})
    patterns = list(tcfg.get("trainable") or [])
    allowed_groups = list(tcfg["allowed_groups"]) if tcfg.get("allowed_groups") is not None else None
    if st.gdn2 is not None and st.gdn2.adapters and tcfg.get("train_gdn2", True):
        patterns.append(r"gdn2_adapter\.")
        if allowed_groups is not None and "gdn2_adapters" not in allowed_groups:
            allowed_groups.append("gdn2_adapters")
    if st.hssd is not None and st.hssd.adapters and tcfg.get("train_hssd", True):
        patterns.append(r"hssd_adapter\.")
        if allowed_groups is not None and "hssd_adapters" not in allowed_groups:
            allowed_groups.append("hssd_adapters")
    if st.lsa is not None and tcfg.get("train_lsa", True):
        patterns.append(r"lsa_indexer\.")
    if st.deltas is not None and tcfg.get("train_expert_deltas", True):
        patterns.append(r"expert_deltas\.")
    with stage("model:freeze"):
        if patterns:
            report = freeze_all_but(model, patterns, allowed_groups=allowed_groups,
                                    strict_patterns=bool(tcfg.get("strict_patterns", True)))
            log.info("freeze policy:\n%s", report)
        else:
            for p in model.parameters():
                p.requires_grad_(False)

    check_sha = bool(tcfg.get("sha256_frozen_experts", False))
    if check_sha:
        st.frozen_experts_sha256 = sha256_frozen_experts(model)
        st.frozen_routed_experts_sha256 = sha256_frozen_experts(model, include_shared=False)
        st.load_info["frozen_experts_sha256"] = st.frozen_experts_sha256
        st.load_info["frozen_routed_experts_sha256"] = st.frozen_routed_experts_sha256

    d1_cfg_raw = dict(cfg.get("d1_lora") or {})
    if bool(d1_cfg_raw.get("enabled", False)):
        with stage("model:d1_lora"):
            st.d1_lora = install_d1_lora(model, D1LoRAConfig.from_dict(d1_cfg_raw))
            d1_train = bool(tcfg.get("train_d1_lora", True))
            if allowed_groups is not None and "d1_lora" not in allowed_groups:
                d1_train = False
            for n, p in st.d1_lora.adapters.named_parameters():
                names[id(p)] = f"d1_lora.{n}"
                p.requires_grad_(d1_train)

    engram_cfg_raw = dict(cfg.get("engram") or {})
    if bool(engram_cfg_raw.get("enabled", False)):
        with stage("model:engram"):
            st.engram = install_engram(model, engram_cfg_raw, loop_spec=loop_spec_pre)
            engram_train = bool(tcfg.get("train_engram", True))
            if allowed_groups is not None and "engram" not in allowed_groups:
                engram_train = False
            for n, p in st.engram.bank.named_parameters():
                names[id(p)] = f"engram.{n}"
                p.requires_grad_(engram_train)

    if loop_on and loop_spec_pre is not None:
        with stage("model:loop"):
            st.loop = apply_loop(model, loop_spec_pre)
            if st.engram is not None:
                st.engram.attach_loop_controller(st.loop)
            for n, p in st.loop.adapters.named_parameters():
                names[id(p)] = f"loop_adapters.{n}"
                p.requires_grad_(bool(tcfg.get("train_loop_adapters", True)))

    if bool(tcfg.get("gradient_checkpointing", False)) and st.loop is None:
        with stage("model:grad-checkpoint"):
            st.load_info["gradient_checkpointing"] = _enable_gradient_checkpointing(model, st.parts.text_model)

    if check_sha:
        st.verify_frozen_experts()

    params = {id(p): p for p in model.parameters()}
    if st.d1_lora is not None:
        params.update({id(p): p for p in st.d1_lora.adapters.parameters()})
    if st.engram is not None:
        params.update({id(p): p for p in st.engram.bank.parameters()})
    if st.loop is not None:
        params.update({id(p): p for p in st.loop.adapters.parameters()})
    require(all(i in names for i in params), "a parameter has no stable name (internal error)")
    st.named_all = {names[i]: p for i, p in params.items()}
    st.named_trainable = {names[i]: p for i, p in params.items() if p.requires_grad}
    n_tr = sum(p.numel() for p in st.named_trainable.values())
    log.info("trainable tensors: %d (%.3fM params)", len(st.named_trainable), n_tr / 1e6)
    if int((cfg.get("debug") or {}).get("level", 1)) >= 2 or (cfg.get("debug") or {}).get("nan_hooks"):
        register_nonfinite_hooks(model)
    return st
