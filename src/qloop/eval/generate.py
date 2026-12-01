"""Cache-based sampling loop shared by eval, GRPO rollouts and the OpenAI-compatible server.

Works with anything that follows the HF causal-LM calling convention

    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    out.logits [B, T, V], out.past_key_values

i.e. the toy model, the loop-retrofitted model and stock HF models. Design choices:

* **Per-sequence by default.** The toy / looped model have no attention mask support (Gated
  DeltaNet recurrent states would be polluted by pad tokens), so prompts are run one at a time.
  The `n` samples of ONE prompt are still batched (same length => no padding needed).
  `padded_batching=True` + `batch_size>1` enables LEFT-padded multi-prompt batches with an
  attention mask, for models that honour it (HF Qwen3.5/3.6 masks padded DeltaNet inputs).
* **Reproducible sampling.** Every (prompt, sample) row owns its own `torch.Generator`, seeded
  from the per-prompt seed => results do not depend on batch composition or resume order.
* **Loop depth.** `depth=r` calls `loop_controller.set_active_passes(r)` for the duration of the
  call and restores the previous value afterwards (also on error).
* **Logprobs.** `return_logprobs=True` returns the log-probability of each sampled token under
  the model distribution (`log_softmax(logits / logprob_temperature)` when `logprob_temperature`
  is set, else raw `log_softmax(logits)` at temperature 1, no top-p), computed directly from the
  already-computed decoding logits at zero extra forward cost.
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Union

import torch
import torch.nn.functional as F

from qloop.debug import describe, require
from qloop.model._cache_compat import extract_output_cache

log = logging.getLogger("qloop")

Prompt = Union[str, list]  # plain text (no template) or a list of chat messages


@dataclass
class GenOut:
    text: str
    token_ids: list[int]
    logprobs: list[float] | None = None
    finish_reason: str = "length"      # "stop" (eos token / stop string) | "length"
    prompt_tokens: int = 0
    stop_reason: str | int | None = None  # eos token id or stop string that ended the sample

    @property
    def completion_tokens(self) -> int:
        return len(self.token_ids)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        return torch.device("cpu")


def _forward_params(model: Any) -> set[str]:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError, AttributeError):
        return set()
    return {n for n, p in sig.parameters.items() if p.kind is not inspect.Parameter.VAR_KEYWORD}


def _as_id_list(x: Any) -> list[int]:
    """Normalise the many return types of HF tokenizers to a flat list[int]."""
    if isinstance(x, dict) or hasattr(x, "input_ids") or (hasattr(x, "keys") and "input_ids" in x):
        x = x["input_ids"]
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if hasattr(x, "tolist") and not isinstance(x, list):
        x = x.tolist()
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple)):
        require(len(x) == 1, "tokenizer returned a batch where one sequence was expected", n=len(x))
        x = x[0]
    return [int(t) for t in x]


def _norm_message(m: Any) -> dict[str, Any]:
    require(isinstance(m, dict) and "role" in m, "chat message must be a dict with 'role'", message=m)
    m = dict(m)
    content = m.get("content")
    if isinstance(content, list):  # OpenAI content parts -> plain text
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                texts.append(str(part.get("text", "")))
            elif isinstance(part, dict):
                raise ValueError(f"unsupported content part type {part.get('type')!r} (text-only Generator)")
        m["content"] = "".join(texts)
    elif content is None:
        m["content"] = ""
    return m


def _is_writable_list(obj: Any, attr: str) -> bool:
    if isinstance(getattr(type(obj), attr, None), property):
        return False
    return isinstance(getattr(obj, attr, None), list)


def _is_tensor_tree(val: Any) -> bool:
    if val is None or isinstance(val, torch.Tensor):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_tensor_tree(x) for x in val)
    if isinstance(val, dict):
        return all(_is_tensor_tree(v) for v in val.values())
    return False


def _stack_state_value(vals: list[Any], repeats: list[int]) -> tuple[bool, Any, bool]:
    """Stack per-prompt recurrent/conv state values into batch dim 0.

    Returns `(ok, stacked_value, saw_tensor)`.
    """
    if all(v is None for v in vals):
        return True, None, False
    if any(v is None for v in vals):
        return False, None, False
    v0 = vals[0]
    if isinstance(v0, torch.Tensor):
        if not all(isinstance(v, torch.Tensor) for v in vals):
            return False, None, False
        if v0.numel() == 0:
            if not all(v.numel() == 0 for v in vals):
                return False, None, False
            return True, v0.clone(), False
        if v0.ndim < 1 or v0.shape[0] != 1:
            return False, None, False
        trail = v0.shape[1:]
        if not all(
            v.ndim == v0.ndim and v.shape[0] == 1 and v.shape[1:] == trail and v.dtype == v0.dtype
            for v in vals
        ):
            return False, None, False
        parts = [v.clone() if r == 1 else v.repeat_interleave(r, dim=0) for v, r in zip(vals, repeats)]
        stacked = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return True, stacked.contiguous(), True
    if isinstance(v0, list):
        if not all(isinstance(v, list) and len(v) == len(v0) for v in vals):
            return False, None, False
        out_l: list[Any] = []
        saw = False
        for i in range(len(v0)):
            ok, item, s = _stack_state_value([v[i] for v in vals], repeats)
            if not ok:
                return False, None, False
            out_l.append(item)
            saw = saw or s
        return True, out_l, saw
    if isinstance(v0, tuple):
        if not all(isinstance(v, tuple) and len(v) == len(v0) for v in vals):
            return False, None, False
        out_t: list[Any] = []
        saw = False
        for i in range(len(v0)):
            ok, item, s = _stack_state_value([v[i] for v in vals], repeats)
            if not ok:
                return False, None, False
            out_t.append(item)
            saw = saw or s
        return True, tuple(out_t), saw
    if isinstance(v0, dict):
        keys = list(v0.keys())
        if not all(isinstance(v, dict) and set(v.keys()) == set(keys) for v in vals):
            return False, None, False
        out_d: dict[Any, Any] = {}
        saw = False
        for k in keys:
            ok, item, s = _stack_state_value([v[k] for v in vals], repeats)
            if not ok:
                return False, None, False
            out_d[k] = item
            saw = saw or s
        return True, out_d, saw
    return False, None, False


def _stack_left_padded_kv(vals: list[Any], repeats: list[int], max_len: int) -> tuple[bool, Any, bool]:
    """Left-pad full-attention KV tensors `[1, G, L_p, D]` with zeros to `[B, G, max_len, D]`.

    Returns `(ok, stacked_kv, saw_tensor)`.
    """
    if all(v is None for v in vals):
        return True, None, False
    if any(v is None for v in vals):
        return False, None, False
    if not all(isinstance(v, torch.Tensor) for v in vals):
        return False, None, False
    v0 = vals[0]
    if v0.numel() == 0:
        if not all(v.numel() == 0 for v in vals):
            return False, None, False
        return True, v0.clone(), False
    if v0.ndim != 4 or v0.shape[0] != 1:
        return False, None, False
    g, d = int(v0.shape[1]), int(v0.shape[3])
    for v in vals:
        if v.ndim != 4 or v.shape[0] != 1 or int(v.shape[1]) != g or int(v.shape[3]) != d:
            return False, None, False
        if int(v.shape[2]) > max_len or v.dtype != v0.dtype:
            return False, None, False
    total_b = sum(repeats)
    out = v0.new_zeros((total_b, g, max_len, d))
    row_off = 0
    for v, r in zip(vals, repeats):
        seq_l = int(v.shape[2])
        if seq_l > 0:
            out[row_off : row_off + r, :, max_len - seq_l :, :] = v
        row_off += r
    return True, out, True


def _is_stackable_cache(cache: Any) -> bool:
    """Fast check whether a B=1 prefill cache supports unpadded hybrid stacking."""
    if cache is None or isinstance(cache, (dict, list, tuple, set, str, bytes, int, float, bool)):
        return False
    if not hasattr(cache, "__dict__"):
        return False
    # Reject quantized slot caches (`QuantizedHybridCache`) whose slots are custom quant wrappers
    k_slots = getattr(cache, "_k_slots", None)
    if isinstance(k_slots, list) and any(s is not None for s in k_slots):
        return False

    has_top_kv = _is_writable_list(cache, "key_cache") and _is_writable_list(cache, "value_cache")
    has_top_lin = _is_writable_list(cache, "conv_states") or _is_writable_list(cache, "recurrent_states")
    layers = getattr(cache, "layers", None)
    has_layers = isinstance(layers, list) and len(layers) > 0

    if not (has_top_kv or has_top_lin or has_layers):
        return False

    for attr in ("conv_states", "recurrent_states"):
        if _is_writable_list(cache, attr) and not all(_is_tensor_tree(x) for x in getattr(cache, attr)):
            return False

    if hasattr(cache, "engram_conv_states") and not _is_tensor_tree(cache.engram_conv_states):
        return False

    if has_layers:
        saw_layer_state = False
        for lyr in layers:
            if not hasattr(lyr, "__dict__"):
                return False
            if hasattr(lyr, "_quantized_keys") and getattr(lyr, "_quantized_keys", None) is not None:
                return False
            if hasattr(lyr, "keys") or hasattr(lyr, "values"):
                saw_layer_state = True
            for attr in ("conv_states", "conv_state", "recurrent_states", "recurrent_state"):
                if hasattr(lyr, attr):
                    saw_layer_state = True
                    if not _is_tensor_tree(getattr(lyr, attr)):
                        return False
        if not saw_layer_state and not has_top_kv and not has_top_lin:
            return False

    return True


def _shallow_copy_metadata(val: Any) -> Any:
    if isinstance(val, list):
        return list(val)
    if isinstance(val, set):
        return set(val)
    if isinstance(val, dict):
        return dict(val)
    return val


def _stack_hybrid_caches(caches: list[Any], repeats: list[int], prompt_lens: list[int]) -> Any | None:
    """Stack `B=1` unpadded prefill caches into one batched hybrid cache (`B = sum(repeats)`).

    Supports `ToyHybridCache`, HF `Qwen3_5DynamicCache`, HF `DynamicCache` (both top-level list
    and `.layers[l]` representations). Full-attention KV caches are left-padded to `max(prompt_lens)`
    with zeros; linear-attention `conv_states` / `recurrent_states` are stacked/repeated cleanly with
    ZERO padding tokens. Returns `None` if the cache type cannot be safely stacked.
    """
    if not caches or not all(_is_stackable_cache(c) for c in caches):
        return None
    cls = type(caches[0])
    if not all(type(c) is cls for c in caches):
        return None
    max_len = max(prompt_lens)
    total_b = sum(repeats)

    try:
        dst = cls.__new__(cls)
    except Exception:
        return None

    c0 = caches[0]
    handled_top = {"key_cache", "value_cache", "conv_states", "recurrent_states", "layers", "engram_conv_states"}
    for k_attr, v_attr in vars(c0).items():
        if k_attr in handled_top:
            continue
        dst.__dict__[k_attr] = _shallow_copy_metadata(v_attr)

    saw_any_tensor = False

    # 1. Top-level writable KV caches (`ToyHybridCache`, `Qwen3_5DynamicCache`, legacy HF `DynamicCache`)
    if _is_writable_list(c0, "key_cache") and _is_writable_list(c0, "value_cache"):
        n_slots = len(c0.key_cache)
        if not all(
            _is_writable_list(c, "key_cache")
            and _is_writable_list(c, "value_cache")
            and len(c.key_cache) == n_slots
            and len(c.value_cache) == n_slots
            for c in caches
        ):
            return None
        new_kc: list[Any] = []
        new_vc: list[Any] = []
        for l_idx in range(n_slots):
            ok_k, stk_k, sk = _stack_left_padded_kv([c.key_cache[l_idx] for c in caches], repeats, max_len)
            ok_v, stk_v, sv = _stack_left_padded_kv([c.value_cache[l_idx] for c in caches], repeats, max_len)
            if not (ok_k and ok_v):
                return None
            new_kc.append(stk_k)
            new_vc.append(stk_v)
            saw_any_tensor = saw_any_tensor or sk or sv
        dst.__dict__["key_cache"] = new_kc
        dst.__dict__["value_cache"] = new_vc

    # 2. Top-level writable linear-attention states (`conv_states`, `recurrent_states`)
    for state_attr in ("conv_states", "recurrent_states"):
        if _is_writable_list(c0, state_attr):
            n_slots = len(getattr(c0, state_attr))
            if not all(_is_writable_list(c, state_attr) and len(getattr(c, state_attr)) == n_slots for c in caches):
                return None
            new_st: list[Any] = []
            for l_idx in range(n_slots):
                ok_s, stk_s, ss = _stack_state_value([getattr(c, state_attr)[l_idx] for c in caches], repeats)
                if not ok_s:
                    return None
                new_st.append(stk_s)
                saw_any_tensor = saw_any_tensor or ss
            dst.__dict__[state_attr] = new_st

    # 3. Optional `engram_conv_states`
    if "engram_conv_states" in vars(c0):
        if not all("engram_conv_states" in vars(c) for c in caches):
            return None
        ok_e, stk_e, se = _stack_state_value([c.engram_conv_states for c in caches], repeats)
        if not ok_e:
            return None
        dst.__dict__["engram_conv_states"] = stk_e
        saw_any_tensor = saw_any_tensor or se

    # 4. HF >= 5.x per-layer `cache.layers[l]` (`DynamicLayer`, `LinearAttentionLayer`, etc.)
    if isinstance(getattr(c0, "layers", None), list) and len(c0.layers) > 0:
        n_layers = len(c0.layers)
        if not all(isinstance(getattr(c, "layers", None), list) and len(c.layers) == n_layers for c in caches):
            return None
        new_layers: list[Any] = []
        layer_handled = {"keys", "values", "conv_states", "conv_state", "recurrent_states", "recurrent_state"}
        for l_idx in range(n_layers):
            l0 = c0.layers[l_idx]
            l_cls = type(l0)
            if not all(type(c.layers[l_idx]) is l_cls for c in caches):
                return None
            try:
                dst_lyr = l_cls.__new__(l_cls)
            except Exception:
                return None
            for lk, lv in vars(l0).items():
                if lk in layer_handled:
                    continue
                if lk == "batch_size" and isinstance(lv, int):
                    dst_lyr.__dict__[lk] = total_b
                elif lk == "max_batch_size" and isinstance(lv, int):
                    dst_lyr.__dict__[lk] = max(lv, total_b)
                elif lk == "cumulative_length" and isinstance(lv, int):
                    dst_lyr.__dict__[lk] = max_len if lv > 0 else 0
                else:
                    dst_lyr.__dict__[lk] = _shallow_copy_metadata(lv)
            if "keys" in vars(l0) or "values" in vars(l0):
                ok_k, stk_k, sk = _stack_left_padded_kv(
                    [getattr(c.layers[l_idx], "keys", None) for c in caches], repeats, max_len
                )
                ok_v, stk_v, sv = _stack_left_padded_kv(
                    [getattr(c.layers[l_idx], "values", None) for c in caches], repeats, max_len
                )
                if not (ok_k and ok_v):
                    return None
                if "keys" in vars(l0):
                    dst_lyr.__dict__["keys"] = stk_k
                if "values" in vars(l0):
                    dst_lyr.__dict__["values"] = stk_v
                saw_any_tensor = saw_any_tensor or sk or sv
            for s_attr in ("conv_states", "conv_state", "recurrent_states", "recurrent_state"):
                if s_attr in vars(l0):
                    ok_s, stk_s, ss = _stack_state_value(
                        [getattr(c.layers[l_idx], s_attr, None) for c in caches], repeats
                    )
                    if not ok_s:
                        return None
                    dst_lyr.__dict__[s_attr] = stk_s
                    saw_any_tensor = saw_any_tensor or ss
            new_layers.append(dst_lyr)
        dst.__dict__["layers"] = new_layers

    if not saw_any_tensor:
        return None
    if isinstance(dst.__dict__.get("_seen_tokens"), int):
        dst.__dict__["_seen_tokens"] = max_len
    return dst


def _has_mounted_engram(model: Any) -> bool:
    """Return True if `model` (or any submodule) has a stateful Engram bank/mount attached.

    Model-mounted `AnchoredMoEEngramBank` / `EngramMountManager` stores `prev_tokens` and
    `_conv_states` on the module itself (not in KV cache), so mixing `B=1` prefill with
    `B>1` batched decode breaks its batch shape.
    """
    engram_types = ("AnchoredMoEEngramBank", "ZipfianTieredMoEEngram", "EngramMountManager")

    def _is_engram_obj(obj: Any) -> bool:
        if obj is None:
            return False
        if type(obj).__name__ in engram_types:
            return True
        if callable(getattr(obj, "export_ngram_cues", None)):
            return True
        return hasattr(obj, "anchors") and hasattr(obj, "anchor_layers")

    seen: set[int] = set()
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if _is_engram_obj(cur):
            return True
        for attr in ("engram", "engram_bank", "engram_mount"):
            val = getattr(cur, attr, None)
            if val is not None and _is_engram_obj(val):
                return True
        for attr in ("model", "backbone"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen:
                stack.append(nxt)
        if isinstance(cur, torch.nn.Module):
            for mod in cur.modules():
                if id(mod) in seen:
                    continue
                seen.add(id(mod))
                if _is_engram_obj(mod):
                    return True
                for attr in ("engram", "engram_bank", "engram_mount"):
                    val = getattr(mod, attr, None)
                    if val is not None and _is_engram_obj(val):
                        return True
    return False


def _iter_mounted_hot_deltas(model: Any) -> Iterator[Any]:
    """Yield every mounted `HotExpertDeltas`-like object found on `model` or its submodules."""
    hot_delta_types = ("HotExpertDeltas", "_StandaloneHotExpertDeltas")

    def _is_hot_deltas_obj(obj: Any, *, from_attr: bool = False) -> bool:
        if obj is None:
            return False
        if type(obj).__name__ in hot_delta_types:
            attached = getattr(obj, "attached", None)
            if isinstance(attached, bool):
                return attached
            handles = getattr(obj, "_handles", None)
            if isinstance(handles, list):
                return bool(handles) or bool(getattr(obj, "deltas", None))
            return True
        if from_attr:
            if bool(getattr(obj, "attached", False)):
                return True
            if isinstance(getattr(obj, "deltas", None), torch.nn.ModuleDict):
                return True
        return False

    seen: set[int] = set()
    yielded: set[int] = set()
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if _is_hot_deltas_obj(cur) and id(cur) not in yielded:
            yielded.add(id(cur))
            yield cur
        for attr in ("expert_deltas", "hot_deltas"):
            val = getattr(cur, attr, None)
            if val is not None and _is_hot_deltas_obj(val, from_attr=True) and id(val) not in yielded:
                yielded.add(id(val))
                yield val
        for attr in ("model", "backbone"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen:
                stack.append(nxt)
        if isinstance(cur, torch.nn.Module):
            for mod in cur.modules():
                if id(mod) in seen:
                    continue
                seen.add(id(mod))
                if _is_hot_deltas_obj(mod) and id(mod) not in yielded:
                    yielded.add(id(mod))
                    yield mod
                for attr in ("expert_deltas", "hot_deltas"):
                    val = getattr(mod, attr, None)
                    if val is not None and _is_hot_deltas_obj(val, from_attr=True) and id(val) not in yielded:
                        yielded.add(id(val))
                        yield val


def _has_mounted_hot_deltas(model: Any) -> bool:
    """Return True if `model` (or any submodule) has mounted `HotExpertDeltas` hooks."""
    return any(True for _ in _iter_mounted_hot_deltas(model))


def _has_cudagraph_unsafe_hot_deltas(model: Any, *, decode_tokens: int | None = None) -> bool:
    """Return True if `model` has mounted `HotExpertDeltas` that cannot safely run in a CUDA graph.

    A mounted `HotExpertDeltas` is considered CUDA-graph-safe only when
    `bool(getattr(mod, "cudagraph_safe_decode", False))` is True (and, when `decode_tokens` is
    provided, `decode_tokens <= getattr(mod, "_STATIC_DECODE_MAX_TOKENS", decode_tokens)` so
    eager warmup in `CUDAGraphDecodeRunner` populates `_static_base_cache` before capture).
    """
    for mod in _iter_mounted_hot_deltas(model):
        if not bool(getattr(mod, "cudagraph_safe_decode", False)):
            return True
        if decode_tokens is not None:
            max_tok = getattr(mod, "_STATIC_DECODE_MAX_TOKENS", None)
            if max_tok is not None and int(decode_tokens) > int(max_tok):
                return True
    return False


def _has_active_sparse_lsa(model: Any) -> bool:
    """Return True if `model` has any active sparse/hybrid D-LSA indexer attached.

    `lsa_attention` anchors sink tokens at `[0 .. sinks)` and block boundaries at `kpos // block_size`,
    which shift on left-padded shorter rows (`has_left_pad=True`). Equal-length batches
    (`has_left_pad=False`) and single-prompt `n > 1` rollouts remain unaffected and fully batched.
    """
    if not isinstance(model, torch.nn.Module):
        return False
    for mod in model.modules():
        ix = getattr(mod, "lsa_indexer", None)
        if ix is None and "LSAIndexer" in type(mod).__name__:
            ix = mod
        if ix is None:
            continue
        mode = getattr(getattr(ix, "cfg", None), "mode", None)
        if mode is None:
            mode = getattr(ix, "mode", None)
        if mode in ("sparse", "hybrid"):
            return True
    return False


def _find_toy_text_model(model: Any) -> Any | None:
    """Return the underlying `ToyTextModel` if `model` is (or wraps) a toy model, else `None`."""
    try:
        from qloop.model.toy import ToyTextModel
    except Exception:
        return None
    cur = model
    for _ in range(4):
        if isinstance(cur, ToyTextModel):
            return cur
        nxt = getattr(cur, "model", None)
        if nxt is None:
            nxt = getattr(cur, "backbone", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return None


@contextlib.contextmanager
def _unpadded_toy_decode_context(toy_tm: Any | None, state_box: dict[str, torch.Tensor | None]) -> Iterator[None]:
    """Scoped RoPE `position_ids` + left-pad `attention_mask` bridge for `ToyTextModel` decode steps."""
    if toy_tm is None:
        yield
        return
    from qloop.model import toy as toy_mod

    rotary = getattr(toy_tm, "rotary_emb", None)
    impl = str(getattr(getattr(toy_tm, "config", None), "_attn_implementation", "eager"))
    orig_attn = toy_mod.TOY_ATTENTION_FUNCTIONS.get(impl)

    def _rotary_pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        pos = state_box.get("position_ids")
        if pos is not None and len(args) >= 2:
            return (args[0], pos, *args[2:])
        return None

    def _masked_toy_attn(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        scaling: float | None = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> Any:
        active_mask = state_box.get("attention_mask")
        if active_mask is None or orig_attn is None:
            assert orig_attn is not None
            return orig_attn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        if orig_attn is toy_mod.dense_causal_attention:
            h, g = query.shape[1], key.shape[1]
            tq, tk = query.shape[-2], key.shape[-2]
            k_rep = key.repeat_interleave(h // g, dim=1)
            v_rep = value.repeat_interleave(h // g, dim=1)
            qpos = torch.arange(tk - tq, tk, device=query.device)[:, None]
            causal = torch.arange(tk, device=query.device)[None, :] <= qpos
            key_ok = active_mask[:, None, None, :tk].to(dtype=torch.bool, device=query.device)
            mask = causal[None, None, :, :] & key_ok
            o = F.scaled_dot_product_attention(query, k_rep, v_rep, attn_mask=mask, scale=scaling)
            return o.transpose(1, 2), None
        return orig_attn(module, query, key, value, active_mask, scaling=scaling, dropout=dropout, **kwargs)

    rot_handle = rotary.register_forward_pre_hook(_rotary_pre) if rotary is not None else None
    if orig_attn is not None:
        toy_mod.TOY_ATTENTION_FUNCTIONS[impl] = _masked_toy_attn
    try:
        yield
    finally:
        if rot_handle is not None:
            rot_handle.remove()
        if orig_attn is not None:
            toy_mod.TOY_ATTENTION_FUNCTIONS[impl] = orig_attn


class Generator:
    """`generate(prompts, ...) -> list (per prompt) of list (per sample) of GenOut`."""

    def __init__(self, model: Any, tokenizer: Any, device: Any = None, loop_controller: Any = None, *,
                 batch_size: int = 1, padded_batching: bool = False,
                 unpadded_batched_decode: bool | None = None,
                 use_cuda_graphs: bool | None = None,
                 static_cache_max_len: int | None = None,
                 eos_token_ids: Sequence[int] | None = None,
                 max_context: int | None = None, chat_template_kwargs: dict[str, Any] | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else _model_device(model)
        self.loop_controller = loop_controller
        self.batch_size = max(1, int(batch_size))
        self.padded_batching = bool(padded_batching)
        self._unpadded_explicit: bool | None = (
            None if unpadded_batched_decode is None else bool(unpadded_batched_decode)
        )
        self.unpadded_batched_decode: bool = (
            bool(unpadded_batched_decode)
            if unpadded_batched_decode is not None
            else (not self.padded_batching and self.batch_size > 1)
        )
        if use_cuda_graphs is None:
            raw_cg = os.environ.get("QLOOP_W3_CUDA_GRAPHS", "").strip().lower()
            self.use_cuda_graphs: bool = raw_cg in ("1", "true", "yes", "on")
        else:
            self.use_cuda_graphs = bool(use_cuda_graphs)
        self.static_cache_max_len: int | None = (
            None if static_cache_max_len is None else max(1, int(static_cache_max_len))
        )
        self._cuda_graph_runner: Any = None
        self._last_cuda_graph_used: bool = False
        self.max_context = max_context
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.eos_token_ids = self._resolve_eos(eos_token_ids)
        params = _forward_params(model)
        self._accepts_mask = "attention_mask" in params
        self._accepts_position_ids = "position_ids" in params
        self._accepts_cache_position = "cache_position" in params
        self._logits_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self._cache_kw = "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"
        self._toy_tm = _find_toy_text_model(model)
        if self.padded_batching and not self._accepts_mask:
            raise ValueError(f"padded_batching=True but {type(model).__name__}.forward has no attention_mask "
                             "argument; left padding would silently corrupt outputs")
        log.debug("Generator: device=%s eos=%s batch_size=%d padded=%s unpadded_batched=%s cuda_graphs=%s "
                  "logits_kw=%s loop=%s",
                  self.device, self.eos_token_ids, self.batch_size, self.padded_batching,
                  self.unpadded_batched_decode, self.use_cuda_graphs, self._logits_kw, loop_controller is not None)

    def _get_cuda_graph_runner(self) -> Any:
        if self._cuda_graph_runner is None:
            from qloop.infer.engine import CUDAGraphDecodeRunner
            from qloop.model._cache_compat import cache_kwarg_name
            from qloop.model.introspect import find_lm_head, find_text_model

            tm: Any = None
            head: Any = None
            if isinstance(self.model, torch.nn.Module):
                try:
                    cand_tm = find_text_model(self.model)
                    if cand_tm is not self.model:
                        vocab_sz = getattr(getattr(cand_tm, "config", None), "vocab_size", None)
                        cand_head = find_lm_head(self.model, vocab_sz)
                        if cand_head is not None:
                            tm, head = cand_tm, cand_head
                except Exception:
                    tm, head = None, None

            def _inspect_forward_flags(mod: Any) -> tuple[str, bool, bool, bool]:
                ckw = cache_kwarg_name(mod)
                try:
                    sig = inspect.signature(mod.forward)
                    explicit = {
                        n
                        for n, p in sig.parameters.items()
                        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    }
                    has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                except (TypeError, ValueError, AttributeError):
                    explicit, has_varkw = set(), False
                return (
                    ckw,
                    ("attention_mask" in explicit) or has_varkw,
                    ("position_ids" in explicit) or has_varkw,
                    ("cache_position" in explicit) or has_varkw,
                )

            if tm is not None and head is not None:
                tm_cache_kw, tm_mask, tm_pos, tm_cpos = _inspect_forward_flags(tm)

                def _step_fn_tm(
                    input_ids: torch.Tensor,
                    position_ids: torch.Tensor,
                    cache_position: torch.Tensor,
                    static_cache: Any,
                ) -> torch.Tensor:
                    kwargs: dict[str, Any] = {
                        tm_cache_kw: static_cache,
                        "use_cache": True,
                    }
                    if tm_mask:
                        kwargs["attention_mask"] = None
                    if tm_pos:
                        kwargs["position_ids"] = position_ids
                    if tm_cpos:
                        kwargs["cache_position"] = cache_position
                    tm_out = tm(input_ids=input_ids, **kwargs)
                    h_last = getattr(tm_out, "last_hidden_state", None)
                    if h_last is None and isinstance(tm_out, (tuple, list)):
                        h_last = tm_out[0]
                    require(h_last is not None and h_last.dim() == 3, "text_model output has no [B,T,H] hidden state")
                    lg = head(h_last[:, -1:, :])
                    return lg[:, -1, :].float()

                self._cuda_graph_runner = CUDAGraphDecodeRunner(
                    text_model=tm,
                    lm_head=head,
                    step_fn=_step_fn_tm,
                )
            else:
                m_cache_kw, m_mask, m_pos, m_cpos = _inspect_forward_flags(self.model)

                def _step_fn_outer(
                    input_ids: torch.Tensor,
                    position_ids: torch.Tensor,
                    cache_position: torch.Tensor,
                    static_cache: Any,
                ) -> torch.Tensor:
                    kwargs: dict[str, Any] = {
                        m_cache_kw: static_cache,
                        "use_cache": True,
                    }
                    if m_mask:
                        kwargs["attention_mask"] = None
                    if m_pos:
                        kwargs["position_ids"] = position_ids
                    if m_cpos:
                        kwargs["cache_position"] = cache_position
                    out = self.model(input_ids=input_ids, **kwargs)
                    lg = getattr(out, "logits", None)
                    if lg is None and isinstance(out, (tuple, list)):
                        lg = out[0]
                    require(lg is not None and lg.dim() == 3, "model output has no [B,T,V] .logits", out=out)
                    return lg[:, -1, :].float()

                self._cuda_graph_runner = CUDAGraphDecodeRunner(
                    text_model=self._toy_tm,
                    lm_head=None,
                    step_fn=_step_fn_outer,
                )
        return self._cuda_graph_runner

    def clear_cuda_graphs(self) -> None:
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.clear()

    # ------------------------------------------------------------------ tokenizer helpers
    def _resolve_eos(self, explicit: Sequence[int] | None) -> set[int]:
        if explicit is not None:
            return {int(t) for t in explicit}
        ids: set[int] = set()
        for src in (getattr(self.tokenizer, "eos_token_id", None),
                    getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)):
            if src is None:
                continue
            ids.update(int(t) for t in (src if isinstance(src, (list, tuple, set)) else [src]))
        if not ids:
            log.warning("Generator: no eos token id found on tokenizer/model; generation stops only at "
                        "max_new_tokens or stop strings")
        return ids

    @property
    def max_depth(self) -> int | None:
        return None if self.loop_controller is None else int(self.loop_controller.spec.num_passes)

    def _pad_id(self) -> int:
        pid = getattr(self.tokenizer, "pad_token_id", None)
        if pid is None:
            pid = min(self.eos_token_ids) if self.eos_token_ids else 0
        return int(pid)

    def encode_text(self, text: str) -> list[int]:
        try:
            return _as_id_list(self.tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return _as_id_list(self.tokenizer.encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        try:
            return self.tokenizer.decode(list(ids), skip_special_tokens=True)
        except TypeError:
            return self.tokenizer.decode(list(ids))

    def render_prompt(self, prompt: Prompt, chat_template_kwargs: dict[str, Any] | None = None) -> str:
        if isinstance(prompt, str):
            return prompt
        require(isinstance(prompt, (list, tuple)) and len(prompt) > 0,
                "prompt must be a str or a non-empty list of chat messages", prompt=prompt)
        kw = dict(self.chat_template_kwargs)
        kw.update(chat_template_kwargs or {})
        messages = [_norm_message(m) for m in prompt]
        out = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        if isinstance(out, str):
            return out
        return self.decode(_as_id_list(out))  # tokenizer ignored tokenize=False

    def encode_prompt(self, prompt: Prompt, chat_template_kwargs: dict[str, Any] | None = None) -> list[int]:
        ids = self.encode_text(self.render_prompt(prompt, chat_template_kwargs))
        require(len(ids) > 0, "prompt encoded to zero tokens", prompt=prompt)
        if self.max_context is not None and len(ids) >= self.max_context:
            raise ValueError(f"prompt has {len(ids)} tokens >= max_context={self.max_context}")
        return ids

    # ------------------------------------------------------------------ context managers
    @contextlib.contextmanager
    def depth(self, depth: int | None) -> Iterator[None]:
        """Temporarily set the loop depth (no-op for depth=None)."""
        if depth is None:
            yield
            return
        lc = self.loop_controller
        require(lc is not None, "loop depth requested but this Generator has no loop_controller "
                "(pass the LoopController returned by apply_loop)", depth=depth)
        prev = lc.active_passes
        lc.set_active_passes(int(depth))
        try:
            yield
        finally:
            lc.set_active_passes(prev)

    @contextlib.contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was_training = bool(getattr(self.model, "training", False))
        if was_training:
            self.model.eval()
        try:
            yield
        finally:
            if was_training:
                self.model.train()

    # ------------------------------------------------------------------ public API
    def _should_use_unpadded_batch(self, bs: int, override: bool | None) -> bool:
        if self.padded_batching or _has_mounted_engram(self.model):
            return False
        if override is not None:
            return bool(override)
        if self.unpadded_batched_decode:
            return True
        if self._unpadded_explicit is False:
            return False
        return bs > 1

    def generate(self, prompts: Sequence[Prompt], max_new_tokens: int = 256, temperature: float = 0.0,
                 top_p: float = 1.0, n: int = 1, stop: Sequence[str] | None = None,
                 seed: int | Sequence[int] = 0, *, top_k: int = 0, depth: int | None = None,
                 return_logprobs: bool = False, logprob_temperature: float | None = None,
                 chat_template_kwargs: dict[str, Any] | None = None,
                 batch_size: int | None = None,
                 unpadded_batched_decode: bool | None = None) -> list[list[GenOut]]:
        if isinstance(prompts, (str, dict)):
            raise TypeError("generate() takes a LIST of prompts; wrap a single prompt as [prompt]")
        prompts = list(prompts)
        require(n >= 1 and max_new_tokens >= 0, "need n >= 1 and max_new_tokens >= 0", n=n,
                max_new_tokens=max_new_tokens)
        require(0.0 < top_p <= 1.0, "top_p must be in (0, 1]", top_p=top_p)
        if logprob_temperature is not None:
            require(float(logprob_temperature) > 0.0, "logprob_temperature must be > 0",
                    logprob_temperature=logprob_temperature)
        if isinstance(seed, int):
            seeds = [seed * 1_000_003 + i for i in range(len(prompts))]
        else:
            seeds = [int(s) for s in seed]
            require(len(seeds) == len(prompts), "need one seed per prompt", seeds=len(seeds), prompts=len(prompts))
        stops = [s for s in (stop or []) if s]
        encoded = [self.encode_prompt(p, chat_template_kwargs) for p in prompts]
        bs = max(1, int(batch_size or self.batch_size))
        use_unpadded = self._should_use_unpadded_batch(bs, unpadded_batched_decode)
        if not self.padded_batching and not use_unpadded:
            bs = 1
        results: list[list[GenOut]] = [[] for _ in prompts]
        t0 = time.time()
        with self.depth(depth), self._eval_mode(), torch.no_grad():
            order = sorted(range(len(prompts)), key=lambda i: -len(encoded[i])) if bs > 1 else range(len(prompts))
            order = list(order)
            for c in range(0, len(order), bs):
                chunk = order[c:c + bs]
                keys, row_seeds = [], []
                for pi in chunk:
                    for j in range(n):
                        keys.append(pi)
                        row_seeds.append((seeds[pi] * 7919 + j) % (2**62))
                if use_unpadded and (len(chunk) > 1 or n > 1):
                    chunk_prompts = [encoded[pi] for pi in chunk]
                    outs = self._generate_unpadded_batched(
                        chunk_prompts,
                        n,
                        row_seeds,
                        max_new_tokens,
                        temperature,
                        top_p,
                        top_k,
                        stops,
                        return_logprobs,
                        logprob_temperature=logprob_temperature,
                    )
                else:
                    rows = [encoded[pi] for pi in chunk for _ in range(n)]
                    outs = self._generate_rows(rows, row_seeds, max_new_tokens, temperature, top_p, top_k, stops,
                                               return_logprobs, logprob_temperature=logprob_temperature)
                for pi, o in zip(keys, outs):
                    results[pi].append(o)
        ntok = sum(o.completion_tokens for r in results for o in r)
        dt = max(time.time() - t0, 1e-9)
        log.debug("generate: %d prompts x n=%d depth=%s -> %d tokens in %.1fs (%.1f tok/s)", len(prompts), n,
                  depth, ntok, dt, ntok / dt)
        return results

    # ------------------------------------------------------------------ internals
    def _forward(self, ids: torch.Tensor, cache: Any, mask: torch.Tensor | None, prefill: bool,
                 position_ids: torch.Tensor | None = None) -> Any:
        kwargs: dict[str, Any] = {"use_cache": True}
        if cache is not None:
            kwargs[self._cache_kw] = cache
        if mask is not None and self._accepts_mask:
            kwargs["attention_mask"] = mask
        if position_ids is not None and self._accepts_position_ids:
            kwargs["position_ids"] = position_ids
        if prefill and self._logits_kw:
            kwargs[self._logits_kw] = 1
        out = self.model(input_ids=ids, **kwargs)
        logits = getattr(out, "logits", None)
        if logits is None and isinstance(out, (tuple, list)):
            logits = out[0]
        require(logits is not None and logits.dim() == 3, "model output has no [B,T,V] .logits", out=out)
        new_cache = extract_output_cache(out)
        require(new_cache is not None, "model returned no past_key_values/cache with use_cache=True; Generator needs a "
                "cache-capable model", model=type(self.model).__name__)
        return logits[:, -1, :].float(), new_cache

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
                gens: list[torch.Generator] | None) -> torch.Tensor:
        if temperature <= 0 or gens is None:
            return logits.argmax(dim=-1)
        x = logits / float(temperature)
        if top_k and top_k > 0 and top_k < x.shape[-1]:
            kth = torch.topk(x, top_k, dim=-1).values[..., -1:]
            x = x.masked_fill(x < kth, float("-inf"))
        probs = torch.softmax(x, dim=-1)
        if top_p < 1.0:
            sp, si = probs.sort(dim=-1, descending=True)
            cum = sp.cumsum(dim=-1)
            sp = sp.masked_fill(cum - sp > top_p, 0.0)  # always keeps the top-1 token
            probs = torch.zeros_like(probs).scatter_(-1, si, sp)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        picks = [torch.multinomial(probs[i], 1, generator=gens[i]) for i in range(probs.shape[0])]
        return torch.cat(picks).to(logits.device)

    def _hit_stop(self, toks: list[int], stops: list[str], window: int) -> str | None:
        tail = self.decode(toks[-window:])
        for s in stops:
            if s in tail:
                return s
        return None

    def _decode_from_prefill(
        self,
        logits: torch.Tensor,
        cache: Any,
        lens: list[int],
        seeds: list[int],
        attn: torch.Tensor | None,
        row_pos: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stops: list[str],
        want_lp: bool,
        *,
        logprob_temperature: float | None = None,
        use_toy_bridge: bool = False,
    ) -> list[GenOut]:
        b = len(lens)
        pad = self._pad_id()
        sampling = temperature > 0
        gens = None
        if sampling:
            gdev = self.device if self.device.type in ("cuda", "cpu") else torch.device("cpu")
            gens = [torch.Generator(device=gdev).manual_seed(int(s)) for s in seeds]
        window = (max(len(s) for s in stops) + 16) if stops else 0

        toks: list[list[int]] = [[] for _ in range(b)]
        lps: list[list[float]] = [[] for _ in range(b)]
        finish = ["length"] * b
        reason: list[str | int | None] = [None] * b
        done = [False] * b
        toy_state: dict[str, torch.Tensor | None] = {"attention_mask": None, "position_ids": None}
        ctx = _unpadded_toy_decode_context(self._toy_tm if use_toy_bridge else None, toy_state)
        can_cuda_graph = (
            self.use_cuda_graphs
            and self.device.type == "cuda"
            and attn is None
            and row_pos is None
            and not use_toy_bridge
            and max_new_tokens > 1
            and cache is not None
            and not isinstance(cache, (dict, list, tuple, set, str, bytes, int, float, bool))
            and getattr(cache, "mode", None) != "hadamard_int4"
            and getattr(cache, "_pending_replay", None) is None
            and not _has_mounted_engram(self.model)
            and not _has_cudagraph_unsafe_hot_deltas(self.model, decode_tokens=b)
            and all(lens[0] == seq_l for seq_l in lens)
        )
        cg_slot: Any = None
        cg_runner: Any = None
        cg_prepared = False
        self._last_cuda_graph_used = False
        with ctx:
            for step in range(max_new_tokens):
                on_gen_dev = gens is None or gens[0].device == logits.device
                logits_s = logits if on_gen_dev else logits.to(gens[0].device)
                nxt = self._sample(logits_s, temperature, top_p, top_k, gens).to(logits.device)
                lp_vals = None
                if want_lp:
                    lp_logits = (
                        logits / float(logprob_temperature)
                        if (logprob_temperature is not None and float(logprob_temperature) != 1.0)
                        else logits
                    )
                    lp_vals = torch.log_softmax(lp_logits, dim=-1).gather(1, nxt[:, None]).squeeze(1).tolist()
                nxt_l = nxt.tolist()
                for i in range(b):
                    if done[i]:
                        continue
                    tok = int(nxt_l[i])
                    toks[i].append(tok)
                    if lp_vals is not None:
                        lps[i].append(float(lp_vals[i]))
                    if tok in self.eos_token_ids:
                        done[i], finish[i], reason[i] = True, "stop", tok
                    elif stops:
                        hit = self._hit_stop(toks[i], stops, window)
                        if hit is not None:
                            done[i], finish[i], reason[i] = True, "stop", hit
                    if not done[i] and self.max_context is not None and lens[i] + len(toks[i]) >= self.max_context:
                        done[i] = True  # finish_reason stays "length"
                if all(done) or step == max_new_tokens - 1:
                    break
                feed = torch.tensor([[tk[-1] if not d else pad] for tk, d in zip(toks, done)], dtype=torch.long,
                                    device=self.device)
                if can_cuda_graph and not cg_prepared:
                    cg_prepared = True
                    from qloop.infer.engine import OptimizedLoopInferenceEngine, choose_static_cache_bucket

                    ctl = self.loop_controller
                    if ctl is None:
                        ctl = OptimizedLoopInferenceEngine._detect_loop(self.model)
                    cur_depth = 1 if ctl is None else int(ctl.active_passes)
                    kv_mode = str(getattr(cache, "mode", "native") or "native")
                    bucket_len = choose_static_cache_bucket(
                        int(lens[0]) + int(max_new_tokens), self.static_cache_max_len
                    )
                    cg_runner = self._get_cuda_graph_runner()
                    cg_slot = cg_runner.prepare_prefill(
                        cache,
                        int(lens[0]),
                        depth=cur_depth,
                        batch_size=b,
                        max_cache_len=bucket_len,
                        kv_mode=kv_mode,
                        model=self.model,
                    )
                    if cg_slot is not None:
                        cache = cg_slot.static_cache
                        self._last_cuda_graph_used = True
                if cg_slot is not None:
                    pos = int(lens[0]) + step
                    logits = cg_runner.replay_step(cg_slot, feed, pos, model=self.model)
                else:
                    if attn is not None:
                        attn = torch.cat([attn, torch.ones((b, 1), dtype=attn.dtype, device=attn.device)], dim=1)
                    pos_ids = row_pos[:, None] if row_pos is not None else None
                    if use_toy_bridge:
                        toy_state["attention_mask"] = attn
                        toy_state["position_ids"] = pos_ids
                    logits, cache = self._forward(feed, cache, attn, prefill=False, position_ids=pos_ids)
                    if row_pos is not None:
                        step_inc = torch.tensor(
                            [0 if d else 1 for d in done], dtype=row_pos.dtype, device=row_pos.device
                        )
                        row_pos = row_pos + step_inc

        outs = []
        for i in range(b):
            body = toks[i][:-1] if (finish[i] == "stop" and isinstance(reason[i], int)) else toks[i]
            text = self.decode(body)
            if finish[i] == "stop" and isinstance(reason[i], str):
                cut = min((text.find(s) for s in stops if s in text), default=-1)
                if cut >= 0:
                    text = text[:cut]
            outs.append(GenOut(text, toks[i], lps[i] if want_lp else None, finish[i], lens[i], reason[i]))
        return outs

    def _generate_rows(self, rows: list[list[int]], seeds: list[int], max_new_tokens: int, temperature: float,
                       top_p: float, top_k: int, stops: list[str], want_lp: bool,
                       *, logprob_temperature: float | None = None) -> list[GenOut]:
        b = len(rows)
        lens = [len(r) for r in rows]
        t = max(lens)
        padded = any(x != t for x in lens)
        require(not padded or self.padded_batching, "internal: rows of different length without padded batching",
                lens=lens)
        if max_new_tokens == 0:
            return [GenOut("", [], [] if want_lp else None, "length", lens[i]) for i in range(b)]
        pad = self._pad_id()
        ids = torch.full((b, t), pad, dtype=torch.long)
        mask = torch.zeros((b, t), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, t - len(r):] = torch.tensor(r, dtype=torch.long)
            mask[i, t - len(r):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        attn = mask if padded else None
        try:
            logits, cache = self._forward(ids, None, attn, prefill=True)
        except Exception as e:
            raise RuntimeError(f"prefill failed for batch of {b} rows (len {t}): {type(e).__name__}: {e} | "
                               f"input_ids={describe(ids)}") from e
        return self._decode_from_prefill(
            logits,
            cache,
            lens,
            seeds,
            attn,
            None,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            stops,
            want_lp,
            logprob_temperature=logprob_temperature,
        )

    def _generate_unpadded_batched(
        self,
        unique_prompts: list[list[int]],
        n: int,
        row_seeds: list[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stops: list[str],
        want_lp: bool,
        *,
        logprob_temperature: float | None = None,
    ) -> list[GenOut]:
        """Unpadded `B=1` prefill per unique prompt + stacked hybrid-cache batched `T=1` decode.

        Zero padding tokens ever enter Gated DeltaNet / GDN-2 layers during either prefill or decode.
        Gracefully falls back to serial per-prompt generation if the cache or model cannot be stacked.
        """
        prompt_lens = [len(p) for p in unique_prompts]
        row_lens = [L for L in prompt_lens for _ in range(n)]
        if max_new_tokens == 0:
            return [GenOut("", [], [] if want_lp else None, "length", L) for L in row_lens]

        max_len = max(prompt_lens)
        has_left_pad = any(seq_len != max_len for seq_len in prompt_lens)
        can_handle_left_pad = (self._toy_tm is not None) or (self._accepts_mask and self._accepts_position_ids)
        mounted_engram = _has_mounted_engram(self.model)
        sparse_lsa_left_pad_conflict = has_left_pad and _has_active_sparse_lsa(self.model)
        if mounted_engram or (has_left_pad and (not can_handle_left_pad or sparse_lsa_left_pad_conflict)):
            outs_fb: list[GenOut] = []
            for p_idx, p_ids in enumerate(unique_prompts):
                s_slice = row_seeds[p_idx * n : (p_idx + 1) * n]
                if sparse_lsa_left_pad_conflict and n > 1 and not mounted_engram:
                    # Single unique prompt repeated n times has zero left-padding: stays batched!
                    outs_fb.extend(
                        self._generate_unpadded_batched(
                            [p_ids], n, s_slice, max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
                else:
                    outs_fb.extend(
                        self._generate_rows(
                            [p_ids] * n, s_slice, max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
            return outs_fb

        # 1. Unpadded B=1 prefill per unique prompt (check stackability right after prompt 0)
        prefill_logits: list[torch.Tensor] = []
        prefill_caches: list[Any] = []
        for p_idx, p_ids in enumerate(unique_prompts):
            ids_1 = torch.tensor([p_ids], dtype=torch.long, device=self.device)
            try:
                lg_p, cache_p = self._forward(ids_1, None, None, prefill=True)
            except Exception as e:
                raise RuntimeError(
                    f"unpadded prefill failed for prompt {p_idx} (len {len(p_ids)}): {type(e).__name__}: {e} | "
                    f"input_ids={describe(ids_1)}"
                ) from e
            if p_idx == 0 and not _is_stackable_cache(cache_p):
                log.debug(
                    "unpadded_batched_decode: cache type %s is not stackable; falling back to serial",
                    type(cache_p).__name__,
                )
                outs_fb = []
                if n == 1:
                    outs_fb.extend(
                        self._decode_from_prefill(
                            lg_p, cache_p, [len(p_ids)], [row_seeds[0]], None, None,
                            max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
                else:
                    outs_fb.extend(
                        self._generate_rows(
                            [p_ids] * n, row_seeds[:n], max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
                for rem_idx in range(1, len(unique_prompts)):
                    s_slice = row_seeds[rem_idx * n : (rem_idx + 1) * n]
                    outs_fb.extend(
                        self._generate_rows(
                            [unique_prompts[rem_idx]] * n, s_slice, max_new_tokens, temperature, top_p, top_k,
                            stops, want_lp, logprob_temperature=logprob_temperature,
                        )
                    )
                return outs_fb
            prefill_logits.append(lg_p)
            prefill_caches.append(cache_p)

        # 2. Stack hybrid caches (left-pad ONLY full-attention KV; stack/repeat linear states verbatim)
        repeats = [n] * len(unique_prompts)
        stacked_cache = _stack_hybrid_caches(prefill_caches, repeats, prompt_lens)
        if stacked_cache is None:
            log.debug(
                "unpadded_batched_decode: stacking %d caches of type %s failed; falling back to serial",
                len(prefill_caches),
                type(prefill_caches[0]).__name__,
            )
            outs_fb = []
            for p_idx, p_ids in enumerate(unique_prompts):
                s_slice = row_seeds[p_idx * n : (p_idx + 1) * n]
                if n == 1:
                    outs_fb.extend(
                        self._decode_from_prefill(
                            prefill_logits[p_idx], prefill_caches[p_idx], [len(p_ids)], s_slice, None, None,
                            max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
                else:
                    outs_fb.extend(
                        self._generate_rows(
                            [p_ids] * n, s_slice, max_new_tokens, temperature, top_p, top_k, stops, want_lp,
                            logprob_temperature=logprob_temperature,
                        )
                    )
            return outs_fb

        logits = torch.cat(
            [lg if n == 1 else lg.expand(n, -1) for lg in prefill_logits],
            dim=0,
        ).contiguous()
        del prefill_logits, prefill_caches

        total_b = len(row_lens)
        attn: torch.Tensor | None = None
        row_pos: torch.Tensor | None = None
        if has_left_pad:
            attn = torch.zeros((total_b, max_len), dtype=torch.long, device=self.device)
            for i, seq_l in enumerate(row_lens):
                attn[i, max_len - seq_l :] = 1
            row_pos = torch.tensor(row_lens, dtype=torch.long, device=self.device)

        # 3. Unpadded T=1 batched decode
        return self._decode_from_prefill(
            logits,
            stacked_cache,
            row_lens,
            row_seeds,
            attn,
            row_pos,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            stops,
            want_lp,
            logprob_temperature=logprob_temperature,
            use_toy_bridge=bool(has_left_pad and self._toy_tm is not None),
        )
