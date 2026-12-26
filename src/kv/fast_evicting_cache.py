"""FastEvictingCache: pure-device slicing replacement for EvictingCache.

Drop-in subclass of :class:`src.kv.cache.EvictingLayer` and
:class:`src.kv.cache.EvictingCache` preserving bit-identical ``torch.equal``
semantics, guard checks, and :class:`EvictionLedger` accounting while
eliminating per-step Python ``set()`` + host-to-device ``torch.tensor(idx)``
allocations across all transformer layers:

1. **Guarded 2-slice sink fast path** (``evict_sink_fast`` / ``evict_sink``):
   When a keep plan is strictly ``[0..k_sink-1] + [seq_len-tail_len..seq_len-1]``
   with zero middle/protected indices, slices ``self.keys`` / ``self.values``
   directly on-device using ``torch.cat`` (with explicit ``k == 0``, ``t == 0``
   to avoid the Python ``-0 == 0`` slice trap, and zero-copy no-op when
   ``k + t == seq_len``).
2. **Thread-safe bounded LRU device index tensor cache** (``maxsize=64``):
   For general ``KeepPlan`` (protected tokens, ``scissor_plan``) and
   ``GroupKeepPlan`` (including ``per_layer=True``), computes and caches the
   ``torch.long`` index tensor once per unique ``(kind, device, indices)`` key
   instead of re-allocating on every layer.
3. **Batch expansion** (``batch_repeat_interleave(repeats)``):
   Forward-guarded batch replication for prefix-KV-shared batched decoding,
   plus ``fast_evict_hybrid_full_attention_cache`` for hybrid Gated-DeltaNet +
   Full-Attention caches (e.g. ``Qwen3.5-4B``).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

from .cache import (
    CacheState,
    EvictingCache,
    EvictingLayer,
    EvictionLedger,
    make_policy_fn,
)
from .policies import sink as sink_policy
from .policies.group_plan import GroupKeepPlan, build_group_plan
from .policies.sink import DEFAULT_K_SINK, KeepPlan

__all__ = [
    "FastEvictingLayer",
    "FastEvictingCache",
    "EvictionLedger",
    "CacheState",
    "GroupKeepPlan",
    "make_policy_fn",
    "clear_index_tensor_cache",
    "index_tensor_cache_stats",
    "fast_evict_hybrid_full_attention_cache",
]

_TWO_SLICE_ALLOWED_REASONS = (
    "no_eviction_needed",
    "budget_filled",
    "budget_filled+edge_clamped",
    "fixed_window",
    "fixed_window+edge_clamped",
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class _IndexTensorLRU:
    """Thread-safe bounded LRU cache mapping ``(kind, dev_type, dev_idx, key)`` -> ``torch.Tensor``."""

    def __init__(self, maxsize: int = 64) -> None:
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.RLock()
        self._od: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get_or_create(self, key: tuple, builder: Callable[[], torch.Tensor]) -> torch.Tensor:
        with self._lock:
            hit = self._od.get(key)
            if hit is not None:
                self._od.move_to_end(key)
                self._hits += 1
                return hit
            val = builder()
            self._misses += 1
            self._od[key] = val
            self._od.move_to_end(key)
            while len(self._od) > self.maxsize:
                self._od.popitem(last=False)
            return val

    def clear(self) -> None:
        with self._lock:
            self._od.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": len(self._od),
                "maxsize": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
            }


_INDEX_TENSOR_LRU = _IndexTensorLRU(maxsize=64)


def clear_index_tensor_cache() -> None:
    """Clear the module-level device index tensor LRU cache."""
    _INDEX_TENSOR_LRU.clear()


def index_tensor_cache_stats() -> Dict[str, int]:
    """Return current size, maxsize, hits, and misses of the index tensor LRU cache."""
    return _INDEX_TENSOR_LRU.stats()


def _match_two_slice_sink(plan: Any, before: int) -> Optional[Tuple[int, int]]:
    """Return ``(k_eff, tail_len)`` iff ``plan`` is strictly a contiguous 2-slice sink KeepPlan."""
    if isinstance(plan, GroupKeepPlan):
        return None
    if getattr(plan, "protected_kept", 0) != 0:
        return None
    reason = getattr(plan, "reason", "")
    if reason not in _TWO_SLICE_ALLOWED_REASONS:
        return None
    indices = getattr(plan, "indices", None)
    if not isinstance(indices, tuple):
        return None
    kept = int(getattr(plan, "kept", -1))
    if kept != len(indices) or not (0 < kept <= before):
        return None
    if reason == "no_eviction_needed":
        if kept == before and indices == tuple(range(before)):
            return (before, 0)
        return None
    k_raw = int(getattr(plan, "k_sink", -1))
    if k_raw < 0:
        return None
    k_eff = min(k_raw, before)
    tail_len = int(getattr(plan, "tail_kept", -1))
    if tail_len < 0 or k_eff + tail_len != kept:
        return None
    if k_eff > 0 and indices[:k_eff] != tuple(range(k_eff)):
        return None
    if tail_len > 0 and indices[k_eff:] != tuple(range(before - tail_len, before)):
        return None
    return (k_eff, tail_len)


class FastEvictingLayer(EvictingLayer):
    """``EvictingLayer`` with pure-device 2-slice sink eviction and prebuilt-tensor paths."""

    def evict_sink_fast(self, k_sink: int, tail_len: int) -> int:
        """Keep ``[0..k_sink-1] + [seq_len-tail_len..seq_len-1]`` without H2D index allocation."""
        if not self.is_initialized or self.keys is None or self.values is None:
            raise ValueError("evict() on an empty layer")
        k = int(k_sink)
        t = int(tail_len)
        if k < 0 or t < 0:
            raise ValueError(f"k_sink and tail_len must be >= 0 (got {k}, {t})")
        if k + t == 0:
            raise ValueError("evict() would empty the cache")
        seq_len = int(self.keys.shape[-2])
        if k + t > seq_len:
            raise ValueError(f"keep count {k + t} exceeds seq_len={seq_len}")

        if k + t == seq_len:
            self.evictions += 1
            return 0

        if k == 0:
            self.keys = self.keys[..., -t:, :].contiguous()
            self.values = self.values[..., -t:, :].contiguous()
        elif t == 0:
            # Explicit branch avoids Python/PyTorch `-0 == 0` full-slice trap.
            self.keys = self.keys[..., :k, :].contiguous()
            self.values = self.values[..., :k, :].contiguous()
        else:
            self.keys = torch.cat((self.keys[..., :k, :], self.keys[..., -t:, :]), dim=-2).contiguous()
            self.values = torch.cat((self.values[..., :k, :], self.values[..., -t:, :]), dim=-2).contiguous()

        dropped = seq_len - (k + t)
        self.evictions += 1
        self.dropped_tokens += dropped
        return dropped

    def evict_with_tensor(self, index: torch.Tensor) -> int:
        """Evict using a prebuilt 1-D ``torch.long`` index tensor already on ``self.keys.device``."""
        if not self.is_initialized or self.keys is None or self.values is None:
            raise ValueError("evict() on an empty layer")
        if index.ndim != 1 or index.numel() == 0:
            raise ValueError("evict() would empty the cache")
        seq_len = int(self.keys.shape[-2])
        self.keys = self.keys.index_select(-2, index)
        self.values = self.values.index_select(-2, index)
        dropped = seq_len - int(index.numel())
        self.evictions += 1
        self.dropped_tokens += dropped
        return dropped

    def evict_per_group_with_tensor(self, group_index: torch.Tensor) -> int:
        """Evict per KV group using a prebuilt 2-D ``[H_kv, keep]`` ``torch.long`` tensor."""
        if not self.is_initialized or self.keys is None or self.values is None:
            raise ValueError("evict_per_group() on an empty layer")
        bsz, heads, seq_len, head_dim = self.keys.shape
        if group_index.ndim != 2 or int(group_index.shape[0]) != heads or int(group_index.shape[1]) < 1:
            raise ValueError(
                f"group_index must have shape [{heads}, >=1], got {tuple(group_index.shape)}"
            )
        keep = int(group_index.shape[1])
        expanded = group_index.view(1, heads, keep, 1).expand(bsz, heads, keep, head_dim)
        self.keys = torch.gather(self.keys, 2, expanded)
        self.values = torch.gather(self.values, 2, expanded)
        dropped = seq_len - keep
        self.evictions += 1
        self.dropped_tokens += dropped
        return dropped


class FastEvictingCache(EvictingCache):
    """Drop-in ``EvictingCache`` subclass with pure-device 2-slice sink & LRU index caching."""

    def __init__(self, config=None, offloading: bool = False) -> None:
        super().__init__(config=config, offloading=offloading)
        self.layer_class_to_replicate = FastEvictingLayer

    def batch_repeat_interleave(self, repeats: int) -> "FastEvictingCache":
        """Repeat cached KV states along ``dim=0`` for prefix-shared batched decode."""
        if self._forward_depth > 0:
            raise RuntimeError("batch_repeat_interleave() inside a forward pass is unsupported")
        if not (isinstance(repeats, int) and not isinstance(repeats, bool)) or repeats < 1:
            raise ValueError(f"repeats must be int >= 1 (got {repeats!r})")
        if repeats == 1:
            return self
        super().batch_repeat_interleave(repeats)
        return self

    def evict(self, plan_fn) -> EvictionLedger:
        """Two-phase atomic eviction using 2-slice sink or shared LRU index tensors."""
        if self._forward_depth > 0:
            raise RuntimeError(
                "evict() called inside a forward pass: the returned K/V would "
                "not match the already built causal mask (P5_SPEC 4.1)"
            )
        if not self.eviction_allowed():
            raise RuntimeError(
                "evict() in the decode phase with decode_evict=False (A8-3): "
                "the freeze arm must not evict after prefill"
            )
        self._check_uniform_full_attention()
        before = self.get_seq_length()
        per_layer = bool(getattr(plan_fn, "per_layer", False))

        # Phase 1: Evaluate and validate EVERY layer plan before mutating any layer.
        actions = []
        first_plan = None
        first_keep: Optional[int] = None
        for index, layer in enumerate(self.layers):
            plan = plan_fn(before, index) if per_layer else plan_fn(before)
            if plan.budget is not None and plan.kept > before:
                raise ValueError(f"plan keeps {plan.kept} > cache length {before}")
            if first_plan is None:
                first_plan = plan
            elif plan.kept != first_plan.kept:
                raise ValueError(
                    "per-layer plans must keep the same number of tokens "
                    f"(layer 0: {first_plan.kept}, layer {index}: {plan.kept}); "
                    "the causal mask is shared across layers"
                )

            sink_pair = _match_two_slice_sink(plan, before)
            if sink_pair is not None:
                keep = sink_pair[0] + sink_pair[1]
                if first_keep is None:
                    first_keep = keep
                elif keep != first_keep:
                    raise ValueError(
                        "per-layer plans must keep the same number of unique tokens "
                        f"(layer 0: {first_keep}, layer {index}: {keep}); "
                        "the causal mask is shared across layers"
                    )
                actions.append(("sink", sink_pair[0], sink_pair[1], plan))
                continue

            if isinstance(plan, GroupKeepPlan):
                n_groups = int(layer.keys.shape[1])
                raw_groups = plan.indices_by_group
                groups = tuple(tuple(sorted({int(i) for i in g})) for g in raw_groups)
                if len(groups) != n_groups:
                    raise ValueError(
                        f"evict_per_group() got {len(groups)} groups, layer has {n_groups} KV groups"
                    )
                counts = {len(g) for g in groups}
                if len(counts) != 1:
                    raise ValueError(
                        "evict_per_group() requires an equal kept count per KV group "
                        f"(got {sorted(counts)}): a dense K/V tensor and the shared "
                        "causal mask cannot represent a ragged cache"
                    )
                keep = counts.pop()
                if keep < 1:
                    raise ValueError("evict_per_group() would empty the cache")
                for g in groups:
                    if g[0] < 0 or g[-1] >= before:
                        raise ValueError(f"keep index out of range for len={before}: {g[0]}..{g[-1]}")
                if first_keep is None:
                    first_keep = keep
                elif keep != first_keep:
                    raise ValueError(
                        "per-layer plans must keep the same number of unique tokens "
                        f"(layer 0: {first_keep}, layer {index}: {keep}); "
                        "the causal mask is shared across layers"
                    )
                actions.append(("group", groups, None, plan))
            else:
                idx = tuple(sorted({int(i) for i in plan.indices}))
                if not idx:
                    raise ValueError("evict() would empty the cache")
                if idx[0] < 0 or idx[-1] >= before:
                    raise ValueError(f"keep index out of range for len={before}: {idx[0]}..{idx[-1]}")
                keep = len(idx)
                if first_keep is None:
                    first_keep = keep
                elif keep != first_keep:
                    raise ValueError(
                        "per-layer plans must keep the same number of unique tokens "
                        f"(layer 0: {first_keep}, layer {index}: {keep}); "
                        "the causal mask is shared across layers"
                    )
                actions.append(("uniform", idx, None, plan))

        # Phase 2: Execute validated actions across all layers, sharing tensor lookup per call.
        local_tensors: Dict[tuple, torch.Tensor] = {}
        for layer, (kind, a1, a2, plan) in zip(self.layers, actions):
            if kind == "sink":
                if isinstance(layer, FastEvictingLayer):
                    layer.evict_sink_fast(a1, a2)
                else:
                    layer.evict(plan.indices)
            elif kind == "group":
                if isinstance(layer, FastEvictingLayer):
                    dev = layer.keys.device
                    ckey = ("g", dev.type, dev.index, a1)
                    grp_t = local_tensors.get(ckey)
                    if grp_t is None:
                        grp_t = _INDEX_TENSOR_LRU.get_or_create(
                            ckey,
                            lambda d=dev, g=a1: torch.tensor(g, dtype=torch.long, device=d),
                        )
                        local_tensors[ckey] = grp_t
                    layer.evict_per_group_with_tensor(grp_t)
                else:
                    layer.evict_per_group(a1)
            else:
                if isinstance(layer, FastEvictingLayer):
                    dev = layer.keys.device
                    ckey = ("u", dev.type, dev.index, a1)
                    idx_t = local_tensors.get(ckey)
                    if idx_t is None:
                        idx_t = _INDEX_TENSOR_LRU.get_or_create(
                            ckey,
                            lambda d=dev, t=a1: torch.tensor(t, dtype=torch.long, device=d),
                        )
                        local_tensors[ckey] = idx_t
                    layer.evict_with_tensor(idx_t)
                else:
                    layer.evict(a1)

        plan = first_plan
        assert plan is not None
        after = self.get_seq_length()
        event = EvictionLedger(
            call_index=len(self.ledger) + 1,
            seq_len_before=before,
            seq_len_after=after,
            kept=plan.kept,
            dropped=plan.dropped,
            budget=plan.budget,
            window=plan.window,
            tail_kept=plan.tail_kept,
            protected_kept=plan.protected_kept,
            edge=plan.edge,
            reason=plan.reason,
            layers=len(self.layers),
            ts=_now_iso(),
            groups=(len(plan.indices_by_group) if isinstance(plan, GroupKeepPlan) else 1),
        )
        self.ledger.append(event)
        return event

    def evict_sink(self, budget: int, k_sink: int = DEFAULT_K_SINK) -> EvictionLedger:
        """O(1) pure-integer sink eviction avoiding ``range()`` list construction."""
        if self._forward_depth > 0:
            raise RuntimeError(
                "evict() called inside a forward pass: the returned K/V would "
                "not match the already built causal mask (P5_SPEC 4.1)"
            )
        if not self.eviction_allowed():
            raise RuntimeError(
                "evict() in the decode phase with decode_evict=False (A8-3): "
                "the freeze arm must not evict after prefill"
            )
        if not (isinstance(budget, int) and not isinstance(budget, bool)) or budget < 1:
            raise ValueError(f"budget must be int >= 1 (got {budget!r})")
        if not (isinstance(k_sink, int) and not isinstance(k_sink, bool)) or k_sink < 0:
            raise ValueError(f"k_sink must be int >= 0 (got {k_sink!r})")
        self._check_uniform_full_attention()

        before = self.get_seq_length()
        if before <= budget:
            k_eff = before
            tail_len = 0
            kept = before
            dropped = 0
            tail_kept = 0
            edge = False
            reason = "no_eviction_needed"
        else:
            k_eff = min(k_sink, before)
            capacity = max(0, budget - k_eff)
            tail_len = min(capacity, before - k_eff)
            kept = k_eff + tail_len
            if kept <= 0:
                raise ValueError("evict() would empty the cache")
            dropped = before - kept
            tail_kept = tail_len
            edge = (capacity == 0)
            reason = "budget_filled+edge_clamped" if edge else "budget_filled"

        for layer in self.layers:
            if isinstance(layer, FastEvictingLayer):
                layer.evict_sink_fast(k_eff, tail_len)
            else:
                plan = sink_policy.select_keep_indices(before, budget, k_sink=k_sink, window=None)
                layer.evict(plan.indices)

        after = self.get_seq_length()
        event = EvictionLedger(
            call_index=len(self.ledger) + 1,
            seq_len_before=before,
            seq_len_after=after,
            kept=kept,
            dropped=dropped,
            budget=budget,
            window=None,
            tail_kept=tail_kept,
            protected_kept=0,
            edge=edge,
            reason=reason,
            layers=len(self.layers),
            ts=_now_iso(),
            groups=1,
        )
        self.ledger.append(event)
        return event


def fast_evict_hybrid_full_attention_cache(
    cache,
    full_attn_layers: Sequence[int],
    budget_B: int,
    *,
    k_sink: int = DEFAULT_K_SINK,
) -> Optional[dict]:
    """2-slice pure-device sink eviction on hybrid ``DynamicCache`` ``full_attention`` layers only."""
    full_idx = [int(i) for i in full_attn_layers]
    if not full_idx:
        raise ValueError("full_attn_layers must be non-empty")
    budget_i = int(budget_B)
    k_sink_i = int(k_sink)
    if budget_i < 1:
        raise ValueError(f"budget_B must be >= 1 (got {budget_B!r})")
    if k_sink_i < 0:
        raise ValueError(f"k_sink must be >= 0 (got {k_sink!r})")

    lengths = set()
    for li in full_idx:
        ly = cache.layers[li]
        k = getattr(ly, "keys", None)
        v = getattr(ly, "values", None)
        if k is None or v is None or k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"full_attention layer {li} has uninitialized or non-4D keys/values")
        if int(k.shape[-2]) != int(v.shape[-2]):
            raise ValueError(
                f"full_attention layer {li} key/value length mismatch: {int(k.shape[-2])} != {int(v.shape[-2])}"
            )
        lengths.add(int(k.shape[-2]))
    if len(lengths) != 1:
        raise ValueError(f"non-uniform full_attention KV lengths across {full_idx}: {sorted(lengths)}")

    seq_len = lengths.pop()
    if seq_len <= budget_i:
        return None

    k_eff = min(k_sink_i, seq_len)
    capacity = max(0, budget_i - k_eff)
    tail_len = min(capacity, seq_len - k_eff)
    kept = k_eff + tail_len
    if kept <= 0:
        raise ValueError("evict() would empty the cache")
    dropped = seq_len - kept

    if kept < seq_len:
        for li in full_idx:
            ly = cache.layers[li]
            if k_eff == 0:
                ly.keys = ly.keys[..., -tail_len:, :].contiguous()
                ly.values = ly.values[..., -tail_len:, :].contiguous()
            elif tail_len == 0:
                ly.keys = ly.keys[..., :k_eff, :].contiguous()
                ly.values = ly.values[..., :k_eff, :].contiguous()
            else:
                ly.keys = torch.cat((ly.keys[..., :k_eff, :], ly.keys[..., -tail_len:, :]), dim=-2).contiguous()
                ly.values = torch.cat((ly.values[..., :k_eff, :], ly.values[..., -tail_len:, :]), dim=-2).contiguous()

    new_len = int(cache.layers[full_idx[0]].keys.shape[-2])
    return {
        "seq_len_before": int(seq_len),
        "seq_len_after": int(new_len),
        "dropped": int(dropped),
    }


def _ledger_fields_equal(a: EvictionLedger, b: EvictionLedger) -> bool:
    da = a.to_dict()
    db = b.to_dict()
    da.pop("ts", None)
    db.pop("ts", None)
    return da == db


def _assert_caches_bit_equal(fast: EvictingCache, ref: EvictingCache, label: str) -> None:
    assert len(fast.layers) == len(ref.layers), f"{label}: layer count mismatch"
    for i, (lf, lr) in enumerate(zip(fast.layers, ref.layers)):
        assert torch.equal(lf.keys, lr.keys), f"{label}: keys mismatch at layer {i}"
        assert torch.equal(lf.values, lr.values), f"{label}: values mismatch at layer {i}"
        assert lf.evictions == lr.evictions, f"{label}: evictions mismatch at layer {i}"
        assert lf.dropped_tokens == lr.dropped_tokens, f"{label}: dropped_tokens mismatch at layer {i}"
    assert len(fast.ledger) == len(ref.ledger), f"{label}: ledger length mismatch"
    for j, (ea, eb) in enumerate(zip(fast.ledger, ref.ledger)):
        assert _ledger_fields_equal(ea, eb), f"{label}: ledger[{j}] mismatch: {ea} != {eb}"


def _populate_two_caches(
    *, n_layers: int, bsz: int, heads: int, seq_len: int, head_dim: int, dtype: torch.dtype, seed: int
) -> Tuple[FastEvictingCache, EvictingCache]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fast = FastEvictingCache()
    ref = EvictingCache()
    for li in range(n_layers):
        k = torch.randn((bsz, heads, seq_len, head_dim), generator=gen, dtype=dtype)
        v = torch.randn((bsz, heads, seq_len, head_dim), generator=gen, dtype=dtype)
        fast.update(k.clone(), v.clone(), li)
        ref.update(k.clone(), v.clone(), li)
    return fast, ref


def run_selftest() -> dict:
    """Execute all 9 CPU parity & edge-case verification groups."""
    assert not torch.cuda.is_available(), "Selftest must run on CPU (CUDA_VISIBLE_DEVICES=-1)"
    clear_index_tensor_cache()

    # 1. Subclass & attribute parity
    assert issubclass(FastEvictingCache, EvictingCache)
    assert issubclass(FastEvictingLayer, EvictingLayer)
    fl0 = FastEvictingLayer()
    rl0 = EvictingLayer()
    assert hasattr(fl0, "cumulative_length") == hasattr(rl0, "cumulative_length")

    # 2. Bit-exact torch.equal sink parity across shapes & dtypes
    sink_cases = [
        ("no_evict_exact", 16, 16, 4, None),
        ("no_evict_slack", 16, 64, 4, None),
        ("std_2slice", 64, 16, 4, None),
        ("k_sink_zero", 64, 16, 0, None),
        ("tail_zero_lt", 64, 4, 8, None),
        ("tail_zero_eq", 64, 8, 8, None),
        ("fixed_window", 64, 32, 4, 6),
        ("fixed_window_clamped", 64, 16, 4, 64),
    ]
    sink_checked = 0
    for bsz in (1, 4):
        for dtype in (torch.float32, torch.bfloat16):
            for cname, slen, budget, ks, win in sink_cases:
                fast, ref = _populate_two_caches(
                    n_layers=3, bsz=bsz, heads=4, seq_len=slen, head_dim=8, dtype=dtype, seed=100 + sink_checked
                )
                fn = make_policy_fn("sink", budget=budget, k_sink=ks, window=win)
                with fast.forward_guard():
                    pass
                fast.evict(fn)
                ref.evict(fn)
                _assert_caches_bit_equal(fast, ref, f"{cname}_b{bsz}_{dtype}")

                if win is None:
                    fast2, ref2 = _populate_two_caches(
                        n_layers=3, bsz=bsz, heads=4, seq_len=slen, head_dim=8, dtype=dtype, seed=200 + sink_checked
                    )
                    fast2.evict_sink(budget, k_sink=ks)
                    ref2.evict(fn)
                    _assert_caches_bit_equal(fast2, ref2, f"evict_sink_{cname}_b{bsz}_{dtype}")
                sink_checked += 1

    # Empty eviction refusal (k_sink=0, window=0)
    fast_empty, ref_empty = _populate_two_caches(
        n_layers=2, bsz=1, heads=4, seq_len=32, head_dim=8, dtype=torch.float32, seed=301
    )
    fn_zero = make_policy_fn("sink", budget=8, k_sink=0, window=0)
    for c_obj in (fast_empty, ref_empty):
        raised = False
        try:
            c_obj.evict(fn_zero)
        except ValueError:
            raised = True
        assert raised, "k_sink=0, window=0 must raise ValueError"

    # 3. Multi-step chunked prefill + decode simulation (B=1 & B=4)
    for bsz in (1, 4):
        gen = torch.Generator(device="cpu").manual_seed(400 + bsz)
        fast = FastEvictingCache()
        ref = EvictingCache()
        fn = make_policy_fn("sink", budget=16, k_sink=3)
        for _chunk in range(4):
            for li in range(3):
                k = torch.randn((bsz, 4, 17, 8), generator=gen, dtype=torch.float32)
                v = torch.randn((bsz, 4, 17, 8), generator=gen, dtype=torch.float32)
                fast.update(k.clone(), v.clone(), li)
                ref.update(k.clone(), v.clone(), li)
            fast.evict_sink(16, k_sink=3)
            ref.evict(fn)
            _assert_caches_bit_equal(fast, ref, f"prefill_b{bsz}")
        for _step in range(12):
            for li in range(3):
                k = torch.randn((bsz, 4, 1, 8), generator=gen, dtype=torch.float32)
                v = torch.randn((bsz, 4, 1, 8), generator=gen, dtype=torch.float32)
                fast.update(k.clone(), v.clone(), li)
                ref.update(k.clone(), v.clone(), li)
            fast.evict_sink(16, k_sink=3)
            ref.evict(fn)
            _assert_caches_bit_equal(fast, ref, f"decode_b{bsz}")

    # 4. General KeepPlan & non-sink exclusion (protected & scissor-like)
    clear_index_tensor_cache()
    for bsz in (1, 4):
        fast, ref = _populate_two_caches(
            n_layers=3, bsz=bsz, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=500 + bsz
        )
        fn_prot = make_policy_fn("sink", budget=16, k_sink=3, protected=(10, 20, 30, 31))
        fast.evict(fn_prot)
        ref.evict(fn_prot)
        _assert_caches_bit_equal(fast, ref, f"protected_b{bsz}")

        # Non-contiguous middle KeepPlan with protected_kept=0 (like scissor_plan)
        scissor_indices = (0, 1, 2, 3, 12, 19, 27, 41, 56, 57, 58, 59, 60, 61, 62, 63)
        scissor_like = KeepPlan(
            indices=scissor_indices,
            kept=len(scissor_indices),
            dropped=64 - len(scissor_indices),
            budget=16,
            k_sink=4,
            window=None,
            tail_kept=8,
            protected_kept=0,
            edge=False,
            reason="budget_filled+recency",
        )
        assert _match_two_slice_sink(scissor_like, 64) is None, "Must exclude non-contiguous scissor plan"
        fast_s, ref_s = _populate_two_caches(
            n_layers=3, bsz=bsz, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=600 + bsz
        )
        fast_s.evict(lambda _sl, p=scissor_like: p)
        ref_s.evict(lambda _sl, p=scissor_like: p)
        _assert_caches_bit_equal(fast_s, ref_s, f"scissor_like_b{bsz}")
    lru_st = index_tensor_cache_stats()
    assert lru_st["hits"] >= 2 and lru_st["misses"] >= 2 and lru_st["size"] <= 64

    # 5. GroupKeepPlan (uniform & per_layer=True + atomic refusal)
    for bsz in (1, 4):
        fast_g, ref_g = _populate_two_caches(
            n_layers=3, bsz=bsz, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=700 + bsz
        )
        gplan = build_group_plan(64, 16, 2, None, {0: (10, 11), 2: (20, 21, 22)}, n_groups=4)
        fast_g.evict(lambda _sl, gp=gplan: gp)
        ref_g.evict(lambda _sl, gp=gplan: gp)
        _assert_caches_bit_equal(fast_g, ref_g, f"group_uniform_b{bsz}")

        # per_layer=True
        fast_pl, ref_pl = _populate_two_caches(
            n_layers=3, bsz=bsz, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=750 + bsz
        )

        def _per_layer_fn(sl: int, li: int) -> GroupKeepPlan:
            return build_group_plan(sl, 16, 2, None, {li % 4: (5 + li, 15 + li)}, n_groups=4)

        _per_layer_fn.per_layer = True
        fast_pl.evict(_per_layer_fn)
        ref_pl.evict(_per_layer_fn)
        _assert_caches_bit_equal(fast_pl, ref_pl, f"group_per_layer_b{bsz}")

    # Atomic refusal checks
    fast_at, _ = _populate_two_caches(
        n_layers=3, bsz=1, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=790
    )
    ragged_gp = GroupKeepPlan(
        indices_by_group=((0, 1, 2, 3), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3)),
        kept=4,
        dropped=60,
        budget=4,
        k_sink=2,
        window=None,
        tail_kept=2,
        protected_kept=0,
        edge=False,
        reason="ragged_test",
    )
    for bad_fn in (
        lambda _sl: ragged_gp,
        lambda _sl: build_group_plan(64, 16, 2, None, {0: (10,)}, n_groups=4)
        if False
        else KeepPlan((0, 1, 99), 3, 61, 3, 2, None, 1, 0, False, "bad_oob"),
    ):
        raised = False
        try:
            fast_at.evict(bad_fn)
        except ValueError:
            raised = True
        assert raised and fast_at.get_seq_length() == 64

    def _mismatched_kept_fn(sl: int, li: int) -> KeepPlan:
        return sink_policy.select_keep_indices(sl, 16 if li == 0 else 12, k_sink=2)

    _mismatched_kept_fn.per_layer = True
    raised_mm = False
    try:
        fast_at.evict(_mismatched_kept_fn)
    except ValueError:
        raised_mm = True
    assert raised_mm and fast_at.get_seq_length() == 64

    # 6. batch_repeat_interleave(bs) & [B, H, S, D] parity
    fast_br, ref_br = _populate_two_caches(
        n_layers=3, bsz=1, heads=4, seq_len=64, head_dim=8, dtype=torch.float32, seed=800
    )
    fn16 = make_policy_fn("sink", budget=16, k_sink=4)
    fast_br.evict_sink(16, k_sink=4)
    ref_br.evict(fn16)
    snap_b1 = fast_br.snapshot()
    fast_br.batch_repeat_interleave(4)
    ref_br.batch_repeat_interleave(4)
    _assert_caches_bit_equal(fast_br, ref_br, "batch_repeat_4")
    gen_br = torch.Generator(device="cpu").manual_seed(810)
    for _step in range(6):
        for li in range(3):
            k = torch.randn((4, 4, 1, 8), generator=gen_br, dtype=torch.float32)
            v = torch.randn((4, 4, 1, 8), generator=gen_br, dtype=torch.float32)
            fast_br.update(k.clone(), v.clone(), li)
            ref_br.update(k.clone(), v.clone(), li)
        fast_br.evict_sink(16, k_sink=4)
        ref_br.evict(fn16)
        _assert_caches_bit_equal(fast_br, ref_br, "batch_repeat_4_decode")

    # Forward guard & validation on batch_repeat_interleave
    with fast_br.forward_guard():
        raised_fg = False
        try:
            fast_br.batch_repeat_interleave(2)
        except RuntimeError:
            raised_fg = True
        assert raised_fg
    for bad_r in (0, -1, True):
        raised_r = False
        try:
            fast_br.batch_repeat_interleave(bad_r)
        except ValueError:
            raised_r = True
        assert raised_r

    # 7. snapshot / restore (including cross-batch B=1 -> B=4 -> restore B=1), forward_guard, set_phase
    fast_br.restore(snap_b1)
    assert fast_br.layers[0].keys.shape == (1, 4, 16, 8)
    assert fast_br.eviction_count() == snap_b1.ledger_len
    assert fast_br.dropped_total() == 48

    fast_sr, ref_sr = _populate_two_caches(
        n_layers=2, bsz=4, heads=4, seq_len=32, head_dim=8, dtype=torch.float32, seed=850
    )
    snap4 = fast_sr.snapshot()
    fast_sr.evict_sink(12, k_sink=3)
    fast_sr.restore(snap4)
    _assert_caches_bit_equal(fast_sr, ref_sr, "snapshot_restore_b4")

    with fast_sr.forward_guard():
        for call in (
            lambda: fast_sr.evict_sink(12),
            lambda: fast_sr.snapshot(),
            lambda: fast_sr.restore(snap4),
            lambda: fast_sr.set_phase("decode"),
        ):
            r_err = False
            try:
                call()
            except RuntimeError:
                r_err = True
            assert r_err
    fast_sr.decode_evict = False
    fast_sr.set_phase("decode")
    r_dec = False
    try:
        fast_sr.evict_sink(12)
    except RuntimeError:
        r_dec = True
    assert r_dec
    r_ph = False
    try:
        fast_sr.set_phase("prefill")
    except ValueError:
        r_ph = True
    assert r_ph

    # 8. Hybrid Qwen3.5 DynamicCache fast_evict_hybrid_full_attention_cache parity
    from transformers import DynamicCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from pilot_stage3_qwen35_4b import evict_hybrid_full_attention_cache as ref_hybrid_evict

    qcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )
    full_layers = [1, 3]
    for slen, budget, ks in ((64, 16, 4), (64, 16, 0), (64, 4, 8), (16, 16, 4)):
        gen_h = torch.Generator(device="cpu").manual_seed(900 + slen + budget + ks)
        hc_fast = DynamicCache(config=qcfg)
        hc_ref = DynamicCache(config=qcfg)
        for li in full_layers:
            kf = torch.randn((1, 2, slen, 8), generator=gen_h, dtype=torch.float32)
            vf = torch.randn((1, 2, slen, 8), generator=gen_h, dtype=torch.float32)
            hc_fast.update(kf.clone(), vf.clone(), li)
            hc_ref.update(kf.clone(), vf.clone(), li)
        conv_init = {}
        rec_init = {}
        for li in (0, 2):
            hc_fast.layers[li].conv_states = torch.randn((1, 32, 4), generator=gen_h)
            hc_fast.layers[li].recurrent_states = torch.randn((1, 2, 8, 8), generator=gen_h)
            hc_ref.layers[li].conv_states = hc_fast.layers[li].conv_states.clone()
            hc_ref.layers[li].recurrent_states = hc_fast.layers[li].recurrent_states.clone()
            conv_init[li] = hc_fast.layers[li].conv_states.clone()
            rec_init[li] = hc_fast.layers[li].recurrent_states.clone()
        r_fast = fast_evict_hybrid_full_attention_cache(hc_fast, full_layers, budget, k_sink=ks)
        r_ref = ref_hybrid_evict(hc_ref, full_layers, budget, k_sink=ks)
        assert r_fast == r_ref, f"Hybrid return mismatch: {r_fast} != {r_ref}"
        for li in full_layers:
            assert torch.equal(hc_fast.layers[li].keys, hc_ref.layers[li].keys)
            assert torch.equal(hc_fast.layers[li].values, hc_ref.layers[li].values)
        for li in (0, 2):
            assert torch.equal(hc_fast.layers[li].conv_states, conv_init[li])
            assert torch.equal(hc_fast.layers[li].recurrent_states, rec_init[li])

    # 9. Forged per_layer KeepPlan with duplicate indices lying about kept count must fail atomically
    fast_dup, ref_dup = _populate_two_caches(
        n_layers=2, bsz=1, heads=2, seq_len=10, head_dim=8, dtype=torch.float32, seed=999
    )
    def _forged_dup_plan(seq_len: int, layer_idx: int) -> KeepPlan:
        idx = (0, 1, 2, 3) if layer_idx == 0 else (0, 1, 1, 2)
        return KeepPlan(
            indices=idx,
            kept=4,
            dropped=seq_len - 4,
            budget=4,
            k_sink=2,
            window=None,
            tail_kept=2,
            protected_kept=0,
            edge=False,
            reason="forged_dup",
        )
    _forged_dup_plan.per_layer = True  # type: ignore[attr-defined]
    raised_dup = False
    try:
        fast_dup.evict(_forged_dup_plan)
    except ValueError:
        raised_dup = True
    assert raised_dup, "Forged per_layer KeepPlan with duplicate indices must fail atomically"
    _assert_caches_bit_equal(fast_dup, ref_dup, "forged_dup_atomic_no_mutation")

    return {
        "selftest": "OK",
        "cuda_available": bool(torch.cuda.is_available()),
        "sink_cases_checked": sink_checked,
        "lru_stats": lru_st,
        "groups_passed": 10,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FastEvictingCache CPU parity & edge-case selftest")
    ap.add_argument("--selftest", action="store_true", help="Run CPU bit-exact parity & edge-case selftests")
    ns = ap.parse_args(argv)
    if ns.selftest:
        res = run_selftest()
        print(json.dumps(res, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
