"""EvictingCache: real KV-cache eviction between two forward passes (P5/Track B).

Self-written from zero. The layout of the cache below was verified by
introspection against the *installed* transformers 5.10.2 (not taken from
upstream source files), see ``docs/P5_SPEC.md`` sections 4.1/4.2:

* ``DynamicLayer.keys/values`` have shape ``[B, H_kv, S, D]``;
  ``get_seq_length() == keys.shape[-2]``.
* ``Cache.get_mask_sizes(q, layer_idx)`` returns ``(kv_length, kv_offset)``
  with ``kv_length = layer.get_seq_length() + q``. The causal mask is built
  from that pair, so **evicting between two forwards keeps the mask
  consistent automatically** (the query is always appended physically last).
* ``Cache.get_seq_length()`` is what the modeling code uses to derive
  ``position_ids`` when the caller passes none -> eviction would silently
  regress RoPE positions. Hence: eviction here is only ever performed between
  forwards, and callers must pass explicit ``position_ids`` built from
  ``src.kv.positions.PositionTracker``.

Verified limitations (documented, not silently tolerated):

* Only uniformly full-attention caches are supported. Hybrid/sliding-window
  caches (different length per layer) raise ``ValueError`` instead of
  producing a wrong measurement.
* A 2D padding mask (``attention_mask`` sized ``seen+q``) desynchronises after
  an eviction; prefill/decode with eviction must run with batch 1 and
  ``attention_mask=None``.
* Eviction inside a *running forward* is forbidden (the returned K/V would not
  match the mask the model already built): wrap the model call in
  ``EvictingCache.forward_guard()`` and ``evict()`` raises ``RuntimeError``
  if it is called inside that window.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import Cache, DynamicLayer

from .policies import get_policy
from .policies.group_plan import GroupKeepPlan
from .policies.sink import DEFAULT_K_SINK

__all__ = ["EvictingLayer", "EvictingCache", "EvictionLedger", "CacheState",
           "GroupKeepPlan", "make_policy_fn"]


@dataclass(frozen=True)
class EvictionLedger:
    """One eviction event, kept for logging/SSOT sidecars (P5_SPEC section 8).

    ``fields`` is deliberately explicit: P5c decides which of them become
    frozen SSOT columns.
    """

    call_index: int
    seq_len_before: int
    seq_len_after: int
    kept: int
    dropped: int
    budget: object
    window: object
    tail_kept: int
    protected_kept: int
    edge: bool
    reason: str
    layers: int
    ts: str = field(default="")
    groups: int = 1

    def to_dict(self):
        return {"call_index": self.call_index,
                "seq_len_before": self.seq_len_before,
                "seq_len_after": self.seq_len_after, "kept": self.kept,
                "dropped": self.dropped, "budget": self.budget,
                "window": self.window, "tail_kept": self.tail_kept,
                "protected_kept": self.protected_kept, "edge": self.edge,
                "reason": self.reason, "layers": self.layers, "ts": self.ts,
                "groups": self.groups}


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class EvictingLayer(DynamicLayer):
    """DynamicLayer plus a physical ``evict(keep_indices)`` operation.

    Constructed with zero arguments by ``Cache.update`` (upstream behaviour),
    so ``config`` is optional; it is accepted only to stay compatible with
    ``layers.append(cache_cls(decoder_config))``.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.evictions = 0
        self.dropped_tokens = 0

    def evict(self, keep_indices):
        """Keep only ``keep_indices`` (physical positions), return dropped count.

        Must be called between two forwards; ``EvictingCache.evict`` enforces
        that with ``forward_guard()``. ``keep_indices`` is any iterable of
        unique positions inside the current length.
        """
        if not self.is_initialized or self.keys is None:
            raise ValueError("evict() on an empty layer")
        seq_len = self.keys.shape[-2]
        idx = sorted({int(i) for i in keep_indices})
        if not idx:
            raise ValueError("evict() would empty the cache")
        if idx[0] < 0 or idx[-1] >= seq_len:
            raise ValueError(f"keep index out of range for len={seq_len}: "
                             f"{idx[0]}..{idx[-1]}")
        index = torch.tensor(idx, dtype=torch.long, device=self.keys.device)
        self.keys = self.keys.index_select(-2, index)
        self.values = self.values.index_select(-2, index)
        dropped = seq_len - len(idx)
        self.evictions += 1
        self.dropped_tokens += dropped
        return dropped

    def evict_per_group(self, keep_by_group):
        """Keep a **different** set of positions per KV group (P8 Phase 8).

        ``keep_by_group`` is either a sequence with one entry per KV group or
        a mapping ``{group_index: positions}``.  Every group must keep the
        **same number** of positions: the K/V tensor is dense
        (``[B, H_kv, S, D]``) and the model builds a single causal mask per
        forward, so a ragged cache is not representable (see
        :class:`GroupKeepPlan` for the full argument).

        The GQA semantics are preserved: a KV head and the query heads that
        read it keep *one* shared index set - the split is per KV group, never
        per query head.
        """
        if not self.is_initialized or self.keys is None:
            raise ValueError("evict_per_group() on an empty layer")
        n_groups = self.keys.shape[1]
        if isinstance(keep_by_group, dict):
            missing = [h for h in range(n_groups) if h not in keep_by_group]
            if missing:
                raise ValueError(
                    f"evict_per_group() misses KV groups {missing[:4]} "
                    f"(expected {n_groups} groups)")
            groups = [tuple(sorted({int(i) for i in keep_by_group[h]}))
                      for h in range(n_groups)]
        else:
            groups = [tuple(sorted({int(i) for i in g})) for g in keep_by_group]
        if len(groups) != n_groups:
            raise ValueError(
                f"evict_per_group() got {len(groups)} groups, layer has "
                f"{n_groups} KV groups")
        counts = {len(g) for g in groups}
        if len(counts) != 1:
            raise ValueError(
                "evict_per_group() requires an equal kept count per KV group "
                f"(got {sorted(counts)}): a dense K/V tensor and the shared "
                "causal mask cannot represent a ragged cache")
        keep = counts.pop()
        if keep < 1:
            raise ValueError("evict_per_group() would empty the cache")
        seq_len = self.keys.shape[-2]
        for g in groups:
            if g[0] < 0 or g[-1] >= seq_len:
                raise ValueError(f"keep index out of range for len={seq_len}: "
                                 f"{g[0]}..{g[-1]}")
        idx = torch.tensor(groups, dtype=torch.long, device=self.keys.device)
        bsz, heads, _, head_dim = self.keys.shape
        index = idx.view(1, heads, keep, 1).expand(bsz, heads, keep, head_dim)
        self.keys = torch.gather(self.keys, 2, index)
        self.values = torch.gather(self.values, 2, index)
        dropped = seq_len - keep
        self.evictions += 1
        self.dropped_tokens += dropped
        return dropped


@dataclass
class CacheState:
    """Opaque physical state of an :class:`EvictingCache` (see ``snapshot()``).

    ``layers[i]`` is ``None`` for a layer that was never initialised, otherwise a
    dict with detached ``keys``/``values`` copies plus the layer's counters;
    ``ledger_len`` is the number of recorded eviction events at snapshot time.
    """

    layers: list
    ledger_len: int
    n_layers: int
    nbytes: int = 0


def _restore_tensor(layer, name, saved):
    """Copy ``saved`` back into ``layer.<name>`` without growing the allocator."""
    current = getattr(layer, name, None)
    if (current is not None and current.shape == saved.shape
            and current.dtype == saved.dtype and current.device == saved.device):
        with torch.no_grad():
            current.copy_(saved)
    else:
        setattr(layer, name, saved.clone())
    return getattr(layer, name)


class EvictingCache(Cache):
    """``Cache`` whose layers are :class:`EvictingLayer` (P5_SPEC 4.1).

    Built through the supported extension point (``layer_class_to_replicate``)
    instead of instantiating a bare ``Cache()``.
    """

    def __init__(self, config=None, offloading=False):
        super().__init__(layers=None,
                         layer_class_to_replicate=EvictingLayer,
                         offloading=offloading)
        self.config = config
        self.ledger = []
        self._forward_depth = 0
        # A8-3: two-phase eviction control. During prefill the policy is applied
        # as usual; once the harness switches to "decode" the flag decides whether
        # eviction continues (control arm) or freezes (the A8-3 freeze arm, which
        # deliberately lets the cache grow past the budget).
        self.phase = "prefill"
        self.decode_evict = True

    def set_phase(self, phase):
        """Switch ``"prefill"`` -> ``"decode"`` (one-way, between forwards)."""
        if phase not in ("prefill", "decode"):
            raise ValueError(f"unknown phase: {phase!r}")
        if self._forward_depth > 0:
            raise RuntimeError("set_phase() inside a forward pass is unsupported")
        if self.phase == "decode" and phase == "prefill":
            raise ValueError("phase cannot go back to 'prefill'")
        self.phase = phase
        return self

    def eviction_allowed(self):
        """True iff the policy may run in the current phase (A8-3)."""
        return self.phase == "prefill" or bool(self.decode_evict)

    @contextmanager
    def forward_guard(self):
        """Mark the window in which a model forward is running.

        ``evict()`` inside this window raises ``RuntimeError`` — that is the
        runtime enforcement of "evict only between forwards" (P5_SPEC 4.1).
        Nesting is counted, so wrapping a forward that internally wraps
        another is safe.
        """
        self._forward_depth += 1
        try:
            yield self
        finally:
            self._forward_depth -= 1

    # -- introspection helpers -------------------------------------------
    @property
    def cache_len(self):
        """Physical cached length after the last eviction (tokens)."""
        return self.get_seq_length()

    def eviction_count(self):
        return sum(l.evictions for l in self.layers) // max(1, len(self.layers))

    def dropped_total(self):
        return max((l.dropped_tokens for l in self.layers), default=0)

    def ledger_summary(self):
        """Compact dict for the run log / SSOT sidecar."""
        return {"evictions": self.eviction_count(),
                "dropped_total": self.dropped_total(),
                "cache_len": self.cache_len,
                "layers": len(self.layers),
                "events": [e.to_dict() for e in self.ledger]}

    # -- snapshot / restore (P5b-2C2 margin probe, DEFERRED-1) ------------
    def snapshot(self):
        """Deep copy of the physical state; only legal **between** forwards.

        Why this exists (``docs/P5B_SPEC.md`` §7 + 4-axis review BLOCKER-2): the
        margin protocol scores several token sequences (gold name, every candidate
        name) and requires them all to be read from **one and the same cache
        state**. Feeding them sequentially into a single cache measured each
        sequence on a state polluted by the previous ones. The fix is to
        snapshot once and :meth:`restore` before every scoring forward.

        The snapshot holds detached clones of ``keys``/``values`` per layer; it is
        therefore *the* VRAM driver of the margin probe (``nbytes`` reports it,
        the caller decides whether the budget allows the probe).
        """
        if self._forward_depth > 0:
            raise RuntimeError("snapshot() inside a forward pass is unsupported")
        layers = []
        nbytes = 0
        for layer in self.layers:
            if not getattr(layer, "is_initialized", False) or \
                    getattr(layer, "keys", None) is None:
                layers.append(None)
                continue
            entry = {"keys": layer.keys.detach().clone(),
                     "values": layer.values.detach().clone(),
                     "evictions": int(layer.evictions),
                     "dropped_tokens": int(layer.dropped_tokens)}
            nbytes += entry["keys"].numel() * entry["keys"].element_size()
            nbytes += entry["values"].numel() * entry["values"].element_size()
            layers.append(entry)
        return CacheState(layers=layers, ledger_len=len(self.ledger),
                          n_layers=len(self.layers), nbytes=nbytes)

    def restore(self, state):
        """Restore a state produced by :meth:`snapshot` (between forwards only).

        Also truncates the eviction ledger back to the snapshot's length, so the
        bookkeeping (and :meth:`eviction_count`) describes the restored state.
        """
        if self._forward_depth > 0:
            raise RuntimeError("restore() inside a forward pass is unsupported")
        if not isinstance(state, CacheState):
            raise TypeError(f"restore() expects a CacheState (got {type(state)!r})")
        if state.n_layers != len(self.layers):
            raise ValueError(f"snapshot has {state.n_layers} layers, cache has "
                             f"{len(self.layers)}")
        for layer, saved in zip(self.layers, state.layers):
            if saved is None:
                continue
            _restore_tensor(layer, "keys", saved["keys"])
            _restore_tensor(layer, "values", saved["values"])
            layer.dtype = saved["keys"].dtype
            layer.device = saved["keys"].device
            layer.is_initialized = True
            layer.evictions = saved["evictions"]
            layer.dropped_tokens = saved["dropped_tokens"]
        del self.ledger[state.ledger_len:]
        return self

    def state_bytes(self):
        """Bytes the *current* physical state would occupy in a snapshot."""
        total = 0
        for layer in self.layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None or values is None:
                continue
            total += keys.numel() * keys.element_size()
            total += values.numel() * values.element_size()
        return total

    # -- the operation ----------------------------------------------------
    def _check_uniform_full_attention(self):
        if not self.layers:
            raise ValueError("empty cache: nothing to evict")
        bad = [i for i, l in enumerate(self.layers)
               if not isinstance(l, EvictingLayer)]
        if bad:
            raise ValueError(
                "EvictingCache.evict() requires every layer to be an "
                f"EvictingLayer; layers {bad[:4]} are not (hybrid/sliding "
                "caches are unsupported, see module docstring)")
        lens = {l.get_seq_length() for l in self.layers}
        if len(lens) != 1:
            raise ValueError(
                f"non-uniform cache lengths {sorted(lens)}: hybrid/sliding "
                "caches are unsupported (documented limitation)")

    def evict(self, plan_fn):
        """Evict every layer using ``plan_fn(seq_len) -> KeepPlan``.

        A plan may also be a :class:`GroupKeepPlan` (P8 Phase 8), in which case
        every KV group of every layer keeps its **own** position set - the
        number of surviving tokens per group stays identical, so the physical
        footprint is the same as for a uniform plan.

        If ``plan_fn`` carries the attribute ``per_layer = True``, it is called
        as ``plan_fn(seq_len, layer_index)`` and every layer gets its own plan
        (P8 Phase 8: the format-head partition is layer specific).  The number
        of kept tokens must stay equal across layers - the causal mask is
        shared - which the cache enforces below.

        Returns the :class:`EvictionLedger` for this event (also appended to
        ``self.ledger``). Call this **between** forwards only; the
        ``forward_guard()`` window enforces it.
        """
        if self._forward_depth > 0:
            raise RuntimeError(
                "evict() called inside a forward pass: the returned K/V would "
                "not match the already built causal mask (P5_SPEC 4.1)")
        if not self.eviction_allowed():
            raise RuntimeError(
                "evict() in the decode phase with decode_evict=False (A8-3): "
                "the freeze arm must not evict after prefill")
        self._check_uniform_full_attention()
        before = self.get_seq_length()
        per_layer = bool(getattr(plan_fn, "per_layer", False))
        # Two phases: compute and validate **every** layer plan first, then
        # apply them.  Applying layer by layer leaves the cache half-evicted if
        # a later plan is rejected (audit 2026-10-30, A3-09): layers 0..k-1
        # would be truncated and layer k not, so the shared causal mask no
        # longer matches the cache.
        plans = []
        first_plan = None
        for index in range(len(self.layers)):
            plan = plan_fn(before, index) if per_layer else plan_fn(before)
            if plan.budget is not None and plan.kept > before:
                raise ValueError(
                    f"plan keeps {plan.kept} > cache length {before}")
            if first_plan is None:
                first_plan = plan
            elif plan.kept != first_plan.kept:
                raise ValueError(
                    "per-layer plans must keep the same number of tokens "
                    f"(layer 0: {first_plan.kept}, layer {index}: {plan.kept}); "
                    "the causal mask is shared across layers")
            plans.append(plan)
        for layer, plan in zip(self.layers, plans):
            if isinstance(plan, GroupKeepPlan):
                layer.evict_per_group(plan.indices_by_group)
            else:
                layer.evict(plan.indices)
        plan = first_plan
        after = self.get_seq_length()
        event = EvictionLedger(
            call_index=len(self.ledger) + 1, seq_len_before=before,
            seq_len_after=after, kept=plan.kept, dropped=plan.dropped,
            budget=plan.budget, window=plan.window, tail_kept=plan.tail_kept,
            protected_kept=plan.protected_kept, edge=plan.edge,
            reason=plan.reason, layers=len(self.layers), ts=_now_iso(),
            groups=(len(plan.indices_by_group)
                    if isinstance(plan, GroupKeepPlan) else 1))
        self.ledger.append(event)
        return event


def make_policy_fn(policy="sink", budget=None, k_sink=DEFAULT_K_SINK,
                   window=None, protected=()):
    """Bind a stdlib policy into ``seq_len -> KeepPlan`` (see policies/)."""
    if budget is None:
        raise ValueError("budget is required")
    selector = get_policy(policy)

    def _fn(seq_len):
        return selector(seq_len, budget, k_sink=k_sink, window=window,
                        protected=protected)

    _fn.policy = policy  # provenance for logs
    _fn.budget = budget
    return _fn
