"""Per-KV-group keep plans (P8 Phase 8, WP2).

Why a group plan exists
-----------------------
Phase 8 re-measures the P8 headline claims on **real** models.  A fair
comparison needs the *same physical footprint* for every policy - not merely
the same nominal budget - because the whole thesis of the project is that the
byte budget is what binds.

The physical constraints of the real cache fix the shape of the solution:

* the K/V tensor is dense (``[B, H_kv, S, D]``), so **all KV groups of a layer
  must keep the same number of tokens**;
* the model builds **one** causal mask per forward for the whole cache, so
  **all layers must keep the same number of tokens** as well.

What is therefore left as a degree of freedom is *which* tokens each KV group
keeps - and that is exactly the degree of freedom the paper is about: a
format-specialised head needs the tool catalog, a streaming head needs the
recent window.  Both variants below keep exactly ``budget`` tokens per KV
group, so their physical byte counts are identical by construction.

Deviations from the original papers (documented, not hidden):

* **DuoAttention** keeps *all* tokens on retrieval heads and a window on
  streaming heads.  That allocation is ragged and therefore not representable
  in a dense cache (see the module docstring of :class:`GroupKeepPlan`).  The
  Phase 8 variant keeps the *tool catalog* on the retrieval heads instead of
  the whole context; the head partition and the selection rule are reported
  with every measurement.
* **PyramidKV** allocates a *different budget per layer*.  That is ragged
  across layers and not representable either (one mask for all layers).  The
  Phase 8 matrix therefore uses the strictly stronger, representable
  ``guard-struct`` arm (all heads keep the catalog skeleton) instead.

Stdlib-only by design: the policies are pure functions over positions so they
can be unit-tested without torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

__all__ = ["GroupKeepPlan", "build_group_plan"]


@dataclass(frozen=True)
class GroupKeepPlan:
    """Per-KV-group keep plan (P8 Phase 8).

    ``indices_by_group`` holds one ascending tuple of physical positions per
    KV group; all groups keep the same number of positions, so the physical
    footprint equals that of a uniform plan with the same budget.
    """

    indices_by_group: Tuple[Tuple[int, ...], ...]
    kept: int
    dropped: int
    budget: int
    k_sink: int
    window: object
    tail_kept: int
    protected_kept: int
    edge: bool
    reason: str
    group_labels: Tuple[str, ...] = ()

    def to_dict(self):
        return {"indices_by_group": [list(g) for g in self.indices_by_group],
                "kept": self.kept, "dropped": self.dropped, "budget": self.budget,
                "k_sink": self.k_sink, "window": self.window,
                "tail_kept": self.tail_kept,
                "protected_kept": self.protected_kept, "edge": self.edge,
                "reason": self.reason,
                "group_labels": list(self.group_labels)}

    @property
    def indices(self):
        """The first group's positions (the uniform mirror of this plan).

        The 1-D token ledger mirrors one group; the harness documents that
        mirror as an approximation of the per-group state.
        """
        return self.indices_by_group[0] if self.indices_by_group else ()


def build_group_plan(seq_len: int,
                     budget: int,
                     k_sink: int,
                     window: Optional[int],
                     protected_by_group: Dict[int, Iterable[int]],
                     n_groups: int,
                     labels: Optional[Sequence[str]] = None,
                     reason: str = "group_plan") -> GroupKeepPlan:
    """Build a :class:`GroupKeepPlan` with the frozen priority order.

    The priority order is the one of the P5 sink policy and is never
    violated: **protected > sink prefix > recent tail**.  ``window=None`` fills
    the remaining budget with the most recent tokens; an integer window keeps
    a fixed recent window and leaves the rest of the budget unused (the
    StreamingLLM shape).

    Every group must end up with the same number of kept tokens.  If a
    group's protected set does not fit into the budget, the protected set is
    **truncated to its prefix** (deterministic, no answer knowledge) and the
    plan is flagged ``edge=True`` - a budget-clamped event that the analysis
    must report, not silently accept.
    """
    if not isinstance(seq_len, int) or seq_len < 0:
        raise ValueError(f"seq_len must be int >= 0 (got {seq_len!r})")
    if not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be int >= 1 (got {budget!r})")
    if not isinstance(k_sink, int) or k_sink < 0:
        raise ValueError(f"k_sink must be int >= 0 (got {k_sink!r})")
    if window is not None and (not isinstance(window, int) or window < 0):
        raise ValueError(f"window must be None or int >= 0 (got {window!r})")
    if n_groups < 1:
        raise ValueError(f"n_groups must be >= 1 (got {n_groups})")

    if seq_len <= budget:
        keep = tuple(range(seq_len))
        return GroupKeepPlan(tuple(keep for _ in range(n_groups)), seq_len, 0,
                             budget, k_sink, window, 0, 0, False,
                             "no_eviction_needed",
                             tuple(labels) if labels else ())

    groups = []
    protected_kept_max = 0
    tail_kept_max = 0
    edge = False
    for group in range(n_groups):
        prot = sorted({int(i) for i in protected_by_group.get(group, ())})
        for i in prot:
            if not 0 <= i < seq_len:
                raise ValueError(f"protected index {i} outside [0, {seq_len})")
        mandatory = []
        seen = set()
        for i in prot + list(range(min(k_sink, seq_len))):
            if i not in seen:
                seen.add(i)
                mandatory.append(i)
        # Budget clamp: the protected set may be larger than the budget.  The
        # prefix is kept (deterministic, no answer knowledge) and the event is
        # flagged as an edge case.
        if len(mandatory) > budget:
            mandatory = mandatory[:budget]
            edge = True
        capacity = max(0, budget - len(mandatory))
        recent = [i for i in range(seq_len - 1, -1, -1) if i not in seen]
        want = capacity if window is None else min(window, capacity)
        tail = recent[:want]
        if capacity == 0 or (window is not None and window > capacity):
            edge = True
        indices = tuple(sorted(mandatory + tail))
        if window is None and len(indices) != budget:
            raise ValueError(
                f"group {group} keeps {len(indices)} tokens, expected {budget}")
        protected_kept_max = max(protected_kept_max, len(prot))
        tail_kept_max = max(tail_kept_max, len(tail))
        groups.append(indices)

    reason_out = reason + ("+edge_clamped" if edge else "")
    return GroupKeepPlan(tuple(groups), budget, seq_len - budget, budget, k_sink,
                         window, tail_kept_max, protected_kept_max, edge,
                         reason_out, tuple(labels) if labels else ())
