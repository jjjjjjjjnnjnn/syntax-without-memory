"""HASP-GQA: format-head pinning under an equal physical budget (P8 Phase 8).

This is the *method* arm of the Phase 8 matrix.  Its thesis: a tool-calling
model does not need the same context in every head.  The **format heads**
of a frozen P7-era DESIGN partition (layers 14..21, KV heads 2 and 5 of
Hermes-3B) are assumed to need the **tool catalog**; the remaining heads
behave like streaming heads and need the recent window.  The original
55-head inventory was WITHDRAWN (120-prompt remeasurement: 14 heads, 2.08 %,
p=0.70); this is a design constant, not a verified mechanism
(AGENTS.md Sitzung 83/85, CLAIMS_MATRIX A8).

Documented deviation from the original HASP/PagedAttention design:

* the paged design gives the format heads a **larger** budget than the stream
  heads (ragged allocation);
* the dense K/V tensor of the real cache cannot be ragged (one mask for all
  layers, one length for all KV groups - see
  ``src/kv/policies/group_plan.py``), so the Phase 8 variant keeps **the same
  number of tokens per KV group** and differs only in *which* tokens each
  group keeps.

The format-head set is the P7-derived partition (layers 14..21, KV heads 2 and
5 of Hermes-3B).  Both Phase 8 model families share the 8-KV-head GQA
geometry, so the same partition indices are used; the mapping is recorded in
every measurement so that the reader can see it is a *transfer* of the P7
partition, not a fresh per-model search.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

from .group_plan import GroupKeepPlan, build_group_plan
from .sink import DEFAULT_K_SINK

__all__ = ["hasp_gqa_group_plan", "format_kv_heads_for_layer",
           "default_format_kv_heads", "HASP_REASON"]

HASP_REASON = "hasp_gqa_format_pinning"

#: P7-derived format heads for Hermes-3B (28 layers, 24 query heads, 8 KV
#: heads).  The partition is *transferred* to the second family unchanged; no
#: per-model search is performed (that would be an oracle over the head
#: partition and is explicitly out of scope for Phase 8).
_FORMAT_LAYERS = tuple(range(14, 22))
_FORMAT_KV_HEADS = (2, 5)


def default_format_kv_heads() -> Set[Tuple[int, int]]:
    """The P7 format-head partition as ``(layer, kv_head)`` pairs."""
    return {(layer, head) for layer in _FORMAT_LAYERS for head in _FORMAT_KV_HEADS}


def format_kv_heads_for_layer(layer: int,
                              format_heads: Optional[Iterable[Tuple[int, int]]] = None
                              ) -> Tuple[int, ...]:
    """KV group indices of the format heads of one layer."""
    heads = default_format_kv_heads() if format_heads is None \
        else {(int(l), int(h)) for l, h in format_heads}
    return tuple(sorted({h for l, h in heads if l == int(layer)}))


def hasp_gqa_group_plan(seq_len: int,
                        budget: int,
                        k_sink: int = DEFAULT_K_SINK,
                        window: Optional[int] = None,
                        *,
                        n_groups: int,
                        format_groups: Iterable[int] = (),
                        protected_by_group: Optional[Dict[int, Iterable[int]]] = None,
                        labels: Optional[Sequence[str]] = None) -> GroupKeepPlan:
    """Keep the tool catalog on the format heads, the window on the others."""
    fmt = {int(g) for g in format_groups}
    protected: Dict[int, Iterable[int]] = {}
    source = protected_by_group or {}
    for group in range(n_groups):
        if group in fmt:
            protected[group] = source.get(group, ())
    return build_group_plan(seq_len, budget, k_sink, window, protected,
                             n_groups=n_groups, labels=labels, reason=HASP_REASON)
