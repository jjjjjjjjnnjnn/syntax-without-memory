"""DuoAttention-style head partition under an equal physical budget (P8 Phase 8).

Idea provenance (thought only, no upstream code used): DuoAttention splits the
attention heads of a model into *retrieval* heads (which need the whole
context) and *streaming* heads (which only need a local window), and keeps the
context accordingly.  For a tool-calling model the part of the context that a
retrieval head must not lose is the **tool catalog**: without it the model
cannot even name the right function, let alone fill its arguments.

Documented deviation from the original method (this is a *variant*, and the
measurements say so):

* the original allocates **all** tokens to retrieval heads and a **window** to
  streaming heads - a ragged allocation that a dense K/V tensor cannot
  represent (see ``src/kv/policies/group_plan.py``);
* the Phase 8 variant therefore keeps the **same number of tokens per KV
  group** (the budget ``B``) and differs only in *which* tokens are kept:
  retrieval heads keep the tool catalog, streaming heads keep sink + recent
  window.

Because the byte budget is identical across all policies of the matrix, the
comparison isolates the *selection* rule - which is the question the paper
asks.  The head partition itself (retrieval vs. streaming) is a literature
reading; :mod:`src.kv.policies.hasp_gqa` uses the circuit-derived partition of
the same model, and the two arms differ in exactly that partition.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

from .group_plan import GroupKeepPlan, build_group_plan
from .sink import DEFAULT_K_SINK

__all__ = ["duo_group_plan", "duo_retrieval_groups_for_layer", "DUO_REASON",
           "DUO_LAYER_BAND"]

DUO_REASON = "duo_attention_variant"

#: Layer band in which the *retrieval* heads are assumed to concentrate.
#: The DuoAttention paper reports the retrieval heads in the upper-middle
#: layers of the model; the Phase 8 variant transfers that **band** a priori
#: (a per-model head search would be an oracle over the partition and is out
#: of scope).  The band is recorded in every artifact.
DUO_LAYER_BAND = tuple(range(14, 22))


def duo_retrieval_groups_for_layer(layer: int, n_groups: int,
                                   layer_band=DUO_LAYER_BAND) -> Tuple[int, ...]:
    """KV group indices that act as retrieval heads in ``layer``.

    Inside the band every KV group keeps the catalog; outside the band no head
    does.  The contrast to :mod:`src.kv.policies.hasp_gqa` is therefore the
    *partition*: band-wide versus the circuit-derived format heads.
    """
    band = {int(l) for l in layer_band}
    if int(layer) in band:
        return tuple(range(int(n_groups)))
    return ()


def duo_group_plan(seq_len: int,
                   budget: int,
                   k_sink: int = DEFAULT_K_SINK,
                   window: Optional[int] = None,
                   *,
                   n_groups: int,
                   retrieval_groups: Iterable[int] = (),
                   protected_by_group: Optional[Dict[int, Iterable[int]]] = None,
                   labels: Optional[Sequence[str]] = None) -> GroupKeepPlan:
    """Keep the tool catalog on the retrieval heads, the window on the others.

    ``retrieval_groups``  KV group indices that belong to the retrieval heads.
    ``protected_by_group`` the catalog positions per KV group (already mapped
                          to *physical* positions by the caller).
    """
    retrieval = {int(g) for g in retrieval_groups}
    protected: Dict[int, Iterable[int]] = {}
    source = protected_by_group or {}
    for group in range(n_groups):
        if group in retrieval:
            protected[group] = source.get(group, ())
    return build_group_plan(seq_len, budget, k_sink, window, protected,
                             n_groups=n_groups, labels=labels, reason=DUO_REASON)
