"""P5 eviction policies (Track B). Stdlib-only by design: policies are pure
functions over positions so they can be tested without torch.

Registry: ``POLICIES`` maps the P5 policy codename to its selector.

Realisation of the frozen policy set (P5_SPEC 3 / P5B_SPEC 2):

* ``sink``               -> ``sink.select_keep_indices``;
* ``guard-struct`` / ``guard-struct+names`` / ``random`` -> the *same* selector
  driven by an explicit ``protected`` set computed by ``guard.py`` /
  ``random_pin.py`` (the algorithm is unchanged, only the inviolable set grows);
* ``h2o`` / ``snapkv``   -> score-based selectors that require per-key
  statistics from the chunked attention path and therefore raise if called
  without them (no silent degradation);
* ``pyramid``            -> per-layer budget table implemented, but the cache
  layer cannot run non-uniform lengths yet; it raises with a clear reason.

P8 Phase 8 (WP2) adds the **per-KV-group** policies.  They are not part of
``POLICIES`` because their signature differs (they need the KV-group count and
the per-group protected positions):

* ``duo_attention`` -> literature-style retrieval/streaming head partition;
* ``hasp_gqa``      -> circuit-derived format-head pinning (our method);
* ``group_plan``    -> the shared plan builder and the ``GroupKeepPlan`` type.

All of them keep the **same number of tokens per KV group**, so the physical
footprint is identical to the uniform policies (see ``group_plan``).
"""

from . import (duo_attention, guard, group_plan, h2o, hasp, hasp_gqa, pyramid,
                 random_pin, scissor, sink, snapkv)

__all__ = ["sink", "guard", "random_pin", "h2o", "snapkv", "pyramid", "scissor",
           "hasp", "hasp_gqa", "duo_attention", "group_plan",
           "POLICIES", "get_policy"]

POLICIES = {
    "sink": sink.select_keep_indices,
    "h2o": h2o.heavy_hitter_plan,
    "snapkv": snapkv.snapkv_plan,
    "scissor": scissor.scissor_plan,
    "hasp": hasp.select_hasp_indices,
}


def get_policy(name):
    """Look up a policy selector by codename (KeyError -> honest failure)."""
    return POLICIES[name]
