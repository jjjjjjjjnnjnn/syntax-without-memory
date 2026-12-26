"""PyramidKV-style per-layer budget table (P5 / Track B). Stdlib-only.

Idea provenance (thought only, no upstream code): PyramidKV distributes a total
cache budget unevenly across depth, keeping more tokens in the lower layers.

Frozen rules (P5B_SPEC Appendix A, signed 2026-10-18):
* fractions by depth band (28-layer Llama-3.2-3B template):
  ``l 0..3 -> 0.06``, ``4..11 -> 0.05``, ``12..19 -> 0.03``, ``20..27 -> 0.02``;
* allocation = ``floor(fraction * B)`` per layer, then the remainder (at most
  ``sum`` of floors deficit) is added **one by one in layer order 0..27**;
* invariant: ``sum(budgets) == B`` exactly, for every supported B;
* the table is frozen -- no post-hoc tuning, enforced by the unit test.

Wiring status: ``src/kv/cache.py`` currently supports only *uniform*
full-attention caches and deliberately raises on non-uniform lengths, so the
per-layer table is implemented and tested here, while the cache-side wiring
(non-uniform eviction) is a separate P5b-2 step. Until then the pyramid policy
must not be used in a run -- it raises instead of silently degrading.
"""

import math

__all__ = ["DEPTH_BANDS_28", "layer_budgets", "pyramid_plan_error"]

# (upper_bound_exclusive, fraction) over depth; last band covers the rest.
DEPTH_BANDS_28 = ((4, 0.06), (12, 0.05), (20, 0.03), (None, 0.02))


def _fraction_for(layer, num_layers, bands):
    """Fraction for ``layer``; bands are scaled to ``num_layers`` if needed."""
    if num_layers == 28:
        for upper, frac in bands:
            if upper is None or layer < upper:
                return frac
    # generic case: proportional bands (documented, used for other model sizes)
    if num_layers <= 0:
        raise ValueError("num_layers must be >= 1")
    r = layer / num_layers
    if r < 4 / 28:
        return 0.06
    if r < 12 / 28:
        return 0.05
    if r < 20 / 28:
        return 0.03
    return 0.02


def layer_budgets(budget, num_layers, bands=DEPTH_BANDS_28):
    """Per-layer budgets summing **exactly** to ``budget`` (frozen rounding)."""
    if not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be int >= 1 (got {budget!r})")
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError(f"num_layers must be int >= 1 (got {num_layers!r})")
    raw = [int(math.floor(_fraction_for(l, num_layers, bands) * budget))
           for l in range(num_layers)]
    # every layer must keep at least the mandatory sink minimum
    raw = [max(1, v) for v in raw]
    deficit = budget - sum(raw)
    if deficit < 0:
        # budget too small for num_layers: shrink from the deepest layer upwards
        over = -deficit
        for l in range(num_layers - 1, -1, -1):
            take = min(over, raw[l] - 1)
            raw[l] -= take
            over -= take
            if over == 0:
                break
        if over:
            raise ValueError(f"budget {budget} too small for {num_layers} layers")
        deficit = 0
    i = 0
    while deficit > 0:  # remainder backfill, layer order 0..n-1 (frozen)
        raw[i % num_layers] += 1
        deficit -= 1
        i += 1
    if sum(raw) != budget:
        raise RuntimeError(
            f"pyramid invariant violated: {sum(raw)} != {budget}")
    return tuple(raw)


def pyramid_plan_error(plan_fn, budget, num_layers):
    """Guard used by the harness: pyramid is not wired into the cache yet.

    Returns a reason string when the pyramid policy cannot be executed with the
    current uniform-length cache, otherwise ``None``. The harness records the
    reason as ``infra_fail``/``config_unsupported`` instead of degrading
    silently (P5B_SPEC 14.2).
    """
    if plan_fn is not None:
        raise ValueError("plan_fn must be None: pyramid is not wired yet")
    return ("pyramid requires non-uniform per-layer lengths; src/kv/cache.py "
            "supports uniform full-attention caches only (see module docstring)")
