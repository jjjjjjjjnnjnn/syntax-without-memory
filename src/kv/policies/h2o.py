"""H2O-style heavy-hitter selection (P5 / Track B). Stdlib-only.

Idea provenance (thought only, no upstream code): H2O keeps the positions whose
*accumulated* attention mass is largest ("heavy hitters"), plus the recent tail.

Design notes tied to the frozen spec:

* **GQA aggregation is pre-registered as ``sum``** over the query heads of a
  group (P5_SPEC 4.5 / P5B_SPEC 2).  The reduction happens in the
  chunked-attention path (``src/kv/attention.py``: the per-head scores are
  summed over the query heads of a group while they are accumulated);
  :func:`aggregate_query_head_scores` below is the *reference* implementation
  of that rule and is covered by unit tests, but it is not on the
  measurement path (the policy family itself is not part of the frozen grid).
* Scores must come from the chunked attention path (P5_SPEC 4.3), which never
  materialises the full ``(B, H, q, kv)`` matrix; this module only consumes the
  per-key statistics it produces.
* Priority is identical to ``sink``: protected first, then sink prefix, then the
  highest-scoring positions, and the recent tail is *not* privileged beyond what
  the score says -- that difference is the point of the H2O family.
"""

from .sink import DEFAULT_K_SINK, KeepPlan

__all__ = ["aggregate_query_head_scores", "heavy_hitter_indices",
           "heavy_hitter_plan"]


def aggregate_query_head_scores(scores, num_kv_groups):
    """Aggregate ``scores`` from ``num_kv_heads * num_kv_groups`` rows to kv-heads.

    ``scores`` is a sequence of sequences ``[head][position]``; the result is
    ``[kv_head][position]`` where each group of ``num_kv_groups`` query heads is
    summed (the pre-registered reduction). Ragged input raises instead of
    guessing.
    """
    if num_kv_groups < 1:
        raise ValueError("num_kv_groups must be >= 1")
    rows = [list(r) for r in scores]
    if not rows:
        raise ValueError("scores must not be empty")
    if len(rows) % num_kv_groups:
        raise ValueError(f"{len(rows)} head rows are not divisible by "
                         f"num_kv_groups={num_kv_groups}")
    width = {len(r) for r in rows}
    if len(width) != 1:
        raise ValueError(f"ragged score rows: widths {sorted(width)}")
    width.pop()
    out = []
    for g in range(len(rows) // num_kv_groups):
        chunk = rows[g * num_kv_groups:(g + 1) * num_kv_groups]
        out.append([sum(col) for col in zip(*chunk)])
    return out


def _top_positions(scores, need, forbidden):
    """Positions of the ``need`` highest scores, ties by ascending position.

    ``need <= 0`` returns the empty tuple (the caller already has enough
    mandatory keeps) -- forgetting this would return *everything*, which the
    policy unit test caught during P5b-2.
    """
    if need <= 0:
        return []
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    out = []
    for i in order:
        if i in forbidden:
            continue
        out.append(i)
        if len(out) == need:
            break
    return out


def heavy_hitter_indices(scores, budget, k_sink=DEFAULT_K_SINK, protected=()):
    """Positions to keep: protected + sink prefix + top-scoring remainder.

    ``scores[i]`` is the accumulated attention mass of position ``i`` (already
    aggregated to kv-heads by the caller, e.g. via
    :func:`aggregate_query_head_scores`). Ties break by ascending position, so
    the decision is deterministic.
    """
    n = len(scores)
    if budget < 1:
        raise ValueError(f"budget must be >= 1 (got {budget!r})")
    mandatory = []
    seen = set()
    for i in list(protected) + list(range(min(k_sink, n))):
        if not (0 <= i < n):
            raise ValueError(f"protected index {i} outside [0, {n})")
        if i not in seen:
            seen.add(i)
            mandatory.append(i)
    need = max(0, budget - len(mandatory))
    extra = _top_positions(scores, need, seen)
    indices = tuple(sorted(mandatory + extra))
    return indices, len(extra), len(mandatory)


def heavy_hitter_plan(seq_len, budget, scores, k_sink=DEFAULT_K_SINK,
                      window=None, protected=()):
    """``KeepPlan`` for one H2O eviction (same shape as ``sink``'s)."""
    if scores is None:
        raise ValueError("h2o requires per-key attention scores "
                         "(chunked attention capture, SPEC 4.3)")
    if len(scores) != seq_len:
        raise ValueError(f"scores length {len(scores)} != seq_len {seq_len}")
    if seq_len <= budget:
        return KeepPlan(tuple(range(seq_len)), seq_len, 0, budget, k_sink,
                        window, 0, len(tuple(protected)), False,
                        "no_eviction_needed")
    indices, tail, mandatory = heavy_hitter_indices(
        scores, budget, k_sink=k_sink, protected=protected)
    return KeepPlan(indices, len(indices), seq_len - len(indices), budget,
                    k_sink, window, tail, mandatory, False, "heavy_hitters")
