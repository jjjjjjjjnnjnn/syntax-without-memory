"""SnapKV-style observation-window voting (P5 / Track B). Stdlib-only.

Idea provenance (thought only, no upstream code): SnapKV lets the queries of a
short *observation window* at the end of the prompt vote on which earlier keys
matter, then keeps the winners.

Frozen details (P5B_SPEC 2 / P5_SPEC 4.3):

* the votes are collected **only** for the last ``window`` queries (the
  observation window) -- that is what makes the capture cheap and why the
  chunked attention path can return the statistic without materialising the full
  score matrix;
* the kept set is protected + sink prefix + top-voted positions, exactly like
  the H2O family, so differences between the policies are attributable to the
  scoring rule and not to a different keep-order;
* ``window`` defaults to the last quarter of the cache when not given; the value
  actually used is returned in the plan and logged.
"""

from .sink import DEFAULT_K_SINK, KeepPlan

__all__ = ["observation_window", "vote_indices", "snapkv_plan"]


def observation_window(seq_len, window=None):
    """Number of trailing queries that vote (>=1, default = quarter of length)."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1 (got {seq_len!r})")
    if window is None:
        return max(1, seq_len // 4)
    if not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be int >= 1 or None (got {window!r})")
    return min(window, seq_len)


def vote_indices(votes, budget, k_sink=DEFAULT_K_SINK, protected=()):
    """Positions to keep: protected + sink prefix + top-voted remainder."""
    from .h2o import _top_positions  # shared deterministic tie-breaking

    n = len(votes)
    if budget < 1:
        raise ValueError(f"budget must be >= 1 (got {budget!r})")
    mandatory, seen = [], set()
    for i in list(protected) + list(range(min(k_sink, n))):
        if not (0 <= i < n):
            raise ValueError(f"protected index {i} outside [0, {n})")
        if i not in seen:
            seen.add(i)
            mandatory.append(i)
    need = max(0, budget - len(mandatory))
    extra = _top_positions(list(votes), need, seen)
    return tuple(sorted(mandatory + extra)), len(extra), len(mandatory)


def snapkv_plan(seq_len, budget, votes=None, k_sink=DEFAULT_K_SINK,
                window=None, protected=()):
    """``KeepPlan`` for one SnapKV eviction."""
    if votes is None:
        raise ValueError("snapkv requires observation-window votes "
                         "(chunked attention capture, SPEC 4.3)")
    if len(votes) != seq_len:
        raise ValueError(f"votes length {len(votes)} != seq_len {seq_len}")
    w = observation_window(seq_len, window)
    if seq_len <= budget:
        return KeepPlan(tuple(range(seq_len)), seq_len, 0, budget, k_sink,
                        w, 0, len(tuple(protected)), False, "no_eviction_needed")
    indices, tail, mandatory = vote_indices(votes, budget, k_sink=k_sink,
                                            protected=protected)
    return KeepPlan(indices, len(indices), seq_len - len(indices), budget,
                    k_sink, w, tail, mandatory, False, "snapkv_window_votes")
