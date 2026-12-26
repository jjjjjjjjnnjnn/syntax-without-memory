"""Scissorhands-style recency-weighted eviction (Track B / A7-4, arm T3).

Idea provenance (thought only, no upstream code): Scissorhands (arXiv 2305.17118)
exploits the "persistence of importance" hypothesis — tokens that mattered at one
step keep mattering — and combines it with a *protected recent window*. This module
is our own, stdlib-only implementation of that **idea**, adapted to the statistics
our chunked-attention path already produces (accumulated softmax mass per key).

**Documented deviation from the paper** (why we do not claim to re-implement it
exactly): Scissorhands counts, over a history window, how often a token received
*low* attention (``< 1/t``) and drops the highest counts; we instead score with the
accumulated attention mass and multiply by an **exponential recency factor**
``exp(-(n-1-j)/tau)``, keeping the top ``budget - k_sink`` non-sink positions plus a
mandatory recent window. Both readings share the same hypothesis (importance is
persistent AND recency matters); ours is the version that is expressible with our
`AttentionStats` without changing the frozen statistics.

Priority order stays the frozen one (``docs/P5B_SPEC.md`` §2): protected (none here)
> sink prefix > recent tail > score.
"""

import math

__all__ = ["DEFAULT_TAU", "scissor_plan", "recency_weights"]

DEFAULT_TAU = 256.0  # recency decay constant in tokens (frozen for the round)


def recency_weights(n, tau=DEFAULT_TAU):
    """``exp(-(n-1-j)/tau)`` for physical slots ``j = 0..n-1`` (newest == 1.0)."""
    if tau <= 0:
        raise ValueError(f"tau must be > 0 (got {tau!r})")
    return [math.exp(-(n - 1 - j) / float(tau)) for j in range(n)]


def scissor_plan(seq_len, budget, scores, k_sink=4, window=None, tau=DEFAULT_TAU):
    """Keep sink + a guaranteed recent window + the top-scoring rest.

    ``scores`` are the per-key accumulated attention masses (exactly one per
    physical cache slot — a longer vector means the statistics mirror slipped
    out of sync and is refused); ``budget`` is the number of tokens that
    survive (>= 1). An explicit ``window=0`` disables the recency guarantee
    (operator choice, recorded in the plan); the default reserves a quarter of
    the capacity for recency so the policy cannot degenerate into a pure
    attention reader. ``edge`` follows the frozen sink definition (axis-1 m3).
    """
    from .sink import KeepPlan, _validate

    _validate(seq_len, budget, k_sink, window)
    if len(scores) != seq_len:
        raise ValueError(f"scores length {len(scores)} != seq_len {seq_len}")
    if seq_len <= budget:
        return KeepPlan(tuple(range(seq_len)), seq_len, 0, budget, k_sink,
                        window, 0, 0, False, "no_eviction_needed")

    sink_prefix = list(range(min(k_sink, seq_len)))
    seen = set(sink_prefix)
    capacity = max(0, budget - len(sink_prefix))
    if capacity == 0:
        return KeepPlan(tuple(sorted(sink_prefix)), len(sink_prefix),
                        seq_len - len(sink_prefix), budget, k_sink, window, 0, 0,
                        True, "budget_filled+edge_clamped")

    want_window = window if window is not None else max(1, capacity // 4)
    want_window = min(want_window, capacity)
    tail = [j for j in range(seq_len - 1, -1, -1) if j not in seen][:want_window]
    seen.update(tail)

    rest = capacity - len(tail)
    weights = recency_weights(seq_len, tau)
    candidates = [(scores[j] * weights[j], j) for j in range(seq_len)
                  if j not in seen]
    # deterministic tie-break: higher score first, then the more recent slot
    candidates.sort(key=lambda pair: (-pair[0], -pair[1]))
    picked = [j for _score, j in candidates[:rest]]
    indices = tuple(sorted(sink_prefix + tail + picked))
    edge = (window is not None and window > capacity)
    return KeepPlan(indices, len(indices), seq_len - len(indices), budget, k_sink,
                    window, len(tail), 0, edge, "budget_filled+recency")
