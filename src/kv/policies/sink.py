"""Streaming-sink KV eviction policy (P5 / Track B). Self-written from zero.

Idea provenance (thought only, no upstream code used): StreamingLLM-style
attention sinks — keep the first ``k_sink`` tokens plus the most recent
window. The implementation below is our own and **stdlib-only** so that the
eviction policy can be unit-tested without torch (the model-dependent part
lives in ``src/kv/cache.py``).

Budget semantics (design decision, documented deviation from a literal
StreamingLLM reading; see ``docs/P5_SPEC.md`` section 3): ``budget`` is the
number of tokens that **survive** an eviction (the P5 knob ``B``), not merely
the trigger threshold. Consequently:

* ``window=None`` -> budget-filling sink: after the mandatory keeps, fill the
  remaining budget with the most recent tokens. Kept cache length == ``B``.
* ``window=int`` -> literal StreamingLLM shape: fixed recent window;
  ``budget`` then only decides *when* to evict.

Priority order under a tight budget (never violated): protected tokens, then
the sink tokens, then the recent tail. ``edge=True`` records that the
configured (or implied) window had to be cut by the budget — the P5 analysis
must treat such cells as budget-clamped, not as the intended operating point.
"""

from dataclasses import dataclass

__all__ = ["KeepPlan", "select_keep_indices", "eviction_required",
           "DEFAULT_K_SINK"]

DEFAULT_K_SINK = 4


@dataclass(frozen=True)
class KeepPlan:
    """Result of one eviction decision (pure data, pickle-friendly).

    ``indices`` are the physical cache positions to keep, ascending.
    ``tail_kept`` counts only the *extra* recent tokens (mandatory keeps
    already excluded), i.e. the effective recent window that fit in budget.
    """

    indices: tuple
    kept: int
    dropped: int
    budget: int
    k_sink: int
    window: object  # int | None (requested window)
    tail_kept: int
    protected_kept: int
    edge: bool
    reason: str

    def to_dict(self):
        return {"indices": list(self.indices), "kept": self.kept,
                "dropped": self.dropped, "budget": self.budget,
                "k_sink": self.k_sink, "window": self.window,
                "tail_kept": self.tail_kept,
                "protected_kept": self.protected_kept, "edge": self.edge,
                "reason": self.reason}


def eviction_required(seq_len, budget):
    """True iff the physical cache exceeds the budget (int comparison)."""
    if not isinstance(seq_len, int) or not isinstance(budget, int):
        raise TypeError("seq_len and budget must be int")
    if seq_len < 0 or budget < 1:
        raise ValueError(f"seq_len>=0 and budget>=1 required (got {seq_len}, {budget})")
    return seq_len > budget


def _validate(seq_len, budget, k_sink, window):
    if not isinstance(seq_len, int) or not isinstance(budget, int):
        raise TypeError("seq_len and budget must be int")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0 (got {seq_len})")
    if budget < 1:
        raise ValueError(f"budget must be >= 1 (got {budget})")
    if not isinstance(k_sink, int) or k_sink < 0:
        raise ValueError(f"k_sink must be int >= 0 (got {k_sink!r})")
    if window is not None and (not isinstance(window, int) or window < 0):
        raise ValueError(f"window must be None or int >= 0 (got {window!r})")


def select_keep_indices(seq_len, budget, k_sink=DEFAULT_K_SINK, window=None,
                        protected=()):
    """Deterministic sink+window keep decision for one eviction.

    ``seq_len``   current physical cache length (tokens).
    ``budget``    tokens allowed to survive (>=1).
    ``k_sink``    attention-sink prefix length (clamped to ``seq_len``).
    ``window``    None -> fill budget with recent tokens; int -> fixed window.
    ``protected`` extra positions that must survive (used later by the
                  guard/random-pin policies of P5b-1; sized-matched controls
                  reuse this parameter).

    Returns a :class:`KeepPlan`. If ``seq_len <= budget`` the identity plan is
    returned (``reason="no_eviction_needed"``, nothing dropped) — callers can
    therefore call this unconditionally and never lose tokens by accident.
    """
    _validate(seq_len, budget, k_sink, window)
    prot = sorted({int(i) for i in protected})
    for i in prot:
        if not 0 <= i < seq_len:
            raise ValueError(f"protected index {i} outside [0, {seq_len})")

    if seq_len <= budget:
        return KeepPlan(tuple(range(seq_len)), seq_len, 0, budget, k_sink,
                        window, 0, len(prot), False, "no_eviction_needed")

    # Mandatory keeps, in priority order: protected first, then sink prefix.
    mandatory = []
    seen = set()
    for i in prot + list(range(min(k_sink, seq_len))):
        if i not in seen:
            seen.add(i)
            mandatory.append(i)

    capacity = max(0, budget - len(mandatory))
    recent = [i for i in range(seq_len - 1, -1, -1) if i not in seen]
    want = capacity if window is None else min(window, capacity)
    tail = recent[:want]

    edge = (capacity == 0) or (window is not None and window > capacity)
    reason = "budget_filled" if window is None else "fixed_window"
    if edge:
        reason += "+edge_clamped"

    indices = tuple(sorted(mandatory + tail))
    return KeepPlan(indices, len(indices), seq_len - len(indices), budget,
                    k_sink, window, len(tail), len(prot), edge, reason)
