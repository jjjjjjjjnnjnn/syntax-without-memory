"""Monotonic logical positions for an evicting KV cache (P5 / Track B).

Why this module exists (P5_SPEC section 4.2 BLOCKER, verified against the
installed transformers 5.10.2): ``modeling_qwen2``/``modeling_llama`` derive
``position_ids`` from ``past_key_values.get_seq_length()`` whenever the caller
does not pass positions explicitly. After an eviction the cache is shorter, so
new tokens would silently reuse *smaller* positions and RoPE would be wrong
without any error being raised. The fix is to keep a counter that is decoupled
from ``len(cache)`` and to always pass explicit ``position_ids``.

Stdlib-only (plain ints); ``src/kv/cache.py`` converts to tensors. Keeping it
dependency-free lets the invariant be unit-tested offline.
"""

__all__ = ["PositionTracker", "is_strictly_increasing"]


def is_strictly_increasing(values):
    """True iff every element is strictly greater than its predecessor."""
    it = iter(values)
    try:
        prev = next(it)
    except StopIteration:
        return True
    for cur in it:
        if not cur > prev:
            return False
        prev = cur
    return True


class PositionTracker:
    """Hands out strictly increasing logical positions, never reused.

    ``advance(n)`` returns the next ``n`` positions and moves the counter.
    ``max_assigned`` is the highest position ever handed out (or ``-1`` before
    the first call), which makes the "no position regression across an
    eviction" invariant checkable at runtime.
    """

    def __init__(self, start=0):
        if not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be int >= 0 (got {start!r})")
        self._next = start
        self.max_assigned = start - 1

    @property
    def next_position(self):
        return self._next

    def advance(self, n):
        """Return ``n`` fresh positions as a tuple and consume them."""
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be int >= 0 (got {n!r})")
        out = tuple(range(self._next, self._next + n))
        if n:
            self.max_assigned = self._next + n - 1
        self._next += n
        return out

    def reset(self, start=0):
        if not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be int >= 0 (got {start!r})")
        self._next = start
        self.max_assigned = start - 1

    # -- state snapshot (margin probe: every sequence restarts at the same
    #    logical position, DEFERRED-1) -------------------------------------
    def snapshot(self):
        """Return an opaque copy of the counter state."""
        return (self._next, self.max_assigned)

    def restore(self, state):
        """Restore a state produced by :meth:`snapshot`."""
        if not (isinstance(state, tuple) and len(state) == 2):
            raise TypeError(f"restore() expects a snapshot tuple (got {state!r})")
        nxt, top = state
        if not (isinstance(nxt, int) and isinstance(top, int)):
            raise TypeError(f"snapshot must hold two ints (got {state!r})")
        self._next = nxt
        self.max_assigned = top
        return self
