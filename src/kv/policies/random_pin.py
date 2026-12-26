"""Size-matched random-pin control (P5 / Track B). Stdlib-only.

Purpose (P5_SPEC 4.4 / P5B_SPEC 2): the guard policies protect *informative*
tokens. To separate "protecting information" from "protecting more tokens at
all", the design needs a control that pins **exactly the same number** of
positions, chosen at random with a frozen seed.

Frozen matching dimensions (P5B_SPEC 12, clarified at signature time):
* matched quantity = the number of protected positions (not bytes, not ids);
* the seed is the per-item ``rep_seed`` recorded in the SSOT row, so the control
  is reproducible per item and never re-drawn after seeing a result.
"""

import random

__all__ = ["size_matched_positions", "random_pin_protected"]


def size_matched_positions(seq_len, n, seed, exclude=()):
    """``n`` distinct positions in ``[0, seq_len)``, deterministic in ``seed``.

    ``exclude`` positions (e.g. the sink prefix, which is kept anyway) are not
    returned, so the control adds exactly ``n`` *additional* pins. Raises if the
    request cannot be satisfied instead of silently returning fewer.
    """
    if not isinstance(seq_len, int) or seq_len < 0:
        raise ValueError(f"seq_len must be int >= 0 (got {seq_len!r})")
    if not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be int >= 0 (got {n!r})")
    skip = set(exclude)
    pool = [i for i in range(seq_len) if i not in skip]
    if n > len(pool):
        raise ValueError(f"cannot pin {n} positions: only {len(pool)} available "
                         f"(seq_len={seq_len}, excluded={len(set(exclude))})")
    rng = random.Random(seed)
    return tuple(sorted(rng.sample(pool, n)))


def random_pin_protected(seq_len, n, seed, k_sink=4):
    """Convenience wrapper: pin ``n`` extra positions outside the sink prefix."""
    return size_matched_positions(seq_len, n, seed,
                                  exclude=range(min(k_sink, seq_len)))
