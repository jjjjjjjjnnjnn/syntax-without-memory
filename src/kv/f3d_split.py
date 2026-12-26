"""§7.56 F3d: the *pre-registered* train/held-out split of the B2 corpus.

Why this module exists
----------------------
F3c (§7.47/§7.52, claim A38) trained its tuned lens on the same 120 prompts it
evaluated on, so a high early-depth agreement could be *reconstruction* of what
the translator saw rather than *calibration* (confound D-TUNE-5).  §7.56 answers
that with one controlled run: train on 60 prompts, evaluate on the other 60.

This module carries the split **alone**, so the rule is unit-testable without a
GPU and cannot drift between the trainer, the driver and the analysis.  The
rule is fixed in §7.56.2 *before* any held-out number existed:

    training  : index % 6 < 3     (0,1,2, 6,7,8, ...)
    held-out  : index % 6 >= 3    (3,4,5, 9,10,11, ...)

It is derived from the corpus definition (``gold_position == index % 3``), not
from a measurement, and it keeps head/middle/tail balanced at 20/20/20 in both
halves.

What the split is *not*
-----------------------
It is an **item** split: the two halves share tool catalogue, task template and
style.  It therefore supports "generalises over items of this corpus", never
"generalises over corpora" (§7.56.6).

Pure stdlib; no torch, no numpy, no file system assumptions beyond the callers.
"""

from __future__ import annotations

import hashlib

__all__ = ["TRAIN_PHASE", "HELDOUT_PHASE", "split_of", "partition",
           "item_sha256", "balance", "SPLIT_RULE"]

#: The rule itself, as text, so documents and artefacts can quote it.
SPLIT_RULE = "train if index % 6 < 3, held-out otherwise"

TRAIN_PHASE = "train"
HELDOUT_PHASE = "heldout"


def split_of(index: int) -> str:
    """``"train"`` or ``"heldout"`` for one corpus index.

    Mirrors §7.56.2 exactly.  Negative or non-integer indices raise rather than
    silently landing in one half.
    """
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError(f"index must be an int, got {type(index).__name__}")
    if index < 0:
        raise ValueError(f"index must be >= 0, got {index}")
    return TRAIN_PHASE if index % 6 < 3 else HELDOUT_PHASE


def partition(items) -> dict:
    """Split corpus rows into ``{"train": [...], "heldout": [...]}``.

    Every row must carry an integer ``index``; duplicate indices, a missing
    index or a non-integer index abort, because a silently de-duplicated corpus
    would change the halves without anybody noticing.
    """
    out = {TRAIN_PHASE: [], HELDOUT_PHASE: []}
    seen = set()
    for row in items:
        if "index" not in row:
            raise ValueError(f"item without an index: {row.get('item_id')!r}")
        index = row["index"]
        if index in seen:
            raise ValueError(f"duplicate corpus index {index}")
        seen.add(index)
        out[split_of(index)].append(row)
    return out


def item_sha256(items) -> str:
    """SHA256 over the sorted ``item_id`` list (LF, uppercase) - the pin.

    The same convention as the project's other pins: newline-terminated lines,
    LF only, uppercase hex, so the value survives a Windows checkout.
    """
    ids = sorted(str(row["item_id"]) for row in items)
    payload = "\n".join(ids) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()


def balance(items) -> dict:
    """The ``gold_position`` counts of one half (the split must not skew them).

    ``gold_position`` is checked against ``index % 3`` rather than trusted: a
    corpus whose position label disagrees with the index arithmetic would
    invalidate the "20/20/20 in both halves" argument.
    """
    counts = {"head": 0, "middle": 0, "tail": 0}
    for row in items:
        position = row.get("gold_position")
        if position not in counts:
            raise ValueError(f"unknown gold_position {position!r}")
        if row["index"] % 3 != ("head", "middle", "tail").index(position):
            raise ValueError(
                f"index {row['index']} does not match gold_position "
                f"{position!r} (rule: position == index % 3)")
        counts[position] += 1
    return counts
