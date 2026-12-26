"""Write-guard for derived artefacts (P6-D).

Why this module exists
----------------------
The P6-D analysis scripts derive their output path from the **family name**
(``p6d_pilot_{family}.json`` / ``p6d_{kind}_{family}_native.json`` /
``p6d_arm_{family}.json``), not from the ``run_id`` that was actually analysed.
A *new* run of an already measured family therefore lands on the path of the
**frozen** artefact and overwrites it silently — the exact failure mode the
write-once discipline forbids (``docs/P5_SPEC.md`` §16.4,
``docs/P6_SPEC.md`` §4 „Artefakt- und Datenregeln“).

The other analysis scripts of the project already protect themselves this way
(``scripts/analyze_p5d.py:196-203``, ``scripts/analyze_p5_dv.py:123``,
``scripts/measure_p5_margin.py:120``, ``scripts/simulate_p5_mde.py:83-88``);
the three D-axis scripts did not (audit ``audit/P6_VOLL_AUDIT_20261025.md``,
finding MEDIUM-1).

Rule
----
An artefact may be rewritten **only** by the run that produced it.  A target
that belongs to a different ``run_id`` aborts the script with a clear message;
the caller has to choose a different output path (e.g. the
``*_s8_256``-suffixed artefacts of the Qwen3 S8 arm, see ``docs/P6_SPEC.md``
§8 „P6-D.4-Erratum“).  A target that cannot be read as an artefact (no JSON,
no ``run_id``) is **not** blocked — it carries no evidence that would be lost.

Stdlib-only.
"""

import json
from pathlib import Path

__all__ = ["artifact_run_id", "guard_overwrite"]


def artifact_run_id(path):
    """The ``run_id`` recorded inside an artefact, or ``None``.

    ``None`` means either "not readable as a JSON artefact" or "no run_id
    field" — in both cases the file carries no run identity that could be
    silently overwritten.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(payload, dict):
        run_id = payload.get("run_id")
        return run_id if isinstance(run_id, str) else None
    return None


def guard_overwrite(path, run_id):
    """Refuse to overwrite an artefact that belongs to a **different** run.

    Parameters
    ----------
    path:
        target artefact path.
    run_id:
        the ``run_id`` that is about to be written.

    Returns
    -------
    bool
        ``True`` when writing is allowed.

    Raises
    ------
    SystemExit
        when the target exists and carries another ``run_id``.
    """
    target = Path(path)
    if not target.exists():
        return True
    other = artifact_run_id(target)
    if other is None or other == run_id:
        return True
    raise SystemExit(
        "refusing to overwrite {} (run_id={!r}) with the analysis of {!r}: "
        "the path is derived from the family name, not from the run. "
        "Write to a new file instead (--out <path>).".format(
            target.name, other, run_id))
