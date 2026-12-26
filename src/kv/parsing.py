"""Tool-call output parsing for the P5c grid (Track B / P5b-2 stage C). Stdlib-only.

Kept out of ``src/kv/harness.py`` on purpose: parsing is pure text handling, so it
must be unit-testable without torch (the first smoke run failed with a
``NameError`` inside this very code path — see
``audit/P5B2_GRID_SMOKE_20261018.md``).

Frozen metrics (``docs/P5_SPEC.md`` §6.1, ``docs/P5B_SPEC.md`` §6): ``parse_ok``,
``parsed_name``, ``name_precision``, ``args_recall``, ``ok_json`` and the
secondary ``first_error_pos``.
"""

import json
import re

from probes.args import args_recall
from probes.names import name_precision

__all__ = ["parse_call", "score_output", "TOOL_CALL_RE"]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _balanced_json(text, start):
    """Decode one JSON value at ``start``; returns ``(obj, error_pos)``."""
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(text[start:])
        return obj, None
    except ValueError as exc:
        return None, getattr(exc, "pos", 0) + start


def parse_call(text):
    """Extract the tool-call object; returns ``(obj, parse_ok, first_error_pos)``.

    ``<tool_call>`` blocks are preferred (Hermes protocol, the frozen Track A
    format); otherwise the first balanced JSON object wins (same fallback as the
    frozen runs). ``first_error_pos`` is the character index of the first
    character that makes the payload non-parseable
    (``json.JSONDecodeError.pos``): for a ``<tool_call>`` block the error inside
    the block, otherwise the error of the first ``{`` candidate; ``None`` when a
    JSON object was found or when the text contains no ``{`` at all.
    """
    if not isinstance(text, str) or not text:
        return None, False, None
    m = TOOL_CALL_RE.search(text)
    if m:
        obj, err = _balanced_json(m.group(1), 0)
        if isinstance(obj, dict):
            return obj, True, None
        return None, False, (err + m.start(1)) if err is not None else None
    first_err = None
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        obj, err = _balanced_json(text, start)
        if isinstance(obj, dict):
            return obj, True, None
        if first_err is None:
            first_err = err
    return None, False, first_err


def score_output(text, gold_tool):
    """Frozen metrics for one free-generation output (§6.1)."""
    obj, parse_ok, first_error_pos = parse_call(text)
    name = obj.get("name") if isinstance(obj, dict) else None
    args = obj.get("arguments") if isinstance(obj, dict) else None
    args = args if isinstance(args, dict) else {}
    required = list((gold_tool.get("parameters", {}) or {}).get("required", []) or [])
    precision = name_precision(name, gold_tool["name"])
    recall = args_recall(required, args)
    return {"parse_ok": parse_ok, "parsed_name": name,
            "name_precision": precision, "args_recall": recall,
            "first_error_pos": first_error_pos,
            "ok_json": bool(parse_ok and precision == 1.0 and recall == 1.0)}
