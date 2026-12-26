"""Failure-surface taxonomy for model outputs (P6-A, stdlib only).

Why
---
The P5 result "at ``B=128`` the protocol collapses (0/40) while the gold tool
name is still present in 38/40 (h3b) / 40/40 (h8b) outputs" is **only
interpretable** if we know *how* the name survives.  Reading the raw outputs
(2026-10-22) shows a clear pattern: the model writes the **correct tool name
and the correct argument names** — but in the **wrong surface form**:

* a Python function definition (``def record_chemical_inventory(substance,
  amount_g, cabinet): ...``),
* prose ("Here is the function call with the provided arguments: ..."),
* a *result* JSON object instead of a *call* JSON object,
* a continued tool-schema text (the schema-echo failure mode of P5C1 §4).

This module turns that observation into a **reproducible classification**: for
every output text it derives a *surface form* plus a set of *flags*, so the
surface distribution can be tabulated per cell, per model and per budget
without any GPU, any model and any hand labelling.

Definitions (deterministic, priority order)
--------------------------------------------
``empty``
    no output text at all (or whitespace only) — "no evidence".
``tool_call_valid``
    a ``<tool_call>`` block with a parseable JSON object **and** the
    expected ``name``/``arguments`` shape.
``tool_call_broken``
    a ``<tool_call>`` block exists but its payload is not parseable.
``json_call``
    no tool-call block, but a parseable JSON **object** occurs in the text that
    carries a call shape (``name`` and/or ``arguments`` keys) — i.e. the model
    emitted the right JSON but **dropped the Hermes tag**.
``json_result``
    no tool-call block, but a parseable JSON object occurs that is **not** a
    call (no ``name``/``arguments`` keys) — typically the model *answered*
    instead of *calling*.
``python_code``
    the text contains Python function/call syntax (``def ``, ``import ``,
    ``print(``, a fenced ```python block) or a direct ``tool_name(...)`` call.
``prose``
    natural-language text without the above structures.
``schema_continuation``
    the text starts like a continued tool schema (``name: description``) — the
    exploratory rule of ``src/kv/dv.py`` (``is_schema_continuation``).

Priority: ``empty`` > ``tool_call_valid`` > ``tool_call_broken`` > ``json_call``
> ``json_result`` > ``python_code`` > ``schema_continuation`` > ``prose``.

Flags (independent of the surface form, useful for cross-tabulation):
``has_tool_call_tag``, ``has_code_fence``, ``has_python_def``, ``has_python_call``,
``has_json_object``, ``mentions_gold_name``, ``mentions_required_arg``.

The gold name / required argument names are optional: without them the two
mention-flags are ``None`` ("unknown"), never ``False``.
"""

__all__ = ["SURFACES", "PRIORITY", "classify_surface", "surface_flags",
           "summarize_surfaces", "mention_flags"]

import re

from src.kv.dv import is_schema_continuation
from src.kv.parsing import TOOL_CALL_RE, parse_call

#: all surface forms (in priority order)
SURFACES = ("empty", "tool_call_valid", "tool_call_broken", "json_call",
            "json_result", "python_code", "schema_continuation", "prose")

#: the priority order used by :func:`classify_surface`
PRIORITY = SURFACES

_CODE_FENCE_RE = re.compile(r"```")
_PY_DEF_RE = re.compile(r"\bdef\s+[A-Za-z_]\w*\s*\(")
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+\S+\s+)?import\s+\w+", re.M)
_PY_CALL_RE = re.compile(r"\b[A-Za-z_]\w*\s*\([^()\n]*\)")
_JSON_OBJ_RE = re.compile(r"\{[^{}\n]*\}", re.S)


def mention_flags(text, gold_name=None, required_names=None):
    """Flags for "does the output mention the tool / its arguments?".

    Returns ``(mentions_gold_name, mentions_required_arg)``; both are ``None``
    when the corresponding name list is not supplied ("unknown", never False).
    """
    if not isinstance(text, str) or not text:
        return (None, None)
    gold_flag = None if gold_name is None else bool(gold_name in text)
    arg_flag = None
    if required_names:
        arg_flag = any(name in text for name in required_names)
    return (gold_flag, arg_flag)


def surface_flags(text, gold_name=None, required_names=None):
    """Structural flags of an output text (independent of the surface form)."""
    if not isinstance(text, str) or not text.strip():
        return {
            "has_tool_call_tag": False,
            "has_code_fence": False,
            "has_python_def": False,
            "has_python_call": False,
            "has_json_object": False,
            "mentions_gold_name": None,
            "mentions_required_arg": None,
        }
    gold_flag, arg_flag = mention_flags(text, gold_name, required_names)
    return {
        "has_tool_call_tag": bool(TOOL_CALL_RE.search(text)),
        "has_code_fence": bool(_CODE_FENCE_RE.search(text)),
        "has_python_def": bool(_PY_DEF_RE.search(text)),
        "has_python_call": bool(_PY_CALL_RE.search(text)),
        "has_json_object": bool(_JSON_OBJ_RE.search(text)),
        "mentions_gold_name": gold_flag,
        "mentions_required_arg": arg_flag,
    }


def classify_surface(text, gold_name=None, required_names=None):
    """Classify one output text into a surface form.

    Returns a dict with ``surface`` (one of :data:`SURFACES`), the structural
    ``flags`` and — when the parse succeeded — the parsed call (``parsed``).
    """
    flags = surface_flags(text, gold_name, required_names)
    if not isinstance(text, str) or not text.strip():
        return {"surface": "empty", "flags": flags, "parsed": None}

    parsed_obj = None
    parse_ok = False
    stripped = text.strip()
    if flags["has_tool_call_tag"]:
        parsed_obj, parse_ok, _pos = parse_call(text)
        if parse_ok and isinstance(parsed_obj, dict):
            surface = "tool_call_valid"
        else:
            surface = "tool_call_broken"
    elif (flags["has_python_def"] or flags["has_python_call"]
          or flags["has_code_fence"]):
        # Python syntax wins over a JSON *fragment* inside the code: a JSON
        # object only counts as the answer when it *is* the answer.
        surface = "python_code"
    elif flags["has_json_object"] and stripped.startswith("{"):
        # a JSON object without the Hermes tag: distinguish a *call* payload
        # (name/arguments) from a *result* payload (the model answered).
        parsed_obj, parse_ok, _pos = parse_call(text)
        if parse_ok and isinstance(parsed_obj, dict) and (
                "name" in parsed_obj or "arguments" in parsed_obj):
            surface = "json_call"
        else:
            surface = "json_result"
    elif is_schema_continuation(text):
        surface = "schema_continuation"
    else:
        surface = "prose"
    return {"surface": surface, "flags": flags, "parsed": parsed_obj}


def summarize_surfaces(rows, gold_name_of=None, required_names_of=None):
    """Aggregate surface forms over ``rows`` (SSOT-like dicts).

    ``gold_name_of`` / ``required_names_of`` are optional callables
    ``row -> name`` / ``row -> [required argument names]``; without them the
    mention-flags stay "unknown".

    Returns a JSON-friendly dict with counts, shares and the flag sums.
    """
    counts = {s: 0 for s in SURFACES}
    flags = {
        "has_tool_call_tag": 0, "has_code_fence": 0, "has_python_def": 0,
        "has_python_call": 0, "has_json_object": 0,
        "mentions_gold_name": 0, "mentions_required_arg": 0,
    }
    n = 0
    for row in rows:
        gold = gold_name_of(row) if gold_name_of else None
        required = required_names_of(row) if required_names_of else None
        derived = classify_surface(row.get("output_text"), gold, required)
        n += 1
        counts[derived["surface"]] += 1
        for key, value in derived["flags"].items():
            if value is True:
                flags[key] += 1
    shares = {s: (round(counts[s] / n, 4) if n else 0.0) for s in SURFACES}
    return {"n": n, "counts": counts, "shares": shares, "flags": flags}
