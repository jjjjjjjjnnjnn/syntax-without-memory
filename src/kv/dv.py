"""Three-level dependent variable + named failure buckets (Track B / A7-1).

Why this module exists
----------------------
The first P5c round showed that a single endpoint (`name_precision` / `ok_json`)
**conflates two different failures**:

* **protocol / format failure** — the model names the *right* tool but does not
  emit the frozen machine-readable call (prose, a Python call, ``<tool_call>``
  with wrong keys, a continued JSON schema, ...);
* **addressing failure** — the gold tool name is not in the output at all.

At ``B=128`` the first round measured ``protocol_ok = 0/40`` in *both* model tiers
while the gold name was still present in 38/40 (h3b) and 40/40 (h8b) outputs
(``audit/P5C1_ROUND1_20261019.md`` §3). Reading that as "eviction breaks tool
selection" would therefore be wrong — hence this module makes the distinction a
first-class, testable quantity (Amendment A7-1, ``docs/P5_SPEC.md`` §16.15).

Levels (all derived from the frozen SSOT row, **no** SSOT schema change):

* ``protocol_ok``      — the SSOT ``ok_json`` (parse ∧ gold name ∧ all required args);
* ``addressing_ok``    — the gold tool name appears **anywhere** in the output text
  (textual indicator: "did the model have/know the tool at all?");
* ``addressing_parsed``— the *parsed* call names the gold tool (SSOT ``name_precision``);
* ``content_ok``       — SSOT ``args_recall == 1`` (right tool, complete arguments).

Named buckets (mutually exclusive, first match wins) implement the coarse
BFCL-style decomposition named in A7-1. Stdlib-only, so the classification is
unit-testable without torch.

P6 levels (**L1-L5**, ``docs/P6_SPEC.md`` §1) — the frozen levels above are
re-used unchanged, the strict variants are *added*:

* **L1** ``textual_trace``      — same information as ``addressing_ok`` (alias,
  named for the L1-L5 scheme);
* **L2** ``addressing_parsed``  — name in the **call slot**;
* **L3** ``protocol_ok``        — parse ∧ name ∧ all required arguments;
* **L4** ``protocol_ok_strict`` — L3 ∧ **full JSON-Schema validity** of the
  arguments (types, enum, nested objects/arrays, no undeclared keys);
* **L5** ``content_ok_strict``  — all required arguments **and** all values
  type-conform;
* auxiliary ``tool_knowledge_trace`` — L1 ∧ at least one **required argument
  name** occurs in the text (⇒ the textual trace carries *tool knowledge*,
  not a schema echo).

The strict levels need the tool schema, therefore :func:`classify` accepts an
optional ``schemas`` mapping.  **Without** it the strict levels are ``None``
("unknown") — never silently ``False`` — so old call sites stay valid.
"""

__all__ = ["LEVELS", "P6_LEVELS", "BUCKETS", "classify", "summarize_rows",
           "is_schema_continuation", "UNKNOWN_BUCKET", "load_tool_schemas"]

import json
import re
from pathlib import Path

from src.kv import jsonschema as js_mod

#: the four frozen levels (P5/A7-1)
LEVELS = ("protocol_ok", "addressing_ok", "addressing_parsed", "content_ok")

#: the P6 level scheme L1-L5 (``docs/P6_SPEC.md`` §1)
P6_LEVELS = ("textual_trace", "addressing_parsed", "protocol_ok",
             "protocol_ok_strict", "content_ok_strict")

#: the five mutually exclusive outcome buckets, in classification priority order
BUCKETS = ("ok", "protocol_violation", "wrong_name", "param_fail",
           "unparseable_or_no_call")
#: rows without any output text carry no evidence at all; they are reported
#: separately and excluded from every denominator (never counted as failures)
UNKNOWN_BUCKET = "unknown"
LEVELS = ("protocol_ok", "addressing_ok", "addressing_parsed", "content_ok")

#: Output pattern of the "schema-continuation" failure mode (P5C1 §4):
#: the model continues the tool-schema text (``name: description Parameters: …``)
#: instead of emitting a call. **EXPLORATORY, not part of the frozen A7-1 DV**:
#: the rule was written from the round-1 examples to make the 12/40 vs 1/40
#: count recomputable; it must not be treated as a pre-registered endpoint.
SCHEMA_CONT_RE = re.compile(r"^[a-z_][a-z0-9_]*:\s")


def is_schema_continuation(text):
    """True iff ``text`` starts like a continued tool schema (exploratory)."""
    if not isinstance(text, str):
        return False
    return bool(SCHEMA_CONT_RE.match(text.strip()))


def _name_in_text(gold_name, text):
    """True iff the gold tool name occurs verbatim in the output text."""
    return bool(gold_name) and isinstance(text, str) and gold_name in text


def load_tool_schemas(path=None):
    """Load the tool schemas of ``data/gold/p5_tools.json``.

    Returns a mapping ``{tool_name: tool_definition}``.  The file is the
    **frozen** P5b-1 distractor toolset (sha256 ``E317C548…``); the P6 strict
    check uses it read-only.  A missing file yields an empty mapping (the
    strict levels then stay "unknown" instead of failing).
    """
    if path is None:
        path = (Path(__file__).resolve().parents[2] / "data" / "gold" / "p5_tools.json")
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    tools = payload.get("tools", payload) if isinstance(payload, dict) else payload
    return {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}


def _tool_schema(schemas, gold):
    """Return the ``parameters`` fragment of the gold tool (``None`` if unknown)."""
    if not schemas or not gold:
        return None
    tool = schemas.get(gold)
    if not tool:
        return None
    return tool.get("parameters") or {}


def _required_names(schema):
    """The required argument names of a tool schema (list, may be empty)."""
    if not schema:
        return []
    return list(schema.get("required") or [])


def classify(row, schemas=None):
    """Derive the levels + the named bucket for one SSOT row (pure function).

    ``row`` must carry ``gold_tool``, ``output_text`` and the frozen score fields
    (``ok_json``, ``name_precision``, ``args_recall``, ``parse_ok``,
    ``parsed_name``). Rows with a missing ``output_text`` are treated as
    "no evidence" and are **not** silently counted as addressing failures: the
    textual indicator is reported as ``None`` (unknown) in that case.

    ``schemas`` (optional, P6) is a mapping ``{tool_name: tool_definition}``
    (see :func:`load_tool_schemas`).  With it, the strict levels
    ``protocol_ok_strict`` (L4) / ``content_ok_strict`` (L5) and the auxiliary
    ``tool_knowledge_trace`` are computed; **without** it they are ``None``
    ("unknown").  The frozen keys never change their meaning.
    """
    text = row.get("output_text")
    gold = row.get("gold_tool") or ""
    ok_json = bool(row.get("ok_json"))
    parsed_name = row.get("parsed_name")
    name_precision = row.get("name_precision")
    args_recall = row.get("args_recall")
    parse_ok = bool(row.get("parse_ok"))

    addressing_ok = None if text is None else _name_in_text(gold, text)
    addressing_parsed = (name_precision == 1.0)

    if ok_json:
        bucket = "ok"
    elif text is None:
        # No output text at all (e.g. a hypothetical row without any generation):
        # no evidence, never a failure. Handled separately by summarize_rows.
        bucket = UNKNOWN_BUCKET
    elif addressing_ok is False:
        # the gold tool never appears: either a different name was emitted ...
        bucket = ("wrong_name" if (parse_ok and parsed_name)
                  else "unparseable_or_no_call")
    elif addressing_ok is True and not addressing_parsed:
        # gold name present in the text but no conforming call object
        bucket = "protocol_violation"
    elif addressing_parsed and not ok_json:
        # conforming call for the right tool, but required arguments missing
        bucket = "param_fail"
    else:
        bucket = "unparseable_or_no_call"

    derived = {
        "protocol_ok": ok_json,
        "addressing_ok": addressing_ok,
        "addressing_parsed": addressing_parsed,
        "content_ok": (args_recall == 1.0) if args_recall is not None else None,
        "bucket": bucket,
        # --- P6 (L1-L5) -------------------------------------------------
        "textual_trace": addressing_ok,
        "protocol_ok_strict": None,
        "protocol_ok_strict_required": None,
        "protocol_ok_tagged": None,
        "content_ok_strict": None,
        "tool_knowledge_trace": None,
        "strict_status": "no_schema",
    }

    schema = _tool_schema(schemas, gold)
    if schema is not None:
        parsed_obj = None
        if parse_ok and isinstance(parsed_name, str):
            # the parsed call object is not stored in the SSOT; the strict check
            # therefore works on the *re-parsed* output text (same parser as
            # src/kv/parsing.py) — see _reparse_call below.
            parsed_obj = _reparse_call(text)
        # L3t: the *tagged* Hermes call — the frozen endpoint L3 accepts a bare
        # JSON object as well (parse fallback), so the protocol surface has
        # three components: tag, name, arguments.  Computed only in P6 runs
        # (schemas present) to keep the frozen analysis path untouched.
        derived["protocol_ok_tagged"] = bool(_tagged_call_ok(text, gold, args_recall))
        if parsed_obj is None:
            # No call object could be re-parsed.  If the frozen endpoint says
            # "ok", this is a *parse inconsistency* (measurement-time parser vs.
            # re-parse) and must be reported separately — NOT counted as a
            # schema failure.
            if ok_json:
                derived["strict_status"] = "parse_inconsistent"
                args_ok = False
                strict = False
            else:
                derived["strict_status"] = "strict_fail"
                args_ok = False
                strict = False
        else:
            args_ok, _reason = js_mod.validate_call(parsed_obj, schema,
                                                     forbid_extra=True)
            strict = bool(parsed_obj.get("name") == gold and args_ok)
            derived["strict_status"] = "strict_ok" if strict else "strict_fail"
        derived["protocol_ok_strict"] = bool(strict and ok_json)
        # L4a: only the **required** arguments are type/enum-checked; optional or
        # undeclared keys are ignored.  On the frozen P5 corpus both variants
        # coincide, because the corpus placeholders violate *required* typed
        # parameters (see audit/P6_REVIEW_RESPONSE_20261022.md, P6-E1).
        if parsed_obj is None:
            required_ok = False
        else:
            # D30 (2026-11-07): ``arguments`` can be a **string** when the
            # model degenerates (a parseable envelope whose payload is a Python
            # dict literal).  The schema check above already rejects it; the
            # required-argument check must not crash on it (an unhashable /
            # non-mapping payload has no named parameters).
            raw_args = parsed_obj.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            required_ok = js_mod.validate_arguments(
                {k: v for k, v in args.items()
                 if k in _required_names(schema)},
                {"type": "object",
                 "properties": (schema.get("properties") or {}),
                 "required": _required_names(schema)},
                forbid_extra=False)[0]
        derived["protocol_ok_strict_required"] = bool(required_ok and ok_json)
        # P8-Fix: L5 content_ok_strict strictly requires L4 protocol_ok_strict.
        # An un-enveloped or malformed call cannot be a semantically executable tool call.
        derived["content_ok_strict"] = bool(
            derived["protocol_ok_strict"] and (args_recall == 1.0) and args_ok
        ) if args_recall is not None else None

        # P8 decoupled metrics (docs/P8_SPEC.md §1): W, P, T, S, V, E
        derived["metric_W_word_trace"] = derived["textual_trace"]
        derived["metric_P_protocol"] = derived["protocol_ok"]
        derived["metric_T_tool"] = bool(derived["protocol_ok"] and (parsed_obj.get("name") == gold)) if parsed_obj else False
        derived["metric_S_schema"] = bool(derived["protocol_ok"] and args_ok) if parsed_obj else False
        derived["metric_V_value"] = bool(derived["protocol_ok"] and (args_recall == 1.0) and args_ok) if (parsed_obj and args_recall is not None) else False
        derived["metric_E_executable"] = derived["content_ok_strict"]
        if text is None:
            derived["tool_knowledge_trace"] = None
        else:
            required = _required_names(schema)
            has_name = _name_in_text(gold, text)
            has_arg = any(name in text for name in required)
            derived["tool_knowledge_trace"] = bool(has_name and has_arg)
    return derived


def _reparse_call(text):
    """Re-parse the tool call from ``output_text`` (best effort, cached parse).

    The SSOT stores the *derived* fields (``parse_ok``, ``parsed_name``,
    ``args_recall``) but not the parsed object, so the strict schema check has
    to re-parse the text with the **same** parser as the measurement
    (``src/kv/parsing.py``).  Imported lazily to keep this module importable
    without the measurement stack.
    """
    if not isinstance(text, str) or not text:
        return None
    try:
        from src.kv.parsing import parse_call
    except Exception:  # pragma: no cover - defensive, keeps dv.py standalone
        return None
    obj, _ok, _pos = parse_call(text)
    return obj if isinstance(obj, dict) else None


def _tagged_call_ok(text, gold, args_recall):
    """True iff a **tagged** ``<tool_call>`` block names the gold tool and
    carries all required arguments.

    The frozen endpoint L3 (``protocol_ok``) accepts a *bare* JSON object too
    (the parser's fallback), so the Hermes surface has three components
    (tag, name, arguments).  This helper isolates the tag.
    """
    if not isinstance(text, str) or not text:
        return False
    try:
        from src.kv.parsing import TOOL_CALL_RE, parse_call
    except Exception:  # pragma: no cover - defensive
        return False
    if not TOOL_CALL_RE.search(text):
        return False
    obj, ok, _pos = parse_call(text)
    if not ok or not isinstance(obj, dict):
        return False
    if obj.get("name") != gold:
        return False
    return args_recall == 1.0


def summarize_rows(rows, schemas=None):
    """Aggregate :func:`classify` over rows; returns a JSON-friendly dict.

    ``addressing_ok``/``content_ok`` may be ``None`` (unknown); those rows are
    excluded from the respective *rate* denominators and reported separately as
    ``n_addressing_unknown`` — ``None`` is never counted as a failure.

    ``schemas`` (optional, P6) enables the strict levels L4/L5 and the
    ``tool_knowledge_trace`` counter; without it those keys stay ``None`` and
    are **not** counted (unknown ≠ failure).
    """
    out = {"n": 0, "buckets": {b: 0 for b in BUCKETS},
           "unknown": 0,
           "protocol_ok": 0, "addressing_ok": 0, "addressing_parsed": 0,
           "content_ok": 0, "n_addressing_unknown": 0, "n_content_unknown": 0,
           "protocol_ok_strict": 0, "content_ok_strict": 0,
           "tool_knowledge_trace": 0,
           "n_strict_unknown": 0, "n_trace_unknown": 0,
           "strict_status": {}}
    for row in rows:
        derived = classify(row, schemas=schemas)
        if derived["bucket"] == UNKNOWN_BUCKET:
            out["unknown"] += 1
            continue
        out["n"] += 1
        out["buckets"][derived["bucket"]] += 1
        out["protocol_ok"] += int(derived["protocol_ok"])
        out["addressing_parsed"] += int(derived["addressing_parsed"])
        if derived["addressing_ok"] is None:
            out["n_addressing_unknown"] += 1
        else:
            out["addressing_ok"] += int(derived["addressing_ok"])
        if derived["content_ok"] is None:
            out["n_content_unknown"] += 1
        else:
            out["content_ok"] += int(derived["content_ok"])
        if derived["protocol_ok_strict"] is None:
            out["n_strict_unknown"] += 1
        else:
            out["protocol_ok_strict"] += int(derived["protocol_ok_strict"])
            out["content_ok_strict"] += int(bool(derived["content_ok_strict"]))
        status = derived.get("strict_status") or "no_schema"
        out["strict_status"][status] = out["strict_status"].get(status, 0) + 1
        if derived["tool_knowledge_trace"] is None:
            out["n_trace_unknown"] += 1
        else:
            out["tool_knowledge_trace"] += int(derived["tool_knowledge_trace"])
    n = out["n"] or 1
    out["rate_protocol_ok"] = round(out["protocol_ok"] / n, 4)
    out["rate_addressing_ok"] = round(
        out["addressing_ok"] / max(1, out["n"] - out["n_addressing_unknown"]), 4)
    out["rate_addressing_parsed"] = round(out["addressing_parsed"] / n, 4)
    out["rate_content_ok"] = round(
        out["content_ok"] / max(1, out["n"] - out["n_content_unknown"]), 4)
    strict_n = max(1, out["n"] - out["n_strict_unknown"])
    out["rate_protocol_ok_strict"] = round(out["protocol_ok_strict"] / strict_n, 4)
    out["rate_content_ok_strict"] = round(out["content_ok_strict"] / strict_n, 4)
    trace_n = max(1, out["n"] - out["n_trace_unknown"])
    out["rate_tool_knowledge_trace"] = round(
        out["tool_knowledge_trace"] / trace_n, 4)
    return out
