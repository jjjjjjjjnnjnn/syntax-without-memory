"""Minimal JSON-Schema validation for tool-call arguments (P6-A, stdlib only).

Why this module exists
-----------------------
The frozen endpoint ``protocol_ok`` (``docs/P5_SPEC.md`` §6.1) requires
*parseable JSON ∧ gold name ∧ all required arguments*.  The external review
(2026-10-22) criticised that this is "not a full schema validation" (no
type / enum / nested / additional-properties checks).

P6 re-checks that criticism **on the data** and turns it into a *stronger
claim*: every call that was counted as ``protocol_ok`` is additionally checked
against the tool's own JSON-Schema fragment.  The result (0 deviations over
2427 rows) is only meaningful if the check is implemented independently of the
frozen metric — hence this module.

Scope (deliberately small, no third-party dependency)
------------------------------------------------------
Supported keywords of the tool schemas in ``data/gold/p5_tools.json``:

* ``type`` (``string`` / ``integer`` / ``number`` / ``boolean`` / ``array`` /
  ``object``; also a list of types),
* ``enum``,
* ``properties`` (recursive),
* ``items`` (for arrays),
* ``required`` (for objects).

Deliberate **stricter-than-JSON-Schema** rule (P6-L4 definition, see
``docs/P6_SPEC.md`` §1): argument keys that are **not** declared in
``properties`` are treated as violations (``forbid_extra=True``).  Plain JSON
Schema would allow them by default; the P6 endpoint "Protokoll = schema-valider
Aufruf" is meant to be the *tight* reading, so the difference is explicit and
switchable.

Booleans are **not** integers/numbers (JSON Schema semantics); ``None`` is
**not** a valid value for any of the supported types.

All functions are pure and unit-testable without torch.
"""

__all__ = [
    "SUPPORTED_TYPES",
    "type_matches",
    "validate_value",
    "validate_arguments",
    "validate_call",
]

#: the JSON types this validator understands
SUPPORTED_TYPES = ("string", "integer", "number", "boolean", "array", "object")

#: reasons returned by the validators (stable strings, used in artefacts)
REASON_MISSING = "missing_required"
REASON_TYPE = "type_mismatch"
REASON_ENUM = "enum_violation"
REASON_EXTRA = "unexpected_key"
REASON_NOT_OBJECT = "arguments_not_object"


def _types_of(spec):
    """Return the list of accepted JSON types for ``spec`` (``None`` ⇒ any)."""
    declared = spec.get("type")
    if declared is None:
        return None
    if isinstance(declared, str):
        return (declared,)
    if isinstance(declared, (list, tuple)):
        return tuple(declared)
    return None


def type_matches(value, spec):
    """True iff ``value`` conforms to the ``type`` keyword of ``spec``."""
    types = _types_of(spec)
    if types is None:
        return True
    for name in types:
        if name == "string":
            if isinstance(value, str):
                return True
        elif name == "boolean":
            if isinstance(value, bool):
                return True
        elif name == "integer":
            if isinstance(value, int) and not isinstance(value, bool):
                return True
        elif name == "number":
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return True
        elif name == "array":
            if isinstance(value, list):
                return True
        elif name == "object":
            if isinstance(value, dict):
                return True
    return False


def validate_value(value, spec):
    """Validate one value against ``spec``.

    Returns ``(ok, reason)``; ``reason`` is ``""`` when ``ok`` is true.
    Checks ``type`` → ``enum`` → nested structure (object properties, array
    items).  The first violation wins, in that order, so the reason is
    deterministic.
    """
    spec = spec or {}
    if not type_matches(value, spec):
        return False, REASON_TYPE
    enum = spec.get("enum")
    if isinstance(enum, (list, tuple)) and not any(value == e and type(value) is type(e) for e in enum):
        return False, REASON_ENUM
    if isinstance(value, dict):
        nested = spec.get("properties") or {}
        for key, sub in nested.items():
            if key in value:
                ok, reason = validate_value(value[key], sub)
                if not ok:
                    return False, reason
    if isinstance(value, list):
        items = spec.get("items")
        if isinstance(items, dict):
            for element in value:
                ok, reason = validate_value(element, items)
                if not ok:
                    return False, reason
    return True, ""


def validate_arguments(arguments, schema, forbid_extra=True):
    """Validate a tool-call ``arguments`` mapping against the tool ``schema``.

    ``schema`` is the ``parameters`` fragment of the tool definition
    (``{"type": "object", "properties": {...}, "required": [...]}``).

    Checks (in order): required keys present → declared properties type/enum/
    nested valid → (optionally) no undeclared keys.

    Returns ``(ok, reason)`` with a stable reason string.
    """
    schema = schema or {}
    if not isinstance(arguments, dict):
        return False, REASON_NOT_OBJECT
    properties = schema.get("properties") or {}
    for key in (schema.get("required") or []):
        if key not in arguments:
            return False, REASON_MISSING
    for key, value in arguments.items():
        sub = properties.get(key)
        if sub is None:
            if forbid_extra:
                return False, REASON_EXTRA
            continue
        ok, reason = validate_value(value, sub)
        if not ok:
            return False, reason
    return True, ""


def validate_call(parsed_call, schema, forbid_extra=True):
    """Validate a parsed tool call (dict with ``name``/``arguments``).

    ``parsed_call`` may be ``None`` (unparseable output) → ``(False, reason)``.
    The call's own ``name`` is **not** checked here (that is the endpoint
    ``addressing_parsed``); only the argument payload is schema-checked.
    """
    if not isinstance(parsed_call, dict):
        return False, REASON_NOT_OBJECT
    arguments = parsed_call.get("arguments")
    if arguments is None:
        arguments = {}
    return validate_arguments(arguments, schema, forbid_extra=forbid_extra)
