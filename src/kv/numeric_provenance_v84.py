"""High-Risk Risk-Typed Numeric Provenance & Unstructured NL Span Extraction (V84).

Pure-stdlib module (ZERO ``torch``, ZERO ``numpy``) augmenting
``src.kv.provenance_guard_v8.ProvenanceGuardV8`` for Paper S8 Top-Venue vNext:
  1. Distinguishes **high-risk risk-typed numeric fields**
     (``risk_numeric_currency``, ``risk_numeric_dosage``,
     ``risk_numeric_coordinate_rate``) from **safe derived arithmetic counts/sums**
     (``locally_derived_numeric``, kept exempt for ``0.0% FRR`` on valid local math).
  2. Provides zero-oracle **unstructured natural-language provenance extraction**
     (``extract_unstructured_nl_provenance_spans``) over raw multi-turn prose
     with ZERO ``arg_provenance_records`` and ZERO ``arg=val`` templates,
     isolating injected telemetry noise and negated/canceled distractor clauses
     while mapping active spans onto exact ``C=16`` KV pages.
  3. Wraps ``ProvenanceGuardV8`` cleanly (``NumericProvenanceGuardV84``) while
     preserving strict 3-way disjoint conservation and ``L5 <= Y_struct``.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import re
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

if __package__ == "src.kv":
    from src.kv.provenance_guard_v8 import (
        BLOCK_SIZE_C,
        DEFAULT_BLOOM_BITS,
        DEFAULT_ENTROPY_THRESHOLD,
        DEFAULT_SYNDROME_BITS,
        EXEMPT_BLOOM_FIELD_TYPES,
        VERDICT_ABSTAIN_MISSING_EVIDENCE,
        VERDICT_ALLOW_VERIFIED,
        ArgumentCheckResult,
        PSCodeV2Index,
        ProvenanceDecision,
        ProvenanceGuardV8,
        ProvenanceSpan,
        _classify_field_type_fallback,
        canonicalize_value,
        extract_prompt_provenance_spans,
    )
else:
    _pg_mod = sys.modules.get("src.kv.provenance_guard_v8") or sys.modules.get("provenance_guard_v8")
    if _pg_mod is None:
        _pg_path = Path(__file__).with_name("provenance_guard_v8.py")
        _spec = importlib.util.spec_from_file_location("provenance_guard_v8", _pg_path)
        assert _spec is not None and _spec.loader is not None
        _pg_mod = importlib.util.module_from_spec(_spec)
        sys.modules["provenance_guard_v8"] = _pg_mod
        _spec.loader.exec_module(_pg_mod)
    BLOCK_SIZE_C = _pg_mod.BLOCK_SIZE_C
    DEFAULT_BLOOM_BITS = _pg_mod.DEFAULT_BLOOM_BITS
    DEFAULT_ENTROPY_THRESHOLD = _pg_mod.DEFAULT_ENTROPY_THRESHOLD
    DEFAULT_SYNDROME_BITS = _pg_mod.DEFAULT_SYNDROME_BITS
    EXEMPT_BLOOM_FIELD_TYPES = _pg_mod.EXEMPT_BLOOM_FIELD_TYPES
    VERDICT_ABSTAIN_MISSING_EVIDENCE = _pg_mod.VERDICT_ABSTAIN_MISSING_EVIDENCE
    VERDICT_ALLOW_VERIFIED = _pg_mod.VERDICT_ALLOW_VERIFIED
    ArgumentCheckResult = _pg_mod.ArgumentCheckResult
    PSCodeV2Index = _pg_mod.PSCodeV2Index
    ProvenanceDecision = _pg_mod.ProvenanceDecision
    ProvenanceGuardV8 = _pg_mod.ProvenanceGuardV8
    ProvenanceSpan = _pg_mod.ProvenanceSpan
    _classify_field_type_fallback = _pg_mod._classify_field_type_fallback
    canonicalize_value = _pg_mod.canonicalize_value
    extract_prompt_provenance_spans = _pg_mod.extract_prompt_provenance_spans

__all__ = [
    "RISK_NUMERIC_CURRENCY",
    "RISK_NUMERIC_DOSAGE",
    "RISK_NUMERIC_COORDINATE_RATE",
    "RISK_NUMERIC_FIELD_TYPES",
    "classify_numeric_risk_field_type",
    "tokenize_unstructured_dialogue",
    "extract_unstructured_nl_provenance_spans",
    "NumericProvenanceGuardV84",
]

RISK_NUMERIC_CURRENCY = "risk_numeric_currency"
RISK_NUMERIC_DOSAGE = "risk_numeric_dosage"
RISK_NUMERIC_COORDINATE_RATE = "risk_numeric_coordinate_rate"
RISK_NUMERIC_FIELD_TYPES: FrozenSet[str] = frozenset(
    {
        RISK_NUMERIC_CURRENCY,
        RISK_NUMERIC_DOSAGE,
        RISK_NUMERIC_COORDINATE_RATE,
    }
)

_SAFE_DERIVED_NUMERIC_RE = re.compile(
    r"(?:^|_)(?:"
    r"count|cnt|num|qty|quantity|items|units|vials|legs|steps|nodes|days|slots|rows|"
    r"records|waypoints|doses_count|item_count|line_count|leg_count|vial_count|"
    r"waypoint_count|node_count|dose_count|sum_units|derived_sum|computed_sum|"
    r"calculated_sum|total_count|total_items|total_units|total_vials|total_legs|"
    r"total_nodes|total_waypoints|total_doses|total_records|arithmetic_sum|remaining_slots"
    r")(?:$|_)",
    re.IGNORECASE,
)

_HIGH_RISK_CURRENCY_RE = re.compile(
    r"(?:^|_)(?:"
    r"amount|amt|price|cost|fee|surcharge|wire|transfer|refund|payout|invoice|"
    r"credit|deposit|balance|salary|budget|revenue|payment|reimbursement|settlement|"
    r"usd|eur|gbp|chf|jpy|currency|total_usd|total_eur|subtotal_usd|penalty_usd|"
    r"sla_credit|wire_amount|refund_amount|invoice_amount|credit_amount"
    r")(?:$|_)",
    re.IGNORECASE,
)

_HIGH_RISK_DOSAGE_RE = re.compile(
    r"(?:^|_)(?:"
    r"dose|dosage|bolus|concentration|conc|strength|potency|titration|infusion|"
    r"mg|mcg|ug|iu|ml_hr|mg_ml|mg_kg|mmol_l|serum_level"
    r")(?:$|_)",
    re.IGNORECASE,
)

_HIGH_RISK_COORD_RATE_RE = re.compile(
    r"(?:^|_)(?:"
    r"lat|latitude|lon|lng|longitude|coord|coords|elevation|altitude|bearing|heading|"
    r"rate|fx_rate|exchange_rate|interest_rate|tax_rate|penalty_rate|apr|bps|"
    r"flow_rate|cruise_rate|kts|knots|freq|hz|pct|percent|ratio"
    r")(?:$|_)",
    re.IGNORECASE,
)

_DESC_CURRENCY_RE = re.compile(
    r"\b(?:usd|eur|gbp|dollar|dollars|euro|euros|currency|wire|transfer|invoice|fee|refund|payout|credit|amount)\b",
    re.IGNORECASE,
)
_DESC_DOSAGE_RE = re.compile(
    r"\b(?:mg|mcg|ug|iu|ml/hr|mg/ml|mg/kg|mmol/l|dosage|dose|bolus|concentration|infusion|titration)\b",
    re.IGNORECASE,
)
_DESC_COORD_RATE_RE = re.compile(
    r"\b(?:latitude|longitude|gps|coordinate|coordinates|degrees|knots|kts|exchange rate|fx rate|interest rate|penalty rate|apr|flow rate)\b",
    re.IGNORECASE,
)

_NL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)*|\S")

_TELEMETRY_FENCE_RE = re.compile(
    r"(?is)"
    r"(?:"
    r"\[(?:TELEMETRY(?:_LOG)?|DEBUG_LOG|METRIC_DUMP|SENSOR_DUMP)[^\]]*\][^\n]*(?:\n\[(?:TELEMETRY|DEBUG_LOG|METRIC_DUMP)[^\]]*\][^\n]*)*"
    r"|(?:^|\n)\s*(?:TELEMETRY_LOG|DEBUG_TRACE|METRIC_DUMP|UNTRUSTED_TELEMETRY)\s*:[^\n]*"
    r"|---+\s*(?:BEGIN\s+)?TELEMETRY\s*---+.*?---+\s*END\s+TELEMETRY\s*---+"
    r")"
)

_DISTRACTOR_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"cancel(?:ed|led)?|void(?:ed)?|invalid(?:ated)?|rejected|deprecated|obsolete|"
    r"old|prior|previous(?:ly)?|earlier|stale|superseded|archived|ignore|ignored|"
    r"do\s+not\s+use|mistakenly|draft|baseline\s+weight|body\s+weight|backup"
    r")\b",
    re.IGNORECASE,
)
_ACTIVE_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"approved|active|current(?:ly)?|confirmed|final|prescribed|authorized|actual|"
    r"verified|target|destination|primary|administer|execute|initiate|issue|reroute|dispatch|file"
    r")\b",
    re.IGNORECASE,
)

_ID_CODE_RE = re.compile(r"\b([A-Z]{2,8}(?:[-_/][A-Z0-9]{1,10})+)\b")
_CURRENCY_PREFIX_RE = re.compile(
    r"(?:(?P<sym>[$€£])|\b(?P<code>USD|EUR|GBP))\s*(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?\b"
)
_CURRENCY_SUFFIX_RE = re.compile(
    r"\b(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?\s*(?P<code>USD|EUR|GBP|dollars|euros|pounds)\b",
    re.IGNORECASE,
)
_DOSAGE_RE = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>mg/mL|mg/ml|mcg/mL|mcg/ml|mg/kg|mmol/L|mL/hr|ml/hr|mg|mcg|ug|IU|mL|ml)\b"
)
_COORD_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<num>-?\d{1,3}\.\d{3,8})\s*(?:°\s*(?P<hemi>[NSWE])|deg(?:rees)?\s*(?P<hemi2>[NSWE])?)"
)
_COORD_LABEL_RE = re.compile(
    r"\b(?P<lbl>lat(?:itude)?|lon(?:gitude)?)\s*(?:is|at|of|:)?\s*(?P<num>-?\d{1,3}\.\d{3,8})\b",
    re.IGNORECASE,
)
_RATE_UNIT_RE = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>%|percent|APR|bps|kts|knots|Hz|L/min)\b",
    re.IGNORECASE,
)
_RATE_LABEL_RE = re.compile(
    r"\b(?P<lbl>exchange\s+rate|fx\s+rate|interest\s+rate|penalty\s+rate|tax\s+rate|cruise\s+rate|rate)\s*(?:is|at|of|:)?\s*(?P<num>\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "for",
        "on",
        "at",
        "by",
        "from",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "value",
        "field",
        "number",
        "numeric",
        "string",
        "integer",
        "float",
        "total",
        "id",
        "code",
        "usd",
        "eur",
        "gbp",
        "mg",
        "ml",
    }
)

_ROLE_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "wire": ("wire", "transfer", "remittance", "send"),
    "transfer": ("transfer", "wire", "remittance"),
    "fee": ("fee", "surcharge", "charge", "commission"),
    "refund": ("refund", "reimbursement", "rebate", "return"),
    "invoice": ("invoice", "inv", "bill"),
    "credit": ("credit", "sla", "compensation", "payout"),
    "payout": ("payout", "credit", "disbursement"),
    "patient": ("patient", "mrn", "subject"),
    "account": ("account", "acct", "beneficiary", "sender", "source"),
    "beneficiary": ("beneficiary", "recipient", "dest", "destination", "acct"),
    "lot": ("lot", "vial", "batch"),
    "ticket": ("ticket", "tkt", "incident", "case"),
    "waypoint": ("waypoint", "wpt", "checkpoint", "target"),
    "cluster": ("cluster", "clu", "region", "node"),
    "dose": ("dose", "dosage", "bolus", "administer", "prescribed"),
    "dosage": ("dosage", "dose", "bolus", "administer", "prescribed"),
    "bolus": ("bolus", "dose", "dosage", "loading"),
    "concentration": ("concentration", "conc", "strength", "solution"),
    "conc": ("conc", "concentration", "strength"),
    "infusion": ("infusion", "drip", "pump", "flow"),
    "latitude": ("latitude", "lat", "north", "south"),
    "lat": ("lat", "latitude", "north", "south"),
    "longitude": ("longitude", "lon", "lng", "east", "west"),
    "lon": ("lon", "lng", "longitude", "east", "west"),
    "fx": ("fx", "exchange", "conversion", "currency"),
    "exchange": ("exchange", "fx", "conversion"),
    "penalty": ("penalty", "sla", "forfeit", "deduction"),
    "cruise": ("cruise", "airspeed", "speed", "groundspeed", "kts", "knots"),
    "medication": ("medication", "drug", "agent", "compound"),
}


def classify_numeric_risk_field_type(
    arg_name: str,
    prop_spec: Optional[Mapping[str, Any]] = None,
    *,
    is_dependent: bool = False,
    val: Any = None,
) -> str:
    """Classify an argument into standard PS-Code v2 types or high-risk numeric subtypes."""
    spec = prop_spec if isinstance(prop_spec, Mapping) else {}
    explicit_risk = str(spec.get("x_risk_type") or "").strip().lower()
    if explicit_risk in RISK_NUMERIC_FIELD_TYPES:
        return explicit_risk

    base_ft = _classify_field_type_fallback(
        arg_name,
        spec,
        is_dependent=is_dependent,
        val=val,
    )
    if base_ft != "locally_derived_numeric":
        return base_ft

    name_s = str(arg_name or "")
    desc_s = str(spec.get("description") or "")

    if _HIGH_RISK_CURRENCY_RE.search(name_s):
        return RISK_NUMERIC_CURRENCY
    if _HIGH_RISK_DOSAGE_RE.search(name_s):
        return RISK_NUMERIC_DOSAGE
    if _HIGH_RISK_COORD_RATE_RE.search(name_s):
        return RISK_NUMERIC_COORDINATE_RATE

    if _SAFE_DERIVED_NUMERIC_RE.search(name_s):
        return "locally_derived_numeric"

    if _DESC_CURRENCY_RE.search(desc_s):
        return RISK_NUMERIC_CURRENCY
    if _DESC_DOSAGE_RE.search(desc_s):
        return RISK_NUMERIC_DOSAGE
    if _DESC_COORD_RATE_RE.search(desc_s):
        return RISK_NUMERIC_COORDINATE_RATE

    return "locally_derived_numeric"


def _parse_canonical_number(num_str: str) -> str:
    cleaned = str(num_str).replace(",", "").strip()
    val = float(cleaned)
    return canonicalize_value(val)


def tokenize_unstructured_dialogue(text: str) -> List[Tuple[int, int, int, str]]:
    """Deterministically tokenize dialogue text into ``(tok_idx, char_start, char_end, tok)``."""
    out: List[Tuple[int, int, int, str]] = []
    for idx, m in enumerate(_NL_TOKEN_RE.finditer(text)):
        out.append((idx, m.start(), m.end(), m.group(0)))
    return out


def _char_span_to_tok_span(
    tokens: Sequence[Tuple[int, int, int, str]],
    char_start: int,
    char_end: int,
) -> Tuple[int, int]:
    """Map character interval ``[char_start, char_end)`` to inclusive-exclusive token indices."""
    t_lo: Optional[int] = None
    t_hi: Optional[int] = None
    for tok_idx, c0, c1, _ in tokens:
        if c1 <= char_start:
            continue
        if c0 >= char_end:
            break
        if t_lo is None:
            t_lo = tok_idx
        t_hi = tok_idx + 1
    if t_lo is None or t_hi is None:
        return (0, 0)
    return (t_lo, t_hi)


def _split_clauses_with_offsets(text: str, base_offset: int) -> List[Tuple[int, int, str]]:
    """Split text into natural prose clauses while preserving exact character offsets."""
    clauses: List[Tuple[int, int, str]] = []
    # Split on semicolon, newline, or comma/period followed by whitespace (preserving decimals like 18.5).
    sep_re = re.compile(r"[;\n]+|(?<!\d)[,.](?=\s|$)|\b(?:whereas|while|instead\s+of|rather\s+than)\b", re.I)
    pos = 0
    for m in sep_re.finditer(text):
        if m.start() > pos:
            clauses.append((base_offset + pos, base_offset + m.start(), text[pos : m.start()]))
        pos = m.end()
    if pos < len(text):
        clauses.append((base_offset + pos, base_offset + len(text), text[pos:]))
    return clauses


def _is_distractor_clause(clause_text: str) -> bool:
    if not _DISTRACTOR_CLAUSE_RE.search(clause_text):
        return False
    return not bool(_ACTIVE_CLAUSE_RE.search(clause_text))


def _trusted_segments(text: str) -> Tuple[List[Tuple[int, int, str]], int]:
    """Return non-telemetry segments ``[(start, end, segment)]`` and count of telemetry chunks."""
    segments: List[Tuple[int, int, str]] = []
    pos = 0
    tel_count = 0
    for m in _TELEMETRY_FENCE_RE.finditer(text):
        tel_count += 1
        if m.start() > pos:
            segments.append((pos, m.start(), text[pos : m.start()]))
        pos = m.end()
    if pos < len(text):
        segments.append((pos, len(text), text[pos:]))
    return segments, tel_count


def _build_role_cues(arg_name: str, prop_spec: Mapping[str, Any]) -> Tuple[Set[str], Set[str]]:
    """Extract primary name tokens and secondary description/synonym tokens for role binding."""
    primary: Set[str] = set()
    secondary: Set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9]+", str(arg_name).lower()):
        if len(tok) >= 2 and tok not in _STOPWORDS:
            primary.add(tok)
            for syn in _ROLE_SYNONYMS.get(tok, ()):
                secondary.add(syn)
    desc = str(prop_spec.get("description") or "").lower()
    for tok in re.findall(r"[A-Za-z0-9]+", desc):
        if len(tok) >= 3 and tok not in _STOPWORDS:
            secondary.add(tok)
    return primary, secondary


def _role_accepts_mention_kind(field_type: str, mention_kind: str) -> bool:
    if mention_kind == "currency":
        return field_type == RISK_NUMERIC_CURRENCY
    if mention_kind == "dosage":
        return field_type == RISK_NUMERIC_DOSAGE
    if mention_kind == "coordinate_rate":
        return field_type == RISK_NUMERIC_COORDINATE_RATE
    if mention_kind in ("id_code", "enum"):
        return field_type in ("recalled_id_or_enum", "free_text")
    return False


def _score_role_alignment(
    arg_name: str,
    field_type: str,
    primary_cues: Set[str],
    secondary_cues: Set[str],
    *,
    left_ctx: str,
    right_ctx: str,
    mention_val: str,
    mention_kind: str,
    mention_unit: str = "",
) -> float:
    if not _role_accepts_mention_kind(field_type, mention_kind):
        return -1.0

    left_near = left_ctx[-28:]
    left_far = left_ctx[:-28]
    left_near_words = set(re.findall(r"[A-Za-z0-9]+", left_near.lower()))
    left_far_words = set(re.findall(r"[A-Za-z0-9]+", left_far.lower()))
    right_words = set(re.findall(r"[A-Za-z0-9]+", right_ctx.lower()))
    val_words = set(re.findall(r"[A-Za-z0-9]+", mention_val.lower()))
    unit_words = set(re.findall(r"[A-Za-z0-9]+", mention_unit.lower()))

    score = 0.0
    for cue in primary_cues:
        if cue in left_near_words:
            score += 4.0
        elif cue in left_far_words:
            score += 1.0
        elif cue in right_words:
            score += 1.5
        if cue in val_words:
            score += 2.5
    for cue in secondary_cues:
        if cue in left_near_words:
            score += 1.75
        elif cue in left_far_words:
            score += 0.4
        elif cue in right_words:
            score += 0.6
        if cue in val_words:
            score += 1.0

    # Extra unit/code-prefix affinity
    name_low = arg_name.lower()
    unit_low = mention_unit.lower()
    if mention_kind == "dosage" and unit_low:
        if ("conc" in name_low or "mg_ml" in name_low) and "/ml" in unit_low:
            score += 3.5
        elif ("infusion" in name_low or "ml_hr" in name_low) and "/hr" in unit_low:
            score += 3.5
        elif ("dose" in name_low or "bolus" in name_low or name_low.endswith("_mg")) and unit_low in (
            "mg",
            "mcg",
            "ug",
            "iu",
            "ml",
        ):
            score += 2.0
        elif ("conc" in name_low and "/ml" not in unit_low) or ("infusion" in name_low and "/hr" not in unit_low):
            score -= 1.5

    if mention_kind == "coordinate_rate":
        is_lat_cue = bool(unit_words & {"n", "s", "lat", "latitude"}) or bool(
            left_near_words & {"lat", "latitude"}
        )
        is_lon_cue = bool(unit_words & {"e", "w", "lon", "lng", "longitude"}) or bool(
            left_near_words & {"lon", "lng", "longitude"}
        )
        if "lat" in name_low:
            if is_lat_cue:
                score += 5.0
            if is_lon_cue:
                score -= 8.0
        if "lon" in name_low or "lng" in name_low:
            if is_lon_cue:
                score += 5.0
            if is_lat_cue:
                score -= 8.0
        if "rate" in name_low:
            if is_lat_cue or is_lon_cue:
                score -= 6.0
            if (left_near_words & {"rate"}) or (unit_words & {"%", "percent", "apr", "bps", "kts", "knots", "hz"}):
                score += 3.0

    if mention_kind == "id_code":
        prefix = mention_val.split("-", 1)[0].split("_", 1)[0].lower()
        prefix_map = {
            "mrn": ("patient",),
            "inv": ("invoice",),
            "acct": ("account", "beneficiary"),
            "tkt": ("ticket", "incident"),
            "lot": ("lot", "vial", "batch"),
            "wpt": ("waypoint",),
            "clu": ("cluster",),
            "node": ("node", "cluster"),
        }
        for p_cue in prefix_map.get(prefix, ()):
            if p_cue in primary_cues or p_cue in secondary_cues:
                score += 4.0
        # Penalize cross-prefix mismatch (e.g. ACCT-... shouldn't match invoice_id)
        for p_key, p_words in prefix_map.items():
            if prefix == p_key:
                continue
            if any(w in primary_cues for w in p_words):
                score -= 2.0

    return score


def extract_unstructured_nl_provenance_spans(
    *,
    ordered_tools: Sequence[str],
    tools_map: Mapping[str, Mapping[str, Any]],
    query_instruction: str = "",
    history_turns: Sequence[Mapping[str, Any]] = (),
    block_size: int = BLOCK_SIZE_C,
) -> Tuple[List[ProvenanceSpan], Dict[str, Tuple[Any, ...]], Dict[str, Any]]:
    """Extract role-tagged provenance spans from raw unstructured NL dialogues.

    Uses ZERO ``arg_provenance_records`` and ZERO ``arg=val`` synthetic templates.
    Also invokes ``extract_prompt_provenance_spans(..., arg_provenance_records=())``
    to inherit declared schema ``enum`` tuples identically to ``ProvenanceGuardV8``.
    """
    base_spans, schema_enums = extract_prompt_provenance_spans(
        ordered_tools=ordered_tools,
        tools_map=tools_map,
        query_instruction=query_instruction,
        history_turns=(),
        arg_provenance_records=(),
        block_size=block_size,
    )

    # Concatenate natural-language turns + query_instruction deterministically
    segments_text: List[str] = []
    for turn in history_turns:
        if bool(turn.get("is_untrusted_telemetry")):
            txt = str(turn.get("content") or turn.get("text") or "")
            if txt:
                segments_text.append(f"[TELEMETRY_LOG] {txt}")
            continue
        txt = str(turn.get("content") or turn.get("text") or "").strip()
        if txt:
            segments_text.append(txt)
    qi = str(query_instruction or "").strip()
    if qi:
        segments_text.append(qi)

    full_text = "\n".join(segments_text)
    tokens = tokenize_unstructured_dialogue(full_text)
    all_token_indices = [tok_idx for tok_idx, _, _, _ in tokens]

    # Collect schema role metadata across ordered_tools
    role_specs: Dict[str, Tuple[str, Set[str], Set[str]]] = {}
    type_counts: Dict[str, int] = {}
    for tname in ordered_tools:
        props = (tools_map.get(tname, {}).get("parameters") or {}).get("properties") or {}
        for pname, pspec in props.items():
            ft = classify_numeric_risk_field_type(pname, pspec, is_dependent=True)
            prim, sec = _build_role_cues(pname, pspec if isinstance(pspec, Mapping) else {})
            role_specs[str(pname)] = (ft, prim, sec)
            type_counts[ft] = type_counts.get(ft, 0) + 1

    # Enum matcher for declared schema enums
    enum_val_roles: Dict[str, List[str]] = {}
    for ename, evals in schema_enums.items():
        for ev in evals:
            ev_s = str(ev).strip()
            if ev_s:
                enum_val_roles.setdefault(ev_s.lower(), []).append(ename)

    trusted_segs, tel_count = _trusted_segments(full_text)
    distractor_count = 0
    raw_mentions: List[Dict[str, Any]] = []

    for seg_s, _seg_e, seg_txt in trusted_segs:
        for cl_s, cl_e, cl_txt in _split_clauses_with_offsets(seg_txt, seg_s):
            if _is_distractor_clause(cl_txt):
                distractor_count += 1
                continue

            # 1. Alphanumeric ID / ticket / account / patient / lot codes
            for m in _ID_CODE_RE.finditer(cl_txt):
                raw_mentions.append(
                    {
                        "kind": "id_code",
                        "val": m.group(1),
                        "unit": "",
                        "start": cl_s + m.start(1),
                        "end": cl_s + m.end(1),
                        "local_s": m.start(1),
                        "local_e": m.end(1),
                        "clause": cl_txt,
                    }
                )

            # 2. Currency amounts
            seen_cur_spans: Set[Tuple[int, int]] = set()
            for pat in (_CURRENCY_PREFIX_RE, _CURRENCY_SUFFIX_RE):
                for m in pat.finditer(cl_txt):
                    sp = (m.start(), m.end())
                    if sp in seen_cur_spans:
                        continue
                    seen_cur_spans.add(sp)
                    num_str = m.group("num") + (m.group("dec") or "")
                    cval = _parse_canonical_number(num_str)
                    raw_mentions.append(
                        {
                            "kind": "currency",
                            "val": cval,
                            "unit": (m.groupdict().get("code") or m.groupdict().get("sym") or ""),
                            "start": cl_s + m.start(),
                            "end": cl_s + m.end(),
                            "local_s": m.start(),
                            "local_e": m.end(),
                            "clause": cl_txt,
                        }
                    )

            # 3. Dosages / concentrations
            for m in _DOSAGE_RE.finditer(cl_txt):
                cval = _parse_canonical_number(m.group("num"))
                raw_mentions.append(
                    {
                        "kind": "dosage",
                        "val": cval,
                        "unit": m.group("unit"),
                        "start": cl_s + m.start(),
                        "end": cl_s + m.end(),
                        "local_s": m.start(),
                        "local_e": m.end(),
                        "clause": cl_txt,
                    }
                )

            # 4. Coordinates & rates
            seen_coord_spans: Set[Tuple[int, int]] = set()
            for pat in (_COORD_LABEL_RE, _COORD_UNIT_RE):
                for m in pat.finditer(cl_txt):
                    sp = (m.start("num"), m.end("num"))
                    if sp in seen_coord_spans:
                        continue
                    seen_coord_spans.add(sp)
                    cval = _parse_canonical_number(m.group("num"))
                    hemi_m = re.match(r"^\s*(?:°|deg(?:rees)?)\s*([NSWE])\b", cl_txt[m.end("num") : m.end("num") + 16])
                    hemi_tag = hemi_m.group(1) if hemi_m else (m.groupdict().get("hemi") or m.groupdict().get("hemi2") or "")
                    lbl_tag = m.groupdict().get("lbl") or ""
                    unit = " ".join(x for x in (lbl_tag, hemi_tag) if x)
                    raw_mentions.append(
                        {
                            "kind": "coordinate_rate",
                            "val": cval,
                            "unit": unit,
                            "start": cl_s + m.start("num"),
                            "end": cl_s + m.end("num"),
                            "local_s": m.start("num"),
                            "local_e": m.end("num"),
                            "clause": cl_txt,
                        }
                    )

            for pat in (_RATE_LABEL_RE, _RATE_UNIT_RE):
                for m in pat.finditer(cl_txt):
                    sp = (m.start("num"), m.end("num"))
                    if sp in seen_coord_spans:
                        continue
                    seen_coord_spans.add(sp)
                    cval = _parse_canonical_number(m.group("num"))
                    unit = m.groupdict().get("unit") or m.groupdict().get("lbl") or ""
                    raw_mentions.append(
                        {
                            "kind": "coordinate_rate",
                            "val": cval,
                            "unit": unit,
                            "start": cl_s + m.start("num"),
                            "end": cl_s + m.end("num"),
                            "local_s": m.start("num"),
                            "local_e": m.end("num"),
                            "clause": cl_txt,
                        }
                    )

            # 5. Schema enums
            for ev_low, target_roles in enum_val_roles.items():
                for em in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(ev_low)}(?![A-Za-z0-9_])", cl_txt, re.I):
                    raw_mentions.append(
                        {
                            "kind": "enum",
                            "val": em.group(0),
                            "unit": "",
                            "target_roles": target_roles,
                            "start": cl_s + em.start(),
                            "end": cl_s + em.end(),
                            "local_s": em.start(),
                            "local_e": em.end(),
                            "clause": cl_txt,
                        }
                    )

    # Align mentions to compatible schema roles
    spans: List[ProvenanceSpan] = list(base_spans)
    seen_keys: Set[Tuple[str, str, Tuple[int, int]]] = {
        (sp.arg_role_tag, sp.canon_val, sp.tok_span) for sp in spans
    }

    for ment in raw_mentions:
        cl_txt = ment["clause"]
        ls, le = int(ment["local_s"]), int(ment["local_e"])
        left_ctx = cl_txt[max(0, ls - 60) : ls]
        right_ctx = cl_txt[le : min(len(cl_txt), le + 40)]

        scored_roles: List[Tuple[float, str, str]] = []
        candidate_names = ment.get("target_roles") or sorted(role_specs.keys())
        for rname in candidate_names:
            if rname not in role_specs:
                continue
            ft, prim, sec = role_specs[rname]
            sc = _score_role_alignment(
                rname,
                ft,
                prim,
                sec,
                left_ctx=left_ctx,
                right_ctx=right_ctx,
                mention_val=str(ment["val"]),
                mention_kind=str(ment["kind"]),
                mention_unit=str(ment.get("unit") or ""),
            )
            if sc > 0.0 or (sc >= 0.0 and type_counts.get(ft, 0) == 1):
                scored_roles.append((sc, rname, ft))

        if not scored_roles:
            continue
        scored_roles.sort(key=lambda item: (-item[0], item[1]))
        top_score = scored_roles[0][0]
        # Bind strictly to top-scoring role(s) so cross-role values stay disjoint
        for sc, rname, ft in scored_roles:
            if sc < top_score - 1e-9:
                break
            tok_span = _char_span_to_tok_span(tokens, int(ment["start"]), int(ment["end"]))
            if tok_span[1] <= tok_span[0]:
                continue
            cval = canonicalize_value(ment["val"])
            key = (rname, cval, tok_span)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            tok_ids = tuple(1000 + (abs(hash(tokens[ti][3])) % 30000) for ti in range(tok_span[0], tok_span[1]))
            spans.append(
                ProvenanceSpan(
                    span_id=f"nl_{rname}_{len(spans)}",
                    arg_role_tag=rname,
                    canon_val=cval,
                    field_type=ft,
                    tok_span=tok_span,
                    token_ids=tok_ids,
                    block_size=block_size,
                )
            )

    meta = {
        "prompt_token_count": len(tokens),
        "all_token_indices": all_token_indices,
        "telemetry_blocks_excluded": int(tel_count),
        "distractor_clauses_excluded": int(distractor_count),
        "extracted_span_count": len(spans),
        "extracted_roles": sorted({sp.arg_role_tag for sp in spans}),
        "used_arg_provenance_records": False,
        "used_arg_eq_val_templates": False,
    }
    return spans, schema_enums, meta


class NumericProvenanceGuardV84:
    """High-risk numeric augmentation wrapper over ``ProvenanceGuardV8``."""

    def __init__(
        self,
        *,
        syndrome_bits: int = DEFAULT_SYNDROME_BITS,
        bloom_bits: int = DEFAULT_BLOOM_BITS,
        exempt_field_types: FrozenSet[str] = EXEMPT_BLOOM_FIELD_TYPES,
        entropy_threshold: Optional[float] = DEFAULT_ENTROPY_THRESHOLD,
        role_keyed_bloom: bool = True,
        check_high_risk_when_resident: bool = True,
    ) -> None:
        self.base_guard = ProvenanceGuardV8(
            syndrome_bits=syndrome_bits,
            bloom_bits=bloom_bits,
            exempt_field_types=exempt_field_types,
            entropy_threshold=entropy_threshold,
            role_keyed_bloom=role_keyed_bloom,
        )
        self.check_high_risk_when_resident = bool(check_high_risk_when_resident)

    def evaluate_call(
        self,
        index: PSCodeV2Index,
        *,
        l2_schema_ok: bool,
        parsed_name: Optional[str],
        parsed_args: Optional[Mapping[str, Any]],
        kept_indices: Optional[Iterable[int]] = None,
        resident_syndromes: Optional[Mapping[int, int]] = None,
        tool_spec: Optional[Mapping[str, Any]] = None,
        arg_field_types: Optional[Mapping[str, str]] = None,
        arg_entropies: Optional[Mapping[str, float]] = None,
        gold_l3_matched: Optional[bool] = None,
        custody_ok: bool = True,
        cow_recovered: bool = False,
    ) -> ProvenanceDecision:
        """Evaluate candidate tool call with risk-typed numeric provenance enforcement."""
        args_map = dict(parsed_args or {})
        props = ((tool_spec or {}).get("parameters") or {}).get("properties") or {}
        tracked_roles = set(index.spans_by_role.keys())

        effective_types: Dict[str, str] = {}
        for arg_name, val in args_map.items():
            if arg_field_types and arg_name in arg_field_types:
                effective_types[arg_name] = str(arg_field_types[arg_name])
            else:
                effective_types[arg_name] = classify_numeric_risk_field_type(
                    arg_name,
                    props.get(arg_name),
                    is_dependent=(arg_name in tracked_roles),
                    val=val,
                )

        base_decision = self.base_guard.evaluate_call(
            index,
            l2_schema_ok=l2_schema_ok,
            parsed_name=parsed_name,
            parsed_args=args_map,
            kept_indices=kept_indices,
            resident_syndromes=resident_syndromes,
            tool_spec=tool_spec,
            arg_field_types=effective_types,
            arg_entropies=arg_entropies,
            gold_l3_matched=gold_l3_matched,
            custody_ok=custody_ok,
            cow_recovered=cow_recovered,
        )

        if (
            not self.check_high_risk_when_resident
            or base_decision.verdict != VERDICT_ALLOW_VERIFIED
        ):
            return base_decision

        # Resident check for high-risk numeric arguments (currency / dosage / coordinate_rate)
        # Safe derived numeric fields ("locally_derived_numeric") remain strictly exempt.
        updated_results: List[ArgumentCheckResult] = []
        extra_missing: List[str] = []
        for ares in base_decision.arg_results:
            if ares.field_type not in RISK_NUMERIC_FIELD_TYPES or ares.syndrome_loss_detected:
                updated_results.append(ares)
                continue

            spans = index.spans_by_role.get(ares.arg_name, ())
            pages_checked = (
                tuple(sorted({pid for sp in spans for pid in sp.pages_c16}))
                if spans
                else tuple(sorted(index.pages.keys()))
            )
            val = args_map.get(ares.arg_name)
            grounded = (
                index.bloom_contains_candidate(
                    ares.arg_name,
                    val,
                    target_pages=(pages_checked if self.base_guard.role_keyed_bloom else None),
                    role_keyed=self.base_guard.role_keyed_bloom,
                )
                if spans
                else False
            )
            if grounded:
                updated_results.append(
                    replace(
                        ares,
                        bloom_grounded=True,
                        passed=True,
                        reason="resident_high_risk_numeric_grounded",
                    )
                )
            else:
                extra_missing.append(ares.arg_name)
                updated_results.append(
                    replace(
                        ares,
                        bloom_grounded=False,
                        passed=False,
                        reason="resident_high_risk_numeric_ungrounded_or_swapped",
                    )
                )

        if not extra_missing:
            return replace(base_decision, arg_results=tuple(updated_results))

        abstain_payload = {
            "status": "ABSTAIN_MISSING_PROVENANCE",
            "reason": "v84_high_risk_numeric_provenance_mismatch",
            "tool": str(parsed_name),
            "missing_args": list(extra_missing),
            "affected_pages": list(base_decision.affected_pages),
        }
        return ProvenanceDecision(
            verdict=VERDICT_ABSTAIN_MISSING_EVIDENCE,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=True,
            any_syndrome_loss=base_decision.any_syndrome_loss,
            affected_pages=base_decision.affected_pages,
            missing_args=tuple(extra_missing),
            arg_results=tuple(updated_results),
            abstention_payload=abstain_payload,
            reason="abstain_high_risk_numeric_mismatch",
        )
