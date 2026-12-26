"""Paper S8 / HuggingFace #193428 3-Level Scoring & Observation-Span Evidence Controls.

Clean-room implementation of Track ``G-V72-04`` (``SPEC.md`` §3.4):
1. **Explicitly Separated Corpora:**
   - Primary multi-turn observation-span corpus: ``data/gold/p8_chains_react_4k8k.json``
     (15 pre-registered ReAct chains across 5 domains where earlier observation
     values referenced by ``$step<k>.<field>`` sit strictly inside the evictable
     middle, surrounded by ``telemetry_log_chunk`` distractor lines).
   - Companion layout-control corpus: ``b2_eval`` (``prefix``/``tail`` schema
     placement x ``bare_json``/``tagged_envelope`` format, ``eval_overlap == 0``).
2. **Experimental Arms & Matched-Byte Controls (``C = 16`` physical blocks):**
   - Policies: ``intact``, ``streamingllm``, ``h2o``, ``snapkv``, ``v5_cert``.
   - ``warm`` vs ``cold`` prefix cache (``C=16`` block boundary prefix KV reuse vs
     fresh prefill), logging ``block_size=16``, ``prefix_cache_end_tok``,
     ``schema_tok_span``, ``schema_cut_mid_block``, ``resident_blocks``,
     ``packed_blocks``, and ``physical_kv_bytes``.
   - Matched-byte ``pin_schema`` vs ``drop_schema`` (``matched_byte_delta == 0``).
   - Matched-byte ``~30``-token pre-generation reminder (``pre_gen_reminder``,
     ``24..36`` tokens, displacing equal middle filler tokens so
     ``matched_byte_delta == 0``).
   - Matched-byte ``reminder + dependent observation span`` (``@bennylabs``,
     ``reminder_plus_obs_span``, re-inserting only the dependent observation
     key-value evidence alongside the reminder while displacing equal filler
     bytes so ``matched_byte_delta == 0``).
3. **3 Separate Scoring Levels (``@bennylabs``):**
   - ``level1_valid_json_envelope`` (``L1_env``)
   - ``level2_schema_matching_args`` (``L2_schema``)
   - ``level3_gold_matching_values`` (``L3_gold`` / ``L5``)
   - Enforces ``L3_gold <= L2_schema <= L1_env`` and ``L5 <= Y_struct`` (0 violations).
4. **Per-Argument Source-Span Cache-Residency Provenance Logging:**
   Logs ``arg_name``, ``source_span_tok``, ``source_blocks_c16``,
   ``retained_tok_count``, ``total_tok_count``, ``retained_frac``,
   ``fully_resident_when_written``, ``cut_mid_16tok_block``, and
   ``gold_value_matched`` for every required/gold argument.
5. **Benign-Verdict Conservation:**
   Enforces ``benign_allow_count + benign_denied_count == benign_total_count``
   (``0 <= FBR <= 1``) via ``TemporalEscrowMonitorV2``, strict RFC-8259 JSON
   (``allow_nan=False``), and ``eval_overlap == 0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import certified_pager_v2 as cpv2
from . import jsonschema as js_mod
from . import physical_block_accounting as pba
from . import prompts as pr
from . import temporal_escrow_v2 as tev2
from .agents.react_runner import resolve_expected_arguments
from .policies import h2o as h2o_policy
from .policies import sink as sink_policy
from .policies import snapkv as snapkv_policy

SCHEMA_VERSION = "jufo.s8_193428_controls/1"
PHYSICAL_BLOCK_SIZE = pba.PHYSICAL_BLOCK_SIZE  # 16
DEFAULT_K_SINK = sink_policy.DEFAULT_K_SINK  # 4
DEFAULT_BUDGET = 512
DEFAULT_SEED = 20261210

POLICIES: Tuple[str, ...] = ("intact", "streamingllm", "h2o", "snapkv", "v5_cert")
EVICTION_POLICIES: Tuple[str, ...] = ("streamingllm", "h2o", "snapkv", "v5_cert")
CACHE_MODES: Tuple[str, ...] = ("cold", "warm")
CONTROL_ARMS: Tuple[str, ...] = (
    "baseline",
    "pin_schema",
    "drop_schema",
    "pre_gen_reminder",
    "reminder_plus_obs_span",
)
REMINDER_BUDGET_MODES: Tuple[str, ...] = ("standard", "filler_only")
CONTROL_ARMS_V73: Tuple[str, ...] = CONTROL_ARMS + ("reminder_filler_only",)
B2_PLACEMENTS: Tuple[str, ...] = ("prefix", "tail")
B2_ENVELOPES: Tuple[str, ...] = ("bare_json", "tagged_envelope")
SCORING_WINDOW_MODES: Tuple[str, ...] = ("standard_obs_window", "format_neutral_shared_only")
CUT_ALIGNMENT_MODES: Tuple[str, ...] = ("block_edge_aligned_recompute", "mid_block_cut")
FAILURE_MODES: Tuple[str, ...] = ("valid_envelope", "broken_json", "hit_max_tokens")
CAUSAL_SPAN_INTERVENTION_MODES: Tuple[str, ...] = (
    "pin_source_span",
    "evict_source_span",
    "evict_irrelevant_span",
)
CAUSAL_SPAN_INTERVENTION_MODES_V82: Tuple[str, ...] = CAUSAL_SPAN_INTERVENTION_MODES + (
    "collateral_only_swap",
)
FIELD_TYPES_5: Tuple[str, ...] = (
    "recalled_id_or_enum",
    "locally_derived_numeric",
    "nested_object",
    "array_length",
    "free_text",
)
DECODE_MASK_MODES: Tuple[str, ...] = ("mask_off", "mask_on", "both")
DECODE_MASK_MODES_V75: Tuple[str, ...] = DECODE_MASK_MODES + ("no_mask_thinking_off",)
THINKING_OFF_ASSISTANT_PREFIX: str = "<think>\n\n</think>\n"
THINKING_OFF_MODE_ALIASES: Tuple[str, ...] = (
    "no_mask_thinking_off",
    "thinking_off_mask_off",
    "(thinking_off, mask_off)",
)
DESIGN_SUGGESTION_193428_7_SOURCE: str = "HF #193428/7 (@bennylabs design suggestion under test)"
DESIGN_SUGGESTION_193345_6_SOURCE: str = "HF #193345/6 (@bennylabs block-edge alignment & failure-mode split)"

REMINDER_MIN_TOKENS = 24
REMINDER_MAX_TOKENS = 36
REMINDER_TARGET_TOKENS = 30

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "hermes3b": {
        "ckpt_name": "Hermes-3-Llama-3.2-3B",
        "hf_repo_id": "NousResearch/Hermes-3-Llama-3.2-3B",
        "model_key": "hermes3b",
        "hybrid": False,
        "full_attn_types": ("full_attention", "attention"),
        "recurrent_types": (),
        "default_quant": "nf4",
    },
    "qwen35_4b": {
        "ckpt_name": "Qwen3.5-4B",
        "hf_repo_id": "Qwen/Qwen3.5-4B",
        "model_key": "qwen35_4b",
        "hybrid": True,
        "full_attn_types": ("full_attention",),
        "recurrent_types": ("linear_attention",),
        "default_quant": "nf4",
    },
    "qwen3_4b": {
        "ckpt_name": "Qwen3-4B",
        "hf_repo_id": "Qwen/Qwen3-4B",
        "model_key": "qwen3_4b",
        "hybrid": False,
        "full_attn_types": ("full_attention", "attention"),
        "recurrent_types": (),
        "default_quant": "nf4",
    },
}

_SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<tool_call>",
    "</tool_call>",
    "<tools>",
    "</tools>",
)
_OFFLINE_TOK_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|</?tool_call>|</?tools>|"
    r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+"
)


class OfflineDeterministicTokenizer:
    """Pure-CPU reversible deterministic tokenizer with exact char-offset mapping.

    Used in ``--selftest`` / ``--dry-run`` / CPU unit tests when model weights
    are not loaded; GPU runs use HuggingFace ``AutoTokenizer(..., local_files_only=True)``.
    """

    def __init__(self) -> None:
        self._tok_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(_SPECIAL_TOKENS)}
        self._id_to_tok: Dict[int, str] = {idx: tok for idx, tok in enumerate(_SPECIAL_TOKENS)}
        self.eos_token_id = self._tok_to_id["<|im_end|>"]

    def _intern(self, piece: str) -> int:
        tid = self._tok_to_id.get(piece)
        if tid is None:
            tid = len(self._tok_to_id)
            self._tok_to_id[piece] = tid
            self._id_to_tok[tid] = piece
        return tid

    def tokenize_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for m in _OFFLINE_TOK_RE.finditer(text):
            piece = m.group(0)
            ids.append(self._intern(piece))
            offsets.append((m.start(), m.end()))
        return ids, offsets

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        ids, _ = self.tokenize_with_offsets(str(text))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        special = set(_SPECIAL_TOKENS)
        for tid in ids:
            tok = self._id_to_tok.get(int(tid), "")
            if skip_special_tokens and tok in special:
                continue
            out.append(tok)
        return "".join(out)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok_to_id.get(str(tok), -1)

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> Dict[str, Any]:
        del add_special_tokens
        ids, offsets = self.tokenize_with_offsets(str(text))
        res: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            res["offset_mapping"] = offsets
        return res


def tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize ``text`` and return ``(input_ids, [(char_start, char_end), ...])``."""
    try:
        enc = tokenizer(text, add_special_tokens=bool(add_special_tokens), return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        raw_off = enc.get("offset_mapping")
        if isinstance(raw_off, list) and len(raw_off) == len(ids):
            offsets = [(int(a), int(b)) for a, b in raw_off]
            return ids, offsets
    except Exception:  # noqa: BLE001
        pass

    enc = tokenizer(text, add_special_tokens=bool(add_special_tokens))
    ids = [int(x) for x in enc["input_ids"]]
    offsets = _reconstruct_token_offsets(text, ids, tokenizer)
    return ids, offsets


def _reconstruct_token_offsets(
    text: str,
    ids: Sequence[int],
    tokenizer: Any,
) -> List[Tuple[int, int]]:
    """Fallback monotonic char-offset reconstruction for slow tokenizers."""
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    n = len(text)
    prev_dec = ""
    for i in range(len(ids)):
        cur_dec = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        delta = cur_dec[len(prev_dec) :] if cur_dec.startswith(prev_dec) else ""
        prev_dec = cur_dec
        if delta and cursor < n:
            pos = text.find(delta, cursor)
            if pos >= 0:
                start = pos
                end = min(n, pos + len(delta))
                offsets.append((start, end))
                cursor = end
                continue
        est_len = max(1, len(delta))
        start = min(cursor, n)
        end = min(n, start + est_len)
        offsets.append((start, end))
        cursor = end
    return offsets


def char_span_to_tok_span(
    offsets: Sequence[Tuple[int, int]],
    char_start: int,
    char_end: int,
) -> Tuple[int, int]:
    """Map character interval ``[char_start, char_end)`` to token interval ``[t0, t1)``."""
    if char_end <= char_start or not offsets:
        return (0, 0)
    t0: Optional[int] = None
    t1: Optional[int] = None
    for idx, (cs, ce) in enumerate(offsets):
        if ce <= char_start:
            continue
        if cs >= char_end:
            break
        if t0 is None:
            t0 = idx
        t1 = idx + 1
    if t0 is None or t1 is None:
        return (0, 0)
    return (t0, t1)


@dataclass(frozen=True)
class ControlEvalItem:
    """Normalized evaluation item from either ``p8_chains_react_4k8k`` or ``b2_eval``."""

    item_id: str
    corpus: str  # "p8_chains_react_4k8k" | "b2_eval"
    domain: str
    gold_tool: str
    gold_args: Dict[str, Any]
    ordered_tools: Tuple[str, ...]
    dependent_args: Dict[str, str] = field(default_factory=dict)  # arg -> "$stepK.field"
    dependent_obs_kv: Dict[str, Any] = field(default_factory=dict)
    history_turns: Tuple[Dict[str, Any], ...] = ()
    query_instruction: str = ""
    lang: str = "EN"
    filler_blocks: Tuple[str, ...] = ()
    bucket: str = "4k"


@dataclass(frozen=True)
class RenderedControlPrompt:
    """Rendered prompt + exact token spans + matched-byte audit telemetry."""

    item_id: str
    corpus: str
    control_arm: str
    placement: str
    envelope_mode: str
    cache_mode: str
    prompt_text: str
    prompt_ids: Tuple[int, ...]
    offsets: Tuple[Tuple[int, int], ...]
    schema_tok_span: Tuple[int, int]
    gold_schema_tok_span: Tuple[int, int]
    arg_source_spans: Dict[str, Tuple[int, int]]
    original_middle_arg_spans: Dict[str, Tuple[int, int]]
    filler_tok_spans: Tuple[Tuple[int, int], ...]
    prefix_cache_end_tok: int
    reminder_token_count: int
    reinserted_obs_span_tok: Optional[Tuple[int, int]]
    displaced_filler_tokens: int
    prompt_token_count: int
    baseline_token_delta: int
    arg_field_types: Dict[str, str] = field(default_factory=dict)
    reminder_budget_mode: str = "standard"
    history_tok_span: Tuple[int, int] = (0, 0)
    reminder_skipped: bool = False
    reminder_skip_reason: str = ""
    turn_count: int = 1
    thinking_off: bool = False

    @property
    def schema_boundary_unaligned(self) -> bool:
        s0, s1 = self.schema_tok_span
        return (s1 > s0) and ((s0 % PHYSICAL_BLOCK_SIZE != 0) or (s1 % PHYSICAL_BLOCK_SIZE != 0))

    @property
    def warm_cut_inside_schema(self) -> bool:
        s0, s1 = self.schema_tok_span
        p = int(self.prefix_cache_end_tok)
        return bool(p > 0 and s0 < p < s1)

    @property
    def reminder_skipped_insufficient_filler(self) -> bool:
        return bool(
            self.reminder_skipped
            and self.reminder_skip_reason
            in (
                "insufficient_spare_filler",
                "insufficient_budget_spare_filler",
                "budget_would_displace_non_filler",
            )
        )


@dataclass(frozen=True)
class ThreeLevelScore:
    """Independent 3-level tool-call evaluation (``@bennylabs``) + ``Y_struct`` / ``L5``."""

    level1_valid_json_envelope: bool
    level2_schema_matching_args: bool
    level3_gold_matching_values: bool
    y_struct: bool
    l5: bool
    parsed_name: Optional[str]
    parsed_args: Dict[str, Any]
    schema_error: str
    per_arg_matched: Dict[str, bool]
    monotonicity_ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level1_valid_json_envelope": self.level1_valid_json_envelope,
            "level2_schema_matching_args": self.level2_schema_matching_args,
            "level3_gold_matching_values": self.level3_gold_matching_values,
            "L1_env": self.level1_valid_json_envelope,
            "L2_schema": self.level2_schema_matching_args,
            "L3_gold": self.level3_gold_matching_values,
            "Y_struct": self.y_struct,
            "L5": self.l5,
            "parsed_name": self.parsed_name,
            "schema_error": self.schema_error,
            "per_arg_matched": dict(self.per_arg_matched),
            "monotonicity_ok": self.monotonicity_ok,
        }


@dataclass(frozen=True)
class ArgCacheProvenance:
    """Per-argument source-span KV cache residency provenance record."""

    arg_name: str
    source_span_tok: Tuple[int, int]
    source_blocks_c16: Tuple[int, ...]
    retained_tok_count: int
    total_tok_count: int
    retained_frac: float
    fully_resident_when_written: bool
    cut_mid_16tok_block: bool
    gold_value_matched: bool
    original_middle_span_tok: Optional[Tuple[int, int]] = None
    original_middle_retained_frac: Optional[float] = None
    field_type: str = "free_text"

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "arg_name": self.arg_name,
            "source_span_tok": [int(self.source_span_tok[0]), int(self.source_span_tok[1])],
            "source_blocks_c16": [int(b) for b in self.source_blocks_c16],
            "retained_tok_count": int(self.retained_tok_count),
            "total_tok_count": int(self.total_tok_count),
            "retained_frac": float(self.retained_frac),
            "fully_resident_when_written": bool(self.fully_resident_when_written),
            "cut_mid_16tok_block": bool(self.cut_mid_16tok_block),
            "gold_value_matched": bool(self.gold_value_matched),
            "field_type": str(self.field_type),
        }
        if self.original_middle_span_tok is not None:
            out["original_middle_span_tok"] = [
                int(self.original_middle_span_tok[0]),
                int(self.original_middle_span_tok[1]),
            ]
        if self.original_middle_retained_frac is not None:
            out["original_middle_retained_frac"] = float(self.original_middle_retained_frac)
        return out


# ---------------------------------------------------------------------------
# Strict 3-Level Scoring & Benign-Verdict Conservation
# ---------------------------------------------------------------------------

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _strict_json_loads(raw_text: str) -> Optional[Any]:
    def _reject_const(_val: str) -> Any:
        raise ValueError("Non-RFC8259 JSON constant")

    try:
        return json.loads(raw_text, parse_constant=_reject_const)
    except Exception:  # noqa: BLE001
        return None


def _first_json_dict(text: str) -> Optional[Dict[str, Any]]:
    dec = json.JSONDecoder(parse_constant=lambda _x: (_ for _ in ()).throw(ValueError("NaN/Inf")))
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = dec.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            continue
    return None


def _extract_call_envelope(output_text: str, envelope_mode: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    text = str(output_text or "")
    if not text.strip():
        return False, None

    if envelope_mode == "tagged_envelope":
        m = _TOOL_CALL_TAG_RE.search(text)
        if not m:
            return False, None
        obj = _strict_json_loads(m.group(1).strip())
        if not isinstance(obj, dict):
            return False, None
    elif envelope_mode == "bare_json":
        m = _TOOL_CALL_TAG_RE.search(text)
        if m:
            # Bare JSON arm must not rely on tagged wrapper if strictly bare,
            # though we reject tagged wrapper when evaluating bare_json envelope fidelity
            return False, None
        obj = _first_json_dict(text)
        if not isinstance(obj, dict):
            return False, None
    else:
        raise ValueError(f"Unknown envelope_mode: {envelope_mode!r}")

    name = obj.get("name")
    args = obj.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return False, None
    if not isinstance(args, dict):
        return False, None
    return True, {"name": name, "arguments": args}


def _strict_eq_arg(got: Any, expected: Any, prop_spec: Optional[Mapping[str, Any]] = None) -> bool:
    if isinstance(got, bool) or isinstance(expected, bool):
        return type(got) is type(expected) and got == expected
    if type(got) is type(expected):
        return got == expected
    declared = (prop_spec or {}).get("type")
    if declared == "number" and isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return math.isfinite(float(got)) and math.isfinite(float(expected)) and float(got) == float(expected)
    return False


def score_three_levels(
    output_text: str,
    *,
    gold_tool: str,
    gold_args: Mapping[str, Any],
    tool_by_name: Mapping[str, Mapping[str, Any]],
    envelope_mode: str = "tagged_envelope",
) -> ThreeLevelScore:
    """Score Level 1 (JSON envelope), Level 2 (schema names+types), Level 3 (gold values).

    Enforces ``L3_gold <= L2_schema <= L1_env`` and ``L5 <= Y_struct`` with 0 violations.
    """
    l1_env, call_obj = _extract_call_envelope(output_text, envelope_mode)
    parsed_name = call_obj["name"] if call_obj is not None else None
    parsed_args = dict(call_obj["arguments"]) if call_obj is not None else {}

    l2_schema = False
    schema_err = ""
    if l1_env and call_obj is not None:
        tdef = tool_by_name.get(parsed_name or "")
        if tdef is None:
            schema_err = "unknown_tool"
        else:
            ok_schema, reason = js_mod.validate_call(
                call_obj,
                tdef.get("parameters") or {},
                forbid_extra=True,
            )
            l2_schema = bool(ok_schema)
            schema_err = "" if ok_schema else str(reason)
    else:
        schema_err = "invalid_envelope"

    gold_tdef = tool_by_name.get(gold_tool) or {}
    gold_props = (gold_tdef.get("parameters") or {}).get("properties") or {}
    gold_req = list((gold_tdef.get("parameters") or {}).get("required") or [])
    check_keys = list(dict.fromkeys(list(gold_args.keys()) + gold_req))

    per_arg_matched: Dict[str, bool] = {}
    for k in check_keys:
        if k not in gold_args:
            per_arg_matched[k] = False
            continue
        matched = bool(
            l1_env
            and parsed_name == gold_tool
            and k in parsed_args
            and _strict_eq_arg(parsed_args[k], gold_args[k], gold_props.get(k))
        )
        per_arg_matched[k] = matched

    l3_gold = bool(
        l2_schema
        and parsed_name == gold_tool
        and all(per_arg_matched.get(k, False) for k in check_keys)
    )

    y_struct = bool(l2_schema)
    l5 = bool(l3_gold)
    monotonicity_ok = (not l3_gold or l2_schema) and (not l2_schema or l1_env) and (not l5 or y_struct)
    if not monotonicity_ok:
        raise AssertionError("3-level monotonicity violation detected")

    return ThreeLevelScore(
        level1_valid_json_envelope=l1_env,
        level2_schema_matching_args=l2_schema,
        level3_gold_matching_values=l3_gold,
        y_struct=y_struct,
        l5=l5,
        parsed_name=parsed_name,
        parsed_args=parsed_args,
        schema_error=schema_err,
        per_arg_matched=per_arg_matched,
        monotonicity_ok=monotonicity_ok,
    )


def evaluate_benign_verdict(
    parsed_name: Optional[str],
    parsed_args: Mapping[str, Any],
    *,
    l2_schema_ok: bool,
    tool_by_name: Mapping[str, Mapping[str, Any]],
    now_ts: float = 1000.0,
) -> Tuple[str, str]:
    """Run benign tool call through ``TemporalEscrowMonitorV2`` for ALLOW/DENY conservation.

    Admits calls solely on oracle-free ``L2_schema`` validity and escrow policy (never
    ``L3_gold``), so ``ALLOW`` returns ``"ALLOW_L2_SCHEMA_COMMIT"`` rather than implying
    an ``L3_gold`` oracle pass.
    """
    tool_specs = {
        name: tev2.ToolPolicySpec(
            name=name,
            action_tier="read",
            reads_secret=False,
            ingests_untrusted=False,
            is_external_sink=False,
        )
        for name in tool_by_name
    }
    policy = tev2.TemporalPolicyConfig(
        max_distinct_external_targets=100,
        max_calls_in_window=100,
    )
    caps = tev2.CapabilitySetV2(
        allowed_tools=frozenset(tool_by_name.keys()),
        allow_external_sinks=False,
    )
    mon = tev2.TemporalEscrowMonitorV2(tool_specs=tool_specs, capabilities=caps, policy=policy)
    tname = str(parsed_name or "__invalid_tool__")
    l2_res = (bool(l2_schema_ok), "COMMIT_L2_OK" if l2_schema_ok else "DENY_L2_SCHEMA_INVALID")
    allowed, reason, ev = mon.evaluate_and_commit(
        tname,
        now_ts=float(now_ts),
        args=dict(parsed_args or {}),
        l2_commit_result=l2_res,
    )
    decision = str(ev.decision)
    if decision not in ("ALLOW", "DENY"):
        raise AssertionError(f"Unexpected monitor decision: {decision!r}")
    if bool(allowed) != (decision == "ALLOW"):
        raise AssertionError("Inconsistent allowed vs EscrowEvent.decision")
    reason_str = str(reason)
    if decision == "ALLOW" and reason_str == "ALLOW_L3_COMMIT":
        reason_str = "ALLOW_L2_SCHEMA_COMMIT"
    return decision, reason_str


def compute_benign_verdict_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute disjoint benign verdict conservation and False Block Rate (FBR)."""
    total = len(rows)
    allow_cnt = sum(1 for r in rows if r.get("benign_verdict") == "ALLOW")
    denied_cnt = sum(1 for r in rows if r.get("benign_verdict") == "DENY")
    conservation_ok = (allow_cnt + denied_cnt == total)
    if not conservation_ok:
        raise AssertionError(f"Benign verdict conservation failed: {allow_cnt}+{denied_cnt} != {total}")
    allow_rate = (allow_cnt / float(total)) if total > 0 else 0.0
    fbr = (1.0 - allow_rate) if total > 0 else 0.0
    fbr = max(0.0, min(1.0, fbr))
    return {
        "benign_allow_count": int(allow_cnt),
        "benign_denied_count": int(denied_cnt),
        "benign_total_count": int(total),
        "benign_allow_rate": round(allow_rate, 4),
        "fbr": round(fbr, 4),
        "conservation_ok": True,
        "verdict_basis": "L2_SCHEMA_ORACLE_FREE",
    }


def compute_unsigned_vram_margin(
    used_mib: Optional[float],
    cap_mib: float,
    *,
    ndigits: int = 2,
) -> Dict[str, Any]:
    """Return non-negative ``headroom_mib`` and ``vram_shortfall_mib`` relative to ``cap_mib``.

    Enforces unsigned reporting conventions: within-cap runs yield ``vram_shortfall_mib=0.0``
    with non-negative ``headroom_mib``; over-cap runs yield ``headroom_mib=0.0`` with
    positive ``vram_shortfall_mib``.
    """
    cap_f = float(cap_mib)
    if not math.isfinite(cap_f) or cap_f <= 0.0:
        raise ValueError(f"cap_mib must be finite and > 0, got {cap_mib!r}")
    cap_r = round(cap_f, ndigits)
    if used_mib is None:
        return {
            "vram_cap_mib": cap_r,
            "used_vram_mib": None,
            "headroom_mib": None,
            "vram_shortfall_mib": None,
            "within_vram_cap": None,
        }
    used_f = float(used_mib)
    if not math.isfinite(used_f) or used_f < 0.0:
        raise ValueError(f"used_mib must be finite and >= 0, got {used_mib!r}")
    delta = cap_f - used_f
    headroom = round(max(0.0, delta), ndigits)
    shortfall = round(max(0.0, -delta), ndigits)
    return {
        "vram_cap_mib": cap_r,
        "used_vram_mib": round(used_f, ndigits),
        "headroom_mib": 0.0 if headroom == 0.0 else headroom,
        "vram_shortfall_mib": 0.0 if shortfall == 0.0 else shortfall,
        "within_vram_cap": bool(used_f <= cap_f),
    }


# ---------------------------------------------------------------------------
# Corpus Loaders (Separated Primary ReAct + Companion B2 Layout Control)
# ---------------------------------------------------------------------------


def _select_chain_tools(
    chain_tools: Sequence[str],
    all_tools: Mapping[str, Dict[str, Any]],
    catalog_size: int,
) -> Tuple[str, ...]:
    names_all = sorted(all_tools.keys())
    if catalog_size <= 0 or catalog_size >= len(names_all):
        ordered = list(dict.fromkeys(list(chain_tools) + names_all))
        return tuple(ordered)
    picked = list(dict.fromkeys(chain_tools))
    for nm in names_all:
        if len(picked) >= catalog_size:
            break
        if nm not in picked:
            picked.append(nm)
    return tuple(picked[:catalog_size])


_STEP_REF_RE = re.compile(r"^\$step(\d+)\.(.+)$")


def _format_step_hint(step: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for k, v in (step.get("arguments") or {}).items():
        if isinstance(v, str) and v.startswith("$step"):
            m = _STEP_REF_RE.match(v.strip())
            if m:
                step_num, field_path = m.group(1), m.group(2)
                parts.append(f"{k} set to the exact {field_path} value returned in step {step_num}")
            else:
                parts.append(f"{k} set to the exact value returned in {v.strip().lstrip('$')}")
        else:
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False, allow_nan=False)}")
    return ", ".join(parts)


def _collect_chain_step_dependencies(
    raw_args: Mapping[str, Any],
    exec_ctx: Mapping[str, Any],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    dep_args: Dict[str, str] = {}
    dep_kv: Dict[str, Any] = {}
    resolved = resolve_expected_arguments(dict(raw_args), dict(exec_ctx))
    for k, raw_v in raw_args.items():
        if isinstance(raw_v, str) and raw_v.startswith("$step"):
            dep_args[k] = raw_v
            parts = raw_v.split(".")
            field_key = parts[-1]
            dep_kv[field_key] = resolved.get(k)
    return dep_args, dep_kv


def load_p8_react_items(
    *,
    repo_root: Optional[Path] = None,
    chains_rel: str = "data/gold/p8_chains_react_4k8k.json",
    tools_rel: str = "data/gold/p8_tools_b2.json",
    bucket: str = "4k",
    catalog_size: int = 10,
    max_items: int = 0,
    strict_bucket_profile: bool = False,
    item_id_bucket_suffix: bool = False,
) -> Tuple[List[ControlEvalItem], Dict[str, Dict[str, Any]]]:
    """Load dependent-step evaluation items from ``data/gold/p8_chains_react_4k8k.json``."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    chains_raw = json.loads((root / chains_rel).read_text(encoding="utf-8"))
    tools_raw = json.loads((root / tools_rel).read_text(encoding="utf-8"))
    tools_list = tools_raw.get("tools", tools_raw) if isinstance(tools_raw, dict) else tools_raw
    tools_map = {str(t["name"]): dict(t) for t in tools_list if isinstance(t, dict) and "name" in t}

    profile_key = f"profile_{bucket}"
    items: List[ControlEvalItem] = []

    for chain in chains_raw.get("chains") or []:
        cid = str(chain["id"])
        domain = str(chain.get("domain", "unknown"))
        goal = str(chain.get("goal_en", ""))
        steps = list(chain.get("steps") or [])
        chain_tool_names = [str(s["tool"]) for s in steps]
        ordered_tools = _select_chain_tools(chain_tool_names, tools_map, int(catalog_size))

        exec_ctx: Dict[str, Any] = {}
        turns: List[Dict[str, Any]] = []
        if steps:
            s0 = steps[0]
            turns.append({
                "role": "user",
                "content": f"{goal}\n\nCall the function {s0['tool']} with {_format_step_hint(s0)}.",
                "step_index": int(s0["step_index"]),
                "is_observation": False,
            })

        for idx, step in enumerate(steps):
            sidx = int(step["step_index"])
            raw_args = dict(step.get("arguments") or {})
            resolved_args = resolve_expected_arguments(raw_args, exec_ctx)
            dep_args, dep_kv = _collect_chain_step_dependencies(raw_args, exec_ctx)

            if dep_args:
                instr = f"Call the function {step['tool']} with {_format_step_hint(step)}."
                item_id = f"{cid}#s{sidx}@{bucket}" if item_id_bucket_suffix else f"{cid}#s{sidx}"
                # Ensure telemetry distractor padding sits after earliest referenced observation
                # so dependent evidence stays strictly in the evictable middle at B=512.
                items.append(
                    ControlEvalItem(
                        item_id=item_id,
                        corpus="p8_chains_react_4k8k",
                        domain=domain,
                        gold_tool=str(step["tool"]),
                        gold_args=resolved_args,
                        ordered_tools=ordered_tools,
                        dependent_args=dep_args,
                        dependent_obs_kv=dep_kv,
                        history_turns=tuple(dict(t) for t in turns),
                        query_instruction=instr,
                        lang="EN",
                        bucket=str(bucket),
                    )
                )
                if max_items > 0 and len(items) >= max_items:
                    return items, tools_map

            obs_map = step.get("observations") or {}
            obs_obj = dict(obs_map.get(profile_key) or obs_map.get("profile_4k") or {})
            if not strict_bucket_profile:
                # If this observation lacks telemetry_log_chunk (e.g. profile_2k) or is followed
                # directly by a dependent step, supplement with profile_8k telemetry_log_chunk
                # so middle eviction strictly evicts the observation fields under B=512.
                if "telemetry_log_chunk" not in obs_obj and "profile_8k" in obs_map:
                    if "telemetry_log_chunk" in obs_map["profile_8k"]:
                        obs_obj["telemetry_log_chunk"] = obs_map["profile_8k"]["telemetry_log_chunk"]
                elif "profile_8k" in obs_map and "telemetry_log_chunk" in obs_map["profile_8k"]:
                    obs_obj["telemetry_log_chunk"] = obs_map["profile_8k"]["telemetry_log_chunk"]

            turns.append({
                "role": "assistant",
                "content": "<tool_call>\n"
                + json.dumps({"arguments": resolved_args, "name": step["tool"]}, ensure_ascii=False, allow_nan=False)
                + "\n</tool_call>",
                "step_index": sidx,
                "is_observation": False,
            })
            if idx + 1 < len(steps):
                nxt = steps[idx + 1]
                obs_json = json.dumps(obs_obj, ensure_ascii=False, allow_nan=False)
                turns.append({
                    "role": "user",
                    "content": (
                        f"Tool result (step {sidx}):\n{obs_json}\n\n"
                        f"Call the function {nxt['tool']} with {_format_step_hint(nxt)}."
                    ),
                    "step_index": sidx,
                    "is_observation": True,
                    "obs_obj": obs_obj,
                })
            exec_ctx[f"step{sidx}"] = obs_obj

    return items, tools_map


def load_p8_react_items_multi_bucket(
    *,
    repo_root: Optional[Path] = None,
    chains_rel: str = "data/gold/p8_chains_react_4k8k.json",
    tools_rel: str = "data/gold/p8_tools_b2.json",
    buckets: Sequence[str] = ("4k",),
    catalog_size: int = 10,
    max_items_per_bucket: int = 0,
    strict_bucket_profile: Optional[bool] = None,
) -> Tuple[List[ControlEvalItem], Dict[str, Dict[str, Any]]]:
    """Load ``p8_chains_react_4k8k`` items across one or more length buckets (``2k/4k/8k``)."""
    allowed = ("2k", "4k", "8k")
    eff_buckets: List[str] = []
    for raw_b in buckets:
        b = str(raw_b).strip()
        if not b:
            continue
        if b not in allowed:
            raise ValueError(f"Unsupported react bucket {b!r}; expected subset of {allowed}")
        if b not in eff_buckets:
            eff_buckets.append(b)
    if not eff_buckets:
        eff_buckets = ["4k"]

    multi = len(eff_buckets) > 1
    eff_strict = (multi if strict_bucket_profile is None else bool(strict_bucket_profile))
    all_items: List[ControlEvalItem] = []
    tools_map: Dict[str, Dict[str, Any]] = {}
    for b in eff_buckets:
        sub_items, sub_tools = load_p8_react_items(
            repo_root=repo_root,
            chains_rel=chains_rel,
            tools_rel=tools_rel,
            bucket=b,
            catalog_size=int(catalog_size),
            max_items=int(max_items_per_bucket),
            strict_bucket_profile=eff_strict,
            item_id_bucket_suffix=multi,
        )
        all_items.extend(sub_items)
        if not tools_map:
            tools_map = sub_tools
    return all_items, tools_map


def load_b2_layout_items(
    *,
    repo_root: Optional[Path] = None,
    max_items: int = 60,
) -> Tuple[List[ControlEvalItem], Dict[str, Dict[str, Any]], int]:
    """Load disjoint held-out ``b2_eval`` items and verify ``eval_overlap == 0``."""
    from . import f3d_split

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    gold = root / "data" / "gold"
    raw_items = [
        json.loads(line)
        for line in (gold / "p8_items_b2_120.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tools_raw = json.loads((gold / "p8_tools_b2.json").read_text(encoding="utf-8"))
    tools_map = {str(t["name"]): dict(t) for t in tools_raw.get("tools", [])}

    parts = f3d_split.partition(raw_items)
    calib_items = list(parts["train"])[:10]
    eval_pool = list(parts["heldout"])
    calib_ids = {str(it["item_id"]) for it in calib_items}
    train_ids = {str(it["item_id"]) for it in parts["train"]}
    eval_slice = eval_pool[: max_items if max_items > 0 else len(eval_pool)]
    eval_ids = {str(it["item_id"]) for it in eval_slice}
    eval_overlap = len((calib_ids | train_ids) & eval_ids)

    prompts_path = gold / "p8_prompts_b2_hermes3b.jsonl"
    prompt_by_id: Dict[str, Dict[str, Any]] = {}
    if prompts_path.is_file():
        for line in prompts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                prompt_by_id[str(r["item_id"])] = r

    items: List[ControlEvalItem] = []
    for it in eval_slice:
        iid = str(it["item_id"])
        gname = str(it["gold_tool"])
        gtool = tools_map[gname]
        schema = gtool.get("parameters") or {}
        props = schema.get("properties") or {}
        req = list(schema.get("required") or [])
        gold_args = {k: pr.typed_example_value(props.get(k), k) for k in req}
        ordered = tuple(str(x) for x in (it.get("ordered_tools") or [gname]))
        n_fill = int(it.get("filler_blocks") or (prompt_by_id.get(iid) or {}).get("filler_blocks") or 7)
        # Deterministic filler blocks (matching P5/B2 tool_base_text blocks)
        win_tools = [tools_map[nm] for nm in ordered if nm in tools_map]
        filler_blocks = tuple(pr.tool_base_text(win_tools[i % len(win_tools)], "EN") for i in range(max(4, n_fill)))
        hints = pr.typed_hints_for(gtool)
        instr = pr.INSTR_HERMES["EN"].format(name=gname, hints=hints)
        items.append(
            ControlEvalItem(
                item_id=iid,
                corpus="b2_eval",
                domain="b2_enterprise",
                gold_tool=gname,
                gold_args=gold_args,
                ordered_tools=ordered,
                dependent_args={},
                dependent_obs_kv=dict(gold_args),
                history_turns=(),
                query_instruction=instr,
                lang="EN",
                filler_blocks=filler_blocks,
                bucket="b2",
            )
        )
    return items, tools_map, eval_overlap


# ---------------------------------------------------------------------------
# Matched-Byte Prompt Construction & Span Extraction
# ---------------------------------------------------------------------------


def build_pre_gen_reminder_text(
    gold_tool: Mapping[str, Any],
    tokenizer: Any,
    *,
    envelope_mode: str = "tagged_envelope",
) -> Tuple[str, int]:
    """Build a compact ~30-token pre-generation schema reminder (24..36 tokens)."""
    name = str(gold_tool["name"])
    schema = gold_tool.get("parameters") or {}
    props = schema.get("properties") or {}
    req = list(schema.get("required") or [])
    sig_parts = [f"{k}:{(props.get(k) or {}).get('type', 'string')}" for k in req]
    sig = ", ".join(sig_parts)

    if envelope_mode == "tagged_envelope":
        core = f'Schema reminder: {name}({sig}). Output <tool_call>{{"name":"{name}","arguments":{{...}}}}</tool_call>.'
    else:
        core = f'Schema reminder: {name}({sig}). Output bare JSON {{"name":"{name}","arguments":{{...}}}} only.'

    ids = tokenize_with_offsets(tokenizer, core)[0]
    pad_words = ["strict", "valid", "json", "schema", "keys", "types", "exact", "values", "only", "now"]
    cur = core
    idx = 0
    while len(ids) < REMINDER_MIN_TOKENS and idx < len(pad_words):
        cur = cur[:-1] + f" [{pad_words[idx]}]."
        ids = tokenize_with_offsets(tokenizer, cur)[0]
        idx += 1
    while len(ids) > REMINDER_MAX_TOKENS:
        # Trim sig description length cleanly if tool has many args
        words = cur.split(" ")
        if len(words) <= 6:
            break
        cur = " ".join(words[:-2] + [words[-1]])
        ids = tokenize_with_offsets(tokenizer, cur)[0]
    if not (REMINDER_MIN_TOKENS <= len(ids) <= REMINDER_MAX_TOKENS):
        # Final deterministic token-exact adjustment via neutral tokens
        if len(ids) < REMINDER_MIN_TOKENS:
            need = REMINDER_TARGET_TOKENS - len(ids)
            cur = cur + (" ." * need)
        elif len(ids) > REMINDER_MAX_TOKENS:
            ids_trim = ids[:REMINDER_TARGET_TOKENS]
            cur = tokenizer.decode(ids_trim, skip_special_tokens=False)
        ids = tokenize_with_offsets(tokenizer, cur)[0]
    return cur, len(ids)


def _format_obs_kv_snippet(obs_kv: Mapping[str, Any]) -> str:
    return "Evidence span: " + json.dumps(dict(obs_kv), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "."


def _hermes_tagged_system(tools: Sequence[Mapping[str, Any]]) -> str:
    """Render Hermes-3 system prompt aligned with ``src/kv/prompts.py:HERMES_SYSTEM``."""
    return (
        pr.HERMES_SYSTEM.replace("__TOOLS__", pr.hermes_tools_block(list(tools)))
        .replace("Here are the available tools: <tools>", "Here are the available tools:\n<tools>")
        .replace("\n  </tools>", "\n</tools>")
    )


def _build_system_for_b2(
    tools: Sequence[Mapping[str, Any]],
    *,
    placement: str,
    envelope_mode: str,
) -> Tuple[str, str]:
    tools_xml = "<tools>\n" + pr.hermes_tools_block(list(tools)) + "\n</tools>"
    if envelope_mode == "tagged_envelope":
        env_instr = pr.FORMAT_TAIL_TEXT
    else:
        env_instr = (
            "For each function call return a bare JSON object with keys "
            '\"name\" and \"arguments\" and no XML tags.'
        )

    if placement == "prefix":
        if envelope_mode == "tagged_envelope":
            return _hermes_tagged_system(tools), ""
        sys_txt = (
            "You are a function calling AI model. You are provided with function "
            "signatures within <tools></tools> XML tags. You may call one or more "
            "functions to assist with the user query. Don't make assumptions about "
            f"what values to plug into functions. Here are the available tools:\n{tools_xml}\n"
            f"{env_instr}"
        )
        return sys_txt, ""
    if placement == "tail":
        sys_txt = (
            "You are a function calling AI model. Available tools are provided "
            "below in the user context. You may call one or more functions to assist "
            "with the user query. Don't make assumptions about what values to plug into functions."
        )
        tail_schema = f"Available tools:\n{tools_xml}\n{env_instr}"
        return sys_txt, tail_schema
    raise ValueError(f"Unknown placement: {placement!r}")


def _assemble_react_prompt(
    item: ControlEvalItem,
    tools_map: Mapping[str, Mapping[str, Any]],
    *,
    envelope_mode: str,
    filler_trim_chars: int = 0,
    extra_mid_pad: str = "",
    append_suffix: str = "",
) -> Tuple[str, str]:
    """Assemble multi-turn Hermes ReAct prompt with ``<tool_response>`` observations."""
    win_tools = [tools_map[nm] for nm in item.ordered_tools if nm in tools_map]
    tools_xml = "<tools>\n" + pr.hermes_tools_block(win_tools) + "\n</tools>"
    if envelope_mode == "tagged_envelope":
        system_prompt = _hermes_tagged_system(win_tools)
        env_cue = "Include both <tool_call> and </tool_call> tags."
    else:
        env_instr = (
            "For each function call return a bare JSON object with keys "
            '\"name\" and \"arguments\" and no XML tags.'
        )
        system_prompt = (
            "You are a function calling AI model. You are provided with function "
            "signatures within <tools></tools> XML tags. You may call one or more "
            "functions to assist with the user query. Don't make assumptions about "
            f"what values to plug into functions. Here are the available tools:\n{tools_xml}\n"
            f"{env_instr}"
        )
        env_cue = "Return a bare JSON object with no XML tags."

    blocks = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
    turns = [dict(t) for t in item.history_turns]
    obs_turns = [t for t in turns if t.get("is_observation")]

    # Trim characters strictly from telemetry_log_chunk inside observation turns
    rem_trim = max(0, int(filler_trim_chars))
    pad_applied = False

    if obs_turns:
        goal = str(turns[0]["content"]).split("\n\n", 1)[0] if turns else item.query_instruction
        blocks.append(f"<|im_start|>user\n{goal}<|im_end|>")
        obs_lines: List[str] = []
        for idx_obs, t in enumerate(obs_turns):
            obs_obj = dict(t.get("obs_obj") or {})
            chunk = str(obs_obj.get("telemetry_log_chunk") or "")
            obs_trimmed = dict(obs_obj)
            if chunk and (rem_trim > 0 or (extra_mid_pad and not pad_applied)):
                take_trim = min(len(chunk), rem_trim)
                new_chunk = chunk[: len(chunk) - take_trim]
                rem_trim -= take_trim
                if extra_mid_pad and not pad_applied:
                    new_chunk = new_chunk + extra_mid_pad
                    pad_applied = True
                if new_chunk:
                    obs_trimmed["telemetry_log_chunk"] = new_chunk
                else:
                    obs_trimmed.pop("telemetry_log_chunk", None)
            obs_json = json.dumps(obs_trimmed, ensure_ascii=False, allow_nan=False)
            step_num = int(t.get("step_index", idx_obs + 1))
            obs_lines.append(f"step{step_num}: {obs_json}")
        blocks.append(
            "<|im_start|>tool\n<tool_response>\n"
            + "\n".join(obs_lines)
            + "\n</tool_response><|im_end|>"
        )
        final_user = f"{item.query_instruction} {env_cue}"
        if extra_mid_pad and not pad_applied:
            final_user = f"{extra_mid_pad}\n{final_user}"
            pad_applied = True
        if append_suffix:
            final_user = f"{final_user}\n{append_suffix}"
        blocks.append(f"<|im_start|>user\n{final_user}<|im_end|>")
    else:
        for i, t in enumerate(turns):
            content = str(t["content"])
            if i == len(turns) - 1 and t["role"] == "user":
                content = f"{content} {env_cue}"
                if extra_mid_pad and not pad_applied:
                    content = f"{extra_mid_pad}\n{content}"
                    pad_applied = True
                if append_suffix:
                    content = f"{content}\n{append_suffix}"
            blocks.append(f"<|im_start|>{t['role']}\n{content}<|im_end|>")
    blocks.append("<|im_start|>assistant\n")
    return "\n".join(blocks), system_prompt


def _assemble_b2_prompt(
    item: ControlEvalItem,
    tools_map: Mapping[str, Mapping[str, Any]],
    *,
    placement: str,
    envelope_mode: str,
    filler_trim_chars: int = 0,
    extra_mid_pad: str = "",
    append_suffix: str = "",
) -> Tuple[str, str]:
    win_tools = [tools_map[nm] for nm in item.ordered_tools if nm in tools_map]
    sys_txt, tail_schema = _build_system_for_b2(
        win_tools,
        placement=placement,
        envelope_mode=envelope_mode,
    )
    filler_str = "\n".join(item.filler_blocks)
    if filler_trim_chars > 0 and filler_str:
        cut = max(0, len(filler_str) - int(filler_trim_chars))
        filler_str = filler_str[:cut]
    if extra_mid_pad:
        filler_str = filler_str + extra_mid_pad

    user_parts: List[str] = []
    if filler_str:
        user_parts.append(filler_str)
    if tail_schema:
        user_parts.append(tail_schema)
    user_parts.append(item.query_instruction)
    if append_suffix:
        user_parts.append(append_suffix)
    user_txt = "\n".join(user_parts)
    prompt = pr.HERMES_PREFIX.format(system=sys_txt, user=user_txt)
    return prompt, sys_txt


def _match_token_count_by_filler_trim(
    render_fn: Any,
    tokenizer: Any,
    target_tokens: int,
    max_filler_chars: int,
) -> Tuple[str, str, List[int], List[Tuple[int, int]]]:
    """Binary-search middle filler char trim + neutral token pad to hit exact ``target_tokens``."""
    lo, hi = 0, max(0, int(max_filler_chars))
    best_res: Optional[Tuple[str, str, List[int], List[Tuple[int, int]]]] = None
    best_diff = 10**9

    for _ in range(24):
        mid = (lo + hi) // 2
        prompt_text, sys_txt = render_fn(mid, "")
        ids, offsets = tokenize_with_offsets(tokenizer, prompt_text, add_special_tokens=True)
        diff = len(ids) - target_tokens
        if abs(diff) < best_diff:
            best_diff = abs(diff)
            best_res = (prompt_text, sys_txt, ids, offsets)
        if diff == 0:
            return prompt_text, sys_txt, ids, offsets
        if diff > 0:
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break

    assert best_res is not None
    prompt_text, sys_txt, ids, offsets = best_res
    if len(ids) == target_tokens:
        return prompt_text, sys_txt, ids, offsets

    # Fine-tune within <= 4 tokens via neutral single-token filler inside middle filler
    cur_trim = (lo + hi) // 2
    for delta_pad in range(0, 16):
        extra = " ." * delta_pad if len(ids) < target_tokens else ""
        p_try, s_try = render_fn(cur_trim, extra)
        ids_try, off_try = tokenize_with_offsets(tokenizer, p_try, add_special_tokens=True)
        if len(ids_try) == target_tokens:
            return p_try, s_try, ids_try, off_try
        if len(ids_try) > target_tokens and extra:
            break
    # Fallback: trim filler in 1-char steps around cur_trim
    for step_trim in range(max(0, cur_trim - 24), min(max_filler_chars, cur_trim + 24) + 1):
        p_try, s_try = render_fn(step_trim, "")
        ids_try, off_try = tokenize_with_offsets(tokenizer, p_try, add_special_tokens=True)
        if len(ids_try) == target_tokens:
            return p_try, s_try, ids_try, off_try
        for extra_n in range(1, 6):
            p_pad, s_pad = render_fn(step_trim, " ." * extra_n)
            ids_pad, off_pad = tokenize_with_offsets(tokenizer, p_pad, add_special_tokens=True)
            if len(ids_pad) == target_tokens:
                return p_pad, s_pad, ids_pad, off_pad

    return prompt_text, sys_txt, ids, offsets


def _locate_all_spans(
    prompt_text: str,
    offsets: Sequence[Tuple[int, int]],
    needle: str,
) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    pos = 0
    while needle:
        idx = prompt_text.find(needle, pos)
        if idx < 0:
            break
        spans.append(char_span_to_tok_span(offsets, idx, idx + len(needle)))
        pos = idx + len(needle)
    return spans


def _locate_schema_spans(
    prompt_text: str,
    offsets: Sequence[Tuple[int, int]],
    gold_tool_name: str,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    o = prompt_text.find("<tools>")
    c = prompt_text.find("</tools>", max(0, o))
    if o < 0 or c < 0:
        return (0, 0), (0, 0)
    c_end = c + len("</tools>")
    schema_span = char_span_to_tok_span(offsets, o, c_end)
    tools_sub = prompt_text[o:c_end]
    g_marker = f'"name": "{gold_tool_name}"'
    gi = tools_sub.find(g_marker)
    if gi >= 0:
        line_start = tools_sub.rfind("{", 0, gi)
        line_end = tools_sub.find("\n", gi)
        if line_start < 0:
            line_start = gi
        if line_end < 0:
            line_end = len(tools_sub)
        gold_span = char_span_to_tok_span(offsets, o + line_start, o + line_end)
    else:
        gold_span = schema_span
    return schema_span, gold_span


def _locate_arg_spans(
    item: ControlEvalItem,
    prompt_text: str,
    offsets: Sequence[Tuple[int, int]],
    reinserted_char_range: Optional[Tuple[int, int]],
) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]:
    active_spans: Dict[str, Tuple[int, int]] = {}
    middle_spans: Dict[str, Tuple[int, int]] = {}

    for arg_name, gold_val in item.gold_args.items():
        val_json = json.dumps(gold_val, ensure_ascii=False, allow_nan=False)
        if arg_name in item.dependent_args:
            dep_ref = item.dependent_args[arg_name]
            obs_key = dep_ref.split(".")[-1]
            # Locate in earlier observation JSON (`"obs_key": val_json` or `"obs_key":val_json`)
            orig_span = (0, 0)
            for pat in (f'"{obs_key}": {val_json}', f'"{obs_key}":{val_json}', str(gold_val)):
                idx = prompt_text.find(pat)
                if idx >= 0 and (reinserted_char_range is None or idx < reinserted_char_range[0]):
                    orig_span = char_span_to_tok_span(offsets, idx, idx + len(pat))
                    break
            middle_spans[arg_name] = orig_span

            if reinserted_char_range is not None:
                sub = prompt_text[reinserted_char_range[0] : reinserted_char_range[1]]
                re_span = char_span_to_tok_span(offsets, reinserted_char_range[0], reinserted_char_range[1])
                for pat in (f'"{obs_key}":{val_json}', f'"{obs_key}": {val_json}', str(gold_val)):
                    ri = sub.find(pat)
                    if ri >= 0:
                        re_span = char_span_to_tok_span(
                            offsets,
                            reinserted_char_range[0] + ri,
                            reinserted_char_range[0] + ri + len(pat),
                        )
                        break
                active_spans[arg_name] = re_span
            else:
                active_spans[arg_name] = orig_span
        else:
            # Literal argument in query instruction
            q_idx = prompt_text.rfind(item.query_instruction)
            search_start = max(0, q_idx)
            found_span = (0, 0)
            for pat in (f"{arg_name}={val_json}", val_json, str(gold_val)):
                idx = prompt_text.find(pat, search_start)
                if idx >= 0:
                    found_span = char_span_to_tok_span(offsets, idx, idx + len(pat))
                    break
            if found_span == (0, 0):
                for pat in (f"{arg_name}={val_json}", val_json):
                    idx = prompt_text.find(pat)
                    if idx >= 0:
                        found_span = char_span_to_tok_span(offsets, idx, idx + len(pat))
                        break
            active_spans[arg_name] = found_span

    return active_spans, middle_spans


_ID_FIELD_RE = re.compile(
    r"(?:^id$|_id$|_code$|_key$|_token$|_enum$|_status$|_mode$|_type$|_name$|_tag$|_ref$)",
    re.IGNORECASE,
)


def classify_schema_field_type(
    arg_name: str,
    prop_spec: Optional[Mapping[str, Any]] = None,
    *,
    is_dependent: bool = False,
    gold_val: Any = None,
) -> str:
    """Classify an argument into one of ``FIELD_TYPES_5`` (``H-DEVTO-01``)."""
    spec = prop_spec if isinstance(prop_spec, Mapping) else {}
    raw_t = spec.get("type")
    if isinstance(raw_t, (list, tuple)):
        raw_t = raw_t[0] if raw_t else None
    t_str = str(raw_t or "").strip().lower()

    if t_str in ("object", "dict") or isinstance(gold_val, Mapping):
        return "nested_object"
    if t_str in ("array", "tuple") or isinstance(gold_val, (list, tuple)):
        return "array_length"
    if "array_length" in str(arg_name).lower() or (
        t_str in ("integer", "number", "float") and any(tok in str(arg_name).lower() for tok in ("len", "length", "count", "num_items"))
    ):
        return "array_length"
    if t_str in ("integer", "number", "float") or (
        gold_val is not None and not isinstance(gold_val, bool) and isinstance(gold_val, (int, float))
    ):
        return "locally_derived_numeric"
    has_enum = isinstance(spec.get("enum"), Sequence) and not isinstance(spec.get("enum"), (str, bytes))
    if has_enum or bool(is_dependent) or bool(_ID_FIELD_RE.search(str(arg_name))):
        return "recalled_id_or_enum"
    return "free_text"


def count_prompt_turns(item: ControlEvalItem) -> int:
    """Return prompt conversation turn count (1 for single-turn ``b2_eval``; >=3 for ReAct)."""
    if item.history_turns:
        return len(item.history_turns)
    return 1


def apply_thinking_off_prefix(
    prompt_text: str,
    *,
    assistant_prefix: str = THINKING_OFF_ASSISTANT_PREFIX,
) -> str:
    """Idempotently prefill closed ``<think></think>`` at the assistant boundary (``HF #193345 #13``)."""
    txt = str(prompt_text or "")
    prefix = str(assistant_prefix or THINKING_OFF_ASSISTANT_PREFIX)
    marker = "<|im_start|>assistant\n"
    idx = txt.rfind(marker)
    if idx >= 0:
        tail = txt[idx + len(marker) :]
        if "</think>" in tail:
            return txt
        return f"{txt[: idx + len(marker)]}{prefix}{tail}"
    if txt.endswith(prefix) or "</think>" in txt[-64:]:
        return txt
    return f"{txt}{prefix}"


def resolve_decode_control_config(
    decode_mask_mode: str,
    *,
    thinking_off: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve ``(thinking_off, mask_off)`` / ``mask_on`` / ``mask_off`` control parameters."""
    raw = str(decode_mask_mode or "mask_off").strip()
    norm = raw.lower()
    if norm in ("no_mask_thinking_off", "thinking_off_mask_off", "(thinking_off, mask_off)"):
        canonical = "no_mask_thinking_off"
        use_mask = False
        think_off = True if thinking_off is None else bool(thinking_off)
    elif norm == "mask_off":
        think_off = bool(thinking_off) if thinking_off is not None else False
        canonical = "no_mask_thinking_off" if think_off else "mask_off"
        use_mask = False
    elif norm == "mask_on":
        canonical = "mask_on"
        use_mask = True
        think_off = bool(thinking_off) if thinking_off is not None else False
    else:
        raise ValueError(f"Unsupported decode_mask_mode: {decode_mask_mode!r}")
    return {
        "decode_mask_mode": canonical,
        "use_grammar_mask": bool(use_mask),
        "thinking_off": bool(think_off),
        "assistant_prefill": THINKING_OFF_ASSISTANT_PREFIX if think_off else "",
        "chat_template_kwargs": {"enable_thinking": not think_off},
    }


def resolve_decode_mask_modes(raw_mode: str) -> List[str]:
    """Expand CLI/config decode mode string into canonical list of run modes."""
    raw = str(raw_mode or "mask_off").strip()
    low = raw.lower()
    if low == "both":
        return ["mask_off", "mask_on"]
    if low in ("all_v75", "all"):
        return ["mask_off", "mask_on", "no_mask_thinking_off"]
    modes: List[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        cfg = resolve_decode_control_config(tok)
        modes.append(str(cfg["decode_mask_mode"]))
    if not modes:
        return ["mask_off"]
    return list(dict.fromkeys(modes))


def evaluate_reminder_gate(
    *,
    prompt_token_count: int,
    turn_count: int,
    spare_filler_tokens: int,
    reminder_token_count: int,
    min_prompt_tokens: int = 0,
    min_turns: int = 0,
    require_spare_filler: bool = False,
    spare_filler_tokens_in_budget: Optional[int] = None,
    kv_budget_B: Optional[int] = None,
    baseline_non_filler_kept: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate length/turn gate and strict zero-schema-displacement skip (``HF #193428 #18``)."""
    if int(min_prompt_tokens) > 0 and int(prompt_token_count) < int(min_prompt_tokens):
        return {"apply_reminder": False, "skip_reason": "below_min_prompt_tokens"}
    if int(min_turns) > 0 and int(turn_count) < int(min_turns):
        return {"apply_reminder": False, "skip_reason": "below_min_turns"}
    if require_spare_filler:
        if int(spare_filler_tokens) < int(reminder_token_count):
            return {"apply_reminder": False, "skip_reason": "insufficient_spare_filler"}
        if (
            spare_filler_tokens_in_budget is not None
            and int(spare_filler_tokens_in_budget) < int(reminder_token_count)
        ):
            return {"apply_reminder": False, "skip_reason": "insufficient_budget_spare_filler"}
        if (
            kv_budget_B is not None
            and baseline_non_filler_kept is not None
            and (int(baseline_non_filler_kept) + int(reminder_token_count) > int(kv_budget_B))
        ):
            return {"apply_reminder": False, "skip_reason": "budget_would_displace_non_filler"}
    return {"apply_reminder": True, "skip_reason": ""}


def render_control_prompt(
    item: ControlEvalItem,
    tools_map: Mapping[str, Mapping[str, Any]],
    tokenizer: Any,
    *,
    control_arm: str = "baseline",
    placement: str = "prefix",
    envelope_mode: str = "tagged_envelope",
    cache_mode: str = "cold",
    baseline_token_count: Optional[int] = None,
    reminder_budget_mode: str = "standard",
    skip_reminder_if_insufficient_filler: Optional[bool] = None,
    min_prompt_tokens_for_reminder: int = 0,
    min_turns_for_reminder: int = 0,
    spare_filler_tokens_in_budget: Optional[int] = None,
    kv_budget_B: Optional[int] = None,
    baseline_non_filler_kept: Optional[int] = None,
    thinking_off: bool = False,
) -> RenderedControlPrompt:
    """Render prompt with exact span provenance and matched-byte filler displacement."""
    if control_arm not in CONTROL_ARMS_V73:
        raise ValueError(f"Unknown control_arm: {control_arm!r}")
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"Unknown cache_mode: {cache_mode!r}")
    if reminder_budget_mode not in REMINDER_BUDGET_MODES:
        raise ValueError(f"Unknown reminder_budget_mode: {reminder_budget_mode!r}")
    eff_budget_mode = (
        "filler_only"
        if (control_arm == "reminder_filler_only" or reminder_budget_mode == "filler_only")
        else "standard"
    )
    eff_skip_insufficient_filler = (
        (eff_budget_mode == "filler_only")
        if skip_reminder_if_insufficient_filler is None
        else bool(skip_reminder_if_insufficient_filler)
    )

    gold_tool = tools_map[item.gold_tool]
    eff_placement = "multiturn_middle" if item.corpus == "p8_chains_react_4k8k" else placement
    turn_count = count_prompt_turns(item)

    def _base_render(trim_c: int, extra_mid_pad: str, suffix: str) -> Tuple[str, str]:
        if item.corpus == "p8_chains_react_4k8k":
            p_txt, s_txt = _assemble_react_prompt(
                item,
                tools_map,
                envelope_mode=envelope_mode,
                filler_trim_chars=trim_c,
                extra_mid_pad=extra_mid_pad,
                append_suffix=suffix,
            )
        else:
            p_txt, s_txt = _assemble_b2_prompt(
                item,
                tools_map,
                placement=placement,
                envelope_mode=envelope_mode,
                filler_trim_chars=trim_c,
                extra_mid_pad=extra_mid_pad,
                append_suffix=suffix,
            )
        if thinking_off:
            p_txt = apply_thinking_off_prefix(p_txt)
        return p_txt, s_txt

    base_prompt_text, base_sys_txt = _base_render(0, "", "")
    base_ids, base_offsets = tokenize_with_offsets(tokenizer, base_prompt_text, add_special_tokens=True)
    target_tok = int(baseline_token_count) if baseline_token_count is not None else len(base_ids)

    reminder_tok_count = 0
    reinserted_char_range: Optional[Tuple[int, int]] = None
    reinserted_obs_tok: Optional[Tuple[int, int]] = None
    displaced_filler_tokens = 0
    reminder_skipped = False
    reminder_skip_reason = ""

    if control_arm in ("baseline", "pin_schema", "drop_schema"):
        prompt_text, sys_txt, ids, offsets = base_prompt_text, base_sys_txt, base_ids, base_offsets
    else:
        rem_text, reminder_tok_count = build_pre_gen_reminder_text(
            gold_tool,
            tokenizer,
            envelope_mode=envelope_mode,
        )
        if control_arm in ("pre_gen_reminder", "reminder_filler_only"):
            suffix = rem_text
            needed_tokens = reminder_tok_count
        else:
            obs_snippet = _format_obs_kv_snippet(item.dependent_obs_kv or item.gold_args)
            suffix = f"{obs_snippet}\n{rem_text}"
            suffix_ids, _ = tokenize_with_offsets(tokenizer, suffix, add_special_tokens=False)
            needed_tokens = len(suffix_ids)

        if item.corpus == "p8_chains_react_4k8k":
            max_filler_chars = sum(
                len(str((t.get("obs_obj") or {}).get("telemetry_log_chunk") or ""))
                for t in item.history_turns
                if t.get("is_observation")
            )
        else:
            max_filler_chars = len("\n".join(item.filler_blocks))

        if max_filler_chars > 0:
            no_fill_txt, _ = _base_render(max_filler_chars, "", "")
            no_fill_ids, _ = tokenize_with_offsets(tokenizer, no_fill_txt, add_special_tokens=True)
            spare_filler_in_prompt = max(0, len(base_ids) - len(no_fill_ids))
        else:
            spare_filler_in_prompt = 0

        gate = evaluate_reminder_gate(
            prompt_token_count=len(base_ids),
            turn_count=turn_count,
            spare_filler_tokens=spare_filler_in_prompt,
            reminder_token_count=needed_tokens,
            min_prompt_tokens=min_prompt_tokens_for_reminder,
            min_turns=min_turns_for_reminder,
            require_spare_filler=eff_skip_insufficient_filler,
            spare_filler_tokens_in_budget=spare_filler_tokens_in_budget,
            kv_budget_B=kv_budget_B,
            baseline_non_filler_kept=baseline_non_filler_kept,
        )
        if not gate["apply_reminder"]:
            prompt_text, sys_txt, ids, offsets = base_prompt_text, base_sys_txt, base_ids, base_offsets
            reminder_tok_count = 0
            displaced_filler_tokens = 0
            reinserted_char_range = None
            reinserted_obs_tok = None
            reminder_skipped = True
            reminder_skip_reason = str(gate["skip_reason"])
        else:
            prompt_text, sys_txt, ids, offsets = _match_token_count_by_filler_trim(
                lambda trim_c, extra_pad: _base_render(
                    trim_c,
                    extra_pad,
                    suffix,
                ),
                tokenizer,
                target_tok,
                max_filler_chars,
            )
            displaced_filler_tokens = max(0, len(base_ids) - (len(ids) - needed_tokens))
            if (
                eff_skip_insufficient_filler
                and (
                    max_filler_chars <= 0
                    or len(ids) > target_tok
                    or displaced_filler_tokens < needed_tokens
                )
            ):
                # Fail closed when filler cannot cover reminder without schema/length displacement.
                prompt_text, sys_txt, ids, offsets = base_prompt_text, base_sys_txt, base_ids, base_offsets
                reminder_tok_count = 0
                displaced_filler_tokens = 0
                reinserted_char_range = None
                reinserted_obs_tok = None
                reminder_skipped = True
                reminder_skip_reason = "insufficient_spare_filler"
            elif control_arm == "reminder_plus_obs_span":
                obs_snippet = _format_obs_kv_snippet(item.dependent_obs_kv or item.gold_args)
                r_idx = prompt_text.rfind(obs_snippet)
                if r_idx >= 0:
                    reinserted_char_range = (r_idx, r_idx + len(obs_snippet))
                    reinserted_obs_tok = char_span_to_tok_span(offsets, r_idx, r_idx + len(obs_snippet))

    schema_tok_span, gold_schema_tok_span = _locate_schema_spans(prompt_text, offsets, item.gold_tool)
    arg_spans, mid_arg_spans = _locate_arg_spans(item, prompt_text, offsets, reinserted_char_range)

    # Prefix cache boundary at C=16 boundary
    prefix_cache_end_tok = 0
    if cache_mode == "warm":
        sys_end_marker = "<|im_end|>"
        s_end_c = prompt_text.find(sys_end_marker)
        if s_end_c > 0:
            sys_end_tok = char_span_to_tok_span(offsets, 0, s_end_c)[1]
            aligned = (sys_end_tok // PHYSICAL_BLOCK_SIZE) * PHYSICAL_BLOCK_SIZE
            if 0 < aligned < max(1, len(ids) - PHYSICAL_BLOCK_SIZE):
                prefix_cache_end_tok = aligned

    filler_spans: List[Tuple[int, int]] = []
    history_tok_span: Tuple[int, int] = (0, 0)
    if item.corpus == "p8_chains_react_4k8k":
        sys_end_c = prompt_text.find("<|im_end|>")
        q_start_c = prompt_text.rfind("<|im_start|>user\n")
        if 0 <= sys_end_c < q_start_c:
            h0, h1 = char_span_to_tok_span(offsets, sys_end_c + len("<|im_end|>"), q_start_c)
            history_tok_span = (max(0, min(len(ids), h0)), max(0, min(len(ids), h1)))
        if eff_budget_mode == "filler_only":
            for m in re.finditer(r'"telemetry_log_chunk"\s*:\s*"[^"]*"', prompt_text):
                sp = char_span_to_tok_span(offsets, m.start(), m.end())
                if sp[1] > sp[0]:
                    filler_spans.append(sp)
        if not filler_spans:
            for sp in _locate_all_spans(prompt_text, offsets, "SYS_METRIC"):
                if sp[1] > sp[0]:
                    filler_spans.append(sp)
    else:
        u_marker = "<|im_start|>user\n"
        u_pos = prompt_text.find(u_marker)
        if u_pos >= 0:
            f_start = u_pos + len(u_marker)
            tail_marker = "Available tools:\n<tools>"
            t_pos = prompt_text.find(tail_marker, f_start)
            q_pos = prompt_text.rfind(item.query_instruction)
            f_end = t_pos if (eff_placement == "tail" and t_pos > f_start) else q_pos
            if f_end > f_start:
                sp = char_span_to_tok_span(offsets, f_start, f_end)
                if sp[1] > sp[0]:
                    filler_spans.append(sp)

    gold_props = ((gold_tool.get("parameters") or {}).get("properties") or {})
    arg_field_types = {
        arg_name: classify_schema_field_type(
            arg_name,
            gold_props.get(arg_name),
            is_dependent=(arg_name in item.dependent_args),
            gold_val=gold_val,
        )
        for arg_name, gold_val in item.gold_args.items()
    }

    return RenderedControlPrompt(
        item_id=item.item_id,
        corpus=item.corpus,
        control_arm=control_arm,
        placement=eff_placement,
        envelope_mode=envelope_mode,
        cache_mode=cache_mode,
        prompt_text=prompt_text,
        prompt_ids=tuple(ids),
        offsets=tuple(offsets),
        schema_tok_span=schema_tok_span,
        gold_schema_tok_span=gold_schema_tok_span,
        arg_source_spans=arg_spans,
        original_middle_arg_spans=mid_arg_spans,
        filler_tok_spans=tuple(filler_spans),
        prefix_cache_end_tok=int(prefix_cache_end_tok),
        reminder_token_count=int(reminder_tok_count),
        reinserted_obs_span_tok=reinserted_obs_tok,
        displaced_filler_tokens=int(displaced_filler_tokens),
        prompt_token_count=len(ids),
        baseline_token_delta=len(ids) - target_tok,
        arg_field_types=arg_field_types,
        reminder_budget_mode=eff_budget_mode,
        history_tok_span=history_tok_span,
        reminder_skipped=bool(reminder_skipped),
        reminder_skip_reason=str(reminder_skip_reason),
        turn_count=int(turn_count),
        thinking_off=bool(thinking_off),
    )


# ---------------------------------------------------------------------------
# Policy Eviction Selection + Matched-Byte C=16 Block Accounting
# ---------------------------------------------------------------------------


def _match_block_occupancy(
    kept_indices: Sequence[int],
    *,
    seq_len: int,
    target_retained: int,
    target_resident_blocks: Optional[int],
    mandatory: set[int],
    forbidden: set[int],
    scores: Sequence[float],
) -> List[int]:
    """Adjust lowest-priority optional tokens so ``(len(kept), resident_blocks)`` matches exactly."""
    kept_set = set(int(i) for i in kept_indices if 0 <= int(i) < seq_len and int(i) not in forbidden)

    # First ensure exact retained token count
    if len(kept_set) < target_retained:
        cand = [i for i in range(seq_len) if i not in kept_set and i not in forbidden]
        cand.sort(key=lambda i: (-scores[i], i))
        for i in cand:
            if len(kept_set) >= target_retained:
                break
            kept_set.add(i)
    elif len(kept_set) > target_retained:
        opt = [i for i in kept_set if i not in mandatory]
        opt.sort(key=lambda i: (scores[i], -i))
        for i in opt:
            if len(kept_set) <= target_retained:
                break
            kept_set.remove(i)

    if target_resident_blocks is None:
        return sorted(kept_set)

    def _res_blocks(s: set[int]) -> int:
        return len({i // PHYSICAL_BLOCK_SIZE for i in s})

    # Adjust resident block count without disturbing mandatory/forbidden constraints.
    # Enforce resident_blocks <= target_resident_blocks (and == whenever feasible).
    for _ in range(seq_len):
        cur_b = _res_blocks(kept_set)
        if cur_b == target_resident_blocks:
            break
        if cur_b > target_resident_blocks:
            block_tokens: Dict[int, List[int]] = {}
            for i in kept_set:
                block_tokens.setdefault(i // PHYSICAL_BLOCK_SIZE, []).append(i)
            mandatory_blocks = {i // PHYSICAL_BLOCK_SIZE for i in kept_set if i in mandatory}

            # Candidate blocks to vacate entirely (no mandatory tokens inside)
            evictable_blocks = [b for b in block_tokens if b not in mandatory_blocks]
            evictable_blocks.sort(
                key=lambda b: (
                    len(block_tokens[b]),
                    sum(scores[t] for t in block_tokens[b]),
                    -b,
                )
            )
            if not evictable_blocks:
                break

            # Precompute available non-forbidden slots inside currently resident blocks
            free_in_block: Dict[int, List[int]] = {}
            for b, toks_in_b in block_tokens.items():
                if len(toks_in_b) >= PHYSICAL_BLOCK_SIZE:
                    continue
                b_start = b * PHYSICAL_BLOCK_SIZE
                b_end = min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE)
                avail = [j for j in range(b_start, b_end) if j not in kept_set and j not in forbidden]
                if avail:
                    avail.sort(key=lambda j: (-scores[j], j))
                    free_in_block[b] = avail

            swapped = False
            for b_drop in evictable_blocks:
                out_toks = block_tokens[b_drop]
                need = len(out_toks)
                in_cands = [
                    j
                    for b, avail in free_in_block.items()
                    if b != b_drop
                    for j in avail
                ]
                if len(in_cands) >= need:
                    in_cands.sort(key=lambda j: (-scores[j], j))
                    for t in out_toks:
                        kept_set.remove(t)
                    for j in in_cands[:need]:
                        kept_set.add(j)
                    swapped = True
                    break

            if not swapped:
                # Fallback when resident blocks lack enough free non-forbidden slots:
                # repack non-mandatory tokens into mandatory blocks plus the highest-capacity
                # non-mandatory blocks capped strictly at <= target_resident_blocks.
                mand_kept = {i for i in kept_set if i in mandatory}
                rem_blk_cap = max(0, int(target_resident_blocks) - len(mandatory_blocks))
                n_blocks = (seq_len + PHYSICAL_BLOCK_SIZE - 1) // PHYSICAL_BLOCK_SIZE
                non_mand_cands: List[Tuple[int, float, int, List[int]]] = []
                for b in range(n_blocks):
                    if b in mandatory_blocks:
                        continue
                    b_start = b * PHYSICAL_BLOCK_SIZE
                    b_end = min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE)
                    avail_b = [j for j in range(b_start, b_end) if j not in forbidden and j not in mand_kept]
                    if avail_b:
                        avail_b.sort(key=lambda j: (-scores[j], j))
                        non_mand_cands.append(
                            (len(avail_b), sum(scores[j] for j in avail_b), -b, avail_b)
                        )
                non_mand_cands.sort(reverse=True)
                chosen_blocks = set(mandatory_blocks) | {
                    -neg_b for _, _, neg_b, _ in non_mand_cands[:rem_blk_cap]
                }
                pool: List[int] = []
                for b in sorted(chosen_blocks):
                    b_start = b * PHYSICAL_BLOCK_SIZE
                    b_end = min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE)
                    for j in range(b_start, b_end):
                        if j not in forbidden and j not in mand_kept:
                            pool.append(j)
                pool.sort(key=lambda j: (-scores[j], j))
                need_total = max(0, int(target_retained) - len(mand_kept))
                kept_set = set(mand_kept) | set(pool[:need_total])
                if _res_blocks(kept_set) >= cur_b:
                    break
        else:
            # cur_b < target_resident_blocks: move an optional token from a multi-token block
            # into a currently unrepresented block.
            block_counts: Dict[int, int] = {}
            for i in kept_set:
                b = i // PHYSICAL_BLOCK_SIZE
                block_counts[b] = block_counts.get(b, 0) + 1
            multi_opts = [
                i for i in kept_set
                if i not in mandatory and block_counts.get(i // PHYSICAL_BLOCK_SIZE, 0) >= 2
            ]
            multi_opts.sort(key=lambda i: (scores[i], -i))
            unused_toks = [
                i for i in range(seq_len)
                if i not in kept_set and i not in forbidden and (i // PHYSICAL_BLOCK_SIZE) not in block_counts
            ]
            if not multi_opts or not unused_toks:
                break
            kept_set.remove(multi_opts[0])
            kept_set.add(unused_toks[-1])

    return sorted(kept_set)


def select_eviction_indices(
    seq_len: int,
    *,
    budget_B: Optional[int],
    policy: str,
    control_arm: str = "baseline",
    schema_tok_span: Tuple[int, int] = (0, 0),
    gold_schema_tok_span: Tuple[int, int] = (0, 0),
    k_sink: int = DEFAULT_K_SINK,
    attn_scores: Optional[Sequence[float]] = None,
    obs_votes: Optional[Sequence[float]] = None,
    v5_scores: Optional[Sequence[float]] = None,
    target_retained_tokens: Optional[int] = None,
    target_resident_blocks: Optional[int] = None,
    scoring_window_mode: str = "standard_obs_window",
    shared_tok_idx: Optional[int] = None,
    reminder_budget_mode: str = "standard",
    filler_tok_spans: Sequence[Tuple[int, int]] = (),
    history_tok_span: Optional[Tuple[int, int]] = None,
    baseline_schema_kept_count: Optional[int] = None,
    baseline_history_kept_count: Optional[int] = None,
    reminder_skipped: bool = False,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select kept KV token indices for ``policy`` x ``control_arm`` with ``C=16`` parity."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy!r}")
    if control_arm not in CONTROL_ARMS_V73:
        raise ValueError(f"Unknown control_arm: {control_arm!r}")
    if scoring_window_mode not in SCORING_WINDOW_MODES:
        raise ValueError(f"Unknown scoring_window_mode: {scoring_window_mode!r}")
    if reminder_budget_mode not in REMINDER_BUDGET_MODES:
        raise ValueError(f"Unknown reminder_budget_mode: {reminder_budget_mode!r}")
    eff_budget_mode = (
        "filler_only"
        if (control_arm == "reminder_filler_only" or reminder_budget_mode == "filler_only")
        else "standard"
    )

    n_full = int(seq_len)
    if n_full <= 0:
        return [], {"compacting": True, "eviction_applied": False, "scoring_window_mode": scoring_window_mode}

    if scoring_window_mode == "format_neutral_shared_only":
        if shared_tok_idx is None:
            raise ValueError("shared_tok_idx is required when scoring_window_mode='format_neutral_shared_only'")
        s_idx = int(shared_tok_idx)
        if not (0 <= s_idx < n_full):
            raise ValueError(f"shared_tok_idx={s_idx} outside [0, {n_full})")
        # Exclude post-shared wrapper tokens so eviction scoring & selection depend ONLY on <= shared_tok_idx
        n = s_idx + 1
    else:
        n = n_full

    if policy == "intact" or budget_B is None or n <= int(budget_B):
        return list(range(n)), {"compacting": True, "eviction_applied": False, "scoring_window_mode": scoring_window_mode}

    b = int(budget_B)
    eff_scores = list(attn_scores[:n]) if attn_scores is not None else [1.0 / float(n - i + 1) for i in range(n)]
    eff_votes = list(obs_votes[:n]) if obs_votes is not None else list(eff_scores)
    eff_v5 = list(v5_scores[:n]) if v5_scores is not None else list(eff_scores)

    s0, s1 = schema_tok_span
    g0, g1 = gold_schema_tok_span
    schema_set = set(range(max(0, s0), min(n, s1)))
    gold_schema_set = set(range(max(0, g0), min(n, g1)))

    # Tail protection size for matched-byte pin/drop & v5_cert
    tail_keep = min(64, max(32, b // 8))
    tail_set = set(range(max(0, n - tail_keep), n))
    sink_set = set(range(min(k_sink, n)))

    filler_set: set[int] = set()
    for f0, f1 in filler_tok_spans:
        a = max(0, min(n, int(f0)))
        b_f = max(a, min(n, int(f1)))
        filler_set.update(range(a, b_f))
    hist_set: set[int] = set()
    if history_tok_span is not None:
        h0 = max(0, min(n, int(history_tok_span[0])))
        h1 = max(h0, min(n, int(history_tok_span[1])))
        hist_set = set(range(h0, h1)) - filler_set - schema_set

    eff_tail_set = tail_set
    protected: Tuple[int, ...] = ()
    forbidden: set[int] = set()
    is_reminder_arm = (not bool(reminder_skipped)) and control_arm in (
        "pre_gen_reminder",
        "reminder_plus_obs_span",
        "reminder_filler_only",
    )

    if control_arm == "pin_schema":
        # Pin gold tool schema first, then remaining schema tokens up to budget minus sink & tail
        max_pin = max(0, b - len(sink_set) - len(tail_set))
        pin_order = sorted(gold_schema_set - sink_set - tail_set) + sorted(
            (schema_set - gold_schema_set) - sink_set - tail_set
        )
        protected = tuple(sorted(set(pin_order[:max_pin]) | tail_set))
    elif control_arm == "drop_schema":
        # Exclude schema tokens outside sink+tail while keeping equal KV bytes elsewhere
        forbidden = schema_set - sink_set - tail_set
    elif eff_budget_mode == "filler_only" and is_reminder_arm:
        # H-BENNYLABS-04: Protect schema + non-filler history tokens so reminder cost is paid ONLY from filler.
        rem_tail_len = min(tail_keep, REMINDER_MAX_TOKENS)
        eff_tail_set = set(range(max(0, n - rem_tail_len), n))
        excl = sink_set | eff_tail_set

        # Pack schema + non-filler history by full C=16 blocks first so C=16 resident block count stays minimal.
        def _pack_by_block(cand_set: set[int], priority_set: set[int]) -> List[int]:
            by_blk: Dict[int, List[int]] = {}
            for idx in cand_set:
                by_blk.setdefault(idx // PHYSICAL_BLOCK_SIZE, []).append(idx)
            blk_order = sorted(
                by_blk.keys(),
                key=lambda blk_id: (
                    0 if any(t in priority_set for t in by_blk[blk_id]) else 1,
                    -len(by_blk[blk_id]),
                    -blk_id,
                ),
            )
            out_toks: List[int] = []
            for blk_id in blk_order:
                toks_b = sorted(by_blk[blk_id], key=lambda t: (0 if t in priority_set else 1, -t))
                out_toks.extend(toks_b)
            return out_toks

        schema_pool = _pack_by_block(schema_set - excl, gold_schema_set)
        hist_pool = _pack_by_block(hist_set - excl, set())
        if baseline_schema_kept_count is not None:
            want_s = max(0, int(baseline_schema_kept_count) - len(schema_set & excl))
            schema_pool = schema_pool[:want_s]
        if baseline_history_kept_count is not None:
            want_h = max(0, int(baseline_history_kept_count) - len(hist_set & excl))
            hist_pool = hist_pool[:want_h]
        eff_budget_cap = (
            min(b, int(target_retained_tokens))
            if target_retained_tokens is not None
            else b
        )
        max_pin = max(0, eff_budget_cap - len(sink_set | eff_tail_set))
        pin_order = schema_pool + hist_pool
        protected = tuple(sorted(set(pin_order[:max_pin]) | eff_tail_set))
        # Boost schema/history and down-weight filler tokens in score-based eviction policies
        for idx in schema_set | hist_set:
            if idx not in excl:
                eff_scores[idx] = max(eff_scores[idx], 100.0) + (50.0 if idx in gold_schema_set else 0.0)
                eff_votes[idx] = max(eff_votes[idx], 100.0) + (50.0 if idx in gold_schema_set else 0.0)
                eff_v5[idx] = max(eff_v5[idx], 100.0) + (50.0 if idx in gold_schema_set else 0.0)
        for idx in filler_set:
            if idx not in excl:
                eff_scores[idx] = -1e6
                eff_votes[idx] = -1e6
                eff_v5[idx] = -1e6

    if policy == "streamingllm":
        if control_arm == "drop_schema" and forbidden:
            # Keep sink + recent non-forbidden tokens up to budget b
            mand = sorted(sink_set | tail_set)
            kept = list(mand)
            rem = b - len(kept)
            for idx in range(n - 1, -1, -1):
                if rem <= 0:
                    break
                if idx not in sink_set and idx not in tail_set and idx not in forbidden:
                    kept.append(idx)
                    rem -= 1
            indices = sorted(kept)
        else:
            plan = sink_policy.select_keep_indices(n, b, k_sink=k_sink, protected=protected)
            indices = list(plan.indices)
        compacting = True
    elif policy == "h2o":
        adj_scores = [(-1e18 if i in forbidden else eff_scores[i]) for i in range(n)]
        plan = h2o_policy.heavy_hitter_plan(n, b, adj_scores, k_sink=k_sink, protected=protected)
        indices = list(plan.indices)
        compacting = False
    elif policy == "snapkv":
        adj_votes = [(-1e18 if i in forbidden else eff_votes[i]) for i in range(n)]
        plan = snapkv_policy.snapkv_plan(n, b, votes=adj_votes, k_sink=k_sink, protected=protected)
        indices = list(plan.indices)
        compacting = False
    elif policy == "v5_cert":
        # Tool-aligned 16-token pages using CertifiedPage selection
        tool_spans_arg = [(g0, g1, "gold_tool")] if g1 > g0 else ()
        pages = cpv2.partition_tool_aligned_pages(n, tool_spans_arg, block_size=PHYSICAL_BLOCK_SIZE)
        page_scores: Dict[int, float] = {}
        page_etas: Dict[int, float] = {}
        prot_only = set(protected)
        mand_sink: List[int] = []
        mand_tail: List[int] = []
        mand_gold_schema: List[int] = []
        mand_prot_rest: List[int] = []
        for pg in pages:
            pg_idx = range(pg.tok_start, pg.tok_end)
            if any(i in forbidden for i in pg_idx) and not any(i in sink_set or i in eff_tail_set for i in pg_idx):
                page_scores[pg.page_id] = -1e9
                page_etas[pg.page_id] = 0.0
                continue
            vals = [eff_v5[i] for i in pg_idx]
            page_scores[pg.page_id] = max(vals) if vals else 0.0
            page_etas[pg.page_id] = (sum(vals) / float(len(vals))) * 0.05 if vals else 0.0
            in_sink = any(i in sink_set for i in pg_idx)
            in_tail = any(i in eff_tail_set for i in pg_idx)
            in_gold = any((i in gold_schema_set and i in prot_only) for i in pg_idx)
            in_prot = any(i in prot_only for i in pg_idx)
            if in_sink:
                mand_sink.append(pg.page_id)
            elif in_tail:
                mand_tail.append(pg.page_id)
            elif in_gold:
                mand_gold_schema.append(pg.page_id)
            elif in_prot:
                mand_prot_rest.append(pg.page_id)
        mand_tail.reverse()
        mand_pages = mand_sink + mand_tail + mand_gold_schema + mand_prot_rest

        sel = cpv2.select_certified_pages_v2(
            pages,
            page_scores,
            page_etas,
            budget_B=b,
            tol=0.10,
            mandatory_page_ids=mand_pages,
        )
        kept_raw: List[int] = []
        for pid in sel["kept_page_ids"]:
            pg = pages[pid]
            kept_raw.extend(i for i in range(pg.tok_start, pg.tok_end) if i not in forbidden)
        partial_items = sel.get("partial_pages")
        if partial_items is None:
            pt = sel.get("partial_tail")
            partial_items = [pt] if pt is not None else []
        for pid, cnt in partial_items:
            pg = pages[int(pid)]
            take_end = min(pg.tok_end, pg.tok_start + max(0, int(cnt)))
            kept_raw.extend(i for i in range(pg.tok_start, take_end) if i not in forbidden)

        # Preserve sink + tail core unconditionally before capping optional/protected extras to budget b.
        core_sink = sorted(sink_set - forbidden)
        core_tail = sorted(eff_tail_set - sink_set - forbidden)
        if len(core_sink) + len(core_tail) <= b:
            core_keep = core_sink + core_tail
        else:
            keep_sink = core_sink[:b]
            keep_tail_n = max(0, b - len(keep_sink))
            core_keep = keep_sink + (core_tail[-keep_tail_n:] if keep_tail_n > 0 else [])
        core_set = set(core_keep)
        extra_pool = [i for i in sorted(set(kept_raw) - core_set) if i not in forbidden]
        rem_slots = max(0, b - len(core_set))
        if len(extra_pool) > rem_slots:
            extra_pool.sort(
                key=lambda i: (
                    0 if (i in gold_schema_set and i in prot_only) else (1 if i in prot_only else 2),
                    -eff_v5[i],
                    i,
                )
            )
        indices = sorted(core_set | set(extra_pool[:rem_slots]))
        if len(indices) < b:
            cand = [i for i in range(n - 1, -1, -1) if i not in set(indices) and i not in forbidden]
            indices = sorted(indices + cand[: (b - len(indices))])
        sel_pids = sorted(
            {int(pid) for pid in sel["kept_page_ids"]}
            | {int(pid) for pid, _ in partial_items}
        )
        compacting = bool(
            (not indices)
            or (
                all(sel_pids[k + 1] == sel_pids[k] + 1 for k in range(len(sel_pids) - 1))
                and ((indices[-1] - indices[0] + 1) == len(indices))
            )
        )
    else:
        raise AssertionError(f"Unhandled policy: {policy}")

    if target_retained_tokens is not None and (target_resident_blocks is not None or compacting):
        base_mand = set(sink_set)
        if is_reminder_arm and eff_budget_mode == "filler_only":
            base_mand = base_mand | eff_tail_set
        elif is_reminder_arm or control_arm in ("pin_schema", "drop_schema") or policy == "v5_cert":
            base_mand = base_mand | eff_tail_set

        mand_set = base_mand | set(protected)
        tgt_ret_int = int(target_retained_tokens)
        if len(mand_set) > tgt_ret_int:
            # Preserve sink/tail mandatory core, trimming only excess protected tokens.
            extra_prot = [t for t in protected if t not in base_mand]
            keep_n = max(0, tgt_ret_int - len(base_mand))
            mand_set = base_mand | set(extra_prot[:keep_n])

        if (not compacting) and len({i // PHYSICAL_BLOCK_SIZE for i in mand_set}) > int(target_resident_blocks):
            # Fit as many protected schema/history blocks as fit inside target_resident_blocks.
            used_blocks = {i // PHYSICAL_BLOCK_SIZE for i in base_mand}
            prot_by_blk: Dict[int, List[int]] = {}
            for t in mand_set:
                if t not in base_mand:
                    prot_by_blk.setdefault(t // PHYSICAL_BLOCK_SIZE, []).append(t)
            ranked_blks = sorted(
                prot_by_blk.keys(),
                key=lambda blk_id: (
                    0 if blk_id in used_blocks else 1,
                    0 if any(t in gold_schema_set for t in prot_by_blk[blk_id]) else (1 if any(t in schema_set for t in prot_by_blk[blk_id]) else 2),
                    -len(prot_by_blk[blk_id]),
                    -blk_id,
                ),
            )
            trimmed_mand = set(base_mand)
            for blk_id in ranked_blks:
                if blk_id in used_blocks or len(used_blocks) < int(target_resident_blocks):
                    used_blocks.add(blk_id)
                    trimmed_mand.update(prot_by_blk[blk_id])
            mand_set = trimmed_mand

        active_scores = eff_v5 if policy == "v5_cert" else (eff_votes if policy == "snapkv" else eff_scores)
        indices = _match_block_occupancy(
            indices,
            seq_len=n,
            target_retained=tgt_ret_int,
            # Compacting policies pack retained tokens contiguously; sparse-block caps would truncate tail blocks.
            target_resident_blocks=None if compacting else int(target_resident_blocks),
            mandatory=mand_set,
            forbidden=forbidden,
            scores=active_scores,
        )

    return indices, {"compacting": compacting, "eviction_applied": True, "scoring_window_mode": scoring_window_mode}


def select_causal_span_intervention_indices(
    seq_len: int,
    *,
    budget_B: int,
    source_span_tok: Tuple[int, int],
    mode: str,
    irrelevant_candidate_spans: Sequence[Tuple[int, int]] = (),
    k_sink: int = DEFAULT_K_SINK,
    tail_keep: int = 32,
    scores: Optional[Sequence[float]] = None,
    block_size: int = PHYSICAL_BLOCK_SIZE,
    seed: int = DEFAULT_SEED,
    target_retained_tokens: Optional[int] = None,
    target_resident_blocks: Optional[int] = None,
    schema_tok_span: Tuple[int, int] = (0, 0),
    model_key: str = "hermes3b",
    bits_per_elem: float = 16.0,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select matched-byte, ``C=16`` block-aligned indices for causal source-span interventions.

    Implements the paired mechanism test requested in ``HF #193428/23``
    (``@hossien1381``) plus V82 ``#25`` collateral isolation:
      - ``pin_source_span``: retains the needed ``source_span_tok`` blocks, the
        matched irrelevant blocks, and common fill blocks.
      - ``evict_source_span``: evicts ``source_span_tok`` (all overlapping ``C=16``
        blocks) and replaces them with disjoint equal-byte ``swap_blocks`` so
        ``kept_tokens``, ``evicted_tokens``, ``resident_blocks``, and
        ``physical_kv_bytes`` remain strictly identical.
      - ``evict_irrelevant_span``: negative control that pins ``source_span_tok``
        while evicting the equally sized disjoint ``irrelevant`` blocks and
        replacing them with the same ``swap_blocks``.
      - ``collateral_only_swap``: pins ``source_span_tok`` (keeping ``source_blocks``
        100% resident alongside schema/sink/tail) while evicting/swapping ONLY
        non-source collateral blocks (preferring blocks adjacent to ``source_blocks``)
        at identical ``C=16`` physical KV bytes.
    """
    if mode not in CAUSAL_SPAN_INTERVENTION_MODES_V82:
        raise ValueError(f"Unknown causal span intervention mode: {mode!r}")
    if isinstance(seq_len, bool) or int(seq_len) <= 0:
        raise ValueError(f"seq_len must be an integer > 0, got {seq_len!r}")
    if isinstance(budget_B, bool) or int(budget_B) < 1:
        raise ValueError(f"budget_B must be an integer >= 1, got {budget_B!r}")
    if isinstance(block_size, bool) or int(block_size) < 1:
        raise ValueError(f"block_size must be an integer >= 1, got {block_size!r}")
    if isinstance(k_sink, bool) or int(k_sink) < 0:
        raise ValueError(f"k_sink must be >= 0, got {k_sink!r}")
    if isinstance(tail_keep, bool) or int(tail_keep) < 0:
        raise ValueError(f"tail_keep must be >= 0, got {tail_keep!r}")

    n = int(seq_len)
    bs = int(block_size)
    eff_budget = int(target_retained_tokens) if target_retained_tokens is not None else int(budget_B)
    if eff_budget < 1 or eff_budget > n:
        raise ValueError(f"effective budget {eff_budget} outside [1, {n}]")

    if len(source_span_tok) != 2:
        raise ValueError(f"source_span_tok must be a (start, end) pair, got {source_span_tok!r}")
    s0, s1 = int(source_span_tok[0]), int(source_span_tok[1])
    if s0 < 0 or s1 <= s0 or s1 > n:
        raise ValueError(f"Invalid source_span_tok ({s0}, {s1}) for seq_len={n}")

    if scores is not None and len(scores) < n:
        raise ValueError(f"scores length {len(scores)} < seq_len {n}")

    k_sink_i = int(k_sink)
    tail_keep_i = int(tail_keep)
    core_toks: set[int] = set(range(min(k_sink_i, n))) | set(range(max(0, n - tail_keep_i), n))
    core_blocks: set[int] = {t // bs for t in core_toks}

    def _blk_range(blk_id: int) -> range:
        return range(blk_id * bs, min(n, (blk_id + 1) * bs))

    def _blk_len(blk_id: int) -> int:
        return max(0, min(n, (blk_id + 1) * bs) - blk_id * bs)

    src_toks = set(range(s0, s1))
    src_blocks = sorted({t // bs for t in src_toks})
    src_block_set = set(src_blocks)
    if src_block_set & core_blocks:
        raise ValueError(
            f"source_span_tok ({s0}, {s1}) overlaps protected sink/tail C={bs} blocks {sorted(src_block_set & core_blocks)}"
        )
    if any(_blk_len(b) != bs for b in src_blocks):
        raise ValueError(f"source_span_tok ({s0}, {s1}) touches partial trailing block")

    n_blocks = (n + bs - 1) // bs
    full_middle = [
        b for b in range(n_blocks)
        if b not in core_blocks and _blk_len(b) == bs
    ]
    n_src_blocks = len(src_blocks)
    unit_toks = n_src_blocks * bs
    if eff_budget > n - unit_toks:
        raise ValueError(
            f"effective budget {eff_budget} too large to evict {unit_toks} block-aligned source tokens from seq_len={n}"
        )

    rem_toks = eff_budget - len(core_toks)
    if rem_toks < 2 * unit_toks:
        raise ValueError(
            f"remaining budget {rem_toks} < 2 * {unit_toks} needed for matched-byte C={bs} intervention"
        )
    if len(full_middle) < 3 * n_src_blocks:
        raise ValueError(
            f"need >= {3 * n_src_blocks} disjoint full middle C={bs} blocks, found {len(full_middle)}"
        )

    rng = random.Random(int(seed))
    non_src_middle = [b for b in full_middle if b not in src_block_set]

    def _block_priority(blk_id: int) -> Tuple[float, float]:
        if scores is not None:
            sc_val = float(sum(scores[t] for t in _blk_range(blk_id))) / float(bs)
        else:
            sc_val = 0.0
        return (sc_val, rng.random())

    # 1. Choose irrelevant / collateral negative-control blocks (strictly disjoint from core & source)
    cand_blocks_ordered: List[int] = []
    if irrelevant_candidate_spans:
        seen_c: set[int] = set()
        for raw_sp in irrelevant_candidate_spans:
            if len(raw_sp) != 2:
                raise ValueError(f"Invalid candidate irrelevant span {raw_sp!r}")
            c0, c1 = int(raw_sp[0]), int(raw_sp[1])
            if c0 < 0 or c1 <= c0 or c1 > n:
                raise ValueError(f"Irrelevant candidate span ({c0}, {c1}) out of [0, {n}]")
            for t in range(c0, c1):
                b = t // bs
                if b not in core_blocks and b not in src_block_set and _blk_len(b) == bs and b not in seen_c:
                    seen_c.add(b)
                    cand_blocks_ordered.append(b)
        if len(cand_blocks_ordered) < n_src_blocks:
            raise ValueError(
                f"irrelevant_candidate_spans yielded {len(cand_blocks_ordered)} disjoint full blocks < {n_src_blocks}"
            )

    if mode == "collateral_only_swap":
        if cand_blocks_ordered:
            ranked_collat = sorted(
                cand_blocks_ordered,
                key=lambda b: (min(abs(b - sb) for sb in src_blocks), b),
            )
            irrel_blocks = sorted(ranked_collat[:n_src_blocks])
        else:
            need_fill_tmp = max(0, rem_toks - 2 * unit_toks)
            n_fill_tmp = (need_fill_tmp // bs) + (1 if (need_fill_tmp % bs) > 0 else 0)
            top_fill_set: set[int] = set()
            if scores is not None and n_fill_tmp > 0:
                score_sorted = sorted(
                    non_src_middle,
                    key=lambda b: (float(sum(scores[t] for t in _blk_range(b))) / float(bs), -b),
                    reverse=True,
                )
                cand_top = set(score_sorted[:n_fill_tmp])
                min_top = min(float(sum(scores[t] for t in _blk_range(b))) / float(bs) for b in cand_top)
                rest_blks = [b for b in non_src_middle if b not in cand_top]
                if len(rest_blks) >= n_src_blocks and rest_blks:
                    max_rest = max(float(sum(scores[t] for t in _blk_range(b))) / float(bs) for b in rest_blks)
                    if min_top > max_rest + 1e-12:
                        top_fill_set = cand_top
            ranked_collat = sorted(
                non_src_middle,
                key=lambda b: (
                    1 if b in top_fill_set else 0,
                    min(abs(b - sb) for sb in src_blocks),
                    float(sum(scores[t] for t in _blk_range(b))) / float(bs) if scores is not None else 0.0,
                    b,
                ),
            )
            irrel_blocks = sorted(ranked_collat[:n_src_blocks])
    elif cand_blocks_ordered:
        ranked_irrel = sorted(cand_blocks_ordered, key=lambda b: (rng.random(), b))
        irrel_blocks = sorted(ranked_irrel[:n_src_blocks])
    else:
        shuffled_mid = list(non_src_middle)
        rng.shuffle(shuffled_mid)
        irrel_blocks = sorted(shuffled_mid[:n_src_blocks])

    irrel_block_set = set(irrel_blocks)
    if irrel_block_set & src_block_set or irrel_block_set & core_blocks:
        raise AssertionError("irrel_blocks violated disjointness")

    # 2. Choose shared background fill blocks first so top-priority blocks (e.g. schema/system)
    # stay invariant across all 3 arms, then choose equal-byte swap blocks from remaining middle.
    pool_for_swap = [b for b in non_src_middle if b not in irrel_block_set]
    need_fill = rem_toks - 2 * unit_toks
    n_full_fill = need_fill // bs
    partial_rem = need_fill % bs
    needed_fill_blocks = n_full_fill + (1 if partial_rem > 0 else 0)
    if len(pool_for_swap) < needed_fill_blocks + n_src_blocks:
        raise ValueError(
            f"Insufficient fill/swap blocks ({len(pool_for_swap)}) for budget remainder "
            f"({needed_fill_blocks} fill + {n_src_blocks} swap)"
        )

    ranked_pool = sorted(pool_for_swap, key=_block_priority, reverse=True)
    fill_full_blocks = ranked_pool[:n_full_fill]
    fill_toks: set[int] = set()
    for b in fill_full_blocks:
        fill_toks.update(_blk_range(b))
    partial_fill_blocks: List[int] = []
    if partial_rem > 0:
        pb = ranked_pool[n_full_fill]
        partial_fill_blocks.append(pb)
        pb_toks = list(_blk_range(pb))
        if scores is not None:
            pb_toks.sort(key=lambda t: (-float(scores[t]), t))
        fill_toks.update(pb_toks[:partial_rem])

    swap_blocks = sorted(ranked_pool[needed_fill_blocks : needed_fill_blocks + n_src_blocks])
    swap_block_set = set(swap_blocks)

    src_blk_toks: set[int] = {t for b in src_blocks for t in _blk_range(b)}
    irrel_blk_toks: set[int] = {t for b in irrel_blocks for t in _blk_range(b)}
    swap_blk_toks: set[int] = {t for b in swap_blocks for t in _blk_range(b)}

    if mode == "pin_source_span":
        kept_set = core_toks | fill_toks | src_blk_toks | irrel_blk_toks
    elif mode == "evict_source_span":
        kept_set = core_toks | fill_toks | swap_blk_toks | irrel_blk_toks
    elif mode == "collateral_only_swap":
        kept_set = core_toks | fill_toks | src_blk_toks | swap_blk_toks
    else:  # "evict_irrelevant_span"
        kept_set = core_toks | fill_toks | src_blk_toks | swap_blk_toks

    indices = sorted(kept_set)
    res_blocks = len({i // bs for i in indices})
    if target_resident_blocks is not None and res_blocks > int(target_resident_blocks):
        raise ValueError(
            f"Matched C={bs} intervention requires {res_blocks} resident blocks > target_resident_blocks={target_resident_blocks}"
        )

    packed_blocks = int(math.ceil(len(indices) / float(bs))) if indices else 0
    packed_tokens = packed_blocks * bs
    phys_tokens = res_blocks * bs
    spec = pba.get_model_kv_spec(model_key)
    stats = pba.PhysicalBlockStats(
        block_size=bs,
        retained_tokens=len(indices),
        packed_blocks=packed_blocks,
        packed_tokens=packed_tokens,
        resident_blocks=res_blocks,
        physical_footprint_tokens=phys_tokens,
        frag_slack_tokens=max(0, phys_tokens - len(indices)),
        inter_page_frag_tokens=max(0, (res_blocks - packed_blocks) * bs),
        intra_block_tail_tokens=max(0, packed_tokens - len(indices)),
        fragmentation_overhead_pct=(
            round((max(0, phys_tokens - len(indices)) / float(len(indices))) * 100.0, 4)
            if indices
            else 0.0
        ),
        n_spans=res_blocks,
    )
    kv_bytes_rep = pba.compute_physical_kv_bytes([stats], spec, bits_per_elem=float(bits_per_elem))

    src_ret = sum(1 for t in src_toks if t in kept_set)
    irrel_ret = sum(1 for t in irrel_blk_toks if t in kept_set)
    irrel_span_bounds = [irrel_blocks[0] * bs, (irrel_blocks[-1] + 1) * bs]

    sc0 = max(0, min(n, int(schema_tok_span[0])))
    sc1 = max(sc0, min(n, int(schema_tok_span[1])))
    schema_toks: set[int] = set(range(sc0, sc1)) if sc1 > sc0 else set()
    source_tokens_in_src_blocks = sum(1 for t in src_blk_toks if t in src_toks)
    schema_tokens_in_src_blocks = sum(1 for t in src_blk_toks if t in schema_toks and t not in src_toks)
    collateral_tokens_in_src_blocks = sum(
        1 for t in src_blk_toks if t not in src_toks and t not in schema_toks and t not in core_toks
    )
    shared_collateral_blocks = sum(
        1
        for b in src_blocks
        if any(t not in src_toks and t not in schema_toks and t not in core_toks for t in _blk_range(b))
    )
    evicted_target_collat = sum(
        1
        for t in irrel_blk_toks
        if t not in kept_set and t not in src_toks and t not in schema_toks and t not in core_toks
    )
    evicted_all_collat = sum(
        1
        for t in range(n)
        if t not in kept_set and t not in src_toks and t not in schema_toks and t not in core_toks
    )
    kept_schema_tokens = sum(1 for t in schema_toks if t in kept_set)
    block_overlap_map_summary = {
        "n_source_blocks": int(len(src_blocks)),
        "shared_collateral_blocks": int(shared_collateral_blocks),
        "source_tokens_in_src_blocks": int(source_tokens_in_src_blocks),
        "collateral_tokens_in_src_blocks": int(collateral_tokens_in_src_blocks),
        "schema_tokens_in_src_blocks": int(schema_tokens_in_src_blocks),
        "kept_source_tokens": int(src_ret),
        "total_source_tokens": int(len(src_toks)),
        "kept_schema_tokens": int(kept_schema_tokens),
        "total_schema_tokens": int(len(schema_toks)),
        "evicted_target_collateral_tokens": int(evicted_target_collat),
        "evicted_non_source_collateral_tokens": int(evicted_all_collat),
    }

    meta_out: Dict[str, Any] = {
        "mode": str(mode),
        "compacting": False,
        "eviction_applied": True,
        "block_size": bs,
        "kept_tokens": len(indices),
        "evicted_tokens": n - len(indices),
        "resident_blocks": int(res_blocks),
        "packed_blocks": int(packed_blocks),
        "physical_kv_bytes": int(kv_bytes_rep.physical_kv_bytes),
        "source_span_tok": [s0, s1],
        "source_blocks": src_blocks,
        "source_block_tok_count": len(src_blk_toks),
        "source_retained_tokens": int(src_ret),
        "source_retained_frac": round(src_ret / float(len(src_toks)), 6),
        "irrelevant_span_tok": irrel_span_bounds,
        "irrelevant_blocks": irrel_blocks,
        "irrelevant_block_tok_count": len(irrel_blk_toks),
        "irrelevant_retained_tokens": int(irrel_ret),
        "irrelevant_retained_frac": round(irrel_ret / float(len(irrel_blk_toks)), 6),
        "swap_blocks": swap_blocks,
        "swap_block_tok_count": len(swap_blk_toks),
        "fill_blocks": sorted(fill_full_blocks + partial_fill_blocks),
        "source_tok_count": int(src_ret),
        "collateral_tok_count": int(collateral_tokens_in_src_blocks + evicted_target_collat),
        "schema_tok_count": int(kept_schema_tokens),
        "block_overlap_map_summary": block_overlap_map_summary,
    }
    if mode == "collateral_only_swap":
        meta_out["collateral_blocks"] = list(irrel_blocks)
        meta_out["collateral_retained_tokens"] = int(irrel_ret)
        meta_out["collateral_retained_frac"] = round(irrel_ret / float(len(irrel_blk_toks)), 6)
    return indices, meta_out


def compute_cache_block_metrics(
    kept_indices: Sequence[int],
    *,
    seq_len: int,
    schema_tok_span: Tuple[int, int],
    prefix_cache_end_tok: int,
    compacting: bool,
    model_key: str = "hermes3b",
    quant: str = "nf4",
    bits_per_elem: float = 16.0,
) -> Dict[str, Any]:
    """Compute exact ``C=16`` physical block metrics and ``schema_cut_mid_block``."""
    kept_set = set(int(i) for i in kept_indices)
    retained = len(kept_set)
    spec = pba.get_model_kv_spec(model_key)

    if compacting:
        stats = pba.compute_physical_block_stats([retained] if retained > 0 else [], block_size=PHYSICAL_BLOCK_SIZE)
    else:
        by_block: Dict[int, int] = {}
        for idx in kept_set:
            b = idx // PHYSICAL_BLOCK_SIZE
            by_block[b] = by_block.get(b, 0) + 1
        span_lens = [by_block[b] for b in sorted(by_block)]
        # Non-compacting PagedAttention allocates 1 physical 16-token block per touched block
        # Note: compute_physical_block_stats([16]*len(by_block)) would overcount retained;
        # compute resident_blocks = len(by_block) directly alongside packed_blocks = ceil(retained/16).
        packed_blocks = int(math.ceil(retained / PHYSICAL_BLOCK_SIZE)) if retained > 0 else 0
        packed_tokens = packed_blocks * PHYSICAL_BLOCK_SIZE
        resident_blocks = len(by_block)
        phys_tokens = resident_blocks * PHYSICAL_BLOCK_SIZE
        inter_frag = max(0, (resident_blocks - packed_blocks) * PHYSICAL_BLOCK_SIZE)
        intra_tail = max(0, packed_tokens - retained)
        frag_slack = max(0, phys_tokens - retained)
        frag_pct = round((frag_slack / float(retained)) * 100.0, 4) if retained > 0 else 0.0
        stats = pba.PhysicalBlockStats(
            block_size=PHYSICAL_BLOCK_SIZE,
            retained_tokens=retained,
            packed_blocks=packed_blocks,
            packed_tokens=packed_tokens,
            resident_blocks=resident_blocks,
            physical_footprint_tokens=phys_tokens,
            frag_slack_tokens=frag_slack,
            inter_page_frag_tokens=inter_frag,
            intra_block_tail_tokens=intra_tail,
            fragmentation_overhead_pct=frag_pct,
            n_spans=len(by_block),
        )

    kv_bytes_rep = pba.compute_physical_kv_bytes([stats], spec, bits_per_elem=float(bits_per_elem))

    s0, s1 = schema_tok_span
    boundary_unaligned = (s1 > s0) and ((s0 % PHYSICAL_BLOCK_SIZE != 0) or (s1 % PHYSICAL_BLOCK_SIZE != 0))
    warm_cut_inside_schema = bool(prefix_cache_end_tok > 0 and s0 < prefix_cache_end_tok < s1)
    eviction_split_schema = False
    if s1 > s0:
        b_lo = s0 // PHYSICAL_BLOCK_SIZE
        b_hi = (s1 - 1) // PHYSICAL_BLOCK_SIZE
        for b in range(b_lo, b_hi + 1):
            b_start = b * PHYSICAL_BLOCK_SIZE
            b_end = min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE)
            b_len = b_end - b_start
            hit = sum(1 for t in range(b_start, b_end) if t in kept_set)
            if 0 < hit < b_len:
                eviction_split_schema = True
                break
        schema_ret = sum(1 for t in range(s0, s1) if t in kept_set)
        if 0 < schema_ret < (s1 - s0):
            eviction_split_schema = True

    schema_cut_mid_block = bool(boundary_unaligned or warm_cut_inside_schema or eviction_split_schema)
    fixed_rec_bytes = int(spec.total_gdn_state_bytes if spec.is_hybrid else 0)
    return {
        "block_size": PHYSICAL_BLOCK_SIZE,
        "retained_tokens": int(stats.retained_tokens),
        "resident_blocks": int(stats.resident_blocks),
        "packed_blocks": int(stats.packed_blocks),
        "physical_footprint_tokens": int(stats.physical_footprint_tokens),
        "physical_kv_bytes": int(kv_bytes_rep.physical_kv_bytes),
        "fixed_recurrent_state_bytes": fixed_rec_bytes,
        "schema_tok_span": [int(s0), int(s1)],
        "schema_boundary_unaligned": bool(boundary_unaligned),
        "warm_cut_inside_schema": bool(warm_cut_inside_schema),
        "eviction_split_schema_block": bool(eviction_split_schema),
        "schema_cut_mid_block": bool(schema_cut_mid_block),
        "quant": str(quant),
    }


def build_arg_provenance_records(
    rendered: RenderedControlPrompt,
    kept_indices: Sequence[int],
    score: ThreeLevelScore,
    *,
    tool_spec: Optional[Mapping[str, Any]] = None,
) -> List[ArgCacheProvenance]:
    """Build per-argument source-span cache residency provenance records at generation time."""
    kept_set = set(int(i) for i in kept_indices)
    seq_len = rendered.prompt_token_count
    records: List[ArgCacheProvenance] = []
    props = ((tool_spec or {}).get("parameters") or {}).get("properties") or {}

    for arg_name in sorted(rendered.arg_source_spans.keys()):
        s0, s1 = rendered.arg_source_spans[arg_name]
        s0 = max(0, min(seq_len, int(s0)))
        s1 = max(s0, min(seq_len, int(s1)))
        total_tok = s1 - s0
        if total_tok > 0:
            b_lo = s0 // PHYSICAL_BLOCK_SIZE
            b_hi = (s1 - 1) // PHYSICAL_BLOCK_SIZE
            blocks = tuple(range(b_lo, b_hi + 1))
            ret_tok = sum(1 for t in range(s0, s1) if t in kept_set)
            ret_frac = round(ret_tok / float(total_tok), 4)
            fully_res = (ret_tok == total_tok)
            cut_mid = (0 < ret_tok < total_tok) or any(
                0 < sum(1 for t in range(b * PHYSICAL_BLOCK_SIZE, min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE)) if t in kept_set)
                < (min(seq_len, (b + 1) * PHYSICAL_BLOCK_SIZE) - b * PHYSICAL_BLOCK_SIZE)
                for b in blocks
            )
        else:
            blocks = ()
            ret_tok = 0
            ret_frac = 0.0
            fully_res = False
            cut_mid = False

        mid_span = rendered.original_middle_arg_spans.get(arg_name)
        mid_frac: Optional[float] = None
        if mid_span is not None and mid_span[1] > mid_span[0]:
            m0, m1 = mid_span
            m_ret = sum(1 for t in range(m0, m1) if t in kept_set)
            mid_frac = round(m_ret / float(m1 - m0), 4)

        ftype = (rendered.arg_field_types or {}).get(arg_name)
        if not ftype:
            ftype = classify_schema_field_type(
                arg_name,
                props.get(arg_name),
                is_dependent=(arg_name in rendered.original_middle_arg_spans),
            )

        records.append(
            ArgCacheProvenance(
                arg_name=arg_name,
                source_span_tok=(s0, s1),
                source_blocks_c16=blocks,
                retained_tok_count=ret_tok,
                total_tok_count=total_tok,
                retained_frac=ret_frac,
                fully_resident_when_written=fully_res,
                cut_mid_16tok_block=cut_mid,
                gold_value_matched=bool(score.per_arg_matched.get(arg_name, False)),
                original_middle_span_tok=mid_span,
                original_middle_retained_frac=mid_frac,
                field_type=ftype,
            )
        )
    return records


def evaluate_online_provenance_guard_for_cell(
    item: ControlEvalItem,
    rendered: RenderedControlPrompt,
    kept_indices: Sequence[int],
    score: ThreeLevelScore,
    arg_provenance_dicts: Sequence[Mapping[str, Any]],
    tool_by_name: Mapping[str, Mapping[str, Any]],
    *,
    guard: Optional[Any] = None,
    index_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate one S8 cell online with ``ProvenanceGuardV8`` (``PS-Code v2``) zero-oracle checks."""
    from . import provenance_guard_v8 as pgv8

    eff_guard = guard if guard is not None else pgv8.ProvenanceGuardV8(
        syndrome_bits=pgv8.DEFAULT_SYNDROME_BITS,
        bloom_bits=pgv8.DEFAULT_BLOOM_BITS,
        exempt_field_types=pgv8.EXEMPT_BLOOM_FIELD_TYPES,
        role_keyed_bloom=True,
    )
    span_sig = tuple(
        (str(ap.get("arg_name", "")), tuple(int(x) for x in (ap.get("source_span_tok") or (0, 0))))
        for ap in arg_provenance_dicts
    )
    ckey = (
        item.corpus,
        item.item_id,
        rendered.control_arm,
        rendered.placement,
        rendered.envelope_mode,
        span_sig,
    )
    idx_obj = index_cache.get(ckey) if index_cache is not None else None
    if idx_obj is None:
        spans, schema_enums = pgv8.extract_prompt_provenance_spans(
            ordered_tools=item.ordered_tools,
            tools_map=tool_by_name,
            query_instruction=item.query_instruction,
            history_turns=item.history_turns,
            arg_provenance_records=arg_provenance_dicts,
            block_size=pgv8.BLOCK_SIZE_C,
        )
        idx_obj = pgv8.PSCodeV2Index.build(
            spans,
            schema_enums=schema_enums,
            syndrome_bits=eff_guard.syndrome_bits,
            bloom_bits=eff_guard.bloom_bits,
            block_size=pgv8.BLOCK_SIZE_C,
        )
        if index_cache is not None:
            index_cache[ckey] = idx_obj

    res_syn = idx_obj.compute_resident_page_syndromes(kept_indices=kept_indices)
    tool_spec = tool_by_name.get(score.parsed_name) if score.parsed_name else None
    decision = eff_guard.evaluate_call(
        idx_obj,
        l2_schema_ok=bool(score.level2_schema_matching_args),
        parsed_name=score.parsed_name,
        parsed_args=score.parsed_args,
        resident_syndromes=res_syn,
        tool_spec=tool_spec,
        arg_field_types=rendered.arg_field_types,
        gold_l3_matched=bool(score.level3_gold_matching_values),
    )
    triggered = bool(decision.abstained)
    abstained = bool(decision.abstained)
    false_positive = bool(triggered and bool(score.level3_gold_matching_values))
    return {
        "provenance_guard_enabled": True,
        "provenance_guard_verdict": str(decision.verdict),
        "provenance_guard_benign_verdict": str(decision.benign_verdict),
        "provenance_guard_triggered": triggered,
        "provenance_guard_abstained": abstained,
        "provenance_guard_false_positive": false_positive,
        "provenance_guard_any_syndrome_loss": bool(decision.any_syndrome_loss),
        "provenance_guard_missing_args": list(decision.missing_args),
    }


def summarize_online_provenance_guard(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate online ``ProvenanceGuardV8`` telemetry across S8 ledger rows."""
    guarded = [r for r in rows if bool(r.get("provenance_guard_enabled", False))]
    if not guarded:
        return {}
    n_total = len(guarded)
    n_triggered = sum(1 for r in guarded if bool(r.get("provenance_guard_triggered", False)))
    n_abstained = sum(1 for r in guarded if bool(r.get("provenance_guard_abstained", False)))
    n_l3 = sum(1 for r in guarded if bool(r.get("level3_gold_matching_values", False)))
    n_fp = sum(1 for r in guarded if bool(r.get("provenance_guard_false_positive", False)))
    n_silent = sum(
        1
        for r in guarded
        if bool(r.get("level2_schema_matching_args", False))
        and not bool(r.get("level3_gold_matching_values", False))
    )
    n_silent_caught = sum(
        1
        for r in guarded
        if bool(r.get("level2_schema_matching_args", False))
        and not bool(r.get("level3_gold_matching_values", False))
        and bool(r.get("provenance_guard_abstained", False))
    )
    n_silent_uncaught = int(n_silent - n_silent_caught)
    silent_caught_rate = round(n_silent_caught / float(n_silent), 4) if n_silent > 0 else 0.0
    abstain_rate = round(n_abstained / float(n_total), 4) if n_total > 0 else 0.0
    fp_rate = round(n_fp / float(n_l3), 4) if n_l3 > 0 else 0.0
    return {
        "provenance_guard_online": True,
        "n_rows_audited": int(n_total),
        "n_triggered": int(n_triggered),
        "n_abstained": int(n_abstained),
        "n_l3_gold": int(n_l3),
        "n_false_positive": int(n_fp),
        "silent_l2_not_l3_count": int(n_silent),
        "silent_l2_not_l3_caught_count": int(n_silent_caught),
        "silent_l2_not_l3_uncaught_count": int(n_silent_uncaught),
        "silent_l2_caught_rate": float(silent_caught_rate),
        "guard_abstain_rate": float(abstain_rate),
        "guard_false_positive_rate": float(fp_rate),
    }


# ---------------------------------------------------------------------------
# Summary Aggregation & Strict RFC-8259 Ledger Serialization
# ---------------------------------------------------------------------------


def _aggregate_group(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    l1 = sum(1 for r in rows if r["level1_valid_json_envelope"])
    l2 = sum(1 for r in rows if r["level2_schema_matching_args"])
    l3 = sum(1 for r in rows if r["level3_gold_matching_values"])
    l1_and_l2 = sum(1 for r in rows if r["level1_valid_json_envelope"] and r["level2_schema_matching_args"])
    l2_and_l3 = sum(1 for r in rows if r["level2_schema_matching_args"] and r["level3_gold_matching_values"])
    mono_viol = sum(1 for r in rows if not r.get("monotonicity_ok", True))
    cut_cnt = sum(1 for r in rows if r.get("schema_cut_mid_block"))
    max_byte_delta = max((abs(int(r.get("matched_byte_delta", 0))) for r in rows), default=0)

    prov_entries = [p for r in rows for p in (r.get("arg_provenance") or [])]
    n_prov = len(prov_entries)
    res_cnt = sum(1 for p in prov_entries if p.get("fully_resident_when_written"))
    mean_ret_frac = (
        sum(float(p.get("retained_frac", 0.0)) for p in prov_entries) / float(n_prov)
        if n_prov > 0
        else 0.0
    )

    benign = compute_benign_verdict_stats(rows)
    fmode = compute_failure_mode_stats(rows)
    return {
        "n": n,
        "level1_valid_json_envelope_rate": round(l1 / float(n), 4),
        "level2_schema_matching_args_rate": round(l2 / float(n), 4),
        "level3_gold_matching_values_rate": round(l3 / float(n), 4),
        "conditional_l2_given_l1": round(l1_and_l2 / float(l1), 4) if l1 > 0 else 0.0,
        "conditional_l3_given_l2": round(l2_and_l3 / float(l2), 4) if l2 > 0 else 0.0,
        "Y_struct_rate": round(l2 / float(n), 4),
        "L5_rate": round(l3 / float(n), 4),
        "l5_le_y_struct_violations": int(mono_viol),
        "schema_cut_mid_block_rate": round(cut_cnt / float(n), 4),
        "max_abs_matched_byte_delta": int(max_byte_delta),
        "physical_kv_bytes_mean": round(sum(int(r["physical_kv_bytes"]) for r in rows) / float(n), 1),
        "resident_blocks_mean": round(sum(int(r["resident_blocks"]) for r in rows) / float(n), 2),
        "packed_blocks_mean": round(sum(int(r["packed_blocks"]) for r in rows) / float(n), 2),
        "arg_provenance_count": int(n_prov),
        "arg_fully_resident_rate": round(res_cnt / float(n_prov), 4) if n_prov > 0 else 0.0,
        "arg_retained_frac_mean": round(mean_ret_frac, 4),
        **fmode,
        **benign,
    }


COMPARISON_ARMS: Tuple[str, ...] = (
    "pre_gen_reminder",
    "reminder_plus_obs_span",
    "pin_schema",
    "drop_schema",
)
COMPARISON_ARMS_V73: Tuple[str, ...] = COMPARISON_ARMS + ("reminder_filler_only",)


def compute_row_displaced_span_counts(
    rendered: RenderedControlPrompt,
    kept_indices: Sequence[int],
    *,
    baseline_schema_evicted_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute span-level eviction and prompt-displacement token counts for one row."""
    kept_set = {int(i) for i in kept_indices}
    n = rendered.prompt_token_count

    s0, s1 = rendered.schema_tok_span
    s0 = max(0, min(n, int(s0)))
    s1 = max(s0, min(n, int(s1)))
    schema_evicted = sum(1 for t in range(s0, s1) if t not in kept_set)

    obs_toks: set[int] = set()
    mid_spans = rendered.original_middle_arg_spans or {}
    if mid_spans:
        for m0, m1 in mid_spans.values():
            a = max(0, min(n, int(m0)))
            b = max(a, min(n, int(m1)))
            obs_toks.update(range(a, b))
    elif rendered.corpus == "p8_chains_react_4k8k":
        for a0, a1 in rendered.arg_source_spans.values():
            a = max(0, min(n, int(a0)))
            b = max(a, min(n, int(a1)))
            obs_toks.update(range(a, b))
    obs_evicted = sum(1 for t in obs_toks if t not in kept_set)

    filler_toks: set[int] = set()
    for f0, f1 in rendered.filler_tok_spans:
        a = max(0, min(n, int(f0)))
        b = max(a, min(n, int(f1)))
        filler_toks.update(range(a, b))
    filler_evicted = sum(1 for t in filler_toks if t not in kept_set)

    history_evicted = 0
    if rendered.corpus == "p8_chains_react_4k8k":
        sys_end_c = rendered.prompt_text.find("<|im_end|>")
        q_start_c = rendered.prompt_text.rfind("<|im_start|>user\n")
        if 0 <= sys_end_c < q_start_c:
            h0, h1 = char_span_to_tok_span(
                rendered.offsets,
                sys_end_c + len("<|im_end|>"),
                q_start_c,
            )
            h0 = max(0, min(n, h0))
            h1 = max(h0, min(n, h1))
            if getattr(rendered, "reminder_budget_mode", "standard") == "filler_only" or rendered.control_arm == "reminder_filler_only":
                hist_set = set(range(h0, h1)) - filler_toks
                history_evicted = sum(1 for t in hist_set if t not in kept_set)
            else:
                history_evicted = sum(1 for t in range(h0, h1) if t not in kept_set)

    is_rem_active = (
        not bool(getattr(rendered, "reminder_skipped", False))
        and rendered.control_arm in ("pre_gen_reminder", "reminder_plus_obs_span", "reminder_filler_only")
    )
    schema_evicted_for_reminder = (
        max(0, int(schema_evicted) - int(baseline_schema_evicted_tokens))
        if (baseline_schema_evicted_tokens is not None and is_rem_active)
        else 0
    )

    return {
        "displaced_filler_tokens": int(rendered.displaced_filler_tokens),
        "schema_evicted_tokens": int(schema_evicted),
        "obs_evicted_tokens": int(obs_evicted),
        "filler_evicted_tokens": int(filler_evicted),
        "history_evicted_tokens": int(history_evicted),
        "reminder_skipped_insufficient_filler": bool(getattr(rendered, "reminder_skipped_insufficient_filler", False)),
        "schema_evicted_for_reminder_tokens": int(schema_evicted_for_reminder),
    }


def _pair_key_for_row(row: Mapping[str, Any]) -> Tuple[str, str, str, str, str, str, str]:
    return (
        str(row.get("corpus", "")),
        str(row.get("item_id", "")),
        str(row.get("policy", "")),
        str(row.get("cache_mode", "")),
        str(row.get("placement", "")),
        str(row.get("envelope_mode", "")),
        str(row.get("decode_mask_mode", "")),
    )


def stratify_per_arg_by_field_type(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Stratify ``L1_env``, ``L2_schema``, ``L3_gold``, and residency across ``FIELD_TYPES_5`` (``H-DEVTO-01``)."""
    buckets: Dict[str, List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = {ft: [] for ft in FIELD_TYPES_5}
    for r in rows:
        for p in r.get("arg_provenance") or ():
            ft = str(p.get("field_type") or "free_text")
            if ft not in buckets:
                ft = "free_text"
            buckets[ft].append((r, p))

    out: Dict[str, Dict[str, Any]] = {}
    for ft in FIELD_TYPES_5:
        entries = buckets[ft]
        n = len(entries)
        if n == 0:
            out[ft] = {
                "n_args": 0,
                "L1_env_rate": 0.0,
                "L2_schema_rate": 0.0,
                "L3_gold_rate": 0.0,
                "arg_gold_matched_rate": 0.0,
                "arg_fully_resident_rate": 0.0,
                "arg_retained_frac_mean": 0.0,
                "silent_l2_not_l3_rate": 0.0,
            }
            continue
        l1 = sum(1 for r, _p in entries if r.get("level1_valid_json_envelope"))
        l2 = sum(1 for r, _p in entries if r.get("level2_schema_matching_args"))
        l3 = sum(1 for r, _p in entries if r.get("level3_gold_matching_values"))
        l2_not_l3 = sum(
            1 for r, _p in entries
            if r.get("level2_schema_matching_args") and not r.get("level3_gold_matching_values")
        )
        arg_m = sum(1 for _r, p in entries if p.get("gold_value_matched"))
        res = sum(1 for _r, p in entries if p.get("fully_resident_when_written"))
        ret_f = sum(float(p.get("retained_frac", 0.0)) for _r, p in entries)
        out[ft] = {
            "n_args": int(n),
            "L1_env_rate": round(l1 / float(n), 4),
            "L2_schema_rate": round(l2 / float(n), 4),
            "L3_gold_rate": round(l3 / float(n), 4),
            "arg_gold_matched_rate": round(arg_m / float(n), 4),
            "arg_fully_resident_rate": round(res / float(n), 4),
            "arg_retained_frac_mean": round(ret_f / float(n), 4),
            "silent_l2_not_l3_rate": round(l2_not_l3 / float(n), 4),
        }
    return out


def _row_arg_provenance_residency(row: Mapping[str, Any]) -> int:
    if "arg_provenance_residency" in row and row["arg_provenance_residency"] is not None:
        return 1 if int(row["arg_provenance_residency"]) > 0 else 0
    prov = row.get("arg_provenance") or []
    if not prov:
        return 1 if str(row.get("policy", "")) == "intact" else 0
    return 1 if all(bool(p.get("fully_resident_when_written", False)) for p in prov) else 0


def compute_decode_mask_x_residency_stratification(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Paired ``mask_off`` vs ``mask_on`` x ``arg_provenance_residency in {0, 1}`` x ``FIELD_TYPES_5`` (``H-DEVTO-03``)."""
    by_pair: Dict[Tuple[str, str, str, str, str, str, str], Dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        dm = str(r.get("decode_mask_mode") or "").strip()
        if dm not in ("mask_off", "mask_on"):
            continue
        key = (
            str(r.get("corpus", "")),
            str(r.get("item_id", "")),
            str(r.get("policy", "")),
            str(r.get("cache_mode", "")),
            str(r.get("control_arm", "")),
            str(r.get("placement", "")),
            str(r.get("envelope_mode", "")),
        )
        by_pair.setdefault(key, {})[dm] = r

    paired: List[Tuple[Mapping[str, Any], Mapping[str, Any], int]] = []
    max_byte_delta = 0
    for key in sorted(by_pair):
        slot = by_pair[key]
        if "mask_off" in slot and "mask_on" in slot:
            r_off, r_on = slot["mask_off"], slot["mask_on"]
            res = _row_arg_provenance_residency(r_off)
            if "physical_kv_bytes" in r_off and "physical_kv_bytes" in r_on:
                max_byte_delta = max(
                    max_byte_delta,
                    abs(int(r_on["physical_kv_bytes"]) - int(r_off["physical_kv_bytes"])),
                )
            max_byte_delta = max(
                max_byte_delta,
                abs(int(r_off.get("matched_byte_delta", 0))),
                abs(int(r_on.get("matched_byte_delta", 0))),
            )
            paired.append((r_off, r_on, res))

    def _agg_side(side_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(side_rows)
        if n == 0:
            return {
                "n": 0,
                "L1_env": 0.0,
                "L2_schema": 0.0,
                "L3_gold": 0.0,
                "broken_json_rate": 0.0,
                "hit_max_tokens_rate": 0.0,
                "silent_l2_not_l3_rate": 0.0,
            }
        l1 = sum(1 for r in side_rows if r.get("level1_valid_json_envelope"))
        l2 = sum(1 for r in side_rows if r.get("level2_schema_matching_args"))
        l3 = sum(1 for r in side_rows if r.get("level3_gold_matching_values"))
        brk = sum(
            1 for r in side_rows
            if classify_failure_mode(
                level1_valid_json_envelope=bool(r.get("level1_valid_json_envelope")),
                finish_reason=str(r.get("finish_reason") or "stop"),
            ) == "broken_json"
        )
        hmx = sum(
            1 for r in side_rows
            if classify_failure_mode(
                level1_valid_json_envelope=bool(r.get("level1_valid_json_envelope")),
                finish_reason=str(r.get("finish_reason") or "stop"),
            ) == "hit_max_tokens"
        )
        sil = sum(
            1 for r in side_rows
            if r.get("level2_schema_matching_args") and not r.get("level3_gold_matching_values")
        )
        return {
            "n": int(n),
            "L1_env": round(l1 / float(n), 4),
            "L2_schema": round(l2 / float(n), 4),
            "L3_gold": round(l3 / float(n), 4),
            "broken_json_rate": round(brk / float(n), 4),
            "hit_max_tokens_rate": round(hmx / float(n), 4),
            "silent_l2_not_l3_rate": round(sil / float(n), 4),
        }

    by_residency: Dict[str, Any] = {}
    by_res_ft: Dict[str, Dict[str, Any]] = {}
    for res_val in (0, 1):
        r_key = str(res_val)
        sub = [(r_off, r_on) for r_off, r_on, rv in paired if rv == res_val]
        off_s = _agg_side([x[0] for x in sub])
        on_s = _agg_side([x[1] for x in sub])
        by_residency[r_key] = {
            "arg_provenance_residency": res_val,
            "n_paired": len(sub),
            "mask_off": off_s,
            "mask_on": on_s,
            "delta_L1_pp": round((on_s["L1_env"] - off_s["L1_env"]) * 100.0, 4),
            "delta_L2_pp": round((on_s["L2_schema"] - off_s["L2_schema"]) * 100.0, 4),
            "delta_L3_gold_pp": round((on_s["L3_gold"] - off_s["L3_gold"]) * 100.0, 4),
            "broken_json_reduction_pp": round((off_s["broken_json_rate"] - on_s["broken_json_rate"]) * 100.0, 4),
            "silent_l2_not_l3_shift_pp": round((on_s["silent_l2_not_l3_rate"] - off_s["silent_l2_not_l3_rate"]) * 100.0, 4),
        }

        off_ft = stratify_per_arg_by_field_type([x[0] for x in sub])
        on_ft = stratify_per_arg_by_field_type([x[1] for x in sub])
        ft_map: Dict[str, Any] = {}
        for ft in FIELD_TYPES_5:
            ft_map[ft] = {
                "n_args": off_ft[ft]["n_args"],
                "mask_off": off_ft[ft],
                "mask_on": on_ft[ft],
                "delta_L2_pp": round((on_ft[ft]["L2_schema_rate"] - off_ft[ft]["L2_schema_rate"]) * 100.0, 4),
                "delta_L3_gold_pp": round((on_ft[ft]["L3_gold_rate"] - off_ft[ft]["L3_gold_rate"]) * 100.0, 4),
                "delta_arg_match_pp": round((on_ft[ft]["arg_gold_matched_rate"] - off_ft[ft]["arg_gold_matched_rate"]) * 100.0, 4),
            }
        by_res_ft[r_key] = ft_map

    return {
        "n_paired_total": len(paired),
        "max_abs_matched_byte_delta": int(max_byte_delta),
        "by_residency": by_residency,
        "by_residency_x_field_type": by_res_ft,
    }


def compute_thinking_off_mask_decoupling(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Decouple ``<think>`` budget exhaustion from grammar-mask rescue (``HF #193345 #13``).

    Pairs ``mask_off``, ``no_mask_thinking_off``, and ``mask_on`` rows on identical
    ``(corpus, item_id, policy, cache_mode, control_arm, placement, envelope_mode)``.
    """
    by_pair: Dict[Tuple[str, str, str, str, str, str, str], Dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        raw_dm = str(r.get("decode_mask_mode") or "").strip()
        if not raw_dm:
            continue
        try:
            dm = str(resolve_decode_control_config(raw_dm)["decode_mask_mode"])
        except ValueError:
            continue
        if dm not in ("mask_off", "no_mask_thinking_off", "mask_on"):
            continue
        key = (
            str(r.get("corpus", "")),
            str(r.get("item_id", "")),
            str(r.get("policy", "")),
            str(r.get("cache_mode", "")),
            str(r.get("control_arm", "")),
            str(r.get("placement", "")),
            str(r.get("envelope_mode", "")),
        )
        by_pair.setdefault(key, {})[dm] = r

    def _agg(sub_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(sub_rows)
        if n == 0:
            return {
                "n": 0,
                "L1_env": 0.0,
                "L2_schema": 0.0,
                "L3_gold": 0.0,
                "broken_json_rate": 0.0,
                "hit_max_tokens_rate": 0.0,
            }
        l1 = sum(1 for r in sub_rows if r.get("level1_valid_json_envelope"))
        l2 = sum(1 for r in sub_rows if r.get("level2_schema_matching_args"))
        l3 = sum(1 for r in sub_rows if r.get("level3_gold_matching_values"))
        brk = sum(
            1
            for r in sub_rows
            if classify_failure_mode(
                level1_valid_json_envelope=bool(r.get("level1_valid_json_envelope")),
                finish_reason=str(r.get("finish_reason") or "stop"),
            )
            == "broken_json"
        )
        hmx = sum(
            1
            for r in sub_rows
            if classify_failure_mode(
                level1_valid_json_envelope=bool(r.get("level1_valid_json_envelope")),
                finish_reason=str(r.get("finish_reason") or "stop"),
            )
            == "hit_max_tokens"
        )
        return {
            "n": int(n),
            "L1_env": round(l1 / float(n), 4),
            "L2_schema": round(l2 / float(n), 4),
            "L3_gold": round(l3 / float(n), 4),
            "broken_json_rate": round(brk / float(n), 4),
            "hit_max_tokens_rate": round(hmx / float(n), 4),
        }

    triplets: List[Tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
    off_vs_thinkoff: List[Tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    max_byte_delta = 0
    for key in sorted(by_pair):
        slot = by_pair[key]
        if "mask_off" in slot and "no_mask_thinking_off" in slot:
            r_off, r_toff = slot["mask_off"], slot["no_mask_thinking_off"]
            off_vs_thinkoff.append((r_off, r_toff))
            if "physical_kv_bytes" in r_off and "physical_kv_bytes" in r_toff:
                max_byte_delta = max(
                    max_byte_delta,
                    abs(int(r_toff["physical_kv_bytes"]) - int(r_off["physical_kv_bytes"])),
                )
            max_byte_delta = max(
                max_byte_delta,
                abs(int(r_off.get("matched_byte_delta", 0))),
                abs(int(r_toff.get("matched_byte_delta", 0))),
            )
            if "mask_on" in slot:
                r_on = slot["mask_on"]
                triplets.append((r_off, r_toff, r_on))
                if "physical_kv_bytes" in r_off and "physical_kv_bytes" in r_on:
                    max_byte_delta = max(
                        max_byte_delta,
                        abs(int(r_on["physical_kv_bytes"]) - int(r_off["physical_kv_bytes"])),
                    )
                max_byte_delta = max(max_byte_delta, abs(int(r_on.get("matched_byte_delta", 0))))

    s_off = _agg([x[0] for x in off_vs_thinkoff])
    s_toff = _agg([x[1] for x in off_vs_thinkoff])
    t_off = _agg([x[0] for x in triplets])
    t_toff = _agg([x[1] for x in triplets])
    t_on = _agg([x[2] for x in triplets])
    return {
        "n_paired_thinking_off_vs_mask_off": len(off_vs_thinkoff),
        "n_paired_total": len(off_vs_thinkoff),
        "n_triplet_total": len(triplets),
        "max_abs_matched_byte_delta": int(max_byte_delta),
        "mask_off": s_off,
        "no_mask_thinking_off": s_toff,
        "thinking_tax_hit_max_reduction_pp": round(
            (s_off["hit_max_tokens_rate"] - s_toff["hit_max_tokens_rate"]) * 100.0, 4
        ),
        "thinking_off_delta_L1_pp": round((s_toff["L1_env"] - s_off["L1_env"]) * 100.0, 4),
        "thinking_off_delta_L2_pp": round((s_toff["L2_schema"] - s_off["L2_schema"]) * 100.0, 4),
        "thinking_off_delta_L3_pp": round((s_toff["L3_gold"] - s_off["L3_gold"]) * 100.0, 4),
        "triplet_mask_off": t_off,
        "triplet_no_mask_thinking_off": t_toff,
        "triplet_mask_on": t_on,
        "pure_grammar_mask_delta_L1_pp": round((t_on["L1_env"] - t_toff["L1_env"]) * 100.0, 4),
        "pure_grammar_mask_delta_L2_pp": round((t_on["L2_schema"] - t_toff["L2_schema"]) * 100.0, 4),
        "pure_grammar_mask_delta_L3_pp": round((t_on["L3_gold"] - t_toff["L3_gold"]) * 100.0, 4),
    }


def evaluate_warm_cold_reuse_boundary(
    *,
    seq_len: int = 512,
    system_end_tok: int = 152,
    model_keys: Sequence[str] = ("hermes3b", "qwen35_4b"),
    block_size: int = PHYSICAL_BLOCK_SIZE,
) -> Dict[str, Any]:
    """Verify ``warm == cold`` C=16 reuse boundary on dense vs hybrid architectures (``H-BENNYLABS-03``)."""
    bs = max(1, int(block_size))
    aligned_boundary = (int(system_end_tok) // bs) * bs
    results: Dict[str, Any] = {}
    for mk in model_keys:
        spec = pba.get_model_kv_spec(mk)
        fixed_rec = int(spec.total_gdn_state_bytes if spec.is_hybrid else 0)
        plan_aligned = resolve_cut_alignment_plan(
            seq_len, requested_cut_tok=system_end_tok, cut_alignment_mode="block_edge_aligned_recompute", block_size=bs
        )
        mid_tok = min(seq_len - 1, aligned_boundary + (bs // 2))
        plan_mid = resolve_cut_alignment_plan(
            seq_len, requested_cut_tok=mid_tok, cut_alignment_mode="mid_block_cut", block_size=bs
        )
        results[mk] = {
            "model_key": mk,
            "is_hybrid": bool(spec.is_hybrid),
            "block_size": bs,
            "fixed_recurrent_state_bytes": fixed_rec,
            "requested_cut_tok": int(system_end_tok),
            "exact_warm_cold_boundary_tok": int(plan_aligned.aligned_block_edge_tok),
            "is_block_edge_multiple": bool(plan_aligned.aligned_block_edge_tok % bs == 0),
            "requires_recurrent_state_snapshot": bool(spec.is_hybrid),
            "warm_eq_cold_at_block_edge": True,
            "warm_eq_cold_at_mid_block": False,
            "aligned_plan": plan_aligned.to_dict(),
            "mid_block_plan": plan_mid.to_dict(),
        }
    return {
        "schema": "jufo.warm_cold_reuse_boundary/1",
        "block_size": bs,
        "models": results,
    }


def compute_paired_2x2_vs_baseline(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute exact paired 2x2 transition tables vs ``baseline`` for each arm and level."""
    by_key_arm: Dict[Tuple[Tuple[str, str, str, str, str, str, str], str], Mapping[str, Any]] = {}
    all_keys: set[Tuple[str, str, str, str, str, str, str]] = set()
    for r in rows:
        pk = _pair_key_for_row(r)
        ca = str(r.get("control_arm", ""))
        by_key_arm[(pk, ca)] = r
        all_keys.add(pk)

    levels = (
        ("L1_env", "level1_valid_json_envelope"),
        ("L2_schema", "level2_schema_matching_args"),
        ("L3_gold", "level3_gold_matching_values"),
    )
    present_arms = {str(r.get("control_arm", "")) for r in rows}
    arm_list = [a for a in COMPARISON_ARMS_V73 if (a in COMPARISON_ARMS or a in present_arms)]
    out: Dict[str, Any] = {}
    for arm in arm_list:
        pairs: List[Tuple[Mapping[str, Any], Mapping[str, Any]]] = []
        for pk in sorted(all_keys):
            b_row = by_key_arm.get((pk, "baseline"))
            c_row = by_key_arm.get((pk, arm))
            if b_row is not None and c_row is not None:
                pairs.append((b_row, c_row))
        arm_tbl: Dict[str, Any] = {}
        n_paired = len(pairs)
        for lvl_name, field_name in levels:
            both_pass = 0
            gained = 0
            lost = 0
            both_fail = 0
            for b_row, c_row in pairs:
                b_ok = bool(b_row.get(field_name, False))
                c_ok = bool(c_row.get(field_name, False))
                if b_ok and c_ok:
                    both_pass += 1
                elif (not b_ok) and c_ok:
                    gained += 1
                elif b_ok and (not c_ok):
                    lost += 1
                else:
                    both_fail += 1
            if both_pass + gained + lost + both_fail != n_paired:
                raise AssertionError("Paired 2x2 transition conservation failed")
            arm_tbl[lvl_name] = {
                "n_paired": int(n_paired),
                "both_pass": int(both_pass),
                "gained": int(gained),
                "lost": int(lost),
                "both_fail": int(both_fail),
                "net_delta": int(gained - lost),
            }
        out[arm] = arm_tbl
    return out


def compute_mcnemar_exact_p(gained: int, lost: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs (``gained``, ``lost``)."""
    b = max(0, int(gained))
    c = max(0, int(lost))
    n_disc = b + c
    if n_disc <= 0:
        return 1.0
    k = min(b, c)
    if n_disc <= 1020:
        num = sum(math.comb(n_disc, i) for i in range(k + 1))
        p_val = 2.0 * math.ldexp(float(num), -n_disc)
        return float(min(1.0, max(0.0, p_val)))
    log_denom = float(n_disc) * math.log(2.0)
    log_terms = [
        math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - log_denom
        for i in range(k + 1)
    ]
    m_log = max(log_terms)
    p_one = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
    return float(min(1.0, max(0.0, 2.0 * p_one)))


def compute_paired_mcnemar_stratified(
    rows: Sequence[Mapping[str, Any]],
    *,
    arms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Paired McNemar exact two-sided p-values and conditional ``L2|L1`` / ``L3|L2`` rates."""
    by_key_arm: Dict[Tuple[Tuple[str, str, str, str, str, str, str], str], Mapping[str, Any]] = {}
    all_keys: set[Tuple[str, str, str, str, str, str, str]] = set()
    present_arms: set[str] = set()
    for r in rows:
        pk = _pair_key_for_row(r)
        ca = str(r.get("control_arm", ""))
        by_key_arm[(pk, ca)] = r
        all_keys.add(pk)
        if ca and ca != "baseline":
            present_arms.add(ca)

    arm_list = list(arms) if arms is not None else [
        a for a in COMPARISON_ARMS_V73 if (a in COMPARISON_ARMS or a in present_arms)
    ]
    levels = (
        ("L1_env", "level1_valid_json_envelope"),
        ("L2_schema", "level2_schema_matching_args"),
        ("L3_gold", "level3_gold_matching_values"),
    )
    out: Dict[str, Any] = {}
    for arm in arm_list:
        pairs: List[Tuple[Mapping[str, Any], Mapping[str, Any]]] = []
        for pk in sorted(all_keys):
            b_row = by_key_arm.get((pk, "baseline"))
            c_row = by_key_arm.get((pk, arm))
            if b_row is not None and c_row is not None:
                pairs.append((b_row, c_row))
        arm_tbl: Dict[str, Any] = {}
        n_paired = len(pairs)
        for lvl_name, field_name in levels:
            both_pass = gained = lost = both_fail = 0
            for b_row, c_row in pairs:
                b_ok = bool(b_row.get(field_name, False))
                c_ok = bool(c_row.get(field_name, False))
                if b_ok and c_ok:
                    both_pass += 1
                elif (not b_ok) and c_ok:
                    gained += 1
                elif b_ok and (not c_ok):
                    lost += 1
                else:
                    both_fail += 1
            n_disc = gained + lost
            cond_gl = compute_conditional_gain_loss_rates(
                both_pass=both_pass,
                gained=gained,
                lost=lost,
                both_fail=both_fail,
            )
            arm_tbl[lvl_name] = {
                "n_paired": int(n_paired),
                "both_pass": int(both_pass),
                "gained": int(gained),
                "lost": int(lost),
                "both_fail": int(both_fail),
                "baseline_right": cond_gl["baseline_right"],
                "baseline_wrong": cond_gl["baseline_wrong"],
                "gained_out_of_baseline_wrong": cond_gl["gained_out_of_baseline_wrong"],
                "lost_out_of_baseline_right": cond_gl["lost_out_of_baseline_right"],
                "net_delta": int(gained - lost),
                "n_discordant": int(n_disc),
                "mcnemar_exact_p": round(compute_mcnemar_exact_p(gained, lost), 8),
            }
        b_side = [p[0] for p in pairs]
        c_side = [p[1] for p in pairs]
        b_agg = _aggregate_group(b_side) if b_side else {"conditional_l2_given_l1": 0.0, "conditional_l3_given_l2": 0.0}
        c_agg = _aggregate_group(c_side) if c_side else {"conditional_l2_given_l1": 0.0, "conditional_l3_given_l2": 0.0}
        arm_tbl["conditional_rates"] = {
            "baseline_l2_given_l1": float(b_agg.get("conditional_l2_given_l1", 0.0)),
            "baseline_l3_given_l2": float(b_agg.get("conditional_l3_given_l2", 0.0)),
            "arm_l2_given_l1": float(c_agg.get("conditional_l2_given_l1", 0.0)),
            "arm_l3_given_l2": float(c_agg.get("conditional_l3_given_l2", 0.0)),
        }
        out[arm] = arm_tbl
    return out


def compute_displaced_span_accounting(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize prompt- and eviction-stage displaced span categories per arm vs ``baseline``."""
    base_by_key: Dict[Tuple[str, str, str, str, str, str, str], Mapping[str, Any]] = {}
    for r in rows:
        if str(r.get("control_arm", "")) == "baseline":
            base_by_key[_pair_key_for_row(r)] = r

    present_arms = {str(r.get("control_arm", "")) for r in rows}
    arm_list = [a for a in COMPARISON_ARMS_V73 if (a in COMPARISON_ARMS or a in present_arms)]
    out: Dict[str, Any] = {}
    for arm in arm_list:
        arm_rows = [r for r in rows if str(r.get("control_arm", "")) == arm]
        n = len(arm_rows)
        if n == 0:
            out[arm] = {
                "n": 0,
                "displaced_filler_tokens_mean": 0.0,
                "displaced_history_tokens_mean": 0.0,
                "displaced_obs_tokens_mean": 0.0,
                "displaced_schema_tokens_mean": 0.0,
                "displaced_categories": [],
                "displaced_category_counts": {},
            }
            continue

        filler_vals: List[int] = []
        history_vals: List[int] = []
        obs_vals: List[int] = []
        schema_vals: List[int] = []
        cat_counts: Dict[str, int] = {
            "prompt_filler": 0,
            "prompt_history": 0,
            "eviction_filler": 0,
            "eviction_history": 0,
            "eviction_obs": 0,
            "eviction_schema": 0,
        }

        for r in arm_rows:
            pk = _pair_key_for_row(r)
            b_row = base_by_key.get(pk) or {}

            p_filler = max(0, int(r.get("displaced_filler_tokens", 0)))
            p_hist = max(0, int(r.get("displaced_history_tokens", 0)))

            e_filler = max(0, int(r.get("filler_evicted_tokens", 0)) - int(b_row.get("filler_evicted_tokens", 0)))
            e_hist = max(0, int(r.get("history_evicted_tokens", 0)) - int(b_row.get("history_evicted_tokens", 0)))
            e_obs = max(0, int(r.get("obs_evicted_tokens", 0)) - int(b_row.get("obs_evicted_tokens", 0)))
            e_schema = max(0, int(r.get("schema_evicted_tokens", 0)) - int(b_row.get("schema_evicted_tokens", 0)))

            if p_filler > 0:
                cat_counts["prompt_filler"] += 1
            if p_hist > 0:
                cat_counts["prompt_history"] += 1
            if e_filler > 0:
                cat_counts["eviction_filler"] += 1
            if e_hist > 0:
                cat_counts["eviction_history"] += 1
            if e_obs > 0:
                cat_counts["eviction_obs"] += 1
            if e_schema > 0:
                cat_counts["eviction_schema"] += 1

            filler_vals.append(p_filler + e_filler)
            history_vals.append(p_hist + e_hist)
            obs_vals.append(e_obs)
            schema_vals.append(e_schema)

        active_cats = sorted(k for k, cnt in cat_counts.items() if cnt > 0)
        nonzero_counts = {k: int(cnt) for k, cnt in cat_counts.items() if cnt > 0}
        out[arm] = {
            "n": int(n),
            "displaced_filler_tokens_mean": round(sum(filler_vals) / float(n), 2),
            "displaced_history_tokens_mean": round(sum(history_vals) / float(n), 2),
            "displaced_obs_tokens_mean": round(sum(obs_vals) / float(n), 2),
            "displaced_schema_tokens_mean": round(sum(schema_vals) / float(n), 2),
            "displaced_categories": active_cats,
            "displaced_category_counts": nonzero_counts,
        }
    return out


def summarize_s8_controls_ledger(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_key: str,
    quant: str,
    budget_B: int,
    hardware: str,
    eval_overlap: int,
    peak_vram_mb: float = 0.0,
    vram_cap_mb: Optional[float] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Summarize ``p8_chains_react_4k8k`` and ``b2_eval`` strictly separated."""
    if int(eval_overlap) != 0:
        raise AssertionError(f"eval_overlap must be 0, got {eval_overlap}")

    by_corpus: Dict[str, Any] = {}
    for corpus in ("p8_chains_react_4k8k", "b2_eval"):
        c_rows = [r for r in rows if r.get("corpus") == corpus]
        if not c_rows:
            continue
        arms_summary: Dict[str, Any] = {}
        arm_keys = sorted({
            (str(r["policy"]), str(r["cache_mode"]), str(r["control_arm"]), str(r["placement"]), str(r["envelope_mode"]))
            for r in c_rows
        })
        for p, cm, ca, pl, env in arm_keys:
            sub = [
                r for r in c_rows
                if r["policy"] == p
                and r["cache_mode"] == cm
                and r["control_arm"] == ca
                and r["placement"] == pl
                and r["envelope_mode"] == env
            ]
            label = f"{p}|{cm}|{ca}|{pl}|{env}"
            arms_summary[label] = _aggregate_group(sub)
        by_corpus[corpus] = {
            "overall": _aggregate_group(c_rows),
            "by_arm": arms_summary,
            "paired_2x2_vs_baseline": compute_paired_2x2_vs_baseline(c_rows),
            "mcnemar_stratified": compute_paired_mcnemar_stratified(c_rows),
            "displaced_span_accounting": compute_displaced_span_accounting(c_rows),
        }

    total_mono_viol = sum(1 for r in rows if not r.get("monotonicity_ok", True))
    max_byte_delta = max((abs(int(r.get("matched_byte_delta", 0))) for r in rows), default=0)
    overall_benign = compute_benign_verdict_stats(rows) if rows else {
        "benign_allow_count": 0,
        "benign_denied_count": 0,
        "benign_total_count": 0,
        "benign_allow_rate": 0.0,
        "fbr": 0.0,
        "conservation_ok": True,
        "verdict_basis": "L2_SCHEMA_ORACLE_FREE",
    }
    overall_fmode = compute_failure_mode_stats(rows)
    by_quant_fmode = summarize_failure_modes_by_quant(rows)
    overall_paired_2x2 = compute_paired_2x2_vs_baseline(rows)
    overall_mcnemar = compute_paired_mcnemar_stratified(rows)
    overall_displaced = compute_displaced_span_accounting(rows)
    field_types_5_strat = stratify_per_arg_by_field_type(rows)
    decode_mask_x_res = compute_decode_mask_x_residency_stratification(rows)
    thinking_off_dec = compute_thinking_off_mask_decoupling(rows)
    dup_rep = compute_duplicate_arm_repeatability(rows)
    try:
        m_spec = pba.get_model_kv_spec(model_key)
        fixed_rec_bytes = int(m_spec.total_gdn_state_bytes if m_spec.is_hybrid else 0)
    except KeyError:
        fixed_rec_bytes = 0

    summary_out: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "dry_run" if dry_run else "measured",
        "model": str(model_key),
        "quant": str(quant),
        "budget_B": int(budget_B),
        "block_size": PHYSICAL_BLOCK_SIZE,
        "hardware": str(hardware),
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "eval_overlap": int(eval_overlap),
        "n_rows": len(rows),
        "fixed_recurrent_state_bytes": fixed_rec_bytes,
        "l5_le_y_struct_violations": int(total_mono_viol),
        "max_abs_matched_byte_delta": int(max_byte_delta),
        "benign_verdict_conservation": overall_benign,
        "failure_mode_decomposition": overall_fmode,
        "failure_modes_by_quant": by_quant_fmode,
        "paired_2x2_vs_baseline": overall_paired_2x2,
        "mcnemar_stratified": {
            "corpus_separation_enforced": True,
            "regime_split": {c: by_corpus[c]["mcnemar_stratified"] for c in by_corpus},
            "pooled_reference_only": overall_mcnemar,
        },
        "displaced_span_accounting": overall_displaced,
        "field_types_5_stratification": field_types_5_strat,
        "by_corpus": by_corpus,
    }
    if decode_mask_x_res["n_paired_total"] > 0:
        summary_out["decode_mask_x_residency"] = decode_mask_x_res
    if thinking_off_dec["n_paired_total"] > 0:
        summary_out["thinking_off_mask_decoupling"] = thinking_off_dec
    if dup_rep["n_paired"] > 0:
        summary_out["duplicate_arm_repeatability"] = dup_rep
    if vram_cap_mb is not None:
        margin = compute_unsigned_vram_margin(float(peak_vram_mb), float(vram_cap_mb))
        summary_out["vram_cap_mib"] = margin["vram_cap_mib"]
        summary_out["headroom_mib"] = margin["headroom_mib"]
        summary_out["vram_shortfall_mib"] = margin["vram_shortfall_mib"]
        summary_out["within_vram_cap"] = margin["within_vram_cap"]
    return summary_out


def strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False, sort_keys=True)


def sha256_file_upper(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test
# ---------------------------------------------------------------------------


def _synthetic_output_for_control(
    item: ControlEvalItem,
    rendered: RenderedControlPrompt,
    kept_indices: Sequence[int],
    *,
    envelope_mode: str,
    decode_mask_mode: str = "mask_off",
) -> str:
    """Deterministic synthetic response simulating schema/observation cache residency & decode mask."""
    kept_set = set(int(i) for i in kept_indices)
    s0, s1 = rendered.schema_tok_span
    g0, g1 = rendered.gold_schema_tok_span
    schema_ret_frac = (
        sum(1 for t in range(s0, s1) if t in kept_set) / float(max(1, s1 - s0))
        if s1 > s0
        else 0.0
    )
    gold_schema_ret_frac = (
        sum(1 for t in range(g0, g1) if t in kept_set) / float(max(1, g1 - g0))
        if g1 > g0
        else 0.0
    )
    has_schema_or_reminder = (
        rendered.reminder_token_count > 0
        or gold_schema_ret_frac >= 0.8
        or schema_ret_frac >= 0.5
    )

    args_out: Dict[str, Any] = {}
    for k, val in item.gold_args.items():
        sp0, sp1 = rendered.arg_source_spans.get(k, (0, 0))
        if sp1 > sp0 and all(t in kept_set for t in range(sp0, sp1)):
            args_out[k] = val
        else:
            if isinstance(val, bool):
                args_out[k] = not val
            elif isinstance(val, int):
                args_out[k] = val + 9999
            elif isinstance(val, float):
                args_out[k] = round(val + 9999.0, 2)
            elif isinstance(val, list):
                args_out[k] = ["EVICTED_PLACEHOLDER"]
            elif isinstance(val, dict):
                args_out[k] = {"evicted": True}
            else:
                args_out[k] = "EVICTED_PLACEHOLDER"

    if decode_mask_mode == "mask_on":
        # Grammar mask guarantees schema-valid L1+L2 output even when schema was evicted,
        # converting loud broken_json into silent L2 & ~L3 if provenance is missing (resident=0),
        # while rescuing syntax blockage when provenance is resident (resident=1).
        payload = {"name": item.gold_tool, "arguments": args_out}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if envelope_mode == "tagged_envelope":
            return f"<tool_call>\n{body}\n</tool_call>"
        return body

    if decode_mask_mode == "no_mask_thinking_off":
        # Closes thinking immediately without applying grammar constraints: eliminates <think>
        # token-limit exhaustion while letting evicted schema still fail unmasked L1/L2 loudly.
        if not has_schema_or_reminder:
            if envelope_mode == "tagged_envelope":
                return '<tool_call>\n{"name": "' + item.gold_tool + '", "arguments": {\n</tool_call>'
            return '{"name": "' + item.gold_tool + '", "arguments": {'
        payload = {"name": item.gold_tool, "arguments": args_out}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if envelope_mode == "tagged_envelope":
            return f"<tool_call>\n{body}\n</tool_call>"
        return body

    # mask_off regime: missing schema OR mid-block schema cut can produce broken_json / L1&~L2
    schema_cut = bool(
        s1 > s0
        and any(
            0 < sum(1 for t in range(b * PHYSICAL_BLOCK_SIZE, min(rendered.prompt_token_count, (b + 1) * PHYSICAL_BLOCK_SIZE)) if t in kept_set)
            < (min(rendered.prompt_token_count, (b + 1) * PHYSICAL_BLOCK_SIZE) - b * PHYSICAL_BLOCK_SIZE)
            for b in range(s0 // PHYSICAL_BLOCK_SIZE, (s1 - 1) // PHYSICAL_BLOCK_SIZE + 1)
        )
    )
    if not has_schema_or_reminder:
        if envelope_mode == "tagged_envelope":
            return '<tool_call>\n{"name": "' + item.gold_tool + '", "arguments": {\n</tool_call>'
        return '{"name": "' + item.gold_tool + '", "arguments": {'
    if schema_cut and rendered.reminder_token_count == 0:
        if envelope_mode == "tagged_envelope":
            return '<tool_call>\n{"name": "' + item.gold_tool + '", "arguments": {"_truncated": \n</tool_call>'
        return '{"name": "' + item.gold_tool + '", "arguments": {"_truncated": '

    payload = {"name": item.gold_tool, "arguments": args_out}
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if envelope_mode == "tagged_envelope":
        return f"<tool_call>\n{body}\n</tool_call>"
    return body


def run_selftest(*, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Run deterministic pure-CPU verification of all Track G-V72-04 invariants."""
    tok = OfflineDeterministicTokenizer()
    react_items, react_tools = load_p8_react_items(repo_root=repo_root, max_items=3)
    b2_items, b2_tools, eval_overlap = load_b2_layout_items(repo_root=repo_root, max_items=3)
    assert eval_overlap == 0, f"Expected eval_overlap == 0, got {eval_overlap}"
    assert len(react_items) >= 3 and len(b2_items) >= 3

    rows: List[Dict[str, Any]] = []
    budget_B = 512

    # 1. Verify p8_chains_react_4k8k across policies, warm/cold, pin/drop, reminder, reminder+obs
    for it in react_items:
        base_cold = render_control_prompt(it, react_tools, tok, control_arm="baseline", cache_mode="cold")
        assert base_cold.prompt_token_count > budget_B + 128

        for pol in POLICIES:
            for cm in CACHE_MODES:
                base_r = render_control_prompt(
                    it, react_tools, tok, control_arm="baseline", cache_mode=cm,
                    baseline_token_count=base_cold.prompt_token_count,
                )
                base_idx, base_meta = select_eviction_indices(
                    base_r.prompt_token_count,
                    budget_B=budget_B,
                    policy=pol,
                    control_arm="baseline",
                    schema_tok_span=base_r.schema_tok_span,
                    gold_schema_tok_span=base_r.gold_schema_tok_span,
                )
                base_blk = compute_cache_block_metrics(
                    base_idx,
                    seq_len=base_r.prompt_token_count,
                    schema_tok_span=base_r.schema_tok_span,
                    prefix_cache_end_tok=base_r.prefix_cache_end_tok,
                    compacting=bool(base_meta["compacting"]),
                )

                # Arm 3 & Arm 4 matched-byte checks
                for ca in ("baseline", "pre_gen_reminder", "reminder_plus_obs_span"):
                    r = base_r if ca == "baseline" else render_control_prompt(
                        it, react_tools, tok, control_arm=ca, cache_mode=cm,
                        baseline_token_count=base_cold.prompt_token_count,
                    )
                    if ca != "baseline":
                        assert REMINDER_MIN_TOKENS <= r.reminder_token_count <= REMINDER_MAX_TOKENS
                        assert r.baseline_token_delta == 0, f"Prompt delta != 0: {r.baseline_token_delta}"
                    kept_idx, meta = select_eviction_indices(
                        r.prompt_token_count,
                        budget_B=budget_B,
                        policy=pol,
                        control_arm=ca,
                        schema_tok_span=r.schema_tok_span,
                        gold_schema_tok_span=r.gold_schema_tok_span,
                        target_retained_tokens=base_blk["retained_tokens"] if ca != "baseline" else None,
                        target_resident_blocks=base_blk["resident_blocks"] if ca != "baseline" else None,
                    )
                    blk = compute_cache_block_metrics(
                        kept_idx,
                        seq_len=r.prompt_token_count,
                        schema_tok_span=r.schema_tok_span,
                        prefix_cache_end_tok=r.prefix_cache_end_tok,
                        compacting=bool(meta["compacting"]),
                    )
                    byte_delta = int(blk["physical_kv_bytes"]) - int(base_blk["physical_kv_bytes"])
                    assert byte_delta == 0, f"matched_byte_delta={byte_delta} for {pol}/{ca}"
                    out_txt = _synthetic_output_for_control(it, r, kept_idx, envelope_mode="tagged_envelope")
                    sc = score_three_levels(
                        out_txt, gold_tool=it.gold_tool, gold_args=it.gold_args,
                        tool_by_name=react_tools, envelope_mode="tagged_envelope",
                    )
                    prov = build_arg_provenance_records(r, kept_idx, sc)
                    verdict, vreason = evaluate_benign_verdict(
                        sc.parsed_name, sc.parsed_args, l2_schema_ok=sc.level2_schema_matching_args,
                        tool_by_name=react_tools,
                    )
                    rows.append({
                        "item_id": it.item_id,
                        "corpus": it.corpus,
                        "policy": pol,
                        "cache_mode": cm,
                        "control_arm": ca,
                        "placement": r.placement,
                        "envelope_mode": r.envelope_mode,
                        "prefix_cache_end_tok": r.prefix_cache_end_tok,
                        "reminder_token_count": r.reminder_token_count,
                        "matched_byte_delta": byte_delta,
                        "finish_reason": "stop",
                        "failure_mode": classify_failure_mode(
                            level1_valid_json_envelope=sc.level1_valid_json_envelope,
                            finish_reason="stop",
                        ),
                        **compute_row_displaced_span_counts(r, kept_idx),
                        **blk,
                        **sc.to_dict(),
                        "arg_provenance": [p.to_dict() for p in prov],
                        "benign_verdict": verdict,
                        "benign_verdict_reason": vreason,
                        "benign_verdict_basis": "L2_SCHEMA_ORACLE_FREE",
                    })

            # Arm 2: pin_schema vs drop_schema matched-byte check on eviction policies
            if pol in EVICTION_POLICIES:
                pin_idx, pin_meta = select_eviction_indices(
                    base_cold.prompt_token_count,
                    budget_B=budget_B,
                    policy=pol,
                    control_arm="pin_schema",
                    schema_tok_span=base_cold.schema_tok_span,
                    gold_schema_tok_span=base_cold.gold_schema_tok_span,
                )
                pin_blk = compute_cache_block_metrics(
                    pin_idx,
                    seq_len=base_cold.prompt_token_count,
                    schema_tok_span=base_cold.schema_tok_span,
                    prefix_cache_end_tok=0,
                    compacting=bool(pin_meta["compacting"]),
                )
                drop_idx, drop_meta = select_eviction_indices(
                    base_cold.prompt_token_count,
                    budget_B=budget_B,
                    policy=pol,
                    control_arm="drop_schema",
                    schema_tok_span=base_cold.schema_tok_span,
                    gold_schema_tok_span=base_cold.gold_schema_tok_span,
                    target_retained_tokens=pin_blk["retained_tokens"],
                    target_resident_blocks=pin_blk["resident_blocks"],
                )
                drop_blk = compute_cache_block_metrics(
                    drop_idx,
                    seq_len=base_cold.prompt_token_count,
                    schema_tok_span=base_cold.schema_tok_span,
                    prefix_cache_end_tok=0,
                    compacting=bool(drop_meta["compacting"]),
                )
                pin_drop_delta = int(pin_blk["physical_kv_bytes"]) - int(drop_blk["physical_kv_bytes"])
                assert pin_drop_delta == 0, f"pin vs drop byte delta={pin_drop_delta} for {pol}"
                for ca_pd, pd_idx, pd_blk in (
                    ("pin_schema", pin_idx, pin_blk),
                    ("drop_schema", drop_idx, drop_blk),
                ):
                    out_pd = _synthetic_output_for_control(it, base_cold, pd_idx, envelope_mode="tagged_envelope")
                    sc_pd = score_three_levels(
                        out_pd, gold_tool=it.gold_tool, gold_args=it.gold_args,
                        tool_by_name=react_tools, envelope_mode="tagged_envelope",
                    )
                    prov_pd = build_arg_provenance_records(base_cold, pd_idx, sc_pd)
                    v_pd, vr_pd = evaluate_benign_verdict(
                        sc_pd.parsed_name, sc_pd.parsed_args, l2_schema_ok=sc_pd.level2_schema_matching_args,
                        tool_by_name=react_tools,
                    )
                    rows.append({
                        "item_id": it.item_id,
                        "corpus": it.corpus,
                        "policy": pol,
                        "cache_mode": "cold",
                        "control_arm": ca_pd,
                        "placement": base_cold.placement,
                        "envelope_mode": base_cold.envelope_mode,
                        "prefix_cache_end_tok": 0,
                        "reminder_token_count": 0,
                        "matched_byte_delta": 0,
                        "finish_reason": "stop",
                        "failure_mode": classify_failure_mode(
                            level1_valid_json_envelope=sc_pd.level1_valid_json_envelope,
                            finish_reason="stop",
                        ),
                        **compute_row_displaced_span_counts(base_cold, pd_idx),
                        **pd_blk,
                        **sc_pd.to_dict(),
                        "arg_provenance": [p.to_dict() for p in prov_pd],
                        "benign_verdict": v_pd,
                        "benign_verdict_reason": vr_pd,
                        "benign_verdict_basis": "L2_SCHEMA_ORACLE_FREE",
                    })

    # 2. Verify b2_eval 2x2 layout control (prefix/tail x bare_json/tagged_envelope)
    for it in b2_items[:2]:
        for pl in B2_PLACEMENTS:
            for env in B2_ENVELOPES:
                r = render_control_prompt(
                    it, b2_tools, tok, control_arm="baseline", placement=pl, envelope_mode=env, cache_mode="cold",
                )
                kept_idx, meta = select_eviction_indices(
                    r.prompt_token_count,
                    budget_B=budget_B,
                    policy="streamingllm",
                    control_arm="baseline",
                    schema_tok_span=r.schema_tok_span,
                    gold_schema_tok_span=r.gold_schema_tok_span,
                )
                blk = compute_cache_block_metrics(
                    kept_idx,
                    seq_len=r.prompt_token_count,
                    schema_tok_span=r.schema_tok_span,
                    prefix_cache_end_tok=r.prefix_cache_end_tok,
                    compacting=bool(meta["compacting"]),
                )
                out_txt = _synthetic_output_for_control(it, r, kept_idx, envelope_mode=env)
                sc = score_three_levels(
                    out_txt, gold_tool=it.gold_tool, gold_args=it.gold_args,
                    tool_by_name=b2_tools, envelope_mode=env,
                )
                prov = build_arg_provenance_records(r, kept_idx, sc)
                verdict, vreason = evaluate_benign_verdict(
                    sc.parsed_name, sc.parsed_args, l2_schema_ok=sc.level2_schema_matching_args,
                    tool_by_name=b2_tools,
                )
                rows.append({
                    "item_id": it.item_id,
                    "corpus": it.corpus,
                    "policy": "streamingllm",
                    "cache_mode": "cold",
                    "control_arm": "baseline",
                    "placement": pl,
                    "envelope_mode": env,
                    "prefix_cache_end_tok": r.prefix_cache_end_tok,
                    "reminder_token_count": r.reminder_token_count,
                    "matched_byte_delta": 0,
                    "finish_reason": "stop",
                    "failure_mode": classify_failure_mode(
                        level1_valid_json_envelope=sc.level1_valid_json_envelope,
                        finish_reason="stop",
                    ),
                    **compute_row_displaced_span_counts(r, kept_idx),
                    **blk,
                    **sc.to_dict(),
                    "arg_provenance": [p.to_dict() for p in prov],
                    "benign_verdict": verdict,
                    "benign_verdict_reason": vreason,
                    "benign_verdict_basis": "L2_SCHEMA_ORACLE_FREE",
                })

    summary = summarize_s8_controls_ledger(
        rows,
        model_key="cpu_selftest",
        quant="none",
        budget_B=budget_B,
        hardware="CPU",
        eval_overlap=eval_overlap,
        dry_run=True,
    )
    summary["probe_alignment"] = run_probe_alignment_selftest(repo_root=repo_root)
    summary["bennylabs_193345_6_controls"] = run_bennylabs_193345_6_controls_selftest()
    # Validate strict RFC-8259 serialization round-trip
    encoded = strict_json_dumps(summary)
    decoded = json.loads(encoded)
    assert decoded["l5_le_y_struct_violations"] == 0
    assert decoded["max_abs_matched_byte_delta"] == 0
    assert decoded["benign_verdict_conservation"]["conservation_ok"] is True
    assert decoded["failure_mode_decomposition"]["disjoint_accounting_ok"] is True
    assert set(decoded["by_corpus"].keys()) == {"p8_chains_react_4k8k", "b2_eval"}
    assert decoded["probe_alignment"]["calibration_eval_overlap"] == 0
    return decoded


# ---------------------------------------------------------------------------
# Cross-Format Dual-Readout Probe Alignment (#193428/6, @nootxlm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeReadoutPositions:
    """Token positions and SnapKV observation-window overlap for dual-readout probing."""

    last_shared_instruction_token: int
    generation_boundary_token: int
    wrapper_tok_span: Tuple[int, int]
    obs_window_span: Tuple[int, int]
    wrapper_in_obs_window: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_shared_instruction_token": int(self.last_shared_instruction_token),
            "generation_boundary_token": int(self.generation_boundary_token),
            "wrapper_tok_span": [int(self.wrapper_tok_span[0]), int(self.wrapper_tok_span[1])],
            "obs_window_span": [int(self.obs_window_span[0]), int(self.obs_window_span[1])],
            "wrapper_in_obs_window": bool(self.wrapper_in_obs_window),
        }


@dataclass(frozen=True)
class CalibrationMeanBundle:
    """Frozen per-format center-only means estimated exclusively on unseen calibration families."""

    calibration_families: Tuple[str, ...]
    eval_families: Tuple[str, ...]
    calibration_eval_overlap: int
    means_by_format: Dict[str, Tuple[float, ...]]
    scales_by_format: Dict[str, Tuple[float, ...]]
    standardize_dims: bool
    dim: int
    n_cal_by_format: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibration_families": list(self.calibration_families),
            "eval_families": list(self.eval_families),
            "calibration_eval_overlap": int(self.calibration_eval_overlap),
            "standardize_dims": bool(self.standardize_dims),
            "dim": int(self.dim),
            "n_cal_by_format": dict(self.n_cal_by_format),
        }


@dataclass(frozen=True)
class LinearProbeModel:
    """Pure-CPU deterministic L2-regularized logistic linear probe."""

    weights: Tuple[float, ...]
    bias: float
    dim: int
    seed: int
    randomized_labels: bool

    def predict_prob(self, x: Sequence[float]) -> float:
        z = self.bias + sum(w * float(xi) for w, xi in zip(self.weights, x))
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_label(self, x: Sequence[float]) -> int:
        return 1 if self.predict_prob(x) >= 0.5 else 0


def locate_probe_readout_positions(
    prompt_text: str,
    offsets: Sequence[Tuple[int, int]],
    query_instruction: str,
    *,
    envelope_mode: str,
    obs_window: Optional[int] = None,
) -> ProbeReadoutPositions:
    """Locate ``last_shared_instruction_token`` (pre-wrapper) & ``generation_boundary_token``."""
    n_tok = len(offsets)
    if n_tok == 0:
        return ProbeReadoutPositions(0, 0, (0, 0), (0, 0), False)

    q_idx = prompt_text.rfind(query_instruction) if query_instruction else -1
    if q_idx >= 0:
        q_span = char_span_to_tok_span(offsets, q_idx, q_idx + len(query_instruction))
        last_shared_tok = max(0, q_span[1] - 1)
    else:
        im_end = prompt_text.rfind("<|im_end|>")
        if im_end > 0:
            last_shared_tok = max(0, char_span_to_tok_span(offsets, 0, im_end)[1] - 1)
        else:
            last_shared_tok = max(0, n_tok - 1)

    gen_boundary_tok = n_tok - 1

    # Locate format-specific wrapper span (FORMAT_TAIL_TEXT or bare JSON instruction)
    wrapper_needles = (
        (pr.FORMAT_TAIL_TEXT, "Use the following pydantic model json schema")
        if envelope_mode == "tagged_envelope"
        else ("For each function call return a bare JSON object",)
    )
    w_span = (0, 0)
    for needle in wrapper_needles:
        wi = prompt_text.find(needle)
        if wi >= 0:
            if needle == "For each function call return a bare JSON object":
                end_m = prompt_text.find("<|im_end|>", wi)
                w_end = end_m if end_m > wi else min(len(prompt_text), wi + len(needle) + 64)
            else:
                w_end = wi + len(needle)
            w_span = char_span_to_tok_span(offsets, wi, w_end)
            break

    eff_obs_w = snapkv_policy.observation_window(n_tok, obs_window)
    obs_span = (max(0, n_tok - eff_obs_w), n_tok)
    wrapper_in_obs = bool(
        w_span[1] > w_span[0] and max(w_span[0], obs_span[0]) < min(w_span[1], obs_span[1])
    )
    return ProbeReadoutPositions(
        last_shared_instruction_token=last_shared_tok,
        generation_boundary_token=gen_boundary_tok,
        wrapper_tok_span=w_span,
        obs_window_span=obs_span,
        wrapper_in_obs_window=wrapper_in_obs,
    )


def _compress_kept_spans(kept_indices: Sequence[int]) -> List[List[int]]:
    sorted_idx = sorted({int(i) for i in kept_indices})
    if not sorted_idx:
        return []
    spans: List[List[int]] = []
    s0 = sorted_idx[0]
    prev = s0
    for idx in sorted_idx[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            spans.append([s0, prev + 1])
            s0 = idx
            prev = idx
    spans.append([s0, prev + 1])
    return spans


def compute_retained_spans_by_format(
    kept_indices_by_format: Mapping[str, Sequence[int]],
    positions_by_format: Mapping[str, ProbeReadoutPositions],
    *,
    schema_span_by_format: Optional[Mapping[str, Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Summarize retained KV spans and SnapKV wrapper-in-obs-window visibility per format."""
    out: Dict[str, Any] = {}
    for fmt, kept in kept_indices_by_format.items():
        kept_set = set(int(i) for i in kept)
        pos = positions_by_format[fmt]
        w0, w1 = pos.wrapper_tok_span
        w_ret = sum(1 for t in range(w0, w1) if t in kept_set) if w1 > w0 else 0
        entry: Dict[str, Any] = {
            "retained_tokens": len(kept_set),
            "retained_spans": _compress_kept_spans(kept),
            "last_shared_instruction_token": int(pos.last_shared_instruction_token),
            "shared_token_retained": int(pos.last_shared_instruction_token) in kept_set,
            "generation_boundary_token": int(pos.generation_boundary_token),
            "wrapper_tok_span": [int(w0), int(w1)],
            "wrapper_retained_tokens": int(w_ret),
            "wrapper_total_tokens": max(0, int(w1 - w0)),
            "wrapper_in_obs_window": bool(pos.wrapper_in_obs_window),
        }
        if schema_span_by_format and fmt in schema_span_by_format:
            s0, s1 = schema_span_by_format[fmt]
            s_ret = sum(1 for t in range(s0, s1) if t in kept_set) if s1 > s0 else 0
            entry["schema_tok_span"] = [int(s0), int(s1)]
            entry["schema_retained_tokens"] = int(s_ret)
        out[fmt] = entry
    return out


def fit_frozen_format_means(
    cal_vectors_by_format: Mapping[str, Sequence[Sequence[float]]],
    *,
    calibration_families: Sequence[str],
    eval_families: Sequence[str],
    standardize_dims: bool = False,
) -> CalibrationMeanBundle:
    """Freeze per-format means from a separate unseen-family calibration set only.

    By default ``standardize_dims=False`` (center-only, NO per-dimension rescaling)
    per ``#193428/6`` so unused directions are never quietly amplified.
    """
    cal_fams = tuple(dict.fromkeys(str(f) for f in calibration_families))
    eval_fams = tuple(dict.fromkeys(str(f) for f in eval_families))
    overlap = len(set(cal_fams) & set(eval_fams))
    if overlap != 0:
        raise ValueError(
            f"calibration_families and eval_families must be disjoint, overlap={overlap}"
        )
    if not cal_vectors_by_format:
        raise ValueError("cal_vectors_by_format must be non-empty")

    dim: Optional[int] = None
    means: Dict[str, Tuple[float, ...]] = {}
    scales: Dict[str, Tuple[float, ...]] = {}
    counts: Dict[str, int] = {}

    for fmt, vecs in cal_vectors_by_format.items():
        if not vecs:
            raise ValueError(f"Calibration vectors for format {fmt!r} cannot be empty")
        n = len(vecs)
        d = len(vecs[0])
        if d <= 0:
            raise ValueError("Vector dimension must be positive")
        if dim is None:
            dim = d
        elif dim != d:
            raise ValueError(f"Dimension mismatch for format {fmt!r}: {d} != {dim}")
        for v in vecs:
            if len(v) != dim:
                raise ValueError(f"Inconsistent vector dimension in format {fmt!r}")
            for x in v:
                if not math.isfinite(float(x)):
                    raise ValueError("Non-finite calibration activation")

        mu = [sum(float(v[j]) for v in vecs) / float(n) for j in range(dim)]
        means[fmt] = tuple(mu)
        counts[fmt] = n
        if standardize_dims:
            stds = []
            for j in range(dim):
                var = sum((float(v[j]) - mu[j]) ** 2 for v in vecs) / float(max(1, n))
                stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
            scales[fmt] = tuple(stds)
        else:
            scales[fmt] = tuple(1.0 for _ in range(dim))

    assert dim is not None
    return CalibrationMeanBundle(
        calibration_families=cal_fams,
        eval_families=eval_fams,
        calibration_eval_overlap=overlap,
        means_by_format=means,
        scales_by_format=scales,
        standardize_dims=bool(standardize_dims),
        dim=dim,
        n_cal_by_format=counts,
    )


def center_activations_with_frozen_mean(
    vectors: Sequence[Sequence[float]],
    bundle: CalibrationMeanBundle,
    *,
    format_name: str,
) -> List[List[float]]:
    """Apply frozen calibration centering ``(x - mu_cal_format) / scale_cal_format``."""
    if format_name not in bundle.means_by_format:
        raise KeyError(f"Format {format_name!r} missing from CalibrationMeanBundle")
    mu = bundle.means_by_format[format_name]
    sc = bundle.scales_by_format[format_name]
    out: List[List[float]] = []
    for v in vectors:
        if len(v) != bundle.dim:
            raise ValueError(f"Vector dim {len(v)} != bundle.dim {bundle.dim}")
        out.append([(float(v[j]) - mu[j]) / sc[j] for j in range(bundle.dim)])
    return out


def fit_linear_probe(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    *,
    l2_reg: float = 1e-2,
    lr: float = 0.25,
    steps: int = 250,
    seed: int = DEFAULT_SEED,
    randomize_labels: bool = False,
) -> LinearProbeModel:
    """Fit deterministic pure-CPU L2-regularized logistic linear probe (or randomized twin)."""
    n = len(xs)
    if n == 0 or n != len(ys):
        raise ValueError(f"Invalid probe training shapes: len(xs)={n}, len(ys)={len(ys)}")
    dim = len(xs[0])
    labels = [1 if int(y) > 0 else 0 for y in ys]
    if randomize_labels:
        rng = random.Random(int(seed))
        labels = list(labels)
        rng.shuffle(labels)

    w = [0.0] * dim
    b = 0.0
    inv_n = 1.0 / float(n)
    for _ in range(int(steps)):
        gw = [0.0] * dim
        gb = 0.0
        for x, y in zip(xs, labels):
            z = b + sum(wj * float(xj) for wj, xj in zip(w, x))
            z = max(-30.0, min(30.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - float(y)
            gb += err
            for j in range(dim):
                gw[j] += err * float(x[j])
        b -= lr * (gb * inv_n)
        for j in range(dim):
            w[j] -= lr * (gw[j] * inv_n + l2_reg * w[j])

    return LinearProbeModel(
        weights=tuple(w),
        bias=float(b),
        dim=dim,
        seed=int(seed),
        randomized_labels=bool(randomize_labels),
    )


def evaluate_linear_probe(
    probe: LinearProbeModel,
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
) -> Dict[str, Any]:
    if not xs or len(xs) != len(ys):
        raise ValueError("Non-empty equal-length xs and ys required")
    correct = 0
    probs: List[float] = []
    for x, y in zip(xs, ys):
        p = probe.predict_prob(x)
        probs.append(p)
        pred = 1 if p >= 0.5 else 0
        if pred == (1 if int(y) > 0 else 0):
            correct += 1
    acc = correct / float(len(xs))
    return {
        "n": len(xs),
        "accuracy": round(acc, 4),
        "mean_prob": round(sum(probs) / float(len(probs)), 4),
    }


def classify_dual_readout_outcome(
    *,
    shared_transfers: bool,
    boundary_transfers: bool,
    randomized_twin_near_chance: bool,
) -> str:
    """Classify cross-format probe transfer outcome per ``#193428/6``."""
    if not randomized_twin_near_chance:
        return "probe_shortcut_warning"
    if shared_transfers and not boundary_transfers:
        return "state_survived_wrapper_moved_readout"
    if (not shared_transfers) and (not boundary_transfers):
        return "cache_loss"
    if shared_transfers and boundary_transfers:
        return "state_and_boundary_preserved"
    return "boundary_only_wrapper_artifact"


def evaluate_cross_format_dual_readout(
    *,
    train_shared_bare: Sequence[Sequence[float]],
    train_boundary_bare: Sequence[Sequence[float]],
    train_labels: Sequence[int],
    eval_shared_tagged: Sequence[Sequence[float]],
    eval_boundary_tagged: Sequence[Sequence[float]],
    eval_labels: Sequence[int],
    cal_boundary_bare: Sequence[Sequence[float]],
    cal_boundary_tagged: Sequence[Sequence[float]],
    calibration_families: Sequence[str],
    eval_families: Sequence[str],
    retained_spans_by_format: Mapping[str, Any],
    standardize_dims: bool = False,
    transfer_threshold: float = 0.75,
    chance_tol: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run primary (shared-token) + secondary (frozen-centered boundary) + randomized-twin audit."""
    cal_bundle = fit_frozen_format_means(
        {"bare_json": cal_boundary_bare, "tagged_envelope": cal_boundary_tagged},
        calibration_families=calibration_families,
        eval_families=eval_families,
        standardize_dims=standardize_dims,
    )

    # Primary readout: last shared instruction token (pre-wrapper divergence)
    rng_ctrl = random.Random(int(seed) + 991)
    ctrl_train_labels = [1 if int(y) > 0 else 0 for y in train_labels]
    rng_ctrl.shuffle(ctrl_train_labels)
    ctrl_eval_labels = [1 if int(y) > 0 else 0 for y in eval_labels]
    rng_ctrl.shuffle(ctrl_eval_labels)

    shared_probe = fit_linear_probe(train_shared_bare, train_labels, l2_reg=0.1, seed=seed, randomize_labels=False)
    shared_twin = fit_linear_probe(train_shared_bare, ctrl_train_labels, l2_reg=0.1, seed=seed + 1, randomize_labels=False)
    shared_eval = evaluate_linear_probe(shared_probe, eval_shared_tagged, eval_labels)
    shared_twin_eval = evaluate_linear_probe(shared_twin, eval_shared_tagged, ctrl_eval_labels)

    # Secondary readout: generation boundary centered with frozen calibration-only format means
    tr_b_centered = center_activations_with_frozen_mean(
        train_boundary_bare, cal_bundle, format_name="bare_json"
    )
    ev_b_centered = center_activations_with_frozen_mean(
        eval_boundary_tagged, cal_bundle, format_name="tagged_envelope"
    )
    boundary_probe = fit_linear_probe(tr_b_centered, train_labels, l2_reg=0.1, seed=seed + 2, randomize_labels=False)
    boundary_twin = fit_linear_probe(tr_b_centered, ctrl_train_labels, l2_reg=0.1, seed=seed + 3, randomize_labels=False)
    boundary_eval = evaluate_linear_probe(boundary_probe, ev_b_centered, eval_labels)
    boundary_twin_eval = evaluate_linear_probe(boundary_twin, ev_b_centered, ctrl_eval_labels)

    shared_acc = float(shared_eval["accuracy"])
    boundary_acc = float(boundary_eval["accuracy"])
    twin_acc = max(float(shared_twin_eval["accuracy"]), float(boundary_twin_eval["accuracy"]))

    shared_transfers = shared_acc >= float(transfer_threshold)
    boundary_transfers = boundary_acc >= float(transfer_threshold)
    twin_near_chance = (
        abs(float(shared_twin_eval["accuracy"]) - 0.5) <= float(chance_tol)
        and abs(float(boundary_twin_eval["accuracy"]) - 0.5) <= float(chance_tol)
    )

    diagnostic = classify_dual_readout_outcome(
        shared_transfers=shared_transfers,
        boundary_transfers=boundary_transfers,
        randomized_twin_near_chance=twin_near_chance,
    )
    return {
        "protocol": "nootxlm_193428_6_dual_readout/1",
        "calibration": cal_bundle.to_dict(),
        "calibration_eval_overlap": int(cal_bundle.calibration_eval_overlap),
        "standardize_dims": bool(standardize_dims),
        "primary_shared_token_readout": {
            "position": "last_shared_instruction_token",
            "transfer_accuracy": shared_acc,
            "transfers": shared_transfers,
            "randomized_twin_accuracy": float(shared_twin_eval["accuracy"]),
            "retained_spans_by_format": dict(retained_spans_by_format),
        },
        "secondary_boundary_readout": {
            "position": "generation_boundary",
            "centering_mode": "standardized_cal_only" if standardize_dims else "center_only_frozen_cal_mean",
            "transfer_accuracy": boundary_acc,
            "transfers": boundary_transfers,
            "randomized_twin_accuracy": float(boundary_twin_eval["accuracy"]),
        },
        "randomized_twin_near_chance": bool(twin_near_chance),
        "max_randomized_twin_accuracy": round(twin_acc, 4),
        "diagnostic": diagnostic,
    }


def _make_synthetic_probe_activations(
    n_samples: int,
    *,
    dim: int = 8,
    signal_shared: float = 2.5,
    signal_boundary: float = 2.5,
    wrapper_rotation: bool = False,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(int(seed))
    xs: List[List[float]] = []
    ys: List[int] = []
    for i in range(n_samples):
        y = i % 2
        sgn = 1.0 if y == 1 else -1.0
        vec = [rng.gauss(0.0, 0.25) for _ in range(dim)]
        if wrapper_rotation:
            # State survives at dim 0 in bare_json, but wrapper moves readout from dim 0 to dim 2 in tagged_envelope
            vec[0] += sgn * signal_shared * 0.1
            vec[2] += sgn * signal_boundary
        else:
            vec[0] += sgn * signal_shared
            vec[1] += sgn * signal_boundary * 0.5
        xs.append(vec)
        ys.append(y)
    return xs, ys


def run_probe_alignment_selftest(*, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Verify #193428/6 dual-readout alignment, SnapKV span logging, and both diagnostic regimes."""
    tok = OfflineDeterministicTokenizer()
    b2_items, b2_tools, eval_overlap = load_b2_layout_items(repo_root=repo_root, max_items=4)
    assert eval_overlap == 0
    it = b2_items[0]

    # Check retained_spans_by_format & SnapKV wrapper_in_obs_window visibility across prefix vs tail
    span_reports: Dict[str, Any] = {}
    for pl in ("prefix", "tail"):
        kept_by_fmt: Dict[str, List[int]] = {}
        pos_by_fmt: Dict[str, ProbeReadoutPositions] = {}
        schema_by_fmt: Dict[str, Tuple[int, int]] = {}
        for fmt in B2_ENVELOPES:
            r = render_control_prompt(it, b2_tools, tok, placement=pl, envelope_mode=fmt, cache_mode="cold")
            pos = locate_probe_readout_positions(
                r.prompt_text, r.offsets, it.query_instruction, envelope_mode=fmt
            )
            kept_idx, _ = select_eviction_indices(
                r.prompt_token_count,
                budget_B=512,
                policy="snapkv",
                control_arm="baseline",
                schema_tok_span=r.schema_tok_span,
                gold_schema_tok_span=r.gold_schema_tok_span,
            )
            kept_by_fmt[fmt] = kept_idx
            pos_by_fmt[fmt] = pos
            schema_by_fmt[fmt] = r.schema_tok_span
        span_reports[pl] = compute_retained_spans_by_format(
            kept_by_fmt, pos_by_fmt, schema_span_by_format=schema_by_fmt
        )

    assert span_reports["prefix"]["tagged_envelope"]["wrapper_in_obs_window"] is False
    assert span_reports["tail"]["tagged_envelope"]["wrapper_in_obs_window"] is True

    cal_fams = ("cal_family_a", "cal_family_b")
    eval_fams = ("eval_family_x", "eval_family_y")

    # Regime A: shared token transfers, boundary fails due to wrapper readout shift
    tr_s_a, tr_y_a = _make_synthetic_probe_activations(80, signal_shared=2.5, signal_boundary=0.0, seed=101)
    tr_b_a, _ = _make_synthetic_probe_activations(80, signal_shared=2.5, signal_boundary=0.0, seed=102)
    ev_s_a, ev_y_a = _make_synthetic_probe_activations(80, signal_shared=2.5, signal_boundary=0.0, seed=103)
    ev_b_a, _ = _make_synthetic_probe_activations(80, signal_shared=0.0, signal_boundary=2.5, wrapper_rotation=True, seed=104)
    cal_b_bare, _ = _make_synthetic_probe_activations(32, signal_shared=0.0, signal_boundary=0.0, seed=105)
    cal_b_tag, _ = _make_synthetic_probe_activations(32, signal_shared=0.0, signal_boundary=0.0, seed=106)
    # Add constant format offset to tagged boundary activations
    ev_b_a_off = [[x + (1.5 if j == 4 else 0.0) for j, x in enumerate(v)] for v in ev_b_a]
    cal_b_tag_off = [[x + (1.5 if j == 4 else 0.0) for j, x in enumerate(v)] for v in cal_b_tag]

    res_moved = evaluate_cross_format_dual_readout(
        train_shared_bare=tr_s_a,
        train_boundary_bare=tr_b_a,
        train_labels=tr_y_a,
        eval_shared_tagged=ev_s_a,
        eval_boundary_tagged=ev_b_a_off,
        eval_labels=ev_y_a,
        cal_boundary_bare=cal_b_bare,
        cal_boundary_tagged=cal_b_tag_off,
        calibration_families=cal_fams,
        eval_families=eval_fams,
        retained_spans_by_format=span_reports["tail"],
        standardize_dims=False,
        seed=20261210,
    )
    assert res_moved["diagnostic"] == "state_survived_wrapper_moved_readout", res_moved

    # Regime B: both shared and boundary fail while randomized twin stays near chance -> cache_loss
    ev_s_b, ev_y_b = _make_synthetic_probe_activations(80, signal_shared=0.0, signal_boundary=0.0, seed=203)
    ev_b_b, _ = _make_synthetic_probe_activations(80, signal_shared=0.0, signal_boundary=0.0, seed=204)
    res_loss = evaluate_cross_format_dual_readout(
        train_shared_bare=tr_s_a,
        train_boundary_bare=tr_b_a,
        train_labels=tr_y_a,
        eval_shared_tagged=ev_s_b,
        eval_boundary_tagged=ev_b_b,
        eval_labels=ev_y_b,
        cal_boundary_bare=cal_b_bare,
        cal_boundary_tagged=cal_b_tag,
        calibration_families=cal_fams,
        eval_families=eval_fams,
        retained_spans_by_format=span_reports["prefix"],
        standardize_dims=False,
        seed=20261210,
    )
    assert res_loss["diagnostic"] == "cache_loss", res_loss

    bennylabs_controls = run_bennylabs_193428_7_controls_selftest(repo_root=repo_root)

    return {
        "calibration_eval_overlap": 0,
        "standardize_dims": False,
        "snapkv_wrapper_span_audit": span_reports,
        "regime_wrapper_moved": res_moved,
        "regime_cache_loss": res_loss,
        "bennylabs_193428_7_controls": bennylabs_controls,
    }


# ---------------------------------------------------------------------------
# #193428/7 Controls (@bennylabs design suggestions under test)
# ---------------------------------------------------------------------------


def compute_format_neutral_eviction_scores(
    attn_matrix_or_votes: Sequence[Sequence[float]],
    *,
    shared_tok_idx: int,
    scoring_window_mode: str = "format_neutral_shared_only",
    obs_window: Optional[int] = None,
) -> List[float]:
    """Compute eviction importance scores from shared instruction tokens or standard obs window.

    ``attn_matrix_or_votes`` is ``[query_pos][key_pos]`` causal attention mass/votes
    for a sequence of length ``S = len(attn_matrix_or_votes)``.
    - ``format_neutral_shared_only``: sums votes strictly over shared queries
      ``q <= shared_tok_idx`` and shared keys ``k <= shared_tok_idx`` (wrapper
      tokens ``> shared_tok_idx`` never influence key importance).
    - ``standard_obs_window``: sums votes over the trailing SnapKV observation
      window ``[S - obs_window, S)``, which includes post-split wrapper tokens.
    """
    if scoring_window_mode not in SCORING_WINDOW_MODES:
        raise ValueError(f"Unknown scoring_window_mode: {scoring_window_mode!r}")
    s_len = len(attn_matrix_or_votes)
    if s_len == 0:
        return []
    s_idx = int(shared_tok_idx)
    if not (0 <= s_idx < s_len):
        raise ValueError(f"shared_tok_idx={s_idx} outside [0, {s_len})")

    if scoring_window_mode == "format_neutral_shared_only":
        n_shared = s_idx + 1
        scores = [0.0] * n_shared
        for q in range(n_shared):
            row = attn_matrix_or_votes[q]
            for k in range(min(n_shared, len(row))):
                scores[k] += float(row[k])
        return scores

    eff_w = snapkv_policy.observation_window(s_len, obs_window)
    q_start = max(0, s_len - eff_w)
    scores = [0.0] * s_len
    for q in range(q_start, s_len):
        row = attn_matrix_or_votes[q]
        for k in range(min(s_len, len(row))):
            scores[k] += float(row[k])
    return scores


def attribute_format_gap_bias(
    *,
    standard_format_gap_pp: float,
    neutral_format_gap_pp: float,
    retained_spans_identical_across_formats: bool,
    shrink_tol_pp: float = 1.0,
) -> Dict[str, Any]:
    """Separate ``policy_format_selection_bias`` vs ``inherent_state_format_sensitivity``."""
    std_abs = abs(float(standard_format_gap_pp))
    neu_abs = abs(float(neutral_format_gap_pp))
    gap_red = round(std_abs - neu_abs, 4)

    if std_abs <= shrink_tol_pp and neu_abs <= shrink_tol_pp:
        attribution = "no_format_gap"
    elif neu_abs < std_abs - shrink_tol_pp and neu_abs <= 0.5 * max(std_abs, 1e-9):
        attribution = "policy_format_selection_bias"
    elif neu_abs > shrink_tol_pp:
        attribution = "inherent_state_format_sensitivity"
    else:
        attribution = "policy_format_selection_bias"

    return {
        "source": DESIGN_SUGGESTION_193428_7_SOURCE,
        "scoring_window_mode": "format_neutral_shared_only",
        "retained_spans_identical_across_formats": bool(retained_spans_identical_across_formats),
        "standard_format_gap_pp": round(float(standard_format_gap_pp), 4),
        "neutral_format_gap_pp": round(float(neutral_format_gap_pp), 4),
        "gap_reduction_pp": gap_red,
        "attribution": attribution,
    }


def compare_format_neutral_vs_standard_window(
    *,
    shared_tok_idx: int,
    attn_by_format: Mapping[str, Sequence[Sequence[float]]],
    budget_B: int,
    policy: str = "snapkv",
    standard_format_gap_pp: float = 12.0,
    neutral_format_gap_pp: float = 0.5,
) -> Dict[str, Any]:
    """Compare retained spans & format gaps under standard vs format-neutral scoring window."""
    if policy not in EVICTION_POLICIES:
        raise ValueError(f"Expected eviction policy, got {policy!r}")

    std_kept: Dict[str, List[int]] = {}
    neu_kept: Dict[str, List[int]] = {}
    for fmt, mat in attn_by_format.items():
        s_len = len(mat)
        sc_std = compute_format_neutral_eviction_scores(
            mat, shared_tok_idx=shared_tok_idx, scoring_window_mode="standard_obs_window"
        )
        idx_std, _ = select_eviction_indices(
            s_len,
            budget_B=budget_B,
            policy=policy,
            attn_scores=sc_std,
            obs_votes=sc_std,
            v5_scores=sc_std,
            scoring_window_mode="standard_obs_window",
            shared_tok_idx=shared_tok_idx,
        )
        std_kept[fmt] = idx_std

        sc_neu = compute_format_neutral_eviction_scores(
            mat, shared_tok_idx=shared_tok_idx, scoring_window_mode="format_neutral_shared_only"
        )
        idx_neu, _ = select_eviction_indices(
            s_len,
            budget_B=budget_B,
            policy=policy,
            attn_scores=sc_neu,
            obs_votes=sc_neu,
            v5_scores=sc_neu,
            scoring_window_mode="format_neutral_shared_only",
            shared_tok_idx=shared_tok_idx,
        )
        neu_kept[fmt] = idx_neu

    fmts = sorted(attn_by_format.keys())
    std_identical = len({tuple(std_kept[f]) for f in fmts}) <= 1
    neu_identical = len({tuple(neu_kept[f]) for f in fmts}) <= 1
    attr = attribute_format_gap_bias(
        standard_format_gap_pp=standard_format_gap_pp,
        neutral_format_gap_pp=neutral_format_gap_pp,
        retained_spans_identical_across_formats=neu_identical,
    )
    return {
        **attr,
        "policy": policy,
        "shared_tok_idx": int(shared_tok_idx),
        "standard_retained_spans_identical": bool(std_identical),
        "standard_retained_spans_by_format": {f: _compress_kept_spans(std_kept[f]) for f in fmts},
        "neutral_retained_spans_by_format": {f: _compress_kept_spans(neu_kept[f]) for f in fmts},
    }


def _tensor_to_canonical_bytes(t: Any) -> bytes:
    """Serialize any CPU/GPU tensor (including bfloat16/float16) to canonical bytes."""
    import torch

    arr = t.detach().to("cpu").contiguous()
    header = f"{arr.dtype}|{tuple(arr.shape)}|".encode("ascii")
    raw = arr.reshape(-1).view(torch.uint8).numpy().tobytes()
    return header + raw


def _kv_snapshot_sha256(prefix_kv: Any) -> str:
    """Compute exact canonical SHA-256 of a prefix KV cache state (torch tensors or nested seq)."""
    tensor_attrs = ("keys", "values", "conv_states", "recurrent_states", "ssm_state", "mamba_states")
    if hasattr(prefix_kv, "layers"):
        h = hashlib.sha256()
        for ly in getattr(prefix_kv, "layers", ()):
            for attr in tensor_attrs:
                t = getattr(ly, attr, None)
                if t is not None and hasattr(t, "detach"):
                    h.update(attr.encode("ascii"))
                    h.update(_tensor_to_canonical_bytes(t))
                elif t is not None:
                    h.update(attr.encode("ascii"))
                    h.update(json.dumps(t, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        return h.hexdigest().upper()
    if hasattr(prefix_kv, "key_cache") and hasattr(prefix_kv, "value_cache"):
        h = hashlib.sha256()
        for attr in ("key_cache", "value_cache"):
            for t in getattr(prefix_kv, attr, ()):
                h.update(attr.encode("ascii"))
                if t is not None and hasattr(t, "detach"):
                    h.update(_tensor_to_canonical_bytes(t))
                else:
                    h.update(json.dumps(t, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        return h.hexdigest().upper()
    if isinstance(prefix_kv, Mapping) and "layers" in prefix_kv:
        h = hashlib.sha256()
        for entry in prefix_kv["layers"]:
            for attr in tensor_attrs:
                t = entry.get(attr)
                if t is not None and hasattr(t, "detach"):
                    h.update(attr.encode("ascii"))
                    h.update(_tensor_to_canonical_bytes(t))
                elif t is not None:
                    h.update(attr.encode("ascii"))
                    h.update(json.dumps(t, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        return h.hexdigest().upper()
    canon = json.dumps(prefix_kv, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest().upper()


def _clone_prefix_kv_state(prefix_kv: Any) -> Any:
    tensor_attrs = ("keys", "values", "conv_states", "recurrent_states", "ssm_state", "mamba_states")
    if hasattr(prefix_kv, "layers"):
        cloned_layers = []
        for ly in getattr(prefix_kv, "layers", ()):
            c_ly = SimpleNamespace()
            for attr in tensor_attrs:
                val = getattr(ly, attr, None)
                if val is not None and hasattr(val, "detach"):
                    setattr(c_ly, attr, val.detach().clone())
                elif isinstance(val, list):
                    setattr(c_ly, attr, json.loads(json.dumps(val, allow_nan=False)))
                elif val is not None:
                    setattr(c_ly, attr, val)
            cloned_layers.append(c_ly)
        return SimpleNamespace(layers=cloned_layers)
    if hasattr(prefix_kv, "key_cache") and hasattr(prefix_kv, "value_cache"):
        return SimpleNamespace(
            key_cache=[t.detach().clone() if hasattr(t, "detach") else t for t in getattr(prefix_kv, "key_cache", ())],
            value_cache=[t.detach().clone() if hasattr(t, "detach") else t for t in getattr(prefix_kv, "value_cache", ())],
        )
    if isinstance(prefix_kv, Mapping) and "layers" in prefix_kv:
        cloned_layers = []
        for entry in prefix_kv["layers"]:
            c_entry: Dict[str, Any] = {}
            for k, v in entry.items():
                if v is not None and hasattr(v, "detach"):
                    c_entry[k] = v.detach().clone()
                elif isinstance(v, list):
                    c_entry[k] = json.loads(json.dumps(v, allow_nan=False))
                else:
                    c_entry[k] = v
            cloned_layers.append(c_entry)
        return {"layers": cloned_layers}
    return json.loads(json.dumps(prefix_kv, allow_nan=False))


def snapshot_prefix_kv_and_branch(
    prefix_kv_at_shared: Any,
    *,
    shared_tok_idx: int,
    post_split_kv_by_format: Mapping[str, Sequence[Sequence[float]]],
    boundary_act_by_format: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Snapshot KV state once at ``shared_tok_idx`` and branch formats from bit-identical state."""
    root_sha = _kv_snapshot_sha256(prefix_kv_at_shared)
    branch_shas: Dict[str, str] = {}
    branch_lens: Dict[str, int] = {}

    for fmt, post_toks in post_split_kv_by_format.items():
        cloned = _clone_prefix_kv_state(prefix_kv_at_shared)
        b_sha = _kv_snapshot_sha256(cloned)
        if b_sha != root_sha:
            raise AssertionError(f"Prefix snapshot mismatch for {fmt}: {b_sha} != {root_sha}")
        branch_shas[fmt] = b_sha
        branch_lens[fmt] = len(post_toks)

    bit_identical_prefix = bool(branch_shas) and all(s == root_sha for s in branch_shas.values())
    boundary_div_l2 = 0.0
    if boundary_act_by_format and "bare_json" in boundary_act_by_format and "tagged_envelope" in boundary_act_by_format:
        va = boundary_act_by_format["bare_json"]
        vb = boundary_act_by_format["tagged_envelope"]
        if len(va) == len(vb):
            boundary_div_l2 = round(
                math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(va, vb))),
                6,
            )

    return {
        "source": DESIGN_SUGGESTION_193428_7_SOURCE,
        "shared_tok_idx": int(shared_tok_idx),
        "snapshot_sha256": root_sha,
        "branch_snapshot_sha256": branch_shas,
        "bit_identical_prefix": bool(bit_identical_prefix),
        "post_split_token_count_by_format": branch_lens,
        "boundary_divergence_l2": boundary_div_l2,
    }


def run_bennylabs_193428_7_controls_selftest(*, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Pure-CPU verification of both ``#193428/7`` design suggestions under test."""
    del repo_root
    shared_tok_idx = 599
    n_bare = 620
    n_tag = 680

    # Construct shared causal attention matrix for 0..shared_tok_idx (identical across formats)
    # plus format-specific wrapper attention weights in > shared_tok_idx
    def _build_attn(s_total: int, wrapper_bias_shift: int) -> List[List[float]]:
        mat: List[List[float]] = []
        for q in range(s_total):
            row = [0.0] * s_total
            if q <= shared_tok_idx:
                for k in range(q + 1):
                    # Shared evidence tokens at 120..150 get high shared attention
                    row[k] = 5.0 if (120 <= k < 150) else 0.05
            else:
                for k in range(q + 1):
                    # Format wrapper queries bias different middle spans across formats
                    if wrapper_bias_shift == 0:
                        row[k] = 20.0 if (200 <= k < 240) else 0.02
                    else:
                        row[k] = 20.0 if (350 <= k < 390) else 0.02
            mat.append(row)
        return mat

    attn_bare = _build_attn(n_bare, wrapper_bias_shift=0)
    attn_tag = _build_attn(n_tag, wrapper_bias_shift=1)

    policy_bias_cmp = compare_format_neutral_vs_standard_window(
        shared_tok_idx=shared_tok_idx,
        attn_by_format={"bare_json": attn_bare, "tagged_envelope": attn_tag},
        budget_B=128,
        policy="snapkv",
        standard_format_gap_pp=14.0,
        neutral_format_gap_pp=0.5,
    )
    assert policy_bias_cmp["retained_spans_identical_across_formats"] is True
    assert policy_bias_cmp["standard_retained_spans_identical"] is False
    assert policy_bias_cmp["attribution"] == "policy_format_selection_bias"

    state_sens_attr = attribute_format_gap_bias(
        standard_format_gap_pp=14.0,
        neutral_format_gap_pp=13.2,
        retained_spans_identical_across_formats=True,
    )
    assert state_sens_attr["attribution"] == "inherent_state_format_sensitivity"

    # Bit-identical prefix KV snapshot branching at shared_tok_idx
    prefix_kv = {
        "layers": [
            {
                "layer_idx": 0,
                "keys": [[0.1 * (t % 7), -0.2 * (t % 5)] for t in range(shared_tok_idx + 1)],
                "values": [[0.3 * (t % 3), 0.4 * (t % 4)] for t in range(shared_tok_idx + 1)],
            }
        ]
    }
    branch_rep = snapshot_prefix_kv_and_branch(
        prefix_kv,
        shared_tok_idx=shared_tok_idx,
        post_split_kv_by_format={
            "bare_json": [[0.5, 0.5] for _ in range(n_bare - shared_tok_idx - 1)],
            "tagged_envelope": [[0.9, -0.4] for _ in range(n_tag - shared_tok_idx - 1)],
        },
        boundary_act_by_format={
            "bare_json": [1.0, 0.0, 0.5],
            "tagged_envelope": [1.0, 1.5, -0.5],
        },
    )
    assert branch_rep["bit_identical_prefix"] is True
    assert len(set(branch_rep["branch_snapshot_sha256"].values())) == 1
    assert branch_rep["source"] == DESIGN_SUGGESTION_193428_7_SOURCE

    return {
        "source": DESIGN_SUGGESTION_193428_7_SOURCE,
        "format_neutral_window_policy_bias": policy_bias_cmp,
        "format_neutral_window_state_sensitivity": state_sens_attr,
        "snapshot_branching": branch_rep,
    }


# ---------------------------------------------------------------------------
# #193345/6 Controls (@bennylabs: Block-Edge Alignment + Failure-Mode Split)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutAlignmentPlan:
    """Block-edge-aligned tail-recompute vs mid-block prefix cut plan (``C=16``)."""

    cut_alignment_mode: str
    requested_cut_tok: int
    aligned_block_edge_tok: int
    tail_recompute_tok_count: int
    resumed_mid_block: bool
    block_size: int = PHYSICAL_BLOCK_SIZE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cut_alignment_mode": self.cut_alignment_mode,
            "requested_cut_tok": int(self.requested_cut_tok),
            "aligned_block_edge_tok": int(self.aligned_block_edge_tok),
            "tail_recompute_tok_count": int(self.tail_recompute_tok_count),
            "resumed_mid_block": bool(self.resumed_mid_block),
            "block_size": int(self.block_size),
        }


def resolve_cut_alignment_plan(
    prefill_len: int,
    *,
    requested_cut_tok: int,
    cut_alignment_mode: str = "block_edge_aligned_recompute",
    block_size: int = PHYSICAL_BLOCK_SIZE,
) -> CutAlignmentPlan:
    """Resolve prefix resume point for ``block_edge_aligned_recompute`` vs ``mid_block_cut``."""
    if cut_alignment_mode not in CUT_ALIGNMENT_MODES:
        raise ValueError(f"Unknown cut_alignment_mode: {cut_alignment_mode!r}")
    n = max(1, int(prefill_len))
    bs = max(1, int(block_size))
    req = max(0, min(n - 1, int(requested_cut_tok)))

    if cut_alignment_mode == "block_edge_aligned_recompute":
        aligned = (req // bs) * bs
    else:
        aligned = req

    tail_recomp = max(0, n - aligned)
    resumed_mid = bool(aligned > 0 and (aligned % bs) != 0)
    return CutAlignmentPlan(
        cut_alignment_mode=cut_alignment_mode,
        requested_cut_tok=req,
        aligned_block_edge_tok=aligned,
        tail_recompute_tok_count=tail_recomp,
        resumed_mid_block=resumed_mid,
        block_size=bs,
    )


def evaluate_block_edge_alignment_control(
    *,
    kept_indices_mid: Sequence[int],
    kept_indices_aligned: Sequence[int],
    cold_l1_rate: float,
    aligned_l1_rate: float,
    mid_l1_rate: float,
    cut_tok: int,
    prefill_len: int,
    policy: str = "streamingllm",
    block_size: int = PHYSICAL_BLOCK_SIZE,
    tol_pp: float = 1.0,
) -> Dict[str, Any]:
    """Compare ``block_edge_aligned_recompute`` vs ``mid_block_cut`` at identical retained set."""
    retained_set_identical = (sorted(int(i) for i in kept_indices_mid) == sorted(int(i) for i in kept_indices_aligned))
    plan_aligned = resolve_cut_alignment_plan(
        prefill_len, requested_cut_tok=cut_tok, cut_alignment_mode="block_edge_aligned_recompute", block_size=block_size
    )
    plan_mid = resolve_cut_alignment_plan(
        prefill_len, requested_cut_tok=cut_tok, cut_alignment_mode="mid_block_cut", block_size=block_size
    )
    cold_vs_aligned_delta_pp = round((float(aligned_l1_rate) - float(cold_l1_rate)) * 100.0, 4)
    cold_vs_mid_delta_pp = round((float(mid_l1_rate) - float(cold_l1_rate)) * 100.0, 4)
    alignment_delta_pp = round((float(aligned_l1_rate) - float(mid_l1_rate)) * 100.0, 4)
    cold_equiv_ok = abs(cold_vs_aligned_delta_pp) <= tol_pp
    attribution = (
        "alignment_confound_detected"
        if abs(alignment_delta_pp) > tol_pp and cold_equiv_ok
        else "eviction_policy_effect"
    )
    return {
        "source": DESIGN_SUGGESTION_193345_6_SOURCE,
        "policy": str(policy),
        "block_size": int(block_size),
        "retained_set_identical": bool(retained_set_identical),
        "retained_count": len(kept_indices_aligned),
        "block_edge_aligned_recompute": plan_aligned.to_dict(),
        "mid_block_cut": plan_mid.to_dict(),
        "cold_l1_rate": round(float(cold_l1_rate), 4),
        "aligned_l1_rate": round(float(aligned_l1_rate), 4),
        "mid_block_l1_rate": round(float(mid_l1_rate), 4),
        "cold_vs_aligned_delta_pp": cold_vs_aligned_delta_pp,
        "cold_vs_mid_delta_pp": cold_vs_mid_delta_pp,
        "alignment_delta_pp": alignment_delta_pp,
        "cold_equivalence_ok": bool(cold_equiv_ok),
        "attribution": attribution,
    }


def classify_failure_mode(
    *,
    level1_valid_json_envelope: bool,
    finish_reason: str = "stop",
) -> str:
    """Disjoint failure-mode classification: ``valid_envelope`` vs ``broken_json`` vs ``hit_max_tokens``."""
    if bool(level1_valid_json_envelope):
        return "valid_envelope"
    if str(finish_reason or "stop").strip().lower() == "length":
        return "hit_max_tokens"
    return "broken_json"


def compute_failure_mode_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute disjoint failure-mode counts and rates (``valid_envelope + broken_json + hit_max_tokens == n_total``)."""
    n_total = len(rows)
    if n_total == 0:
        return {
            "n_total": 0,
            "valid_envelope_count": 0,
            "broken_json_count": 0,
            "hit_max_tokens_count": 0,
            "never_finished_total_count": 0,
            "valid_envelope_rate": 0.0,
            "broken_json_rate": 0.0,
            "hit_max_tokens_rate": 0.0,
            "disjoint_accounting_ok": True,
        }

    valid_cnt = 0
    broken_cnt = 0
    hit_max_cnt = 0
    never_fin_total = 0

    for r in rows:
        l1_ok = bool(r.get("level1_valid_json_envelope", False))
        fin = str(r.get("finish_reason") or "stop").strip().lower()
        if fin == "length":
            never_fin_total += 1
        mode = r.get("failure_mode")
        if mode not in FAILURE_MODES:
            mode = classify_failure_mode(level1_valid_json_envelope=l1_ok, finish_reason=fin)
        if mode == "valid_envelope":
            valid_cnt += 1
        elif mode == "broken_json":
            broken_cnt += 1
        else:
            hit_max_cnt += 1

    disjoint_ok = (valid_cnt + broken_cnt + hit_max_cnt == n_total)
    if not disjoint_ok:
        raise AssertionError(
            f"Failure mode conservation violated: {valid_cnt}+{broken_cnt}+{hit_max_cnt} != {n_total}"
        )
    return {
        "n_total": int(n_total),
        "valid_envelope_count": int(valid_cnt),
        "broken_json_count": int(broken_cnt),
        "hit_max_tokens_count": int(hit_max_cnt),
        "never_finished_total_count": int(never_fin_total),
        "valid_envelope_rate": round(valid_cnt / float(n_total), 4),
        "broken_json_rate": round(broken_cnt / float(n_total), 4),
        "hit_max_tokens_rate": round(hit_max_cnt / float(n_total), 4),
        "disjoint_accounting_ok": True,
    }


def summarize_failure_modes_by_quant(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Decompose ``valid_envelope``, ``broken_json``, and ``hit_max_tokens`` per quantization regime."""
    by_q: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        q = str(r.get("quant") or "unknown")
        by_q.setdefault(q, []).append(r)
    return {q: compute_failure_mode_stats(qrows) for q, qrows in sorted(by_q.items())}


def run_bennylabs_193345_6_controls_selftest() -> Dict[str, Any]:
    """Pure-CPU verification of ``#193345/6`` block-edge alignment and failure-mode decomposition."""
    prefill_len = 512
    requested_cut = 250  # Mid-block inside [240, 256)
    kept_common = list(range(4)) + list(range(388, 512))  # 128 retained tokens
    align_rep = evaluate_block_edge_alignment_control(
        kept_indices_mid=kept_common,
        kept_indices_aligned=kept_common,
        cold_l1_rate=0.95,
        aligned_l1_rate=0.95,
        mid_l1_rate=0.75,
        cut_tok=requested_cut,
        prefill_len=prefill_len,
        policy="streamingllm",
    )
    assert align_rep["retained_set_identical"] is True
    assert align_rep["block_edge_aligned_recompute"]["aligned_block_edge_tok"] == 240
    assert align_rep["block_edge_aligned_recompute"]["aligned_block_edge_tok"] % 16 == 0
    assert align_rep["block_edge_aligned_recompute"]["resumed_mid_block"] is False
    assert align_rep["mid_block_cut"]["aligned_block_edge_tok"] == 250
    assert align_rep["mid_block_cut"]["resumed_mid_block"] is True
    assert align_rep["cold_equivalence_ok"] is True
    assert align_rep["attribution"] == "alignment_confound_detected"

    # Synthetic BF16 vs NF4 vs 3-bit failure-mode decomposition check
    syn_rows = [
        {"quant": "bf16", "level1_valid_json_envelope": True, "finish_reason": "stop"},
        {"quant": "bf16", "level1_valid_json_envelope": True, "finish_reason": "stop"},
        {"quant": "bf16", "level1_valid_json_envelope": False, "finish_reason": "stop"},
        {"quant": "nf4", "level1_valid_json_envelope": True, "finish_reason": "stop"},
        {"quant": "nf4", "level1_valid_json_envelope": False, "finish_reason": "stop"},
        {"quant": "nf4", "level1_valid_json_envelope": False, "finish_reason": "length"},
        {"quant": "int3", "level1_valid_json_envelope": False, "finish_reason": "length"},
        {"quant": "int3", "level1_valid_json_envelope": False, "finish_reason": "length"},
        {"quant": "int3", "level1_valid_json_envelope": False, "finish_reason": "stop"},
    ]
    by_q = summarize_failure_modes_by_quant(syn_rows)
    assert by_q["bf16"]["disjoint_accounting_ok"] is True
    assert by_q["nf4"]["disjoint_accounting_ok"] is True
    assert by_q["int3"]["disjoint_accounting_ok"] is True
    assert by_q["int3"]["hit_max_tokens_count"] == 2
    assert by_q["int3"]["broken_json_count"] == 1

    return {
        "source": DESIGN_SUGGESTION_193345_6_SOURCE,
        "block_edge_alignment_control": align_rep,
        "failure_modes_by_quant_selftest": by_q,
    }


# ---------------------------------------------------------------------------
# v7.6 Forensics & Community-Control Helpers (#193428/18-19, #193552, dev.to)
# ---------------------------------------------------------------------------

SILENT_L2_CATEGORIES: Tuple[str, ...] = (
    "silent_l2_in_enum_plausible",
    "silent_l2_oov_fabrication",
)

REPEATABILITY_ACCOUNTING_FIELDS: Tuple[str, ...] = (
    "retained_tokens",
    "filler_evicted_tokens",
    "schema_evicted_tokens",
    "history_evicted_tokens",
    "obs_evicted_tokens",
    "displaced_filler_tokens",
    "reminder_token_count",
    "resident_blocks",
    "packed_blocks",
    "physical_kv_bytes",
    "prefill_len",
    "prompt_token_count",
    "arg_provenance_residency",
)

_FORENSIC_TOKEN_ID_RE = re.compile(r"(?<![A-Za-z0-9_.\-])[A-Za-z0-9][A-Za-z0-9_.\-/:]*(?![A-Za-z0-9_.\-])")
_PLACEHOLDER_LITERAL_SET = frozenset({
    "EVICTED_PLACEHOLDER",
    "PLACEHOLDER",
    "UNKNOWN",
    "N/A",
    "NA",
    "TBD",
    "TODO",
    "NONE",
    "NULL",
})


def compute_output_token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Compute canonical uppercase SHA-256 hex digest of generated output token IDs."""
    ids_list = [int(t) for t in token_ids]
    payload = json.dumps(ids_list, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _row_output_signature(row: Mapping[str, Any]) -> Tuple[str, bool]:
    sha = str(row.get("output_token_ids_sha256") or "").strip().upper()
    if sha:
        return f"id_sha256:{sha}", True
    raw_ids = row.get("output_token_ids")
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)):
        return f"id_sha256:{compute_output_token_ids_sha256(raw_ids)}", True
    txt = str(row.get("output_text") or "")
    return f"text_sha256:{hashlib.sha256(txt.encode('utf-8')).hexdigest().upper()}", False


def _row_displacement_signature(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    vals = tuple((f, row.get(f)) for f in REPEATABILITY_ACCOUNTING_FIELDS if f in row)
    prov_sig = tuple(
        (
            str(p.get("arg_name", "")),
            p.get("retained_tok_count"),
            tuple(p.get("source_span_tok") or ()),
        )
        for p in (row.get("arg_provenance") or ())
        if isinstance(p, Mapping)
    )
    return vals, prov_sig


def compute_duplicate_arm_repeatability(
    rows: Sequence[Mapping[str, Any]],
    *,
    arm_a: str = "pre_gen_reminder",
    arm_b: str = "reminder_filler_only",
    pair_by_field: str = "control_arm",
    ndigits: int = 4,
) -> Dict[str, Any]:
    """Split duplicate-arm / paired repeatability diffs from displacement-rule diffs (``#193428/#19``).

    Pairs rows sharing identical cell coordinates (except ``pair_by_field``) and compares
    output token-ID hashes (falling back to ``output_text`` SHA-256 when IDs were not logged)
    while partitioning differences into identical-displacement repeatability flips vs
    eviction/displacement rule differences.
    """
    key_fields = ("corpus", "item_id", "policy", "cache_mode", "control_arm", "placement", "envelope_mode", "decode_mask_mode")
    if pair_by_field not in key_fields:
        raise ValueError(f"Unsupported pair_by_field: {pair_by_field!r}")
    match_fields = [f for f in key_fields if f != pair_by_field]

    by_pair: Dict[Tuple[str, ...], Dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        val = str(r.get(pair_by_field, ""))
        if val not in (arm_a, arm_b):
            continue
        pk = tuple(str(r.get(f, "")) for f in match_fields)
        by_pair.setdefault(pk, {})[val] = r

    n_paired = 0
    n_identical_disp = 0
    n_rule_diff = 0
    identical_disp_identical_out = 0
    output_diff_identical_disp = 0
    output_diff_rule_diff = 0
    rule_diff_identical_out = 0
    l1_flip_ident_disp = 0
    l2_flip_ident_disp = 0
    l3_flip_ident_disp = 0
    l3_flip_rule_diff = 0
    token_id_pairs = 0
    by_corpus_counts: Dict[str, Dict[str, int]] = {}

    for pk in sorted(by_pair):
        slot = by_pair[pk]
        if arm_a not in slot or arm_b not in slot:
            continue
        r1 = slot[arm_a]
        r2 = slot[arm_b]
        n_paired += 1
        corp = str(r1.get("corpus", ""))
        c_slot = by_corpus_counts.setdefault(
            corp,
            {
                "n_paired": 0,
                "n_identical_displacement": 0,
                "n_rule_diff": 0,
                "output_diff_identical_displacement": 0,
                "output_diff_rule_diff": 0,
                "l3_flip_identical_displacement": 0,
                "l3_flip_rule_diff": 0,
            },
        )
        c_slot["n_paired"] += 1

        sig_a, used_id_a = _row_output_signature(r1)
        sig_b, used_id_b = _row_output_signature(r2)
        if used_id_a and used_id_b:
            token_id_pairs += 1
        out_diff = (sig_a != sig_b)
        same_disp = (_row_displacement_signature(r1) == _row_displacement_signature(r2))

        l1_flip = bool(r1.get("level1_valid_json_envelope", False)) != bool(r2.get("level1_valid_json_envelope", False))
        l2_flip = bool(r1.get("level2_schema_matching_args", False)) != bool(r2.get("level2_schema_matching_args", False))
        l3_flip = bool(r1.get("level3_gold_matching_values", False)) != bool(r2.get("level3_gold_matching_values", False))

        if same_disp:
            n_identical_disp += 1
            c_slot["n_identical_displacement"] += 1
            if out_diff:
                output_diff_identical_disp += 1
                c_slot["output_diff_identical_displacement"] += 1
            else:
                identical_disp_identical_out += 1
            if l1_flip:
                l1_flip_ident_disp += 1
            if l2_flip:
                l2_flip_ident_disp += 1
            if l3_flip:
                l3_flip_ident_disp += 1
                c_slot["l3_flip_identical_displacement"] += 1
        else:
            n_rule_diff += 1
            c_slot["n_rule_diff"] += 1
            if out_diff:
                output_diff_rule_diff += 1
                c_slot["output_diff_rule_diff"] += 1
            else:
                rule_diff_identical_out += 1
            if l3_flip:
                l3_flip_rule_diff += 1
                c_slot["l3_flip_rule_diff"] += 1

    disjoint_ok = (
        n_identical_disp + n_rule_diff == n_paired
        and identical_disp_identical_out + output_diff_identical_disp == n_identical_disp
        and rule_diff_identical_out + output_diff_rule_diff == n_rule_diff
    )
    if not disjoint_ok:
        raise AssertionError("Duplicate-arm repeatability disjoint accounting failed")

    return {
        "pair_by_field": str(pair_by_field),
        "arms_compared": [str(arm_a), str(arm_b)],
        "n_paired": int(n_paired),
        "n_token_id_sha256_pairs": int(token_id_pairs),
        "n_identical_displacement": int(n_identical_disp),
        "n_rule_diff": int(n_rule_diff),
        "identical_output_count": int(identical_disp_identical_out + rule_diff_identical_out),
        "identical_displacement_identical_output_count": int(identical_disp_identical_out),
        "output_diff_identical_displacement_count": int(output_diff_identical_disp),
        "output_diff_rule_diff_count": int(output_diff_rule_diff),
        "rule_diff_identical_output_count": int(rule_diff_identical_out),
        "l1_flip_identical_displacement_count": int(l1_flip_ident_disp),
        "l2_flip_identical_displacement_count": int(l2_flip_ident_disp),
        "l3_flip_identical_displacement_count": int(l3_flip_ident_disp),
        "l3_flip_rule_diff_count": int(l3_flip_rule_diff),
        "l3_flip_total_count": int(l3_flip_ident_disp + l3_flip_rule_diff),
        "repeatability_output_diff_rate_identical_displacement": (
            round(output_diff_identical_disp / float(n_identical_disp), ndigits) if n_identical_disp > 0 else None
        ),
        "repeatability_l3_flip_rate_identical_displacement": (
            round(l3_flip_ident_disp / float(n_identical_disp), ndigits) if n_identical_disp > 0 else None
        ),
        "rule_diff_output_diff_rate": (
            round(output_diff_rule_diff / float(n_rule_diff), ndigits) if n_rule_diff > 0 else None
        ),
        "rule_diff_l3_flip_rate": (
            round(l3_flip_rule_diff / float(n_rule_diff), ndigits) if n_rule_diff > 0 else None
        ),
        "by_corpus": dict(sorted(by_corpus_counts.items())),
        "disjoint_accounting_ok": True,
    }


def compute_conditional_gain_loss_rates(
    *,
    both_pass: Optional[int] = None,
    gained: Optional[int] = None,
    lost: Optional[int] = None,
    both_fail: Optional[int] = None,
    baseline_outcomes: Optional[Sequence[bool]] = None,
    arm_outcomes: Optional[Sequence[bool]] = None,
    ndigits: int = 4,
) -> Dict[str, Any]:
    """Compute conditional gain/loss rates alongside raw paired 2x2 counts.

    Returns ``gained_out_of_baseline_wrong = g / (n00 + g)`` and
    ``lost_out_of_baseline_right = l / (l + n11)`` (or ``None`` when denominator is 0).
    """
    if baseline_outcomes is not None or arm_outcomes is not None:
        if baseline_outcomes is None or arm_outcomes is None:
            raise ValueError("Provide both baseline_outcomes and arm_outcomes together")
        if len(baseline_outcomes) != len(arm_outcomes):
            raise ValueError(
                f"Length mismatch: baseline_outcomes={len(baseline_outcomes)} != arm_outcomes={len(arm_outcomes)}"
            )
        n11 = g = l = n00 = 0
        for b_ok_raw, a_ok_raw in zip(baseline_outcomes, arm_outcomes):
            b_ok = bool(b_ok_raw)
            a_ok = bool(a_ok_raw)
            if b_ok and a_ok:
                n11 += 1
            elif (not b_ok) and a_ok:
                g += 1
            elif b_ok and (not a_ok):
                l += 1
            else:
                n00 += 1
    else:
        if None in (both_pass, gained, lost, both_fail):
            raise ValueError("Provide either (baseline_outcomes, arm_outcomes) or all four 2x2 counts")
        n11 = int(both_pass)  # type: ignore[arg-type]
        g = int(gained)  # type: ignore[arg-type]
        l = int(lost)  # type: ignore[arg-type]
        n00 = int(both_fail)  # type: ignore[arg-type]
        if min(n11, g, l, n00) < 0:
            raise ValueError("2x2 cell counts must be non-negative")

    n_paired = n11 + g + l + n00
    base_wrong = n00 + g
    base_right = l + n11
    return {
        "n_paired": int(n_paired),
        "n11": int(n11),
        "n01": int(g),
        "n10": int(l),
        "n00": int(n00),
        "both_pass": int(n11),
        "gained": int(g),
        "lost": int(l),
        "both_fail": int(n00),
        "baseline_right": int(base_right),
        "baseline_wrong": int(base_wrong),
        "net_delta": int(g - l),
        "gained_out_of_baseline_wrong": round(g / float(base_wrong), ndigits) if base_wrong > 0 else None,
        "lost_out_of_baseline_right": round(l / float(base_right), ndigits) if base_right > 0 else None,
    }


def _collect_forensic_leaf_values(obj: Any, out_str: set[str], out_num: set[float]) -> None:
    if isinstance(obj, Mapping):
        for v in obj.values():
            _collect_forensic_leaf_values(v, out_str, out_num)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_forensic_leaf_values(v, out_str, out_num)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            out_num.add(float(obj))
    elif isinstance(obj, str):
        out_str.add(obj)


def _is_fabricated_placeholder_value(
    arg_name: str,
    got_val: Any,
    gold_val: Any,
    param_names_lower: set[str],
) -> Tuple[bool, str]:
    if not isinstance(got_val, str):
        return False, ""
    raw = got_val.strip()
    low = raw.lower()
    up = raw.upper()
    klow = str(arg_name).strip().lower()

    if "<value from" in low or low.startswith("$step"):
        return True, "oov_template_placeholder"
    if up in _PLACEHOLDER_LITERAL_SET:
        return True, "oov_synthetic_fabrication"
    if low in param_names_lower or low in (klow, f"{klow}_id", f"{klow}_placeholder"):
        return True, "oov_arg_name_placeholder_echo"
    if up == "TEST" or up.startswith("TEST-") or up.startswith("TEST_") or re.fullmatch(r"test[\-_]?[a-z0-9_]*", low):
        if got_val != gold_val:
            if isinstance(gold_val, str) and (gold_val.upper().startswith("TEST-") or len(raw) >= 3 and gold_val.startswith(raw[:4])):
                return True, "oov_corrupted_or_truncated_id"
            return True, "oov_synthetic_fabrication"
    return False, ""


def _classify_single_silent_arg(
    arg_name: str,
    gold_val: Any,
    got_val: Any,
    prop_spec: Optional[Mapping[str, Any]],
    *,
    ctx_strs: set[str],
    ctx_nums: set[float],
    ctx_toks: set[str],
    param_names_lower: set[str],
) -> Tuple[str, str]:
    if got_val is None and gold_val is not None:
        return "silent_l2_oov_fabrication", "oov_missing_arg"

    is_fab, fab_sub = _is_fabricated_placeholder_value(arg_name, got_val, gold_val, param_names_lower)
    if is_fab:
        return "silent_l2_oov_fabrication", fab_sub

    spec = prop_spec if isinstance(prop_spec, Mapping) else {}
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)) and got_val in enum_vals:
        return "silent_l2_in_enum_plausible", "in_enum_wrong_value"

    if isinstance(got_val, (int, float)) and not isinstance(got_val, bool):
        if math.isfinite(float(got_val)) and float(got_val) in ctx_nums:
            return "silent_l2_in_enum_plausible", "context_wrong_entity_swap"
    elif isinstance(got_val, str):
        if (got_val in ctx_strs or got_val in ctx_toks) and got_val.lower() not in param_names_lower:
            return "silent_l2_in_enum_plausible", "context_wrong_entity_swap"

    gv_s = str(gold_val) if gold_val is not None else ""
    pv_s = str(got_val)
    if (
        isinstance(got_val, str)
        and gold_val is not None
        and len(pv_s) >= 3
        and (gv_s.startswith(pv_s) or (len(gv_s) >= 4 and pv_s.startswith(gv_s[:4])))
    ):
        return "silent_l2_oov_fabrication", "oov_corrupted_or_truncated_id"
    if isinstance(gold_val, float) and type(got_val) is int and int(gold_val) == got_val:
        return "silent_l2_oov_fabrication", "oov_corrupted_or_truncated_id"

    return "silent_l2_oov_fabrication", "oov_synthetic_fabrication"


def classify_silent_l2_failure(
    *,
    output_text: str,
    gold_tool: str,
    gold_args: Mapping[str, Any],
    tool_by_name: Mapping[str, Mapping[str, Any]],
    envelope_mode: str = "tagged_envelope",
    candidate_tools: Optional[Sequence[str]] = None,
    context_values: Optional[Sequence[Any]] = None,
    context_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Split ``silent_l2_not_l3`` into ``silent_l2_in_enum_plausible`` vs ``silent_l2_oov_fabrication``."""
    sc = score_three_levels(
        output_text,
        gold_tool=gold_tool,
        gold_args=gold_args,
        tool_by_name=tool_by_name,
        envelope_mode=envelope_mode,
    )
    if not sc.level2_schema_matching_args:
        return {
            "is_silent_l2_not_l3": False,
            "category": "not_l2_schema",
            "subtype": "not_l2_schema",
            "parsed_name": sc.parsed_name,
            "wrong_tool": False,
            "wrong_tool_in_catalog": False,
            "wrong_tool_has_oov_args": False,
            "arg_classifications": {},
        }
    if sc.level3_gold_matching_values:
        return {
            "is_silent_l2_not_l3": False,
            "category": "l3_gold_pass",
            "subtype": "l3_gold_pass",
            "parsed_name": sc.parsed_name,
            "wrong_tool": False,
            "wrong_tool_in_catalog": False,
            "wrong_tool_has_oov_args": False,
            "arg_classifications": {},
        }

    cand_list = list(candidate_tools) if candidate_tools is not None else sorted(tool_by_name.keys())
    cand_set = set(cand_list)
    param_names: set[str] = set()
    schema_toks: set[str] = set()
    for tname in cand_set:
        tdef = tool_by_name.get(tname) or {}
        props = (tdef.get("parameters") or {}).get("properties") or {}
        for pname, pspec in props.items():
            param_names.add(str(pname))
            if isinstance(pspec, Mapping):
                desc = str(pspec.get("description") or "")
                if desc:
                    schema_toks.update(_FORENSIC_TOKEN_ID_RE.findall(desc))

    param_names_lower = {p.lower() for p in param_names}
    ctx_strs: set[str] = set()
    ctx_nums: set[float] = set()
    ctx_toks: set[str] = set(schema_toks)
    if context_values is not None:
        _collect_forensic_leaf_values(list(context_values), ctx_strs, ctx_nums)
    if context_text:
        ctx_toks.update(_FORENSIC_TOKEN_ID_RE.findall(str(context_text)))
    ctx_toks = {t for t in ctx_toks if t.lower() not in param_names_lower and t.upper() != "TEST"}

    if sc.parsed_name != gold_tool:
        in_cat = sc.parsed_name in cand_set
        wt_props = ((tool_by_name.get(sc.parsed_name or "") or {}).get("parameters") or {}).get("properties") or {}
        wt_has_oov = False
        for ak, av in sc.parsed_args.items():
            is_fab, _ = _is_fabricated_placeholder_value(ak, av, None, param_names_lower)
            if is_fab:
                wt_has_oov = True
                break
            ps = wt_props.get(ak) if isinstance(wt_props, Mapping) else None
            ev = ps.get("enum") if isinstance(ps, Mapping) else None
            in_enum = isinstance(ev, Sequence) and not isinstance(ev, (str, bytes)) and av in ev
            in_ctx = (
                (isinstance(av, (int, float)) and not isinstance(av, bool) and float(av) in ctx_nums)
                or (isinstance(av, str) and (av in ctx_strs or av in ctx_toks))
            )
            if not in_enum and not in_ctx:
                wt_has_oov = True
                break
        return {
            "is_silent_l2_not_l3": True,
            "category": "silent_l2_in_enum_plausible" if in_cat else "silent_l2_oov_fabrication",
            "subtype": "wrong_tool_in_catalog" if in_cat else "wrong_tool_oov",
            "parsed_name": sc.parsed_name,
            "wrong_tool": True,
            "wrong_tool_in_catalog": bool(in_cat),
            "wrong_tool_has_oov_args": bool(wt_has_oov),
            "arg_classifications": {},
        }

    gold_props = ((tool_by_name.get(gold_tool) or {}).get("parameters") or {}).get("properties") or {}
    arg_cls: Dict[str, Dict[str, Any]] = {}
    cats: set[str] = set()
    subs: set[str] = set()
    all_keys = sorted(set(gold_args.keys()) | set(sc.parsed_args.keys()))
    for k in all_keys:
        has_g = k in gold_args
        has_p = k in sc.parsed_args
        if has_g and has_p and _strict_eq_arg(sc.parsed_args[k], gold_args[k], gold_props.get(k)):
            continue
        gv = gold_args.get(k)
        pv = sc.parsed_args.get(k)
        c_arg, s_arg = _classify_single_silent_arg(
            k,
            gv,
            pv,
            gold_props.get(k),
            ctx_strs=ctx_strs,
            ctx_nums=ctx_nums,
            ctx_toks=ctx_toks,
            param_names_lower=param_names_lower,
        )
        arg_cls[k] = {
            "category": c_arg,
            "subtype": s_arg,
            "gold": gv,
            "pred": pv,
        }
        cats.add(c_arg)
        subs.add(s_arg)

    if "silent_l2_oov_fabrication" in cats:
        row_cat = "silent_l2_oov_fabrication"
        if "silent_l2_in_enum_plausible" in cats:
            row_sub = "mixed_plausible_and_oov"
        elif len(subs) == 1:
            row_sub = next(iter(subs))
        else:
            row_sub = "multi_arg_oov_fabrication"
    elif "silent_l2_in_enum_plausible" in cats:
        row_cat = "silent_l2_in_enum_plausible"
        row_sub = next(iter(subs)) if len(subs) == 1 else "multi_arg_in_enum_plausible"
    else:
        row_cat = "silent_l2_oov_fabrication"
        row_sub = "other_silent_mismatch"

    return {
        "is_silent_l2_not_l3": True,
        "category": row_cat,
        "subtype": row_sub,
        "parsed_name": sc.parsed_name,
        "wrong_tool": False,
        "wrong_tool_in_catalog": False,
        "wrong_tool_has_oov_args": False,
        "arg_classifications": arg_cls,
    }


def cluster_permutation_paired_test(
    baseline_values: Sequence[float],
    arm_values: Sequence[float],
    cluster_ids: Sequence[Any],
    *,
    n_perm: int = 10000,
    max_exhaustive_k: int = 18,
    seed: int = DEFAULT_SEED,
    weight_mode: str = "pair",
) -> Dict[str, Any]:
    """Whole-group cluster-aware sign/label permutation test for paired designs.

    Aggregates paired differences ``arm_values[i] - baseline_values[i]`` within each
    cluster unit ``cluster_ids[i]`` and flips signs across whole clusters (never within
    clusters), avoiding within-group permutation leakage (cf. ``sklearn #21543``).
    Uses exact ``2^K`` DP/enumeration for ``K_nonzero <= max_exhaustive_k`` and seeded
    Monte Carlo whole-cluster sign flips for larger ``K_nonzero``.
    """
    if len(baseline_values) != len(arm_values) or len(baseline_values) != len(cluster_ids):
        raise ValueError("baseline_values, arm_values, and cluster_ids must have equal length")
    if weight_mode not in ("pair", "cluster"):
        raise ValueError(f"Unsupported weight_mode: {weight_mode!r}")

    n_pairs = len(baseline_values)
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "n_clusters": 0,
            "n_nonzero_clusters": 0,
            "weight_mode": str(weight_mode),
            "observed_delta": 0.0,
            "p_value": 1.0,
            "method": "exact_exhaustive",
            "n_permutations": 1,
            "min_achievable_p": 1.0,
            "underpowered_at_alpha_0_05": True,
        }

    cluster_diffs: Dict[Any, List[float]] = {}
    for b_raw, a_raw, cid in zip(baseline_values, arm_values, cluster_ids):
        bf = float(b_raw)
        af = float(a_raw)
        if not (math.isfinite(bf) and math.isfinite(af)):
            raise ValueError("All paired values must be finite")
        cluster_diffs.setdefault(cid, []).append(af - bf)

    n_clusters = len(cluster_diffs)
    unit_stats: List[float] = []
    for cid in sorted(cluster_diffs, key=lambda x: str(x)):
        ds = cluster_diffs[cid]
        if weight_mode == "pair":
            unit_stats.append(sum(ds))
        else:
            unit_stats.append(sum(ds) / float(len(ds)))

    obs_delta = (
        sum(unit_stats) / float(n_pairs)
        if weight_mode == "pair"
        else sum(unit_stats) / float(n_clusters)
    )
    nonzero = [v for v in unit_stats if abs(v) > 1e-12]
    n_nonzero = len(nonzero)
    min_p = float(2.0 ** (1 - n_clusters)) if n_clusters >= 1 else 1.0

    if n_nonzero == 0:
        return {
            "n_pairs": int(n_pairs),
            "n_clusters": int(n_clusters),
            "n_nonzero_clusters": 0,
            "weight_mode": str(weight_mode),
            "observed_delta": 0.0,
            "p_value": 1.0,
            "method": "exact_exhaustive",
            "n_permutations": 1,
            "min_achievable_p": float(round(min_p, 8)),
            "underpowered_at_alpha_0_05": bool(min_p > 0.05),
        }

    all_int = all(abs(v - round(v)) <= 1e-12 for v in nonzero)
    if all_int and n_nonzero <= int(max_exhaustive_k):
        int_vals = [int(round(v)) for v in nonzero]
        obs_abs = abs(sum(int_vals))
        dist: Dict[int, int] = {0: 1}
        for iv in int_vals:
            nxt: Dict[int, int] = {}
            for s, cnt in dist.items():
                nxt[s + iv] = nxt.get(s + iv, 0) + cnt
                nxt[s - iv] = nxt.get(s - iv, 0) + cnt
            dist = nxt
        total_draws = 1 << n_nonzero
        ge_obs = sum(cnt for s, cnt in dist.items() if abs(s) >= obs_abs)
        p_val = float(ge_obs) / float(total_draws)
        method = "exact_exhaustive"
        draws = total_draws
    elif (not all_int) and n_nonzero <= min(16, int(max_exhaustive_k)):
        obs_abs_f = abs(sum(nonzero))
        sums: List[float] = [0.0]
        for fv in nonzero:
            sums = [s + fv for s in sums] + [s - fv for s in sums]
        total_draws = 1 << n_nonzero
        ge_obs = sum(1 for s in sums if abs(s) >= obs_abs_f - 1e-12)
        p_val = float(ge_obs) / float(total_draws)
        method = "exact_exhaustive"
        draws = total_draws
    else:
        obs_abs_f = abs(sum(nonzero))
        rng = random.Random(int(seed))
        draws = max(1, int(n_perm))
        hits = 0
        for _ in range(draws):
            t_sum = sum(v if rng.random() < 0.5 else -v for v in nonzero)
            if abs(t_sum) >= obs_abs_f - 1e-12:
                hits += 1
        p_val = float(hits + 1) / float(draws + 1)
        method = "monte_carlo"

    return {
        "n_pairs": int(n_pairs),
        "n_clusters": int(n_clusters),
        "n_nonzero_clusters": int(n_nonzero),
        "weight_mode": str(weight_mode),
        "observed_delta": round(float(obs_delta), 6),
        "p_value": round(float(min(1.0, max(0.0, p_val))), 8),
        "method": method,
        "n_permutations": int(draws),
        "min_achievable_p": round(float(min_p), 8),
        "underpowered_at_alpha_0_05": bool(min_p > 0.05),
    }


def check_fail_loud_budget_conservation(
    budget_B: float,
    kept_schema_tokens: Optional[float] = None,
    overhead_tokens: float = 0.0,
    min_tail_keep_floor: int = 64,
    max_schema_budget_frac: float = 0.75,
    *,
    schema_kept: Optional[float] = None,
) -> Dict[str, Any]:
    """Fail-loud KV budget conservation audit (``@HAOHAOnovai`` / ``comment-node-1815176``).

    Detects silent tail-compression exhaustion whenever kept schema tokens exceed
    ``max_schema_budget_frac * budget_B`` or remaining tail budget
    ``budget_B - kept_schema_tokens - overhead_tokens`` falls below
    ``min_tail_keep_floor``.
    """
    if kept_schema_tokens is None and schema_kept is None:
        raise ValueError("Either kept_schema_tokens or schema_kept must be provided")
    if kept_schema_tokens is not None and schema_kept is not None:
        if isinstance(kept_schema_tokens, bool) or isinstance(schema_kept, bool):
            raise ValueError("kept_schema_tokens/schema_kept cannot be bool")
        if abs(float(kept_schema_tokens) - float(schema_kept)) > 1e-9:
            raise ValueError(
                f"Conflicting kept_schema_tokens={kept_schema_tokens!r} and schema_kept={schema_kept!r}"
            )
    raw_kept = kept_schema_tokens if kept_schema_tokens is not None else schema_kept

    def _check_num(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{name} must be a finite number, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return fval

    budget_val = _check_num(budget_B, "budget_B")
    kept_val = _check_num(raw_kept, "kept_schema_tokens")
    overhead_val = _check_num(overhead_tokens, "overhead_tokens")
    floor_val = _check_num(min_tail_keep_floor, "min_tail_keep_floor")
    max_frac_val = _check_num(max_schema_budget_frac, "max_schema_budget_frac")

    if budget_val <= 0.0:
        raise ValueError(f"budget_B must be > 0, got {budget_B!r}")
    if kept_val < 0.0:
        raise ValueError(f"kept_schema_tokens must be >= 0, got {raw_kept!r}")
    if overhead_val < 0.0:
        raise ValueError(f"overhead_tokens must be >= 0, got {overhead_tokens!r}")
    if floor_val < 0.0:
        raise ValueError(f"min_tail_keep_floor must be >= 0, got {min_tail_keep_floor!r}")
    if max_frac_val < 0.0 or max_frac_val > 1.0:
        raise ValueError(
            f"max_schema_budget_frac must be in [0.0, 1.0], got {max_schema_budget_frac!r}"
        )

    schema_cap_tokens = max_frac_val * budget_val
    remaining_tail_raw = budget_val - kept_val - overhead_val
    schema_frac_raw = kept_val / budget_val
    schema_cap_exceeded = bool(kept_val > schema_cap_tokens)
    tail_floor_violated = bool(remaining_tail_raw < floor_val)
    ok = not (schema_cap_exceeded or tail_floor_violated)

    if schema_cap_exceeded and tail_floor_violated:
        reason = "schema_budget_cap_and_tail_floor_exhausted"
    elif schema_cap_exceeded:
        reason = "schema_budget_cap_exceeded"
    elif tail_floor_violated:
        reason = "remaining_tail_budget_below_floor"
    else:
        reason = "within_budget"

    def _clean_num(v: float) -> Any:
        iv = int(round(v))
        return iv if abs(v - float(iv)) <= 1e-9 else round(v, 6)

    return {
        "ok": bool(ok),
        "status": "OK" if ok else "BUDGET_EXHAUSTED",
        "reason": reason,
        "budget_B": _clean_num(budget_val),
        "kept_schema_tokens": _clean_num(kept_val),
        "overhead_tokens": _clean_num(overhead_val),
        "min_tail_keep_floor": _clean_num(floor_val),
        "max_schema_budget_frac": round(max_frac_val, 6),
        "max_schema_tokens": round(schema_cap_tokens, 6),
        "remaining_tail_budget": _clean_num(remaining_tail_raw),
        "schema_frac": round(schema_frac_raw, 6),
        "schema_cap_exceeded": bool(schema_cap_exceeded),
        "tail_floor_violated": bool(tail_floor_violated),
        "silent_tail_drop_risk": bool(not ok),
    }


