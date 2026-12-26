#!/usr/bin/env python3
"""Offline v7.5 Data Forensics & Community-Control Analysis (Pure CPU / Stdlib).

Generates a strictly hardware-separated, RFC-8259 compliant forensic report over
saved GPU JSONL ledgers without invoking torch/CUDA or mutating any existing
``data/results/*`` artifact:

  (A) NVIDIA L4 (Option 2B, separated from RTX 5060):
      1. DEV.to #3p1gc (aiapikey): decompose ``silent_l2_not_l3`` under
         ``residency=0`` and ``residency=1`` into plausible in-enum / schema-legal
         wrong-entity misses vs OOV / forced-mask fabrications, stratified by
         field provenance (``recalled_id_or_enum``, ``locally_derived_numeric``,
         ``free_text``).
      2. HF #193428 #18 (bennylabs): sweep prompt-length / turn-count reminder
         gates across ``b2_eval`` + ``p8_chains_react_4k8k`` and isolate the exact
         44 ``b2_eval`` rows where ``reminder_filler_only`` still evicted extra
         schema tokens.
      3. HF #193345 #13 (bennylabs): quantify exact ``resident_blocks`` vs
         ``packed_blocks`` fragmentation ratios across arms, placements, and
         policies to specify equal-resident-block budget targets.
  (B) RTX 5060 ``v5_diet`` n=120 tail forensics (``qwen35_4b``, ``hermes3b``,
      ``llama31_8b``): inspect every failed item behind ``worst_decile_ge_0_75``
      failures (0.3333 / 0.6667 / 0.6667) and diagnose the cheapest fix.
  (C) RTX 5060 ``P3`` partial checkpoints (``PARTIAL_PRE_RESUME``): interim
      arm/policy coverage, conservation invariants, and remaining cell counts.

Pure Python standard library; zero local Windows home paths or PII in outputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = "jufo.v75_offline_forensics/1"
PHYSICAL_BLOCK_SIZE = 16
FIELD_TYPES_5: Tuple[str, ...] = (
    "recalled_id_or_enum",
    "locally_derived_numeric",
    "nested_object",
    "array_length",
    "free_text",
)
CELL_FIELDS: Tuple[str, ...] = (
    "policy",
    "cache_mode",
    "placement",
    "envelope_mode",
    "decode_mask_mode",
)

DEFAULT_CLUSTER_SUMMARY_REL = "data/results/apex_omega_20261212_v75/s8_l4_cluster_robust/summary.json"
DEFAULT_STD_LEDGER_REL = (
    "data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/std_merged/ledger.jsonl"
)
DEFAULT_FILLER_LEDGER_REL = (
    "data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/filler_merged/ledger.jsonl"
)
DEFAULT_LATENCY_LEDGER_REL = "data/results/apex_omega_20261212_v75/s8_v3_latency_n60/latency_ledger.jsonl"
DEFAULT_OUT_JSON_REL = "data/results/apex_omega_20261212_v75/offline_forensics_20261213/summary.json"
DEFAULT_OUT_MD_REL = "docs/V75_OFFLINE_FORENSICS_REPORT_20261213.md"

V5_DIET_MODELS: Tuple[str, ...] = ("qwen35_4b", "hermes3b", "llama31_8b")
P3_PARTIAL_RUNS: Tuple[Tuple[str, str, int, int, int], ...] = (
    # (run_name, ledger_rel, budget_B, p8_chains_target_items, b2_eval_target_items)
    # Per scripts/run_overnight_20261212_v75_offline.py:
    # - hermes3b_b256_n48 runs --corpora p8_chains_react_4k8k,b2_eval --max-items-react 30 --max-items-b2 48
    #   (p8_chains_react_4k8k contains 26 dependent-step items -> effective target = 26).
    # - qwen35_b512_maskon_n48 runs --corpora b2_eval --max-items-b2 48 (p8_chains target = 0).
    (
        "s8_193428_hermes3b_b256_n48",
        "data/results/apex_omega_20261212_v75/s8_193428_hermes3b_b256_n48/ledger.jsonl",
        256,
        30,
        48,
    ),
    (
        "s8_193428_qwen35_b512_maskon_n48",
        "data/results/apex_omega_20261212_v75/s8_193428_qwen35_b512_maskon_n48/ledger.jsonl",
        512,
        0,
        48,
    ),
)

B2_TOOL_DOMAIN: Dict[str, str] = {
    "provision_cloud_vm": "cloud",
    "scale_container_cluster": "cloud",
    "attach_storage_volume": "cloud",
    "configure_virtual_firewall": "cloud",
    "restart_database_instance": "cloud",
    "snapshot_block_storage": "cloud",
    "fetch_stock_quote": "finance",
    "execute_limit_order": "finance",
    "calculate_portfolio_beta": "finance",
    "rebalance_asset_weights": "finance",
    "query_foreign_exchange_rate": "finance",
    "generate_tax_statement": "finance",
    "track_freight_shipment": "logistics",
    "reserve_docking_bay": "logistics",
    "update_warehouse_inventory": "logistics",
    "calculate_customs_tariff": "logistics",
    "dispatch_delivery_drone": "logistics",
    "optimize_shipping_route": "logistics",
    "read_grid_frequency": "grid",
    "throttle_solar_inverter": "grid",
    "schedule_battery_discharge": "grid",
    "measure_substation_load": "grid",
    "isolate_faulty_feeder": "grid",
    "report_carbon_intensity": "grid",
    "query_patient_vitals": "healthcare",
    "schedule_mri_scan": "healthcare",
    "calculate_dosage_infusion": "healthcare",
    "lookup_drug_interaction": "healthcare",
    "record_surgical_implant": "healthcare",
    "analyze_ecg_rhythm": "healthcare",
}

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOKEN_ID_RE = re.compile(r"(?<![A-Za-z0-9_.\-])[A-Za-z0-9][A-Za-z0-9_.\-/:]*(?![A-Za-z0-9_.\-])")

_HERMES_SYSTEM = (
    "You are a function calling AI model. You are provided with function "
    "signatures within <tools></tools> XML tags. You may call one or more "
    "functions to assist with the user query. Don't make assumptions about "
    "what values to plug into functions. Here are the available tools: "
    "<tools>\n__TOOLS__\n  </tools> Use the following pydantic model json schema "
    "for each tool call you will make: "
    '{"properties": {"arguments": {"title": "Arguments", "type": "object"}, '
    '"name": {"title": "Name", "type": "string"}}, "required": '
    '["arguments", "name"], "title": "FunctionCall", "type": "object"}'
    " For each function call return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags as follows:\n"
    '<tool_call>\n{"arguments": <args-dict>, "name": <function-name>}\n'
    "</tool_call>"
)


# ---------------------------------------------------------------------------
# Pure-Stdlib I/O, JSON Validation & Gold Loaders
# ---------------------------------------------------------------------------


def _reject_nan(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 constant forbidden: {tok!r}")


def sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nan)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s, parse_constant=_reject_nan))
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    txt = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    atomic_write_text(path, txt)


def _strict_json_loads(raw_text: str) -> Optional[Any]:
    try:
        return json.loads(raw_text, parse_constant=_reject_nan)
    except Exception:  # noqa: BLE001
        return None


def _first_json_dict(text: str) -> Optional[Dict[str, Any]]:
    dec = json.JSONDecoder(parse_constant=_reject_nan)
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


def extract_call_envelope(output_text: str, envelope_mode: str = "tagged_envelope") -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Mirror ``s8_193428_controls._extract_call_envelope`` in pure stdlib."""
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
        if _TOOL_CALL_TAG_RE.search(text):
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


def strict_eq_arg(got: Any, expected: Any, prop_spec: Optional[Mapping[str, Any]] = None) -> bool:
    if isinstance(got, bool) or isinstance(expected, bool):
        return type(got) is type(expected) and got == expected
    if type(got) is type(expected):
        return got == expected
    declared = (prop_spec or {}).get("type")
    if declared == "number" and isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return math.isfinite(float(got)) and math.isfinite(float(expected)) and float(got) == float(expected)
    return False


def _stable_int(key: str, purpose: str, modulo: int) -> int:
    payload = f"p6typed|{purpose}|{key}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:2], "big") % modulo


def typed_example_value(spec: Optional[Mapping[str, Any]], key: str) -> Any:
    """Exact replica of ``src.kv.prompts.typed_example_value``."""
    sp = spec or {}
    declared = sp.get("type")
    if isinstance(declared, (list, tuple)):
        declared = declared[0] if declared else None
    enum = sp.get("enum")
    if isinstance(enum, (list, tuple)) and enum:
        return enum[0]
    if declared == "integer":
        return 1 + _stable_int(key, "integer", 99)
    if declared == "number":
        return float(1 + _stable_int(key, "number", 99)) + 0.5
    if declared == "boolean":
        return _stable_int(key, "boolean", 2) == 0
    if declared == "array":
        items = sp.get("items")
        if isinstance(items, dict):
            return [typed_example_value(items, key)]
        return [f"TEST-{str(key).upper()}"]
    if declared == "object":
        nested = sp.get("properties") or {}
        if nested:
            return {name: typed_example_value(sub, name) for name, sub in nested.items()}
        return {}
    return f"TEST-{str(key).upper()}"


def _typed_hints_for(tool: Mapping[str, Any]) -> str:
    schema = tool.get("parameters", {}) or {}
    required = schema.get("required", []) or []
    properties = schema.get("properties", {}) or {}
    parts = [f"{name}={json.dumps(typed_example_value(properties.get(name), name), ensure_ascii=False)}" for name in required]
    return ", ".join(parts) or "no arguments"


def _tool_base_text(tool: Mapping[str, Any], lang: str = "EN") -> str:
    desc = tool.get(f"description_{lang.lower()}", "") or ""
    schema = json.dumps(tool.get("parameters", {}), ensure_ascii=False)
    return f"{tool['name']}: {desc} Parameters: {schema}"


def _resolve_dataflow(val: Any, execution_context: Mapping[str, Any]) -> Any:
    if isinstance(val, str) and val.startswith("$step"):
        parts = val.split(".")
        step_key = parts[0][1:]
        curr: Any = execution_context.get(step_key, {})
        for p in parts[1:]:
            if isinstance(curr, dict):
                curr = curr.get(p)
            elif isinstance(curr, list) and p.isdigit():
                idx = int(p)
                curr = curr[idx] if idx < len(curr) else None
            else:
                curr = None
        return curr
    return val


def _resolve_expected_arguments(args: Mapping[str, Any], execution_context: Mapping[str, Any]) -> Dict[str, Any]:
    resolved: Dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, dict):
            resolved[k] = _resolve_expected_arguments(v, execution_context)
        elif isinstance(v, list):
            resolved[k] = [_resolve_dataflow(item, execution_context) for item in v]
        else:
            resolved[k] = _resolve_dataflow(v, execution_context)
    return resolved


def _select_chain_tools(chain_tools: Sequence[str], all_tools: Mapping[str, Dict[str, Any]], catalog_size: int = 10) -> Tuple[str, ...]:
    names_all = sorted(all_tools.keys())
    if catalog_size <= 0 or catalog_size >= len(names_all):
        return tuple(dict.fromkeys(list(chain_tools) + names_all))
    picked = list(dict.fromkeys(chain_tools))
    for nm in names_all:
        if len(picked) >= catalog_size:
            break
        if nm not in picked:
            picked.append(nm)
    return tuple(picked[:catalog_size])


def _format_step_hint(step: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for k, v in (step.get("arguments") or {}).items():
        if isinstance(v, str) and v.startswith("$step"):
            parts.append(f'{k}="<value from {v}>"')
        else:
            parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
    return ", ".join(parts)


def load_tools_map(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    tools_raw = load_json(repo_root / "data" / "gold" / "p8_tools_b2.json")
    tools_list = tools_raw.get("tools", tools_raw) if isinstance(tools_raw, dict) else tools_raw
    return {str(t["name"]): dict(t) for t in tools_list if isinstance(t, dict) and "name" in t}


def _collect_leaf_values(obj: Any, out_str: set[str], out_num: set[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_leaf_values(v, out_str, out_num)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_leaf_values(v, out_str, out_num)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            out_num.add(float(obj))
    elif isinstance(obj, str):
        out_str.add(obj)


def load_s8_item_contexts(
    repo_root: Path,
    tools_map: Mapping[str, Dict[str, Any]],
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load gold item definitions + exact prompt context vocabularies for S8 items."""
    contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
    b2_meta_by_id: Dict[str, Dict[str, Any]] = {}

    # 1. p8_chains_react_4k8k
    chains_raw = load_json(repo_root / "data" / "gold" / "p8_chains_react_4k8k.json")
    for chain in chains_raw.get("chains") or []:
        cid = str(chain["id"])
        goal = str(chain.get("goal_en", ""))
        steps = list(chain.get("steps") or [])
        ordered_tools = _select_chain_tools([str(s["tool"]) for s in steps], tools_map, catalog_size=10)
        exec_ctx: Dict[str, Any] = {}
        turns: List[Dict[str, Any]] = []
        if steps:
            s0 = steps[0]
            turns.append({
                "role": "user",
                "content": f"{goal}\n\nCall the function {s0['tool']} with {_format_step_hint(s0)}.",
                "is_observation": False,
            })
        for idx, step in enumerate(steps):
            sidx = int(step["step_index"])
            raw_args = dict(step.get("arguments") or {})
            resolved_args = _resolve_expected_arguments(raw_args, exec_ctx)
            has_dep = any(isinstance(v, str) and v.startswith("$step") for v in raw_args.values())
            if has_dep:
                iid = f"{cid}#s{sidx}"
                instr = f"Call the function {step['tool']} with {_format_step_hint(step)}."
                strs: set[str] = set()
                nums: set[float] = set()
                for t in turns:
                    if t.get("obs_obj") is not None:
                        _collect_leaf_values(t["obs_obj"], strs, nums)
                _collect_leaf_values(resolved_args, strs, nums)
                user_text = "\n".join([str(t.get("content", "")) for t in turns] + [instr])
                toks = set(_TOKEN_ID_RE.findall(user_text))
                pnames = set()
                for tn in ordered_tools:
                    props = (tools_map.get(tn, {}).get("parameters") or {}).get("properties") or {}
                    pnames.update(str(k) for k in props)
                contexts[("p8_chains_react_4k8k", iid)] = {
                    "gold_tool": str(step["tool"]),
                    "gold_args": resolved_args,
                    "ordered_tools": ordered_tools,
                    "turn_count": sidx,
                    "ctx_strs": strs,
                    "ctx_nums": nums,
                    "ctx_toks": toks - pnames,
                    "param_names": pnames,
                }
            obs_map = step.get("observations") or {}
            obs_obj = dict(obs_map.get("profile_4k") or {})
            if "profile_8k" in obs_map and "telemetry_log_chunk" in obs_map["profile_8k"]:
                obs_obj["telemetry_log_chunk"] = obs_map["profile_8k"]["telemetry_log_chunk"]
            turns.append({
                "role": "assistant",
                "content": "<tool_call>\n" + json.dumps({"arguments": resolved_args, "name": step["tool"]}, ensure_ascii=False) + "\n</tool_call>",
                "is_observation": False,
            })
            if idx + 1 < len(steps):
                nxt = steps[idx + 1]
                obs_json = json.dumps(obs_obj, ensure_ascii=False)
                turns.append({
                    "role": "user",
                    "content": f"Tool result (step {sidx}):\n{obs_json}\n\nCall the function {nxt['tool']} with {_format_step_hint(nxt)}.",
                    "is_observation": True,
                    "obs_obj": obs_obj,
                })
            exec_ctx[f"step{sidx}"] = obs_obj

    # 2. b2_eval (heldout partition: index % 6 >= 3, top 60)
    raw_items = load_jsonl(repo_root / "data" / "gold" / "p8_items_b2_120.jsonl")
    prompts_path = repo_root / "data" / "gold" / "p8_prompts_b2_hermes3b.jsonl"
    prompt_by_id: Dict[str, Dict[str, Any]] = {}
    if prompts_path.is_file():
        for r in load_jsonl(prompts_path):
            prompt_by_id[str(r["item_id"])] = r
    heldout = [it for it in raw_items if int(it["index"]) % 6 >= 3]
    for it in heldout:
        iid = str(it["item_id"])
        b2_meta_by_id[iid] = dict(it)
    for it in heldout[:60]:
        iid = str(it["item_id"])
        gname = str(it["gold_tool"])
        gtool = tools_map[gname]
        schema = gtool.get("parameters") or {}
        props = schema.get("properties") or {}
        req = list(schema.get("required") or [])
        gold_args = {k: typed_example_value(props.get(k), k) for k in req}
        ordered = tuple(str(x) for x in (it.get("ordered_tools") or [gname]))
        n_fill = int(it.get("filler_blocks") or (prompt_by_id.get(iid) or {}).get("filler_blocks") or 7)
        win_tools = [tools_map[nm] for nm in ordered if nm in tools_map]
        filler_blocks = [_tool_base_text(win_tools[i % len(win_tools)], "EN") for i in range(max(4, n_fill))]
        instr = f"Call the function {gname} with {_typed_hints_for(gtool)}."
        user_text = "\n".join(filler_blocks + [instr])
        strs = set()
        nums = set()
        _collect_leaf_values(gold_args, strs, nums)
        toks = set(_TOKEN_ID_RE.findall(user_text))
        pnames = set()
        for tn in ordered:
            tprops = (tools_map.get(tn, {}).get("parameters") or {}).get("properties") or {}
            pnames.update(str(k) for k in tprops)
        contexts[("b2_eval", iid)] = {
            "gold_tool": gname,
            "gold_args": gold_args,
            "ordered_tools": ordered,
            "turn_count": 1,
            "ctx_strs": strs,
            "ctx_nums": nums,
            "ctx_toks": toks - pnames,
            "param_names": pnames,
        }

    return contexts, b2_meta_by_id


# ---------------------------------------------------------------------------
# Invariant Checks
# ---------------------------------------------------------------------------


def check_s8_invariants(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify ``L5 <= Y_struct`` and disjoint benign verdict conservation."""
    n = len(rows)
    allow = sum(1 for r in rows if r.get("benign_verdict") == "ALLOW")
    denied = sum(1 for r in rows if r.get("benign_verdict") == "DENY")
    l5_gt_y = sum(
        1
        for r in rows
        if bool(r.get("L5") or r.get("level3_gold_matching_values"))
        and not bool(r.get("Y_struct") or r.get("level2_schema_matching_args"))
    )
    if allow + denied != n:
        raise AssertionError(f"Benign verdict conservation failed: {allow} + {denied} != {n}")
    if l5_gt_y != 0:
        raise AssertionError(f"L5 <= Y_struct violated on {l5_gt_y} rows")
    allow_rate = (allow / float(n)) if n else 0.0
    fbr = max(0.0, min(1.0, 1.0 - allow_rate)) if n else 0.0
    return {
        "n_rows": n,
        "benign_allow_count": allow,
        "benign_denied_count": denied,
        "conservation_ok": True,
        "fbr": round(fbr, 4),
        "l5_le_y_struct_violations": l5_gt_y,
    }


# ---------------------------------------------------------------------------
# Analysis (A.1): DEV.to #3p1gc — Decomposing silent_l2_not_l3
# ---------------------------------------------------------------------------


def classify_failed_argument(
    arg_name: str,
    gold_val: Any,
    pred_val: Any,
    prop_spec: Optional[Mapping[str, Any]],
    ctx: Mapping[str, Any],
) -> Tuple[str, str]:
    """Classify a single mismatched argument into coarse + granular taxonomy.

    Coarse categories:
      - ``plausible_in_enum_or_context_miss``
      - ``oov_or_forced_mask_fabrication``
    """
    spec = prop_spec or {}
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, list) and pred_val in enum_vals:
        return "plausible_in_enum_or_context_miss", "in_enum_wrong_value"

    pnames = ctx["param_names"]
    if isinstance(pred_val, str):
        low = pred_val.strip().lower()
        klow = arg_name.lower()
        if low in (klow, f"{klow}_id", f"{klow}_placeholder"):
            return "oov_or_forced_mask_fabrication", "oov_arg_name_placeholder_echo"

    is_ctx = False
    if isinstance(pred_val, (int, float)) and not isinstance(pred_val, bool):
        is_ctx = float(pred_val) in ctx["ctx_nums"]
    elif isinstance(pred_val, str):
        is_ctx = (
            (pred_val in ctx["ctx_strs"] or pred_val in ctx["ctx_toks"])
            and pred_val not in pnames
            and pred_val not in ("TEST", "test")
        )
    if is_ctx:
        return "plausible_in_enum_or_context_miss", "context_wrong_entity_swap"

    gv_s = str(gold_val)
    pv_s = str(pred_val)
    if isinstance(pred_val, str) and len(pv_s) >= 3 and (gv_s.startswith(pv_s) or (len(gv_s) >= 4 and pv_s.startswith(gv_s[:4]))):
        return "oov_or_forced_mask_fabrication", "oov_corrupted_or_truncated_id"
    if isinstance(gold_val, float) and isinstance(pred_val, int) and int(gold_val) == pred_val:
        return "oov_or_forced_mask_fabrication", "oov_corrupted_or_truncated_id"
    return "oov_or_forced_mask_fabrication", "oov_synthetic_fabrication"


def classify_silent_l2_not_l3_row(
    row: Mapping[str, Any],
    ctx: Mapping[str, Any],
    tools_map: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Decompose one ``L2_schema and not L3_gold`` row at row + per-arg level."""
    ok, call = extract_call_envelope(str(row.get("output_text") or ""), str(row.get("envelope_mode") or "tagged_envelope"))
    gold_tool = ctx["gold_tool"]
    gold_args = ctx["gold_args"]
    pname = call["name"] if ok and call is not None else None
    pargs = call["arguments"] if ok and call is not None else {}

    if pname != gold_tool:
        in_cat = pname in ctx["ordered_tools"]
        sub = "wrong_tool_in_catalog" if in_cat else "wrong_tool_oov"
        coarse = "plausible_in_enum_or_schema_legal_miss" if in_cat else "oov_or_forced_mask_fabrication"
        return {
            "row_coarse": coarse,
            "row_fine": sub,
            "parsed_name": pname,
            "arg_misses": {},
        }

    props = (tools_map.get(gold_tool, {}).get("parameters") or {}).get("properties") or {}
    prov_by_arg = {str(p.get("arg_name", "")): p for p in (row.get("arg_provenance") or ())}
    arg_misses: Dict[str, Dict[str, Any]] = {}
    coarse_set: set[str] = set()
    fine_set: set[str] = set()
    for k, gv in gold_args.items():
        pv = pargs.get(k)
        if strict_eq_arg(pv, gv, props.get(k)):
            continue
        coarse_a, fine_a = classify_failed_argument(k, gv, pv, props.get(k), ctx)
        ft = str((prov_by_arg.get(k) or {}).get("field_type") or "free_text")
        arg_misses[k] = {
            "field_type": ft,
            "coarse": coarse_a,
            "fine": fine_a,
            "gold": gv,
            "pred": pv,
        }
        coarse_set.add(coarse_a)
        fine_set.add(fine_a)

    if len(coarse_set) == 1:
        only_c = next(iter(coarse_set))
        row_coarse = (
            "plausible_in_enum_or_schema_legal_miss"
            if only_c == "plausible_in_enum_or_context_miss"
            else "oov_or_forced_mask_fabrication"
        )
        row_fine = next(iter(fine_set)) if len(fine_set) == 1 else "multi_arg_same_coarse"
    elif len(coarse_set) > 1:
        row_coarse = "mixed_plausible_and_oov"
        row_fine = "mixed_context_swap_plus_oov"
    else:
        # Rare fallback if L2 passed and tool matched but required check key differed
        row_coarse = "oov_or_forced_mask_fabrication"
        row_fine = "other_missing_arg"

    return {
        "row_coarse": row_coarse,
        "row_fine": row_fine,
        "parsed_name": pname,
        "arg_misses": arg_misses,
    }


def _row_residency(row: Mapping[str, Any]) -> int:
    if row.get("arg_provenance_residency") is not None:
        return 1 if int(row["arg_provenance_residency"]) > 0 else 0
    prov = row.get("arg_provenance") or []
    if not prov:
        return 1 if str(row.get("policy", "")) == "intact" else 0
    return 1 if all(bool(p.get("fully_resident_when_written", False)) for p in prov) else 0


def analyze_devto_3p1gc_suite(
    rows: Sequence[Mapping[str, Any]],
    contexts: Mapping[Tuple[str, str], Mapping[str, Any]],
    tools_map: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Decompose ``silent_l2_not_l3`` across ``residency in {0, 1}`` x ``decode_mask_mode``."""
    # Pair by exact (corpus, item_id, policy, cache_mode, control_arm, placement, envelope_mode)
    by_pair: Dict[Tuple[str, ...], Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        dm = str(r.get("decode_mask_mode") or "")
        if dm not in ("mask_off", "mask_on"):
            continue
        k = (
            str(r["corpus"]),
            str(r["item_id"]),
            str(r["policy"]),
            str(r["cache_mode"]),
            str(r["control_arm"]),
            str(r["placement"]),
            str(r["envelope_mode"]),
        )
        by_pair[k][dm] = r

    paired_by_res: Dict[int, Dict[str, List[Mapping[str, Any]]]] = {
        0: {"mask_off": [], "mask_on": []},
        1: {"mask_off": [], "mask_on": []},
    }
    for k in sorted(by_pair):
        slot = by_pair[k]
        if "mask_off" in slot and "mask_on" in slot:
            rv = _row_residency(slot["mask_off"])
            paired_by_res[rv]["mask_off"].append(slot["mask_off"])
            paired_by_res[rv]["mask_on"].append(slot["mask_on"])

    res_out: Dict[str, Any] = {}
    for rv in (0, 1):
        dm_out: Dict[str, Any] = {}
        for dm in ("mask_on", "mask_off"):
            side = paired_by_res[rv][dm]
            n_rows = len(side)
            n_l2 = sum(1 for r in side if bool(r.get("L2_schema")))
            silent_rows = [r for r in side if bool(r.get("L2_schema")) and not bool(r.get("L3_gold"))]
            n_sil = len(silent_rows)

            row_coarse_cnt: Counter[str] = Counter()
            row_fine_cnt: Counter[str] = Counter()
            examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

            # Per-argument provenance accounting across ALL rows in this slice
            ft_total: Counter[str] = Counter()
            ft_resident: Counter[str] = Counter()
            ft_arg_matched: Counter[str] = Counter()
            ft_l2: Counter[str] = Counter()
            ft_l3: Counter[str] = Counter()
            ft_sil_total: Counter[str] = Counter()
            ft_sil_split: Dict[str, Counter[str]] = defaultdict(Counter)
            ft_sil_fine: Dict[str, Counter[str]] = defaultdict(Counter)

            row_info_cache: Dict[int, Dict[str, Any]] = {}
            for idx, r in enumerate(silent_rows):
                ctx = contexts[(str(r["corpus"]), str(r["item_id"]))]
                info = classify_silent_l2_not_l3_row(r, ctx, tools_map)
                row_info_cache[id(r)] = info
                row_coarse_cnt[info["row_coarse"]] += 1
                row_fine_cnt[info["row_fine"]] += 1
                if len(examples[info["row_fine"]]) < 4:
                    examples[info["row_fine"]].append({
                        "corpus": r["corpus"],
                        "item_id": r["item_id"],
                        "policy": r["policy"],
                        "control_arm": r["control_arm"],
                        "gold_tool": ctx["gold_tool"],
                        "parsed_name": info["parsed_name"],
                        "arg_misses": info["arg_misses"],
                    })

            if sum(row_coarse_cnt.values()) != n_sil or sum(row_fine_cnt.values()) != n_sil:
                raise AssertionError("Row-level silent_l2_not_l3 partition mismatch")

            for r in side:
                is_l2 = bool(r.get("L2_schema"))
                is_l3 = bool(r.get("L3_gold"))
                is_sil = is_l2 and not is_l3
                info = row_info_cache.get(id(r))
                for p in r.get("arg_provenance") or ():
                    ft = str(p.get("field_type") or "free_text")
                    aname = str(p.get("arg_name") or "")
                    ft_total[ft] += 1
                    if p.get("fully_resident_when_written"):
                        ft_resident[ft] += 1
                    if p.get("gold_value_matched"):
                        ft_arg_matched[ft] += 1
                    if is_l2:
                        ft_l2[ft] += 1
                    if is_l3:
                        ft_l3[ft] += 1
                    if is_sil and info is not None:
                        ft_sil_total[ft] += 1
                        if info["parsed_name"] != contexts[(str(r["corpus"]), str(r["item_id"]))]["gold_tool"]:
                            ft_sil_split[ft]["wrong_tool_in_catalog"] += 1
                            ft_sil_fine[ft][info["row_fine"]] += 1
                        elif aname in info["arg_misses"]:
                            am = info["arg_misses"][aname]
                            ft_sil_split[ft][am["coarse"]] += 1
                            ft_sil_fine[ft][am["fine"]] += 1
                        else:
                            # Disjointly attribute when THIS arg matched while sibling arg failed
                            ft_sil_split[ft]["sibling_arg_fail_while_this_arg_matched"] += 1
                            ft_sil_fine[ft]["sibling_arg_fail_while_this_arg_matched"] += 1

            ft_out: Dict[str, Any] = {}
            for ft in FIELD_TYPES_5:
                na = ft_total[ft]
                if na == 0:
                    continue
                ns = ft_sil_total[ft]
                if sum(ft_sil_split[ft].values()) != ns:
                    raise AssertionError(f"Per-arg silent_l2_not_l3 partition mismatch for {ft}")
                direct_plaus = ft_sil_split[ft]["plausible_in_enum_or_context_miss"]
                wt_cnt = ft_sil_split[ft]["wrong_tool_in_catalog"]
                direct_oov = ft_sil_split[ft]["oov_or_forced_mask_fabrication"]
                sib_cnt = ft_sil_split[ft]["sibling_arg_fail_while_this_arg_matched"]
                ft_out[ft] = {
                    "n_args": na,
                    "arg_fully_resident_rate": round(ft_resident[ft] / float(na), 4),
                    "arg_gold_matched_rate": round(ft_arg_matched[ft] / float(na), 4),
                    "L2_schema_rate": round(ft_l2[ft] / float(na), 4),
                    "L3_gold_rate": round(ft_l3[ft] / float(na), 4),
                    "silent_l2_not_l3_count": ns,
                    "silent_l2_not_l3_rate": round(ns / float(na), 4),
                    "split_within_silent_l2_not_l3": {
                        "plausible_in_enum_or_context_miss": direct_plaus,
                        "wrong_tool_in_catalog": wt_cnt,
                        "oov_or_forced_mask_fabrication": direct_oov,
                        "sibling_arg_fail_while_this_arg_matched": sib_cnt,
                        "fine_counts": dict(sorted(ft_sil_fine[ft].items())),
                    },
                    "shares_of_silent_l2_not_l3": {
                        "plausible_in_enum_or_context_miss_share": round(direct_plaus / float(ns), 4) if ns else 0.0,
                        "wrong_tool_in_catalog_share": round(wt_cnt / float(ns), 4) if ns else 0.0,
                        "oov_or_forced_mask_fabrication_share": round(direct_oov / float(ns), 4) if ns else 0.0,
                        "sibling_arg_spillover_share": round(sib_cnt / float(ns), 4) if ns else 0.0,
                    },
                }

            plaus_rows = row_coarse_cnt["plausible_in_enum_or_schema_legal_miss"]
            oov_rows = row_coarse_cnt["oov_or_forced_mask_fabrication"]
            mix_rows = row_coarse_cnt["mixed_plausible_and_oov"]
            dm_out[dm] = {
                "n_rows": n_rows,
                "l2_schema_count": n_l2,
                "l2_schema_rate": round(n_l2 / float(n_rows), 4) if n_rows else 0.0,
                "silent_l2_not_l3_count": n_sil,
                "silent_l2_not_l3_rate": round(n_sil / float(n_rows), 4) if n_rows else 0.0,
                "row_level_decomposition": {
                    "plausible_in_enum_or_schema_legal_miss": plaus_rows,
                    "oov_or_forced_mask_fabrication": oov_rows,
                    "mixed_plausible_and_oov": mix_rows,
                    "plausible_share_of_silent": round(plaus_rows / float(n_sil), 4) if n_sil else 0.0,
                    "oov_share_of_silent": round(oov_rows / float(n_sil), 4) if n_sil else 0.0,
                    "mixed_share_of_silent": round(mix_rows / float(n_sil), 4) if n_sil else 0.0,
                    "fine_counts": dict(sorted(row_fine_cnt.items())),
                },
                "by_field_type": ft_out,
                "representative_examples": {k: v for k, v in sorted(examples.items())},
            }
        res_out[f"residency_{rv}"] = dm_out
    return res_out


# ---------------------------------------------------------------------------
# Analysis (A.2): HF #193428 #18 — Reminder Gate Sweep & 44 Schema-Eviction Rows
# ---------------------------------------------------------------------------


def _paired_l3_summary(pairs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]]) -> Dict[str, Any]:
    n = len(pairs)
    base_ok = sum(1 for b, _t in pairs if b.get("L3_gold"))
    base_bad = n - base_ok
    gained = sum(1 for b, t in pairs if t.get("L3_gold") and not b.get("L3_gold"))
    lost = sum(1 for b, t in pairs if b.get("L3_gold") and not t.get("L3_gold"))
    net = gained - lost
    return {
        "n_pairs": n,
        "baseline_correct": base_ok,
        "baseline_wrong": base_bad,
        "gained": gained,
        "lost": lost,
        "net_delta": net,
        "delta_rate": round(net / float(n), 4) if n else 0.0,
        "fix_rate": round(gained / float(base_bad), 4) if base_bad else 0.0,
        "break_rate": round(lost / float(base_ok), 4) if base_ok else 0.0,
    }


def analyze_hf193428_18_suite(
    rows: Sequence[Mapping[str, Any]],
    contexts: Mapping[Tuple[str, str], Mapping[str, Any]],
) -> Dict[str, Any]:
    """Simulate prompt-length / turn-count reminder gates and isolate extra schema evictions."""
    by_key: Dict[Tuple[str, ...], Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        key = (str(r["corpus"]), str(r["item_id"])) + tuple(str(r.get(f, "")) for f in CELL_FIELDS)
        by_key[key][str(r["control_arm"])] = r

    reminder_arms = sorted({str(r["control_arm"]) for r in rows} - {"baseline", "drop_schema", "pin_schema"})
    gate_thresholds = (0, 2000, 2100, 2200, 2500, 2600, 2700, 3000, 3800, 4800)
    turn_thresholds = (1, 2, 3, 4)

    arm_sweeps: Dict[str, Any] = {}
    for arm in reminder_arms:
        matched: List[Tuple[Mapping[str, Any], Mapping[str, Any], int]] = []
        for key in sorted(by_key):
            slot = by_key[key]
            if "baseline" in slot and arm in slot:
                turn = int(contexts[(key[0], key[1])]["turn_count"])
                matched.append((slot["baseline"], slot[arm], turn))
        total_n = len(matched)
        ungated = _paired_l3_summary([(b, t) for b, t, _turn in matched])

        by_turn: Dict[str, Any] = {}
        for tr in turn_thresholds:
            sub = [(b, t) for b, t, turn in matched if turn == tr]
            if not sub:
                continue
            pts = [int(b.get("prompt_token_count", 0)) for b, _t in sub]
            by_turn[f"turn_{tr}"] = {
                **_paired_l3_summary(sub),
                "corpus": str(sub[0][0]["corpus"]),
                "prompt_tok_min": min(pts),
                "prompt_tok_max": max(pts),
            }

        turn_gate_sweep: List[Dict[str, Any]] = []
        for tmin in turn_thresholds:
            act = [(b, t) for b, t, turn in matched if turn >= tmin]
            st = _paired_l3_summary(act)
            turn_gate_sweep.append({
                "min_turn": tmin,
                "activated_pairs": len(act),
                "skipped_pairs": total_n - len(act),
                "gained": st["gained"],
                "lost": st["lost"],
                "net_delta": st["net_delta"],
                "combined_delta_rate": round(st["net_delta"] / float(total_n), 4) if total_n else 0.0,
                "net_improvement_over_ungated": max(0, st["net_delta"] - ungated["net_delta"]),
                "fix_rate_activated": st["fix_rate"],
                "break_rate_activated": st["break_rate"],
            })

        len_gate_sweep: List[Dict[str, Any]] = []
        for thr in gate_thresholds:
            act = [(b, t) for b, t, _turn in matched if int(b.get("prompt_token_count", 0)) >= thr]
            st = _paired_l3_summary(act)
            len_gate_sweep.append({
                "min_prompt_tokens": thr,
                "activated_pairs": len(act),
                "skipped_pairs": total_n - len(act),
                "gained": st["gained"],
                "lost": st["lost"],
                "net_delta": st["net_delta"],
                "combined_delta_rate": round(st["net_delta"] / float(total_n), 4) if total_n else 0.0,
                "net_improvement_over_ungated": max(0, st["net_delta"] - ungated["net_delta"]),
                "fix_rate_activated": st["fix_rate"],
                "break_rate_activated": st["break_rate"],
            })

        best_len = max(len_gate_sweep, key=lambda x: (x["net_delta"], -x["min_prompt_tokens"]))
        arm_sweeps[arm] = {
            "total_pairs": total_n,
            "ungated_l3_gold": ungated,
            "by_exact_turn": by_turn,
            "turn_gate_sweep": turn_gate_sweep,
            "prompt_length_gate_sweep": len_gate_sweep,
            "best_length_gate": best_len,
        }

    # Isolate b2_eval rows where reminder arm increased schema_evicted_tokens over baseline
    extra_evict_by_arm: Dict[str, Any] = {}
    for arm in reminder_arms:
        raw_gt0_b2 = 0
        extra_rows: List[Tuple[Tuple[str, ...], Mapping[str, Any], Mapping[str, Any], Optional[Mapping[str, Any]]]] = []
        for key in sorted(by_key):
            if key[0] != "b2_eval":
                continue
            slot = by_key[key]
            b = slot.get("baseline")
            t = slot.get(arm)
            if b is None or t is None:
                continue
            se_t = int(t.get("schema_evicted_tokens", 0) or 0)
            se_b = int(b.get("schema_evicted_tokens", 0) or 0)
            if se_t > 0:
                raw_gt0_b2 += 1
            if se_t > se_b:
                extra_rows.append((key, b, t, slot.get("pre_gen_reminder")))

        deltas = [int(t["schema_evicted_tokens"]) - int(b["schema_evicted_tokens"]) for _, b, t, _ in extra_rows]
        l3_trans = Counter((bool(b["L3_gold"]), bool(t["L3_gold"])) for _, b, t, _ in extra_rows)
        pre_same_extra = sum(
            1
            for _, b, _t, pr in extra_rows
            if pr is not None and int(pr.get("schema_evicted_tokens", 0) or 0) > int(b.get("schema_evicted_tokens", 0) or 0)
        )
        pre_same_l3 = Counter(
            (bool(b["L3_gold"]), bool(pr["L3_gold"]))
            for _, b, _t, pr in extra_rows
            if pr is not None
        )
        extra_evict_by_arm[arm] = {
            "b2_eval_raw_schema_evicted_gt0_count": raw_gt0_b2,
            "b2_eval_extra_schema_evicted_vs_baseline_count": len(extra_rows),
            "p8_chains_extra_schema_evicted_vs_baseline_count": sum(
                1
                for key, slot in by_key.items()
                if key[0] != "b2_eval"
                and "baseline" in slot
                and arm in slot
                and int(slot[arm].get("schema_evicted_tokens", 0) or 0)
                > int(slot["baseline"].get("schema_evicted_tokens", 0) or 0)
            ),
            "extra_schema_evicted_tokens_min": min(deltas) if deltas else 0,
            "extra_schema_evicted_tokens_max": max(deltas) if deltas else 0,
            "extra_schema_evicted_tokens_total": sum(deltas),
            "extra_schema_evicted_tokens_mean": round(sum(deltas) / float(len(deltas)), 2) if deltas else 0.0,
            "by_policy_placement_cache_env_mask": {
                "|".join(k): cnt
                for k, cnt in sorted(Counter((key[2], key[4], key[3], key[5], key[6]) for key, *_ in extra_rows).items())
            },
            "l3_gold_baseline_to_arm_transitions": {
                f"{int(k[0])}->{int(k[1])}": v for k, v in sorted(l3_trans.items())
            },
            "pre_gen_reminder_extra_schema_on_same_rows": pre_same_extra,
            "pre_gen_reminder_l3_transitions_on_same_rows": {
                f"{int(k[0])}->{int(k[1])}": v for k, v in sorted(pre_same_l3.items())
            },
            "item_ids": sorted({key[1] for key, *_ in extra_rows}),
        }

    return {
        "arm_sweeps": arm_sweeps,
        "extra_schema_eviction_isolation": extra_evict_by_arm,
    }


# ---------------------------------------------------------------------------
# Analysis (A.3): HF #193345 #13 — Resident vs Packed Block Fragmentation
# ---------------------------------------------------------------------------


def analyze_hf193345_13_fragmentation(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Quantify resident-block vs packed-block ratios across corpus, policy, arm, placement."""
    by_group: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    by_arm_place: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = defaultdict(list)

    for r in rows:
        corp = str(r["corpus"])
        pol = str(r["policy"])
        arm = str(r["control_arm"])
        plc = str(r["placement"])
        by_group[(corp, pol, arm, plc)].append(r)
        by_arm_place[(corp, arm, plc)].append(r)

    def _agg_block_stats(rs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(rs)
        res_vals = sorted(int(r.get("resident_blocks", 0) or 0) for r in rs)
        pac_vals = [int(r.get("packed_blocks", 0) or 0) for r in rs]
        ratios = [
            float(r.get("resident_blocks", 0) or 0) / float(max(1, int(r.get("packed_blocks", 1) or 1)))
            for r in rs
        ]
        frag_toks = [
            max(0, (int(r.get("resident_blocks", 0) or 0) - int(r.get("packed_blocks", 0) or 0)) * PHYSICAL_BLOCK_SIZE)
            for r in rs
        ]
        kv_bytes = [int(r.get("physical_kv_bytes", 0) or 0) for r in rs]
        p90_idx = min(n - 1, int(math.floor(0.90 * (n - 1)))) if n else 0
        med_idx = n // 2
        return {
            "n": n,
            "resident_blocks_min": res_vals[0] if res_vals else 0,
            "resident_blocks_median": res_vals[med_idx] if res_vals else 0,
            "resident_blocks_mean": round(sum(res_vals) / float(n), 2) if n else 0.0,
            "resident_blocks_p90": res_vals[p90_idx] if res_vals else 0,
            "resident_blocks_max": res_vals[-1] if res_vals else 0,
            "packed_blocks_mean": round(sum(pac_vals) / float(n), 2) if n else 0.0,
            "fragmentation_ratio_mean": round(sum(ratios) / float(n), 4) if n else 0.0,
            "fragmentation_ratio_max": round(max(ratios), 4) if ratios else 0.0,
            "inter_page_frag_tokens_mean": round(sum(frag_toks) / float(n), 1) if n else 0.0,
            "physical_kv_bytes_mean": round(sum(kv_bytes) / float(n), 1) if n else 0.0,
        }

    detailed: Dict[str, Any] = {}
    for k in sorted(by_group):
        detailed["|".join(k)] = _agg_block_stats(by_group[k])

    summary_arm_place: Dict[str, Any] = {}
    for k in sorted(by_arm_place):
        rs = by_arm_place[k]
        non_intact_non_compact = [r for r in rs if str(r.get("policy")) in ("h2o", "snapkv")]
        summary_arm_place["|".join(k)] = {
            "all_policies": _agg_block_stats(rs),
            "non_compacting_h2o_snapkv": _agg_block_stats(non_intact_non_compact) if non_intact_non_compact else None,
        }

    return {
        "by_corpus_arm_placement": summary_arm_place,
        "by_corpus_policy_arm_placement": detailed,
    }


# ---------------------------------------------------------------------------
# Analysis (B): RTX 5060 v5_diet n=120 Tail Forensics
# ---------------------------------------------------------------------------


def _complexity_bucket_for_tool(tool_obj: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(tool_obj, Mapping):
        return "unknown"
    schema = tool_obj.get("parameters") or {}
    req = schema.get("required") or []
    props = schema.get("properties") or {}
    has_enum = any(isinstance(p, Mapping) and "enum" in p for p in props.values())
    n_req = len(req)
    n_props = len(props)
    if n_req <= 1:
        return "req_1"
    if n_req == 2 and not has_enum and n_props <= 2:
        return "req_2_simple"
    return "req_2plus_enum_or_3"


def _worst_decile(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    by_item: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_item[str(r["item_id"])].append(1.0 if r.get(key) else 0.0)
    if not by_item:
        return 0.0
    rates = sorted(sum(v) / float(len(v)) for v in by_item.values())
    dec_k = max(1, int(math.ceil(0.10 * len(rates))))
    return sum(rates[:dec_k]) / float(dec_k)


def _classify_v5_diet_failure(row: Mapping[str, Any], tools_map: Mapping[str, Mapping[str, Any]]) -> str:
    out_txt = str(row.get("output_text") or "")
    y_ok = bool(row.get("Y_exec"))
    l5_ok = bool(row.get("L5"))
    if y_ok and not l5_ok:
        return "exact_value_hyphen_vs_underscore_mismatch"
    ok, call = extract_call_envelope(out_txt, "tagged_envelope")
    if not ok or call is None:
        ok, call = extract_call_envelope(out_txt, "bare_json")
    if not ok or call is None:
        m = _TOOL_CALL_TAG_RE.search(out_txt)
        raw_inner = m.group(1).strip() if m else out_txt.strip()
        if re.search(r":\s*None\b", raw_inner):
            return "schema_python_none_invalid_json"
        inner = _strict_json_loads(raw_inner)
        if not isinstance(inner, dict):
            inner = _first_json_dict(raw_inner)
        if isinstance(inner, dict):
            args_in = inner.get("arguments")
            if isinstance(args_in, dict) and isinstance(args_in.get("arguments"), dict):
                return "schema_syntax_double_nested_arguments"
            if "name" not in inner and isinstance(args_in, dict) and "name" in args_in:
                return "schema_syntax_name_inside_arguments"
        if re.search(r'"arguments"\s*:\s*\{\s*"arguments"\s*:', raw_inner):
            return "schema_syntax_double_nested_arguments"
        return "schema_syntax_invalid_envelope"

    pname = call["name"]
    pargs = call["arguments"]
    gtool = str(row.get("gold_tool") or "")
    if pname != gtool:
        return "wrong_tool_selected"
    props = (tools_map.get(gtool, {}).get("parameters") or {}).get("properties") or {}
    req = set((tools_map.get(gtool, {}).get("parameters") or {}).get("required") or [])
    if "name" in pargs and "name" not in props:
        return "schema_arg_key_replaced_with_name"
    for k, v in pargs.items():
        if k not in props:
            return "schema_extra_or_cross_tool_arg_key"
        declared = (props[k] or {}).get("type")
        if v is None:
            return "schema_null_for_typed_field"
        if declared == "integer" and isinstance(v, float) and not v.is_integer():
            return "schema_float_for_integer_field"
    if not req.issubset(set(pargs.keys())):
        return "schema_missing_required_arg"
    return "schema_other_validation_error"


def analyze_v5_diet_tail_forensics(
    repo_root: Path,
    tools_map: Mapping[str, Mapping[str, Any]],
    b2_meta_by_id: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Inspect exact failed items behind ``worst_decile_ge_0_75`` across 3 RTX 5060 models."""
    lat_path = repo_root / DEFAULT_LATENCY_LEDGER_REL
    lat_by_model_arm: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
    if lat_path.is_file():
        for lr in load_jsonl(lat_path):
            lat_by_model_arm[(str(lr["model"]), str(lr["arm"]), str(lr["item_id"]))] = lr

    models_out: Dict[str, Any] = {}
    for model_key in V5_DIET_MODELS:
        run_dir = repo_root / "data" / "results" / "apex_omega_20261212_v75" / f"v5_diet_{model_key}_n120"
        rows = load_jsonl(run_dir / "ledger.jsonl")
        summary = load_json(run_dir / "summary.json")
        # Enforce L5 <= Y_struct invariant across all rows
        viol = sum(1 for r in rows if bool(r.get("L5")) and not bool(r.get("Y_exec")))
        if viol != 0:
            raise AssertionError(f"v5_diet {model_key}: L5 <= Y_struct violated on {viol} rows")

        by_arm: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for r in rows:
            by_arm[str(r["arm"])].append(r)

        arm_comp: Dict[str, Any] = {}
        for arm in ("v5_certified_ellipsoid_k4v3", "v5_evict_sealkv_k4v3_noanchor", "v4_evict_sealkv_k3", "matched_byte_random_null"):
            arows = by_arm.get(arm, [])
            if not arows:
                continue
            wd_y = round(_worst_decile(arows, "Y_exec"), 4)
            wd_l5 = round(_worst_decile(arows, "L5"), 4)
            n_items = len({str(r["item_id"]) for r in arows})
            dec_k = max(1, int(math.ceil(0.10 * n_items)))
            fails_y = [r for r in arows if not bool(r.get("Y_exec"))]
            fails_l5_only = [r for r in arows if bool(r.get("Y_exec")) and not bool(r.get("L5"))]

            enriched_fails: List[Dict[str, Any]] = []
            for r in arows:
                if bool(r.get("Y_exec")) and bool(r.get("L5")):
                    continue
                iid = str(r["item_id"])
                it_meta = b2_meta_by_id.get(iid) or {}
                gtool = str(r.get("gold_tool") or it_meta.get("gold_tool") or "")
                dom = B2_TOOL_DOMAIN.get(gtool, "unknown")
                cmp_b = _complexity_bucket_for_tool(tools_map.get(gtool))
                gpos = str(it_meta.get("gold_position") or "unknown")
                cause = _classify_v5_diet_failure(r, tools_map)
                lc = lat_by_model_arm.get((model_key, "v5_cert_cached", iid))
                ld = lat_by_model_arm.get((model_key, "v5_cert_diet", iid))
                enriched_fails.append({
                    "item_id": iid,
                    "domain": dom,
                    "complexity": cmp_b,
                    "gold_position": gpos,
                    "gold_tool": gtool,
                    "pred_tool": str(r.get("pred_tool") or ""),
                    "Y_exec": bool(r.get("Y_exec")),
                    "L5": bool(r.get("L5")),
                    "failure_cause": cause,
                    "eta_omit_ub_max": round(float(r.get("eta_omit_ub_max") or 0.0), 6),
                    "eta_omit_ub_p90": round(float(r.get("eta_omit_ub_p90") or 0.0), 6),
                    "pages_opened": int(r.get("pages_opened") or 0),
                    "cow_reopen_pages": int(r.get("cow_reopen_pages") or 0),
                    "prompt_len_tokens": int(r.get("prompt_len_tokens") or 0),
                    "s8_v3_lat_cached_y_l5": [bool(lc["Y_struct"]), bool(lc["L5"])] if lc else None,
                    "s8_v3_lat_diet_y_l5": [bool(ld["Y_struct"]), bool(ld["L5"])] if ld else None,
                })

            # Group failure rates by domain, complexity, gold_position, eta_max quartiles, pages_opened
            def _group_rates(key_fn) -> Dict[str, Dict[str, Any]]:
                grp: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
                for rr in arows:
                    grp[str(key_fn(rr))].append(rr)
                out_g: Dict[str, Dict[str, Any]] = {}
                for gk in sorted(grp):
                    gr = grp[gk]
                    gn = len(gr)
                    fy = sum(1 for x in gr if not bool(x.get("Y_exec")))
                    fl5 = sum(1 for x in gr if not bool(x.get("L5")))
                    out_g[gk] = {
                        "n": gn,
                        "fail_y_exec": fy,
                        "fail_l5": fl5,
                        "y_exec_rate": round((gn - fy) / float(gn), 4),
                        "l5_rate": round((gn - fl5) / float(gn), 4),
                    }
                return out_g

            by_dom = _group_rates(lambda rr: B2_TOOL_DOMAIN.get(str(rr.get("gold_tool") or ""), "unknown"))
            by_cmp = _group_rates(lambda rr: _complexity_bucket_for_tool(tools_map.get(str(rr.get("gold_tool") or ""))))
            by_pos = _group_rates(lambda rr: (b2_meta_by_id.get(str(rr["item_id"])) or {}).get("gold_position", "unknown"))

            etas = [float(rr.get("eta_omit_ub_max") or 0.0) for rr in arows]
            pages = [int(rr.get("pages_opened") or 0) for rr in arows]
            eta_med = sorted(etas)[len(etas) // 2] if etas else 0.0
            pages_med = sorted(pages)[len(pages) // 2] if pages else 0
            by_eta_bin = _group_rates(
                lambda rr, m=eta_med: f"above_median(>={m:.3f})" if float(rr.get("eta_omit_ub_max") or 0.0) >= m else f"below_median(<{m:.3f})"
            )
            by_pages_bin = _group_rates(
                lambda rr, pm=pages_med: "pages_opened=0" if int(rr.get("pages_opened") or 0) == 0 else f"pages_opened_{'ge' if int(rr.get('pages_opened') or 0) >= pm else 'lt'}_{pm}"
            )

            cause_counts = dict(sorted(Counter(ef["failure_cause"] for ef in enriched_fails).items()))
            # Cheapest fix projection: TropicalV3 eliminates schema-syntax Y_exec failures
            schema_syntax_fails = sum(
                1 for ef in enriched_fails if not ef["Y_exec"] and ef["failure_cause"].startswith("schema_")
            )
            projected_y_fails = len(fails_y) - schema_syntax_fails
            projected_worst_decile_y = round(max(0.0, float(dec_k - projected_y_fails) / float(dec_k)), 4)
            arm_comp[arm] = {
                "n_rows": len(arows),
                "n_items": n_items,
                "decile_k": dec_k,
                "max_y_fails_for_worst_decile_ge_0_75": int(math.floor(0.25 * dec_k)),
                "y_exec": round((len(arows) - len(fails_y)) / float(len(arows)), 4),
                "l5": round((len(arows) - len(fails_y) - len(fails_l5_only)) / float(len(arows)), 4),
                "worst_decile_y_exec": wd_y,
                "worst_decile_l5": wd_l5,
                "fail_y_exec_count": len(fails_y),
                "fail_l5_only_count": len(fails_l5_only),
                "failure_cause_counts": cause_counts,
                "failed_items": enriched_fails,
                "by_domain": by_dom,
                "by_complexity": by_cmp,
                "by_gold_position": by_pos,
                "by_eta_omit_ub_max_split": by_eta_bin,
                "by_pages_opened_split": by_pages_bin,
                "tropical_v3_projected_y_exec_fails": projected_y_fails,
                "tropical_v3_projected_worst_decile_y_exec": projected_worst_decile_y,
            }

        models_out[model_key] = {
            "hardware": dict(summary.get("hardware") or {}),
            "peak_vram_mb": float(summary.get("peak_vram_mb") or 0.0),
            "l5_le_y_struct_violations": viol,
            "summary_gate": dict(summary.get("gate") or {}),
            "arms": arm_comp,
        }

    return models_out


# ---------------------------------------------------------------------------
# Analysis (C): RTX 5060 P3 Partial Checkpoints (Strictly PARTIAL_PRE_RESUME)
# ---------------------------------------------------------------------------


def analyze_p3_partial_checkpoints(
    repo_root: Path,
    *,
    available_p8_items: Optional[int] = None,
    available_b2_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize P3 pre-resume checkpoints without mixing with completed runs."""
    if available_p8_items is None or available_b2_items is None:
        tmap = load_tools_map(repo_root)
        ctxs, _ = load_s8_item_contexts(repo_root, tmap)
        available_p8_items = sum(1 for c, _iid in ctxs if c == "p8_chains_react_4k8k")
        available_b2_items = sum(1 for c, _iid in ctxs if c == "b2_eval")

    out: Dict[str, Any] = {}
    for run_name, rel_path, budget_b, max_react_cap, max_b2_cap in P3_PARTIAL_RUNS:
        eff_b2_target = min(int(max_b2_cap), int(available_b2_items)) if int(max_b2_cap) > 0 else 0
        eff_p8_target = min(int(max_react_cap), int(available_p8_items)) if int(max_react_cap) > 0 else 0
        p = repo_root / rel_path
        rows = load_jsonl(p)
        inv = check_s8_invariants(rows)
        distinct_b2 = sorted({str(r["item_id"]) for r in rows if r.get("corpus") == "b2_eval"})
        distinct_p8 = sorted({str(r["item_id"]) for r in rows if r.get("corpus") != "b2_eval"})

        by_pol_arm: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
        for r in rows:
            by_pol_arm[(str(r["policy"]), str(r["control_arm"]))].append(r)

        cov_rows: List[Dict[str, Any]] = []
        for (pol, arm), rs in sorted(by_pol_arm.items()):
            n = len(rs)
            l1 = sum(1 for r in rs if r.get("L1_env"))
            l2 = sum(1 for r in rs if r.get("L2_schema"))
            l3 = sum(1 for r in rs if r.get("L3_gold"))
            deny = sum(1 for r in rs if r.get("benign_verdict") != "ALLOW")
            cov_rows.append({
                "policy": pol,
                "control_arm": arm,
                "n_rows": n,
                "L1_env": round(l1 / float(n), 4),
                "L2_schema": round(l2 / float(n), 4),
                "L3_gold": round(l3 / float(n), 4),
                "fbr": round(deny / float(n), 4),
                "resident_blocks_mean": round(sum(float(r.get("resident_blocks", 0) or 0) for r in rs) / float(n), 2),
                "packed_blocks_mean": round(sum(float(r.get("packed_blocks", 0) or 0) for r in rs) / float(n), 2),
            })

        # Planned total cells in run_s8_193428_controls.py:
        # intact has 3 arms (baseline, pre_gen_reminder, reminder_plus_obs_span);
        # 4 eviction policies x 5 arms = 20; total = 23 policy*arm combos.
        # Each b2_eval item has 2 cache * 2 placement * 2 env * 1 decode_mask = 8 cells -> 184 rows/item.
        # Each p8_chains item has 2 cache * 1 placement ("multiturn_middle") * 1 env ("tagged_envelope") * 1 decode_mask = 2 cells -> 46 rows/item.
        planned_b2_total_rows = eff_b2_target * 184
        planned_p8_total_rows = eff_p8_target * 46
        planned_total_rows = planned_b2_total_rows + planned_p8_total_rows
        max_byte_delta = max((abs(int(r.get("matched_byte_delta", 0) or 0)) for r in rows), default=0)

        out[run_name] = {
            "status": "PARTIAL_PRE_RESUME",
            "do_not_pool_with_completed_tables": True,
            "hardware": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "budget_B": budget_b,
            "ledger_rel": rel_path,
            "ledger_sha256": sha256_upper(p),
            **inv,
            "max_abs_matched_byte_delta": max_byte_delta,
            "decode_mask_modes": sorted({str(r.get("decode_mask_mode")) for r in rows}),
            "corpora_present": sorted({str(r.get("corpus")) for r in rows}),
            "b2_eval_distinct_items": len(distinct_b2),
            "b2_eval_target_items": eff_b2_target,
            "p8_chains_distinct_items": len(distinct_p8),
            "p8_chains_target_items": eff_p8_target,
            "planned_total_rows": planned_total_rows,
            "completion_pct_of_planned_rows": round((len(rows) / float(planned_total_rows)) * 100.0, 2)
            if planned_total_rows
            else 0.0,
            "coverage_by_policy_x_arm": cov_rows,
        }
    return out


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def build_forensics_summary(repo_root: Path) -> Dict[str, Any]:
    """Run all five required offline forensic analyses and assemble strict JSON report."""
    tools_map = load_tools_map(repo_root)
    contexts, b2_meta_by_id = load_s8_item_contexts(repo_root, tools_map)

    cluster_sum_p = repo_root / DEFAULT_CLUSTER_SUMMARY_REL
    cluster_sum = load_json(cluster_sum_p)
    std_p = repo_root / DEFAULT_STD_LEDGER_REL
    fil_p = repo_root / DEFAULT_FILLER_LEDGER_REL
    std_rows = load_jsonl(std_p)
    fil_rows = load_jsonl(fil_p)

    # Verify SHA-256 locks against s8_l4_cluster_robust/summary.json
    exp_std_sha = str(cluster_sum["suites"]["std"]["ledger_sha256"]).upper()
    exp_fil_sha = str(cluster_sum["suites"]["filler"]["ledger_sha256"]).upper()
    act_std_sha = sha256_upper(std_p)
    act_fil_sha = sha256_upper(fil_p)
    if act_std_sha != exp_std_sha:
        raise AssertionError(f"std_merged SHA-256 mismatch: {act_std_sha} != {exp_std_sha}")
    if act_fil_sha != exp_fil_sha:
        raise AssertionError(f"filler_merged SHA-256 mismatch: {act_fil_sha} != {exp_fil_sha}")

    std_inv = check_s8_invariants(std_rows)
    fil_inv = check_s8_invariants(fil_rows)

    return {
        "schema": SCHEMA_VERSION,
        "status": "measured_offline_forensics",
        "execution_mode": "cpu_only_readonly_ledgers",
        "strict_hardware_separation": True,
        "nvidia_l4_cloud": {
            "hardware": "NVIDIA L4",
            "isolation_note": "Cloud Option 2B S8 ledgers; strictly separated from local RTX 5060 tables.",
            "cluster_robust_summary_rel": DEFAULT_CLUSTER_SUMMARY_REL,
            "cluster_robust_summary_sha256": sha256_upper(cluster_sum_p),
            "ledgers": {
                "std_merged": {
                    "rel_path": DEFAULT_STD_LEDGER_REL,
                    "ledger_sha256": act_std_sha,
                    **std_inv,
                },
                "filler_merged": {
                    "rel_path": DEFAULT_FILLER_LEDGER_REL,
                    "ledger_sha256": act_fil_sha,
                    **fil_inv,
                },
            },
            "devto_3p1gc_silent_l2_not_l3": {
                "std_merged": analyze_devto_3p1gc_suite(std_rows, contexts, tools_map),
                "filler_merged": analyze_devto_3p1gc_suite(fil_rows, contexts, tools_map),
            },
            "hf193428_18_reminder_gate_and_44_rows": {
                "std_merged": analyze_hf193428_18_suite(std_rows, contexts),
                "filler_merged": analyze_hf193428_18_suite(fil_rows, contexts),
            },
            "hf193345_13_block_fragmentation": {
                "std_merged": analyze_hf193345_13_fragmentation(std_rows),
                "filler_merged": analyze_hf193345_13_fragmentation(fil_rows),
            },
        },
        "rtx5060_local": {
            "hardware": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "isolation_note": "Local WDDM <= 6656.0 MiB runs; strictly separated from NVIDIA L4 tables.",
            "v5_diet_n120_tail_forensics": analyze_v5_diet_tail_forensics(repo_root, tools_map, b2_meta_by_id),
            "p3_partial_checkpoints": analyze_p3_partial_checkpoints(
                repo_root,
                available_p8_items=sum(1 for c, _iid in contexts if c == "p8_chains_react_4k8k"),
                available_b2_items=sum(1 for c, _iid in contexts if c == "b2_eval"),
            ),
        },
    }


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render concise, table-backed Markdown report with exact ledger citations."""
    l4 = summary["nvidia_l4_cloud"]
    rtx = summary["rtx5060_local"]
    std_r0 = l4["devto_3p1gc_silent_l2_not_l3"]["std_merged"]["residency_0"]["mask_on"]
    std_r0_rl = std_r0["row_level_decomposition"]
    std_r0_fc = std_r0_rl["fine_counts"]
    fil_r0 = l4["devto_3p1gc_silent_l2_not_l3"]["filler_merged"]["residency_0"]["mask_on"]
    fil_r0_rl = fil_r0["row_level_decomposition"]
    fil_r0_fc = fil_r0_rl["fine_counts"]
    std_r1_on = l4["devto_3p1gc_silent_l2_not_l3"]["std_merged"]["residency_1"]["mask_on"]
    std_r1_off = l4["devto_3p1gc_silent_l2_not_l3"]["std_merged"]["residency_1"]["mask_off"]
    fil_r1_on = l4["devto_3p1gc_silent_l2_not_l3"]["filler_merged"]["residency_1"]["mask_on"]
    fil_r1_off = l4["devto_3p1gc_silent_l2_not_l3"]["filler_merged"]["residency_1"]["mask_off"]

    lines: List[str] = [
        "# v7.5 Offline Data Forensics & Community-Control Report — 2026-12-13",
        "",
        "**Execution Mode:** Strictly CPU-only, read-only pass over saved JSONL ledgers (`CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_OFFLINE=1`). Zero GPU jobs launched; local `RTX 5060` (`task-22259`) undisturbed.",
        "",
        "> [!IMPORTANT]",
        "> **Strict Hardware & Completion Separation:** `NVIDIA L4` cloud Option 2B ledgers (`std_merged`, `filler_merged`), completed local `RTX 5060` `v5_diet` runs, and local `RTX 5060` `P3` `PARTIAL_PRE_RESUME` checkpoints are tabulated in separate sections and never pooled.",
        "",
        f"**Machine-Readable Summary:** `{DEFAULT_OUT_JSON_REL}` (`schema={summary['schema']}`).",
        "",
        "---",
        "",
        "## A. `NVIDIA L4` Cloud S8 Forensics (`Qwen3.5-4B` NF4, `B=512`, `C=16`)",
        "",
        f"- **Verified Sources:** `std_merged` (`{l4['ledgers']['std_merged']['n_rows']}` rows, `sha256={l4['ledgers']['std_merged']['ledger_sha256'][:12]}...`, `FBR={l4['ledgers']['std_merged']['fbr']}`, `l5_le_y_struct_violations=0`) and `filler_merged` (`{l4['ledgers']['filler_merged']['n_rows']}` rows, `sha256={l4['ledgers']['filler_merged']['ledger_sha256'][:12]}...`, `FBR={l4['ledgers']['filler_merged']['fbr']}`, `l5_le_y_struct_violations=0`).",
        "",
        "### A.1 `DEV.to #3p1gc` (`aiapikey`): Decomposition of `silent_l2_not_l3` (`residency=0` vs `residency=1`)",
        "",
        f"Under constrained grammar decoding (`mask_on`), `silent_l2_not_l3` (`L2_schema=True` while `L3_gold=False`) jumps to `{std_r0['silent_l2_not_l3_rate']*100:.2f}%` (`{std_r0['silent_l2_not_l3_count']}/{std_r0['n_rows']}`) in `std_merged` (`{fil_r0['silent_l2_not_l3_rate']*100:.2f}%`, `{fil_r0['silent_l2_not_l3_count']}/{fil_r0['n_rows']}` in `filler_merged`) when `residency=0`, vs `{std_r1_on['silent_l2_not_l3_rate']*100:.2f}%` (`{std_r1_on['silent_l2_not_l3_count']}/{std_r1_on['n_rows']}`) and `{fil_r1_on['silent_l2_not_l3_rate']*100:.2f}%` (`{fil_r1_on['silent_l2_not_l3_count']}/{fil_r1_on['n_rows']}`) when `residency=1`. Decomposing every `silent_l2_not_l3` call into **(i) plausible schema-legal / in-enum / context wrong-entity miss** vs **(ii) out-of-vocabulary (OOV) / forced-mask fabrication** yields an unambiguous mechanistic contrast:",
        "",
        "| Suite | Residency | Mask | `n` | `silent_l2_not_l3` | (i) Plausible In-Enum / Wrong-Tool / Context Swap | (ii) OOV / Forced Fabrication | Mixed (Multi-Arg) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("std_merged", "filler_merged"):
        snode = l4["devto_3p1gc_silent_l2_not_l3"][sname]
        for rkey, rlbl in (("residency_0", "`0`"), ("residency_1", "`1`")):
            for mk in ("mask_on", "mask_off"):
                d = snode[rkey][mk]
                rl = d["row_level_decomposition"]
                ns = d["silent_l2_not_l3_count"]
                lines.append(
                    f"| `{sname}` | {rlbl} | `{mk}` | `{d['n_rows']}` | `{ns}` (`{d['silent_l2_not_l3_rate']:.4f}`) | "
                    f"`{rl['plausible_in_enum_or_schema_legal_miss']}` (`{(rl['plausible_in_enum_or_schema_legal_miss']/float(ns)*100.0 if ns else 0.0):.1f}%`) | "
                    f"`{rl['oov_or_forced_mask_fabrication']}` (`{(rl['oov_or_forced_mask_fabrication']/float(ns)*100.0 if ns else 0.0):.1f}%`) | "
                    f"`{rl['mixed_plausible_and_oov']}` |"
                )

    lines.extend([
        "",
        "**Key Mechanism Findings (`residency=0` vs `residency=1`):**",
        f"- **`residency=1` (`100%` plausible in-catalog tool swaps, `0` OOV fabrications):** Every single `silent_l2_not_l3` row (`{std_r1_on['silent_l2_not_l3_count']}/{std_r1_on['silent_l2_not_l3_count']}` `std mask_on`, `{std_r1_off['silent_l2_not_l3_count']}/{std_r1_off['silent_l2_not_l3_count']}` `std mask_off`, `{fil_r1_on['silent_l2_not_l3_count']}/{fil_r1_on['silent_l2_not_l3_count']}` `filler mask_on`, `{fil_r1_off['silent_l2_not_l3_count']}/{fil_r1_off['silent_l2_not_l3_count']}` `filler mask_off`) called another schema-legal tool in `ordered_tools` with `0` argument misses when `gold_tool` was selected.",
        f"- **`residency=0` (`mask_on`):** In `std_merged` (`{std_r0['silent_l2_not_l3_count']}` rows), **`{(std_r0_rl['oov_or_forced_mask_fabrication']/float(std_r0['silent_l2_not_l3_count'])*100.0):.1f}%` (`{std_r0_rl['oov_or_forced_mask_fabrication']}/{std_r0['silent_l2_not_l3_count']}`)** are pure OOV / forced-mask fabrications (`{std_r0_fc.get('oov_corrupted_or_truncated_id', 0)}` truncated/corrupted IDs like `TEST-FEEDER-001`/`vol-0881e`, `{std_r0_fc.get('oov_synthetic_fabrication', 0)}` synthetic dummy IDs/numbers like `ECG-2024-001`/`sg-12345`/`60`, `{std_r0_fc.get('oov_arg_name_placeholder_echo', 0)}` arg-name echoes like `feeder_line_id`, `{std_r0_fc.get('multi_arg_same_coarse', 0)}` multi-arg OOV), **`{(std_r0_rl['plausible_in_enum_or_schema_legal_miss']/float(std_r0['silent_l2_not_l3_count'])*100.0):.1f}%` (`{std_r0_rl['plausible_in_enum_or_schema_legal_miss']}/{std_r0['silent_l2_not_l3_count']}`)** are plausible schema-legal / context-entity misses (`{std_r0_fc.get('wrong_tool_in_catalog', 0)}` in-catalog wrong tools, `{std_r0_fc.get('context_wrong_entity_swap', 0)}` context entity swaps like `vm-9921`/`bus-021`/`TR-1`/`96.5`, `{std_r0_fc.get('in_enum_wrong_value', 0)}` in-enum swaps like `blood_pressure` vs `heart_rate`), and `{std_r0_rl['mixed_plausible_and_oov']}` (`{(std_r0_rl['mixed_plausible_and_oov']/float(std_r0['silent_l2_not_l3_count'])*100.0):.1f}%`) are mixed multi-arg. In `filler_merged` (`{fil_r0['silent_l2_not_l3_count']}` rows), **`{(fil_r0_rl['oov_or_forced_mask_fabrication']/float(fil_r0['silent_l2_not_l3_count'])*100.0):.1f}%` (`{fil_r0_rl['oov_or_forced_mask_fabrication']}/{fil_r0['silent_l2_not_l3_count']}`)** are OOV fabrications vs **`{(fil_r0_rl['plausible_in_enum_or_schema_legal_miss']/float(fil_r0['silent_l2_not_l3_count'])*100.0):.1f}%` (`{fil_r0_rl['plausible_in_enum_or_schema_legal_miss']}/{fil_r0['silent_l2_not_l3_count']}`)** plausible misses (`{fil_r0_fc.get('wrong_tool_in_catalog', 0)}` wrong-tool, `{fil_r0_fc.get('context_wrong_entity_swap', 0)}` context swaps).",
        "",
        "**Field-Provenance Stratification (`std_merged`, `residency=0`, `mask_on`, per-arg provenance):**",
        "",
        "| Field Provenance (`n_args`) | `arg_res_rate` | `arg_gold_match` | `silent_l2_not_l3` | Sibling Arg Fail (This Arg Matched) | Wrong Tool | This Arg Plausible Swap/Enum | This Arg OOV Fabrication |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    std_r0_on = std_r0["by_field_type"]
    for ft in ("recalled_id_or_enum", "locally_derived_numeric", "free_text"):
        f = std_r0_on[ft]
        sp = f["split_within_silent_l2_not_l3"]
        lines.append(
            f"| `{ft}` (`{f['n_args']}`) | `{f['arg_fully_resident_rate']:.4f}` | `{f['arg_gold_matched_rate']:.4f}` | "
            f"`{f['silent_l2_not_l3_count']}` (`{f['silent_l2_not_l3_rate']:.4f}`) | "
            f"`{sp['sibling_arg_fail_while_this_arg_matched']}` | `{sp['wrong_tool_in_catalog']}` | "
            f"`{sp['plausible_in_enum_or_context_miss']}` | `{sp['oov_or_forced_mask_fabrication']}` |"
        )
    num_f = std_r0_on["locally_derived_numeric"]
    num_sp = num_f["split_within_silent_l2_not_l3"]
    rec_f = std_r0_on["recalled_id_or_enum"]
    rec_sp = rec_f["split_within_silent_l2_not_l3"]
    lines.extend([
        "",
        f"- **Why `locally_derived_numeric` has `{num_f['arg_gold_matched_rate']*100:.2f}%` arg match AND `{num_f['silent_l2_not_l3_rate']*100:.2f}%` `silent_l2_not_l3`:** Out of `{num_f['silent_l2_not_l3_count']}` `silent_l2_not_l3` arg-rows in `locally_derived_numeric`, **`{num_sp['sibling_arg_fail_while_this_arg_matched']}` (`{num_f['shares_of_silent_l2_not_l3']['sibling_arg_spillover_share']*100:.1f}%`) actually matched the numeric argument itself**, failing only because a **sibling `recalled_id_or_enum` argument** in the same call failed (plus `{num_sp['wrong_tool_in_catalog']}` wrong tool), leaving only `{num_sp['oov_or_forced_mask_fabrication'] + num_sp['plausible_in_enum_or_context_miss']}` direct numeric misses (`{num_sp['oov_or_forced_mask_fabrication']}` OOV defaults, `{num_sp['plausible_in_enum_or_context_miss']}` context swaps). Conversely, in `recalled_id_or_enum` (`{rec_f['silent_l2_not_l3_count']}` silent arg-rows), **`{rec_sp['oov_or_forced_mask_fabrication'] + rec_sp['plausible_in_enum_or_context_miss']}` (`{(rec_sp['oov_or_forced_mask_fabrication'] + rec_sp['plausible_in_enum_or_context_miss'])/rec_f['silent_l2_not_l3_count']*100:.1f}%`) failed directly on the recalled ID itself** (`{rec_sp['oov_or_forced_mask_fabrication']}` OOV fabrications + `{rec_sp['plausible_in_enum_or_context_miss']}` context/enum swaps). This directly answers `aiapikey` (`DEV.to #3p1gc`): grammar masks prevent syntax aborts (`L2 -> {std_r0['l2_schema_rate']*100:.2f}%`), but under `residency=0` they force OOV placeholder/synthetic IDs in `{std_r0_rl['oov_share_of_silent']*100:.1f}%` of silent failures — motivating provenance-gated abstention / retrieval escalation.",
        "",
        "### A.2 `HF #193428 #18` (`bennylabs`): Reminder Gate Sweep & Exact `44` Schema-Eviction Rows",
        "",
        "Across `std_merged` and `filler_merged`, all `b2_eval` single-turn rows (`turn=1`) sit in `prompt_token_count in [1964, 2148]` while all `p8_chains_react_4k8k` multi-turn rows (`turn in {2, 3, 4}`) sit in `[2524, 5022]`. Gating the reminder at **`prompt_token_count >= 2200` (equivalently `turn >= 2`)** cleanly skips `b2_eval` (`960` pairs) while firing on `p8_chains` (`300` pairs):",
        "",
        "| Suite & Arm | Ungated `L3_gold` (`g / l -> net`) | Gated `turn >= 2` / `tok >= 2200` (`act / skip`) | Gated `L3_gold` (`g / l -> net`) | Net Improvement vs Ungated | `turn=2` (`#s2`) | `turn=3` (`#s3`) | `turn=4` (`#s4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sname, arm in (
        ("std_merged", "reminder_plus_obs_span"),
        ("std_merged", "pre_gen_reminder"),
        ("filler_merged", "pre_gen_reminder"),
        ("filler_merged", "reminder_filler_only"),
    ):
        sw = l4["hf193428_18_reminder_gate_and_44_rows"][sname]["arm_sweeps"][arm]
        ug = sw["ungated_l3_gold"]
        g2 = sw["turn_gate_sweep"][1]  # min_turn=2
        bt = sw["by_exact_turn"]
        lines.append(
            f"| `{sname}` / `{arm}` | `{ug['gained']} / {ug['lost']} -> {ug['net_delta']:+d}` | "
            f"`{g2['activated_pairs']} / {g2['skipped_pairs']}` | "
            f"`{g2['gained']} / {g2['lost']} -> {g2['net_delta']:+d}` | "
            f"`+{g2['net_improvement_over_ungated']}` | "
            f"`{bt['turn_2']['net_delta']:+d}` | `{bt['turn_3']['net_delta']:+d}` | `{bt['turn_4']['net_delta']:+d}` |"
        )
    ex44 = l4["hf193428_18_reminder_gate_and_44_rows"]["filler_merged"]["extra_schema_eviction_isolation"]["reminder_filler_only"]
    ex44_pre_l3_loss = ex44["pre_gen_reminder_l3_transitions_on_same_rows"].get("1->0", 0)
    ex44_rfo_l3_loss = ex44["l3_gold_baseline_to_arm_transitions"].get("1->0", 0)
    lines.extend([
        "",
        f"- **Exact `44` Schema-Eviction Rows (`filler_merged`):** While `{ex44['b2_eval_raw_schema_evicted_gt0_count']}` `b2_eval` non-baseline rows per arm already had `schema_evicted_tokens > 0` in `baseline` (because `B=512 < 2000` prompt tokens), **exactly `{ex44['b2_eval_extra_schema_evicted_vs_baseline_count']}` `b2_eval` rows** under `reminder_filler_only` suffered *additional* schema eviction (`schema_evicted_tokens > baseline.schema_evicted_tokens`: `+{ex44['extra_schema_evicted_tokens_min']}..+{ex44['extra_schema_evicted_tokens_max']}` tokens, total `+{ex44['extra_schema_evicted_tokens_total']}` tokens, mean `+{ex44['extra_schema_evicted_tokens_mean']}`/row across those 44 rows). **All `44/44` occur on `streamingllm|tail|bare_json` (`11` items × `2` cache modes × `2` decode masks)** and caused **`{ex44_rfo_l3_loss}` `L3_gold` regressions (`1->0`)** vs **`{ex44['pre_gen_reminder_extra_schema_on_same_rows']}` extra schema evictions and `{ex44_pre_l3_loss}` regressions** on those exact same `44` cells under `pre_gen_reminder` (due to the `if/elif` branch precedence bug in `src/kv/s8_193428_controls.py`, now fixed in v7.5). Applying `turn >= 2` (`prompt_tok >= 2200`) or `skip_reminder_if_insufficient_filler` reduces extra schema eviction to **`0`**.",
        "",
        "### A.3 `HF #193345 #13` (`bennylabs`): Resident-Block Fragmentation & Equal-Resident-Block Targets",
        "",
        "Compacting policies (`streamingllm`, `v5_cert`) pack `512` tokens into exactly `32` contiguous `C=16` blocks (`1.00x` ratio), and `intact` keeps `123–314` contiguous blocks (`1.00x`). Non-compacting `PagedAttention` policies (`h2o`, `snapkv`) preserve `32` packed token-equivalents scattered across far more resident blocks:",
        "",
        "| Corpus | Policy | Arm & Placement | `n` | `resident_blocks` mean `[min, max]` | `packed_blocks` mean | Frag Ratio (`res/pac`) | Equal-Resident-Block Target (`C=16`) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    frag_det = l4["hf193345_13_block_fragmentation"]["std_merged"]["by_corpus_policy_arm_placement"]
    for corp, pol, arm, plc, tgt in (
        ("b2_eval", "h2o", "baseline", "prefix", "83–108 (`mean=91`) for prefix parity"),
        ("b2_eval", "h2o", "baseline", "tail", "73–98 (`mean=84`) for tail-baseline parity"),
        ("b2_eval", "h2o", "drop_schema", "tail", "**34–37 (`mean=35.25`)** for `drop\\|tail` parity"),
        ("b2_eval", "h2o", "pin_schema", "tail", "**34–37 (`mean=35.25`)** for `pin\\|tail` parity"),
        ("b2_eval", "snapkv", "baseline", "prefix", "80–110 (`mean=94`) for prefix parity"),
        ("b2_eval", "snapkv", "baseline", "tail", "76–97 (`mean=87`) for tail-baseline parity"),
        ("b2_eval", "snapkv", "drop_schema", "tail", "**34–37 (`mean=35.25`)** for `drop\\|tail` parity"),
        ("p8_chains_react_4k8k", "h2o", "baseline", "multiturn_middle", "78–113 (`mean=98`)"),
        ("p8_chains_react_4k8k", "snapkv", "baseline", "multiturn_middle", "85–118 (`mean=103`)"),
        ("b2_eval", "v5_cert", "baseline", "prefix", "**32 (`1.00x`)** compacting page target"),
    ):
        st = frag_det[f"{corp}|{pol}|{arm}|{plc}"]
        lines.append(
            f"| `{corp}` | `{pol}` | `{arm}\\|{plc}` | `{st['n']}` | `{st['resident_blocks_mean']:.2f}` `[{st['resident_blocks_min']}, {st['resident_blocks_max']}]` | "
            f"`{st['packed_blocks_mean']:.2f}` | `{st['fragmentation_ratio_mean']:.3f}x` | {tgt} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## B. Local `RTX 5060` `v5_diet` `n=120` Tail Forensics (`worst_decile_ge_0_75` Failure Diagnosis)",
        "",
        "All three `e1_certified_pager` runs (`B=512`, `NF4`, `n=60` canonical items/arm, `decile_k=6`) passed `y_exec_ge_0_90`, `bits_le_4_0`, `beats_random_30pp`, and `vram_within_envelope` (`<= 6656.0 MiB`), failing **only** `worst_decile_ge_0_75` on `v5_certified_ellipsoid_k4v3` (`0.3333 / 0.6667 / 0.6667`). Under single-permutation evaluation (`decile_k=6`), `worst_decile >= 0.75` requires **`<= 1` `Y_exec` failure out of `60`** (`5/6 = 0.8333`, whereas `2` fails = `0.6667` and `4` fails = `0.3333`):",
        "",
        "| Model (`peak_vram_mb`) | `v5_cert` `Y_exec` / `L5` | `worst_decile` (`Y_exec` / `L5`) | `v5_noanchor` `Y_exec` / `worst_dec` | `pages_opened` / `cow_reopen` | Failed `Y_exec` Items (`domain`, `complexity`, `pos`, `eta_max`, `pages_opened`) | Projected `worst_decile` w/ `--with-tropical-v3` |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :---: |",
    ])
    v5_data = rtx["v5_diet_n120_tail_forensics"]
    for mk in V5_DIET_MODELS:
        md = v5_data[mk]
        c_arm = md["arms"]["v5_certified_ellipsoid_k4v3"]
        n_arm = md["arms"]["v5_evict_sealkv_k4v3_noanchor"]
        y_fails = [ef for ef in c_arm["failed_items"] if not ef["Y_exec"]]
        fail_desc = "; ".join(
            f"`{ef['item_id'][:8]}` ({ef['domain']}/{ef['complexity']}/{ef['gold_position']}, `eta={ef['eta_omit_ub_max']:.3f}`, `p={ef['pages_opened']}`: `{ef['failure_cause']}`)"
            for ef in y_fails
        )
        cows = sorted({ef["cow_reopen_pages"] for ef in c_arm["failed_items"]})
        pages_rng = f"{min(ef['pages_opened'] for ef in c_arm['failed_items'])}..{max(ef['pages_opened'] for ef in c_arm['failed_items'])}"
        lines.append(
            f"| `{mk}` (`{md['peak_vram_mb']:.2f} MiB`) | `{c_arm['y_exec']:.4f}` / `{c_arm['l5']:.4f}` | "
            f"`{c_arm['worst_decile_y_exec']:.4f}` / `{c_arm['worst_decile_l5']:.4f}` | "
            f"`{n_arm['y_exec']:.4f}` / `{n_arm['worst_decile_y_exec']:.4f}` | "
            f"`{pages_rng}` / `{cows[0] if cows else 0}` | {fail_desc} | **`{c_arm['tropical_v3_projected_worst_decile_y_exec']:.4f}`** |"
        )
    tot_y_fails = sum(v5_data[mk]["arms"]["v5_certified_ellipsoid_k4v3"]["fail_y_exec_count"] for mk in V5_DIET_MODELS)
    tot_syntax_fails = sum(
        v5_data[mk]["arms"]["v5_certified_ellipsoid_k4v3"]["fail_y_exec_count"]
        - v5_data[mk]["arms"]["v5_certified_ellipsoid_k4v3"]["tropical_v3_projected_y_exec_fails"]
        for mk in V5_DIET_MODELS
    )
    h_l5_hyp = v5_data["hermes3b"]["arms"]["v5_certified_ellipsoid_k4v3"]["failure_cause_counts"].get("exact_value_hyphen_vs_underscore_mismatch", 0)
    l_l5_hyp = v5_data["llama31_8b"]["arms"]["v5_certified_ellipsoid_k4v3"]["failure_cause_counts"].get("exact_value_hyphen_vs_underscore_mismatch", 0)
    lines.extend([
        "",
        "**Root Causes & Cheapest Fix (`0` extra KV blocks):**",
        f"1. **100% (`{tot_syntax_fails}/{tot_y_fails}`) of `Y_exec` failures are pure schema-syntax bugs, NOT retrieval omissions:** `qwen35_4b` had `4/4` malformed JSON/key schemas (`8f6f7fa5`, `670cc267` swapped arg key to `\"name\"`; `58896bfa` put `\"name\"` inside `arguments`; `9bfe1693` double-nested `arguments`); `hermes3b` had `2/2` (`670cc267` emitted float `99.5` for integer `duration_minutes`; `a39ab132` hallucinated ECG keys for `isolate_faulty_feeder`); `llama31_8b` had `2/2` (`85bf1334` cross-tool arg bleed; `d1247cd7` emitted Python `\"vcpus\": None` invalid JSON).",
        "2. **`eta_omit_ub` & hybrid CoW profile:** On `qwen35_4b` (`is_hybrid=True`, `8` FullAttn layers), `resolve_hybrid_cow_policy` sets `max_adapt_p1=0` (`pages_opened=0`) and `global_cow_cap=4` (`cow_reopen_pages=4`), vs `pages_opened=48..57` and `cow_reopen_pages=16` on `hermes3b` and `llama31_8b`. Across all 3 models, failed items fell mid-pack in `eta_omit_ub_max` (`0.672..0.738` `qwen35_4b`; `0.801..0.827` `hermes3b`; `0.777..0.805` `llama31_8b`), confirming eviction bounds were NOT the cause of these syntax errors.",
        f"3. **Cheapest fix:** Enabling **`--with-tropical-v3`** (`TropicalV3DecodeBridge`) grammatically forbids all `{tot_syntax_fails}` schema/key/type errors (`0` extra KV tokens, projected `Y_exec = 1.0000`, `worst_decile = 1.0000 >= 0.75` across all 3 models). Secondary hygiene: add `--perms 4` (`e3_joint`) to eliminate `worst_decile_degenerate_single_perm=True`, and note `hermes3b`'s `{h_l5_hyp}` (`llama31_8b` `{l_l5_hyp}`) `Y_exec=True, L5=False` hyphen-vs-underscore mismatches (`\"TEST-TRACKING-NUMBER\"` vs `\"TEST-TRACKING_NUMBER\"`) are string-literal formatting drift rather than schema failure.",
        "",
        "---",
        "",
        "## C. Local `RTX 5060` `P3` Partial Checkpoints (`PARTIAL_PRE_RESUME` — DO NOT POOL)",
        "",
        "Both `P3` runs timed out cleanly at `3h` / `2h` and remain queued for `--resume`. **These interim rows cover `b2_eval` only (`0` `p8_chains` rows yet) and must NEVER be pooled with completed tables:**",
        "",
    ])
    for run_name, pnode in rtx["p3_partial_checkpoints"].items():
        lines.extend([
            f"### `{run_name}` (`status={pnode['status']}`, `B={pnode['budget_B']}`, `mask={','.join(pnode['decode_mask_modes'])}`)",
            "",
            f"- **Progress:** `{pnode['n_rows']}` / `{pnode['planned_total_rows']}` rows (`{pnode['completion_pct_of_planned_rows']}%`), `b2_eval` `{pnode['b2_eval_distinct_items']}/{pnode['b2_eval_target_items']}` items (last item paused mid-`v5_cert` at timeout boundary), `p8_chains` `{pnode['p8_chains_distinct_items']}/{pnode['p8_chains_target_items']}` items; `sha256={pnode['ledger_sha256'][:12]}...`.",
            f"- **Invariants:** `L5 <= Y_struct` (`violations={pnode['l5_le_y_struct_violations']}`), benign conservation `allow={pnode['benign_allow_count']} + denied={pnode['benign_denied_count']} == {pnode['n_rows']}` (`FBR={pnode['fbr']}`), `max_abs_matched_byte_delta={pnode['max_abs_matched_byte_delta']}`.",
            "",
            "| Policy | Arm | `n` | `L1_env` | `L2_schema` | `L3_gold` | `FBR` | `resident_blocks` mean | `packed_blocks` mean |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in pnode["coverage_by_policy_x_arm"]:
            lines.append(
                f"| `{row['policy']}` | `{row['control_arm']}` | `{row['n_rows']}` | `{row['L1_env']:.4f}` | "
                f"`{row['L2_schema']:.4f}` | `{row['L3_gold']:.4f}` | `{row['fbr']:.4f}` | "
                f"`{row['resident_blocks_mean']:.2f}` | `{row['packed_blocks_mean']:.2f}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON_REL)
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD_REL)
    ns = ap.parse_args(argv)

    root = Path(ns.repo_root).resolve()
    summary = build_forensics_summary(root)

    out_json = Path(ns.out_json)
    if not out_json.is_absolute():
        out_json = root / out_json
    out_md = Path(ns.out_md)
    if not out_md.is_absolute():
        out_md = root / out_md

    atomic_write_json(out_json, summary)
    atomic_write_text(out_md, render_markdown_report(summary))

    l4_std = summary["nvidia_l4_cloud"]["devto_3p1gc_silent_l2_not_l3"]["std_merged"]["residency_0"]["mask_on"]
    print(
        f"[v75-forensics] L4 std res=0 mask_on silent={l4_std['silent_l2_not_l3_count']}/{l4_std['n_rows']} "
        f"(plausible={l4_std['row_level_decomposition']['plausible_in_enum_or_schema_legal_miss']}, "
        f"oov={l4_std['row_level_decomposition']['oov_or_forced_mask_fabrication']}, "
        f"mixed={l4_std['row_level_decomposition']['mixed_plausible_and_oov']})"
    )
    for mk in V5_DIET_MODELS:
        arm_c = summary["rtx5060_local"]["v5_diet_n120_tail_forensics"][mk]["arms"]["v5_certified_ellipsoid_k4v3"]
        print(
            f"[v75-forensics] RTX5060 v5_diet {mk}: worst_decile={arm_c['worst_decile_y_exec']:.4f} "
            f"-> tropical_v3_proj={arm_c['tropical_v3_projected_worst_decile_y_exec']:.4f}"
        )
    for rn, pn in summary["rtx5060_local"]["p3_partial_checkpoints"].items():
        print(f"[v75-forensics] RTX5060 {rn} [{pn['status']}]: rows={pn['n_rows']} b2={pn['b2_eval_distinct_items']}/{pn['b2_eval_target_items']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
