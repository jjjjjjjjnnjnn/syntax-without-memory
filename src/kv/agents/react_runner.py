"""Multi-Turn ReAct Agent Loop Runner and Evaluation Engine.

P8 Track D (4k/8k Ultra-Long Context Multi-Turn ReAct Agent Degradation Benchmark).
Formalized per docs/P8_SPEC.md §6:
----------------------------------
Orchestrates multi-turn ReAct interaction loops:
  Turn 1: User Goal -> Assistant Step 1 Tool Call
  Turn 2: Tool Observation 1 -> Assistant Step 2 Tool Call (resolving $step1.field)
  Turn 3: Tool Observation 2 -> Assistant Step 3 Tool Call (synthesizing context)

Extracts step-wise decoupled metrics:
  W_t, P_t, T_t, S_t, V_t, D_t, Y_step_t
and multi-turn cascading metrics:
  H_verb (Verb-Hallucination), A_dataflow (Dataflow Amnesia), Y_chain, C_cascade
under strict physical KV memory accounting (M_KV <= 14.01 MiB).
"""

from __future__ import annotations

import copy
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.kv.parsing import parse_call
from src.kv.surface import classify_surface
import src.kv.jsonschema as js_mod


def resolve_dataflow(val: Any, execution_context: Dict[str, Any]) -> Any:
    """Resolve dataflow expressions like '$step1.vm_id' or '$step1.hits.0.isbn'."""
    if isinstance(val, str) and val.startswith("$step"):
        parts = val.split(".")
        step_key = parts[0][1:]  # e.g. "step1"
        curr = execution_context.get(step_key, {})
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


def resolve_expected_arguments(args: Dict[str, Any], execution_context: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively resolve all $stepK references in expected arguments."""
    resolved = {}
    for k, v in args.items():
        if isinstance(v, dict):
            resolved[k] = resolve_expected_arguments(v, execution_context)
        elif isinstance(v, list):
            resolved[k] = [resolve_dataflow(item, execution_context) for item in v]
        else:
            resolved[k] = resolve_dataflow(v, execution_context)
    return resolved


def build_multiturn_prompt(system_prompt: str, turns: List[Dict[str, str]]) -> str:
    """Format Hermes-compliant multi-turn conversation string."""
    blocks = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
    for t in turns:
        role = t["role"]
        content = t["content"]
        blocks.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    blocks.append("<|im_start|>assistant\n")
    return "\n".join(blocks)


def extract_verbs_from_goal(goal_text: str) -> Set[str]:
    """Extract candidate verbs from user goal for verb-hallucination detection."""
    # Standard common verbs in task statements
    words = re.findall(r"\b[A-Za-z]{3,}\b", goal_text.lower())
    common_stops = {"the", "and", "for", "with", "from", "into", "then", "under", "this", "that"}
    return {w for w in words if w not in common_stops}


@dataclass(frozen=True)
class MultiTurnStepEvaluation:
    """Evaluation output for a single step t in a multi-turn ReAct loop."""
    step_index: int
    expected_tool: str
    resolved_expected_args: Dict[str, Any]
    output_text: str
    parsed_call: Optional[Dict[str, Any]]
    surface_type: str
    metric_W: bool
    metric_P: bool
    metric_T: bool
    metric_S: bool
    metric_V: bool
    metric_D: bool
    metric_Y_step: bool
    verb_hallucination: bool
    dataflow_amnesia: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "expected_tool": self.expected_tool,
            "resolved_expected_args": self.resolved_expected_args,
            "output_text": self.output_text,
            "parsed_call": self.parsed_call,
            "surface_type": self.surface_type,
            "metric_W": self.metric_W,
            "metric_P": self.metric_P,
            "metric_T": self.metric_T,
            "metric_S": self.metric_S,
            "metric_V": self.metric_V,
            "metric_D": self.metric_D,
            "metric_Y_step": self.metric_Y_step,
            "verb_hallucination": self.verb_hallucination,
            "dataflow_amnesia": self.dataflow_amnesia,
        }


def evaluate_multiturn_step(
    output_text: str,
    expected_tool: str,
    raw_expected_args: Dict[str, Any],
    execution_context: Dict[str, Any],
    tool_def: Optional[Dict[str, Any]] = None,
    candidate_verbs: Optional[Set[str]] = None,
) -> MultiTurnStepEvaluation:
    """Compute step-level decoupled metrics and failure modes for step t."""
    resolved_args = resolve_expected_arguments(raw_expected_args, execution_context)
    surf_res = classify_surface(output_text)
    surface_type = surf_res["surface"] if isinstance(surf_res, dict) else str(surf_res)

    parsed_obj, parse_ok, _ = parse_call(output_text)

    # 1. W: Word trace of expected tool
    W = bool(expected_tool.lower() in output_text.lower()) if expected_tool else False

    # 2. P: Protocol envelope validly parsed
    P = bool(parse_ok and isinstance(parsed_obj, dict) and "name" in parsed_obj)

    # 3. T: Tool addressed correctly
    parsed_name = parsed_obj.get("name") if P else None
    T = bool(P and parsed_name == expected_tool)

    # 4. S: Schema compliance
    schema = tool_def.get("parameters", {}) if tool_def else {}
    if P and schema:
        args_ok, _ = js_mod.validate_call(parsed_obj, schema, forbid_extra=False)
        S = bool(args_ok)
    else:
        S = bool(P)

    # 5. V: Value correctness (matching non-dataflow expected arguments)
    actual_args = parsed_obj.get("arguments", {}) if P else {}
    if not isinstance(actual_args, dict):
        actual_args = {}

    values_match = True
    for k, exp_val in resolved_args.items():
        # Check standard values
        if not isinstance(raw_expected_args.get(k), str) or not str(raw_expected_args.get(k)).startswith("$step"):
            if k in actual_args:
                if actual_args[k] != exp_val:
                    values_match = False
                    break
            else:
                values_match = False
                break
    V = bool(T and S and values_match)

    # 6. D: Multi-turn dataflow resolution
    dataflow_keys = [k for k, v in raw_expected_args.items() if isinstance(v, str) and v.startswith("$step")]
    if not dataflow_keys:
        D = True
    else:
        df_match = True
        for k in dataflow_keys:
            exp_df_val = resolved_args.get(k)
            act_df_val = actual_args.get(k)
            if exp_df_val is None or act_df_val != exp_df_val:
                df_match = False
                break
        D = bool(T and df_match)

    # 7. Y_step: Strict step execution success
    Y_step = bool(P and T and S and V and D)

    # Failure diagnosis: Verb-Hallucination
    # Occurs when P=1, T=0, and parsed_name is an extracted goal verb
    c_verbs = candidate_verbs or set()
    is_verb_hallucination = False
    if P and not T and parsed_name:
        p_name_lower = parsed_name.lower()
        if p_name_lower in c_verbs or any(v in p_name_lower for v in c_verbs):
            is_verb_hallucination = True

    # Failure diagnosis: Dataflow Amnesia
    # Occurs when P=1, T=1, but dataflow D=0
    is_dataflow_amnesia = bool(P and T and not D and bool(dataflow_keys))

    return MultiTurnStepEvaluation(
        step_index=0, # populated by caller
        expected_tool=expected_tool,
        resolved_expected_args=resolved_args,
        output_text=output_text,
        parsed_call=parsed_obj if P else None,
        surface_type=surface_type,
        metric_W=W,
        metric_P=P,
        metric_T=T,
        metric_S=S,
        metric_V=V,
        metric_D=D,
        metric_Y_step=Y_step,
        verb_hallucination=is_verb_hallucination,
        dataflow_amnesia=is_dataflow_amnesia,
    )


@dataclass
class MultiTurnChainResult:
    """Aggregated evaluation result for an entire ReAct multi-turn chain."""
    chain_id: str
    domain: str
    scale_profile: str
    policy: str
    budget_B: int
    total_steps: int
    step_evaluations: List[MultiTurnStepEvaluation]
    chain_executable_success: bool
    cascade_vulnerability: float
    verb_hallucination_count: int
    dataflow_amnesia_count: int
    context_tokens_final: int
    physical_kv_bytes: int
    physical_kv_mib: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "domain": self.domain,
            "scale_profile": self.scale_profile,
            "policy": self.policy,
            "budget_B": self.budget_B,
            "total_steps": self.total_steps,
            "step_evaluations": [s.to_dict() for s in self.step_evaluations],
            "chain_executable_success": self.chain_executable_success,
            "cascade_vulnerability": self.cascade_vulnerability,
            "verb_hallucination_count": self.verb_hallucination_count,
            "dataflow_amnesia_count": self.dataflow_amnesia_count,
            "context_tokens_final": self.context_tokens_final,
            "physical_kv_bytes": self.physical_kv_bytes,
            "physical_kv_mib": round(self.physical_kv_mib, 4),
        }


def compute_physical_paged_kv_bytes(
    total_tokens_per_head: List[int],
    num_layers: int = 28,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    block_size: int = 16,
    dtype_bytes: int = 2,
) -> Tuple[int, float]:
    """Compute exact physical bytes under PagedAttention with block ceiling and page table metadata."""
    total_kv_elements = 0
    total_blocks = 0
    for head_tok in total_tokens_per_head:
        blocks_needed = (head_tok + block_size - 1) // block_size
        total_blocks += blocks_needed
        total_kv_elements += blocks_needed * block_size * head_dim

    # Key + Value tensors: 2 * dtype_bytes * total_elements
    raw_kv_bytes = 2 * dtype_bytes * total_kv_elements
    # Page table metadata: 8 bytes per allocated block pointer
    meta_bytes = total_blocks * 8
    total_physical_bytes = raw_kv_bytes + meta_bytes
    mib = total_physical_bytes / (1024 * 1024)
    return total_physical_bytes, mib
