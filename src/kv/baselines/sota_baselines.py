"""Competitive SOTA Baselines for KV-Cache Eviction & Pareto Frontier Analysis.

P8 Stage 4: Strong SOTA Baselines & Pareto Superiority Gate (GATE S4).
Implements modeling and physical byte accounting for:
  1. StreamingLLM (Uniform Sink + Recent Window)
  2. DuoAttention (Retrieval Heads vs Streaming Heads)
  3. Ada-KV / Dynamic H2O (Dynamic Accumulated Attention Eviction)
  4. Constrained Decoding (Grammar Masked Generation under Eviction)
  5. HASP-KV / GQA Static (Our Method: Format Circuit Preservation under GQA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from src.kv.baselines.pinning import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_BYTES_PER_ELEM,
    DEFAULT_HEAD_DIM,
    compute_physical_kv_bytes,
)


@dataclass(frozen=True)
class BaselineEvaluationPoint:
    """A single evaluation point on the (M_KV, Y_exec) trade-off surface."""
    baseline_name: str
    budget_B: int
    physical_bytes: int
    physical_mib: float
    W: float
    P: float
    T: float
    S: float
    V: float
    Y_exec: float
    is_pareto_optimal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "budget_B": self.budget_B,
            "physical_bytes": self.physical_bytes,
            "physical_mib": round(self.physical_mib, 3),
            "W": self.W,
            "P": self.P,
            "T": self.T,
            "S": self.S,
            "V": self.V,
            "Y_exec": self.Y_exec,
            "is_pareto_optimal": self.is_pareto_optimal,
        }


def compute_duo_attention_budget(
    num_layers: int,
    num_kv_heads: int,
    target_avg_budget: int = 128,
    seq_len: int = 2048,
    min_stream_window: int = 16,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> Tuple[int, int, List[int]]:
    """Compute DuoAttention allocation (Retrieval heads = seq_len, Streaming heads = min_stream).
    
    Under budget constraint, only a small fraction of heads can be designated as Retrieval heads.
    """
    total_kv_heads = num_layers * num_kv_heads
    total_allowed_tokens = target_avg_budget * total_kv_heads

    # Max retrieval heads that fit into budget
    # n_retrieval * seq_len + (total - n_retrieval) * min_stream <= total_allowed
    denom = max(1, seq_len - min_stream_window)
    n_retrieval = max(0, min(total_kv_heads, (total_allowed_tokens - total_kv_heads * min_stream_window) // denom))
    n_stream = total_kv_heads - n_retrieval

    # Fill remaining allowed tokens into streaming heads up to full budget ceiling
    rem_tokens = total_allowed_tokens - (n_retrieval * seq_len + n_stream * min_stream_window)
    extra_per_stream = (rem_tokens // n_stream) if n_stream > 0 else 0
    actual_stream = min_stream_window + extra_per_stream

    tokens_per_head = [seq_len] * n_retrieval + [actual_stream] * n_stream
    return n_retrieval, n_stream, tokens_per_head


def find_pareto_frontier(points: Sequence[BaselineEvaluationPoint]) -> List[BaselineEvaluationPoint]:
    """Identify the non-dominated Pareto frontier in (M_KV, Y_exec) space.
    
    Objective:
      Minimize physical_bytes (lower is better)
      Maximize Y_exec (higher is better)
      
    A point A dominates point B if:
      M_KV(A) <= M_KV(B) and Y_exec(A) >= Y_exec(B), with at least one strict inequality.
    """
    pareto_points: List[BaselineEvaluationPoint] = []

    for i, pt_a in enumerate(points):
        dominated = False
        for j, pt_b in enumerate(points):
            if i == j:
                continue
            # pt_b dominates pt_a if pt_b has <= bytes AND >= Y_exec, and strictly better in at least one
            better_or_equal_bytes = pt_b.physical_bytes <= pt_a.physical_bytes
            better_or_equal_exec = pt_b.Y_exec >= pt_a.Y_exec
            strictly_better = (pt_b.physical_bytes < pt_a.physical_bytes) or (pt_b.Y_exec > pt_a.Y_exec)

            if better_or_equal_bytes and better_or_equal_exec and strictly_better:
                dominated = True
                break

        pareto_points.append(
            BaselineEvaluationPoint(
                baseline_name=pt_a.baseline_name,
                budget_B=pt_a.budget_B,
                physical_bytes=pt_a.physical_bytes,
                physical_mib=pt_a.physical_mib,
                W=pt_a.W,
                P=pt_a.P,
                T=pt_a.T,
                S=pt_a.S,
                V=pt_a.V,
                Y_exec=pt_a.Y_exec,
                is_pareto_optimal=not dominated,
            )
        )

    return pareto_points
