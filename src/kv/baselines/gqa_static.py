"""GQA-Consistent Static KV-Cache Allocation Baseline.

P8 Stage 3: Simple, Physically Legal Preservation Baselines.
Stdlib-only, deterministic baseline implementing:
  1. GQA-Consistent Group Budgeting: Memory is budgeted per physical KV-head (not Q-head).
  2. Block-Rounded Heterogeneity (C=16): Every head's budget is a strict multiple of C=16.
  3. Strict Physical Conservation: sum_{l,g} ceil(B_{l,g} / 16) * 16 <= 128.0 * num_layers * num_kv_heads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from src.kv.baselines.pinning import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_K_SINK,
    compute_physical_kv_bytes,
)


@dataclass(frozen=True)
class GQAStaticAllocationPlan:
    """Static per-KV-head allocation plan."""
    num_layers: int
    num_kv_heads: int
    total_kv_heads: int
    b_high: int
    b_low: int
    num_high_heads: int
    num_low_heads: int
    target_avg_budget: int
    effective_avg_tokens: float
    total_physical_blocks: int
    is_budget_conserved: bool
    head_budgets: Dict[Tuple[int, int], int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "total_kv_heads": self.total_kv_heads,
            "b_high": self.b_high,
            "b_low": self.b_low,
            "num_high_heads": self.num_high_heads,
            "num_low_heads": self.num_low_heads,
            "target_avg_budget": self.target_avg_budget,
            "effective_avg_tokens": round(self.effective_avg_tokens, 2),
            "total_physical_blocks": self.total_physical_blocks,
            "is_budget_conserved": self.is_budget_conserved,
        }


def compute_gqa_static_allocation(
    num_layers: int = 28,
    num_kv_heads: int = 8,
    high_kv_heads: Optional[Set[Tuple[int, int]]] = None,
    target_avg_budget: int = 128,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> GQAStaticAllocationPlan:
    """Compute GQA-consistent static block budgets satisfying physical byte constraints.
    
    All budgets are integer multiples of block_size (C=16) to eliminate fragmentation.
    """
    total_kv_heads = num_layers * num_kv_heads
    high_heads = high_kv_heads or set()
    n_high = len(high_heads)
    n_low = total_kv_heads - n_high

    target_total_blocks = (target_avg_budget // block_size) * total_kv_heads  # 8 blocks * total_heads

    if n_high == 0:
        b_high = target_avg_budget
        b_low = target_avg_budget
        head_budgets = {(l, g): target_avg_budget for l in range(num_layers) for g in range(num_kv_heads)}
        return GQAStaticAllocationPlan(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            total_kv_heads=total_kv_heads,
            b_high=b_high,
            b_low=b_low,
            num_high_heads=0,
            num_low_heads=total_kv_heads,
            target_avg_budget=target_avg_budget,
            effective_avg_tokens=float(target_avg_budget),
            total_physical_blocks=target_total_blocks,
            is_budget_conserved=True,
            head_budgets=head_budgets,
        )

    # Low heads receive minimum streaming window: e.g. 6 blocks (96 tokens) or 4 blocks (64 tokens)
    blocks_low = 6
    remaining_blocks = target_total_blocks - (n_low * blocks_low)

    if remaining_blocks <= 0:
        blocks_low = 4
        remaining_blocks = target_total_blocks - (n_low * blocks_low)

    blocks_high = max(blocks_low, remaining_blocks // n_high)
    b_high = blocks_high * block_size
    b_low = blocks_low * block_size

    total_blocks = (n_high * blocks_high) + (n_low * blocks_low)
    effective_avg = (total_blocks * block_size) / float(total_kv_heads)
    is_conserved = effective_avg <= float(target_avg_budget)

    head_budgets = {}
    for l in range(num_layers):
        for g in range(num_kv_heads):
            head_budgets[(l, g)] = b_high if (l, g) in high_heads else b_low

    return GQAStaticAllocationPlan(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        total_kv_heads=total_kv_heads,
        b_high=b_high,
        b_low=b_low,
        num_high_heads=n_high,
        num_low_heads=n_low,
        target_avg_budget=target_avg_budget,
        effective_avg_tokens=effective_avg,
        total_physical_blocks=total_blocks,
        is_budget_conserved=is_conserved,
        head_budgets=head_budgets,
    )


def select_gqa_static_indices(
    seq_len: int,
    schema_span: Tuple[int, int],
    budget: int,
    is_high_head: bool,
    k_sink: int = DEFAULT_K_SINK,
) -> Tuple[int, ...]:
    """Select indices to keep under GQA static allocation.
    
    If is_high_head: preserves sink + schema tokens + tail.
    If not is_high_head: preserves sink + tail.
    """
    if seq_len <= budget:
        return tuple(range(seq_len))

    kept: Set[int] = set()
    # 1. Mandatory Sink
    sink_end = min(k_sink, seq_len)
    for i in range(sink_end):
        kept.add(i)

    # 2. Schema for high heads
    if is_high_head:
        s_start, s_end = schema_span
        for i in range(s_start, s_end):
            if len(kept) < budget:
                kept.add(i)

    # 3. Recent Tail
    remaining = budget - len(kept)
    if remaining > 0:
        tail_start = max(0, seq_len - remaining)
        for i in range(tail_start, seq_len):
            kept.add(i)
            if len(kept) >= budget:
                break

    sorted_indices = sorted(kept)
    if len(sorted_indices) > budget:
        sorted_indices = sorted_indices[:budget]

    return tuple(sorted_indices)
