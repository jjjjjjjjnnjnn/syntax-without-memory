"""Selective Attention Head KV-Cache Restoration Policy.

P8 Stage 2: Causal Destruction and Information Restoration Experiments.
Stdlib-only, deterministic KV eviction policy supporting:
  1. Candidate KV-head restoration (H_cand preserves Schema tokens).
  2. Random KV-head restoration (H_rand preserves Schema tokens).
  3. Strict physical budget conservation: average tokens per KV-head <= target_avg_budget (e.g. 128.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

DEFAULT_K_SINK = 4
DEFAULT_MIN_STREAM_WINDOW = 16


@dataclass(frozen=True)
class SelectiveRestorePlan:
    """Plan for a single KV-head under selective restoration."""
    layer_idx: int
    kv_head_idx: int
    is_target_head: bool
    kept_indices: Tuple[int, ...]
    budget: int
    tokens_kept: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "layer_idx": self.layer_idx,
            "kv_head_idx": self.kv_head_idx,
            "is_target_head": self.is_target_head,
            "kept_indices": list(self.kept_indices),
            "budget": self.budget,
            "tokens_kept": self.tokens_kept,
        }


def compute_selective_allocation(
    num_layers: int,
    num_kv_heads: int,
    target_kv_heads: Set[Tuple[int, int]],
    target_avg_budget: int = 128,
    schema_tokens_needed: int = 140,
    k_sink: int = DEFAULT_K_SINK,
    min_stream_window: int = DEFAULT_MIN_STREAM_WINDOW,
) -> Tuple[int, int]:
    """Compute per-head budgets (B_target, B_stream) strictly satisfying global constraint.
    
    Invariant:
      (N_target * B_target + N_stream * B_stream) / (num_layers * num_kv_heads) <= target_avg_budget.
      
    Returns:
      (B_target, B_stream)
    """
    total_kv_heads = num_layers * num_kv_heads
    n_target = len(target_kv_heads)
    n_stream = total_kv_heads - n_target

    if n_target == 0:
        return target_avg_budget, target_avg_budget

    b_stream = k_sink + min_stream_window
    total_allowed = target_avg_budget * total_kv_heads
    budget_for_target = total_allowed - (n_stream * b_stream)

    if budget_for_target <= 0:
        # Fallback to absolute minimum stream window (4 tokens)
        b_stream = k_sink + 4
        budget_for_target = total_allowed - (n_stream * b_stream)

    b_target = max(b_stream, budget_for_target // n_target)
    
    # Assert budget conservation mathematically
    effective_total = (n_target * b_target) + (n_stream * b_stream)
    if effective_total > total_allowed:
        b_target = (total_allowed - (n_stream * b_stream)) // n_target
        
    return b_target, b_stream


def select_selective_restore_indices(
    seq_len: int,
    schema_span: Tuple[int, int],
    is_target_head: bool,
    budget: int,
    k_sink: int = DEFAULT_K_SINK,
    min_tail: int = 16,
) -> Tuple[int, ...]:
    """Generate ascending physical token indices to keep for a specific KV-head.
    
    Priority order:
      1. Mandatory Sink tokens: [0..k_sink]
      2. Protected Recent Tail Window: [seq_len - min_tail .. seq_len]
      3. Schema tokens for target heads (fills up to remaining budget)
      4. Additional Tail Window tokens (fills any leftover budget)

    Args:
        seq_len: Total sequence length.
        schema_span: (start, end) token indices of tool definitions in prompt.
        is_target_head: Whether this KV-head receives restored Schema allocation.
        budget: Token budget for this head.
        k_sink: Number of initial sink tokens to preserve.
        min_tail: Minimum protected tail tokens to retain recent generation context.
        
    Returns:
        Sorted tuple of integer indices.
    """
    if seq_len <= budget:
        return tuple(range(seq_len))

    sink_end = min(k_sink, seq_len)
    sink_indices = set(range(sink_end))

    # 1. Reserve protected tail window so recent prompt/generation context is never starved
    avail_for_tail = max(0, budget - len(sink_indices))
    tail_len = min(avail_for_tail, max(0, min(min_tail, seq_len - sink_end)))
    tail_indices = set(range(max(0, seq_len - tail_len), seq_len)) if tail_len > 0 else set()
    
    kept: Set[int] = set(sink_indices).union(tail_indices)

    # 2. Schema tokens for target heads
    if is_target_head:
        s_start, s_end = schema_span
        s_start_clamped = max(0, min(seq_len, s_start))
        s_end_clamped = max(0, min(seq_len, s_end))
        for i in range(s_start_clamped, s_end_clamped):
            if i not in kept and len(kept) < budget:
                kept.add(i)

    # 3. Fill remaining budget with additional recent tokens (expand tail backwards)
    if len(kept) < budget:
        for i in range(seq_len - 1, -1, -1):
            if i not in kept:
                kept.add(i)
                if len(kept) >= budget:
                    break

    if len(kept) > budget:
        # Priority-aware eviction: Discard schema tokens first before touching sinks or tail
        non_critical = sorted([i for i in kept if i not in sink_indices and i not in tail_indices])
        to_remove = len(kept) - budget
        for rem in non_critical[:to_remove]:
            kept.remove(rem)

    sorted_indices = sorted(kept)
    if len(sorted_indices) > budget:
        sorted_indices = sorted_indices[:budget]
    return tuple(sorted_indices)
