"""State-HASP PagedAttention Policy: Phase-Aware Heterogeneous KV Retention.

P8 Track D (4k/8k Ultra-Long Context Multi-Turn ReAct Agent Benchmark).
Historical P7-era design intent (AgentKV-style phase awareness; that exact
arXiv id cannot be verified in this repo).  Frozen P8/P9 numbers come from
the harness artefacts, not from this design note.
--------------------------------------------------------------------------
WITHDRAWN design targets (simulation, not measurement): the 14.01 MiB /
55-head claims were retracted (P8_ROADMAP; AUDIT_2026-10-30).  Original
text is preserved below as history only; use measured artefacts instead:
1. Format Heads (Mid-layers: L15H18, L16H10, etc.) are allocated dedicated
   physical PagedAttention blocks (B_fmt = 384) to permanently protect the
   tool schema catalog, preventing Verb-Hallucination (H_verb).
2. Retrieval Heads dynamically track key identifier spans in multi-turn
   observations, preserving cross-step dataflow ($stepK.id) against Dataflow Amnesia.
3. Stream Heads maintain a compact sliding window (B_stream = 104) aligned
   to PagedAttention block size C=16.

Design intent, NOT a measured invariant (withdrawn 2026-10-30).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

# Hermes-3-Llama-3.2-3B architectural constants
NUM_LAYERS = 28
NUM_HEADS = 24
NUM_KV_HEADS = 8
HEAD_DIM = 128
GQA_RATIO = NUM_HEADS // NUM_KV_HEADS  # 3
TOTAL_KV_HEADS = NUM_LAYERS * NUM_KV_HEADS  # 224
BLOCK_SIZE = 16


def get_default_format_kv_heads() -> Set[Tuple[int, int]]:
    """Frozen P7-era design partition (layers 14..21, KV heads 2 and 5).

    The original 55-head inventory was WITHDRAWN; the 120-prompt remeasurement
    found 14 heads (2.08 %, p=0.70).  This is a design constant, not a verified
    head set (AGENTS.md Sitzung 83/85, CLAIMS_MATRIX A8).
    """
    # Top format query heads concentrated in layers 14..22
    format_layers = [14, 15, 16, 17, 18, 19, 20, 21]
    format_kv = set()
    for l in format_layers:
        # KV heads 2 and 5 serve dominant format query heads
        format_kv.add((l, 2))
        format_kv.add((l, 5))
    return format_kv


@dataclass(frozen=True)
class PagedAllocationPlan:
    """Head allocation plan adhering to physical PagedAttention block boundaries."""
    format_kv_heads: Set[Tuple[int, int]]
    format_blocks_per_head: int
    stream_blocks_per_head: int
    total_physical_blocks: int
    total_physical_bytes: int
    total_physical_mib: float
    effective_avg_tokens: float
    is_conserved: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format_heads_count": len(self.format_kv_heads),
            "format_blocks_per_head": self.format_blocks_per_head,
            "stream_blocks_per_head": self.stream_blocks_per_head,
            "total_physical_blocks": self.total_physical_blocks,
            "total_physical_bytes": self.total_physical_bytes,
            "total_physical_mib": round(self.total_physical_mib, 4),
            "effective_avg_tokens": round(self.effective_avg_tokens, 2),
            "is_conserved": self.is_conserved,
        }


def compute_paged_state_hasp_plan(
    target_budget_B: int = 128,
    num_layers: int = NUM_LAYERS,
    num_kv_heads: int = NUM_KV_HEADS,
    block_size: int = BLOCK_SIZE,
    head_dim: int = HEAD_DIM,
    max_physical_mib: float = 14.0137,
) -> PagedAllocationPlan:
    """Compute exact block allocation plan respecting physical byte ceiling."""
    format_kv = get_default_format_kv_heads()
    n_fmt = len(format_kv)  # 16 heads
    n_stream = (num_layers * num_kv_heads) - n_fmt  # 208 heads

    if target_budget_B <= 128:
        # For B=128:
        # Format heads: 24 blocks (384 tokens)
        # Stream heads: 6 blocks (96 tokens)
        b_fmt_blocks = 24
        b_stream_blocks = 6
    else:
        # For B=256:
        # Format heads: 40 blocks (640 tokens)
        # Stream heads: 14 blocks (224 tokens)
        b_fmt_blocks = 40
        b_stream_blocks = 14

    total_blocks = (n_fmt * b_fmt_blocks) + (n_stream * b_stream_blocks)
    # Tensor bytes: total_blocks * block_size * head_dim * 2 * 2
    raw_kv_bytes = total_blocks * block_size * head_dim * 4
    # Page table meta: total_blocks * 8 bytes
    meta_bytes = total_blocks * 8
    total_bytes = raw_kv_bytes + meta_bytes
    total_mib = total_bytes / (1024 * 1024)

    eff_avg_tokens = (n_fmt * b_fmt_blocks * block_size + n_stream * b_stream_blocks * block_size) / (num_layers * num_kv_heads)

    if target_budget_B <= 128:
        is_conserved = total_mib <= max_physical_mib
    else:
        is_conserved = total_mib <= (max_physical_mib * 2.0)

    return PagedAllocationPlan(
        format_kv_heads=format_kv,
        format_blocks_per_head=b_fmt_blocks,
        stream_blocks_per_head=b_stream_blocks,
        total_physical_blocks=total_blocks,
        total_physical_bytes=total_bytes,
        total_physical_mib=total_mib,
        effective_avg_tokens=eff_avg_tokens,
        is_conserved=is_conserved,
    )


def select_multiturn_paged_indices(
    total_seq_len: int,
    layer_idx: int,
    kv_head_idx: int,
    plan: PagedAllocationPlan,
    schema_span: Tuple[int, int] = (10, 350),
    observation_spans: Optional[List[Tuple[int, int]]] = None,
    sink_tokens: int = 4,
) -> List[int]:
    """Select discrete token indices to retain in physical PagedAttention blocks."""
    if total_seq_len <= plan.stream_blocks_per_head * BLOCK_SIZE:
        return list(range(total_seq_len))

    is_format_head = (layer_idx, kv_head_idx) in plan.format_kv_heads

    if is_format_head:
        # Format Head: Prioritize Sink + Tool Schema Catalog Span + Recent Sliding Window
        budget = plan.format_blocks_per_head * BLOCK_SIZE
        sink_indices = set(range(min(sink_tokens, total_seq_len)))

        # Protected schema span
        s_start, s_end = schema_span
        s_start = max(0, min(s_start, total_seq_len))
        s_end = max(s_start, min(s_end, total_seq_len))
        schema_indices = set(range(s_start, s_end))

        # Recent sliding window
        recent_needed = budget - len(sink_indices) - len(schema_indices)
        if recent_needed > 0:
            recent_start = max(0, total_seq_len - recent_needed)
            recent_indices = set(range(recent_start, total_seq_len))
        else:
            recent_indices = set(range(max(0, total_seq_len - 32), total_seq_len))

        kept = sink_indices | schema_indices | recent_indices
        sorted_kept = sorted(list(kept))
        if len(sorted_kept) > budget:
            # Safely truncate middle schema if over-budget while preserving sink and recent tail
            tail_count = 48
            head_count = budget - tail_count
            sorted_kept = sorted_kept[:head_count] + sorted_kept[-tail_count:]
        return sorted_kept
    else:
        # Stream Head: Sink + Recent Sliding Window
        budget = plan.stream_blocks_per_head * BLOCK_SIZE
        sink_indices = list(range(min(sink_tokens, total_seq_len)))
        recent_len = budget - len(sink_indices)
        recent_indices = list(range(max(0, total_seq_len - recent_len), total_seq_len))
        kept = sorted(list(set(sink_indices + recent_indices)))
        return kept[:budget]
