"""Static Interval Pinning KV-Cache Baseline.

P8 Stage 3: Simple, Physically Legal Preservation Baselines.
Stdlib-only, deterministic baseline implementing:
  1. Static Interval Pinning: Sink tokens (0..4) + Schema tokens (s_start..s_start+pinned) + Recent Tail.
  2. Block-level physical memory accounting under PagedAttention standard (C=16).
  3. Strict physical byte parity: M_KV(Pinning) <= M_KV(Uniform B=128).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_K_SINK = 4
DEFAULT_PINNED_SCHEMA_TOKENS = 60
DEFAULT_BLOCK_SIZE = 16
DEFAULT_HEAD_DIM = 128
DEFAULT_BYTES_PER_ELEM = 2  # BF16/FP16


@dataclass(frozen=True)
class PhysicalByteReport:
    """Accounting report for true physical KV cache bytes per P8_SPEC §2.2."""
    total_tokens_logical: int
    total_tokens_physical: int
    num_blocks: int
    block_size: int
    kv_bytes: int
    meta_bytes: int
    total_bytes: int
    total_kib: float
    total_mib: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_tokens_logical": self.total_tokens_logical,
            "total_tokens_physical": self.total_tokens_physical,
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "kv_bytes": self.kv_bytes,
            "meta_bytes": self.meta_bytes,
            "total_bytes": self.total_bytes,
            "total_kib": round(self.total_kib, 3),
            "total_mib": round(self.total_mib, 4),
        }


def compute_physical_kv_bytes(
    tokens_per_kv_head: Sequence[int],
    head_dim: int = DEFAULT_HEAD_DIM,
    b_dtype: int = DEFAULT_BYTES_PER_ELEM,
    block_size: int = DEFAULT_BLOCK_SIZE,
    meta_bytes_per_block: int = 8,
) -> PhysicalByteReport:
    """Calculate true physical VRAM bytes under block paging (C=16) per P8_SPEC §2.2.
    
    Formula:
      M_KV = 2 * b_dtype * sum_{l,g} d_head * ceil(|S_{l,g}| / C) * C + M_meta
    """
    total_logical = sum(tokens_per_kv_head)
    total_blocks = 0
    total_physical_tokens = 0

    for tok_count in tokens_per_kv_head:
        blocks = math.ceil(tok_count / float(block_size)) if tok_count > 0 else 0
        total_blocks += blocks
        total_physical_tokens += blocks * block_size

    # Key and Value caches both stored: factor of 2
    raw_kv_bytes = 2 * b_dtype * head_dim * total_physical_tokens
    meta_bytes = total_blocks * meta_bytes_per_block
    total_bytes = raw_kv_bytes + meta_bytes

    return PhysicalByteReport(
        total_tokens_logical=total_logical,
        total_tokens_physical=total_physical_tokens,
        num_blocks=total_blocks,
        block_size=block_size,
        kv_bytes=raw_kv_bytes,
        meta_bytes=meta_bytes,
        total_bytes=total_bytes,
        total_kib=total_bytes / 1024.0,
        total_mib=total_bytes / (1024.0 * 1024.0),
    )


def select_pinning_indices(
    seq_len: int,
    schema_span: Tuple[int, int],
    budget: int = 128,
    k_sink: int = DEFAULT_K_SINK,
    k_schema_pinned: int = DEFAULT_PINNED_SCHEMA_TOKENS,
) -> Tuple[int, ...]:
    """Generate ascending token indices kept by static interval pinning.
    
    Layout:
      1. Mandatory Sink tokens: [0..k_sink]
      2. Pinned Schema tokens: [schema_start .. min(schema_end, schema_start + k_schema_pinned)]
      3. Sliding tail window: fills remaining budget up to `budget`.
    
    Guarantees:
      len(indices) <= budget, always block-alignable.
    """
    if seq_len <= budget:
        return tuple(range(seq_len))

    kept: Set[int] = set()

    # 1. Mandatory Sink tokens
    sink_end = min(k_sink, seq_len)
    for i in range(sink_end):
        kept.add(i)

    # 2. Pinned Schema Interval
    s_start, s_end = schema_span
    s_pinned_end = min(s_end, s_start + k_schema_pinned)
    for i in range(s_start, s_pinned_end):
        if len(kept) < budget:
            kept.add(i)

    # 3. Recent Tail Window (local context)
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
