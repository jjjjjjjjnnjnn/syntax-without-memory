"""State-HASP: Dynamic Phase-Aware KV-Cache Eviction Policy.

P7 HASP Phase 2 (Dynamic Phase Transitions & Multi-Turn Anti-Hallucination).
Mathematical Formulation per docs/P7_HASP_SPEC.md §1.4:
--------------------------------------------------------
In multi-turn ReAct loops, autoregressive decoding passes through distinct phases:
  s(t) in {ADDRESSING, PARAM_PARSING, OBSERVATION}

1. Addressing Phase (s(t) = ADDRESSING):
   Detected tool trigger delimiter (e.g. '<tool_call>', '[TOOL_CALLS]').
   Format Heads receive maximum budget B_fmt = B_max to resolve function identity
   against the tool catalog, preventing Verb-Hallucination ('reserve', 'calibrate').
   Streaming heads compress to minimal window W_min.

2. Parameter Parsing Phase (s(t) = PARAM_PARSING):
   Generating JSON key-value arguments.
   Retrieval heads receive high budget B_ret = B_high to bind argument values from query;
   Format heads receive B_mid to maintain JSON syntax closure.

3. Observation Phase (s(t) = OBSERVATION):
   Ingesting multi-turn environment feedback.
   All heads return to balanced baseline (B_base, W_base).

Mathematical Invariant (GATE 2):
  For every single decoding step t:
    (1 / H_total) * sum_{h=1}^{H_total} B_h(t) <= B_target (e.g. 128.0)
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple


class DecoderPhase(enum.Enum):
    """Semantic decoding phases for tool-calling agents."""
    ADDRESSING = "addressing"        # Triggered tool call, emitting function name
    PARAM_PARSING = "param_parsing"  # Emitting arguments / JSON body
    OBSERVATION = "observation"      # Processing external environment feedback


@dataclass(frozen=True)
class DynamicAllocationStep:
    """Head allocation snapshot for a single decoding step t."""
    step: int
    phase: DecoderPhase
    format_budget: int
    retrieval_budget: int
    stream_budget: int
    total_tokens_allocated: int
    total_heads: int
    effective_avg_budget: float
    target_budget: float
    budget_conserved: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "phase": self.phase.value,
            "format_budget": self.format_budget,
            "retrieval_budget": self.retrieval_budget,
            "stream_budget": self.stream_budget,
            "total_tokens_allocated": self.total_tokens_allocated,
            "total_heads": self.total_heads,
            "effective_avg_budget": self.effective_avg_budget,
            "target_budget": self.target_budget,
            "budget_conserved": self.budget_conserved,
        }


class StateHASPScheduler:
    """Dynamic phase-aware KV-cache budget scheduler ensuring strict conservation."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        format_kv_heads: Set[Tuple[int, int]],
        retrieval_kv_heads: Optional[Set[Tuple[int, int]]] = None,
        target_avg_budget: float = 128.0,
        min_stream_window: int = 16,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.total_heads = num_layers * num_kv_heads
        self.format_kv_heads = set(format_kv_heads)
        self.retrieval_kv_heads = set(retrieval_kv_heads or set()) - self.format_kv_heads
        self.target_avg_budget = float(target_avg_budget)
        self.min_stream_window = max(4, min_stream_window)

        self.num_fmt = len(self.format_kv_heads)
        self.num_ret = len(self.retrieval_kv_heads)
        self.num_stream = max(1, self.total_heads - self.num_fmt - self.num_ret)

        self.current_step = 0
        self.current_phase = DecoderPhase.OBSERVATION

    def detect_phase_from_tokens(self, generated_tokens: List[str]) -> DecoderPhase:
        """Infer decoding phase from recent token sequence heuristics."""
        if not generated_tokens:
            return DecoderPhase.OBSERVATION

        tail_text = "".join(generated_tokens[-15:])

        # Addressing triggers
        if any(trig in tail_text for trig in ["<tool_call>", "[TOOL_CALLS]", "call:", '{"name":']):
            if "arguments" in tail_text or '"parameters"' in tail_text or "{" in tail_text[tail_text.rfind("name"):]:
                return DecoderPhase.PARAM_PARSING
            return DecoderPhase.ADDRESSING

        # Param parsing triggers
        if "{" in tail_text and "}" not in tail_text[tail_text.rfind("{"): ]:
            return DecoderPhase.PARAM_PARSING

        # Multi-turn observation triggers
        if any(obs in tail_text for obs in ["<tool_response>", "[TOOL_RESULTS]", "Observation:"]):
            return DecoderPhase.OBSERVATION

        return self.current_phase

    def step(self, phase: Optional[DecoderPhase] = None) -> DynamicAllocationStep:
        """Advance one decode step, compute phase budgets, and enforce conservation."""
        if phase is not None:
            self.current_phase = phase

        max_allowed_total = int(self.total_heads * self.target_avg_budget)

        if self.current_phase == DecoderPhase.ADDRESSING:
            # Addressing: Prioritize Format Heads to resolve function from Schema
            b_stream = self.min_stream_window
            b_ret = self.min_stream_window + 8
            used_other = (self.num_stream * b_stream) + (self.num_ret * b_ret)
            avail_for_fmt = max_allowed_total - used_other
            b_fmt = max(b_stream, avail_for_fmt // max(1, self.num_fmt))
        elif self.current_phase == DecoderPhase.PARAM_PARSING:
            # Param parsing: High retrieval budget for extracting query entities
            b_stream = self.min_stream_window
            b_fmt = max(b_stream, int(self.target_avg_budget * 1.5))
            used_other = (self.num_stream * b_stream) + (self.num_fmt * b_fmt)
            avail_for_ret = max_allowed_total - used_other
            b_ret = max(b_stream, avail_for_ret // max(1, self.num_ret))
        else:
            # Observation: Balanced distribution
            b_fmt = int(self.target_avg_budget)
            b_ret = int(self.target_avg_budget)
            used_other = (self.num_fmt * b_fmt) + (self.num_ret * b_ret)
            avail_for_stream = max_allowed_total - used_other
            b_stream = max(self.min_stream_window, avail_for_stream // self.num_stream)

        # Enforce strict conservation down to single token
        total_tokens = (self.num_fmt * b_fmt) + (self.num_ret * b_ret) + (self.num_stream * b_stream)
        if total_tokens > max_allowed_total:
            excess = total_tokens - max_allowed_total
            reduction_per_stream = (excess + self.num_stream - 1) // self.num_stream
            b_stream = max(4, b_stream - reduction_per_stream)
            total_tokens = (self.num_fmt * b_fmt) + (self.num_ret * b_ret) + (self.num_stream * b_stream)

            # If still excess, adjust b_fmt
            if total_tokens > max_allowed_total:
                excess = total_tokens - max_allowed_total
                reduction_per_fmt = (excess + self.num_fmt - 1) // max(1, self.num_fmt)
                b_fmt = max(4, b_fmt - reduction_per_fmt)
                total_tokens = (self.num_fmt * b_fmt) + (self.num_ret * b_ret) + (self.num_stream * b_stream)

        eff_avg = total_tokens / self.total_heads
        is_conserved = eff_avg <= (self.target_avg_budget + 1e-6)

        alloc = DynamicAllocationStep(
            step=self.current_step,
            phase=self.current_phase,
            format_budget=b_fmt,
            retrieval_budget=b_ret,
            stream_budget=b_stream,
            total_tokens_allocated=total_tokens,
            total_heads=self.total_heads,
            effective_avg_budget=eff_avg,
            target_budget=self.target_avg_budget,
            budget_conserved=is_conserved,
        )

        self.current_step += 1
        return alloc

    def get_head_budget(self, layer_idx: int, kv_head_idx: int, alloc: DynamicAllocationStep) -> int:
        """Query budget allocated to a specific KV head at the current step."""
        pair = (layer_idx, kv_head_idx)
        if pair in self.format_kv_heads:
            return alloc.format_budget
        if pair in self.retrieval_kv_heads:
            return alloc.retrieval_budget
        return alloc.stream_budget
