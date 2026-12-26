"""Full-schema constrained decoding for tool calls (Q1.0 / Q1.1).

What this adds over ``constrained.py`` (P8 baseline)
----------------------------------------------------
The P8 envelope processor forces ``<tool_call>`` + the tool *name*, but leaves
the argument body free text.  Here the argument body is constrained by the
**full JSON schema** of the candidate tools: only declared keys appear
(``forbid_extra=True``), every required key is present, and every value is a
type-conform / enum-exact literal.  Under this processor ``L4 == 100 %`` by
construction (unless the model leaves the legal path, in which case generation
ends at EOS and the failure is scored honestly).

Exact finite-language viability (why B3 uses typed enums)
---------------------------------------------------------
B3 properties are typed enums, so the set of legal argument bodies for each
tool is finite.  The processor precomputes every canonical body and the set of
all their prefixes; a token is allowed iff appending its text keeps the body in
that prefix set.  This is exact (no grammar approximation), O(1) per check, and
makes ``L4`` genuinely 100 % by construction.  A tool with a non-enum property
is rejected at construction time (fail-closed): the strict guarantee only
holds for the enum-constrained B3 schemas.

MaskRate logging
----------------
``step_suppressed_mass`` records ``1 - sum(probs[valid_token_ids])`` per step;
``mask_rate`` is their mean (rho_mask, docs/Q1_SPEC.md §2).

The processor subclasses the tested P8 ``ToolCallLogitsProcessor`` so the
envelope / name / tail state machine is reused byte-for-byte; only the
``free`` (argument body) state is replaced and the mask hook records the
suppressed mass.
"""

from __future__ import annotations

import itertools
import json
from typing import Dict, List, Optional, Sequence

from .constrained import (
    PREFIX_TEXT,
    ToolCallLogitsProcessor,
    _arguments_close,
    _vocab_texts,
)

__all__ = [
    "FullSchemaLogitsProcessor",
    "build_full_schema_processor",
    "canonical_argument_bodies",
    "is_viable_prefix",
    "simulate_schema_fsm",
]

_TYPED_FALLBACK = {
    "string": "x", "integer": 0, "number": 0.0, "boolean": False,
    "array": [], "object": {},
}


def _enum_of(spec: dict):
    """The finite enum values of a property, or None if not enum-constrained."""
    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        return enum
    return None


def canonical_argument_bodies(
    allowed_tools: Dict[str, dict], max_combos: int = 4096
) -> Dict[str, List[str]]:
    """Canonical JSON bodies (inner object, incl. closing ``}``) per tool.

    ``allowed_tools`` maps a tool name to its tool dict (with ``parameters``).
    Returns ``{name: [body, ...]}`` where bodies enumerate the enum cross
    product.  Raises ``ValueError`` for a non-enum property (fail-closed).
    """
    out: Dict[str, List[str]] = {}
    for name, tool in allowed_tools.items():
        props = tool.get("parameters", {}).get("properties", {})
        required = set(tool.get("parameters", {}).get("required", []))
        domains = []
        for key, spec in props.items():
            values = _enum_of(spec)
            if values is None:
                raise ValueError(
                    f"FullSchemaLogitsProcessor: property '{name}.{key}' has no "
                    "enum; strict schema guarantee requires enum-constrained "
                    "properties (B3 corpus design)"
                )
            domains.append(values)
        combos = 1
        for d in domains:
            combos *= len(d)
        if combos > max_combos:
            raise ValueError(f"tool {name}: {combos} enum combos exceed {max_combos}")
        bodies = []
        for combo in itertools.product(*domains):
            pairs = []
            for key, value in zip(props, combo):
                pairs.append(
                    json.dumps(key, ensure_ascii=False, separators=(",", ":"))
                    + ":"
                    + json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                )
            # NOTE: the forced PREFIX_TEXT already opens the arguments object
            # (``{"arguments": {``).  The body therefore starts with the first
            # key quote and ends with the closing brace.
            bodies.append(",".join(pairs) + "}")
        if required - set(props):
            raise ValueError(f"tool {name}: required keys missing from properties")
        out[name] = bodies
    return out


def is_viable_prefix(body: str, prefix_set) -> bool:
    """True iff ``body`` is a prefix of at least one canonical body."""
    return body in prefix_set


def _prefix_set(bodies: Sequence[str]) -> set:
    out = set()
    for body in bodies:
        for i in range(1, len(body) + 1):
            out.add(body[:i])
    return out


class FullSchemaLogitsProcessor(ToolCallLogitsProcessor):
    """Schema-directed decoder: full argument schema + enum-exact values.

    Parameters
    ----------
    tokenizer
        The measured model's tokenizer.
    allowed_tools
        ``{tool_name: tool_dict}`` -- the tools advertised in the prompt.
    strict_closing
        Force the tail and stop after the closed envelope (default True).
    max_tokens
        Hard generation cap.
    """

    def __init__(self, tokenizer, allowed_tools: Dict[str, dict], *,
                 strict_closing: bool = True, max_tokens: int = 96):
        super().__init__(
            tokenizer,
            tool_names=list(allowed_tools),
            max_tokens=max_tokens,
            forbid_extra=bool(strict_closing),
        )
        self.allowed_tools = dict(allowed_tools)
        self.by_body: Dict[str, List[str]] = canonical_argument_bodies(allowed_tools)
        self.all_bodies: List[str] = [
            body for bodies in self.by_body.values() for body in bodies
        ]
        self._prefix_set = _prefix_set(self.all_bodies)
        # prefilter vocabulary to characters that occur in some canonical body
        chars = set("".join(self.all_bodies))
        self._body_vocab = [
            idx for idx, text in self._vocab.items()
            if text and all(ch in chars for ch in text)
        ]
        self.step_suppressed_mass: List[float] = []

    @property
    def mask_rate(self) -> float:
        if not self.step_suppressed_mass:
            return 0.0
        return sum(self.step_suppressed_mass) / len(self.step_suppressed_mass)

    def reset(self) -> None:
        super().reset()
        self.step_suppressed_mass = []

    def _allowed_ids(self) -> set:
        if self.state == "free":
            body = self._text[len(PREFIX_TEXT):]
            out = set()
            for idx in self._body_vocab:
                if (body + self._vocab[idx]) in self._prefix_set:
                    out.add(idx)
            return out
        if self.state == "name":
            # D-Q1-3: the name must belong to a tool whose schema the emitted
            # argument body actually follows.  Without this coupling the union
            # prefix set permits sibling-A keys with sibling-B's name, which
            # is locally schema-INVALID and breaks the L4=100 % guarantee.
            body = self._text[len(PREFIX_TEXT):]
            close = _arguments_close(body)
            done = body[:close] if close else None
            if done is not None:
                compatible = [n for n, bodies in self.by_body.items()
                              if done in set(bodies)]
                original = self.tool_names
                self.tool_names = compatible
                try:
                    return super()._name_candidates()
                finally:
                    self.tool_names = original
        return super()._allowed_ids()

    def _mask(self, scores, allowed):
        # record the suppressed probability mass of this step (rho_mask)
        try:
            import torch
            probs = torch.softmax(scores.float(), dim=-1)
            width = int(probs.shape[-1])
            keep = sorted(i for i in allowed if 0 <= i < width)
            if keep:
                idx = torch.tensor(keep, dtype=torch.long, device=probs.device)
                mass = float(probs[..., idx].sum().item())
            else:
                mass = 0.0
            self.step_suppressed_mass.append(max(0.0, 1.0 - mass))
        except Exception:  # noqa: BLE001 - masking still works without torch
            pass
        return super()._mask(scores, allowed)


def build_full_schema_processor(
    tokenizer,
    allowed_tools: Dict[str, dict],
    *,
    strict_closing: bool = True,
    max_tokens: int = 96,
) -> FullSchemaLogitsProcessor:
    """Convenience constructor (mirrors ``build_tool_call_processor``)."""
    return FullSchemaLogitsProcessor(
        tokenizer, allowed_tools,
        strict_closing=strict_closing, max_tokens=max_tokens,
    )


def simulate_schema_fsm(
    allowed_tools: Dict[str, dict], tool_name: str, values: dict
) -> dict:
    """Pure-Python smoke test of the finite-language viability FSM.

    Walks the canonical body of ``values`` character by character through the
    prefix set and re-validates the final call with ``jsonschema``.  Used by
    ``check_q1_readiness.py --selftest`` (no tokenizer / torch required).
    """
    from ..jsonschema import validate_call

    by_body = canonical_argument_bodies(allowed_tools)
    prefix_set = _prefix_set(
        [b for bs in by_body.values() for b in bs]
    )
    props = allowed_tools[tool_name]["parameters"]["properties"]
    body = ",".join(
        json.dumps(k, separators=(",", ":")) + ":" + json.dumps(values[k], separators=(",", ":"))
        for k in props
    ) + "}"
    all_viable = all(is_viable_prefix(body[:i], prefix_set)
                     for i in range(1, len(body) + 1))
    final_in_set = body in set(by_body[tool_name])
    ok, reason = validate_call(
        {"name": tool_name, "arguments": values},
        allowed_tools[tool_name]["parameters"], forbid_extra=True,
    )
    return {
        "n_steps": len(body),
        "all_viable": all_viable,
        "final_body_in_language": final_in_set,
        "schema_valid": ok,
        "reason": reason,
    }
