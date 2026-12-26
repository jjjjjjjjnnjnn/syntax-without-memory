"""Tropical Schema FSM v3 (WS-3: Arbitrary k>5 Bitmask DP, Bounded $defs/$ref, Incremental Deltas, Padded-Vocab Guard & JF vs GaaD Mode Toggle).

Clean-room additive upgrade over ``tropical_fsm_v2.py`` (zero edits to
``tropical_fsm_v2.py``, ``tropical_fsm.py``, or ``q1_pins.json``).
Pure Python standard-library compatible at module import time and during
``--selftest`` (``torch`` is only imported lazily if a ``torch.Tensor`` is
passed to logits masking).

Key capabilities:
1. **Exact ``visited_mask`` bitmask DP for arbitrary ``k > 5`` keys (tested up to ``k=16``):**
   Each JSON object schema (top-level and nested) compiles once into a single
   shared key-character trie with per-node ``reach_mask`` in ``O(sum |key|)``
   time, evaluating runtime key permutations lazily via ``trie_reach_mask[nid]
   & ~visited_mask`` with exact admissible tropical ``min_chars_to_close``
   bounds (eliminating both the ``2^k`` upfront blowup and the linear-order
   ``k > 5`` limitation of v2).
2. **Bounded acyclic ``$defs`` / ``definitions`` / ``$ref`` resolution:**
   Resolves local JSON Pointers (including diamond DAG reuse and ``anyOf`` /
   ``oneOf`` unions) with strict cycle detection (``SchemaCycleError``),
   fail-closed recursion/reference depth caps (``SchemaDepthError``), and
   external/missing pointer rejection (``SchemaResolutionError``).
3. **Incremental delta-update state transitions & epoch stack:**
   - Per-tool schema compilation caching + ``delta_update_catalog`` /
     ``rewind_catalog_epoch`` avoid full FSM rebuilds on multi-turn catalog
     updates while remaining bit-identical to cold rebuilds.
   - Prefix decoding ``delta_advance`` / ``rewind_to_epoch`` maintain a
     prefix/catalog epoch stack for O(|delta|) updates and O(1) rollbacks.
4. **Explicit padded-vocab tail-zeroing guard (``[vocab_size_tok, padded_vocab_size)``):**
   Enforces zeroed bits in packed ``uint32`` masks and ``-inf`` logits / ``0.0``
   probabilities across all padding slots ``>= vocab_size_tok``.
5. **Mode toggle comparing ``bit_exact_jump_forward`` vs ``text_forced_gaad_mode``:**
   Explicit ablation hook contrasting zero-shift ``len(allowed_tokens) == 1``
   jump-forward (``KL = 0.0, TV = 0.0``) against out-degree-1 grammar-text
   forcing (which records BPE-split forcing events and nonzero KL/TV shift).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import itertools
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from src.kv.decoding.constrained import PREFIX_TEXT, TAIL_BODY, _vocab_texts
from src.kv.decoding.tropical_fsm import (
    INF,
    _CLS_DIGIT,
    _CLS_HEX,
    _CLS_NZDIGIT,
    _CLS_STR_SAFE,
    _CLS_WS,
    _DIGITS,
    _ESC_SIMPLE,
    _HEX_CHARS,
    _NZ_DIGITS,
    _WHITESPACE,
    _eos_ids,
    _is_str_safe,
    _match_class,
)
from src.kv.decoding.tropical_fsm_v2 import (
    _build_vocab_index_v2,
    _collect_schema_literals,
    _effective_closing_max_tok_len,
    min_steps_to_close_bfs,
)

__all__ = [
    "INF",
    "DECODING_MODES",
    "SchemaResolutionError",
    "SchemaCycleError",
    "SchemaDepthError",
    "resolve_schema_refs",
    "build_packed_vocab_bitmask",
    "apply_padded_mask_list",
    "ToolSchemaDFAV3",
    "TropicalSchemaLogitsProcessorV3",
    "build_tropical_schema_processor_v3",
    "benchmark_tropical_v3",
    "run_selftest",
    "main",
]

DECODING_MODES: Tuple[str, ...] = ("bit_exact_jump_forward", "text_forced_gaad_mode")


class SchemaResolutionError(ValueError):
    """Fail-closed error when resolving JSON Schema ``$defs`` / ``$ref`` pointers."""


class SchemaCycleError(SchemaResolutionError):
    """Raised when a cyclic ``$ref`` chain is encountered."""


class SchemaDepthError(SchemaResolutionError):
    """Raised when ``$ref`` or structural schema nesting exceeds bounded caps."""


def _unescape_json_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _lookup_json_pointer(root: Any, pointer: str) -> Any:
    if pointer == "#":
        return root
    if not pointer.startswith("#/"):
        raise SchemaResolutionError(
            f"Unsupported or non-local JSON Schema $ref {pointer!r}; fail-closed"
        )
    cur = root
    for raw_part in pointer[2:].split("/"):
        part = _unescape_json_pointer_token(raw_part)
        if isinstance(cur, Mapping):
            if part not in cur:
                raise SchemaResolutionError(f"Unresolved $ref pointer {pointer!r} at {part!r}")
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            try:
                idx = int(part)
            except ValueError as exc:
                raise SchemaResolutionError(
                    f"Non-integer list index {part!r} in $ref {pointer!r}"
                ) from exc
            if idx < 0 or idx >= len(cur):
                raise SchemaResolutionError(
                    f"List index {idx} out of range in $ref {pointer!r}"
                )
            cur = cur[idx]
        else:
            raise SchemaResolutionError(
                f"Cannot traverse into {type(cur).__name__} for $ref {pointer!r}"
            )
    return cur


def resolve_schema_refs(
    schema: Mapping[str, Any],
    *,
    max_ref_depth: int = 8,
    max_schema_depth: int = 16,
) -> dict:
    """Resolve local ``$defs`` / ``definitions`` / ``$ref`` with cycle & depth fail-closed guards.

    Diamond DAGs (multiple properties referencing the same ``$defs`` entry) are
    acyclic and succeed; active-path cycles (``A -> A`` or ``A -> B -> A``)
    raise ``SchemaCycleError``; chains exceeding ``max_ref_depth`` or
    ``max_schema_depth`` raise ``SchemaDepthError``.
    """
    if not isinstance(schema, Mapping):
        raise SchemaResolutionError(f"Schema root must be mapping, got {type(schema).__name__}")
    if int(max_ref_depth) < 0 or int(max_schema_depth) < 1:
        raise ValueError("max_ref_depth must be >= 0 and max_schema_depth >= 1")

    root = dict(schema)

    def _resolve_node(
        node: Any,
        *,
        active_refs: FrozenSet[str],
        ref_depth: int,
        struct_depth: int,
    ) -> Any:
        if struct_depth > max_schema_depth:
            raise SchemaDepthError(
                f"Schema structural depth {struct_depth} exceeds cap {max_schema_depth}"
            )
        if isinstance(node, list):
            return [
                _resolve_node(
                    item,
                    active_refs=active_refs,
                    ref_depth=ref_depth,
                    struct_depth=struct_depth + 1,
                )
                for item in node
            ]
        if not isinstance(node, Mapping):
            return node

        if "$ref" in node:
            ref_val = node["$ref"]
            if not isinstance(ref_val, str) or not ref_val:
                raise SchemaResolutionError(f"Invalid $ref value {ref_val!r}")
            if ref_val in active_refs:
                raise SchemaCycleError(f"Cyclic $ref detected: {ref_val!r}")
            next_ref_depth = ref_depth + 1
            if next_ref_depth > max_ref_depth:
                raise SchemaDepthError(
                    f"$ref expansion depth {next_ref_depth} exceeds cap {max_ref_depth}"
                )
            target = _lookup_json_pointer(root, ref_val)
            if not isinstance(target, Mapping):
                raise SchemaResolutionError(
                    f"$ref target {ref_val!r} must be a schema object, got {type(target).__name__}"
                )
            resolved_target = _resolve_node(
                target,
                active_refs=active_refs | frozenset((ref_val,)),
                ref_depth=next_ref_depth,
                struct_depth=struct_depth + 1,
            )
            merged = dict(resolved_target)
            for k, v in node.items():
                if k in ("$ref", "$defs", "definitions"):
                    continue
                merged[k] = _resolve_node(
                    v,
                    active_refs=active_refs,
                    ref_depth=ref_depth,
                    struct_depth=struct_depth + 1,
                )
            return merged

        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "definitions"):
                continue
            if k == "properties" and isinstance(v, Mapping):
                out[k] = {
                    str(pk): _resolve_node(
                        pv,
                        active_refs=active_refs,
                        ref_depth=ref_depth,
                        struct_depth=struct_depth + 1,
                    )
                    for pk, pv in v.items()
                }
            elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                out[k] = [
                    _resolve_node(
                        sub,
                        active_refs=active_refs,
                        ref_depth=ref_depth,
                        struct_depth=struct_depth + 1,
                    )
                    for sub in v
                ]
            elif k == "items" and isinstance(v, Mapping):
                out[k] = _resolve_node(
                    v,
                    active_refs=active_refs,
                    ref_depth=ref_depth,
                    struct_depth=struct_depth + 1,
                )
            else:
                out[k] = v
        return out

    resolved = _resolve_node(
        root, active_refs=frozenset(), ref_depth=0, struct_depth=0
    )
    if not isinstance(resolved, dict):
        raise SchemaResolutionError("Resolved schema root must be a dict")
    return resolved


class _PrimValueDFA:
    """Compact static character DFA for a primitive JSON value (str/int/num/bool/null/enum)."""

    def __init__(self, spec_key: str, builder_fn: Callable[["_PrimValueDFA"], None]) -> None:
        self.spec_key = spec_key
        self.exact: List[Dict[str, int]] = []
        self.classes: List[List[Tuple[str, int]]] = []
        self.is_str_body: List[bool] = []
        self.is_accept: List[bool] = []
        self._adj_list: List[List[int]] = []

        self.start_state = self._new_state()
        builder_fn(self)
        accept_states = [sid for sid, ok in enumerate(self.is_accept) if ok]
        if not accept_states:
            raise ValueError(f"Primitive DFA {spec_key} has no accept state")
        self.accept_states: FrozenSet[int] = frozenset(accept_states)
        self.min_to_accept: List[int] = min_steps_to_close_bfs(self._adj_list, accept_states)
        self.min_len: int = self.min_to_accept[self.start_state]
        if self.min_len >= INF:
            raise ValueError(f"Primitive DFA {spec_key} cannot reach accept")
        self._first_chars_hint: Optional[FrozenSet[str]] = self._compute_first_hint(self.start_state)

    def _new_state(self, *, str_body: bool = False, accept: bool = False) -> int:
        sid = len(self.exact)
        self.exact.append({})
        self.classes.append([])
        self.is_str_body.append(str_body)
        self.is_accept.append(accept)
        self._adj_list.append([])
        return sid

    def add_exact(self, u: int, ch: str, v: int) -> None:
        if ch in self.exact[u] and self.exact[u][ch] != v:
            raise ValueError(f"non-deterministic char {ch!r} at prim state {u}")
        self.exact[u][ch] = v
        if u != v:
            self._adj_list[u].append(v)

    def add_class(self, u: int, cls_name: str, v: int) -> None:
        self.classes[u].append((cls_name, v))
        if u != v:
            self._adj_list[u].append(v)

    def step_char(self, state: int, ch: str) -> Optional[int]:
        nxt = self.exact[state].get(ch)
        if nxt is not None:
            return nxt
        for cls_name, dst in self.classes[state]:
            if _match_class(cls_name, ch):
                return dst
        return None

    def _compute_first_hint(self, state: int) -> Optional[FrozenSet[str]]:
        chars = set(self.exact[state].keys())
        for cls_name, _ in self.classes[state]:
            if cls_name == _CLS_STR_SAFE:
                return None
            if cls_name == _CLS_WS:
                chars.update(_WHITESPACE)
            elif cls_name == _CLS_DIGIT:
                chars.update(_DIGITS)
            elif cls_name == _CLS_NZDIGIT:
                chars.update(_NZ_DIGITS)
            elif cls_name == _CLS_HEX:
                chars.update(_HEX_CHARS)
        return frozenset(chars)

    def first_chars_hint(self) -> Optional[FrozenSet[str]]:
        return self._first_chars_hint


def _build_literal_prim_dfa(literals: Sequence[str], tag: str) -> _PrimValueDFA:
    def _build(d: _PrimValueDFA) -> None:
        for lit in literals:
            if not lit:
                continue
            cur = d.start_state
            for ch in lit:
                nxt = d.exact[cur].get(ch)
                if nxt is None:
                    nxt = d._new_state()
                    d.add_exact(cur, ch, nxt)
                cur = nxt
            d.is_accept[cur] = True

    return _PrimValueDFA(tag, _build)


def _build_string_prim_dfa() -> _PrimValueDFA:
    def _build(d: _PrimValueDFA) -> None:
        open_q = d.start_state
        body = d._new_state(str_body=True)
        esc = d._new_state()
        u1 = d._new_state()
        u2 = d._new_state()
        u3 = d._new_state()
        u4 = d._new_state()
        close_q = d._new_state(accept=True)
        d.add_exact(open_q, '"', body)
        d.add_class(body, _CLS_STR_SAFE, body)
        d.add_exact(body, "\\", esc)
        for ch in _ESC_SIMPLE:
            d.add_exact(esc, ch, body)
        d.add_exact(esc, "u", u1)
        for src, dst in ((u1, u2), (u2, u3), (u3, u4), (u4, body)):
            d.add_class(src, _CLS_HEX, dst)
        d.add_exact(body, '"', close_q)

    return _PrimValueDFA("string", _build)


def _build_integer_prim_dfa() -> _PrimValueDFA:
    def _build(d: _PrimValueDFA) -> None:
        sign = d._new_state()
        zero = d._new_state(accept=True)
        dig = d._new_state(accept=True)
        d.add_exact(d.start_state, "-", sign)
        d.add_exact(d.start_state, "0", zero)
        d.add_class(d.start_state, _CLS_NZDIGIT, dig)
        d.add_exact(sign, "0", zero)
        d.add_class(sign, _CLS_NZDIGIT, dig)
        d.add_class(dig, _CLS_DIGIT, dig)

    return _PrimValueDFA("integer", _build)


def _build_number_prim_dfa() -> _PrimValueDFA:
    def _build(d: _PrimValueDFA) -> None:
        sign = d._new_state()
        zero = d._new_state(accept=True)
        int_d = d._new_state(accept=True)
        dot = d._new_state()
        frac = d._new_state(accept=True)
        exp = d._new_state()
        exp_sign = d._new_state()
        exp_d = d._new_state(accept=True)
        d.add_exact(d.start_state, "-", sign)
        d.add_exact(d.start_state, "0", zero)
        d.add_class(d.start_state, _CLS_NZDIGIT, int_d)
        d.add_exact(sign, "0", zero)
        d.add_class(sign, _CLS_NZDIGIT, int_d)
        d.add_class(int_d, _CLS_DIGIT, int_d)
        for src in (zero, int_d):
            d.add_exact(src, ".", dot)
            d.add_exact(src, "e", exp)
            d.add_exact(src, "E", exp)
        d.add_class(dot, _CLS_DIGIT, frac)
        d.add_class(frac, _CLS_DIGIT, frac)
        d.add_exact(frac, "e", exp)
        d.add_exact(frac, "E", exp)
        d.add_exact(exp, "+", exp_sign)
        d.add_exact(exp, "-", exp_sign)
        d.add_class(exp, _CLS_DIGIT, exp_d)
        d.add_class(exp_sign, _CLS_DIGIT, exp_d)
        d.add_class(exp_d, _CLS_DIGIT, exp_d)

    return _PrimValueDFA("number", _build)


_PRIM_BOOL = _build_literal_prim_dfa(("true", "false"), "boolean")
_PRIM_NULL = _build_literal_prim_dfa(("null",), "null")
_PRIM_STR = _build_string_prim_dfa()
_PRIM_INT = _build_integer_prim_dfa()
_PRIM_NUM = _build_number_prim_dfa()


class _ObjectSchemaTemplate:
    """Static O(sum |key|) object schema template enabling arbitrary-k visited_mask DP."""

    __slots__ = (
        "obj_id",
        "prop_names",
        "prop_val_specs",
        "req_mask",
        "full_mask",
        "trie_edges",
        "trie_reach_mask",
        "trie_terminal_key",
        "trie_depth",
        "min_val_chars",
        "min_entry_chars",
        "min_obj_chars",
    )

    def __init__(
        self,
        obj_id: int,
        prop_names: Tuple[str, ...],
        prop_val_specs: Tuple[tuple, ...],
        req_mask: int,
        min_val_chars: Tuple[int, ...],
    ) -> None:
        self.obj_id = int(obj_id)
        self.prop_names = prop_names
        self.prop_val_specs = prop_val_specs
        self.req_mask = int(req_mask)
        k = len(prop_names)
        self.full_mask = (1 << k) - 1
        self.min_val_chars = min_val_chars

        self.trie_edges: List[Dict[str, int]] = [{}]
        self.trie_reach_mask: List[int] = [0]
        self.trie_terminal_key: List[Optional[int]] = [None]
        self.trie_depth: List[int] = [0]

        entry_lens: List[int] = []
        for idx, pname in enumerate(prop_names):
            lit_body = json.dumps(pname, ensure_ascii=False, allow_nan=False)[1:]
            bit = 1 << idx
            cur = 0
            self.trie_reach_mask[0] |= bit
            for ch in lit_body:
                nxt = self.trie_edges[cur].get(ch)
                if nxt is None:
                    nxt = len(self.trie_edges)
                    self.trie_edges.append({})
                    self.trie_reach_mask.append(0)
                    self.trie_terminal_key.append(None)
                    self.trie_depth.append(self.trie_depth[cur] + 1)
                    self.trie_edges[cur][ch] = nxt
                cur = nxt
                self.trie_reach_mask[cur] |= bit
            if self.trie_terminal_key[cur] is not None:
                raise ValueError(f"Duplicate serialized JSON key {pname!r}")
            self.trie_terminal_key[cur] = idx
            # 1 (opening '"') + len(lit_body) + 1 (':') + min_val_chars[idx]
            entry_lens.append(1 + len(lit_body) + 1 + min_val_chars[idx])

        self.min_entry_chars = tuple(entry_lens)
        if self.req_mask == 0:
            self.min_obj_chars = 2  # "{}"
        else:
            req_sum = 0
            m = self.req_mask
            while m:
                lsb = m & -m
                r = lsb.bit_length() - 1
                req_sum += 1 + entry_lens[r]
                m ^= lsb
            # '{' + req_sum (includes commas & closing '}')
            self.min_obj_chars = 1 + req_sum


class _ArraySchemaTemplate:
    __slots__ = ("arr_id", "item_spec", "min_items", "max_items", "min_item_chars", "min_arr_chars")

    def __init__(
        self,
        arr_id: int,
        item_spec: tuple,
        min_items: int,
        max_items: Optional[int],
        min_item_chars: int,
    ) -> None:
        self.arr_id = int(arr_id)
        self.item_spec = item_spec
        self.min_items = max(0, int(min_items))
        self.max_items = int(max_items) if max_items is not None else None
        self.min_item_chars = int(min_item_chars)
        if self.min_items == 0:
            self.min_arr_chars = 2
        else:
            self.min_arr_chars = 2 + self.min_items * self.min_item_chars + (self.min_items - 1)


class _SingleToolCompiledV3:
    """Compiled single-tool schema artifacts (reusable across catalog epochs)."""

    def __init__(
        self,
        tool: Mapping[str, Any],
        *,
        max_ref_depth: int = 8,
        max_schema_depth: int = 16,
    ) -> None:
        self.name = str(tool["name"])
        if int(max_schema_depth) < 1:
            raise ValueError(f"max_schema_depth must be >= 1, got {max_schema_depth}")
        self.max_schema_depth = int(max_schema_depth)
        raw_params = tool.get("parameters")
        if raw_params is None:
            raw_params = {"type": "object", "properties": {}}
        self.resolved_params = resolve_schema_refs(
            raw_params,
            max_ref_depth=max_ref_depth,
            max_schema_depth=max_schema_depth,
        )
        sig_payload = json.dumps(
            {"name": self.name, "parameters": self.resolved_params},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.schema_sha256 = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
        self.min_tail_len = len(',"name":"') + len(self.name) + len(TAIL_BODY)

        self.prim_dfas: List[_PrimValueDFA] = [_PRIM_BOOL, _PRIM_NULL, _PRIM_STR, _PRIM_INT, _PRIM_NUM]
        self._enum_cache: Dict[Tuple[str, ...], int] = {}
        self.obj_templates: List[_ObjectSchemaTemplate] = []
        self.arr_templates: List[_ArraySchemaTemplate] = []
        self.root_obj_id, self.min_body_chars = self._compile_object(self.resolved_params, depth=0)
        # Body inside outer '{' starts after '{', so min_to_close from root obj_start is min_body_chars - 1.
        self.min_to_close = max(1, self.min_body_chars - 1)

    def _compile_val_spec(self, spec: Mapping[str, Any], *, depth: int) -> Tuple[tuple, int]:
        if depth > self.max_schema_depth:
            raise SchemaDepthError(
                f"tool {self.name}: schema nesting depth {depth} exceeds max_schema_depth={self.max_schema_depth}"
            )
        any_of = spec.get("anyOf") or spec.get("oneOf")
        if isinstance(any_of, list) and any_of:
            variants: List[tuple] = []
            min_u = INF
            for sub in any_of:
                if isinstance(sub, Mapping):
                    vs, mc = self._compile_val_spec(sub, depth=depth)
                    variants.append(vs)
                    if mc < min_u:
                        min_u = mc
            if not variants:
                raise ValueError(f"tool {self.name}: empty anyOf/oneOf")
            return ("union", tuple(variants)), min_u

        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            lits = tuple(
                json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False) for v in enum
            )
            pid = self._enum_cache.get(lits)
            if pid is None:
                pid = len(self.prim_dfas)
                self.prim_dfas.append(_build_literal_prim_dfa(lits, f"enum:{pid}"))
                self._enum_cache[lits] = pid
            return ("prim", pid), self.prim_dfas[pid].min_len

        declared = spec.get("type")
        if isinstance(declared, (list, tuple)):
            if not declared:
                declared = "string"
            elif len(declared) == 1:
                declared = declared[0]
            else:
                variants = []
                min_u = INF
                for sub_t in declared:
                    sub_spec = dict(spec)
                    sub_spec["type"] = sub_t
                    vs, mc = self._compile_val_spec(sub_spec, depth=depth)
                    variants.append(vs)
                    if mc < min_u:
                        min_u = mc
                return ("union", tuple(variants)), min_u

        if declared == "boolean":
            return ("prim", 0), _PRIM_BOOL.min_len
        if declared == "null":
            return ("prim", 1), _PRIM_NULL.min_len
        if declared == "string" or declared is None:
            return ("prim", 2), _PRIM_STR.min_len
        if declared == "integer":
            return ("prim", 3), _PRIM_INT.min_len
        if declared == "number":
            return ("prim", 4), _PRIM_NUM.min_len
        if declared == "object":
            oid, min_o = self._compile_object(spec, depth=depth)
            return ("obj", oid), min_o
        if declared == "array":
            item_spec = spec.get("items")
            if isinstance(item_spec, Mapping):
                item_vs, item_min = self._compile_val_spec(item_spec, depth=depth + 1)
            else:
                item_vs, item_min = ("prim", 2), _PRIM_STR.min_len
            min_items = int(spec.get("minItems", 0) or 0)
            raw_max_i = spec.get("maxItems")
            max_items = int(raw_max_i) if raw_max_i is not None else None
            aid = len(self.arr_templates)
            arr_tpl = _ArraySchemaTemplate(aid, item_vs, min_items, max_items, item_min)
            self.arr_templates.append(arr_tpl)
            return ("arr", aid), arr_tpl.min_arr_chars

        raise ValueError(f"tool {self.name}: unsupported schema type {declared!r}")

    def _compile_object(self, spec: Mapping[str, Any], *, depth: int) -> Tuple[int, int]:
        if depth > self.max_schema_depth:
            raise SchemaDepthError(
                f"tool {self.name}: schema nesting depth {depth} exceeds max_schema_depth={self.max_schema_depth}"
            )
        props = dict(spec.get("properties") or {})
        prop_names = tuple(str(k) for k in props.keys())
        required = set(spec.get("required") or [])
        if required - set(prop_names):
            missing = sorted(required - set(prop_names))
            raise ValueError(f"tool {self.name}: required keys missing from properties: {missing}")
        req_mask = 0
        for idx, pname in enumerate(prop_names):
            if pname in required:
                req_mask |= 1 << idx

        val_specs: List[tuple] = []
        min_vals: List[int] = []
        for pname in prop_names:
            vs, mc = self._compile_val_spec(props[pname], depth=depth + 1)
            val_specs.append(vs)
            min_vals.append(mc)

        oid = len(self.obj_templates)
        tpl = _ObjectSchemaTemplate(oid, prop_names, tuple(val_specs), req_mask, tuple(min_vals))
        self.obj_templates.append(tpl)
        return oid, tpl.min_obj_chars

    def frame_min_chars(self, frame: tuple) -> int:
        kind = frame[0]
        if kind == "obj":
            _, oid, visited_mask, phase, sub = frame
            tpl = self.obj_templates[oid]
            missing_req = tpl.req_mask & ~visited_mask
            req_sum = 0
            m = missing_req
            while m:
                lsb = m & -m
                r = lsb.bit_length() - 1
                req_sum += 1 + tpl.min_entry_chars[r]
                m ^= lsb

            if phase == "obj_start":
                return 1 if missing_req == 0 else req_sum
            if phase == "after_comma":
                if missing_req != 0:
                    return req_sum
                unvis = tpl.full_mask & ~visited_mask
                if unvis == 0:
                    return INF
                best_opt = INF
                u = unvis
                while u:
                    lsb = u & -u
                    j = lsb.bit_length() - 1
                    if tpl.min_entry_chars[j] < best_opt:
                        best_opt = tpl.min_entry_chars[j]
                    u ^= lsb
                return best_opt + 1
            if phase in ("post_val", "post_val_wait"):
                return req_sum + 1
            if phase == "colon_ws":
                j = sub
                return 1 + tpl.min_val_chars[j] + req_sum + 1
            if phase == "val_ws":
                j = sub
                return tpl.min_val_chars[j] + req_sum + 1
            if phase == "key_trie":
                nid = sub
                cands = tpl.trie_reach_mask[nid] & ~visited_mask
                if cands == 0:
                    return INF
                depth = tpl.trie_depth[nid]
                best = INF
                c = cands
                while c:
                    lsb = c & -c
                    j = lsb.bit_length() - 1
                    rem_this = tpl.min_entry_chars[j] - 1 - depth
                    rem_other = req_sum - (
                        (1 + tpl.min_entry_chars[j]) if (missing_req & (1 << j)) else 0
                    )
                    cand_tot = rem_this + rem_other + 1
                    if cand_tot < best:
                        best = cand_tot
                    c ^= lsb
                return best
            return INF

        if kind == "arr":
            _, aid, phase, count = frame
            atpl = self.arr_templates[aid]
            need = max(0, atpl.min_items - count)
            if phase == "arr_start":
                if need == 0:
                    return 1
                return need * atpl.min_item_chars + (need - 1) + 1
            if phase == "arr_comma":
                m = max(1, need)
                return m * atpl.min_item_chars + (m - 1) + 1
            if phase in ("post_elem", "post_elem_wait"):
                if need == 0:
                    return 1
                return need * (1 + atpl.min_item_chars) + 1
            return INF

        if kind == "prim":
            return self.prim_dfas[frame[1]].min_to_accept[frame[2]]
        return INF

    def stack_min_chars(self, stack: Tuple[tuple, ...]) -> int:
        tot = 0
        for f in stack:
            c = self.frame_min_chars(f)
            if c >= INF:
                return INF
            tot += c
        return tot

    def stack_role(self, stack: Tuple[tuple, ...]) -> str:
        top = stack[-1]
        if top[0] == "prim":
            return "value"
        if top[0] == "arr":
            return "value"
        if top[0] == "obj":
            return "value" if top[3] == "val_ws" else "key"
        return "value"

    def stack_is_pure_str_body(self, stack: Tuple[tuple, ...]) -> bool:
        top = stack[-1]
        return top[0] == "prim" and self.prim_dfas[top[1]].is_str_body[top[2]]

    def _val_spec_first_chars(self, vs: tuple) -> Optional[FrozenSet[str]]:
        kind = vs[0]
        if kind == "prim":
            return self.prim_dfas[vs[1]].first_chars_hint()
        if kind == "obj":
            return frozenset(("{",))
        if kind == "arr":
            return frozenset(("[",))
        if kind == "union":
            chars: set[str] = set()
            for sub in vs[1]:
                h = self._val_spec_first_chars(sub)
                if h is None:
                    return None
                chars.update(h)
            return frozenset(chars)
        return frozenset()

    def _obj_post_chars(self, frame: tuple) -> FrozenSet[str]:
        _, oid, visited_mask, _phase, _sub = frame
        tpl = self.obj_templates[oid]
        chars = set(_WHITESPACE)
        if visited_mask != tpl.full_mask:
            chars.add(",")
        if (visited_mask & tpl.req_mask) == tpl.req_mask:
            chars.add("}")
        return frozenset(chars)

    def _arr_post_chars(self, frame: tuple) -> FrozenSet[str]:
        _, aid, _phase, count = frame
        atpl = self.arr_templates[aid]
        chars = set(_WHITESPACE)
        if atpl.max_items is None or count < atpl.max_items:
            chars.add(",")
        if count >= atpl.min_items:
            chars.add("]")
        return frozenset(chars)

    def stack_first_chars_hint(self, stack: Tuple[tuple, ...]) -> Optional[FrozenSet[str]]:
        top = stack[-1]
        kind = top[0]
        if kind == "prim":
            pdfa = self.prim_dfas[top[1]]
            q = top[2]
            chars: set[str] = set(pdfa.exact[q].keys())
            for cls_name, _ in pdfa.classes[q]:
                if cls_name == _CLS_STR_SAFE:
                    return None
                if cls_name == _CLS_WS:
                    chars.update(_WHITESPACE)
                elif cls_name == _CLS_DIGIT:
                    chars.update(_DIGITS)
                elif cls_name == _CLS_NZDIGIT:
                    chars.update(_NZ_DIGITS)
                elif cls_name == _CLS_HEX:
                    chars.update(_HEX_CHARS)
            if pdfa.is_accept[q] and len(stack) >= 2:
                parent = stack[-2]
                if parent[0] == "obj":
                    chars.update(self._obj_post_chars(parent))
                elif parent[0] == "arr":
                    chars.update(self._arr_post_chars(parent))
            return frozenset(chars)

        if kind == "obj":
            _, oid, visited_mask, phase, sub = top
            tpl = self.obj_templates[oid]
            if phase == "obj_start":
                chars = set(_WHITESPACE)
                if (visited_mask & tpl.req_mask) == tpl.req_mask:
                    chars.add("}")
                if (tpl.full_mask & ~visited_mask) != 0:
                    chars.add('"')
                return frozenset(chars)
            if phase == "key_trie":
                chars = set()
                for ch, dst in tpl.trie_edges[sub].items():
                    if (tpl.trie_reach_mask[dst] & ~visited_mask) != 0:
                        chars.add(ch)
                return frozenset(chars)
            if phase == "colon_ws":
                return frozenset(_WHITESPACE + ":")
            if phase == "val_ws":
                chars = set(_WHITESPACE)
                vh = self._val_spec_first_chars(tpl.prop_val_specs[sub])
                if vh is None:
                    return None
                chars.update(vh)
                return frozenset(chars)
            if phase in ("post_val", "post_val_wait"):
                return self._obj_post_chars(top)
            if phase == "after_comma":
                chars = set(_WHITESPACE)
                if (tpl.full_mask & ~visited_mask) != 0:
                    chars.add('"')
                return frozenset(chars)
            return frozenset()

        if kind == "arr":
            _, aid, phase, count = top
            atpl = self.arr_templates[aid]
            if phase == "arr_start":
                chars = set(_WHITESPACE)
                if count >= atpl.min_items:
                    chars.add("]")
                if atpl.max_items is None or count < atpl.max_items:
                    ih = self._val_spec_first_chars(atpl.item_spec)
                    if ih is None:
                        return None
                    chars.update(ih)
                return frozenset(chars)
            if phase in ("post_elem", "post_elem_wait"):
                return self._arr_post_chars(top)
            if phase == "arr_comma":
                chars = set(_WHITESPACE)
                ih = self._val_spec_first_chars(atpl.item_spec)
                if ih is None:
                    return None
                chars.update(ih)
                return frozenset(chars)
            return frozenset()

        return frozenset()

    def _enter_val_spec(
        self, parent_stack: Tuple[tuple, ...], vs: tuple, ch: str
    ) -> List[Tuple[tuple, ...]]:
        kind = vs[0]
        if kind == "prim":
            pid = vs[1]
            pdfa = self.prim_dfas[pid]
            nq = pdfa.step_char(pdfa.start_state, ch)
            if nq is not None:
                return [parent_stack + (("prim", pid, nq),)]
            return []
        if kind == "obj":
            if ch == "{":
                return [parent_stack + (("obj", vs[1], 0, "obj_start", 0),)]
            return []
        if kind == "arr":
            if ch == "[":
                return [parent_stack + (("arr", vs[1], "arr_start", 0),)]
            return []
        if kind == "union":
            out: List[Tuple[tuple, ...]] = []
            for sub in vs[1]:
                out.extend(self._enter_val_spec(parent_stack, sub, ch))
            return out
        return []

    def step_stack(
        self, stack: Tuple[tuple, ...], ch: str
    ) -> Tuple[List[Tuple[tuple, ...]], bool]:
        """Advance one character on ``stack``. Returns ``(next_stacks, closed_root)``."""
        top = stack[-1]
        prefix = stack[:-1]
        kind = top[0]

        if kind == "prim":
            _, pid, q = top
            pdfa = self.prim_dfas[pid]
            next_stacks: List[Tuple[tuple, ...]] = []
            nq = pdfa.step_char(q, ch)
            if nq is not None:
                next_stacks.append(prefix + (("prim", pid, nq),))
            closed_root = False
            if pdfa.is_accept[q] and prefix:
                p_stacks, p_closed = self.step_stack(prefix, ch)
                next_stacks.extend(p_stacks)
                closed_root = closed_root or p_closed
            return next_stacks, closed_root

        if kind == "obj":
            _, oid, visited_mask, phase, sub = top
            tpl = self.obj_templates[oid]

            if phase == "obj_start":
                if ch in _WHITESPACE:
                    return [stack], False
                if ch == "}" and (visited_mask & tpl.req_mask) == tpl.req_mask:
                    if not prefix:
                        return [], True
                    return [prefix], False
                if ch == '"' and (tpl.full_mask & ~visited_mask) != 0:
                    return [prefix + (("obj", oid, visited_mask, "key_trie", 0),)], False
                return [], False

            if phase == "key_trie":
                dst = tpl.trie_edges[sub].get(ch)
                if dst is None or (tpl.trie_reach_mask[dst] & ~visited_mask) == 0:
                    return [], False
                term_j = tpl.trie_terminal_key[dst]
                if term_j is not None:
                    new_mask = visited_mask | (1 << term_j)
                    return [prefix + (("obj", oid, new_mask, "colon_ws", term_j),)], False
                return [prefix + (("obj", oid, visited_mask, "key_trie", dst),)], False

            if phase == "colon_ws":
                if ch in _WHITESPACE:
                    return [stack], False
                if ch == ":":
                    return [prefix + (("obj", oid, visited_mask, "val_ws", sub),)], False
                return [], False

            if phase == "val_ws":
                if ch in _WHITESPACE:
                    return [stack], False
                post_parent = prefix + (("obj", oid, visited_mask, "post_val", 0),)
                return self._enter_val_spec(post_parent, tpl.prop_val_specs[sub], ch), False

            if phase in ("post_val", "post_val_wait"):
                if ch in _WHITESPACE:
                    return [prefix + (("obj", oid, visited_mask, "post_val_wait", 0),)], False
                if ch == "," and visited_mask != tpl.full_mask:
                    return [prefix + (("obj", oid, visited_mask, "after_comma", 0),)], False
                if ch == "}" and (visited_mask & tpl.req_mask) == tpl.req_mask:
                    if not prefix:
                        return [], True
                    return [prefix], False
                return [], False

            if phase == "after_comma":
                if ch in _WHITESPACE:
                    return [stack], False
                if ch == '"' and (tpl.full_mask & ~visited_mask) != 0:
                    return [prefix + (("obj", oid, visited_mask, "key_trie", 0),)], False
                return [], False

            return [], False

        if kind == "arr":
            _, aid, phase, count = top
            atpl = self.arr_templates[aid]
            if phase == "arr_start":
                if ch in _WHITESPACE:
                    return [stack], False
                if ch == "]" and count >= atpl.min_items:
                    if not prefix:
                        return [], True
                    return [prefix], False
                if atpl.max_items is None or count < atpl.max_items:
                    post_arr = prefix + (("arr", aid, "post_elem", count + 1),)
                    return self._enter_val_spec(post_arr, atpl.item_spec, ch), False
                return [], False

            if phase in ("post_elem", "post_elem_wait"):
                if ch in _WHITESPACE:
                    return [prefix + (("arr", aid, "post_elem_wait", count),)], False
                if ch == "," and (atpl.max_items is None or count < atpl.max_items):
                    return [prefix + (("arr", aid, "arr_comma", count),)], False
                if ch == "]" and count >= atpl.min_items:
                    if not prefix:
                        return [], True
                    return [prefix], False
                return [], False

            if phase == "arr_comma":
                if ch in _WHITESPACE:
                    return [stack], False
                post_arr = prefix + (("arr", aid, "post_elem", count + 1),)
                return self._enter_val_spec(post_arr, atpl.item_spec, ch), False

        return [], False


class _CatalogEpochView:
    """Lazy product DFA view for one immutable catalog snapshot (reusing compiled tools)."""

    def __init__(
        self,
        catalog_epoch: int,
        tool_names: Tuple[str, ...],
        tool_compiled: Tuple[_SingleToolCompiledV3, ...],
        *,
        forbid_extra: bool = True,
    ) -> None:
        self.catalog_epoch = int(catalog_epoch)
        self.tool_names = tool_names
        self.tool_compiled = tool_compiled
        self.forbid_extra = bool(forbid_extra)
        self._tool_min_tail_len = [tc.min_tail_len for tc in tool_compiled]
        self._state_to_id: Dict[tuple, int] = {}
        self._id_to_state: List[tuple] = []
        self._min_chars: List[int] = []
        self._char_step_cache: Dict[Tuple[int, str], Optional[int]] = {}
        self._pure_str_cache: Dict[int, bool] = {}

        self.accept_id = self._intern(("accept",))
        self.start_id = self._intern(("prefix", 0))

    def _intern(self, rep: tuple) -> int:
        sid = self._state_to_id.get(rep)
        if sid is not None:
            return sid
        sid = len(self._id_to_state)
        self._state_to_id[rep] = sid
        self._id_to_state.append(rep)
        self._min_chars.append(self._compute_min_chars(rep))
        return sid

    def _compute_min_chars(self, rep: tuple) -> int:
        kind = rep[0]
        if kind == "accept":
            return 0
        if kind == "prefix":
            pos = rep[1]
            min_args_tail = min(
                tc.min_to_close + tlen
                for tc, tlen in zip(self.tool_compiled, self._tool_min_tail_len)
            )
            return (len(PREFIX_TEXT) - pos) + min_args_tail
        if kind == "args":
            best = INF
            for t_idx, stack in rep[1]:
                c = self.tool_compiled[t_idx].stack_min_chars(stack)
                if c < INF:
                    cand = c + self._tool_min_tail_len[t_idx]
                    if cand < best:
                        best = cand
            return best
        if kind == "nf":
            compat, stage, idx = rep[1], rep[2], rep[3]
            min_name = min(len(self.tool_names[t]) for t in compat)
            rem_nf = {0: 9, 1: 8, 2: 8 - idx, 3: 2, 4: 1}[stage]
            return rem_nf + min_name + len(TAIL_BODY)
        if kind == "name":
            compat, typed = rep[1], rep[2]
            min_rem = min(len(self.tool_names[t]) - len(typed) for t in compat)
            return min_rem + len(TAIL_BODY)
        if kind == "tail":
            return len(TAIL_BODY) - rep[1]
        return INF

    def min_chars_to_close(self, sid: int) -> int:
        return self._min_chars[sid]

    def is_accept(self, sid: int) -> bool:
        return sid == self.accept_id

    def dfa_class(self, sid: int) -> str:
        rep = self._id_to_state[sid]
        kind = rep[0]
        if kind == "prefix":
            return "prefix"
        if kind in ("tail", "accept"):
            return "tail"
        if kind in ("name", "nf"):
            return "tool_name"
        roles = {self.tool_compiled[t_idx].stack_role(stack) for t_idx, stack in rep[1]}
        if "value" in roles:
            return "value"
        if "key" in roles:
            return "key"
        return "value"

    def is_pure_str_body(self, sid: int) -> bool:
        cached = self._pure_str_cache.get(sid)
        if cached is not None:
            return cached
        rep = self._id_to_state[sid]
        val = False
        if rep[0] == "args":
            branches = rep[1]
            val = bool(branches) and all(
                self.tool_compiled[t_idx].stack_is_pure_str_body(stack)
                for t_idx, stack in branches
            )
        self._pure_str_cache[sid] = val
        return val

    def legal_first_chars_hint(self, sid: int) -> Optional[FrozenSet[str]]:
        rep = self._id_to_state[sid]
        kind = rep[0]
        if kind == "accept":
            return None if not self.forbid_extra else frozenset()
        if kind == "prefix":
            return frozenset((PREFIX_TEXT[rep[1]],))
        if kind == "tail":
            return frozenset((TAIL_BODY[rep[1]],))
        if kind == "nf":
            stage, idx = rep[2], rep[3]
            if stage == 0:
                return frozenset(_WHITESPACE + ",")
            if stage == 1:
                return frozenset(_WHITESPACE + '"')
            if stage == 2:
                return frozenset(('"name"'[idx],))
            if stage == 3:
                return frozenset(_WHITESPACE + ":")
            if stage == 4:
                return frozenset(_WHITESPACE + '"')
        if kind == "name":
            compat, typed = rep[1], rep[2]
            chars = set()
            pos = len(typed)
            for t in compat:
                name = self.tool_names[t]
                if len(name) == pos:
                    chars.add('"')
                elif pos < len(name):
                    chars.add(name[pos])
            return frozenset(chars)

        chars: set[str] = set()
        for t_idx, stack in rep[1]:
            h = self.tool_compiled[t_idx].stack_first_chars_hint(stack)
            if h is None:
                return None
            chars.update(h)
        return frozenset(chars)

    def step_char(self, sid: int, ch: str) -> Optional[int]:
        key = (sid, ch)
        if key in self._char_step_cache:
            return self._char_step_cache[key]

        rep = self._id_to_state[sid]
        kind = rep[0]
        res: Optional[int] = None

        if kind == "accept":
            res = None if self.forbid_extra else sid
        elif kind == "prefix":
            pos = rep[1]
            if ch == PREFIX_TEXT[pos]:
                if pos + 1 < len(PREFIX_TEXT):
                    res = self._intern(("prefix", pos + 1))
                else:
                    branches = tuple(
                        (i, (("obj", tc.root_obj_id, 0, "obj_start", 0),))
                        for i, tc in enumerate(self.tool_compiled)
                    )
                    res = self._intern(("args", branches))
        elif kind == "args":
            next_branches: List[Tuple[int, Tuple[tuple, ...]]] = []
            seen_branches: set[Tuple[int, Tuple[tuple, ...]]] = set()
            closed_tools: List[int] = []
            for t_idx, stack in rep[1]:
                tc = self.tool_compiled[t_idx]
                nstacks, closed_root = tc.step_stack(stack, ch)
                if closed_root:
                    closed_tools.append(t_idx)
                for ns in nstacks:
                    item = (t_idx, ns)
                    if item not in seen_branches:
                        seen_branches.add(item)
                        next_branches.append(item)
            if closed_tools:
                res = self._intern(("nf", tuple(sorted(set(closed_tools))), 0, 0))
            elif next_branches:
                res = self._intern(("args", tuple(next_branches)))
        elif kind == "nf":
            compat, stage, idx = rep[1], rep[2], rep[3]
            if stage == 0:
                if ch in _WHITESPACE:
                    res = sid
                elif ch == ",":
                    res = self._intern(("nf", compat, 1, 0))
            elif stage == 1:
                if ch in _WHITESPACE:
                    res = sid
                elif ch == '"':
                    res = self._intern(("nf", compat, 2, 1))
            elif stage == 2:
                word = '"name"'
                if ch == word[idx]:
                    if idx + 1 < len(word):
                        res = self._intern(("nf", compat, 2, idx + 1))
                    else:
                        res = self._intern(("nf", compat, 3, 0))
            elif stage == 3:
                if ch in _WHITESPACE:
                    res = sid
                elif ch == ":":
                    res = self._intern(("nf", compat, 4, 0))
            elif stage == 4:
                if ch in _WHITESPACE:
                    res = sid
                elif ch == '"':
                    res = self._intern(("name", compat, ""))
        elif kind == "name":
            compat, typed = rep[1], rep[2]
            if ch == '"':
                if any(self.tool_names[t] == typed for t in compat):
                    res = self._intern(("tail", 1))
            else:
                cand = typed + ch
                sub = tuple(t for t in compat if self.tool_names[t].startswith(cand))
                if sub:
                    res = self._intern(("name", sub, cand))
        elif kind == "tail":
            pos = rep[1]
            if ch == TAIL_BODY[pos]:
                if pos + 1 >= len(TAIL_BODY):
                    res = self.accept_id
                else:
                    res = self._intern(("tail", pos + 1))

        self._char_step_cache[key] = res
        return res

    def step_text(self, sid: int, text: str) -> Optional[int]:
        if not text:
            return None
        cur = sid
        for ch in text:
            nxt = self.step_char(cur, ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def accepts(self, full_text: str) -> bool:
        cur: Optional[int] = self.start_id
        for ch in full_text:
            cur = self.step_char(cur, ch)
            if cur is None:
                return False
        return cur == self.accept_id


@dataclass(frozen=True)
class _CatalogEpochSnapshot:
    catalog_epoch: int
    allowed_tools: Dict[str, dict]
    view: _CatalogEpochView
    catalog_sig: Tuple[Tuple[str, str], ...]


class ToolSchemaDFAV3:
    """Arbitrary-k bitmask-DP + $defs/$ref + incremental catalog-delta schema DFA."""

    def __init__(
        self,
        allowed_tools: Mapping[str, dict],
        *,
        forbid_extra: bool = True,
        max_ref_depth: int = 8,
        max_schema_depth: int = 16,
    ) -> None:
        if not allowed_tools:
            raise ValueError("allowed_tools must be non-empty")
        self.forbid_extra = bool(forbid_extra)
        self.max_ref_depth = int(max_ref_depth)
        self.max_schema_depth = int(max_schema_depth)

        # Tool compilation cache shared across all delta epochs (avoids full FSM rebuilds).
        self._compiled_pool: Dict[Tuple[str, str], _SingleToolCompiledV3] = {}
        self._view_by_sig: Dict[Tuple[Tuple[str, str], ...], _CatalogEpochView] = {}
        self._epoch_history: Dict[int, _CatalogEpochSnapshot] = {}
        self.compile_count = 0
        self.reuse_count = 0
        self.catalog_epoch = 0

        self._set_catalog(dict(allowed_tools), epoch=0)

    def _compile_or_reuse_tool(self, name: str, tool: Mapping[str, Any]) -> _SingleToolCompiledV3:
        raw_params = tool.get("parameters")
        if raw_params is None:
            raw_params = {"type": "object", "properties": {}}
        raw_sig = hashlib.sha256(
            json.dumps(
                {"name": name, "parameters": raw_params},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        pool_key = (str(name), raw_sig)
        cached = self._compiled_pool.get(pool_key)
        if cached is not None:
            self.reuse_count += 1
            return cached
        compiled = _SingleToolCompiledV3(
            {"name": name, "parameters": raw_params},
            max_ref_depth=self.max_ref_depth,
            max_schema_depth=self.max_schema_depth,
        )
        self._compiled_pool[pool_key] = compiled
        self.compile_count += 1
        return compiled

    def _set_catalog(self, tools_map: Dict[str, dict], *, epoch: int) -> None:
        if not tools_map:
            raise ValueError("allowed_tools must remain non-empty after catalog update")
        names: List[str] = list(tools_map.keys())
        compiled_list: List[_SingleToolCompiledV3] = []
        sig_pairs: List[Tuple[str, str]] = []
        for nm in names:
            tc = self._compile_or_reuse_tool(nm, tools_map[nm])
            compiled_list.append(tc)
            sig_pairs.append((nm, tc.schema_sha256))
        sig = tuple(sig_pairs)
        view = self._view_by_sig.get(sig)
        if view is None:
            view = _CatalogEpochView(
                epoch, tuple(names), tuple(compiled_list), forbid_extra=self.forbid_extra
            )
            self._view_by_sig[sig] = view
        self.catalog_epoch = int(epoch)
        self.allowed_tools = dict(tools_map)
        self._view = view
        self._epoch_history[self.catalog_epoch] = _CatalogEpochSnapshot(
            catalog_epoch=self.catalog_epoch,
            allowed_tools=dict(tools_map),
            view=view,
            catalog_sig=sig,
        )

    @property
    def tool_names(self) -> List[str]:
        return list(self._view.tool_names)

    @property
    def start_id(self) -> int:
        return self._view.start_id

    @property
    def accept_id(self) -> int:
        return self._view.accept_id

    def delta_update_catalog(
        self,
        *,
        add_tools: Optional[Mapping[str, dict]] = None,
        remove_tools: Optional[Sequence[str]] = None,
    ) -> int:
        """Incrementally add/update/remove tools without rebuilding unchanged schemas."""
        next_map = dict(self.allowed_tools)
        if remove_tools:
            for rname in remove_tools:
                next_map.pop(str(rname), None)
        if add_tools:
            for aname, aspec in add_tools.items():
                next_map[str(aname)] = dict(aspec)
        next_epoch = max(self._epoch_history.keys()) + 1
        self._set_catalog(next_map, epoch=next_epoch)
        return self.catalog_epoch

    def rewind_catalog_epoch(self, epoch_id: int) -> int:
        """O(1) rewind to an earlier catalog epoch snapshot."""
        eid = int(epoch_id)
        snap = self._epoch_history.get(eid)
        if snap is None:
            raise KeyError(f"Unknown catalog_epoch {eid}")
        self.catalog_epoch = snap.catalog_epoch
        self.allowed_tools = dict(snap.allowed_tools)
        self._view = snap.view
        return self.catalog_epoch

    def min_chars_to_close(self, sid: int) -> int:
        return self._view.min_chars_to_close(sid)

    def is_accept(self, sid: int) -> bool:
        return self._view.is_accept(sid)

    def dfa_class(self, sid: int) -> str:
        return self._view.dfa_class(sid)

    def is_pure_str_body(self, sid: int) -> bool:
        return self._view.is_pure_str_body(sid)

    def legal_first_chars_hint(self, sid: int) -> Optional[FrozenSet[str]]:
        return self._view.legal_first_chars_hint(sid)

    def step_char(self, sid: int, ch: str) -> Optional[int]:
        return self._view.step_char(sid, ch)

    def step_text(self, sid: int, text: str) -> Optional[int]:
        return self._view.step_text(sid, text)

    def accepts(self, full_text: str) -> bool:
        return self._view.accepts(full_text)


def build_packed_vocab_bitmask(
    allowed_ids: Sequence[int],
    vocab_size_tok: int,
    padded_vocab_size: int,
) -> List[int]:
    """Build ``uint32`` word bitmask of width ``ceil(padded_vocab_size / 32)`` with tail zeroed.

    Guarantees that all bits in ``[vocab_size_tok, padded_vocab_size)`` — including
    the upper bits of the partial boundary word and every trailing word — are ``0``.
    """
    v_tok = max(0, int(vocab_size_tok))
    v_pad = max(v_tok, int(padded_vocab_size))
    n_words = (v_pad + 31) // 32
    words = [0] * n_words
    for tid in allowed_ids:
        t = int(tid)
        if 0 <= t < v_tok:
            words[t >> 5] |= 1 << (t & 31)

    # Explicit boundary word & tail word zeroing guard
    if v_tok < v_pad:
        last_valid_word = v_tok >> 5
        rem_bits = v_tok & 31
        if last_valid_word < n_words:
            if rem_bits == 0:
                words[last_valid_word] = 0
            else:
                words[last_valid_word] &= (1 << rem_bits) - 1
            for w_idx in range(last_valid_word + 1, n_words):
                words[w_idx] = 0
    return words


def apply_padded_mask_list(
    scores: Sequence[float],
    allowed_ids: Sequence[int],
    *,
    vocab_size_tok: int,
) -> Tuple[List[float], List[float], float]:
    """Pure-Python logits masking with explicit ``[vocab_size_tok, padded_vocab_size)`` tail zeroing.

    Returns ``(masked_logits, masked_probs, suppressed_mass)``.
    """
    padded_size = len(scores)
    eff_limit = min(int(vocab_size_tok), padded_size)
    keep = sorted({int(t) for t in allowed_ids if 0 <= int(t) < eff_limit})
    keep_set = set(keep)

    masked_logits: List[float] = [float("-inf")] * padded_size
    for tid in keep:
        masked_logits[tid] = float(scores[tid])
    # Explicitly ensure tail [eff_limit, padded_size) is -inf
    for idx in range(eff_limit, padded_size):
        masked_logits[idx] = float("-inf")

    # Compute raw softmax mass over valid vocab + padded tail to verify suppressed mass
    valid_raw = [float(scores[i]) for i in range(padded_size)]
    finite_raw = [x for x in valid_raw if math.isfinite(x)]
    if not finite_raw:
        probs = [0.0] * padded_size
        return masked_logits, probs, 1.0
    m_raw = max(finite_raw)
    exp_raw = [math.exp(x - m_raw) if math.isfinite(x) else 0.0 for x in valid_raw]
    z_raw = sum(exp_raw) or 1.0
    kept_mass = sum(exp_raw[t] for t in keep) / z_raw
    suppressed = max(0.0, min(1.0, 1.0 - kept_mass))

    masked_probs = [0.0] * padded_size
    if keep:
        finite_kept = [masked_logits[t] for t in keep if math.isfinite(masked_logits[t])]
        if finite_kept:
            m_k = max(finite_kept)
            exps = {t: (math.exp(masked_logits[t] - m_k) if math.isfinite(masked_logits[t]) else 0.0) for t in keep}
            zk = sum(exps.values())
            if zk > 0.0:
                for t in keep:
                    masked_probs[t] = exps[t] / zk
    # Explicit tail prob zeroing
    for idx in range(padded_size):
        if idx >= eff_limit or idx not in keep_set:
            masked_probs[idx] = 0.0
    return masked_logits, masked_probs, suppressed


@dataclass(frozen=True)
class _PrefixEpochCheckpoint:
    epoch_id: int
    catalog_epoch: int
    ids: Tuple[int, ...]
    text: str
    sid: Optional[int]
    telemetry_len: int


class TropicalSchemaLogitsProcessorV3:
    """Clean-room v3 schema logits processor with bitmask DP, $defs/$ref, deltas, tail-zero guard & JF/GaaD modes."""

    def __init__(
        self,
        tokenizer: Any,
        allowed_tools: Mapping[str, dict],
        *,
        strict_closing: bool = True,
        max_tokens: int = 96,
        vocab_size_tok: Optional[int] = None,
        decoding_mode: str = "bit_exact_jump_forward",
        max_ref_depth: int = 8,
        max_schema_depth: int = 16,
        max_whitespace_cnt: int = 32,
    ) -> None:
        if decoding_mode not in DECODING_MODES:
            raise ValueError(f"Unsupported decoding_mode {decoding_mode!r}; expected one of {DECODING_MODES}")
        if int(max_whitespace_cnt) < 1:
            raise ValueError(f"max_whitespace_cnt must be >= 1, got {max_whitespace_cnt}")
        self.tokenizer = tokenizer
        self.strict_closing = bool(strict_closing)
        self.max_tokens = int(max_tokens)
        self.decoding_mode = str(decoding_mode)
        self.max_ref_depth = int(max_ref_depth)
        self.max_schema_depth = int(max_schema_depth)
        self.max_whitespace_cnt = int(max_whitespace_cnt)

        self.dfa = ToolSchemaDFAV3(
            allowed_tools,
            forbid_extra=bool(strict_closing),
            max_ref_depth=max_ref_depth,
            max_schema_depth=max_schema_depth,
        )
        self.vindex = _build_vocab_index_v2(tokenizer)
        self.vocab: Dict[int, str] = self.vindex["vocab"]
        self.eos_set = _eos_ids(tokenizer)
        self.max_tok_len = self._compute_max_tok_len()

        inferred_tok = max(
            len(tokenizer) if hasattr(tokenizer, "__len__") else 0,
            max(self.vocab.keys(), default=-1) + 1,
            max(self.eos_set, default=-1) + 1,
        )
        self.vocab_size_tok: int = int(vocab_size_tok) if vocab_size_tok is not None else inferred_tok

        self.step_suppressed_mass: List[float] = []
        self.step_mask_times_us: List[float] = []
        self.step_dfa_classes: List[str] = []
        self.last_padded_tail_zeroed: bool = True
        self.last_padded_tail_max_prob: float = 0.0
        self.last_padded_vocab_size: int = self.vocab_size_tok
        self.whitespace_cap_triggers: int = 0
        self._last_step_ws_capped: bool = False

        # Mode telemetry for bit_exact_jump_forward vs text_forced_gaad_mode
        self.jump_forward_events: int = 0
        self.gaad_forcing_events: int = 0
        self.gaad_kl_shifts: List[float] = []
        self.gaad_tv_shifts: List[float] = []

        self._prompt_len: Optional[int] = None
        self._cached_ids: Tuple[int, ...] = ()
        self._text: str = ""
        self._cached_len: int = 0
        self._cached_sid: Optional[int] = self.dfa.start_id

        # Incremental epoch stack & per-(catalog_epoch, sid) state cache
        self._epoch_counter: int = 0
        self._epoch_stack: List[_PrefixEpochCheckpoint] = [
            _PrefixEpochCheckpoint(
                epoch_id=0,
                catalog_epoch=self.dfa.catalog_epoch,
                ids=(),
                text="",
                sid=self.dfa.start_id,
                telemetry_len=0,
            )
        ]
        self._state_cache: Dict[Tuple[int, int], dict] = {}
        self._device_tensor_cache: Dict[Tuple[int, int, int, str], object] = {}
        self._allowed_step_cache: Dict[Tuple[int, int, int], Tuple[Tuple[int, ...], frozenset]] = {}
        self._ro_sid_cache: OrderedDict[Tuple[int, Tuple[int, ...]], Optional[int]] = OrderedDict()
        self._jf_cache: OrderedDict[Tuple[int, Tuple[int, ...], int, bool], Tuple[int, ...]] = OrderedDict()

    def set_decoding_mode(self, mode: str) -> None:
        if mode not in DECODING_MODES:
            raise ValueError(f"Unsupported decoding_mode {mode!r}; expected {DECODING_MODES}")
        self.decoding_mode = str(mode)

    @property
    def current_epoch(self) -> int:
        return self._epoch_stack[-1].epoch_id

    @property
    def mask_rate(self) -> float:
        if not self.step_suppressed_mass:
            return 0.0
        return sum(self.step_suppressed_mass) / len(self.step_suppressed_mass)

    def current_dfa_class(self) -> str:
        sid = self._cached_sid
        if sid is None:
            return "tail"
        return self.dfa.dfa_class(sid)

    def step_pii_nats(self, eps: float = 1e-12) -> float:
        if not self.step_suppressed_mass:
            return 0.0
        z_t = max(float(eps), 1.0 - float(self.step_suppressed_mass[-1]))
        return max(0.0, -math.log(z_t))

    def reset(self) -> None:
        self._prompt_len = None
        self._cached_ids = ()
        self._text = ""
        self._cached_len = 0
        self._cached_sid = self.dfa.start_id
        self.step_suppressed_mass = []
        self.step_mask_times_us = []
        self.step_dfa_classes = []
        self.jump_forward_events = 0
        self.gaad_forcing_events = 0
        self.gaad_kl_shifts = []
        self.gaad_tv_shifts = []
        self.whitespace_cap_triggers = 0
        self._last_step_ws_capped = False
        self._epoch_counter = 0
        self._epoch_stack = [
            _PrefixEpochCheckpoint(
                epoch_id=0,
                catalog_epoch=self.dfa.catalog_epoch,
                ids=(),
                text="",
                sid=self.dfa.start_id,
                telemetry_len=0,
            )
        ]

    def _decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        id_list = [int(i) for i in ids]
        try:
            return self.tokenizer.decode(id_list, skip_special_tokens=False)
        except Exception:  # noqa: BLE001
            return self.tokenizer.decode(id_list)

    def _encode_text(self, text: str) -> List[int]:
        if hasattr(self.tokenizer, "encode"):
            try:
                return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]
            except TypeError:
                return [int(i) for i in self.tokenizer.encode(text)]
        res = self.tokenizer(text, add_special_tokens=False)
        return [int(i) for i in res["input_ids"]]

    def _push_epoch_checkpoint(self) -> int:
        self._epoch_counter += 1
        eid = self._epoch_counter
        self._epoch_stack.append(
            _PrefixEpochCheckpoint(
                epoch_id=eid,
                catalog_epoch=self.dfa.catalog_epoch,
                ids=self._cached_ids,
                text=self._text,
                sid=self._cached_sid,
                telemetry_len=len(self.step_suppressed_mass),
            )
        )
        return eid

    def delta_advance(self, delta_token_ids: Sequence[int]) -> int:
        """Incrementally advance decoding state by ``delta_token_ids`` and push an epoch checkpoint."""
        delta_list = [int(t) for t in delta_token_ids]
        if not delta_list:
            return self.current_epoch
        new_ids = self._cached_ids + tuple(delta_list)
        new_text = self._decode(new_ids)
        if self._cached_sid is not None and new_text.startswith(self._text):
            delta_str = new_text[len(self._text):]
            if delta_str:
                self._cached_sid = self.dfa.step_text(self._cached_sid, delta_str)
        else:
            self._cached_sid = (
                self.dfa.start_id if not new_text else self.dfa.step_text(self.dfa.start_id, new_text)
            )
        self._cached_ids = new_ids
        self._text = new_text
        self._cached_len = len(new_ids)
        return self._push_epoch_checkpoint()

    def _compute_max_tok_len(self) -> int:
        lits: List[str] = [PREFIX_TEXT.split("{", 1)[1]]
        lits.extend(self.dfa.tool_names)
        for tc in self.dfa._view.tool_compiled:
            _collect_schema_literals(tc.resolved_params, lits)
        return _effective_closing_max_tok_len(self.vindex, lits, self.eos_set)

    def delta_update_catalog(
        self,
        *,
        add_tools: Optional[Mapping[str, dict]] = None,
        remove_tools: Optional[Sequence[str]] = None,
    ) -> int:
        """Incrementally add/update/remove tools and push an epoch checkpoint."""
        self.dfa.delta_update_catalog(add_tools=add_tools, remove_tools=remove_tools)
        self.max_tok_len = self._compute_max_tok_len()
        self._cached_sid = (
            self.dfa.start_id if not self._text else self.dfa.step_text(self.dfa.start_id, self._text)
        )
        return self._push_epoch_checkpoint()

    def rewind_to_epoch(self, epoch_id: int) -> int:
        """O(1) rollback of prefix + catalog state to ``epoch_id``."""
        eid = int(epoch_id)
        target_idx: Optional[int] = None
        for idx in range(len(self._epoch_stack) - 1, -1, -1):
            if self._epoch_stack[idx].epoch_id == eid:
                target_idx = idx
                break
        if target_idx is None:
            raise KeyError(f"Unknown processor epoch_id {eid}")
        ckpt = self._epoch_stack[target_idx]
        del self._epoch_stack[target_idx + 1 :]
        if ckpt.catalog_epoch != self.dfa.catalog_epoch:
            self.dfa.rewind_catalog_epoch(ckpt.catalog_epoch)
            self.max_tok_len = self._compute_max_tok_len()
        self._cached_ids = ckpt.ids
        self._text = ckpt.text
        self._cached_len = len(ckpt.ids)
        self._cached_sid = ckpt.sid
        tlen = ckpt.telemetry_len
        del self.step_suppressed_mass[tlen:]
        del self.step_mask_times_us[tlen:]
        del self.step_dfa_classes[tlen:]
        return eid

    def _sync_state(self, ids: Sequence[int]) -> Optional[int]:
        ids_tup = tuple(int(i) for i in ids)
        if ids_tup == self._cached_ids and self._cached_sid is not None:
            return self._cached_sid

        cur_ce = self.dfa.catalog_epoch
        if (
            len(ids_tup) >= len(self._cached_ids)
            and ids_tup[: len(self._cached_ids)] == self._cached_ids
            and self._cached_sid is not None
        ):
            new_text = self._decode(ids_tup)
            if new_text.startswith(self._text):
                delta = new_text[len(self._text):]
                if delta:
                    self._cached_sid = self.dfa.step_text(self._cached_sid, delta)
                self._cached_ids = ids_tup
                self._text = new_text
                self._cached_len = len(ids_tup)
                return self._cached_sid

        # Rewind to longest matching prefix checkpoint in current catalog epoch
        best_ckpt: Optional[_PrefixEpochCheckpoint] = None
        for ckpt in reversed(self._epoch_stack):
            if ckpt.catalog_epoch != cur_ce:
                continue
            clen = len(ckpt.ids)
            if clen <= len(ids_tup) and ids_tup[:clen] == ckpt.ids and ckpt.sid is not None:
                best_ckpt = ckpt
                break

        new_text = self._decode(ids_tup)
        if best_ckpt is not None and new_text.startswith(best_ckpt.text):
            delta = new_text[len(best_ckpt.text):]
            self._cached_sid = best_ckpt.sid if not delta else self.dfa.step_text(best_ckpt.sid, delta)
        else:
            self._cached_sid = self.dfa.start_id if not new_text else self.dfa.step_text(self.dfa.start_id, new_text)
        self._cached_ids = ids_tup
        self._text = new_text
        self._cached_len = len(ids_tup)
        return self._cached_sid

    def _min_tokens_after(self, sid_after: int) -> int:
        mc = self.dfa.min_chars_to_close(sid_after)
        if mc >= INF:
            return INF
        if mc <= 0:
            return 0
        return int(math.ceil(mc / self.max_tok_len))

    def _compile_state_entry(self, sid: int) -> dict:
        cache_key = (self.dfa.catalog_epoch, sid)
        entry = self._state_cache.get(cache_key)
        if entry is not None:
            return entry

        eos_sorted = tuple(eid for eid in sorted(self.eos_set) if 0 <= eid < self.vocab_size_tok)
        if self.dfa.is_accept(sid):
            if self.strict_closing:
                pairs = [(eid, 0) for eid in eos_sorted]
            else:
                pairs = [(tid, 0) for tid in sorted(self.vocab.keys()) if 0 <= tid < self.vocab_size_tok]
            all_ids_t = tuple(p[0] for p in pairs)
            entry = {
                "pairs": pairs,
                "pure_str": False,
                "all_ids": list(all_ids_t),
                "all_ids_tuple": all_ids_t,
                "all_ids_set": frozenset(all_ids_t),
                "max_need": 0,
                "eos_tuple": eos_sorted,
                "eos_set": frozenset(eos_sorted),
            }
            self._state_cache[cache_key] = entry
            return entry

        pairs: List[Tuple[int, int]] = []
        if self.dfa.is_pure_str_body(sid):
            self_min_tok = self._min_tokens_after(sid)
            extra_pairs: List[Tuple[int, int]] = []
            by_first = self.vindex["by_first"]
            for fc in ('"', "\\"):
                for tid, text in by_first.get(fc, ()):
                    if tid < 0 or tid >= self.vocab_size_tok:
                        continue
                    nxt = self.dfa.step_text(sid, text)
                    if nxt is not None:
                        need = self._min_tokens_after(nxt)
                        pairs.append((tid, need))
                        extra_pairs.append((tid, need))
            for tid, text in self.vindex["str_body_mixed_pairs"]:
                if tid < 0 or tid >= self.vocab_size_tok:
                    continue
                nxt = self.dfa.step_text(sid, text)
                if nxt is not None:
                    need = self._min_tokens_after(nxt)
                    pairs.append((tid, need))
                    extra_pairs.append((tid, need))
            safe_ids = [tid for tid in self.vindex["safe_str_ids"] if 0 <= tid < self.vocab_size_tok]
            safe_ids_t = tuple(safe_ids)
            max_need = max([self_min_tok] + [p[1] for p in extra_pairs])
            all_unbounded = tuple(sorted(safe_ids + [tid for tid, _ in extra_pairs]))
            entry = {
                "pairs": pairs,
                "pure_str": True,
                "safe_ids": safe_ids,
                "safe_ids_tuple": safe_ids_t,
                "all_ids_tuple": all_unbounded,
                "all_ids_set": frozenset(all_unbounded),
                "self_min_tok": self_min_tok,
                "extra_pairs": extra_pairs,
                "all_ids": None,
                "max_need": max_need,
                "eos_tuple": eos_sorted,
                "eos_set": frozenset(eos_sorted),
            }
            self._state_cache[cache_key] = entry
            return entry

        hint = self.dfa.legal_first_chars_hint(sid)
        by_first = self.vindex["by_first"]
        if hint is None:
            candidates: Iterable[Tuple[int, str]] = self.vindex["all_json_vocab"]
        else:
            cand_list: List[Tuple[int, str]] = []
            for ch in sorted(hint):
                cand_list.extend(by_first.get(ch, ()))
            candidates = cand_list

        for tid, text in candidates:
            if tid < 0 or tid >= self.vocab_size_tok:
                continue
            nxt = self.dfa.step_text(sid, text)
            if nxt is not None:
                pairs.append((tid, self._min_tokens_after(nxt)))
        pairs.sort(key=lambda p: p[0])
        all_ids_t = tuple(p[0] for p in pairs)
        entry = {
            "pairs": pairs,
            "pure_str": False,
            "all_ids": list(all_ids_t),
            "all_ids_tuple": all_ids_t,
            "all_ids_set": frozenset(all_ids_t),
            "max_need": max((p[1] for p in pairs), default=0),
            "eos_tuple": eos_sorted,
            "eos_set": frozenset(eos_sorted),
        }
        self._state_cache[cache_key] = entry
        return entry

    def _allowed_tuple_and_set(self, sid: Optional[int], gen_len: int) -> Tuple[Tuple[int, ...], frozenset]:
        rem = max(0, self.max_tokens - int(gen_len))
        if sid is None or rem <= 0 or (self.dfa.is_accept(sid) and self.strict_closing):
            eos_t = getattr(self, "_eos_valid_tuple", None)
            if eos_t is None:
                eos_t = tuple(sorted(eid for eid in self.eos_set if 0 <= eid < self.vocab_size_tok))
                self._eos_valid_tuple = eos_t
                self._eos_valid_set = frozenset(eos_t)
            return eos_t, self._eos_valid_set

        entry = self._compile_state_entry(sid)
        budget_after = rem - 1
        eff_budget = budget_after if budget_after < entry["max_need"] else entry["max_need"]
        cache = getattr(self, "_allowed_step_cache", None)
        if cache is None:
            cache = {}
            self._allowed_step_cache = cache
        ck = (self.dfa.catalog_epoch, sid, eff_budget)
        hit = cache.get(ck)
        if hit is not None:
            return hit

        if budget_after >= entry["max_need"]:
            tup = entry["all_ids_tuple"]
            fset = entry["all_ids_set"]
        elif entry["pure_str"]:
            allowed = list(entry["safe_ids"]) if entry["self_min_tok"] <= budget_after else []
            for tid, need in entry["extra_pairs"]:
                if need <= budget_after:
                    allowed.append(tid)
            allowed.sort()
            tup = tuple(allowed)
            fset = frozenset(tup)
        else:
            tup = tuple(tid for tid, need in entry["pairs"] if need <= budget_after)
            fset = frozenset(tup)

        if not tup:
            tup = entry["eos_tuple"]
            fset = entry["eos_set"]
        res = (tup, fset)
        cache[ck] = res
        return res

    def _get_ws_leading_lens(self) -> Dict[int, int]:
        ws_map = getattr(self, "_ws_leading_lens", None)
        if ws_map is None:
            ws_map = {}
            for tid, ttxt in self.vocab.items():
                if ttxt and ttxt[0] in _WHITESPACE:
                    cnt = 0
                    for ch in ttxt:
                        if ch in _WHITESPACE:
                            cnt += 1
                        else:
                            break
                    ws_map[int(tid)] = cnt
            self._ws_leading_lens = ws_map
        return ws_map

    def _apply_whitespace_cap(
        self,
        sid: Optional[int],
        tup: Tuple[int, ...],
        fset: frozenset,
        text: str,
    ) -> Tuple[Tuple[int, ...], frozenset, bool]:
        """Bound consecutive structural whitespace per ``vllm#67029`` without disabling whitespace."""
        if sid is None or self.dfa.is_accept(sid) or self.dfa.is_pure_str_body(sid):
            return tup, fset, False
        max_ws = int(getattr(self, "max_whitespace_cnt", 32))
        trail_ws = 0
        for ch in reversed(text):
            if ch in _WHITESPACE:
                trail_ws += 1
            else:
                break
        ws_map = self._get_ws_leading_lens()
        if not ws_map:
            return tup, fset, False
        filtered = [tid for tid in tup if trail_ws + ws_map.get(tid, 0) <= max_ws]
        if not filtered or len(filtered) == len(tup):
            return tup, fset, False
        f_tup = tuple(filtered)
        return f_tup, frozenset(f_tup), True

    def _allowed_for_sid_and_len(self, sid: Optional[int], gen_len: int) -> List[int]:
        tup, _ = self._allowed_tuple_and_set(sid, gen_len)
        return list(tup)

    def allowed_ids_readonly(self, ids: Sequence[int]) -> List[int]:
        """Pure read-only query of legal token IDs without mutating processor state or telemetry."""
        ids_tup = tuple(int(i) for i in ids)
        ro_cache = getattr(self, "_ro_sid_cache", None)
        ck = (self.dfa.catalog_epoch, ids_tup)
        text = self._decode(ids_tup)
        if ro_cache is not None and ck in ro_cache:
            sid = ro_cache[ck]
            ro_cache.move_to_end(ck)
        else:
            sid = self.dfa.start_id if not text else self.dfa.step_text(self.dfa.start_id, text)
            if ro_cache is not None:
                ro_cache[ck] = sid
                if len(ro_cache) > 4096:
                    ro_cache.popitem(last=False)
        tup, fset = self._allowed_tuple_and_set(sid, len(ids_tup))
        tup, _, _ = self._apply_whitespace_cap(sid, tup, fset, text)
        return list(tup)

    def _allowed_tuple_and_set_for_step(self, ids: Sequence[int]) -> Tuple[Tuple[int, ...], frozenset, float]:
        t0 = time.perf_counter()
        sid = self._sync_state(ids)
        self.step_dfa_classes.append(self.dfa.dfa_class(sid) if sid is not None else "tail")
        tup, fset = self._allowed_tuple_and_set(sid, len(ids))
        tup, fset, capped = self._apply_whitespace_cap(sid, tup, fset, self._text)
        self._last_step_ws_capped = bool(capped)
        if capped:
            self.whitespace_cap_triggers = int(getattr(self, "whitespace_cap_triggers", 0)) + 1
        dt_us = (time.perf_counter() - t0) * 1e6
        self.step_mask_times_us.append(dt_us)
        return tup, fset, dt_us

    def allowed_ids_and_set_for_step(self, ids: Sequence[int]) -> Tuple[List[int], frozenset, float]:
        tup, fset, dt_us = self._allowed_tuple_and_set_for_step(ids)
        return list(tup), fset, dt_us

    def allowed_ids_for_step(self, ids: Sequence[int]) -> Tuple[List[int], float]:
        allowed, _fset, dt_us = self.allowed_ids_and_set_for_step(ids)
        return allowed, dt_us

    def build_padded_bitmask(self, allowed: Sequence[int], padded_vocab_size: int) -> List[int]:
        """Build uint32 packed bitmask with explicit ``[vocab_size_tok, padded_vocab_size)`` zeroing."""
        return build_packed_vocab_bitmask(allowed, self.vocab_size_tok, padded_vocab_size)

    def _apply_mask(self, scores, allowed: Sequence[int]):
        """Mask logits (supports both pure-Python sequence and ``torch.Tensor``) with tail zeroing."""
        if not hasattr(scores, "shape") or isinstance(scores, (list, tuple)):
            masked_logits, masked_probs, suppressed = apply_padded_mask_list(
                scores, allowed, vocab_size_tok=self.vocab_size_tok
            )
            padded_size = len(scores)
            eff = min(self.vocab_size_tok, padded_size)
            tail_max = max(masked_probs[eff:], default=0.0)
            self.last_padded_vocab_size = padded_size
            self.last_padded_tail_max_prob = float(tail_max)
            self.last_padded_tail_zeroed = (tail_max == 0.0)
            self.step_suppressed_mass.append(suppressed)
            return masked_logits

        import torch

        width = int(scores.shape[-1])
        eff_limit = min(self.vocab_size_tok, width)
        sid = self._cached_sid
        rem = max(0, self.max_tokens - self._cached_len)
        is_eos_state = (sid is None) or (rem <= 0) or (self.dfa.is_accept(sid) and self.strict_closing)
        dev_str = str(scores.device)
        if getattr(self, "_last_step_ws_capped", False):
            cache_key = None
        elif is_eos_state:
            cache_key = (self.dfa.catalog_epoch, -1, 0, eff_limit, dev_str, len(allowed))
        else:
            entry = self._state_cache.get((self.dfa.catalog_epoch, sid))
            if entry is not None:
                budget_after = rem - 1
                eff_budget = budget_after if budget_after < entry["max_need"] else entry["max_need"]
                cache_key = (self.dfa.catalog_epoch, sid, eff_budget, eff_limit, dev_str, len(allowed))
            else:
                cache_key = None

        idx = self._device_tensor_cache.get(cache_key) if cache_key is not None else None
        if idx is None:
            keep = [int(i) for i in allowed if 0 <= int(i) < eff_limit]
            idx = torch.tensor(keep, dtype=torch.long, device=scores.device)
            if cache_key is not None and idx.numel() > 0:
                if len(self._device_tensor_cache) >= 2048:
                    self._device_tensor_cache.clear()
                self._device_tensor_cache[cache_key] = idx

        probs = torch.softmax(scores.float(), dim=-1)
        if idx.numel() > 0:
            kept_scores = scores[..., idx]
            mass = float(probs[..., idx].sum().item())
            masked = torch.full_like(scores, float("-inf"))
            masked[..., idx] = kept_scores
        else:
            kept_scores = None
            mass = 0.0
            masked = torch.full_like(scores, float("-inf"))

        if eff_limit < width:
            masked[..., eff_limit:] = float("-inf")
            if (
                kept_scores is None
                or not bool(torch.isfinite(kept_scores).any().item())
                or bool(torch.isposinf(kept_scores).any().item())
            ):
                tail_max = 0.0
            else:
                masked_probs = torch.softmax(masked.float(), dim=-1)
                tail_max = float(masked_probs[..., eff_limit:].max().item())
                if math.isnan(tail_max):
                    tail_max = 0.0
        else:
            tail_max = 0.0
        self.last_padded_vocab_size = width
        self.last_padded_tail_max_prob = tail_max
        self.last_padded_tail_zeroed = (tail_max == 0.0)
        self.step_suppressed_mass.append(max(0.0, 1.0 - mass))
        return masked

    def _generated_ids(self, input_ids) -> List[int]:
        if self._prompt_len is None:
            if hasattr(input_ids, "shape"):
                self._prompt_len = int(input_ids.shape[-1])
            else:
                self._prompt_len = len(input_ids[0])
        start = self._prompt_len
        row = input_ids[0]
        if hasattr(row, "tolist"):
            return [int(i) for i in row[start:].tolist()]
        return [int(i) for i in row[start:]]

    def __call__(self, input_ids, scores):
        ids = self._generated_ids(input_ids)
        allowed, _ = self.allowed_ids_for_step(ids)
        return self._apply_mask(scores, allowed)

    def collect_jump_forward_tokens(self, prefix_ids: Sequence[int]) -> List[int]:
        """Collect zero-distribution-shift jump-forward tokens (only where ``len(allowed) == 1``)."""
        cur_tup = tuple(int(i) for i in prefix_ids)
        jf_cache = getattr(self, "_jf_cache", None)
        if jf_cache is None:
            jf_cache = OrderedDict()
            self._jf_cache = jf_cache
        jkey = (self.dfa.catalog_epoch, cur_tup, int(self.max_tokens), bool(self.strict_closing))
        hit = jf_cache.get(jkey)
        if hit is not None:
            jf_cache.move_to_end(jkey)
            return list(hit)

        cur = list(cur_tup)
        if cur_tup == self._cached_ids and self._cached_sid is not None:
            text = self._text
            sid = self._cached_sid
        else:
            text = self._decode(cur)
            sid = self.dfa.start_id if not text else self.dfa.step_text(self.dfa.start_id, text)
        jumped: List[int] = []
        while len(cur) < self.max_tokens:
            allowed_t, _ = self._allowed_tuple_and_set(sid, len(cur))
            if len(allowed_t) == 1 and allowed_t[0] not in self.eos_set:
                tok = allowed_t[0]
                jumped.append(tok)
                cur.append(tok)
                new_text = self._decode(cur)
                if sid is not None and new_text.startswith(text):
                    delta = new_text[len(text):]
                    if delta:
                        sid = self.dfa.step_text(sid, delta)
                else:
                    sid = self.dfa.start_id if not new_text else self.dfa.step_text(self.dfa.start_id, new_text)
                text = new_text
            else:
                break
        jf_cache[jkey] = tuple(jumped)
        jf_cache.move_to_end(jkey)
        if len(jf_cache) > 512:
            jf_cache.popitem(last=False)
        return jumped

    def collect_gaad_text_forced_tokens(self, prefix_ids: Sequence[int]) -> Tuple[str, List[int]]:
        """Collect text-forced out-degree-1 DFA string and re-tokenize (GaaD-style forcing)."""
        text = self._decode(prefix_ids)
        sid = self.dfa.start_id if not text else self.dfa.step_text(self.dfa.start_id, text)
        if sid is None or self.dfa.is_accept(sid):
            return "", []
        forced_chars: List[str] = []
        cur_sid = sid
        while cur_sid is not None and not self.dfa.is_accept(cur_sid):
            hint = self.dfa.legal_first_chars_hint(cur_sid)
            if hint is None or len(hint) != 1:
                break
            ch = next(iter(hint))
            nxt_sid = self.dfa.step_char(cur_sid, ch)
            if nxt_sid is None:
                break
            forced_chars.append(ch)
            cur_sid = nxt_sid
        forced_text = "".join(forced_chars)
        if not forced_text:
            return "", []
        tok_ids = [t for t in self._encode_text(forced_text) if 0 <= t < self.vocab_size_tok]
        return forced_text, tok_ids

    def compare_decoding_modes(
        self,
        raw_logits_fn: Callable[[Sequence[int]], Sequence[float]],
        *,
        padded_vocab_size: Optional[int] = None,
    ) -> dict:
        """Pure-CPU ablation comparing constrained AR vs ``bit_exact_jump_forward`` vs ``text_forced_gaad_mode``."""

        def _argmax(probs: Sequence[float]) -> int:
            best_i = 0
            best_v = -1.0
            for i, p in enumerate(probs):
                if p > best_v:
                    best_v = p
                    best_i = i
            return best_i

        def _run_constrained_ar() -> Tuple[List[int], List[List[float]]]:
            self.reset()
            gen: List[int] = []
            step_probs: List[List[float]] = []
            while len(gen) < self.max_tokens:
                allowed, _ = self.allowed_ids_for_step(gen)
                raw = list(raw_logits_fn(gen))
                if padded_vocab_size is not None and len(raw) < padded_vocab_size:
                    raw.extend([0.0] * (padded_vocab_size - len(raw)))
                _, probs, _ = apply_padded_mask_list(raw, allowed, vocab_size_tok=self.vocab_size_tok)
                step_probs.append(probs)
                tok = _argmax(probs)
                gen.append(tok)
                if tok in self.eos_set:
                    break
            return gen, step_probs

        def _run_bit_exact_jf(ar_probs_by_step: Sequence[Sequence[float]]) -> dict:
            self.reset()
            self.set_decoding_mode("bit_exact_jump_forward")
            gen: List[int] = []
            kl_list: List[float] = []
            tv_list: List[float] = []
            jf_events = 0
            main_steps = 0
            while len(gen) < self.max_tokens:
                allowed = self.allowed_ids_readonly(gen)
                if len(allowed) == 1 and allowed[0] not in self.eos_set:
                    tok = allowed[0]
                    jf_events += 1
                    idx = len(gen)
                    if idx < len(ar_probs_by_step):
                        p_ar = ar_probs_by_step[idx]
                        p_t = max(1e-12, float(p_ar[tok]))
                        kl_list.append(max(0.0, -math.log(p_t)))
                        tv_list.append(max(0.0, 1.0 - float(p_ar[tok])))
                    gen.append(tok)
                    continue
                raw = list(raw_logits_fn(gen))
                if padded_vocab_size is not None and len(raw) < padded_vocab_size:
                    raw.extend([0.0] * (padded_vocab_size - len(raw)))
                _, probs, _ = apply_padded_mask_list(raw, allowed, vocab_size_tok=self.vocab_size_tok)
                main_steps += 1
                tok = _argmax(probs)
                gen.append(tok)
                if tok in self.eos_set:
                    break
            self.jump_forward_events = jf_events
            return {
                "mode": "bit_exact_jump_forward",
                "tokens": gen,
                "text": self._decode(gen),
                "main_steps": main_steps,
                "jump_events": jf_events,
                "max_kl_shift": max(kl_list, default=0.0),
                "mean_kl_shift": sum(kl_list) / max(1, len(kl_list)),
                "max_tv_shift": max(tv_list, default=0.0),
            }

        def _run_text_forced_gaad() -> dict:
            self.reset()
            self.set_decoding_mode("text_forced_gaad_mode")
            gen: List[int] = []
            kl_list: List[float] = []
            tv_list: List[float] = []
            forcing_events = 0
            bpe_collapse_events = 0
            main_steps = 0
            while len(gen) < self.max_tokens:
                forced_txt, forced_toks = self.collect_gaad_text_forced_tokens(gen)
                if forced_toks:
                    appended = 0
                    for ft in forced_toks:
                        if len(gen) >= self.max_tokens:
                            break
                        allowed_at = self.allowed_ids_readonly(gen)
                        if ft not in allowed_at:
                            break
                        forcing_events += 1
                        if len(allowed_at) > 1:
                            bpe_collapse_events += 1
                        raw_at = list(raw_logits_fn(gen))
                        if padded_vocab_size is not None and len(raw_at) < padded_vocab_size:
                            raw_at.extend([0.0] * (padded_vocab_size - len(raw_at)))
                        _, p_ar_at, _ = apply_padded_mask_list(
                            raw_at, allowed_at, vocab_size_tok=self.vocab_size_tok
                        )
                        p_ft = max(1e-12, float(p_ar_at[ft]))
                        kl_list.append(max(0.0, -math.log(p_ft)))
                        tv_list.append(max(0.0, 1.0 - float(p_ar_at[ft])))
                        gen.append(ft)
                        appended += 1
                    if appended > 0:
                        continue
                allowed = self.allowed_ids_readonly(gen)
                raw = list(raw_logits_fn(gen))
                if padded_vocab_size is not None and len(raw) < padded_vocab_size:
                    raw.extend([0.0] * (padded_vocab_size - len(raw)))
                _, probs, _ = apply_padded_mask_list(raw, allowed, vocab_size_tok=self.vocab_size_tok)
                main_steps += 1
                tok = _argmax(probs)
                gen.append(tok)
                if tok in self.eos_set:
                    break
            self.gaad_forcing_events = forcing_events
            self.gaad_kl_shifts = list(kl_list)
            self.gaad_tv_shifts = list(tv_list)
            return {
                "mode": "text_forced_gaad_mode",
                "tokens": gen,
                "text": self._decode(gen),
                "main_steps": main_steps,
                "forcing_events": forcing_events,
                "bpe_collapse_events": bpe_collapse_events,
                "max_kl_shift": round(max(kl_list, default=0.0), 6),
                "mean_kl_shift": round(sum(kl_list) / max(1, len(kl_list)), 6),
                "max_tv_shift": round(max(tv_list, default=0.0), 6),
            }

        ar_tokens, ar_probs = _run_constrained_ar()
        jf_res = _run_bit_exact_jf(ar_probs)
        gaad_res = _run_text_forced_gaad()
        return {
            "constrained_ar_tokens": ar_tokens,
            "constrained_ar_text": self._decode(ar_tokens),
            "bit_exact_jump_forward": jf_res,
            "text_forced_gaad_mode": gaad_res,
            "bit_exact_ar_parity": (jf_res["tokens"] == ar_tokens),
        }


def build_tropical_schema_processor_v3(
    tokenizer: Any,
    allowed_tools: Mapping[str, dict],
    *,
    strict_closing: bool = True,
    max_tokens: int = 96,
    vocab_size_tok: Optional[int] = None,
    decoding_mode: str = "bit_exact_jump_forward",
    max_ref_depth: int = 8,
    max_schema_depth: int = 16,
    max_whitespace_cnt: int = 32,
) -> TropicalSchemaLogitsProcessorV3:
    return TropicalSchemaLogitsProcessorV3(
        tokenizer,
        allowed_tools,
        strict_closing=strict_closing,
        max_tokens=max_tokens,
        vocab_size_tok=vocab_size_tok,
        decoding_mode=decoding_mode,
        max_ref_depth=max_ref_depth,
        max_schema_depth=max_schema_depth,
        max_whitespace_cnt=max_whitespace_cnt,
    )


def benchmark_tropical_v3(
    tokenizer: Any,
    cases: Sequence[dict],
    *,
    max_tokens: int = 128,
) -> dict:
    """Measure compile latency, per-step masking latency, and zero_valid_pruned across schemas."""
    _build_vocab_index_v2(tokenizer)
    precomp_ms: List[float] = []
    step_us: List[float] = []
    all_zero_pruned = True
    case_results: List[dict] = []
    eos_set = _eos_ids(tokenizer)

    for case in cases:
        allowed_tools = case["allowed_tools"]
        tool_name = case["tool_name"]
        values = case["values"]
        body_json = json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        full_call = f'{PREFIX_TEXT[:-1]}{body_json},"name":"{tool_name}{TAIL_BODY}'
        gold_ids = [int(i) for i in tokenizer.encode(full_call, add_special_tokens=False)]
        budget = max(max_tokens, len(gold_ids) + 4)

        t0 = time.perf_counter()
        proc = TropicalSchemaLogitsProcessorV3(tokenizer, allowed_tools, max_tokens=budget)
        pre_ms = (time.perf_counter() - t0) * 1000.0
        precomp_ms.append(pre_ms)

        pruned = False
        prefix: List[int] = []
        for tok in gold_ids:
            allowed, dt_us = proc.allowed_ids_for_step(prefix)
            step_us.append(dt_us)
            if tok not in allowed:
                pruned = True
            prefix.append(tok)
        allowed_eos, dt_us = proc.allowed_ids_for_step(prefix)
        step_us.append(dt_us)
        if not (set(allowed_eos) & eos_set):
            pruned = True
        if pruned:
            all_zero_pruned = False
        case_results.append({
            "item_id": case.get("item_id"),
            "precomp_ms": round(pre_ms, 3),
            "n_tokens": len(gold_ids),
            "pruned": pruned,
            "mean_us": round(sum(proc.step_mask_times_us) / max(1, len(proc.step_mask_times_us)), 2),
        })

    s_us = sorted(step_us)
    return {
        "n_cases": len(cases),
        "n_steps": len(step_us),
        "zero_valid_pruned": all_zero_pruned,
        "precompute_mean_ms": round(sum(precomp_ms) / max(1, len(precomp_ms)), 3),
        "precompute_max_ms": round(max(precomp_ms, default=0.0), 3),
        "tropical_v3_mean_us": round(sum(step_us) / max(1, len(step_us)), 2),
        "tropical_v3_median_us": round(s_us[len(s_us) // 2], 2) if s_us else 0.0,
        "cases": case_results,
    }


class _SyntheticBPETokenizer:
    """Pure-CPU deterministic BPE-like tokenizer fixture (zero torch/transformers)."""

    eos_token_id = 1
    pad_token_id = 0

    def __init__(self, extra_tokens: Sequence[str] = ()) -> None:
        base = [
            "<pad>",
            "<eos>",
            "<tool_call>",
            "</tool_call>",
            "\n",
            '"arguments"',
            '"name"',
            '{"arguments": {',
            '"}\n</tool_call>',
            '", "',
            '": "',
            '":',
            '","',
            "arguments",
            "arg",
            "uments",
            "name",
            "true",
            "false",
            "null",
        ]
        ascii_chars = [chr(c) for c in range(32, 127)]
        seen: set[str] = set()
        tokens: List[str] = []
        for t in list(base) + list(extra_tokens) + ascii_chars:
            if t not in seen:
                seen.add(t)
                tokens.append(t)
        self._id_to_tok = list(tokens)
        self._tok_to_id = {t: i for i, t in enumerate(tokens)}
        self._sorted_multi = sorted(
            [t for t in tokens if len(t) > 1], key=lambda s: (-len(s), s)
        )

    def __len__(self) -> int:
        return len(self._id_to_tok)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok_to_id)

    def convert_tokens_to_string(self, tokens: Sequence[str]) -> str:
        return "".join(tokens)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched: Optional[str] = None
            for tok in self._sorted_multi:
                if text.startswith(tok, i):
                    matched = tok
                    break
            if matched is not None:
                out.append(self._tok_to_id[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self._tok_to_id:
                    raise KeyError(f"Unencodable char {ch!r}")
                out.append(self._tok_to_id[ch])
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        for tid in ids:
            t = self._id_to_tok[int(tid)]
            if skip_special_tokens and t in ("<pad>", "<eos>"):
                continue
            out.append(t)
        return "".join(out)


def run_selftest() -> dict:
    """Comprehensive pure-CPU verification of TropicalSchemaDFAV3 & ProcessorV3."""
    torch_was_loaded = "torch" in sys.modules
    checks: Dict[str, bool] = {}

    # 1. k=8 (and k=16) required keys + arbitrary key permutations + duplicate/missing rejection
    k8_props = {
        f"key_{i}": (
            {"type": "string"} if i % 4 == 0 else
            {"type": "integer"} if i % 4 == 1 else
            {"type": "boolean"} if i % 4 == 2 else
            {"type": "number"}
        )
        for i in range(8)
    }
    k8_req = [f"key_{i}" for i in range(8)]
    k8_tool = {
        "name": "k8_exact_dp",
        "parameters": {"type": "object", "properties": k8_props, "required": k8_req},
    }
    k8_other = {
        "name": "other_tool",
        "parameters": {"type": "object", "properties": {"z": {"type": "integer"}}, "required": ["z"]},
    }
    t_k8_0 = time.perf_counter()
    dfa_k8 = ToolSchemaDFAV3({"k8_exact_dp": k8_tool, "other_tool": k8_other}, forbid_extra=True)
    k8_compile_ms = (time.perf_counter() - t_k8_0) * 1000.0

    k8_vals = {
        "key_0": "v0", "key_1": 11, "key_2": True, "key_3": 3.5,
        "key_4": "v4", "key_5": -5, "key_6": False, "key_7": 7.25e-1,
    }
    rev_keys = list(reversed(k8_req))
    rot_keys = k8_req[3:] + k8_req[:3]
    alt_keys = k8_req[::2] + k8_req[1::2]
    k8_perm_ok = True
    for order in (k8_req, rev_keys, rot_keys, alt_keys):
        body = json.dumps({k: k8_vals[k] for k in order}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        call = f'{PREFIX_TEXT[:-1]}{body},"name":"k8_exact_dp{TAIL_BODY}'
        if not dfa_k8.accepts(call):
            k8_perm_ok = False
    # Missing required key_7 and duplicate key_0 must reject
    missing_body = json.dumps({k: k8_vals[k] for k in k8_req[:-1]}, separators=(",", ":"), allow_nan=False)
    dup_body = '{"key_0":"a","key_0":"b","key_1":1,"key_2":true,"key_3":1,"key_4":"c","key_5":2,"key_6":false,"key_7":3}'
    wrong_tool_body = json.dumps(k8_vals, separators=(",", ":"), allow_nan=False)
    k8_neg_ok = (
        not dfa_k8.accepts(f'{PREFIX_TEXT[:-1]}{missing_body},"name":"k8_exact_dp{TAIL_BODY}')
        and not dfa_k8.accepts(f'{PREFIX_TEXT[:-1]}{dup_body},"name":"k8_exact_dp{TAIL_BODY}')
        and not dfa_k8.accepts(f'{PREFIX_TEXT[:-1]}{wrong_tool_body},"name":"other_tool{TAIL_BODY}')
    )

    # Also verify k=16 lazy compilation without 2^16 materialization
    k16_props = {f"p{i:02d}": {"type": "integer"} for i in range(16)}
    k16_req = [f"p{i:02d}" for i in range(10)]
    k16_tool = {"name": "k16_dp", "parameters": {"type": "object", "properties": k16_props, "required": k16_req}}
    t_k16_0 = time.perf_counter()
    dfa_k16 = ToolSchemaDFAV3({"k16_dp": k16_tool})
    k16_compile_ms = (time.perf_counter() - t_k16_0) * 1000.0
    k16_perm_dict = {f"p{i:02d}": i for i in reversed(range(16))}
    k16_call = f'{PREFIX_TEXT[:-1]}{json.dumps(k16_perm_dict, separators=(",", ":"), allow_nan=False)},"name":"k16_dp{TAIL_BODY}'
    k16_ok = dfa_k16.accepts(k16_call) and k16_compile_ms < 25.0
    checks["1_k8_and_k16_visited_mask_dp"] = bool(k8_perm_ok and k8_neg_ok and k16_ok)

    # 2. Bounded acyclic $defs/$ref resolution (diamond DAG valid + cyclic & depth cap fail-closed)
    valid_ref_schema = {
        "$defs": {
            "Coord": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            },
            "Label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "PointPair": {
                "type": "object",
                "properties": {
                    "src": {"$ref": "#/$defs/Coord"},
                    "dst": {"$ref": "#/$defs/Coord"},
                    "tag": {"$ref": "#/$defs/Label"},
                },
                "required": ["src", "dst"],
            },
        },
        "$ref": "#/$defs/PointPair",
    }
    ref_tool = {"name": "route_box", "parameters": valid_ref_schema}
    dfa_ref = ToolSchemaDFAV3({"route_box": ref_tool}, max_ref_depth=6)
    ref_call = (
        f'{PREFIX_TEXT[:-1]}'
        '{"dst":{"y":2.0,"x":1.0},"tag":null,"src":{"x":0.0,"y":0.0}},'
        f'"name":"route_box{TAIL_BODY}'
    )
    ref_call_str = (
        f'{PREFIX_TEXT[:-1]}'
        '{"src":{"x":1,"y":2},"dst":{"x":3,"y":4},"tag":"ok"},'
        f'"name":"route_box{TAIL_BODY}'
    )
    ref_bad = (
        f'{PREFIX_TEXT[:-1]}'
        '{"src":{"x":1},"dst":{"x":3,"y":4}},'
        f'"name":"route_box{TAIL_BODY}'
    )
    ref_valid_ok = dfa_ref.accepts(ref_call) and dfa_ref.accepts(ref_call_str) and not dfa_ref.accepts(ref_bad)

    cyclic_self = {"$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}}, "$ref": "#/$defs/Node"}
    cyclic_mutual = {
        "$defs": {
            "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}},
        },
        "$ref": "#/$defs/A",
    }
    deep_chain = {
        "$defs": {
            "L1": {"type": "object", "properties": {"v": {"$ref": "#/$defs/L2"}}},
            "L2": {"type": "object", "properties": {"v": {"$ref": "#/$defs/L3"}}},
            "L3": {"type": "object", "properties": {"v": {"type": "integer"}}},
        },
        "$ref": "#/$defs/L1",
    }
    cycle_rejected = False
    try:
        ToolSchemaDFAV3({"cyc": {"name": "cyc", "parameters": cyclic_self}})
    except SchemaCycleError:
        try:
            ToolSchemaDFAV3({"cyc2": {"name": "cyc2", "parameters": cyclic_mutual}})
        except SchemaCycleError:
            cycle_rejected = True

    depth_rejected = False
    try:
        ToolSchemaDFAV3({"deep": {"name": "deep", "parameters": deep_chain}}, max_ref_depth=2)
    except SchemaDepthError:
        depth_rejected = True
    # Boundary check: max_ref_depth=3 permits exactly 3 hops cleanly
    _ = ToolSchemaDFAV3({"deep3": {"name": "deep3", "parameters": deep_chain}}, max_ref_depth=3)

    ext_rejected = False
    try:
        ToolSchemaDFAV3({"ext": {"name": "ext", "parameters": {"$ref": "https://example.com/s.json"}}})
    except SchemaResolutionError:
        ext_rejected = True

    checks["2_defs_ref_diamond_valid_and_cycle_depth_fail_closed"] = bool(
        ref_valid_ok and cycle_rejected and depth_rejected and ext_rejected
    )

    # 3. Incremental delta updates (catalog & prefix) + rewind bit-equivalence against cold rebuild
    tok = _SyntheticBPETokenizer(extra_tokens=(
        "k8_exact_dp", "route_box", "alpha_tool", "beta_tool", "gamma_tool", "key_0", "key_1"
    ))
    tools_e0 = {"alpha_tool": {"name": "alpha_tool", "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["a"]}}}
    tools_e1 = {**tools_e0, "beta_tool": {"name": "beta_tool", "parameters": {"type": "object", "properties": {"x": {"type": "boolean"}, "y": {"type": "number"}}, "required": ["x"]}}}
    tools_e2 = {"beta_tool": tools_e1["beta_tool"], "gamma_tool": {"name": "gamma_tool", "parameters": {"type": "object", "properties": {"g": {"type": "integer"}}, "required": ["g"]}}}

    proc_inc = TropicalSchemaLogitsProcessorV3(tok, tools_e0, max_tokens=120)
    t_d0 = time.perf_counter()
    ep_cat1 = proc_inc.delta_update_catalog(add_tools={"beta_tool": tools_e1["beta_tool"]})
    delta_cat_ms = (time.perf_counter() - t_d0) * 1000.0
    ep_cat2 = proc_inc.delta_update_catalog(add_tools={"gamma_tool": tools_e2["gamma_tool"]}, remove_tools=["alpha_tool"])

    # Prefix delta_advance + rewind_to_epoch on epoch 2 (gamma_tool)
    sample_gamma = f'{PREFIX_TEXT[:-1]}{{"g":42}},"name":"gamma_tool{TAIL_BODY}'
    gamma_ids = tok.encode(sample_gamma)
    mid = len(gamma_ids) // 2
    ep_pref1 = proc_inc.delta_advance(gamma_ids[:mid])
    allowed_after_delta, _ = proc_inc.allowed_ids_for_step(gamma_ids[:mid])
    ep_pref2 = proc_inc.delta_advance(gamma_ids[mid:])
    assert ep_pref2 > ep_pref1
    proc_inc.rewind_to_epoch(ep_pref1)
    allowed_after_pref_rewind, _ = proc_inc.allowed_ids_for_step(gamma_ids[:mid])

    # Cold rebuild comparisons at epoch 2 (gamma_tool) and after rewind to epoch 1 (tools_e1) and epoch 0 (tools_e0)
    cold_e2 = TropicalSchemaLogitsProcessorV3(tok, tools_e2, max_tokens=120)
    cold_e2_allowed, _ = cold_e2.allowed_ids_for_step(gamma_ids[:mid])

    proc_inc.rewind_to_epoch(ep_cat1)
    cold_e1 = TropicalSchemaLogitsProcessorV3(tok, tools_e1, max_tokens=120)
    sample_beta = f'{PREFIX_TEXT[:-1]}{{"x":true,"y":1.25}},"name":"beta_tool{TAIL_BODY}'
    beta_ids = tok.encode(sample_beta)
    bit_eq_e1 = True
    for pos in range(len(beta_ids) + 1):
        p_ids = beta_ids[:pos]
        a_inc, _ = proc_inc.allowed_ids_for_step(p_ids)
        a_cold, _ = cold_e1.allowed_ids_for_step(p_ids)
        if a_inc != a_cold:
            bit_eq_e1 = False
            break

    proc_inc.rewind_to_epoch(0)
    cold_e0 = TropicalSchemaLogitsProcessorV3(tok, tools_e0, max_tokens=120)
    sample_alpha = f'{PREFIX_TEXT[:-1]}{{"a":"hi","b":7}},"name":"alpha_tool{TAIL_BODY}'
    alpha_ids = tok.encode(sample_alpha)
    bit_eq_e0 = True
    for pos in range(len(alpha_ids) + 1):
        p_ids = alpha_ids[:pos]
        a_inc, _ = proc_inc.allowed_ids_for_step(p_ids)
        a_cold, _ = cold_e0.allowed_ids_for_step(p_ids)
        if a_inc != a_cold:
            bit_eq_e0 = False
            break

    # Verify unchanged tool schemas were reused (not recompiled!)
    reused_unchanged = proc_inc.dfa.reuse_count >= 2
    checks["3_delta_update_and_rewind_bit_equivalence"] = bool(
        allowed_after_delta == allowed_after_pref_rewind == cold_e2_allowed
        and bit_eq_e1
        and bit_eq_e0
        and reused_unchanged
    )

    # 4. Padded-vocab tail-zeroing guard ([vocab_size_tok, padded_vocab_size))
    v_tok = len(tok)
    v_pad = ((v_tok + 63) // 64) * 64 + 32  # force unaligned boundary + extra trailing words
    proc_pad = TropicalSchemaLogitsProcessorV3(tok, tools_e0, vocab_size_tok=v_tok, max_tokens=120)
    allowed_pad, _ = proc_pad.allowed_ids_for_step([])
    bitmask = proc_pad.build_padded_bitmask(allowed_pad, v_pad)
    # Verify every bit in [v_tok, v_pad) is 0
    tail_bits_zero = all(((bitmask[b >> 5] >> (b & 31)) & 1) == 0 for b in range(v_tok, v_pad))
    # Adversarial logits with +1e6 in padded tail [v_tok, v_pad)
    adv_scores = [0.5] * v_tok + [1_000_000.0] * (v_pad - v_tok)
    masked_scores = proc_pad._apply_mask(adv_scores, allowed_pad)
    tail_logits_inf = all(math.isinf(masked_scores[i]) and masked_scores[i] < 0 for i in range(v_tok, v_pad))
    checks["4_padded_vocab_tail_zeroing_guard"] = bool(
        tail_bits_zero
        and tail_logits_inf
        and proc_pad.last_padded_tail_zeroed
        and proc_pad.last_padded_tail_max_prob == 0.0
    )

    # 5. bit_exact_jump_forward vs text_forced_gaad_mode comparison
    jf_tok = _SyntheticBPETokenizer()
    jf_tools = {
        "ping": {
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": {"host": {"type": "string", "enum": ["srv01", "srv02"]}},
                "required": ["host"],
            },
        }
    }
    proc_mode = TropicalSchemaLogitsProcessorV3(jf_tok, jf_tools, max_tokens=64)
    ping_tok = jf_tok.get_vocab()['"arguments"'] if '"arguments"' in jf_tok.get_vocab() else 0

    def _mock_logits(prefix_ids: Sequence[int]) -> List[float]:
        # Provide well-defined finite scores with non-degenerate preferences across BPE splits
        scores = [-2.0] * len(jf_tok)
        vmap = jf_tok.get_vocab()
        for tok_str, bias in (
            ('{"arguments": {', 3.0),
            ('"arguments"', 2.5),
            ("arg", 3.1),  # splits "arguments" differently -> triggers BPE shift in GaaD mode!
            ("s", 1.0),
            ("r", 1.2),
            ("v", 1.0),
            ("0", 1.0),
            ("1", 2.0),
            ('"', 1.5),
            ("ping", 3.0),
            ('"}\n</tool_call>', 2.5),
        ):
            if tok_str in vmap:
                scores[vmap[tok_str]] = bias
        return scores

    mode_res = proc_mode.compare_decoding_modes(_mock_logits)
    jf_ok = (
        mode_res["bit_exact_ar_parity"] is True
        and mode_res["bit_exact_jump_forward"]["max_kl_shift"] == 0.0
        and mode_res["bit_exact_jump_forward"]["max_tv_shift"] == 0.0
        and mode_res["bit_exact_jump_forward"]["jump_events"] >= 1
    )
    gaad_ok = (
        mode_res["text_forced_gaad_mode"]["forcing_events"] >= 1
        and mode_res["text_forced_gaad_mode"]["bpe_collapse_events"] >= 1
        and mode_res["text_forced_gaad_mode"]["max_kl_shift"] > 0.0
        and mode_res["text_forced_gaad_mode"]["max_tv_shift"] > 0.0
    )
    checks["5_jump_forward_bit_exact_vs_gaad_shift"] = bool(jf_ok and gaad_ok)

    # 6. Pure-CPU benchmark across k=8 and $defs/$ref
    bench_cases = [
        {
            "item_id": "k8_perm_rev",
            "allowed_tools": {"k8_exact_dp": k8_tool, "other_tool": k8_other},
            "tool_name": "k8_exact_dp",
            "values": {k: k8_vals[k] for k in rev_keys},
        },
        {
            "item_id": "defs_ref_diamond",
            "allowed_tools": {"route_box": ref_tool},
            "tool_name": "route_box",
            "values": {"dst": {"y": 2.0, "x": 1.0}, "tag": "ok", "src": {"x": 0.0, "y": 0.0}},
        },
    ]
    bench_res = benchmark_tropical_v3(tok, bench_cases, max_tokens=160)
    checks["6_cpu_benchmark_zero_valid_pruned"] = bool(bench_res["zero_valid_pruned"])

    torch_imported_by_selftest = ("torch" in sys.modules) and not torch_was_loaded
    all_pass = all(checks.values()) and (not torch_imported_by_selftest)
    return {
        "all_pass": all_pass,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
        "torch_imported_by_selftest": torch_imported_by_selftest,
        "checks": checks,
        "telemetry": {
            "k8_compile_ms": round(k8_compile_ms, 3),
            "k16_compile_ms": round(k16_compile_ms, 3),
            "catalog_delta_update_ms": round(delta_cat_ms, 3),
            "compiled_tools_count": proc_inc.dfa.compile_count,
            "reused_tools_count": proc_inc.dfa.reuse_count,
            "vocab_size_tok": v_tok,
            "padded_vocab_size": v_pad,
            "bit_exact_jf_events": mode_res["bit_exact_jump_forward"]["jump_events"],
            "bit_exact_jf_max_kl_shift": mode_res["bit_exact_jump_forward"]["max_kl_shift"],
            "gaad_forcing_events": mode_res["text_forced_gaad_mode"]["forcing_events"],
            "gaad_bpe_collapse_events": mode_res["text_forced_gaad_mode"]["bpe_collapse_events"],
            "gaad_max_kl_shift": mode_res["text_forced_gaad_mode"]["max_kl_shift"],
            "gaad_max_tv_shift": mode_res["text_forced_gaad_mode"]["max_tv_shift"],
            "bench_precompute_mean_ms": bench_res["precompute_mean_ms"],
            "bench_step_mean_us": bench_res["tropical_v3_mean_us"],
            "bench_step_median_us": bench_res["tropical_v3_median_us"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="TropicalSchemaDFAV3 & TropicalSchemaLogitsProcessorV3 selftest (pure CPU)."
    )
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU WS-3 verification suite.")
    ns = ap.parse_args(argv)
    if not ns.selftest:
        ap.error("Specify --selftest")
    res = run_selftest()
    print(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
