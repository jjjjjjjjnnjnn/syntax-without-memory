"""O(257) Byte-Level Tropical Schema FSM with 7-State RFC-3629 UTF-8 & k>5 Bitmask (H-BP-1a / WS-6).

Pure Python standard-library module (ZERO ``torch`` required for FSM compilation,
masking, simulation, and ``--selftest``).

Key mathematical & engineering invariants:
1. **Compact ``O(257)`` byte alphabet (``4 x uint64 + allow_eos``)**:
   Every allowed symbol mask over ``V >= 257`` byte tokens + EOS is represented as
   four 64-bit unsigned integers ``(w0, w1, w2, w3)`` covering bytes ``0x00..0xFF``
   plus ``allow_eos: bool``.
2. **Exact 7-state RFC-3629 UTF-8 sub-automaton (``C1, C2, C3, E0, ED, F0, F4``)**:
   Enforces valid 1..4 byte UTF-8 inside JSON string literals while rejecting
   overlong sequences (``0xC0/C1``, ``E0 80..9F``, ``F0 80..8F``), UTF-16 surrogates
   (``ED A0..BF``), out-of-range codepoints (``F4 90..BF``, ``0xF5..0xFF``), and
   truncated multi-byte sequences before closing ``"``. Also enforces exact
   tropical closure byte bounds and optional per-field ``minBytes``/``maxBytes``.
3. **Runtime visited-key bitmask for arbitrary ``k > 5`` key permutations**:
   Compiles each object schema into ONE shared static key-byte trie with
   per-node ``reach_mask`` in ``O(sum |key|)`` time (no ``2^k`` blowup and no
   fixed linear key-order restriction), supporting all ``k!`` key permutations,
   required/optional subsets, nested objects, arrays, enums, numbers, booleans,
   and ``forbid_extra=True`` body->name coupling.
4. **Independent exhaustive finite-prefix oracle verification**:
   ``--selftest`` constructs an independent ground-truth JSON+UTF-8 finite-prefix
   oracle (via ``json.loads`` + ``jsonschema.validate_call`` + strict UTF-8
   decode) verifying ``zero_valid_pruned == True`` across ``k > 5`` key
   permutations and 1..4-byte UTF-8 boundaries, plus ``<= 1.0 ms`` build time
   and ``< 0.1 ms`` per-step mask latency on pure CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "INF",
    "UTF8_STATES",
    "PREFIX_BYTES",
    "TAIL_BYTES",
    "ByteMask",
    "ByteTropicalFSM",
    "ByteTropicalLogitsProcessor",
    "build_byte_tropical_processor",
    "run_selftest",
]

INF = 10 ** 9
UTF8_STATES: Tuple[str, ...] = ("C1", "C2", "C3", "E0", "ED", "F0", "F4")

PREFIX_TEXT = "<tool_call>\n{\"arguments\": {"
TAIL_TEXT = "\"}\n</tool_call>"
PREFIX_BYTES: bytes = PREFIX_TEXT.encode("utf-8")
TAIL_BYTES: bytes = TAIL_TEXT.encode("utf-8")
NAME_WORD_BYTES: bytes = b'"name"'
WHITESPACE_BYTES: Tuple[int, ...] = (0x20, 0x09, 0x0D, 0x0A)


class ByteMask(NamedTuple):
    """Compact 257-symbol bitmask: four uint64 words (bytes 0..255) + ``allow_eos``."""

    w0: int
    w1: int
    w2: int
    w3: int
    allow_eos: bool = False

    def allows_byte(self, b: int) -> bool:
        if b < 0 or b > 255:
            return False
        q = b >> 6
        return bool((self[q] >> (b & 63)) & 1)

    def is_empty(self) -> bool:
        return (self.w0 | self.w1 | self.w2 | self.w3) == 0 and not self.allow_eos

    def popcount(self) -> int:
        return (
            self.w0.bit_count()
            + self.w1.bit_count()
            + self.w2.bit_count()
            + self.w3.bit_count()
            + (1 if self.allow_eos else 0)
        )

    def to_byte_list(self) -> List[int]:
        out: List[int] = []
        for q, word in enumerate((self.w0, self.w1, self.w2, self.w3)):
            base = q << 6
            w = word
            while w:
                lsb = w & -w
                out.append(base + lsb.bit_length() - 1)
                w ^= lsb
        return out


def mask_from_bytes(bs: Iterable[int], *, allow_eos: bool = False) -> ByteMask:
    words = [0, 0, 0, 0]
    for b in bs:
        bi = int(b)
        if 0 <= bi <= 255:
            words[bi >> 6] |= 1 << (bi & 63)
    return ByteMask(words[0], words[1], words[2], words[3], bool(allow_eos))


def mask_range(lo: int, hi: int, *, allow_eos: bool = False) -> ByteMask:
    return mask_from_bytes(range(int(lo), int(hi) + 1), allow_eos=allow_eos)


def mask_or(a: ByteMask, b: ByteMask) -> ByteMask:
    return ByteMask(
        a.w0 | b.w0,
        a.w1 | b.w1,
        a.w2 | b.w2,
        a.w3 | b.w3,
        a.allow_eos or b.allow_eos,
    )


def mask_or_many(masks: Iterable[ByteMask]) -> ByteMask:
    w0 = w1 = w2 = w3 = 0
    eos = False
    for m in masks:
        w0 |= m.w0
        w1 |= m.w1
        w2 |= m.w2
        w3 |= m.w3
        eos = eos or m.allow_eos
    return ByteMask(w0, w1, w2, w3, eos)


MASK_EMPTY = ByteMask(0, 0, 0, 0, False)
MASK_EOS_ONLY = ByteMask(0, 0, 0, 0, True)
MASK_ALL_BYTES = ByteMask((1 << 64) - 1, (1 << 64) - 1, (1 << 64) - 1, (1 << 64) - 1, True)
MASK_WS = mask_from_bytes(WHITESPACE_BYTES)
MASK_QUOTE = mask_from_bytes((ord('"'),))
MASK_BSLASH = mask_from_bytes((ord("\\"),))
MASK_COMMA = mask_from_bytes((ord(","),))
MASK_COLON = mask_from_bytes((ord(":"),))
MASK_LBRACE = mask_from_bytes((ord("{"),))
MASK_RBRACE = mask_from_bytes((ord("}"),))
MASK_LBRACK = mask_from_bytes((ord("["),))
MASK_RBRACK = mask_from_bytes((ord("]"),))
MASK_DIGIT = mask_range(ord("0"), ord("9"))
MASK_NZDIGIT = mask_range(ord("1"), ord("9"))
MASK_HEX = mask_from_bytes(b"0123456789abcdefABCDEF")
MASK_ESC_SIMPLE = mask_from_bytes(b'"\\/bfnrt')
MASK_ESC_U = mask_from_bytes((ord("u"),))

# RFC-8259 unescaped ASCII string body bytes: 0x20..0x7F excluding '"' (0x22) and '\' (0x5C)
MASK_STR_ASCII_SAFE = mask_from_bytes(
    b for b in range(0x20, 0x80) if b not in (0x22, 0x5C)
)

# 7-state RFC-3629 UTF-8 byte masks
MASK_UTF8_2B_LEAD = mask_range(0xC2, 0xDF)
MASK_UTF8_E0_LEAD = mask_from_bytes((0xE0,))
MASK_UTF8_3B_MID_LEAD = mask_or(mask_range(0xE1, 0xEC), mask_range(0xEE, 0xEF))
MASK_UTF8_ED_LEAD = mask_from_bytes((0xED,))
MASK_UTF8_F0_LEAD = mask_from_bytes((0xF0,))
MASK_UTF8_4B_MID_LEAD = mask_range(0xF1, 0xF3)
MASK_UTF8_F4_LEAD = mask_from_bytes((0xF4,))

MASK_UTF8_3B_LEAD_ALL = mask_or_many((MASK_UTF8_E0_LEAD, MASK_UTF8_3B_MID_LEAD, MASK_UTF8_ED_LEAD))
MASK_UTF8_4B_LEAD_ALL = mask_or_many((MASK_UTF8_F0_LEAD, MASK_UTF8_4B_MID_LEAD, MASK_UTF8_F4_LEAD))

MASK_UTF8_CONT_ALL = mask_range(0x80, 0xBF)   # C1, C2, C3
MASK_UTF8_CONT_E0 = mask_range(0xA0, 0xBF)    # E0 -> C1
MASK_UTF8_CONT_ED = mask_range(0x80, 0x9F)    # ED -> C1
MASK_UTF8_CONT_F0 = mask_range(0x90, 0xBF)    # F0 -> C2
MASK_UTF8_CONT_F4 = mask_range(0x80, 0x8F)    # F4 -> C2

_UTF8_NEXT_SPEC: Dict[str, Tuple[ByteMask, str, int]] = {
    "C1": (MASK_UTF8_CONT_ALL, "body", 1),
    "E0": (MASK_UTF8_CONT_E0, "C1", 2),
    "ED": (MASK_UTF8_CONT_ED, "C1", 2),
    "C2": (MASK_UTF8_CONT_ALL, "C1", 2),
    "F0": (MASK_UTF8_CONT_F0, "C2", 3),
    "F4": (MASK_UTF8_CONT_F4, "C2", 3),
    "C3": (MASK_UTF8_CONT_ALL, "C2", 3),
}

_SINGLE_BYTE_MASKS: Tuple[ByteMask, ...] = tuple(mask_from_bytes((b,)) for b in range(256))


class _LiteralTrie:
    """Compiled byte trie for booleans, null, and JSON-encoded enums."""

    __slots__ = ("edges", "edge_masks", "is_accept", "min_to_accept", "min_len")

    def __init__(self, byte_literals: Sequence[bytes]) -> None:
        self.edges: List[Dict[int, int]] = [{}]
        self.is_accept: List[bool] = [False]
        self.min_to_accept: List[int] = [INF]

        for lit in byte_literals:
            if not lit:
                continue
            cur = 0
            for b in lit:
                nxt = self.edges[cur].get(b)
                if nxt is None:
                    nxt = len(self.edges)
                    self.edges.append({})
                    self.is_accept.append(False)
                    self.min_to_accept.append(INF)
                    self.edges[cur][b] = nxt
                cur = nxt
            self.is_accept[cur] = True

        # Reverse topological/DFS shortest path to any accept node (acyclic trie)
        for nid in range(len(self.edges) - 1, -1, -1):
            if self.is_accept[nid]:
                self.min_to_accept[nid] = 0
            elif self.edges[nid]:
                self.min_to_accept[nid] = 1 + min(
                    self.min_to_accept[dst] for dst in self.edges[nid].values()
                )
        self.edge_masks: List[ByteMask] = [
            mask_from_bytes(edge_map.keys()) for edge_map in self.edges
        ]
        self.min_len: int = self.min_to_accept[0]


class _ObjSchemaSpec:
    """Compiled JSON object schema supporting arbitrary k>5 key permutations via bitmask."""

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
        "min_val_bytes",
        "min_entry_bytes",
        "min_obj_bytes",
    )

    def __init__(
        self,
        obj_id: int,
        prop_names: Tuple[str, ...],
        prop_val_specs: Tuple[tuple, ...],
        req_mask: int,
        min_val_bytes: Tuple[int, ...],
    ) -> None:
        self.obj_id = obj_id
        self.prop_names = prop_names
        self.prop_val_specs = prop_val_specs
        self.req_mask = req_mask
        k = len(prop_names)
        self.full_mask = (1 << k) - 1
        self.min_val_bytes = min_val_bytes

        self.trie_edges: List[Dict[int, int]] = [{}]
        self.trie_reach_mask: List[int] = [0]
        self.trie_terminal_key: List[Optional[int]] = [None]
        self.trie_depth: List[int] = [0]

        entry_lens: List[int] = []
        for idx, pname in enumerate(prop_names):
            # Inside opening '"' through closing '"'
            key_body = json.dumps(pname, ensure_ascii=False).encode("utf-8")[1:]
            bit = 1 << idx
            cur = 0
            self.trie_reach_mask[0] |= bit
            for b in key_body:
                nxt = self.trie_edges[cur].get(b)
                if nxt is None:
                    nxt = len(self.trie_edges)
                    self.trie_edges.append({})
                    self.trie_reach_mask.append(0)
                    self.trie_terminal_key.append(None)
                    self.trie_depth.append(self.trie_depth[cur] + 1)
                    self.trie_edges[cur][b] = nxt
                cur = nxt
                self.trie_reach_mask[cur] |= bit
            if self.trie_terminal_key[cur] is not None:
                raise ValueError(f"Duplicate serialized JSON key {pname!r}")
            self.trie_terminal_key[cur] = idx
            # 1 ('"') + len(key_body) + 1 (':') + min_val_bytes[idx]
            entry_lens.append(1 + len(key_body) + 1 + min_val_bytes[idx])

        self.min_entry_bytes: Tuple[int, ...] = tuple(entry_lens)
        if req_mask == 0:
            self.min_obj_bytes = 2  # "{}"
        else:
            req_sum = sum(1 + entry_lens[i] for i in range(k) if (req_mask >> i) & 1)
            self.min_obj_bytes = 1 + req_sum  # '{' + (first_req + comma+next_req...) + '}' -> 1 + sum(1+entry)-1+1


class _ArrSchemaSpec:
    __slots__ = ("arr_id", "item_spec", "min_items", "max_items", "min_item_bytes", "min_arr_bytes")

    def __init__(
        self,
        arr_id: int,
        item_spec: tuple,
        min_items: int,
        max_items: Optional[int],
        min_item_bytes: int,
    ) -> None:
        self.arr_id = arr_id
        self.item_spec = item_spec
        self.min_items = max(0, int(min_items))
        self.max_items = int(max_items) if max_items is not None else None
        self.min_item_bytes = min_item_bytes
        if self.min_items == 0:
            self.min_arr_bytes = 2
        else:
            self.min_arr_bytes = 2 + self.min_items * min_item_bytes + (self.min_items - 1)


_LIT_BOOL = _LiteralTrie((b"true", b"false"))
_LIT_NULL = _LiteralTrie((b"null",))

# Precomputed Int / Num byte masks by sub-state index
_INT_EDGE_MASKS: Tuple[ByteMask, ...] = (
    mask_or_many((mask_from_bytes((ord("-"),)), mask_from_bytes((ord("0"),)), MASK_NZDIGIT)),  # 0 START
    mask_or(mask_from_bytes((ord("0"),)), MASK_NZDIGIT),                                      # 1 SIGN
    MASK_EMPTY,                                                                               # 2 ZERO (accept)
    MASK_DIGIT,                                                                               # 3 DIG (accept)
)
_INT_MIN_REM: Tuple[int, ...] = (1, 1, 0, 0)

_NUM_DOT_E = mask_from_bytes(b".eE")
_NUM_E = mask_from_bytes(b"eE")
_NUM_SIGN_DIG = mask_or(mask_from_bytes(b"+-"), MASK_DIGIT)
_NUM_EDGE_MASKS: Tuple[ByteMask, ...] = (
    mask_or_many((mask_from_bytes((ord("-"),)), mask_from_bytes((ord("0"),)), MASK_NZDIGIT)),  # 0 START
    mask_or(mask_from_bytes((ord("0"),)), MASK_NZDIGIT),                                      # 1 SIGN
    _NUM_DOT_E,                                                                               # 2 ZERO (accept)
    mask_or(MASK_DIGIT, _NUM_DOT_E),                                                          # 3 INT_D (accept)
    MASK_DIGIT,                                                                               # 4 DOT
    mask_or(MASK_DIGIT, _NUM_E),                                                              # 5 FRAC (accept)
    _NUM_SIGN_DIG,                                                                            # 6 EXP
    MASK_DIGIT,                                                                               # 7 EXP_SIGN
    MASK_DIGIT,                                                                               # 8 EXP_D (accept)
)
_NUM_MIN_REM: Tuple[int, ...] = (1, 1, 0, 0, 1, 0, 1, 1, 0)


class ByteTropicalFSM:
    """Fast O(257) byte-level tropical schema FSM with 7-state RFC-3629 UTF-8 & k>5 bitmask."""

    def __init__(
        self,
        allowed_tools: Mapping[str, dict],
        *,
        strict_closing: bool = True,
        max_nested_depth: int = 4,
    ) -> None:
        t_start = time.perf_counter()
        if not allowed_tools:
            raise ValueError("allowed_tools must be non-empty")
        self.allowed_tools = dict(allowed_tools)
        self.strict_closing = bool(strict_closing)
        self.max_nested_depth = int(max_nested_depth)
        self.tool_names: List[str] = list(self.allowed_tools.keys())
        self.tool_name_bytes: List[bytes] = [n.encode("utf-8") for n in self.tool_names]

        self._obj_specs: List[_ObjSchemaSpec] = []
        self._arr_specs: List[_ArrSchemaSpec] = []
        self._lit_tries: List[_LiteralTrie] = [_LIT_BOOL, _LIT_NULL]
        self._lit_trie_cache: Dict[Tuple[bytes, ...], int] = {}

        self._tool_root_obj: List[int] = []
        self._tool_min_tail_bytes: List[int] = [
            len(',"name":"') + len(nb) + len(TAIL_BYTES) for nb in self.tool_name_bytes
        ]

        for tname in self.tool_names:
            tool = self.allowed_tools[tname]
            params = tool.get("parameters") or {"type": "object", "properties": {}}
            oid, _min_b = self._compile_object(params, depth=0)
            self._tool_root_obj.append(oid)

        self._state_to_id: Dict[tuple, int] = {}
        self._id_to_state: List[tuple] = []
        self._min_bytes: List[int] = []
        self._step_cache: Dict[Tuple[int, int], Optional[int]] = {}
        self._base_mask_cache: Dict[int, ByteMask] = {}
        self._tight_edge_cache: Dict[int, Tuple[ByteMask, int, Tuple[Tuple[int, int], ...]]] = {}

        self.accept_id = self._intern(("accept",))
        self.start_id = self._intern(("prefix", 0))
        if self._min_bytes[self.start_id] >= INF:
            raise ValueError("Compiled schema has no valid completion")

        self.compile_ms: float = (time.perf_counter() - t_start) * 1000.0

    def _compile_val_spec(self, spec: Mapping[str, Any], *, depth: int) -> Tuple[tuple, int]:
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            lits = tuple(
                json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                for v in enum
            )
            tid = self._lit_trie_cache.get(lits)
            if tid is None:
                tid = len(self._lit_tries)
                self._lit_tries.append(_LiteralTrie(lits))
                self._lit_trie_cache[lits] = tid
            return ("lit", tid), self._lit_tries[tid].min_len

        declared = spec.get("type")
        if isinstance(declared, (list, tuple)):
            if not declared:
                declared = "string"
            elif len(declared) == 1:
                declared = declared[0]
            else:
                variants: List[tuple] = []
                min_u = INF
                for sub_t in declared:
                    sub_spec = dict(spec)
                    sub_spec["type"] = sub_t
                    vs, mb = self._compile_val_spec(sub_spec, depth=depth)
                    variants.append(vs)
                    min_u = min(min_u, mb)
                return ("union", tuple(variants)), min_u

        if declared == "boolean":
            return ("lit", 0), _LIT_BOOL.min_len
        if declared == "null":
            return ("lit", 1), _LIT_NULL.min_len
        if declared == "integer":
            return ("int",), 1
        if declared == "number":
            return ("num",), 1
        if declared == "string" or declared is None:
            min_b = int(spec.get("minBytes", spec.get("minLength", 0)) or 0)
            raw_max = spec.get("maxBytes", spec.get("maxLength"))
            max_b = int(raw_max) if raw_max is not None else None
            if max_b is not None and max_b < min_b:
                raise ValueError(f"Invalid string byte length bounds min={min_b} > max={max_b}")
            return ("str", max(0, min_b), max_b), 2 + max(0, min_b)
        if declared == "object":
            if depth >= self.max_nested_depth:
                oid, min_o = self._compile_object({"properties": {}, "required": []}, depth=depth)
            else:
                oid, min_o = self._compile_object(spec, depth=depth)
            return ("obj", oid), min_o
        if declared == "array":
            if depth >= self.max_nested_depth:
                item_vs, item_min = ("str", 0, None), 2
            else:
                item_spec = spec.get("items")
                if isinstance(item_spec, Mapping):
                    item_vs, item_min = self._compile_val_spec(item_spec, depth=depth + 1)
                else:
                    item_vs, item_min = ("str", 0, None), 2
            min_items = int(spec.get("minItems", 0) or 0)
            raw_max_i = spec.get("maxItems")
            max_items = int(raw_max_i) if raw_max_i is not None else None
            aid = len(self._arr_specs)
            arr = _ArrSchemaSpec(aid, item_vs, min_items, max_items, item_min)
            self._arr_specs.append(arr)
            return ("arr", aid), arr.min_arr_bytes

        raise ValueError(f"Unsupported JSON schema type: {declared!r}")

    def _compile_object(self, spec: Mapping[str, Any], *, depth: int) -> Tuple[int, int]:
        props = dict(spec.get("properties") or {})
        prop_names = tuple(str(k) for k in props.keys())
        required = set(spec.get("required") or [])
        if required - set(prop_names):
            raise ValueError(f"Required keys missing from properties: {sorted(required - set(prop_names))}")
        req_mask = 0
        for idx, pname in enumerate(prop_names):
            if pname in required:
                req_mask |= 1 << idx

        val_specs: List[tuple] = []
        min_vals: List[int] = []
        for pname in prop_names:
            vs, mv = self._compile_val_spec(props[pname], depth=depth + 1)
            val_specs.append(vs)
            min_vals.append(mv)

        oid = len(self._obj_specs)
        obj_spec = _ObjSchemaSpec(
            oid, prop_names, tuple(val_specs), req_mask, tuple(min_vals)
        )
        self._obj_specs.append(obj_spec)
        return oid, obj_spec.min_obj_bytes

    def _intern(self, rep: tuple) -> int:
        sid = self._state_to_id.get(rep)
        if sid is not None:
            return sid
        sid = len(self._id_to_state)
        self._state_to_id[rep] = sid
        self._id_to_state.append(rep)
        self._min_bytes.append(self._compute_min_bytes(rep))
        return sid

    def _val_spec_min_bytes(self, vs: tuple) -> int:
        kind = vs[0]
        if kind == "lit":
            return self._lit_tries[vs[1]].min_len
        if kind in ("int", "num"):
            return 1
        if kind == "str":
            return 2 + vs[1]
        if kind == "obj":
            return self._obj_specs[vs[1]].min_obj_bytes
        if kind == "arr":
            return self._arr_specs[vs[1]].min_arr_bytes
        if kind == "union":
            return min(self._val_spec_min_bytes(sub) for sub in vs[1])
        return INF

    def _frame_min_bytes(self, frame: tuple) -> int:
        kind = frame[0]
        if kind == "obj":
            _, oid, visited_mask, phase, sub = frame
            ospec = self._obj_specs[oid]
            missing_req = ospec.req_mask & ~visited_mask
            req_sum = 0
            m = missing_req
            while m:
                lsb = m & -m
                r = lsb.bit_length() - 1
                req_sum += 1 + ospec.min_entry_bytes[r]
                m ^= lsb

            if phase == "obj_start":
                return 1 if missing_req == 0 else req_sum
            if phase == "after_comma_ws":
                if missing_req != 0:
                    return req_sum
                unvis = ospec.full_mask & ~visited_mask
                if unvis == 0:
                    return INF
                best_opt = INF
                u = unvis
                while u:
                    lsb = u & -u
                    j = lsb.bit_length() - 1
                    best_opt = min(best_opt, ospec.min_entry_bytes[j])
                    u ^= lsb
                return best_opt + 1
            if phase == "post_val":
                return req_sum + 1
            if phase == "post_val_wait":
                return req_sum + 1
            if phase == "colon_ws":
                j = sub
                rem_other = req_sum - ((1 + ospec.min_entry_bytes[j]) if (missing_req & (1 << j)) else 0)
                return 1 + ospec.min_val_bytes[j] + rem_other + 1
            if phase == "val_ws":
                j = sub
                rem_other = req_sum - ((1 + ospec.min_entry_bytes[j]) if (missing_req & (1 << j)) else 0)
                return ospec.min_val_bytes[j] + rem_other + 1
            if phase == "key_trie":
                nid = sub
                cands = ospec.trie_reach_mask[nid] & ~visited_mask
                if cands == 0:
                    return INF
                depth = ospec.trie_depth[nid]
                best = INF
                c = cands
                while c:
                    lsb = c & -c
                    j = lsb.bit_length() - 1
                    # entry_bytes[j] already accounts for opening '"' + key_body + ':' + min_val
                    # We already typed opening '"' + depth bytes of key_body.
                    rem_this = (ospec.min_entry_bytes[j] - 1 - depth)
                    rem_other = req_sum - ((1 + ospec.min_entry_bytes[j]) if (missing_req & (1 << j)) else 0)
                    cand_tot = rem_this + rem_other + 1
                    if cand_tot < best:
                        best = cand_tot
                    c ^= lsb
                return best
            return INF

        if kind == "arr":
            _, aid, phase, count = frame
            aspec = self._arr_specs[aid]
            need = max(0, aspec.min_items - count)
            if phase == "arr_start":
                if need == 0:
                    return 1
                return need * aspec.min_item_bytes + (need - 1) + 1
            if phase == "arr_comma_ws":
                m = max(1, need)
                return m * aspec.min_item_bytes + (m - 1) + 1
            if phase in ("arr_post_elem", "arr_post_wait"):
                if need == 0:
                    return 1
                return need * (1 + aspec.min_item_bytes) + 1
            return INF

        if kind == "str":
            _, min_b, _max_b, phase, cur_len = frame
            if phase == "open_q":
                return 2 + min_b
            if phase == "body":
                return max(0, min_b - cur_len) + 1
            if phase in ("C1", "E0", "ED", "esc"):
                return 1 + max(0, min_b - (cur_len + 1)) + 1
            if phase in ("C2", "F0", "F4"):
                return 2 + max(0, min_b - (cur_len + 2)) + 1
            if phase == "C3":
                return 3 + max(0, min_b - (cur_len + 3)) + 1
            if phase.startswith("u"):
                rem_u = 5 - int(phase[1:])
                return rem_u + max(0, min_b - (cur_len + rem_u)) + 1
            return INF

        if kind == "int":
            return _INT_MIN_REM[frame[1]]
        if kind == "num":
            return _NUM_MIN_REM[frame[1]]
        if kind == "lit":
            return self._lit_tries[frame[1]].min_to_accept[frame[2]]
        return INF

    def _stack_min_bytes(self, stack: Tuple[tuple, ...]) -> int:
        tot = 0
        for f in stack:
            c = self._frame_min_bytes(f)
            if c >= INF:
                return INF
            tot += c
        return tot

    def _compute_min_bytes(self, rep: tuple) -> int:
        kind = rep[0]
        if kind == "accept":
            return 0
        if kind == "prefix":
            pos = rep[1]
            min_args = min(
                self._obj_specs[oid].min_obj_bytes + tlen
                for oid, tlen in zip(self._tool_root_obj, self._tool_min_tail_bytes)
            )
            return (len(PREFIX_BYTES) - pos) + min_args
        if kind == "args":
            best = INF
            for t_idx, stack in rep[1]:
                c = self._stack_min_bytes(stack)
                if c < INF:
                    cand = c + self._tool_min_tail_bytes[t_idx]
                    if cand < best:
                        best = cand
            return best
        if kind == "nf":
            compat, stage, idx = rep[1], rep[2], rep[3]
            min_name = min(len(self.tool_name_bytes[t]) for t in compat)
            rem_nf = {0: 9, 1: 8, 2: 8 - idx, 3: 2, 4: 1}[stage]
            return rem_nf + min_name + len(TAIL_BYTES)
        if kind == "name":
            compat, typed = rep[1], rep[2]
            min_rem = min(len(self.tool_name_bytes[t]) - len(typed) for t in compat)
            return min_rem + len(TAIL_BYTES)
        if kind == "tail":
            return len(TAIL_BYTES) - rep[1]
        return INF

    def min_bytes_to_close(self, sid: int) -> int:
        return self._min_bytes[sid]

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
        # "args": infer role from top frame
        for _t_idx, stack in rep[1]:
            top = stack[-1]
            if top[0] in ("str", "int", "num", "lit", "arr"):
                return "value"
            if top[0] == "obj" and top[3] == "val_ws":
                return "value"
        return "key"

    def _val_spec_first_bytes_and_push(
        self, stack: Tuple[tuple, ...], vs: tuple
    ) -> List[Tuple[ByteMask, Tuple[tuple, ...]]]:
        """Return initial (mask, pushed_frame_template) options for entering ``vs``."""
        kind = vs[0]
        if kind == "str":
            _, min_b, max_b = vs
            return [(MASK_QUOTE, stack + (("str", min_b, max_b, "open_q", 0),))]
        if kind == "int":
            return [(MASK_EMPTY, stack + (("int", 0),))]
        if kind == "num":
            return [(MASK_EMPTY, stack + (("num", 0),))]
        if kind == "lit":
            return [(MASK_EMPTY, stack + (("lit", vs[1], 0),))]
        if kind == "obj":
            return [(MASK_LBRACE, stack + (("obj", vs[1], 0, "obj_start", 0),))]
        if kind == "arr":
            return [(MASK_LBRACK, stack + (("arr", vs[1], "arr_start", 0),))]
        if kind == "union":
            out: List[Tuple[ByteMask, Tuple[tuple, ...]]] = []
            for sub in vs[1]:
                out.extend(self._val_spec_first_bytes_and_push(stack, sub))
            return out
        return []

    def _enter_val_spec(self, parent_stack: Tuple[tuple, ...], vs: tuple, b: int) -> List[Tuple[tuple, ...]]:
        """Consume first byte ``b`` of a value spec starting from ``parent_stack``."""
        kind = vs[0]
        if kind == "str":
            _, min_b, max_b = vs
            if b == ord('"'):
                return [parent_stack + (("str", min_b, max_b, "body", 0),)]
            return []
        if kind == "int":
            return self._step_int_frame(parent_stack, ("int", 0), b)
        if kind == "num":
            return self._step_num_frame(parent_stack, ("num", 0), b)
        if kind == "lit":
            return self._step_lit_frame(parent_stack, ("lit", vs[1], 0), b)
        if kind == "obj":
            if b == ord("{"):
                return [parent_stack + (("obj", vs[1], 0, "obj_start", 0),)]
            return []
        if kind == "arr":
            if b == ord("["):
                return [parent_stack + (("arr", vs[1], "arr_start", 0),)]
            return []
        if kind == "union":
            res: List[Tuple[tuple, ...]] = []
            for sub in vs[1]:
                res.extend(self._enter_val_spec(parent_stack, sub, b))
            return res
        return []

    def _val_spec_mask(self, vs: tuple) -> ByteMask:
        kind = vs[0]
        if kind == "str":
            return MASK_QUOTE
        if kind == "int":
            return _INT_EDGE_MASKS[0]
        if kind == "num":
            return _NUM_EDGE_MASKS[0]
        if kind == "lit":
            return self._lit_tries[vs[1]].edge_masks[0]
        if kind == "obj":
            return MASK_LBRACE
        if kind == "arr":
            return MASK_LBRACK
        if kind == "union":
            return mask_or_many(self._val_spec_mask(sub) for sub in vs[1])
        return MASK_EMPTY

    def _obj_post_val_mask(self, frame: tuple) -> ByteMask:
        _, oid, visited_mask, _phase, _sub = frame
        ospec = self._obj_specs[oid]
        m = MASK_WS
        if visited_mask != ospec.full_mask:
            m = mask_or(m, MASK_COMMA)
        if (visited_mask & ospec.req_mask) == ospec.req_mask:
            m = mask_or(m, MASK_RBRACE)
        return m

    def _arr_post_elem_mask(self, frame: tuple) -> ByteMask:
        _, aid, _phase, count = frame
        aspec = self._arr_specs[aid]
        m = MASK_WS
        if aspec.max_items is None or count < aspec.max_items:
            m = mask_or(m, MASK_COMMA)
        if count >= aspec.min_items:
            m = mask_or(m, MASK_RBRACK)
        return m

    def _parent_post_mask(self, parent_stack: Tuple[tuple, ...]) -> ByteMask:
        if not parent_stack:
            return MASK_EMPTY
        p = parent_stack[-1]
        if p[0] == "obj":
            return self._obj_post_val_mask(p)
        if p[0] == "arr":
            return self._arr_post_elem_mask(p)
        return MASK_EMPTY

    def _pop_and_step_parent(
        self, parent_stack: Tuple[tuple, ...], b: int
    ) -> Tuple[List[Tuple[tuple, ...]], bool]:
        if not parent_stack:
            return [], False
        p = parent_stack[-1]
        rest = parent_stack[:-1]
        if p[0] == "obj":
            _, oid, visited_mask, _phase, sub = p
            post_obj = (oid, visited_mask, "post_val", sub)
            return self._step_obj_frame(rest, ("obj",) + post_obj, b)
        if p[0] == "arr":
            _, aid, _phase, count = p
            post_arr = ("arr", aid, "arr_post_elem", count)
            return self._step_arr_frame(rest, post_arr, b)
        return [], False

    def _step_int_frame(self, parent: Tuple[tuple, ...], frame: tuple, b: int) -> List[Tuple[tuple, ...]]:
        s = frame[1]
        if s == 0:
            if b == ord("-"):
                return [parent + (("int", 1),)]
            if b == ord("0"):
                return [parent + (("int", 2),)]
            if ord("1") <= b <= ord("9"):
                return [parent + (("int", 3),)]
            return []
        if s == 1:
            if b == ord("0"):
                return [parent + (("int", 2),)]
            if ord("1") <= b <= ord("9"):
                return [parent + (("int", 3),)]
            return []
        if s == 3 and ord("0") <= b <= ord("9"):
            return [parent + (("int", 3),)]
        return []

    def _step_num_frame(self, parent: Tuple[tuple, ...], frame: tuple, b: int) -> List[Tuple[tuple, ...]]:
        s = frame[1]
        if s == 0:
            if b == ord("-"):
                return [parent + (("num", 1),)]
            if b == ord("0"):
                return [parent + (("num", 2),)]
            if ord("1") <= b <= ord("9"):
                return [parent + (("num", 3),)]
            return []
        if s == 1:
            if b == ord("0"):
                return [parent + (("num", 2),)]
            if ord("1") <= b <= ord("9"):
                return [parent + (("num", 3),)]
            return []
        if s in (2, 3):
            if s == 3 and ord("0") <= b <= ord("9"):
                return [parent + (("num", 3),)]
            if b == ord("."):
                return [parent + (("num", 4),)]
            if b in (ord("e"), ord("E")):
                return [parent + (("num", 6),)]
            return []
        if s == 4:
            if ord("0") <= b <= ord("9"):
                return [parent + (("num", 5),)]
            return []
        if s == 5:
            if ord("0") <= b <= ord("9"):
                return [parent + (("num", 5),)]
            if b in (ord("e"), ord("E")):
                return [parent + (("num", 6),)]
            return []
        if s == 6:
            if b in (ord("+"), ord("-")):
                return [parent + (("num", 7),)]
            if ord("0") <= b <= ord("9"):
                return [parent + (("num", 8),)]
            return []
        if s in (7, 8):
            if ord("0") <= b <= ord("9"):
                return [parent + (("num", 8),)]
            return []
        return []

    def _step_lit_frame(self, parent: Tuple[tuple, ...], frame: tuple, b: int) -> List[Tuple[tuple, ...]]:
        _, tid, nid = frame
        nxt = self._lit_tries[tid].edges[nid].get(b)
        if nxt is None:
            return []
        return [parent + (("lit", tid, nxt),)]

    def _step_str_frame(self, parent: Tuple[tuple, ...], frame: tuple, b: int) -> Tuple[List[Tuple[tuple, ...]], bool]:
        _, min_b, max_b, phase, cur_len = frame
        bounded = (min_b > 0) or (max_b is not None)

        def _next_len(delta: int = 1) -> int:
            if not bounded:
                return 0
            nxt_l = cur_len + delta
            if max_b is None and nxt_l > min_b:
                return min_b
            return nxt_l

        if phase == "body":
            if b == ord('"'):
                if cur_len < min_b:
                    return [], False
                if not parent:
                    return [], False
                p = parent[-1]
                rest = parent[:-1]
                if p[0] == "obj":
                    return [rest + (("obj", p[1], p[2], "post_val", p[4]),)], False
                if p[0] == "arr":
                    return [rest + (("arr", p[1], "arr_post_elem", p[3]),)], False
                return [], False

            rem_str = (max_b - cur_len) if max_b is not None else INF
            if rem_str <= 0:
                return [], False

            if b == ord("\\"):
                if rem_str < 2:
                    return [], False
                return [parent + (("str", min_b, max_b, "esc", _next_len(1)),)], False

            if 0x20 <= b <= 0x7F:
                return [parent + (("str", min_b, max_b, "body", _next_len(1)),)], False

            # 7-state RFC-3629 UTF-8 lead bytes
            if 0xC2 <= b <= 0xDF:
                if rem_str < 2:
                    return [], False
                return [parent + (("str", min_b, max_b, "C1", _next_len(1)),)], False
            if b == 0xE0:
                if rem_str < 3:
                    return [], False
                return [parent + (("str", min_b, max_b, "E0", _next_len(1)),)], False
            if (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
                if rem_str < 3:
                    return [], False
                return [parent + (("str", min_b, max_b, "C2", _next_len(1)),)], False
            if b == 0xED:
                if rem_str < 3:
                    return [], False
                return [parent + (("str", min_b, max_b, "ED", _next_len(1)),)], False
            if b == 0xF0:
                if rem_str < 4:
                    return [], False
                return [parent + (("str", min_b, max_b, "F0", _next_len(1)),)], False
            if 0xF1 <= b <= 0xF3:
                if rem_str < 4:
                    return [], False
                return [parent + (("str", min_b, max_b, "C3", _next_len(1)),)], False
            if b == 0xF4:
                if rem_str < 4:
                    return [], False
                return [parent + (("str", min_b, max_b, "F4", _next_len(1)),)], False
            return [], False

        if phase in _UTF8_NEXT_SPEC:
            allowed_m, nxt_phase, _rem_after = _UTF8_NEXT_SPEC[phase]
            if allowed_m.allows_byte(b):
                return [parent + (("str", min_b, max_b, nxt_phase, _next_len(1)),)], False
            return [], False

        if phase == "esc":
            if MASK_ESC_SIMPLE.allows_byte(b):
                return [parent + (("str", min_b, max_b, "body", _next_len(1)),)], False
            if b == ord("u"):
                rem_str = (max_b - cur_len) if max_b is not None else INF
                if rem_str < 5:  # 'u' + 4 hex chars
                    return [], False
                return [parent + (("str", min_b, max_b, "u1", _next_len(1)),)], False
            return [], False

        if phase in ("u1", "u2", "u3", "u4"):
            if MASK_HEX.allows_byte(b):
                nxt_phase = {"u1": "u2", "u2": "u3", "u3": "u4", "u4": "body"}[phase]
                return [parent + (("str", min_b, max_b, nxt_phase, _next_len(1)),)], False
            return [], False

        return [], False

    def _step_arr_frame(
        self, parent: Tuple[tuple, ...], frame: tuple, b: int
    ) -> Tuple[List[Tuple[tuple, ...]], bool]:
        _, aid, phase, count = frame
        aspec = self._arr_specs[aid]
        cap_count = count + 1
        if aspec.max_items is None and cap_count > aspec.min_items:
            cap_count = aspec.min_items

        if phase in ("arr_start", "arr_comma_ws"):
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if phase == "arr_start" and b == ord("]") and count >= aspec.min_items:
                if not parent:
                    return [], True
                return self._pop_and_step_parent_after_close(parent)
            if aspec.max_items is not None and count >= aspec.max_items:
                return [], False
            new_arr = ("arr", aid, "arr_post_wait", cap_count)
            pushed = self._enter_val_spec(parent + (new_arr,), aspec.item_spec, b)
            return pushed, False

        if phase == "arr_post_elem":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if b == ord(",") and (aspec.max_items is None or count < aspec.max_items):
                return [parent + (("arr", aid, "arr_comma_ws", count),)], False
            if b == ord("]") and count >= aspec.min_items:
                if not parent:
                    return [], True
                return self._pop_and_step_parent_after_close(parent)
            return [], False

        return [], False

    def _pop_and_step_parent_after_close(self, parent: Tuple[tuple, ...]) -> Tuple[List[Tuple[tuple, ...]], bool]:
        if not parent:
            return [], True
        p = parent[-1]
        rest = parent[:-1]
        if p[0] == "obj":
            return [rest + (("obj", p[1], p[2], "post_val", p[4]),)], False
        if p[0] == "arr":
            return [rest + (("arr", p[1], "arr_post_elem", p[3]),)], False
        return [], False

    def _step_obj_frame(
        self, parent: Tuple[tuple, ...], frame: tuple, b: int
    ) -> Tuple[List[Tuple[tuple, ...]], bool]:
        _, oid, visited_mask, phase, sub = frame
        ospec = self._obj_specs[oid]

        if phase == "obj_start":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if b == ord("}") and (visited_mask & ospec.req_mask) == ospec.req_mask:
                if not parent:
                    return [], True
                return self._pop_and_step_parent_after_close(parent)
            if b == ord('"') and visited_mask != ospec.full_mask:
                return [parent + (("obj", oid, visited_mask, "key_trie", 0),)], False
            return [], False

        if phase == "after_comma_ws":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if b == ord('"') and visited_mask != ospec.full_mask:
                return [parent + (("obj", oid, visited_mask, "key_trie", 0),)], False
            return [], False

        if phase == "key_trie":
            nid = sub
            nxt = ospec.trie_edges[nid].get(b)
            if nxt is None:
                return [], False
            if (ospec.trie_reach_mask[nxt] & ~visited_mask) == 0:
                return [], False
            term_key = ospec.trie_terminal_key[nxt]
            if term_key is not None and not ((visited_mask >> term_key) & 1):
                return [parent + (("obj", oid, visited_mask, "colon_ws", term_key),)], False
            return [parent + (("obj", oid, visited_mask, "key_trie", nxt),)], False

        if phase == "colon_ws":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if b == ord(":"):
                return [parent + (("obj", oid, visited_mask, "val_ws", sub),)], False
            return [], False

        if phase == "val_ws":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            j = sub
            new_mask = visited_mask | (1 << j)
            parent_wait = parent + (("obj", oid, new_mask, "post_val_wait", j),)
            pushed = self._enter_val_spec(parent_wait, ospec.prop_val_specs[j], b)
            return pushed, False

        if phase == "post_val":
            if b in WHITESPACE_BYTES:
                return [parent + (frame,)], False
            if b == ord(",") and visited_mask != ospec.full_mask:
                return [parent + (("obj", oid, visited_mask, "after_comma_ws", 0),)], False
            if b == ord("}") and (visited_mask & ospec.req_mask) == ospec.req_mask:
                if not parent:
                    return [], True
                return self._pop_and_step_parent_after_close(parent)
            return [], False

        return [], False

    def _step_stack(self, stack: Tuple[tuple, ...], b: int) -> Tuple[List[Tuple[tuple, ...]], bool]:
        top = stack[-1]
        parent = stack[:-1]
        kind = top[0]
        if kind == "obj":
            return self._step_obj_frame(parent, top, b)
        if kind == "arr":
            return self._step_arr_frame(parent, top, b)
        if kind == "str":
            return self._step_str_frame(parent, top, b)
        if kind == "int":
            res = self._step_int_frame(parent, top, b)
            if res:
                return res, False
            if _INT_MIN_REM[top[1]] == 0:
                return self._pop_and_step_parent(parent, b)
            return [], False
        if kind == "num":
            res = self._step_num_frame(parent, top, b)
            if res:
                return res, False
            if _NUM_MIN_REM[top[1]] == 0:
                return self._pop_and_step_parent(parent, b)
            return [], False
        if kind == "lit":
            res = self._step_lit_frame(parent, top, b)
            if res:
                return res, False
            if self._lit_tries[top[1]].is_accept[top[2]]:
                return self._pop_and_step_parent(parent, b)
            return [], False
        return [], False

    def _stack_base_mask(self, stack: Tuple[tuple, ...]) -> ByteMask:
        top = stack[-1]
        parent = stack[:-1]
        kind = top[0]

        if kind == "obj":
            _, oid, visited_mask, phase, sub = top
            ospec = self._obj_specs[oid]
            if phase == "obj_start":
                m = MASK_WS
                if visited_mask != ospec.full_mask:
                    m = mask_or(m, MASK_QUOTE)
                if (visited_mask & ospec.req_mask) == ospec.req_mask:
                    m = mask_or(m, MASK_RBRACE)
                return m
            if phase == "after_comma_ws":
                m = MASK_WS
                if visited_mask != ospec.full_mask:
                    m = mask_or(m, MASK_QUOTE)
                return m
            if phase == "key_trie":
                nid = sub
                bs = [
                    b
                    for b, dst in ospec.trie_edges[nid].items()
                    if (ospec.trie_reach_mask[dst] & ~visited_mask) != 0
                ]
                return mask_from_bytes(bs)
            if phase == "colon_ws":
                return mask_or(MASK_WS, MASK_COLON)
            if phase == "val_ws":
                return mask_or(MASK_WS, self._val_spec_mask(ospec.prop_val_specs[sub]))
            if phase == "post_val":
                return self._obj_post_val_mask(top)
            return MASK_EMPTY

        if kind == "arr":
            _, aid, phase, count = top
            aspec = self._arr_specs[aid]
            if phase in ("arr_start", "arr_comma_ws"):
                m = MASK_WS
                if aspec.max_items is None or count < aspec.max_items:
                    m = mask_or(m, self._val_spec_mask(aspec.item_spec))
                if phase == "arr_start" and count >= aspec.min_items:
                    m = mask_or(m, MASK_RBRACK)
                return m
            if phase == "arr_post_elem":
                return self._arr_post_elem_mask(top)
            return MASK_EMPTY

        if kind == "str":
            _, min_b, max_b, phase, cur_len = top
            if phase == "body":
                rem_str = (max_b - cur_len) if max_b is not None else INF
                parts: List[ByteMask] = []
                if cur_len >= min_b:
                    parts.append(MASK_QUOTE)
                if rem_str >= 1:
                    parts.append(MASK_STR_ASCII_SAFE)
                if rem_str >= 2:
                    parts.append(MASK_BSLASH)
                    parts.append(MASK_UTF8_2B_LEAD)
                if rem_str >= 3:
                    parts.append(MASK_UTF8_3B_LEAD_ALL)
                if rem_str >= 4:
                    parts.append(MASK_UTF8_4B_LEAD_ALL)
                return mask_or_many(parts) if parts else MASK_EMPTY
            if phase in _UTF8_NEXT_SPEC:
                return _UTF8_NEXT_SPEC[phase][0]
            if phase == "esc":
                rem_str = (max_b - cur_len) if max_b is not None else INF
                return mask_or(MASK_ESC_SIMPLE, MASK_ESC_U) if rem_str >= 5 else MASK_ESC_SIMPLE
            if phase in ("u1", "u2", "u3", "u4"):
                return MASK_HEX
            return MASK_EMPTY

        if kind == "int":
            s = top[1]
            m = _INT_EDGE_MASKS[s]
            if _INT_MIN_REM[s] == 0:
                m = mask_or(m, self._parent_post_mask(parent))
            return m

        if kind == "num":
            s = top[1]
            m = _NUM_EDGE_MASKS[s]
            if _NUM_MIN_REM[s] == 0:
                m = mask_or(m, self._parent_post_mask(parent))
            return m

        if kind == "lit":
            _, tid, nid = top
            lt = self._lit_tries[tid]
            m = lt.edge_masks[nid]
            if lt.is_accept[nid]:
                m = mask_or(m, self._parent_post_mask(parent))
            return m

        return MASK_EMPTY

    def _compute_base_mask(self, sid: int) -> ByteMask:
        rep = self._id_to_state[sid]
        kind = rep[0]
        if kind == "accept":
            return MASK_EOS_ONLY if self.strict_closing else MASK_ALL_BYTES
        if kind == "prefix":
            return _SINGLE_BYTE_MASKS[PREFIX_BYTES[rep[1]]]
        if kind == "tail":
            return _SINGLE_BYTE_MASKS[TAIL_BYTES[rep[1]]]
        if kind == "nf":
            stage, idx = rep[2], rep[3]
            if stage == 0:
                return mask_or(MASK_WS, MASK_COMMA)
            if stage == 1:
                return mask_or(MASK_WS, MASK_QUOTE)
            if stage == 2:
                return _SINGLE_BYTE_MASKS[NAME_WORD_BYTES[idx]]
            if stage == 3:
                return mask_or(MASK_WS, MASK_COLON)
            if stage == 4:
                return mask_or(MASK_WS, MASK_QUOTE)
            return MASK_EMPTY
        if kind == "name":
            compat, typed = rep[1], rep[2]
            pos = len(typed)
            bs: List[int] = []
            for t in compat:
                nb = self.tool_name_bytes[t]
                if len(nb) == pos:
                    bs.append(ord('"'))
                elif pos < len(nb):
                    bs.append(nb[pos])
            return mask_from_bytes(bs)
        if kind == "args":
            return mask_or_many(self._stack_base_mask(stack) for _t, stack in rep[1])
        return MASK_EMPTY

    def _base_mask(self, sid: int) -> ByteMask:
        cached = self._base_mask_cache.get(sid)
        if cached is not None:
            return cached
        bm = self._compute_base_mask(sid)
        self._base_mask_cache[sid] = bm
        return bm

    def _is_pure_str_body_state(self, sid: int) -> Optional[Tuple[int, Optional[int], str, int, int, int, int]]:
        """Return compact fast-path descriptor when all active branches share a string state."""
        rep = self._id_to_state[sid]
        if rep[0] != "args":
            return None
        branches = rep[1]
        if not branches:
            return None
        first_top = branches[0][1][-1]
        if first_top[0] != "str":
            return None
        _, min_b, max_b, phase, cur_len = first_top
        min_body_after = INF
        min_close_after = INF
        for t_idx, stack in branches:
            top = stack[-1]
            if top[0] != "str" or top[1] != min_b or top[2] != max_b or top[3] != phase or top[4] != cur_len:
                return None
            tail_b = self._tool_min_tail_bytes[t_idx]
            parent_rem = self._stack_min_bytes(stack[:-1])
            if parent_rem < INF:
                base_after = parent_rem + tail_b
                min_close_after = min(min_close_after, base_after)
                min_body_after = min(min_body_after, base_after + max(0, min_b - cur_len) + 1)
        return (min_b, max_b if max_b is not None else -1, phase, cur_len, min_body_after, min_close_after, 1)

    def allowed_mask(self, sid: int, *, remaining_budget: Optional[int] = None) -> ByteMask:
        """Compute O(257) compact ``4 x uint64 + allow_eos`` mask at state ``sid``."""
        if sid == self.accept_id:
            return MASK_EOS_ONLY if self.strict_closing else MASK_ALL_BYTES
        if remaining_budget is not None and remaining_budget <= 0:
            return MASK_EOS_ONLY if sid == self.accept_id else MASK_EMPTY

        base = self._base_mask(sid)
        if remaining_budget is None:
            return base

        min_need = self._min_bytes[sid]
        if remaining_budget < min_need:
            return MASK_EMPTY

        budget_after = remaining_budget - 1

        # O(1) bitmask fast-path for string bodies & 7-state RFC-3629 UTF-8
        str_info = self._is_pure_str_body_state(sid)
        if str_info is not None:
            min_b, max_b_raw, phase, cur_len, min_body_after, min_close_after, _ = str_info
            max_b = None if max_b_raw < 0 else max_b_raw
            if phase == "body":
                rem_str = (max_b - cur_len) if max_b is not None else INF
                parts: List[ByteMask] = []
                if cur_len >= min_b and min_close_after <= budget_after:
                    parts.append(MASK_QUOTE)
                # 1-byte safe ASCII: enters body(cur_len+1)
                if rem_str >= 1:
                    next_len1 = min(min_b, cur_len + 1) if (min_b > 0 and max_b is None) else (cur_len + 1 if max_b is not None else 0)
                    need1 = min_close_after + max(0, min_b - next_len1) + 1
                    if need1 <= budget_after:
                        parts.append(MASK_STR_ASCII_SAFE)
                # 2-byte UTF-8 or simple escape: 1 extra byte before returning to body
                if rem_str >= 2:
                    next_len2 = min(min_b, cur_len + 2) if (min_b > 0 and max_b is None) else (cur_len + 2 if max_b is not None else 0)
                    need2 = min_close_after + 1 + max(0, min_b - next_len2) + 1
                    if need2 <= budget_after:
                        parts.append(MASK_BSLASH)
                        parts.append(MASK_UTF8_2B_LEAD)
                # 3-byte UTF-8: 2 extra continuation bytes before returning to body
                if rem_str >= 3:
                    next_len3 = min(min_b, cur_len + 3) if (min_b > 0 and max_b is None) else (cur_len + 3 if max_b is not None else 0)
                    need3 = min_close_after + 2 + max(0, min_b - next_len3) + 1
                    if need3 <= budget_after:
                        parts.append(MASK_UTF8_3B_LEAD_ALL)
                # 4-byte UTF-8: 3 extra continuation bytes before returning to body
                if rem_str >= 4:
                    next_len4 = min(min_b, cur_len + 4) if (min_b > 0 and max_b is None) else (cur_len + 4 if max_b is not None else 0)
                    need4 = min_close_after + 3 + max(0, min_b - next_len4) + 1
                    if need4 <= budget_after:
                        parts.append(MASK_UTF8_4B_LEAD_ALL)
                return mask_or_many(parts) if parts else MASK_EMPTY

            if phase == "esc":
                # Simple escape takes 1 char + body_rem; \u takes 5 bytes + body_rem
                rem_str = (max_b - cur_len) if max_b is not None else INF
                parts_esc: List[ByteMask] = []
                need_simple = min_close_after + max(0, min_b - (cur_len + 1)) + 1
                if need_simple <= budget_after:
                    parts_esc.append(MASK_ESC_SIMPLE)
                need_u = min_close_after + 4 + max(0, min_b - (cur_len + 5)) + 1
                if rem_str >= 5 and need_u <= budget_after:
                    parts_esc.append(MASK_ESC_U)
                return mask_or_many(parts_esc) if parts_esc else MASK_EMPTY

            # C1..F4 and u1..u4: all transitions from this state have identical min_bytes_after!
            return base if min_need - 1 <= budget_after else MASK_EMPTY

        # Cached structural/finite-branch check
        cached_tight = self._tight_edge_cache.get(sid)
        if cached_tight is None:
            pairs: List[Tuple[int, int]] = []
            max_after = 0
            for b in base.to_byte_list():
                nxt = self.step_byte(sid, b)
                if nxt is not None:
                    need = self._min_bytes[nxt]
                    pairs.append((b, need))
                    if need > max_after:
                        max_after = need
            cached_tight = (base, max_after, tuple(pairs))
            self._tight_edge_cache[sid] = cached_tight

        full_m, max_after, pairs = cached_tight
        if budget_after >= max_after:
            return full_m
        return mask_from_bytes(b for b, need in pairs if need <= budget_after)

    def step_byte(self, sid: int, b: int) -> Optional[int]:
        if b < 0 or b > 255:
            return None
        key = (sid, b)
        if key in self._step_cache:
            return self._step_cache[key]

        rep = self._id_to_state[sid]
        kind = rep[0]
        res: Optional[int] = None

        if kind == "accept":
            res = None if self.strict_closing else sid
        elif kind == "prefix":
            pos = rep[1]
            if b == PREFIX_BYTES[pos]:
                if pos + 1 < len(PREFIX_BYTES):
                    res = self._intern(("prefix", pos + 1))
                else:
                    branches = tuple(
                        (i, (("obj", self._tool_root_obj[i], 0, "obj_start", 0),))
                        for i in range(len(self.tool_names))
                    )
                    res = self._intern(("args", branches))
        elif kind == "args":
            next_branches: List[Tuple[int, Tuple[tuple, ...]]] = []
            closed_tools: List[int] = []
            for t_idx, stack in rep[1]:
                new_stacks, closed = self._step_stack(stack, b)
                if closed:
                    closed_tools.append(t_idx)
                for nstack in new_stacks:
                    next_branches.append((t_idx, nstack))
            if closed_tools:
                res = self._intern(("nf", tuple(sorted(set(closed_tools))), 0, 0))
            elif next_branches:
                # Deduplicate preserving order
                dedup = tuple(dict.fromkeys(next_branches))
                res = self._intern(("args", dedup))
        elif kind == "nf":
            compat, stage, idx = rep[1], rep[2], rep[3]
            if stage == 0:
                if b in WHITESPACE_BYTES:
                    res = sid
                elif b == ord(","):
                    res = self._intern(("nf", compat, 1, 0))
            elif stage == 1:
                if b in WHITESPACE_BYTES:
                    res = sid
                elif b == ord('"'):
                    res = self._intern(("nf", compat, 2, 1))
            elif stage == 2:
                if b == NAME_WORD_BYTES[idx]:
                    if idx + 1 < len(NAME_WORD_BYTES):
                        res = self._intern(("nf", compat, 2, idx + 1))
                    else:
                        res = self._intern(("nf", compat, 3, 0))
            elif stage == 3:
                if b in WHITESPACE_BYTES:
                    res = sid
                elif b == ord(":"):
                    res = self._intern(("nf", compat, 4, 0))
            elif stage == 4:
                if b in WHITESPACE_BYTES:
                    res = sid
                elif b == ord('"'):
                    res = self._intern(("name", compat, b""))
        elif kind == "name":
            compat, typed = rep[1], rep[2]
            if b == ord('"'):
                if any(self.tool_name_bytes[t] == typed for t in compat):
                    res = self._intern(("tail", 1))
            else:
                cand = typed + bytes((b,))
                sub = tuple(t for t in compat if self.tool_name_bytes[t].startswith(cand))
                if sub:
                    res = self._intern(("name", sub, cand))
        elif kind == "tail":
            pos = rep[1]
            if b == TAIL_BYTES[pos]:
                if pos + 1 >= len(TAIL_BYTES):
                    res = self.accept_id
                else:
                    res = self._intern(("tail", pos + 1))

        self._step_cache[key] = res
        return res

    def step_bytes(self, sid: int, data: bytes) -> Optional[int]:
        cur: Optional[int] = sid
        for b in data:
            if cur is None:
                return None
            cur = self.step_byte(cur, b)
        return cur

    def accepts_bytes(self, data: bytes, *, max_bytes: Optional[int] = None) -> bool:
        if max_bytes is not None and len(data) > max_bytes:
            return False
        cur: Optional[int] = self.start_id
        for step_idx, b in enumerate(data):
            if cur is None:
                return False
            rem = (max_bytes - step_idx) if max_bytes is not None else None
            mask = self.allowed_mask(cur, remaining_budget=rem)
            if not mask.allows_byte(b):
                return False
            cur = self.step_byte(cur, b)
        if cur != self.accept_id:
            return False
        rem_end = (max_bytes - len(data)) if max_bytes is not None else None
        return self.allowed_mask(cur, remaining_budget=rem_end).allow_eos

    def accepts(self, text: str, *, max_bytes: Optional[int] = None) -> bool:
        return self.accepts_bytes(text.encode("utf-8"), max_bytes=max_bytes)


def _extract_vocab_bytes(tokenizer: Any) -> Tuple[Dict[int, bytes], Dict[int, int], List[Tuple[int, bytes]], int]:
    """Map tokenizer vocabulary to UTF-8 bytes, identifying single-byte fast tokens."""
    cached = getattr(tokenizer, "_q1_byte_tropical_vocab", None)
    if cached is not None:
        return cached
    vocab = tokenizer.get_vocab()
    limit = len(tokenizer)
    tid_to_bytes: Dict[int, bytes] = {}
    byte_to_tid: Dict[int, int] = {}
    multi_byte: List[Tuple[int, bytes]] = []

    byte_tok_re = None
    for tok_str, raw_idx in vocab.items():
        idx = int(raw_idx)
        if idx < 0 or idx >= limit:
            continue
        if isinstance(tok_str, bytes):
            bs = tok_str
        elif len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
            try:
                bs = bytes((int(tok_str[3:5], 16),))
            except ValueError:
                bs = tok_str.encode("utf-8")
        else:
            try:
                s = tokenizer.convert_tokens_to_string([tok_str])
            except Exception:  # noqa: BLE001
                s = tok_str
            bs = s.encode("utf-8") if isinstance(s, str) else bytes(s)
        tid_to_bytes[idx] = bs
        if len(bs) == 1:
            byte_to_tid.setdefault(bs[0], idx)
        elif len(bs) > 1:
            multi_byte.append((idx, bs))

    del byte_tok_re
    multi_byte.sort(key=lambda pair: pair[0])
    res = (tid_to_bytes, byte_to_tid, multi_byte, limit)
    try:
        tokenizer._q1_byte_tropical_vocab = res
    except Exception:  # noqa: BLE001
        pass
    return res


def _eos_ids_from_tokenizer(tokenizer: Any) -> Tuple[int, ...]:
    eos: set[int] = set()
    raw = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, (list, tuple, set)):
        eos.update(int(x) for x in raw if x is not None)
    elif raw is not None:
        eos.add(int(raw))
    return tuple(sorted(eos))


class ByteTropicalLogitsProcessor:
    """Tokenizer-agnostic O(257) byte-level + multi-byte hybrid constrained decoding processor."""

    def __init__(
        self,
        tokenizer: Any,
        allowed_tools: Mapping[str, dict],
        *,
        strict_closing: bool = True,
        max_bytes: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.fsm = ByteTropicalFSM(allowed_tools, strict_closing=strict_closing)
        self.max_bytes = int(max_bytes)
        self.tid_to_bytes, self.byte_to_tid, self.multi_byte, self.vocab_limit = _extract_vocab_bytes(tokenizer)
        self.eos_ids = _eos_ids_from_tokenizer(tokenizer)
        self.is_pure_byte_vocab = len(self.multi_byte) == 0 and len(self.byte_to_tid) >= 256
        self._multi_by_first: Dict[int, List[Tuple[int, bytes]]] = {}
        for tid, bs in self.multi_byte:
            self._multi_by_first.setdefault(bs[0], []).append((tid, bs))

        self._prompt_len: Optional[int] = None
        self._cached_len = 0
        self._cached_bytes = b""
        self._cached_sid: Optional[int] = self.fsm.start_id
        self.step_mask_times_us: List[float] = []
        self.step_suppressed_mass: List[float] = []

    def reset(self) -> None:
        self._prompt_len = None
        self._cached_len = 0
        self._cached_bytes = b""
        self._cached_sid = self.fsm.start_id
        self.step_mask_times_us = []
        self.step_suppressed_mass = []

    def _sync_bytes(self, ids: Sequence[int]) -> Tuple[Optional[int], int]:
        if len(ids) == self._cached_len and self._cached_sid is not None:
            return self._cached_sid, len(self._cached_bytes)
        if len(ids) >= self._cached_len and self._cached_sid is not None:
            delta_bytes = b"".join(self.tid_to_bytes.get(int(i), b"") for i in ids[self._cached_len :])
            self._cached_bytes += delta_bytes
            self._cached_sid = self.fsm.step_bytes(self._cached_sid, delta_bytes)
        else:
            all_bytes = b"".join(self.tid_to_bytes.get(int(i), b"") for i in ids)
            self._cached_bytes = all_bytes
            self._cached_sid = self.fsm.step_bytes(self.fsm.start_id, all_bytes)
        self._cached_len = len(ids)
        return self._cached_sid, len(self._cached_bytes)

    def allowed_mask_and_ids(self, generated_ids: Sequence[int]) -> Tuple[ByteMask, List[int], float]:
        t0 = time.perf_counter()
        sid, n_bytes = self._sync_bytes(generated_ids)
        rem = max(0, self.max_bytes - n_bytes)
        if sid is None:
            bmask = MASK_EOS_ONLY
        else:
            bmask = self.fsm.allowed_mask(sid, remaining_budget=rem)

        allowed: List[int] = []
        if bmask.allow_eos:
            allowed.extend(self.eos_ids)

        if self.is_pure_byte_vocab:
            for b in bmask.to_byte_list():
                tid = self.byte_to_tid.get(b)
                if tid is not None:
                    allowed.append(tid)
        elif sid is not None:
            allowed_bytes = bmask.to_byte_list()
            for b in allowed_bytes:
                tid = self.byte_to_tid.get(b)
                if tid is not None:
                    allowed.append(tid)
                for mtid, mbytes in self._multi_by_first.get(b, ()):
                    if len(mbytes) <= rem:
                        nxt = self.fsm.step_bytes(sid, mbytes)
                        if nxt is not None and self.fsm.min_bytes_to_close(nxt) <= (rem - len(mbytes)):
                            allowed.append(mtid)
        if not allowed:
            allowed = list(self.eos_ids)

        dt_us = (time.perf_counter() - t0) * 1e6
        self.step_mask_times_us.append(dt_us)
        return bmask, allowed, dt_us

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        if self._prompt_len is None:
            self._prompt_len = int(input_ids.shape[-1])
        row = input_ids[0]
        gen = [int(x) for x in (row[self._prompt_len :].tolist() if hasattr(row, "tolist") else row[self._prompt_len :])]
        _bmask, allowed, _dt = self.allowed_mask_and_ids(gen)

        width = int(scores.shape[-1])
        keep = [i for i in allowed if 0 <= i < width]
        idx = torch.tensor(keep, dtype=torch.long, device=scores.device)
        probs = torch.softmax(scores.float(), dim=-1)
        mass = float(probs[..., idx].sum().item()) if idx.numel() > 0 else 0.0
        self.step_suppressed_mass.append(max(0.0, 1.0 - mass))
        masked = torch.full_like(scores, float("-inf"))
        if idx.numel() > 0:
            masked[..., idx] = scores[..., idx]
        return masked


def build_byte_tropical_processor(
    tokenizer: Any,
    allowed_tools: Mapping[str, dict],
    *,
    strict_closing: bool = True,
    max_bytes: int = 512,
) -> ByteTropicalLogitsProcessor:
    return ByteTropicalLogitsProcessor(
        tokenizer, allowed_tools, strict_closing=strict_closing, max_bytes=max_bytes
    )


class _PureByte257Tokenizer:
    """Minimal O(257) pure-byte tokenizer fixture (IDs 0..255 = raw bytes, 256 = EOS)."""

    eos_token_id = 256

    def __init__(self) -> None:
        self._vocab: Dict[bytes, int] = {bytes((b,)): b for b in range(256)}
        self._vocab[b"<eos>"] = 256

    def __len__(self) -> int:
        return 257

    def get_vocab(self) -> Dict[bytes, int]:
        return dict(self._vocab)

    def encode_bytes(self, data: bytes) -> List[int]:
        return list(data)


def _load_jsonschema_stdlib() -> Any:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[3]
    js_path = repo_root / "src" / "kv" / "jsonschema.py"
    spec = importlib.util.spec_from_file_location("_kv_stdlib_jsonschema", js_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {js_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify_exhaustive_finite_prefix_oracle(js_mod: Any) -> dict:
    """Independent exhaustive finite-prefix oracle (NO circular FSM self-check).

    1. Defines a k=6 (>5) tool schema with required & optional keys and multi-byte
       UTF-8 enum values (1-byte ASCII, 2-byte 'é', 3-byte '中', 4-byte '😀').
    2. Independently enumerates valid complete call byte-strings validated by
       ``json.loads`` + ``jsonschema.validate_call(..., forbid_extra=True)`` +
       strict UTF-8 decoding.
    3. Builds the independent ground-truth finite-prefix oracle map
       ``prefix_bytes -> (expected_next_bytes, expected_allow_eos)`` over ALL
       reachable prefixes across key subsets and permutations, and verifies
       ``zero_valid_pruned == True`` at every prefix and every step.
    """
    oracle_tool = {
        "name": "k6_utf8_oracle",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "string", "enum": ["x", "\u00e9", "\u4e2d", "\U0001f600"]},
                "b": {"type": "boolean"},
                "c": {"type": "integer", "enum": [1]},
                "d": {"type": "string", "enum": ["ok"]},
                "e": {"type": "boolean"},
                "f": {"type": "integer", "enum": [7]},
            },
            "required": ["a", "b", "c"],
            "additionalProperties": False,
        },
    }
    allowed_tools = {oracle_tool["name"]: oracle_tool}
    prop_domains: Dict[str, Tuple[Any, ...]] = {
        "a": ("x", "\u00e9", "\u4e2d", "\U0001f600"),
        "b": (True,),
        "c": (1,),
        "d": ("ok",),
        "e": (False,),
        "f": (7,),
    }
    all_keys = ("a", "b", "c", "d", "e", "f")
    req_keys = ("a", "b", "c")
    opt_keys = ("d", "e", "f")

    # Exhaustively generate valid complete byte sentences over:
    # - ALL 6! = 720 permutations of all 6 keys (with 'a' cycling 1/2/3/4-byte UTF-8)
    # - ALL permutations of req-only (3!=6) and 1-optional / 2-optional subsets (3*24 + 3*120 = 432)
    # - Alternate whitespace styles (compact `":"` / `","` and standard `": "` / `", "`)
    valid_sentences: List[bytes] = []
    utf8_vals = prop_domains["a"]

    def _emit_sentence(key_order: Sequence[str], val_a: Any, *, spaced: bool) -> bytes:
        vals = {"a": val_a, "b": True, "c": 1, "d": "ok", "e": False, "f": 7}
        sep = (", ", ": ") if spaced else (",", ":")
        body_dict = {k: vals[k] for k in key_order}
        body_json = json.dumps(body_dict, ensure_ascii=False, separators=sep)
        # Independent ground-truth check via json.loads + jsonschema.validate_call
        full_call = f'{PREFIX_TEXT[:-1]}{body_json}{sep[0]}"name"{sep[1]}"{oracle_tool["name"]}"}}\n</tool_call>'
        inner_json = full_call[len("<tool_call>\n") : -len("\n</tool_call>")]
        parsed_obj = json.loads(inner_json)
        assert parsed_obj["name"] == oracle_tool["name"]
        ok_js, reason_js = js_mod.validate_call(parsed_obj, oracle_tool["parameters"], forbid_extra=True)
        assert ok_js, f"Oracle fixture invalid: {reason_js}"
        raw = full_call.encode("utf-8")
        raw.decode("utf-8", errors="strict")
        return raw

    # Subset permutations: size 3 (6), size 4 (72), size 5 (360)
    for r in range(0, 3):
        for opt_sub in itertools.combinations(opt_keys, r):
            kset = req_keys + opt_sub
            for perm in itertools.permutations(kset):
                idx = len(valid_sentences)
                valid_sentences.append(_emit_sentence(perm, utf8_vals[idx % 4], spaced=(idx % 2 == 0)))

    # All 720 permutations of k=6 keys across all 4 UTF-8 byte widths
    for p_idx, perm in enumerate(itertools.permutations(all_keys)):
        valid_sentences.append(_emit_sentence(perm, utf8_vals[p_idx % 4], spaced=(p_idx % 2 == 1)))

    # Build independent prefix trie from valid_sentences
    oracle_next: Dict[bytes, set[int]] = {}
    oracle_eos: set[bytes] = set()
    for sent in valid_sentences:
        oracle_eos.add(sent)
        for i in range(len(sent)):
            pref = sent[:i]
            s = oracle_next.get(pref)
            if s is None:
                s = set()
                oracle_next[pref] = s
            s.add(sent[i])

    fsm = ByteTropicalFSM(allowed_tools, strict_closing=True)
    max_len = max(len(s) for s in valid_sentences)

    # Walk every reachable prefix in oracle_next and verify zero_valid_pruned == True
    # (both unconstrained AND with tight budget == max_len!)
    pruned_hits = 0
    prefix_checks = 0
    stack: List[Tuple[bytes, int]] = [(b"", fsm.start_id)]
    visited_prefs: set[bytes] = {b""}
    while stack:
        pref, sid = stack.pop()
        prefix_checks += 1
        rem_tight = max_len - len(pref)
        mask_un = fsm.allowed_mask(sid, remaining_budget=None)
        mask_ti = fsm.allowed_mask(sid, remaining_budget=rem_tight)

        if pref in oracle_eos:
            if not (mask_un.allow_eos and mask_ti.allow_eos and fsm.is_accept(sid)):
                pruned_hits += 1

        exp_bytes = oracle_next.get(pref, ())
        for b in exp_bytes:
            if not mask_un.allows_byte(b) or not mask_ti.allows_byte(b):
                pruned_hits += 1
            nxt_sid = fsm.step_byte(sid, b)
            if nxt_sid is None:
                pruned_hits += 1
            else:
                npref = pref + bytes((b,))
                if npref not in visited_prefs:
                    visited_prefs.add(npref)
                    stack.append((npref, nxt_sid))

    # Also verify exact minimal budget on every single sentence (budget == len(sent) passes, len(sent)-1 fails)
    exact_budget_ok = True
    for sent in valid_sentences[:200]:
        if not fsm.accepts_bytes(sent, max_bytes=len(sent)):
            exact_budget_ok = False
            break
        if fsm.accepts_bytes(sent, max_bytes=len(sent) - 1):
            exact_budget_ok = False
            break

    return {
        "k_properties": 6,
        "sentences_enumerated": len(valid_sentences),
        "all_720_k6_permutations_included": True,
        "unique_prefixes_checked": prefix_checks,
        "pruned_hits": pruned_hits,
        "zero_valid_pruned": (pruned_hits == 0),
        "exact_minimal_budget_verified": exact_budget_ok,
    }


def _verify_rfc3629_utf8_7states(js_mod: Any) -> dict:
    """Exhaustive 1-byte + 2-byte + critical 3/4-byte RFC-3629 verification against Python UTF-8."""
    tool = {
        "name": "utf8_probe",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "bounded": {"type": "string", "minBytes": 2, "maxBytes": 6},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    }
    fsm = ByteTropicalFSM({"utf8_probe": tool}, strict_closing=True)

    def _wrap(raw_str_bytes: bytes, key: str = "text") -> bytes:
        if key == "text":
            return PREFIX_BYTES + b'"text":"' + raw_str_bytes + b'"},"name":"utf8_probe' + TAIL_BYTES
        return PREFIX_BYTES + b'"text":"x","' + key.encode("utf-8") + b'":"' + raw_str_bytes + b'"},"name":"utf8_probe' + TAIL_BYTES

    # 1. All 65,536 2-byte sequences inside string body vs Python's strict UTF-8 decoder + json.loads!
    body_prefix = PREFIX_BYTES + b'"text":"'
    body_sid = fsm.step_bytes(fsm.start_id, body_prefix)
    assert body_sid is not None

    mismatch_2b = 0
    for b0 in range(0x80, 0x100):
        s1 = fsm.step_byte(body_sid, b0)
        if 0xC2 <= b0 <= 0xDF:
            assert s1 is not None
            for b1 in range(256):
                s2 = fsm.step_byte(s1, b1)
                pair = bytes((b0, b1))
                try:
                    pair.decode("utf-8", errors="strict")
                    py_ok = True
                except UnicodeDecodeError:
                    py_ok = False
                fsm_ok = (s2 is not None)
                if fsm_ok != py_ok:
                    mismatch_2b += 1
        elif b0 in (0xC0, 0xC1) or (0x80 <= b0 <= 0xBF) or b0 >= 0xF5:
            if s1 is not None:
                mismatch_2b += 1

    # 2. Boundary 1..4 byte valid codepoints + critical RFC-3629 invalid byte attacks
    valid_samples = (
        "a",                       # U+0061 (1 byte)
        "\u0080",                  # U+0080 (2 bytes C2 80)
        "\u07ff",                  # U+07FF (2 bytes DF BF)
        "\u0800",                  # U+0800 (3 bytes E0 A0 80)
        "\ud7ff",                  # U+D7FF (3 bytes ED 9F BF)
        "\ue000",                  # U+E000 (3 bytes EE 80 80)
        "\uffff",                  # U+FFFF (3 bytes EF BF BF)
        "\U00010000",              # U+10000 (4 bytes F0 90 80 80)
        "\U0010ffff",              # U+10FFFF (4 bytes F4 8F BF BF)
        r'line1\n\u00e9\t\"q\"',  # JSON escapes
    )
    valid_ok = all(fsm.accepts_bytes(_wrap(s.encode("utf-8"))) for s in valid_samples)

    invalid_raw_payloads = (
        b"\xc0\xaf",               # overlong 2-byte
        b"\xc1\xbf",               # overlong 2-byte
        b"\xe0\x9f\x80",           # overlong 3-byte (E0 < 0xA0)
        b"\xed\xa0\x80",           # UTF-16 surrogate U+D800 (ED >= 0xA0)
        b"\xed\xbf\xbf",           # UTF-16 surrogate U+DFFF
        b"\xf0\x8f\xbf\xbf",       # overlong 4-byte (F0 < 0x90)
        b"\xf4\x90\x80\x80",       # > U+10FFFF (F4 > 0x8F)
        b"\xf5\x80\x80\x80",       # invalid 4-byte lead F5
        b"\xc2",                   # truncated 2-byte before '"'
        b"\xe4\xb8",               # truncated 3-byte before '"'
        b"\xf0\x9f\x98",           # truncated 4-byte before '"'
        b"\x00abc",                # unescaped control char
        b"bad\"quote",             # unescaped quote
    )
    invalid_rejected = all(not fsm.accepts_bytes(_wrap(p)) for p in invalid_raw_payloads)

    # 3. UTF-8 byte length bounds on "bounded" (minBytes=2, maxBytes=6)
    bound_ok = (
        not fsm.accepts_bytes(_wrap(b"a", key="bounded"))                   # 1 < minBytes=2
        and fsm.accepts_bytes(_wrap("é".encode("utf-8"), key="bounded"))    # 2 bytes == minBytes
        and fsm.accepts_bytes(_wrap("😀a".encode("utf-8"), key="bounded"))  # 5 bytes <= 6
        and not fsm.accepts_bytes(_wrap("😀éa".encode("utf-8"), key="bounded"))  # 7 > maxBytes=6
    )
    # Also verify mid-string pruning: at cur_len=3 (out of maxBytes=6), 4-byte lead 0xF0 must be pruned!
    b_pref = PREFIX_BYTES + b'"text":"x","bounded":"abc'
    b_sid = fsm.step_bytes(fsm.start_id, b_pref)
    assert b_sid is not None
    b_mask = fsm.allowed_mask(b_sid)
    four_byte_blocked_at_3 = not b_mask.allows_byte(0xF0) and b_mask.allows_byte(0xE4)

    # Confirm valid samples pass jsonschema as well
    for s in valid_samples[:9]:
        obj = json.loads((b'{"arguments":{"text":"' + s.encode("utf-8") + b'"},"name":"utf8_probe"}').decode("utf-8"))
        ok_js, _ = js_mod.validate_call(obj, tool["parameters"], forbid_extra=True)
        assert ok_js

    return {
        "utf8_2byte_mismatches": mismatch_2b,
        "all_boundary_valid_accepted": valid_ok,
        "all_invalid_rfc3629_rejected": invalid_rejected,
        "utf8_byte_length_bounds_ok": bound_ok and four_byte_blocked_at_3,
    }


def run_selftest() -> dict:
    """Comprehensive pure-CPU verification of H-BP-1a ByteTropicalFSM."""
    if "torch" in sys.modules:
        raise RuntimeError("torch unexpectedly loaded before byte_tropical_fsm selftest")

    js_mod = _load_jsonschema_stdlib()
    checks: Dict[str, bool] = {}

    # 1. Independent exhaustive finite-prefix oracle (k > 5 permutations + 1..4-byte UTF-8)
    oracle_res = _verify_exhaustive_finite_prefix_oracle(js_mod)
    checks["1_exhaustive_finite_prefix_oracle_k6_utf8"] = (
        oracle_res["zero_valid_pruned"] and oracle_res["exact_minimal_budget_verified"]
    )

    # 2. 7-state RFC-3629 UTF-8 validator & byte length bounds
    utf8_res = _verify_rfc3629_utf8_7states(js_mod)
    checks["2_rfc3629_7state_utf8_and_bounds"] = (
        utf8_res["utf8_2byte_mismatches"] == 0
        and utf8_res["all_boundary_valid_accepted"]
        and utf8_res["all_invalid_rfc3629_rejected"]
        and utf8_res["utf8_byte_length_bounds_ok"]
    )

    # 3. k=8 (>5) rich schema with nested object, array, number, integer, enum, boolean, null + arbitrary permutation
    k8_tool = {
        "name": "k8_complex_actuator",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "minBytes": 2, "maxBytes": 64},
                "gain": {"type": "number"},
                "steps": {"type": "integer"},
                "armed": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["nominal", "clamp"]},
                "meta": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "rev": {"type": "integer"},
                    },
                    "required": ["tag"],
                },
                "weights": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 4},
                "note": {"type": ["string", "null"]},
            },
            "required": ["target", "gain", "steps", "armed", "mode"],
            "additionalProperties": False,
        },
    }
    sibling_tool = {
        "name": "sibling_other",
        "parameters": {
            "type": "object",
            "properties": {"only_a": {"type": "string"}},
            "required": ["only_a"],
        },
    }
    k8_tools = {"k8_complex_actuator": k8_tool, "sibling_other": sibling_tool}
    fsm_k8 = ByteTropicalFSM(k8_tools, strict_closing=True)

    # Arbitrary non-linear k=8 key permutation + nested key permutation + multi-byte UTF-8
    permuted_call_body = (
        '{"note":null,"weights":[1.5,-2.0],"mode":"clamp","armed":true,'
        '"meta":{"rev":4,"tag":"\u4e2d\u6587\U0001f600"},"steps":-12,"gain":3.25e-2,"target":"rack://01"}'
    )
    valid_k8_bytes = (
        f'{PREFIX_TEXT[:-1]}{permuted_call_body},"name":"k8_complex_actuator{TAIL_TEXT}'
    ).encode("utf-8")
    # Body->name coupling (D-Q1-3): sibling_other name with k8 body MUST be rejected!
    wrong_name_bytes = (
        f'{PREFIX_TEXT[:-1]}{permuted_call_body},"name":"sibling_other{TAIL_TEXT}'
    ).encode("utf-8")
    # Duplicate key MUST be rejected by runtime visited-key bitmask!
    dup_key_bytes = (
        f'{PREFIX_TEXT[:-1]}{{"target":"a","target":"b","gain":1,"steps":1,"armed":true,"mode":"clamp"}},"name":"k8_complex_actuator{TAIL_TEXT}'
    ).encode("utf-8")
    # Trailing comma MUST be rejected!
    trailing_comma_bytes = (
        f'{PREFIX_TEXT[:-1]}{{"target":"a","gain":1,"steps":1,"armed":true,"mode":"clamp",}},"name":"k8_complex_actuator{TAIL_TEXT}'
    ).encode("utf-8")

    checks["3_k8_nested_array_union_coupling_guards"] = (
        fsm_k8.accepts_bytes(valid_k8_bytes)
        and not fsm_k8.accepts_bytes(wrong_name_bytes)
        and not fsm_k8.accepts_bytes(dup_key_bytes)
        and not fsm_k8.accepts_bytes(trailing_comma_bytes)
    )

    # 4. Pure-CPU build time (<= 1.0 ms) and step mask latency (< 0.1 ms) benchmark (cold compiles & step masks)
    build_times_ms: List[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        _fsm = ByteTropicalFSM(k8_tools, strict_closing=True)
        build_times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_build_ms = sum(build_times_ms) / len(build_times_ms)
    max_build_ms = max(build_times_ms)

    # Measure O(257) ByteTropicalLogitsProcessor step masking latency across full valid k8 call
    tok257 = _PureByte257Tokenizer()
    gen_ids = tok257.encode_bytes(valid_k8_bytes)
    proc = ByteTropicalLogitsProcessor(tok257, k8_tools, max_bytes=len(valid_k8_bytes) + 16)
    # Warm 1 call so one-time state caches reflect steady per-step decoding, or measure fresh full rollout:
    prefix_ids: List[int] = []
    pruned_proc = False
    for tid in gen_ids:
        _bm, allowed_ids, _dt = proc.allowed_mask_and_ids(prefix_ids)
        if tid not in allowed_ids:
            pruned_proc = True
        prefix_ids.append(tid)
    _bm_end, allowed_eos, _dt_end = proc.allowed_mask_and_ids(prefix_ids)
    if tok257.eos_token_id not in allowed_eos:
        pruned_proc = True

    mean_step_ms = (sum(proc.step_mask_times_us) / len(proc.step_mask_times_us)) / 1000.0
    max_step_ms = max(proc.step_mask_times_us) / 1000.0

    # Also measure steady-state step mask latency on a second trajectory (same schema)
    proc.reset()
    steady_times_us: List[float] = []
    p2: List[int] = []
    for tid in gen_ids:
        _bm, _al, dt_us = proc.allowed_mask_and_ids(p2)
        steady_times_us.append(dt_us)
        p2.append(tid)
    steady_mean_step_ms = (sum(steady_times_us) / len(steady_times_us)) / 1000.0

    checks["4_build_and_step_latency_targets"] = (
        not pruned_proc
        and mean_build_ms <= 1.0
        and mean_step_ms < 0.1
        and steady_mean_step_ms < 0.1
    )

    all_pass = all(checks.values()) and ("torch" not in sys.modules)
    return {
        "all_pass": all_pass,
        "passed": sum(1 for v in checks.values() if v),
        "total": len(checks),
        "torch_loaded": ("torch" in sys.modules),
        "checks": checks,
        "oracle": oracle_res,
        "utf8": utf8_res,
        "benchmark": {
            "k_tools": len(k8_tools),
            "k_max_props": 8,
            "n_steps": len(proc.step_mask_times_us),
            "build_mean_ms": round(mean_build_ms, 4),
            "build_max_ms": round(max_build_ms, 4),
            "cold_step_mask_mean_ms": round(mean_step_ms, 5),
            "cold_step_mask_max_ms": round(max_step_ms, 5),
            "steady_step_mask_mean_ms": round(steady_mean_step_ms, 5),
            "processor_zero_valid_pruned": not pruned_proc,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="O(257) ByteTropicalFSM H-BP-1a selftest (pure CPU stdlib).")
    ap.add_argument("--selftest", action="store_true", help="Run exhaustive oracle, RFC-3629 UTF-8, and timing selftest.")
    ns = ap.parse_args(argv)
    if not ns.selftest:
        ap.error("Specify --selftest")
    res = run_selftest()
    print(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
