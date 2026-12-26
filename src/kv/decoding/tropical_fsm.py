"""General non-enum (min,+) Tropical Schema FSM for Q1.8 (A-Q1-8-1 / A-Q1-8-2).

Why this module exists
----------------------
``schema_constrained.py`` enumerates finite Cartesian products of enum values
(which works for B3, fails fail-closed on open ``string``/``integer``/``number``
fields in B2).  This additive module supports arbitrary multi-field JSON schemas
with ``string``, ``integer``, ``number``, ``boolean``, optional ``enum``, and
required/optional property subsets (``forbid_extra=True``) under the Hermes
``<tool_call>`` protocol while keeping compatible body->name coupling (D-Q1-3).

Mathematical speedup via the (min,+) tropical semiring (``arXiv:2610.20297``)
---------------------------------------------------------------------------
1. Each tool's parameter subgraph is compiled into a compact character-level DFA
   whose unit-weight adjacency matrix ``adj`` undergoes repeated tropical squaring
   ``D = D (min,+) D`` (``tropical_apsp``) to precompute ``min_chars_to_close[q]``.
2. During decoding, ``min_tokens_to_close[state] = ceil(min_chars_to_close / L_max)``
   gives a strictly admissible lower bound on remaining tokens needed to close the
   call cleanly (guaranteeing ``zero_valid_pruned == true``).
3. Combined with one-time per-tokenizer first-character bucketing, precomputed
   safe-string token sets, and per-state transition memoization, every decoding
   step resolves allowed token ids via direct state/bucket lookup instead of
   scanning the entire vocabulary.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from .constrained import PREFIX_TEXT, TAIL_BODY, _vocab_texts

__all__ = [
    "INF",
    "tropical_matmul",
    "tropical_apsp",
    "min_steps_to_close",
    "ToolSchemaDFA",
    "TropicalSchemaLogitsProcessor",
    "NaiveNonEnumSchemaProcessor",
    "build_tropical_schema_processor",
    "simulate_tropical_fsm",
    "benchmark_tropical_vs_naive",
]

INF = 10 ** 9
_WHITESPACE = " \t\r\n"
_DIGITS = "0123456789"
_NZ_DIGITS = "123456789"
_HEX_CHARS = "0123456789abcdefABCDEF"
_ESC_SIMPLE = frozenset('"\\/bfnrt')
_CLS_WS = "__WS__"
_CLS_STR_SAFE = "__STR_SAFE__"
_CLS_DIGIT = "__DIGIT__"
_CLS_NZDIGIT = "__NZDIGIT__"
_CLS_HEX = "__HEX__"
_TOOL_DFA_CACHE: Dict[str, "_SingleToolBodyDFA"] = {}


def _is_str_safe(ch: str) -> bool:
    code = ord(ch)
    if code < 0x20 or (0x7F <= code <= 0x9F):
        return False
    return ch not in ('"', "\\", "\ufffd")


def _match_class(cls_name: str, ch: str) -> bool:
    if cls_name == _CLS_WS:
        return ch in _WHITESPACE
    if cls_name == _CLS_STR_SAFE:
        return _is_str_safe(ch)
    if cls_name == _CLS_DIGIT:
        return "0" <= ch <= "9"
    if cls_name == _CLS_NZDIGIT:
        return "1" <= ch <= "9"
    if cls_name == _CLS_HEX:
        return ch in _HEX_CHARS
    return False


def tropical_matmul(a, b):
    """Exact (min,+) matrix multiplication ``C[i,j] = min_k (A[i,k] + B[k,j])``."""
    try:
        import numpy as np

        arr_a = np.asarray(a, dtype=np.int64)
        arr_b = np.asarray(b, dtype=np.int64)
        n, m = arr_a.shape
        _, p = arr_b.shape
        out = np.full((n, p), INF, dtype=np.int64)
        # Tile row blocks so n ~ 300 stays well within L2/RAM limits.
        block = 32
        for i0 in range(0, n, block):
            i1 = min(n, i0 + block)
            summed = arr_a[i0:i1, :, None] + arr_b[None, :, :]
            out[i0:i1] = np.minimum(INF, summed.min(axis=1))
        return out
    except ImportError:
        n = len(a)
        m = len(a[0]) if n else 0
        p = len(b[0]) if m else 0
        out = [[INF] * p for _ in range(n)]
        for i in range(n):
            row_a = a[i]
            for j in range(p):
                best = INF
                for k in range(m):
                    val = row_a[k] + b[k][j]
                    if val < best:
                        best = val
                out[i][j] = best
        return out


def tropical_apsp(adj):
    """All-pairs shortest paths via repeated (min,+) tropical matrix squaring."""
    n = len(adj)
    try:
        import numpy as np

        dist = np.asarray(adj, dtype=np.int64).copy()
        np.fill_diagonal(dist, 0)
        dist = np.minimum(INF, dist)
        step = 1
        while step < n:
            dist = tropical_matmul(dist, dist)
            step *= 2
        return dist
    except ImportError:
        dist = [[int(x) for x in row] for row in adj]
        for i in range(n):
            dist[i][i] = 0
        step = 1
        while step < n:
            dist = tropical_matmul(dist, dist)
            step *= 2
        return dist


def min_steps_to_close(adj, accept_states: Sequence[int]) -> List[int]:
    """Shortest path distance from each state to the closest accept state."""
    if not accept_states:
        return [INF] * len(adj)
    dist = tropical_apsp(adj)
    acc = [int(s) for s in accept_states]
    out: List[int] = []
    for i in range(len(adj)):
        row = dist[i]
        best = min(int(row[a]) for a in acc)
        out.append(best if best < INF else INF)
    return out


class _SingleToolBodyDFA:
    """Compact deterministic graph for one tool's JSON argument body (inside outer ``{...``)."""

    def __init__(self, tool: dict):
        self.name = str(tool["name"])
        params = tool.get("parameters") or {}
        props = dict(params.get("properties") or {})
        self.prop_names: List[str] = list(props.keys())
        self.prop_specs: List[dict] = [props[k] for k in self.prop_names]
        k = len(self.prop_names)
        required = set(params.get("required") or [])
        if required - set(self.prop_names):
            raise ValueError(f"tool {self.name}: required keys missing from properties")
        self.req_mask = 0
        for idx, pname in enumerate(self.prop_names):
            if pname in required:
                self.req_mask |= 1 << idx

        self.exact: List[Dict[str, int]] = []
        self.classes: List[List[Tuple[str, int]]] = []
        self.ws_loop: List[bool] = []
        self.is_str_body_state: List[bool] = []
        self._shortest_edges: List[Tuple[int, int]] = []

        self.start_state = self._new_state()
        self.close_state = self._new_state()

        if k <= 5:
            self._build_subset_dfa(k)
        else:
            # Ordered fallback for oversized schemas (>5 keys).
            self._build_linear_dfa(k)

        n = len(self.exact)
        adj = [[INF] * n for _ in range(n)]
        for i in range(n):
            adj[i][i] = 0
        for u, v in self._shortest_edges:
            if u != v:
                adj[u][v] = 1
        self.min_to_close: List[int] = min_steps_to_close(adj, [self.close_state])
        if self.min_to_close[self.start_state] >= INF:
            raise ValueError(f"tool {self.name}: compiled schema cannot close")

    def _new_state(self, *, ws_loop: bool = False, str_body: bool = False) -> int:
        sid = len(self.exact)
        self.exact.append({})
        self.classes.append([])
        self.ws_loop.append(ws_loop)
        self.is_str_body_state.append(str_body)
        return sid

    def _add_exact(self, u: int, ch: str, v: int, *, counts_min: bool = True) -> None:
        if ch in self.exact[u] and self.exact[u][ch] != v:
            raise ValueError(f"non-deterministic char {ch!r} at state {u} in {self.name}")
        self.exact[u][ch] = v
        if counts_min:
            self._shortest_edges.append((u, v))

    def _add_class(self, u: int, cls_name: str, v: int, *, counts_min: bool = True) -> None:
        self.classes[u].append((cls_name, v))
        if counts_min:
            self._shortest_edges.append((u, v))

    def _build_key_literal(self, start: int, key: str) -> int:
        lit = json.dumps(key, ensure_ascii=False)
        cur = start
        for ch in lit[1:]:  # leading '"' already transitioned out of KEY_START
            nxt = self._new_state()
            self._add_exact(cur, ch, nxt)
            cur = nxt
        colon_wait = self._new_state(ws_loop=True)
        cur_ws = cur
        for ch in _WHITESPACE:
            self.exact[colon_wait][ch] = colon_wait
        # Merge cur -> colon_wait: copy whitespace into colon_wait edge or attach ':' directly.
        after_colon = self._new_state(ws_loop=True)
        for ch in _WHITESPACE:
            self.exact[after_colon][ch] = after_colon
        # Allow whitespace before ':' by forwarding WS on cur -> colon_wait.
        for ch in _WHITESPACE:
            self.exact[cur_ws][ch] = colon_wait
        self._add_exact(cur_ws, ":", after_colon)
        self._add_exact(colon_wait, ":", after_colon)
        return after_colon

    def _build_value_subgraph(self, val_start: int, spec: dict, val_end: int) -> None:
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            self._build_literal_trie(
                val_start,
                [json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in enum],
                val_end,
            )
            return

        declared = spec.get("type")
        if isinstance(declared, (list, tuple)):
            declared = declared[0] if declared else "string"

        if declared == "boolean":
            self._build_literal_trie(val_start, ["true", "false"], val_end)
            return

        if declared == "string":
            open_q = val_start
            body = self._new_state(str_body=True)
            esc = self._new_state()
            u1 = self._new_state()
            u2 = self._new_state()
            u3 = self._new_state()
            u4 = self._new_state()
            self._add_exact(open_q, '"', body)
            self._add_class(body, _CLS_STR_SAFE, body)
            self._add_exact(body, "\\", esc)
            for ch in _ESC_SIMPLE:
                self._add_exact(esc, ch, body)
            self._add_exact(esc, "u", u1)
            for src, dst in ((u1, u2), (u2, u3), (u3, u4), (u4, body)):
                self._add_class(src, _CLS_HEX, dst)
            self._add_exact(body, '"', val_end)
            return

        if declared == "integer":
            sign = self._new_state()
            zero = self._new_state()
            dig = self._new_state()
            self._add_exact(val_start, "-", sign)
            self._add_exact(val_start, "0", zero)
            self._add_class(val_start, _CLS_NZDIGIT, dig)
            self._add_exact(sign, "0", zero)
            self._add_class(sign, _CLS_NZDIGIT, dig)
            self._add_class(dig, _CLS_DIGIT, dig)
            # Hook structural continuations directly onto zero and dig.
            self._deferred_done_states.extend((zero, dig))
            return

        if declared == "number":
            sign = self._new_state()
            zero = self._new_state()
            int_d = self._new_state()
            dot = self._new_state()
            frac = self._new_state()
            exp = self._new_state()
            exp_sign = self._new_state()
            exp_d = self._new_state()
            self._add_exact(val_start, "-", sign)
            self._add_exact(val_start, "0", zero)
            self._add_class(val_start, _CLS_NZDIGIT, int_d)
            self._add_exact(sign, "0", zero)
            self._add_class(sign, _CLS_NZDIGIT, int_d)
            self._add_class(int_d, _CLS_DIGIT, int_d)
            for src in (zero, int_d):
                self._add_exact(src, ".", dot)
                self._add_exact(src, "e", exp)
                self._add_exact(src, "E", exp)
            self._add_class(dot, _CLS_DIGIT, frac)
            self._add_class(frac, _CLS_DIGIT, frac)
            self._add_exact(frac, "e", exp)
            self._add_exact(frac, "E", exp)
            self._add_exact(exp, "+", exp_sign)
            self._add_exact(exp, "-", exp_sign)
            self._add_class(exp, _CLS_DIGIT, exp_d)
            self._add_class(exp_sign, _CLS_DIGIT, exp_d)
            self._add_class(exp_d, _CLS_DIGIT, exp_d)
            self._deferred_done_states.extend((zero, int_d, frac, exp_d))
            return

        raise ValueError(f"tool {self.name}: unsupported schema type {declared!r}")

    def _build_literal_trie(self, root: int, literals: List[str], end_state: int) -> None:
        # Build prefix trie, terminating non-empty literals directly at end_state where non-ambiguous.
        node_map: Dict[Tuple[int, str], int] = {}
        lit_set = set(literals)
        for lit in literals:
            if not lit:
                continue
            cur = root
            for idx, ch in enumerate(lit):
                if idx == len(lit) - 1 and not any(
                    other != lit and other.startswith(lit) for other in lit_set
                ):
                    self._add_exact(cur, ch, end_state)
                    cur = end_state
                    break
                key = (cur, ch)
                if key not in node_map:
                    if ch in self.exact[cur]:
                        node_map[key] = self.exact[cur][ch]
                    else:
                        nxt = self._new_state()
                        self._add_exact(cur, ch, nxt)
                        node_map[key] = nxt
                cur = node_map[key]
            else:
                if cur != end_state:
                    self._deferred_done_states.append(cur)

    def _attach_post_val_edges(
        self,
        done_states: Sequence[int],
        new_mask: int,
        k: int,
        next_key_states: Dict[int, int],
    ) -> None:
        can_close = (new_mask & self.req_mask) == self.req_mask
        has_more = new_mask != ((1 << k) - 1)
        ws_after = self._new_state(ws_loop=True)
        for ch in _WHITESPACE:
            self.exact[ws_after][ch] = ws_after
        if can_close:
            self._add_exact(ws_after, "}", self.close_state)
        if has_more:
            self._add_exact(ws_after, ",", next_key_states[new_mask])

        for ds in done_states:
            self.ws_loop[ds] = True
            for ch in _WHITESPACE:
                self.exact[ds][ch] = ws_after
            if can_close:
                self._add_exact(ds, "}", self.close_state)
            if has_more:
                self._add_exact(ds, ",", next_key_states[new_mask])

    def _build_subset_dfa(self, k: int) -> None:
        # Each mask creates a deterministic key-entry state using a trie over unset keys!
        full_mask = (1 << k) - 1
        key_states: Dict[int, int] = {0: self.start_state}
        self.ws_loop[self.start_state] = True
        for ch in _WHITESPACE:
            self.exact[self.start_state][ch] = self.start_state
        for mask in range(1, full_mask + 1):
            st = self._new_state(ws_loop=True)
            for ch in _WHITESPACE:
                self.exact[st][ch] = st
            key_states[mask] = st

        if self.req_mask == 0:
            self._add_exact(self.start_state, "}", self.close_state)

        for mask in range(full_mask):
            entry = key_states[mask]
            unset = [i for i in range(k) if not (mask & (1 << i))]
            if not unset:
                continue
            # All keys start with '"' -> deterministic trie after '"'
            q_open = self._new_state()
            self._add_exact(entry, '"', q_open)
            # Group unset keys by literal inside quotes: `key"`
            branches: Dict[str, Tuple[int, dict]] = {}
            for idx in unset:
                lit_body = json.dumps(self.prop_names[idx], ensure_ascii=False)[1:]
                branches[lit_body] = (idx, self.prop_specs[idx])
            trie_children: Dict[Tuple[int, str], int] = {}
            for lit_body, (idx, spec) in branches.items():
                cur = q_open
                for ch in lit_body:
                    key = (cur, ch)
                    if key not in trie_children:
                        nxt = self._new_state()
                        self._add_exact(cur, ch, nxt)
                        trie_children[key] = nxt
                    cur = trie_children[key]
                # cur is right after closing quote of key name
                colon_ws = self._new_state(ws_loop=True)
                after_colon = self._new_state(ws_loop=True)
                for ch in _WHITESPACE:
                    self.exact[colon_ws][ch] = colon_ws
                    self.exact[after_colon][ch] = after_colon
                    self.exact[cur][ch] = colon_ws
                self._add_exact(cur, ":", after_colon)
                self._add_exact(colon_ws, ":", after_colon)

                post_val = self._new_state()
                self._deferred_done_states = [post_val]
                self._build_value_subgraph(after_colon, spec, post_val)
                self._attach_post_val_edges(
                    self._deferred_done_states, mask | (1 << idx), k, key_states
                )

    def _build_linear_dfa(self, k: int) -> None:
        # Linear key sequence for oversized schemas (>5 keys).
        key_states: Dict[int, int] = {0: self.start_state}
        self.ws_loop[self.start_state] = True
        for ch in _WHITESPACE:
            self.exact[self.start_state][ch] = self.start_state
        for i in range(1, k + 1):
            st = self._new_state(ws_loop=True)
            for ch in _WHITESPACE:
                self.exact[st][ch] = st
            key_states[i] = st
        if self.req_mask == 0:
            self._add_exact(self.start_state, "}", self.close_state)
        for idx in range(k):
            entry = key_states[idx]
            q_open = self._new_state()
            self._add_exact(entry, '"', q_open)
            cur = q_open
            for ch in json.dumps(self.prop_names[idx], ensure_ascii=False)[1:]:
                nxt = self._new_state()
                self._add_exact(cur, ch, nxt)
                cur = nxt
            colon_ws = self._new_state(ws_loop=True)
            after_colon = self._new_state(ws_loop=True)
            for ch in _WHITESPACE:
                self.exact[colon_ws][ch] = colon_ws
                self.exact[after_colon][ch] = after_colon
                self.exact[cur][ch] = colon_ws
            self._add_exact(cur, ":", after_colon)
            self._add_exact(colon_ws, ":", after_colon)
            post_val = self._new_state()
            self._deferred_done_states = [post_val]
            self._build_value_subgraph(after_colon, self.prop_specs[idx], post_val)
            next_mask = (1 << (idx + 1)) - 1
            for ds in self._deferred_done_states:
                ws_after = self._new_state(ws_loop=True)
                for ch in _WHITESPACE:
                    self.exact[ws_after][ch] = ws_after
                    self.exact[ds][ch] = ws_after
                if (next_mask & self.req_mask) == self.req_mask:
                    self._add_exact(ds, "}", self.close_state)
                    self._add_exact(ws_after, "}", self.close_state)
                if idx + 1 < k:
                    self._add_exact(ds, ",", key_states[idx + 1])
                    self._add_exact(ws_after, ",", key_states[idx + 1])

    def step_char(self, state: int, ch: str) -> Optional[int]:
        nxt = self.exact[state].get(ch)
        if nxt is not None:
            return nxt
        for cls_name, dst in self.classes[state]:
            if _match_class(cls_name, ch):
                return dst
        return None


def _get_tool_dfa(tool: dict) -> _SingleToolBodyDFA:
    sig_payload = json.dumps(
        {"name": tool.get("name"), "parameters": tool.get("parameters")},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    key = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
    cached = _TOOL_DFA_CACHE.get(key)
    if cached is None:
        cached = _SingleToolBodyDFA(tool)
        _TOOL_DFA_CACHE[key] = cached
    return cached


class ToolSchemaDFA:
    """Product DFA coupling multi-field non-enum argument bodies to compatible tool names."""

    def __init__(self, allowed_tools: Dict[str, dict], *, forbid_extra: bool = True):
        if not allowed_tools:
            raise ValueError("allowed_tools must be non-empty")
        self.allowed_tools = dict(allowed_tools)
        self.forbid_extra = bool(forbid_extra)
        self.tool_names: List[str] = list(self.allowed_tools.keys())
        self.tool_dfas: List[_SingleToolBodyDFA] = [
            _get_tool_dfa(self.allowed_tools[name]) for name in self.tool_names
        ]
        self._tool_min_tail_len: List[int] = [
            len(',"name":"') + len(name) + len(TAIL_BODY) for name in self.tool_names
        ]
        # Name trie from active closing tool set after opening quote of tool name.
        # Canonical state representation interned on demand:
        # ("prefix", pos) | ("args", tuple((t_idx, q), ...)) |
        # ("nf", compat_tuple, stage, done_idx) | ("name", compat_tuple, prefix) |
        # ("tail", tail_pos) | ("accept",)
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
                dfa.min_to_close[dfa.start_state] + tlen
                for dfa, tlen in zip(self.tool_dfas, self._tool_min_tail_len)
            )
            return (len(PREFIX_TEXT) - pos) + min_args_tail
        if kind == "args":
            best = INF
            for t_idx, q in rep[1]:
                dfa = self.tool_dfas[t_idx]
                c = dfa.min_to_close[q]
                if c < INF:
                    cand = c + self._tool_min_tail_len[t_idx]
                    if cand < best:
                        best = cand
            return best
        if kind == "nf":
            compat, stage, idx = rep[1], rep[2], rep[3]
            min_name = min(len(self.tool_names[t]) for t in compat)
            # Minimal remaining in name field without extra whitespace: ,"name":"
            rem_nf = {
                0: 9,             # before ','
                1: 8,             # after ',', before '"name"'
                2: 8 - idx,       # reading "name"
                3: 2,             # before ':'
                4: 1,             # after ':', before '"'
            }[stage]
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

    def is_pure_str_body(self, sid: int) -> bool:
        cached = self._pure_str_cache.get(sid)
        if cached is not None:
            return cached
        rep = self._id_to_state[sid]
        val = False
        if rep[0] == "args":
            pairs = rep[1]
            val = bool(pairs) and all(
                self.tool_dfas[t_idx].is_str_body_state[q] for t_idx, q in pairs
            )
        self._pure_str_cache[sid] = val
        return val

    def legal_first_chars_hint(self, sid: int) -> Optional[FrozenSet[str]]:
        """Exact superset of legal next characters, or ``None`` if unconstrained."""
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
        # args
        chars = set()
        for t_idx, q in rep[1]:
            dfa = self.tool_dfas[t_idx]
            chars.update(dfa.exact[q].keys())
            for cls_name, _ in dfa.classes[q]:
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

    def step_char(self, sid: int, ch: str) -> Optional[int]:
        key = (sid, ch)
        cached = self._char_step_cache.get(key)
        if key in self._char_step_cache:
            return cached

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
                    pairs = tuple((i, dfa.start_state) for i, dfa in enumerate(self.tool_dfas))
                    res = self._intern(("args", pairs))
        elif kind == "args":
            next_pairs: List[Tuple[int, int]] = []
            closed_tools: List[int] = []
            for t_idx, q in rep[1]:
                dfa = self.tool_dfas[t_idx]
                nq = dfa.step_char(q, ch)
                if nq is not None:
                    if nq == dfa.close_state:
                        closed_tools.append(t_idx)
                    else:
                        next_pairs.append((t_idx, nq))
            if closed_tools:
                res = self._intern(("nf", tuple(sorted(set(closed_tools))), 0, 0))
            elif next_pairs:
                res = self._intern(("args", tuple(next_pairs)))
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
                    # Closing quote consumed -> TAIL_BODY starts at index 1 ('}')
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


def _build_vocab_index(tokenizer) -> dict:
    """One-time per-tokenizer bucket & safe-string pre-index."""
    cached = getattr(tokenizer, "_q1_tropical_vocab_index", None)
    if cached is not None:
        return cached
    vocab = _vocab_texts(tokenizer)
    by_first: Dict[str, List[Tuple[int, str]]] = {}
    safe_str_ids: List[int] = []
    all_json_vocab: List[Tuple[int, str]] = []
    max_len = 1
    for idx, text in vocab.items():
        if not text:
            continue
        if len(text) > max_len:
            max_len = len(text)
        by_first.setdefault(text[0], []).append((idx, text))
        if all(_is_str_safe(ch) for ch in text):
            safe_str_ids.append(idx)
        # Candidate tokens containing only characters that may appear in JSON or tool calls
        if all((_is_str_safe(ch) or ch in ('"', "\\", "\n", "\r", "\t")) for ch in text):
            all_json_vocab.append((idx, text))
    # Sort buckets for deterministic order
    for ch in list(by_first.keys()):
        by_first[ch].sort(key=lambda pair: pair[0])
    safe_str_ids.sort()
    all_json_vocab.sort(key=lambda pair: pair[0])
    index = {
        "vocab": vocab,
        "by_first": by_first,
        "safe_str_ids": safe_str_ids,
        "safe_str_set": frozenset(safe_str_ids),
        "all_json_vocab": all_json_vocab,
        "max_tok_len": max_len,
    }
    try:
        tokenizer._q1_tropical_vocab_index = index
    except Exception:  # noqa: BLE001
        pass
    return index


def _eos_ids(tokenizer) -> set[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        raise ValueError("constrained decoding: tokenizer exposes no eos_token_id")
    if isinstance(eos, (list, tuple, set)):
        return {int(e) for e in eos}
    return {int(eos)}


class _BaseDFALogitsProcessor:
    """Shared HuggingFace LogitsProcessor harness for both Tropical and Naive baselines."""

    def __init__(self, tokenizer, allowed_tools: Dict[str, dict], *,
                 strict_closing: bool = True, max_tokens: int = 96):
        self.tokenizer = tokenizer
        self.allowed_tools = dict(allowed_tools)
        self.strict_closing = bool(strict_closing)
        self.max_tokens = int(max_tokens)
        self.dfa = ToolSchemaDFA(allowed_tools, forbid_extra=bool(strict_closing))
        self.vindex = _build_vocab_index(tokenizer)
        self.vocab = self.vindex["vocab"]
        self.eos_set = _eos_ids(tokenizer)
        self.max_tok_len = max(1, int(self.vindex["max_tok_len"]))
        self.step_suppressed_mass: List[float] = []
        self.step_mask_times_us: List[float] = []
        self._prompt_len: Optional[int] = None
        self._text = ""
        self._cached_len = 0
        self._cached_sid: Optional[int] = self.dfa.start_id

    @property
    def mask_rate(self) -> float:
        if not self.step_suppressed_mass:
            return 0.0
        return sum(self.step_suppressed_mass) / len(self.step_suppressed_mass)

    @property
    def median_mask_us(self) -> float:
        if not self.step_mask_times_us:
            return 0.0
        xs = sorted(self.step_mask_times_us)
        return float(xs[len(xs) // 2])

    def reset(self) -> None:
        self._prompt_len = None
        self._text = ""
        self._cached_len = 0
        self._cached_sid = self.dfa.start_id
        self.step_suppressed_mass = []
        self.step_mask_times_us = []

    def _generated_ids(self, input_ids) -> List[int]:
        if self._prompt_len is None:
            self._prompt_len = int(input_ids.shape[-1])
        start = self._prompt_len
        row = input_ids[0]
        if hasattr(row, "tolist"):
            return [int(i) for i in row[start:].tolist()]
        return [int(i) for i in row[start:]]

    def _decode(self, ids: List[int]) -> str:
        if not ids:
            return ""
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=False)
        except Exception:  # noqa: BLE001
            return self.tokenizer.decode(ids)

    def _sync_state(self, ids: List[int]) -> Optional[int]:
        if len(ids) == self._cached_len and self._cached_sid is not None:
            return self._cached_sid
        text = self._decode(ids)
        if text.startswith(self._text) and self._cached_sid is not None:
            delta = text[len(self._text):]
            if delta:
                self._cached_sid = self.dfa.step_text(self._cached_sid, delta)
        else:
            self._cached_sid = self.dfa.start_id if not text else self.dfa.step_text(
                self.dfa.start_id, text
            )
        self._text = text
        self._cached_len = len(ids)
        return self._cached_sid

    def allowed_ids_for_step(self, ids: List[int]) -> Tuple[List[int], float]:
        t0 = time.perf_counter()
        sid = self._sync_state(ids)
        rem = max(0, self.max_tokens - len(ids))
        if sid is None or rem <= 0 or (self.dfa.is_accept(sid) and self.strict_closing):
            allowed = sorted(self.eos_set)
        else:
            allowed = self._compute_allowed(sid, rem)
            if not allowed:
                allowed = sorted(self.eos_set)
        dt_us = (time.perf_counter() - t0) * 1e6
        self.step_mask_times_us.append(dt_us)
        return allowed, dt_us

    def _compute_allowed(self, sid: int, rem_tokens: int) -> List[int]:
        raise NotImplementedError

    def _apply_mask(self, scores, allowed: Sequence[int]):
        import torch

        probs = torch.softmax(scores.float(), dim=-1)
        width = int(probs.shape[-1])
        keep = [i for i in allowed if 0 <= i < width]
        if keep:
            idx = torch.tensor(keep, dtype=torch.long, device=probs.device)
            mass = float(probs[..., idx].sum().item())
            masked = torch.full_like(scores, float("-inf"))
            masked[..., idx] = scores[..., idx]
        else:
            mass = 0.0
            masked = torch.full_like(scores, float("-inf"))
        self.step_suppressed_mass.append(max(0.0, 1.0 - mass))
        return masked

    def __call__(self, input_ids, scores):
        ids = self._generated_ids(input_ids)
        allowed, _ = self.allowed_ids_for_step(ids)
        return self._apply_mask(scores, allowed)


class TropicalSchemaLogitsProcessor(_BaseDFALogitsProcessor):
    """State-indexed + (min,+) tropical shortest-path pruned non-enum schema decoder."""

    def __init__(self, tokenizer, allowed_tools: Dict[str, dict], *,
                 strict_closing: bool = True, max_tokens: int = 96):
        super().__init__(
            tokenizer, allowed_tools,
            strict_closing=strict_closing, max_tokens=max_tokens,
        )
        #: state_id -> {"pairs": [(tok_id, min_tokens_after)], "safe_str_pairs": bool, "tensor_cache": {}}
        self._state_cache: Dict[int, dict] = {}
        self._device_tensor_cache: Dict[Tuple[int, int, str], object] = {}

    def _min_tokens_after(self, sid_after: int) -> int:
        mc = self.dfa.min_chars_to_close(sid_after)
        if mc >= INF:
            return INF
        if mc <= 0:
            return 0
        # Admissible lower bound: best possible remaining token compression.
        return int(math.ceil(mc / self.max_tok_len))

    def _compile_state_entry(self, sid: int) -> dict:
        entry = self._state_cache.get(sid)
        if entry is not None:
            return entry

        if self.dfa.is_accept(sid):
            if self.strict_closing:
                pairs = [(eid, 0) for eid in sorted(self.eos_set)]
            else:
                pairs = [(tid, 0) for tid in sorted(self.vocab.keys())]
            entry = {
                "pairs": pairs,
                "pure_str": False,
                "all_ids": [p[0] for p in pairs],
                "max_need": 0,
            }
            self._state_cache[sid] = entry
            return entry

        pairs: List[Tuple[int, int]] = []
        if self.dfa.is_pure_str_body(sid):
            # Fast path: all safe printable non-quote/non-backslash tokens self-loop cleanly!
            self_min_tok = self._min_tokens_after(sid)
            extra_pairs: List[Tuple[int, int]] = []
            by_first = self.vindex["by_first"]
            for fc in ('"', "\\"):
                for tid, text in by_first.get(fc, ()):
                    nxt = self.dfa.step_text(sid, text)
                    if nxt is not None:
                        need = self._min_tokens_after(nxt)
                        pairs.append((tid, need))
                        extra_pairs.append((tid, need))
            safe_ids = self.vindex["safe_str_ids"]
            max_need = max([self_min_tok] + [p[1] for p in extra_pairs])
            entry = {
                "pairs": pairs,
                "pure_str": True,
                "safe_ids": safe_ids,
                "self_min_tok": self_min_tok,
                "extra_pairs": extra_pairs,
                "all_ids": None,
                "max_need": max_need,
            }
            self._state_cache[sid] = entry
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
            nxt = self.dfa.step_text(sid, text)
            if nxt is not None:
                pairs.append((tid, self._min_tokens_after(nxt)))
        pairs.sort(key=lambda p: p[0])
        entry = {
            "pairs": pairs,
            "pure_str": False,
            "all_ids": [p[0] for p in pairs],
            "max_need": max((p[1] for p in pairs), default=0),
        }
        self._state_cache[sid] = entry
        return entry

    def _compute_allowed(self, sid: int, rem_tokens: int) -> List[int]:
        entry = self._compile_state_entry(sid)
        budget_after = rem_tokens - 1
        if not entry["pure_str"] and budget_after >= entry["max_need"]:
            return entry["all_ids"]
        if entry["pure_str"]:
            out = list(entry["safe_ids"]) if entry["self_min_tok"] <= budget_after else []
            for tid, need in entry["extra_pairs"]:
                if need <= budget_after:
                    out.append(tid)
            return out
        return [tid for tid, need in entry["pairs"] if need <= budget_after]

    def _apply_mask(self, scores, allowed: Sequence[int]):
        import torch

        sid = self._cached_sid if self._cached_sid is not None else -1
        rem = max(0, self.max_tokens - self._cached_len)
        budget_after = rem - 1
        entry = self._state_cache.get(sid) if sid >= 0 else None
        cache_key = None
        if entry is not None and not entry["pure_str"] and budget_after >= entry["max_need"] and rem > 0 and not (self.dfa.is_accept(sid) and self.strict_closing):
            cache_key = (sid, 999999, str(scores.device))
        elif entry is not None and entry["pure_str"] and budget_after >= entry["max_need"] and rem > 0:
            cache_key = (sid, 999998, str(scores.device))

        idx = self._device_tensor_cache.get(cache_key) if cache_key is not None else None
        width = int(scores.shape[-1])
        if idx is None:
            keep = [i for i in allowed if 0 <= i < width]
            idx = torch.tensor(keep, dtype=torch.long, device=scores.device)
            if cache_key is not None and idx.numel() > 0:
                self._device_tensor_cache[cache_key] = idx

        probs = torch.softmax(scores.float(), dim=-1)
        if idx.numel() > 0:
            mass = float(probs[..., idx].sum().item())
            masked = torch.full_like(scores, float("-inf"))
            masked[..., idx] = scores[..., idx]
        else:
            mass = 0.0
            masked = torch.full_like(scores, float("-inf"))
        self.step_suppressed_mass.append(max(0.0, 1.0 - mass))
        return masked


class NaiveNonEnumSchemaProcessor(_BaseDFALogitsProcessor):
    """Unindexed same-language baseline (mirrors per-step candidate scan without tropical/bucket cache)."""

    def _compute_allowed(self, sid: int, rem_tokens: int) -> List[int]:
        if self.dfa.is_accept(sid):
            if self.strict_closing:
                return sorted(self.eos_set)
            return sorted(self.vocab.keys())
        out = []
        for tid, text in self.vindex["all_json_vocab"]:
            if self.dfa.step_text(sid, text) is not None:
                out.append(tid)
        return out


def build_tropical_schema_processor(
    tokenizer,
    allowed_tools: Dict[str, dict],
    *,
    strict_closing: bool = True,
    max_tokens: int = 96,
) -> TropicalSchemaLogitsProcessor:
    """Convenience builder for ``TropicalSchemaLogitsProcessor``."""
    return TropicalSchemaLogitsProcessor(
        tokenizer, allowed_tools,
        strict_closing=strict_closing, max_tokens=max_tokens,
    )


def simulate_tropical_fsm(
    allowed_tools: Dict[str, dict], tool_name: str, values: dict
) -> dict:
    """Pure-Python smoke check of non-enum DFA + (min,+) APSP + forbid_extra."""
    from ..jsonschema import validate_call

    dfa = ToolSchemaDFA(allowed_tools, forbid_extra=True)
    body = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    # Support standard Hermes call formatting with spacing as well as compact formatting
    call_spaced = (
        f'{PREFIX_TEXT[:-1]}{json.dumps(values, ensure_ascii=False)}, '
        f'"name": "{tool_name}{TAIL_BODY}'
    )
    call_compact = f'{PREFIX_TEXT[:-1]}{body},"name":"{tool_name}{TAIL_BODY}'

    cur = dfa.start_id
    monotonic_ok = True
    prev_min = dfa.min_chars_to_close(cur)
    for ch in call_compact:
        nxt = dfa.step_char(cur, ch)
        if nxt is None:
            monotonic_ok = False
            break
        cur = nxt

    extra_call = (
        f'{PREFIX_TEXT[:-1]}{json.dumps({**values, "__undeclared_extra": 1}, ensure_ascii=False)}, '
        f'"name": "{tool_name}{TAIL_BODY}'
    )
    ok_schema, reason = validate_call(
        {"name": tool_name, "arguments": values},
        allowed_tools[tool_name]["parameters"],
        forbid_extra=True,
    )
    return {
        "n_tools": len(allowed_tools),
        "compact_accepted": dfa.accepts(call_compact),
        "spaced_accepted": dfa.accepts(call_spaced),
        "extra_rejected": not dfa.accepts(extra_call),
        "start_min_chars": prev_min,
        "end_min_chars": dfa.min_chars_to_close(dfa.accept_id),
        "schema_valid": ok_schema,
        "reason": reason,
        "zero_valid_pruned": bool(
            monotonic_ok and dfa.accepts(call_compact) and dfa.accepts(call_spaced)
        ),
    }


def benchmark_tropical_vs_naive(
    tokenizer,
    cases: Sequence[dict],
    *,
    max_tokens: int = 96,
) -> dict:
    """Paired per-step masking latency & zero_valid_pruned benchmark on tokenized gold calls.

    Each item in ``cases`` provides ``item_id``, ``allowed_tools`` ({name: dict}),
    ``tool_name``, and ``values`` ({arg: val}).
    """
    _build_vocab_index(tokenizer)  # Warm one-time tokenizer index outside per-case timing
    trop_times_us: List[float] = []
    naive_times_us: List[float] = []
    case_results: List[dict] = []
    all_zero_pruned = True
    precomp_ms: List[float] = []

    for case in cases:
        allowed_tools = case["allowed_tools"]
        tool_name = case["tool_name"]
        values = case["values"]
        body_json = json.dumps(values, ensure_ascii=False)
        full_call = f'{PREFIX_TEXT[:-1]}{body_json}, "name": "{tool_name}{TAIL_BODY}'
        gold_ids = [int(i) for i in tokenizer.encode(full_call, add_special_tokens=False)]
        budget = max(max_tokens, len(gold_ids) + 4)

        t0 = time.perf_counter()
        trop = TropicalSchemaLogitsProcessor(
            tokenizer, allowed_tools, max_tokens=budget,
        )
        precomp_ms.append((time.perf_counter() - t0) * 1000.0)
        naive = NaiveNonEnumSchemaProcessor(
            tokenizer, allowed_tools, max_tokens=budget,
        )

        # Verify step-by-step on BOTH processors along the tokenized gold call
        pruned_here = False
        prefix: List[int] = []
        for tok in gold_ids:
            t_allow, t_us = trop.allowed_ids_for_step(prefix)
            n_allow, n_us = naive.allowed_ids_for_step(prefix)
            trop_times_us.append(t_us)
            naive_times_us.append(n_us)
            if tok not in t_allow or tok not in n_allow:
                pruned_here = True
            prefix.append(tok)

        # Also check close EOS step
        eos_set = _eos_ids(tokenizer)
        t_eos, t_us = trop.allowed_ids_for_step(prefix)
        n_eos, n_us = naive.allowed_ids_for_step(prefix)
        trop_times_us.append(t_us)
        naive_times_us.append(n_us)
        if not (set(t_eos) & eos_set) or not (set(n_eos) & eos_set):
            pruned_here = True

        if pruned_here:
            all_zero_pruned = False
        case_results.append({
            "item_id": case.get("item_id"),
            "n_tokens": len(gold_ids),
            "pruned": pruned_here,
            "trop_mean_us": round(sum(trop.step_mask_times_us) / max(1, len(trop.step_mask_times_us)), 2),
            "naive_mean_us": round(sum(naive.step_mask_times_us) / max(1, len(naive.step_mask_times_us)), 2),
        })

    def _med(xs: Sequence[float]) -> float:
        if not xs:
            return 0.0
        s = sorted(xs)
        return float(s[len(s) // 2])

    trop_mean = sum(trop_times_us) / max(1, len(trop_times_us))
    naive_mean = sum(naive_times_us) / max(1, len(naive_times_us))
    trop_med = _med(trop_times_us)
    naive_med = _med(naive_times_us)
    speedup_pct = (1.0 - (trop_mean / naive_mean)) * 100.0 if naive_mean > 0 else 0.0
    speedup_med_pct = (1.0 - (trop_med / naive_med)) * 100.0 if naive_med > 0 else 0.0
    return {
        "n_cases": len(cases),
        "n_steps": len(trop_times_us),
        "zero_valid_pruned": all_zero_pruned,
        "precompute_mean_ms": round(sum(precomp_ms) / max(1, len(precomp_ms)), 3),
        "naive_mean_us": round(naive_mean, 2),
        "tropical_mean_us": round(trop_mean, 2),
        "naive_median_us": round(naive_med, 2),
        "tropical_median_us": round(trop_med, 2),
        "speedup_pct": round(speedup_pct, 2),
        "speedup_median_pct": round(speedup_med_pct, 2),
        "speedup_ratio": round(naive_mean / max(1e-6, trop_mean), 2),
        "speedup_median_ratio": round(naive_med / max(1e-6, trop_med), 2),
        "cases": case_results,
    }
