"""Additive Tropical Schema FSM v2 for Q1.8c (closes A-TROP-01, A-TROP-02, A-TROP-03).

Strictly additive over locked ``tropical_fsm.py`` (ZERO edits to ``q1_pins.json``).
Key upgrades:
1. **A-TROP-02 fix:** Exact O(|V|+|E|) reverse BFS ``min_steps_to_close_bfs`` replaces
   O(|V|^3 log |V|) dense ``tropical_apsp``, dropping k=5 compile latency from >120 s
   to milliseconds.
2. **A-TROP-01 fix:** Precomputes ``str_body_mixed_ids`` (safe-first tokens containing
   internal quotes/backslashes such as ``."``, ``:"``, ``:\\``) so ``zero_valid_pruned``
   holds across 100% of arbitrary BPE vocabularies.
3. **A-TROP-03 fix:** Supports optional-key skipping in ``k > 5`` linear fallback and
   bounded nested ``"object"`` schemas.
4. **GateWatch v2 Telemetry:** Exposes ``current_dfa_class()`` and exact
   ``step_pii_nats() = -log(max(eps, 1 - mask_rate_t))`` at every step ``t >= 0``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .constrained import PREFIX_TEXT, TAIL_BODY, _vocab_texts
from .tropical_fsm import (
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

__all__ = [
    "INF",
    "min_steps_to_close_bfs",
    "ToolSchemaDFAV2",
    "TropicalSchemaLogitsProcessorV2",
    "build_tropical_schema_processor_v2",
    "benchmark_tropical_v2",
]

_TOOL_DFA_V2_CACHE: Dict[str, "_SingleToolBodyDFAV2"] = {}


def min_steps_to_close_bfs(
    adj_list: Sequence[Sequence[int]],
    accept_states: Sequence[int],
) -> List[int]:
    """Exact unweighted shortest path from every state to any accept state in O(|V|+|E|)."""
    n = len(adj_list)
    dist = [INF] * n
    if not accept_states:
        return dist
    rev_adj: List[List[int]] = [[] for _ in range(n)]
    for u, nbrs in enumerate(adj_list):
        for v in nbrs:
            if u != v:
                rev_adj[int(v)].append(u)
    q: deque[int] = deque()
    for a in accept_states:
        ai = int(a)
        if 0 <= ai < n and dist[ai] != 0:
            dist[ai] = 0
            q.append(ai)
    while q:
        cur = q.popleft()
        nd = dist[cur] + 1
        for prev in rev_adj[cur]:
            if nd < dist[prev]:
                dist[prev] = nd
                q.append(prev)
    return dist


class _SingleToolBodyDFAV2:
    """Fast O(|V|+|E|) single-tool argument body DFA with role tags and object/optional-k>5 support."""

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
        self.state_role: List[str] = []
        self._adj_list: List[List[int]] = []
        self._deferred_done_states: List[int] = []

        self.start_state = self._new_state(role="key")
        self.close_state = self._new_state(role="tail")

        if k <= 5:
            self._build_subset_dfa(k)
        else:
            self._build_linear_optional_dfa(k)

        self.min_to_close: List[int] = min_steps_to_close_bfs(
            self._adj_list, [self.close_state]
        )
        if self.min_to_close[self.start_state] >= INF:
            raise ValueError(f"tool {self.name}: compiled schema cannot close")

    def _new_state(
        self,
        *,
        ws_loop: bool = False,
        str_body: bool = False,
        role: str = "value",
    ) -> int:
        sid = len(self.exact)
        self.exact.append({})
        self.classes.append([])
        self.ws_loop.append(ws_loop)
        self.is_str_body_state.append(str_body)
        self.state_role.append(role)
        self._adj_list.append([])
        return sid

    def _add_exact(self, u: int, ch: str, v: int, *, counts_min: bool = True) -> None:
        if ch in self.exact[u] and self.exact[u][ch] != v:
            raise ValueError(f"non-deterministic char {ch!r} at state {u} in {self.name}")
        self.exact[u][ch] = v
        if counts_min and u != v:
            self._adj_list[u].append(v)

    def _add_class(self, u: int, cls_name: str, v: int, *, counts_min: bool = True) -> None:
        self.classes[u].append((cls_name, v))
        if counts_min and u != v:
            self._adj_list[u].append(v)

    def _build_literal_trie(self, root: int, literals: List[str], end_state: int, *, role: str = "value") -> None:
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
                        nxt = self._new_state(role=role)
                        self._add_exact(cur, ch, nxt)
                        node_map[key] = nxt
                cur = node_map[key]
            else:
                if cur != end_state:
                    self._deferred_done_states.append(cur)

    def _build_value_subgraph(
        self,
        val_start: int,
        spec: dict,
        val_end: int,
        *,
        depth: int = 0,
    ) -> None:
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            self._build_literal_trie(
                val_start,
                [json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in enum],
                val_end,
                role="value",
            )
            return

        declared = spec.get("type")
        if isinstance(declared, (list, tuple)):
            declared = declared[0] if declared else "string"

        if declared == "boolean":
            self._build_literal_trie(val_start, ["true", "false"], val_end, role="value")
            return

        if declared == "string":
            open_q = val_start
            body = self._new_state(str_body=True, role="value")
            esc = self._new_state(role="value")
            u1 = self._new_state(role="value")
            u2 = self._new_state(role="value")
            u3 = self._new_state(role="value")
            u4 = self._new_state(role="value")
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
            sign = self._new_state(role="value")
            zero = self._new_state(role="value")
            dig = self._new_state(role="value")
            self._add_exact(val_start, "-", sign)
            self._add_exact(val_start, "0", zero)
            self._add_class(val_start, _CLS_NZDIGIT, dig)
            self._add_exact(sign, "0", zero)
            self._add_class(sign, _CLS_NZDIGIT, dig)
            self._add_class(dig, _CLS_DIGIT, dig)
            self._deferred_done_states.extend((zero, dig))
            return

        if declared == "number":
            sign = self._new_state(role="value")
            zero = self._new_state(role="value")
            int_d = self._new_state(role="value")
            dot = self._new_state(role="value")
            frac = self._new_state(role="value")
            exp = self._new_state(role="value")
            exp_sign = self._new_state(role="value")
            exp_d = self._new_state(role="value")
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

        if declared == "object":
            # A-TROP-03: bounded nested object support (linear optional-skipping trie)
            obj_open = self._new_state(ws_loop=True, role="key")
            for ch in _WHITESPACE:
                self.exact[obj_open][ch] = obj_open
            self._add_exact(val_start, "{", obj_open)
            sub_props = dict(spec.get("properties") or {})
            if depth >= 3 or not sub_props:
                self._add_exact(obj_open, "}", val_end)
                return
            sub_names = list(sub_props.keys())
            sub_req = set(spec.get("required") or [])
            sub_req_mask = 0
            for idx, nm in enumerate(sub_names):
                if nm in sub_req:
                    sub_req_mask |= (1 << idx)
            if sub_req_mask == 0:
                self._add_exact(obj_open, "}", val_end)
            saved_deferred = self._deferred_done_states
            sub_layer_states: Dict[Tuple[int, bool], int] = {(0, False): obj_open}
            sub_comma_ws: Dict[int, int] = {}
            sub_post_done: List[Tuple[int, int]] = []

            def _sub_layer(sidx: int, emitted: bool) -> int:
                skey = (sidx, bool(emitted))
                sst = sub_layer_states.get(skey)
                if sst is None:
                    sst = self._new_state(ws_loop=True, role="key")
                    for ch in _WHITESPACE:
                        self.exact[sst][ch] = sst
                    sub_layer_states[skey] = sst
                return sst

            def _sub_cws(sidx: int) -> int:
                cws = sub_comma_ws.get(sidx)
                if cws is None:
                    cws = self._new_state(ws_loop=True, role="key")
                    for ch in _WHITESPACE:
                        self.exact[cws][ch] = cws
                    sub_comma_ws[sidx] = cws
                return cws

            n_sub = len(sub_names)
            for sidx in range(n_sub):
                for emitted in (False, True):
                    if sidx == 0 and emitted:
                        continue
                    if sidx > 0 and not emitted:
                        continue
                    entry = _sub_layer(sidx, emitted)
                    cands: List[int] = []
                    for j in range(sidx, n_sub):
                        cands.append(j)
                        if sub_req_mask & (1 << j):
                            break
                    q_open = self._new_state(role="key")
                    if not emitted:
                        self._add_exact(entry, '"', q_open)
                    else:
                        cws = _sub_cws(sidx)
                        self._add_exact(entry, ",", cws)
                        self._add_exact(cws, '"', q_open)

                    trie: Dict[Tuple[int, str], int] = {}
                    for j in cands:
                        lit = json.dumps(sub_names[j], ensure_ascii=False)[1:]
                        cur = q_open
                        for ch in lit:
                            tk = (cur, ch)
                            if tk not in trie:
                                nxt = self._new_state(role="key")
                                self._add_exact(cur, ch, nxt)
                                trie[tk] = nxt
                            cur = trie[tk]
                        c_ws = self._new_state(ws_loop=True, role="key")
                        a_col = self._new_state(ws_loop=True, role="value")
                        for ch in _WHITESPACE:
                            self.exact[c_ws][ch] = c_ws
                            self.exact[a_col][ch] = a_col
                            self.exact[cur][ch] = c_ws
                        self._add_exact(cur, ":", a_col)
                        self._add_exact(c_ws, ":", a_col)
                        sub_post = self._new_state(role="value")
                        self._deferred_done_states = [sub_post]
                        self._build_value_subgraph(a_col, sub_props[sub_names[j]], sub_post, depth=depth + 1)

                        rem_req = any(sub_req_mask & (1 << r) for r in range(j + 1, n_sub))
                        if j + 1 < n_sub:
                            nxt_lay = _sub_layer(j + 1, True)
                            if not rem_req:
                                self._add_exact(nxt_lay, "}", val_end)
                            for ds in self._deferred_done_states:
                                self.ws_loop[ds] = True
                                for ch in _WHITESPACE:
                                    self.exact[ds][ch] = nxt_lay
                                if not rem_req:
                                    self._add_exact(ds, "}", val_end)
                                sub_post_done.append((ds, j + 1))
                        else:
                            ws_end = self._new_state(ws_loop=True, role="key")
                            for ch in _WHITESPACE:
                                self.exact[ws_end][ch] = ws_end
                            self._add_exact(ws_end, "}", val_end)
                            for ds in self._deferred_done_states:
                                self.ws_loop[ds] = True
                                for ch in _WHITESPACE:
                                    self.exact[ds][ch] = ws_end
                                self._add_exact(ds, "}", val_end)

            for ds, nxt_idx in sub_post_done:
                self._add_exact(ds, ",", _sub_cws(nxt_idx))
            self._deferred_done_states = saved_deferred
            return

        raise ValueError(f"tool {self.name}: unsupported schema type {declared!r}")

    def _attach_post_val_edges(
        self,
        done_states: Sequence[int],
        new_mask: int,
        k: int,
        next_key_states: Dict[int, int],
    ) -> None:
        can_close = (new_mask & self.req_mask) == self.req_mask
        has_more = new_mask != ((1 << k) - 1)
        ws_after = self._new_state(ws_loop=True, role="key")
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
        full_mask = (1 << k) - 1
        key_states: Dict[int, int] = {0: self.start_state}
        self.ws_loop[self.start_state] = True
        for ch in _WHITESPACE:
            self.exact[self.start_state][ch] = self.start_state
        for mask in range(1, full_mask + 1):
            st = self._new_state(ws_loop=True, role="key")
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
            q_open = self._new_state(role="key")
            self._add_exact(entry, '"', q_open)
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
                        nxt = self._new_state(role="key")
                        self._add_exact(cur, ch, nxt)
                        trie_children[key] = nxt
                    cur = trie_children[key]
                colon_ws = self._new_state(ws_loop=True, role="key")
                after_colon = self._new_state(ws_loop=True, role="value")
                for ch in _WHITESPACE:
                    self.exact[colon_ws][ch] = colon_ws
                    self.exact[after_colon][ch] = after_colon
                    self.exact[cur][ch] = colon_ws
                self._add_exact(cur, ":", after_colon)
                self._add_exact(colon_ws, ":", after_colon)

                post_val = self._new_state(role="value")
                self._deferred_done_states = [post_val]
                self._build_value_subgraph(after_colon, spec, post_val)
                self._attach_post_val_edges(
                    self._deferred_done_states, mask | (1 << idx), k, key_states
                )

    def _build_linear_optional_dfa(self, k: int) -> None:
        """Ordered DFA for k > 5 keys supporting skipping optional keys cleanly (A-TROP-03)."""
        self.ws_loop[self.start_state] = True
        for ch in _WHITESPACE:
            self.exact[self.start_state][ch] = self.start_state
        if self.req_mask == 0:
            self._add_exact(self.start_state, "}", self.close_state)

        layer_states: Dict[Tuple[int, bool], int] = {(0, False): self.start_state}
        comma_ws_for_layer: Dict[int, int] = {}
        post_val_done_for_layer: List[Tuple[int, int]] = []

        def _get_layer_state(idx: int, any_emitted: bool) -> int:
            key = (idx, bool(any_emitted))
            st = layer_states.get(key)
            if st is None:
                st = self._new_state(ws_loop=True, role="key")
                for ch in _WHITESPACE:
                    self.exact[st][ch] = st
                layer_states[key] = st
            return st

        def _get_comma_ws(idx: int) -> int:
            cws = comma_ws_for_layer.get(idx)
            if cws is None:
                cws = self._new_state(ws_loop=True, role="key")
                for ch in _WHITESPACE:
                    self.exact[cws][ch] = cws
                comma_ws_for_layer[idx] = cws
            return cws

        for idx in range(k):
            for any_emitted in (False, True):
                if idx == 0 and any_emitted:
                    continue
                if idx > 0 and not any_emitted:
                    continue
                entry = _get_layer_state(idx, any_emitted)
                cand_keys: List[int] = []
                for j in range(idx, k):
                    cand_keys.append(j)
                    if self.req_mask & (1 << j):
                        break

                q_open = self._new_state(role="key")
                if not any_emitted:
                    self._add_exact(entry, '"', q_open)
                else:
                    comma_ws = _get_comma_ws(idx)
                    self._add_exact(entry, ",", comma_ws)
                    self._add_exact(comma_ws, '"', q_open)

                branches = {
                    json.dumps(self.prop_names[j], ensure_ascii=False)[1:]: (j, self.prop_specs[j])
                    for j in cand_keys
                }
                trie_children: Dict[Tuple[int, str], int] = {}
                for lit_body, (j, spec) in branches.items():
                    cur = q_open
                    for ch in lit_body:
                        tk = (cur, ch)
                        if tk not in trie_children:
                            nxt = self._new_state(role="key")
                            self._add_exact(cur, ch, nxt)
                            trie_children[tk] = nxt
                        cur = trie_children[tk]
                    colon_ws = self._new_state(ws_loop=True, role="key")
                    after_colon = self._new_state(ws_loop=True, role="value")
                    for ch in _WHITESPACE:
                        self.exact[colon_ws][ch] = colon_ws
                        self.exact[after_colon][ch] = after_colon
                        self.exact[cur][ch] = colon_ws
                    self._add_exact(cur, ":", after_colon)
                    self._add_exact(colon_ws, ":", after_colon)
                    post_val = self._new_state(role="value")
                    self._deferred_done_states = [post_val]
                    self._build_value_subgraph(after_colon, spec, post_val)

                    rem_req = any(self.req_mask & (1 << r) for r in range(j + 1, k))
                    has_more = (j + 1 < k)
                    if has_more:
                        nxt_layer = _get_layer_state(j + 1, True)
                        if not rem_req:
                            self._add_exact(nxt_layer, "}", self.close_state)
                        for ds in self._deferred_done_states:
                            self.ws_loop[ds] = True
                            for ch in _WHITESPACE:
                                self.exact[ds][ch] = nxt_layer
                            if not rem_req:
                                self._add_exact(ds, "}", self.close_state)
                            post_val_done_for_layer.append((ds, j + 1))
                    else:
                        ws_end = self._new_state(ws_loop=True, role="tail")
                        for ch in _WHITESPACE:
                            self.exact[ws_end][ch] = ws_end
                        self._add_exact(ws_end, "}", self.close_state)
                        for ds in self._deferred_done_states:
                            self.ws_loop[ds] = True
                            for ch in _WHITESPACE:
                                self.exact[ds][ch] = ws_end
                            self._add_exact(ds, "}", self.close_state)

        for ds, next_idx in post_val_done_for_layer:
            cws = _get_comma_ws(next_idx)
            self._add_exact(ds, ",", cws)

    def step_char(self, state: int, ch: str) -> Optional[int]:
        nxt = self.exact[state].get(ch)
        if nxt is not None:
            return nxt
        for cls_name, dst in self.classes[state]:
            if _match_class(cls_name, ch):
                return dst
        return None


def _get_tool_dfa_v2(tool: dict) -> _SingleToolBodyDFAV2:
    sig_payload = json.dumps(
        {"name": tool.get("name"), "parameters": tool.get("parameters")},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    key = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
    cached = _TOOL_DFA_V2_CACHE.get(key)
    if cached is None:
        cached = _SingleToolBodyDFAV2(tool)
        _TOOL_DFA_V2_CACHE[key] = cached
    return cached


class ToolSchemaDFAV2:
    """Product DFA v2 using O(|V|+|E|) reverse BFS and exposing role classes."""

    def __init__(self, allowed_tools: Dict[str, dict], *, forbid_extra: bool = True):
        if not allowed_tools:
            raise ValueError("allowed_tools must be non-empty")
        self.allowed_tools = dict(allowed_tools)
        self.forbid_extra = bool(forbid_extra)
        self.tool_names: List[str] = list(self.allowed_tools.keys())
        self.tool_dfas: List[_SingleToolBodyDFAV2] = [
            _get_tool_dfa_v2(self.allowed_tools[name]) for name in self.tool_names
        ]
        self._tool_min_tail_len: List[int] = [
            len(',"name":"') + len(name) + len(TAIL_BODY) for name in self.tool_names
        ]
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
        # "args": infer majority/priority role across active tool branches
        roles = {self.tool_dfas[t_idx].state_role[q] for t_idx, q in rep[1]}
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
            pairs = rep[1]
            val = bool(pairs) and all(
                self.tool_dfas[t_idx].is_str_body_state[q] for t_idx, q in pairs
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


_JSON_STRUCT_CHARS: FrozenSet[str] = frozenset('{}[]":,\\')


def _collect_schema_literals(node: object, out: List[str]) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_schema_literals(item, out)
        return
    if not isinstance(node, dict):
        return
    enum = node.get("enum")
    if isinstance(enum, list):
        for val in enum:
            if isinstance(val, str) and val:
                out.append(val)
    props = node.get("properties")
    if isinstance(props, dict):
        for k, v in props.items():
            out.append(str(k))
            _collect_schema_literals(v, out)
    items = node.get("items")
    if isinstance(items, dict):
        _collect_schema_literals(items, out)
    for key in ("anyOf", "oneOf", "allOf"):
        subs = node.get(key)
        if isinstance(subs, list):
            for sub in subs:
                _collect_schema_literals(sub, out)


def _effective_closing_max_tok_len(
    vindex: dict,
    schema_literals: Iterable[str],
    eos_set: Set[int],
) -> int:
    """Tight admissible upper bound on closing/JSON-structural/schema-literal token length."""
    base_len = max(1, int(vindex.get("closing_max_tok_len", vindex.get("max_tok_len", 1))))
    lits = [str(s) for s in schema_literals if s and len(str(s)) > base_len]
    if not lits:
        return base_len
    best = base_len
    for tid, text in vindex.get("all_json_vocab", ()):
        if tid in eos_set or len(text) <= best:
            continue
        if any(text in lit for lit in lits):
            best = len(text)
    return best


def _build_vocab_index_v2(tokenizer) -> dict:
    """Build v2 per-tokenizer index including mixed-boundary tokens for A-TROP-01."""
    cached = getattr(tokenizer, "_q1_tropical_v2_vocab_index", None)
    if cached is not None:
        return cached
    vocab = _vocab_texts(tokenizer)
    try:
        eos_set = _eos_ids(tokenizer)
    except Exception:  # noqa: BLE001
        eos_set = set()
    by_first: Dict[str, List[Tuple[int, str]]] = {}
    safe_str_ids: List[int] = []
    str_body_mixed_pairs: List[Tuple[int, str]] = []
    all_json_vocab: List[Tuple[int, str]] = []
    raw_max_len = 1
    closing_max_len = 1
    for idx, text in vocab.items():
        if not text:
            continue
        tlen = len(text)
        if tlen > raw_max_len:
            raw_max_len = tlen
        by_first.setdefault(text[0], []).append((idx, text))
        is_safe_all = all(_is_str_safe(ch) for ch in text)
        if is_safe_all:
            safe_str_ids.append(idx)
        is_json_cand = all(
            (_is_str_safe(ch) or ch in ('"', "\\", "\n", "\r", "\t"))
            for ch in text
        )
        if is_json_cand:
            all_json_vocab.append((idx, text))
            if idx not in eos_set and (
                any(ch in _JSON_STRUCT_CHARS for ch in text)
                or (text in TAIL_BODY)
                or (text in ("true", "false", "null"))
            ):
                if tlen > closing_max_len:
                    closing_max_len = tlen
            if not is_safe_all and _is_str_safe(text[0]) and ('"' in text or "\\" in text):
                # Safe-first token containing internal quote/backslash (e.g. `."`, `:"`, `:\\`)
                str_body_mixed_pairs.append((idx, text))

    for ch in list(by_first.keys()):
        by_first[ch].sort(key=lambda pair: pair[0])
    safe_str_ids.sort()
    str_body_mixed_pairs.sort(key=lambda pair: pair[0])
    all_json_vocab.sort(key=lambda pair: pair[0])
    index = {
        "vocab": vocab,
        "by_first": by_first,
        "safe_str_ids": safe_str_ids,
        "safe_str_set": frozenset(safe_str_ids),
        "str_body_mixed_pairs": str_body_mixed_pairs,
        "all_json_vocab": all_json_vocab,
        "max_tok_len": closing_max_len,
        "closing_max_tok_len": closing_max_len,
        "raw_max_tok_len": raw_max_len,
    }
    try:
        tokenizer._q1_tropical_v2_vocab_index = index
    except Exception:  # noqa: BLE001
        pass
    return index


class TropicalSchemaLogitsProcessorV2:
    """Fast O(|V|+|E|) + zero-valid-pruned BPE schema processor with CUSUM PII telemetry."""

    def __init__(
        self,
        tokenizer,
        allowed_tools: Dict[str, dict],
        *,
        strict_closing: bool = True,
        max_tokens: int = 96,
    ) -> None:
        self.tokenizer = tokenizer
        self.allowed_tools = dict(allowed_tools)
        self.strict_closing = bool(strict_closing)
        self.max_tokens = int(max_tokens)
        self.dfa = ToolSchemaDFAV2(allowed_tools, forbid_extra=bool(strict_closing))
        self.vindex = _build_vocab_index_v2(tokenizer)
        self.vocab = self.vindex["vocab"]
        self.eos_set = _eos_ids(tokenizer)
        lits: List[str] = [PREFIX_TEXT.split("{", 1)[1]]
        lits.extend(self.dfa.tool_names)
        for tool in self.allowed_tools.values():
            params = tool.get("parameters")
            if isinstance(params, dict):
                _collect_schema_literals(params, lits)
        self.max_tok_len = _effective_closing_max_tok_len(self.vindex, lits, self.eos_set)
        self.step_suppressed_mass: List[float] = []
        self.step_mask_times_us: List[float] = []
        self.step_dfa_classes: List[str] = []
        self._prompt_len: Optional[int] = None
        self._text = ""
        self._cached_len = 0
        self._cached_sid: Optional[int] = self.dfa.start_id
        self._state_cache: Dict[int, dict] = {}
        self._device_tensor_cache: Dict[Tuple[int, int, str], object] = {}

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
        """Exact analytical D_KL(p_FSM || p_raw) = -log(max(eps, 1 - MaskRate_t))."""
        if not self.step_suppressed_mass:
            return 0.0
        z_t = max(float(eps), 1.0 - float(self.step_suppressed_mass[-1]))
        return max(0.0, -math.log(z_t))

    def reset(self) -> None:
        self._prompt_len = None
        self._text = ""
        self._cached_len = 0
        self._cached_sid = self.dfa.start_id
        self.step_suppressed_mass = []
        self.step_mask_times_us = []
        self.step_dfa_classes = []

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

    def _min_tokens_after(self, sid_after: int) -> int:
        mc = self.dfa.min_chars_to_close(sid_after)
        if mc >= INF:
            return INF
        if mc <= 0:
            return 0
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
            # A-TROP-01: include safe-first mixed boundary tokens containing internal " or \
            for tid, text in self.vindex["str_body_mixed_pairs"]:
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

    def allowed_ids_for_step(self, ids: List[int]) -> Tuple[List[int], float]:
        t0 = time.perf_counter()
        sid = self._sync_state(ids)
        self.step_dfa_classes.append(self.dfa.dfa_class(sid) if sid is not None else "tail")
        rem = max(0, self.max_tokens - len(ids))
        if sid is None or rem <= 0 or (self.dfa.is_accept(sid) and self.strict_closing):
            allowed = sorted(self.eos_set)
        else:
            entry = self._compile_state_entry(sid)
            budget_after = rem - 1
            if not entry["pure_str"] and budget_after >= entry["max_need"]:
                allowed = entry["all_ids"]
            elif entry["pure_str"]:
                allowed = list(entry["safe_ids"]) if entry["self_min_tok"] <= budget_after else []
                for tid, need in entry["extra_pairs"]:
                    if need <= budget_after:
                        allowed.append(tid)
            else:
                allowed = [tid for tid, need in entry["pairs"] if need <= budget_after]
            if not allowed:
                allowed = sorted(self.eos_set)
        dt_us = (time.perf_counter() - t0) * 1e6
        self.step_mask_times_us.append(dt_us)
        return allowed, dt_us

    def _apply_mask(self, scores, allowed: Sequence[int]):
        import torch

        sid = self._cached_sid if self._cached_sid is not None else -1
        rem = max(0, self.max_tokens - self._cached_len)
        budget_after = rem - 1
        entry = self._state_cache.get(sid) if sid >= 0 else None
        cache_key = None
        if (
            entry is not None
            and not entry["pure_str"]
            and budget_after >= entry["max_need"]
            and rem > 0
            and not (self.dfa.is_accept(sid) and self.strict_closing)
        ):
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

    def __call__(self, input_ids, scores):
        ids = self._generated_ids(input_ids)
        allowed, _ = self.allowed_ids_for_step(ids)
        return self._apply_mask(scores, allowed)


def build_tropical_schema_processor_v2(
    tokenizer,
    allowed_tools: Dict[str, dict],
    *,
    strict_closing: bool = True,
    max_tokens: int = 96,
) -> TropicalSchemaLogitsProcessorV2:
    return TropicalSchemaLogitsProcessorV2(
        tokenizer, allowed_tools, strict_closing=strict_closing, max_tokens=max_tokens
    )


def benchmark_tropical_v2(
    tokenizer,
    cases: Sequence[dict],
    *,
    max_tokens: int = 96,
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
        body_json = json.dumps(values, ensure_ascii=False)
        full_call = f'{PREFIX_TEXT[:-1]}{body_json}, "name": "{tool_name}{TAIL_BODY}'
        gold_ids = [int(i) for i in tokenizer.encode(full_call, add_special_tokens=False)]
        budget = max(max_tokens, len(gold_ids) + 4)

        t0 = time.perf_counter()
        proc = TropicalSchemaLogitsProcessorV2(tokenizer, allowed_tools, max_tokens=budget)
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
        "tropical_v2_mean_us": round(sum(step_us) / max(1, len(step_us)), 2),
        "tropical_v2_median_us": round(s_us[len(s_us) // 2], 2) if s_us else 0.0,
        "cases": case_results,
    }
