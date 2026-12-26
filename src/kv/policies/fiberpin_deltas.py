"""FiberPin-DeltaS: <tools>-Gated IDF Middle-Pinning + NeedAttn-Weighted DeltaS_v2 (M2).

Zero-parameter, blind-to-gold hybrid KV retention policy combining:
1. Strict leading-system ``<tools>...</tools>`` gating via
   ``locate_populated_tools_char_span`` (zero triggers on prose or mid-text
   diagnostic ``<tools>`` mentions).
2. Within-catalog document frequency ``df_T(w)`` and ``IDF_T(w) = log((m + 1) / (df_T(w) + 1))``
   filtering JSON boilerplate (``df_T(w) / m > 0.35``) while pinning discriminative
   high-IDF sibling fiber tokens across all ``m`` catalog tools.
3. Compact structural frame pins strictly capped at ``<= 16`` tokens.
4. GDN recurrent-state survival attenuation:
   ``NeedAttn(p) = 1 - eta_rec * exp(-lambda_rec * (N - 1 - p))``
   (``eta_rec=0.85, lambda_rec=0.004``) modulating ``DeltaS_v2`` middle scores.

Supports both package import (``from src.kv.policies.fiberpin_deltas import ...``)
and standalone pure-CPU ``--selftest`` execution without importing ``torch``.

Usage:
  .venv-p5\\Scripts\\python.exe -B -X utf8 src\\kv\\policies\\fiberpin_deltas.py --selftest
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_pkg_stub(pkg_name: str, pkg_dir: Path) -> None:
    if pkg_name in sys.modules:
        return
    mod = types.ModuleType(pkg_name)
    mod.__path__ = [str(pkg_dir)]
    mod.__package__ = pkg_name
    sys.modules[pkg_name] = mod


def _load_clean_sibling(full_name: str, file_path: Path) -> types.ModuleType:
    if full_name in sys.modules:
        return sys.modules[full_name]
    parts = full_name.split(".")
    for idx in range(1, len(parts)):
        parent_name = ".".join(parts[:idx])
        parent_dir = _REPO_ROOT.joinpath(*parts[:idx])
        _ensure_pkg_stub(parent_name, parent_dir)
    spec = importlib.util.spec_from_file_location(full_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {full_name} at {file_path}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = ".".join(parts[:-1])
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


if __package__ not in (None, ""):
    from ..prompts import (
        FORMAT_TAIL_TEXT,
        HERMES_SYSTEM,
        INSTR_HERMES,
        build_prompt_typed,
        hermes_tools_block,
    )
    from .deltas_cd47 import (
        _char_pos_to_token_idx,
        _char_spans_to_token_offsets,
        _locate_user_query_char_span,
        compute_deltas_boundary_scores,
    )
    from .deltas_cd47_v2 import (
        compute_deltas_boundary_scores_v2,
        locate_populated_tools_char_span,
    )
    from .sink import DEFAULT_K_SINK, KeepPlan, eviction_required, select_keep_indices
else:
    _prompts_mod = _load_clean_sibling("src.kv.prompts", _REPO_ROOT / "src" / "kv" / "prompts.py")
    _sink_mod = _load_clean_sibling("src.kv.policies.sink", _REPO_ROOT / "src" / "kv" / "policies" / "sink.py")
    _d1_mod = _load_clean_sibling("src.kv.policies.deltas_cd47", _REPO_ROOT / "src" / "kv" / "policies" / "deltas_cd47.py")
    _d2_mod = _load_clean_sibling("src.kv.policies.deltas_cd47_v2", _REPO_ROOT / "src" / "kv" / "policies" / "deltas_cd47_v2.py")

    FORMAT_TAIL_TEXT = _prompts_mod.FORMAT_TAIL_TEXT
    HERMES_SYSTEM = _prompts_mod.HERMES_SYSTEM
    INSTR_HERMES = _prompts_mod.INSTR_HERMES
    build_prompt_typed = _prompts_mod.build_prompt_typed
    hermes_tools_block = _prompts_mod.hermes_tools_block

    _char_pos_to_token_idx = _d1_mod._char_pos_to_token_idx
    _char_spans_to_token_offsets = _d1_mod._char_spans_to_token_offsets
    _locate_user_query_char_span = _d1_mod._locate_user_query_char_span
    compute_deltas_boundary_scores = _d1_mod.compute_deltas_boundary_scores

    compute_deltas_boundary_scores_v2 = _d2_mod.compute_deltas_boundary_scores_v2
    locate_populated_tools_char_span = _d2_mod.locate_populated_tools_char_span

    DEFAULT_K_SINK = _sink_mod.DEFAULT_K_SINK
    KeepPlan = _sink_mod.KeepPlan
    eviction_required = _sink_mod.eviction_required
    select_keep_indices = _sink_mod.select_keep_indices


__all__ = [
    "DEFAULT_DF_BOILERPLATE_THRESHOLD",
    "DEFAULT_MAX_FRAME_PINS",
    "DEFAULT_ETA_REC",
    "DEFAULT_LAMBDA_REC",
    "DEFAULT_ALPHA_IDF",
    "compute_deltas_v2_scores",
    "compute_need_attn_weights",
    "parse_catalog_tool_spans",
    "compute_catalog_token_idf",
    "locate_fiberpin_anchors",
    "select_fiberpin_deltas_budget",
]

DEFAULT_DF_BOILERPLATE_THRESHOLD: float = 0.35
DEFAULT_MAX_FRAME_PINS: int = 16
DEFAULT_ETA_REC: float = 0.85
DEFAULT_LAMBDA_REC: float = 0.004
DEFAULT_ALPHA_IDF: float = 1.5

_TERM_RE = re.compile(r"[A-Za-z0-9_]+")
_NAME_FIELD_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_PROP_KEY_RE = re.compile(r'"([A-Za-z0-9_\-]+)"\s*:\s*\{')


def compute_deltas_v2_scores(
    hidden_states: Any,
    *,
    prev_hidden: Any = None,
    sink_direction: Any = None,
    k_sink: int = DEFAULT_K_SINK,
    rank1_weight: float = 0.80,
    sink_suppress_threshold: float = 0.96,
) -> Any:
    """Compute SinkState-guarded ``DeltaS_v2`` scores (pure-Python safe + torch-compatible).

    Delegates to ``deltas_cd47_v2.compute_deltas_boundary_scores_v2`` for tensor inputs,
    and executes exact causal SinkState rank-1 deflation in pure Python for sequence inputs
    (avoiding importing ``torch`` on CPU).
    """
    if hasattr(hidden_states, "shape"):
        return compute_deltas_boundary_scores_v2(
            hidden_states,
            prev_hidden=prev_hidden,
            sink_direction=sink_direction,
            k_sink=k_sink,
            rank1_weight=rank1_weight,
            sink_suppress_threshold=sink_suppress_threshold,
        )
    seq = hidden_states
    n = len(seq)
    if n == 0:
        return []
    raw_scores = compute_deltas_boundary_scores(seq, prev_hidden=prev_hidden)
    dim = len(seq[0])

    def _unit(v: Sequence[float]) -> Optional[Tuple[float, ...]]:
        sq = sum(float(x) * float(x) for x in v)
        if not math.isfinite(sq) or sq <= 1e-16:
            return None
        inv = 1.0 / max(1e-6, math.sqrt(sq))
        return tuple(float(x) * inv for x in v)

    if sink_direction is not None:
        s_unit = _unit(sink_direction)
    else:
        n_init = min(max(1, int(k_sink)), n)
        mean_v = [sum(float(seq[i][j]) for i in range(n_init)) / float(n_init) for j in range(dim)]
        s_unit = _unit(mean_v)

    if s_unit is None:
        return [float(x) for x in raw_scores]

    def _perp(v: Sequence[float]) -> Tuple[Tuple[float, ...], float]:
        dot_s = sum(float(a) * float(b) for a, b in zip(v, s_unit))
        v_sq = sum(float(a) * float(a) for a in v)
        align = min(1.0, abs(dot_s) / max(1e-6, math.sqrt(max(0.0, v_sq)))) if v_sq > 1e-16 else 0.0
        p = tuple(float(a) - dot_s * float(b) for a, b in zip(v, s_unit))
        return p, align

    prev_p_u = _unit(_perp(prev_hidden)[0]) if prev_hidden is not None else None
    perp_norms: List[float] = []
    perp_vecs: List[Tuple[float, ...]] = []
    aligns: List[float] = []
    for vec in seq:
        perp_v, align = _perp(vec)
        perp_vecs.append(perp_v)
        aligns.append(align)
        perp_norms.append(math.sqrt(sum(float(a) * float(a) for a in perp_v)))
    nz_norms = sorted(x for x in perp_norms if x > 1e-8)
    med_perp = nz_norms[len(nz_norms) // 2] if nz_norms else 0.0

    out: List[float] = []
    rw = max(0.0, min(1.0, float(rank1_weight)))
    for idx, (perp_v, p_nrm, align) in enumerate(zip(perp_vecs, perp_norms, aligns)):
        cur_p_u = _unit(perp_v)
        if idx == 0 and prev_hidden is None:
            d_perp = 0.0
        elif cur_p_u is None or prev_p_u is None:
            d_perp = 0.0
        else:
            dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(cur_p_u, prev_p_u))))
            d_perp = max(0.0, min(2.0, 1.0 - dot))
        blended = rw * d_perp + (1.0 - rw) * float(raw_scores[idx])
        is_pure_sink = (
            idx >= int(k_sink)
            and align >= float(sink_suppress_threshold)
            and (med_perp <= 1e-8 or p_nrm < 0.20 * med_perp)
        )
        if is_pure_sink:
            blended *= max(0.0, 1.0 - align * align)
        out.append(max(0.0, min(2.0, blended)))
        prev_p_u = cur_p_u
    return out


def compute_need_attn_weights(
    seq_len: int,
    *,
    eta_rec: float = DEFAULT_ETA_REC,
    lambda_rec: float = DEFAULT_LAMBDA_REC,
) -> List[float]:
    """GDN recurrent-state survival attenuation ``NeedAttn(p)``.

    ``NeedAttn(p) = 1 - eta_rec * exp(-lambda_rec * (N - 1 - p))``
    Older tokens (small ``p``) have decayed out of the GDN recurrent state and
    receive higher full-attention retention weight approaching ``1.0``; recent
    tokens (``p -> N - 1``) remain in GDN memory and receive weight ``1 - eta_rec``.
    """
    n = max(0, int(seq_len))
    if n == 0:
        return []
    eta = max(0.0, min(1.0, float(eta_rec)))
    lam = max(0.0, float(lambda_rec))
    return [1.0 - eta * math.exp(-lam * float((n - 1) - p)) for p in range(n)]


def parse_catalog_tool_spans(
    prompt_text: str,
    open_tools_c: int,
    close_tools_c: int,
) -> List[Tuple[int, int, dict]]:
    """Parse individual tool JSON spans ``(char_start, char_end, obj)`` inside ``<tools>...</tools>``."""
    inner_start = int(open_tools_c) + len("<tools>")
    inner_end = int(close_tools_c)
    if inner_start >= inner_end:
        return []
    sub = prompt_text[inner_start:inner_end]
    decoder = json.JSONDecoder()
    spans: List[Tuple[int, int, dict]] = []
    idx = 0
    n = len(sub)
    while idx < n:
        while idx < n and sub[idx].isspace():
            idx += 1
        if idx >= n:
            break
        if sub[idx] == "{":
            try:
                obj, end_idx = decoder.raw_decode(sub, idx)
                if isinstance(obj, dict):
                    spans.append((inner_start + idx, inner_start + end_idx, obj))
                idx = end_idx
                continue
            except json.JSONDecodeError:
                pass
        nl = sub.find("\n", idx)
        if nl < 0:
            break
        line = sub[idx:nl].strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    spans.append((inner_start + idx, inner_start + nl, obj))
            except json.JSONDecodeError:
                pass
        idx = nl + 1
    return spans


def _extract_terms(text: str) -> List[str]:
    return [m.group(0).lower() for m in _TERM_RE.finditer(text)]


def compute_catalog_token_idf(
    prompt_text: str,
    n_tokens: int,
    offsets: Sequence[Tuple[int, int]],
    tool_spans: Sequence[Tuple[int, int, dict]],
    *,
    df_threshold: float = DEFAULT_DF_BOILERPLATE_THRESHOLD,
) -> dict:
    """Compute within-catalog ``df_T(w)`` and ``IDF_T(w) = log((m + 1) / (df_T(w) + 1))``.

    Purely blind to gold labels: operates strictly on the ``m`` tool spans in ``prompt_text``.
    """
    m = len(tool_spans)
    if m == 0 or n_tokens <= 0:
        return {
            "m_tools": m,
            "max_idf": 0.0,
            "df_counts": {},
            "idf_map": {},
            "tool_token_sets": [],
            "token_idf": [0.0] * n_tokens,
            "token_df_ratio": [1.0] * n_tokens,
            "is_catalog_token": [False] * n_tokens,
            "is_boilerplate": [False] * n_tokens,
            "is_identity_fiber": [False] * n_tokens,
        }

    # Precompute character spans of tool names & property keys purely from parsed JSON text
    identity_char_ranges: List[Tuple[int, int]] = []
    for cs, ce, _obj in tool_spans:
        chunk = prompt_text[cs:ce]
        nm = _NAME_FIELD_RE.search(chunk)
        if nm:
            identity_char_ranges.append((cs + nm.start(1), cs + nm.end(1)))
        for pm in _PROP_KEY_RE.finditer(chunk):
            key_str = pm.group(1)
            if key_str not in ("function", "parameters", "properties"):
                identity_char_ranges.append((cs + pm.start(1), cs + pm.end(1)))

    tool_token_sets: List[List[int]] = [[] for _ in range(m)]
    token_terms: List[List[str]] = [[] for _ in range(n_tokens)]
    is_catalog_token = [False] * n_tokens
    is_identity_fiber = [False] * n_tokens

    # Assign each token overlapping tool span j to tool_token_sets[j]
    j_ptr = 0
    for pos in range(n_tokens):
        ts, te = offsets[pos]
        if te <= ts:
            continue
        while j_ptr < m and tool_spans[j_ptr][1] <= ts:
            j_ptr += 1
        # Check tool j_ptr and possible adjacent span
        for jj in range(j_ptr, m):
            cs, ce, _ = tool_spans[jj]
            if cs >= te:
                break
            if ce > ts and cs < te:
                is_catalog_token[pos] = True
                tool_token_sets[jj].append(pos)
                if not token_terms[pos]:
                    token_terms[pos] = _extract_terms(prompt_text[ts:te])
        if is_catalog_token[pos]:
            for ids_s, ids_e in identity_char_ranges:
                if ids_s < te and ids_e > ts:
                    is_identity_fiber[pos] = True
                    break

    # Document frequency df_T(w) across the m tool spans
    df_counts: Dict[str, int] = {}
    for jj in range(m):
        seen_terms: Set[str] = set()
        for pos in tool_token_sets[jj]:
            for w in token_terms[pos]:
                seen_terms.add(w)
        for w in seen_terms:
            df_counts[w] = df_counts.get(w, 0) + 1

    idf_map: Dict[str, float] = {
        w: math.log((float(m) + 1.0) / (float(df) + 1.0))
        for w, df in df_counts.items()
    }
    max_idf = max(idf_map.values(), default=math.log((float(m) + 1.0) / 2.0))

    token_idf = [0.0] * n_tokens
    token_df_ratio = [1.0] * n_tokens
    is_boilerplate = [False] * n_tokens

    for pos in range(n_tokens):
        if not is_catalog_token[pos]:
            continue
        terms = token_terms[pos]
        if not terms:
            # Pure JSON syntax/whitespace inside <tools> is structural boilerplate
            token_idf[pos] = 0.0
            token_df_ratio[pos] = 1.0
            is_boilerplate[pos] = True
            continue
        # Use most informative (lowest df, highest IDF) term inside the token
        best_df = min(df_counts.get(w, m) for w in terms)
        best_idf = max(idf_map.get(w, 0.0) for w in terms)
        df_ratio = float(best_df) / float(m)
        token_df_ratio[pos] = df_ratio
        token_idf[pos] = best_idf
        is_boilerplate[pos] = bool(df_ratio > float(df_threshold))

    return {
        "m_tools": m,
        "max_idf": max_idf,
        "df_counts": df_counts,
        "idf_map": idf_map,
        "tool_token_sets": tool_token_sets,
        "token_idf": token_idf,
        "token_df_ratio": token_df_ratio,
        "is_catalog_token": is_catalog_token,
        "is_boilerplate": is_boilerplate,
        "is_identity_fiber": is_identity_fiber,
    }


def locate_fiberpin_anchors(
    input_ids: Sequence[int],
    tokenizer: Any,
    prompt_text: str,
    *,
    budget_B: int = 512,
    k_sink: int = DEFAULT_K_SINK,
    tail_tokens: Optional[int] = None,
    max_frame_pins: int = DEFAULT_MAX_FRAME_PINS,
    max_fibers_per_tool: Optional[int] = 4,
    df_threshold: float = DEFAULT_DF_BOILERPLATE_THRESHOLD,
) -> dict:
    """Locate compact structural frame pins (<= 16) and high-IDF catalog fiber pins.

    Returns ``gated=False`` and empty pins when ``locate_populated_tools_char_span``
    returns ``None`` (ensuring zero triggers on prose or mid-text diagnostic tags).
    """
    n_tok = len(input_ids)
    req_frame_pins = int(max_frame_pins)
    if req_frame_pins < 0:
        raise ValueError(f"max_frame_pins must be >= 0, got {req_frame_pins}")
    empty = {
        "gated": False,
        "frame_pins": (),
        "fiber_pins": (),
        "m_tools": 0,
        "idf_info": None,
        "offsets": [],
    }
    if n_tok <= 0 or int(budget_B) <= 0:
        return empty

    span = locate_populated_tools_char_span(prompt_text)
    if span is None:
        return empty

    open_tools_c, close_tools_c, sys_end_c = span
    sink_end = max(0, min(int(k_sink), n_tok, int(budget_B)))
    default_tail = max(1, min(n_tok - sink_end, max(64, int(budget_B) // 2)))
    eff_tail = default_tail if tail_tokens is None else max(0, int(tail_tokens))
    tail_start = max(sink_end, n_tok - eff_tail)

    offsets = _char_spans_to_token_offsets(prompt_text, n_tok, tokenizer)

    def _tok_at(cpos: int) -> int:
        return _char_pos_to_token_idx(cpos, offsets, prompt_text, tokenizer, n_tok)

    # 1. Compact structural frame pins capped <= max_frame_pins (default DEFAULT_MAX_FRAME_PINS)
    frame_cap = min(req_frame_pins, max(0, tail_start - sink_end))
    frame_pins: List[int] = []
    seen_frame: Set[int] = set(range(sink_end)) | set(range(tail_start, n_tok))

    def _add_frame(pos: int) -> bool:
        if len(frame_pins) >= frame_cap:
            return False
        if sink_end <= pos < tail_start and pos not in seen_frame:
            seen_frame.add(pos)
            frame_pins.append(pos)
        return len(frame_pins) < frame_cap

    open_tools_t = _tok_at(open_tools_c)
    close_tools_t = _tok_at(close_tools_c)
    sys_end_t = _tok_at(min(len(prompt_text) - 1, max(close_tools_c, sys_end_c - 1)))

    # Key structural anchors: <tools>, </tools>, <tool_call> exemplar boundary, user query start
    for p in range(open_tools_t, min(close_tools_t, open_tools_t + 2)):
        if not _add_frame(p):
            break
    for p in range(close_tools_t, min(sys_end_t + 1, close_tools_t + 4)):
        if not _add_frame(p):
            break
    tc_c = prompt_text.find("<tool_call>", close_tools_c, sys_end_c)
    if tc_c >= 0:
        tc_t = _tok_at(tc_c)
        for p in range(tc_t, min(sys_end_t + 1, tc_t + 6)):
            if not _add_frame(p):
                break
    q_start_c, _ = _locate_user_query_char_span(prompt_text)
    q_start_t = _tok_at(q_start_c)
    if q_start_t < tail_start:
        for p in range(q_start_t, min(tail_start, q_start_t + 4)):
            if not _add_frame(p):
                break
    if len(frame_pins) < frame_cap and sys_end_t > close_tools_t:
        _add_frame(sys_end_t)

    # 2. Parse catalog spans and compute within-catalog IDF_T(w)
    tool_spans = parse_catalog_tool_spans(prompt_text, open_tools_c, close_tools_c)
    idf_info = compute_catalog_token_idf(
        prompt_text,
        n_tok,
        offsets,
        tool_spans,
        df_threshold=df_threshold,
    )

    mid_budget = max(0, int(budget_B) - sink_end - (n_tok - tail_start) - len(frame_pins))
    m_tools = idf_info["m_tools"]
    token_idf = idf_info["token_idf"]
    is_boilerplate = idf_info["is_boilerplate"]
    is_identity = idf_info["is_identity_fiber"]
    tool_token_sets = idf_info["tool_token_sets"]

    # Rank discriminative (non-boilerplate) tokens per tool
    per_tool_ranked: List[List[int]] = []
    for jj in range(m_tools):
        cands = [
            pos
            for pos in tool_token_sets[jj]
            if sink_end <= pos < tail_start
            and pos not in seen_frame
            and not is_boilerplate[pos]
            and token_idf[pos] > 0.0
        ]
        cands.sort(
            key=lambda p: (
                0 if is_identity[p] else 1,
                -token_idf[p],
                p,
            )
        )
        per_tool_ranked.append(cands)

    # Round-robin high-IDF fiber selection across all m tools within middle budget
    fiber_pins: List[int] = []
    seen_fiber: Set[int] = set(seen_frame)
    cursors = [0] * m_tools
    per_tool_picked = [0] * m_tools
    per_tool_cap = None if max_fibers_per_tool is None else max(0, int(max_fibers_per_tool))
    progressed = True
    while len(fiber_pins) < mid_budget and progressed:
        progressed = False
        for jj in range(m_tools):
            if len(fiber_pins) >= mid_budget:
                break
            if per_tool_cap is not None and per_tool_picked[jj] >= per_tool_cap:
                continue
            c_list = per_tool_ranked[jj]
            while cursors[jj] < len(c_list):
                cand = c_list[cursors[jj]]
                cursors[jj] += 1
                if cand not in seen_fiber:
                    seen_fiber.add(cand)
                    fiber_pins.append(cand)
                    per_tool_picked[jj] += 1
                    progressed = True
                    break

    return {
        "gated": True,
        "frame_pins": tuple(sorted(frame_pins)),
        "fiber_pins": tuple(sorted(fiber_pins)),
        "m_tools": m_tools,
        "idf_info": idf_info,
        "offsets": offsets,
    }


def select_fiberpin_deltas_budget(
    seq_len: int,
    budget_B: int,
    *,
    input_ids: Optional[Sequence[int]] = None,
    tokenizer: Any = None,
    prompt_text: str = "",
    deltas_scores: Optional[Sequence[float]] = None,
    k_sink: int = DEFAULT_K_SINK,
    tail_tokens: Optional[int] = None,
    max_frame_pins: int = DEFAULT_MAX_FRAME_PINS,
    max_fibers_per_tool: Optional[int] = 4,
    df_threshold: float = DEFAULT_DF_BOILERPLATE_THRESHOLD,
    eta_rec: float = DEFAULT_ETA_REC,
    lambda_rec: float = DEFAULT_LAMBDA_REC,
    alpha_idf: float = DEFAULT_ALPHA_IDF,
    return_diagnostics: bool = False,
) -> Any:
    """Exact matched-budget KV selection (``== min(seq_len, budget_B)``) for ``FiberPin-DeltaS``."""
    if not isinstance(seq_len, int) or not isinstance(budget_B, int):
        raise TypeError("seq_len and budget_B must be int")
    if seq_len < 0 or budget_B < 1:
        raise ValueError(f"seq_len>=0 and budget_B>=1 required (got {seq_len}, {budget_B})")
    if not isinstance(k_sink, int) or k_sink < 0:
        raise ValueError(f"k_sink must be int >= 0 (got {k_sink!r})")
    req_frame_pins = int(max_frame_pins)
    if req_frame_pins < 0:
        raise ValueError(f"max_frame_pins must be >= 0, got {req_frame_pins}")

    if not eviction_required(seq_len, budget_B):
        plan = select_keep_indices(seq_len, budget_B, k_sink=k_sink, window=None)
        if return_diagnostics:
            return plan, {"gated": False, "frame_pins": (), "fiber_pins": (), "boilerplate_pins": 0}
        return plan

    ids_seq = list(input_ids) if input_ids is not None else list(range(seq_len))
    if len(ids_seq) != seq_len:
        raise ValueError(f"len(input_ids)={len(ids_seq)} != seq_len={seq_len}")

    sink_end = min(k_sink, seq_len, budget_B)
    sink_set = set(range(sink_end))

    default_tail = max(1, min(seq_len - sink_end, max(64, budget_B // 2)))
    req_tail = default_tail if tail_tokens is None else max(0, int(tail_tokens))

    anchors = locate_fiberpin_anchors(
        ids_seq,
        tokenizer,
        prompt_text,
        budget_B=budget_B,
        k_sink=k_sink,
        tail_tokens=req_tail,
        max_frame_pins=max_frame_pins,
        max_fibers_per_tool=max_fibers_per_tool,
        df_threshold=df_threshold,
    )

    frame_pins = tuple(anchors["frame_pins"])
    fiber_pins = tuple(anchors["fiber_pins"])
    mandatory = set(sink_set) | set(frame_pins) | set(fiber_pins)

    rem_after_mand = max(0, budget_B - len(mandatory))
    want_tail = min(req_tail, rem_after_mand)
    tail_list: List[int] = []
    for pos in range(seq_len - 1, sink_end - 1, -1):
        if len(tail_list) >= want_tail:
            break
        if pos not in mandatory:
            tail_list.append(pos)
    tail_set = set(tail_list)

    n_deltas = max(0, budget_B - len(mandatory) - len(tail_set))
    if deltas_scores is None:
        raw_deltas = [1.0] * seq_len
    elif hasattr(deltas_scores, "detach"):
        raw_list = deltas_scores.detach().float().reshape(-1).tolist()
        raw_deltas = [float(x) if math.isfinite(float(x)) else 0.0 for x in raw_list]
    else:
        raw_deltas = [float(x) if math.isfinite(float(x)) else 0.0 for x in deltas_scores]
    if len(raw_deltas) < seq_len:
        raw_deltas.extend([0.0] * (seq_len - len(raw_deltas)))

    need_attn = compute_need_attn_weights(seq_len, eta_rec=eta_rec, lambda_rec=lambda_rec)
    idf_info = anchors.get("idf_info")
    if idf_info is not None and idf_info["max_idf"] > 0.0:
        max_idf = float(idf_info["max_idf"])
        tok_idf = idf_info["token_idf"]
        is_boil = idf_info["is_boilerplate"]
    else:
        max_idf = 1.0
        tok_idf = [0.0] * seq_len
        is_boil = [False] * seq_len

    weighted_scores: List[float] = [0.0] * seq_len
    for pos in range(seq_len):
        idf_norm = (tok_idf[pos] / max_idf) if (not is_boil[pos] and max_idf > 0.0) else 0.0
        boil_damp = 0.05 if is_boil[pos] else 1.0
        weighted_scores[pos] = (
            max(0.0, raw_deltas[pos])
            * need_attn[pos]
            * (1.0 + float(alpha_idf) * idf_norm)
            * boil_damp
        )

    candidates = [
        pos for pos in range(sink_end, seq_len) if pos not in mandatory and pos not in tail_set
    ]
    candidates.sort(key=lambda pos: (-weighted_scores[pos], -pos))
    deltas_picks = candidates[:n_deltas]

    kept_set = mandatory | tail_set | set(deltas_picks)
    if len(kept_set) < budget_B:
        for pos in range(seq_len - 1, -1, -1):
            if pos not in kept_set:
                kept_set.add(pos)
                if len(kept_set) == budget_B:
                    break

    indices = tuple(sorted(kept_set))
    plan = KeepPlan(
        indices=indices,
        kept=len(indices),
        dropped=seq_len - len(indices),
        budget=budget_B,
        k_sink=k_sink,
        window=None,
        tail_kept=len(tail_set),
        protected_kept=len(frame_pins) + len(fiber_pins) + len(deltas_picks),
        edge=(len(indices) != budget_B),
        reason="fiberpin_deltas" if anchors["gated"] else "fiberpin_deltas_prose_fallback",
    )
    if not return_diagnostics:
        return plan

    mid_kept = [p for p in indices if p not in sink_set and p not in tail_set]
    cat_boil_kept = sum(1 for p in mid_kept if is_boil[p])
    # Boilerplate pins include structural frame pins plus any retained catalog boilerplate tokens
    boilerplate_pins = len(set(frame_pins) | {p for p in mid_kept if is_boil[p]})
    diag = {
        "gated": bool(anchors["gated"]),
        "m_tools": int(anchors["m_tools"]),
        "frame_pins_count": len(frame_pins),
        "fiber_pins_count": len(fiber_pins),
        "deltas_picks_count": len(deltas_picks),
        "catalog_boilerplate_kept": cat_boil_kept,
        "boilerplate_pins": boilerplate_pins,
        "need_attn_min": round(min(need_attn), 6) if need_attn else 0.0,
        "need_attn_max": round(max(need_attn), 6) if need_attn else 0.0,
    }
    return plan, diag


# ---------------------------------------------------------------------------
# Pure-CPU Deterministic Tokenizer & Synthetic Fallback for --selftest
# ---------------------------------------------------------------------------


class _PurePythonCatalogTokenizer:
    """Deterministic regex-BPE tokenizer supporting ``return_offsets_mapping=True`` without torch."""

    _SPLIT_RE = re.compile(r"[A-Za-z0-9_]+|\s+|[^\w\s]")

    def __init__(self) -> None:
        self._tok_to_id: Dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._id_to_tok: List[str] = ["<pad>", "<eos>"]

    def _intern(self, piece: str) -> int:
        tid = self._tok_to_id.get(piece)
        if tid is None:
            tid = len(self._id_to_tok)
            self._id_to_tok.append(piece)
            self._tok_to_id[piece] = tid
        return tid

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict:
        del add_special_tokens
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for m in self._SPLIT_RE.finditer(text):
            piece = m.group(0)
            ids.append(self._intern(piece))
            offsets.append((m.start(), m.end()))
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        for tid in ids:
            t = self._id_to_tok[int(tid)]
            if skip_special_tokens and t in ("<pad>", "<eos>"):
                continue
            out.append(t)
        return "".join(out)


def _load_40_b3_tools() -> Tuple[List[dict], str]:
    b3_path = _REPO_ROOT / "data" / "gold" / "q1_tools_b3.json"
    if b3_path.is_file():
        payload = json.loads(b3_path.read_text(encoding="utf-8"))
        tools = list(payload.get("tools", []))[:40]
        if len(tools) >= 40:
            return tools, "data/gold/q1_tools_b3.json"
    # Synthetic deterministic 40-tool B3 fallback (10 families x 4 competing siblings)
    sibs = ("alpha", "bravo", "charlie", "delta")
    verbs = ("provision", "reserve", "dispatch", "schedule")
    nouns = ("compute_cluster", "hospital_ward", "freight_convoy", "spectrometer_bay")
    tools: List[dict] = []
    for fam in range(1, 11):
        for s_idx, s_name in enumerate(sibs):
            k0 = f"f{fam:02d}s{s_idx}k0"
            k1 = f"f{fam:02d}s{s_idx}k1"
            tools.append({
                "name": f"b3f{fam:02d}_{s_name}",
                "description_en": f"{verbs[s_idx]} a {nouns[s_idx]} unit {fam:02d}.",
                "family": fam,
                "sibling": s_idx,
                "parameters": {
                    "type": "object",
                    "properties": {
                        k0: {"type": "string", "enum": ["north", "south", "east", "west"], "description": "Position 1 (string)."},
                        k1: {"type": "string", "enum": ["north", "south", "east", "west"], "description": "Position 2 (string)."},
                    },
                    "required": [k0, k1],
                },
            })
    return tools, "synthetic_b3_fallback"


def run_selftest(*, require_no_torch: Optional[bool] = None) -> dict:
    if require_no_torch is None:
        require_no_torch = __name__ == "__main__"
    torch_at_entry = "torch" in sys.modules
    if require_no_torch:
        assert not torch_at_entry, "torch must NOT be loaded on standalone CPU selftest"

    tok = _PurePythonCatalogTokenizer()

    # 1. Gate check: diagnostic prose mentioning <tools>...</tools> mid-text must yield 0 pins
    prose_text = (
        "Diagnostic report: The parser checks whether <tools>\n"
        '{"type": "function", "function": {"name": "dummy_fn", "parameters": {}}}\n'
        "</tools> appears outside the leading system turn."
    )
    prose_ids = tok.encode(prose_text)
    prose_anchors = locate_fiberpin_anchors(prose_ids, tok, prose_text, budget_B=64)
    assert prose_anchors["gated"] is False
    assert prose_anchors["frame_pins"] == () and prose_anchors["fiber_pins"] == ()

    # 2. NeedAttn monotonicity check (eta_rec=0.85, lambda_rec=0.004)
    na = compute_need_attn_weights(1000, eta_rec=0.85, lambda_rec=0.004)
    assert len(na) == 1000
    assert all(na[i] > na[i + 1] for i in range(999)), "NeedAttn must decrease strictly with p"
    assert abs(na[-1] - 0.15) < 1e-12
    assert 0.90 < na[0] < 1.0

    # 3. Blind 40-tool B3 catalog prompt test (B=512, k_sink=4, tail=256)
    tools_40, corpus_src = _load_40_b3_tools()
    target_family = 4
    # Pick non-default sibling 1 (bravo) ONLY for rendering prompt & post-hoc recall evaluation
    target_tool = tools_40[(target_family - 1) * 4 + 1]
    prompt_text, _ = build_prompt_typed(
        target_tool,
        "EN",
        window_tools=tools_40,
        filler_blocks=(),
        tool_format="hermes",
    )
    enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    n_tok = len(input_ids)

    # Synthetic causal hidden states (pure Python lists, zero torch)
    hidden_seq: List[List[float]] = []
    for p in range(n_tok):
        ang = 0.05 * float(p)
        hidden_seq.append([math.cos(ang), math.sin(ang), 0.25, 0.1 * ((p % 5) - 2)])
    deltas_v2 = compute_deltas_v2_scores(hidden_seq, k_sink=4)

    # Blind selection: NEVER passes target_family or target_tool to the selector!
    plan, diag = select_fiberpin_deltas_budget(
        n_tok,
        512,
        input_ids=input_ids,
        tokenizer=tok,
        prompt_text=prompt_text,
        deltas_scores=deltas_v2,
        k_sink=4,
        tail_tokens=256,
        max_frame_pins=16,
        df_threshold=0.35,
        eta_rec=0.85,
        lambda_rec=0.004,
        return_diagnostics=True,
    )

    assert diag["gated"] is True
    assert diag["m_tools"] == 40
    assert diag["frame_pins_count"] <= 16
    assert diag["boilerplate_pins"] <= 16, f"boilerplate_pins={diag['boilerplate_pins']} > 16"
    assert diag["deltas_picks_count"] > 0, "NeedAttn-weighted DeltaS_v2 path must select middle tokens"
    assert len(plan.indices) == 512, f"expected 512 kept tokens, got {len(plan.indices)}"
    assert len(set(plan.indices)) == 512

    # Post-hoc recall audit on target family's 4 competing siblings' high-IDF discriminative fibers
    kept_set = set(plan.indices)
    span = locate_populated_tools_char_span(prompt_text)
    assert span is not None
    parsed_spans = parse_catalog_tool_spans(prompt_text, span[0], span[1])
    idf_audit = compute_catalog_token_idf(
        prompt_text, n_tok, offsets, parsed_spans, df_threshold=0.35
    )

    family_siblings = [t for t in tools_40 if int(t.get("family", -1)) == target_family]
    if len(family_siblings) != 4:
        family_siblings = tools_40[(target_family - 1) * 4 : target_family * 4]
    sib_names = {t["name"] for t in family_siblings}

    sib_recall_rows: List[dict] = []
    for jj, (_cs, _ce, obj) in enumerate(parsed_spans):
        tname = str((obj.get("function") or obj).get("name", ""))
        if tname not in sib_names:
            continue
        # Discriminative high-IDF identity fiber tokens (name & unique parameter keys, df/m <= 0.35)
        fib_tokens = [
            p
            for p in idf_audit["tool_token_sets"][jj]
            if idf_audit["is_identity_fiber"][p]
            and not idf_audit["is_boilerplate"][p]
            and idf_audit["token_idf"][p] > 0.0
        ]
        recalled = [p for p in fib_tokens if p in kept_set]
        sib_recall_rows.append({
            "tool": tname,
            "total_id_fibers": len(fib_tokens),
            "recalled_id_fibers": len(recalled),
            "sibling_covered": len(recalled) >= 1,
            "full_fiber_recall": (len(recalled) / max(1, len(fib_tokens))),
        })

    assert len(sib_recall_rows) == 4
    gold_sibling_fiber_recall = sum(
        1.0 if row["sibling_covered"] else 0.0 for row in sib_recall_rows
    ) / 4.0
    full_identity_fiber_recall = sum(
        row["recalled_id_fibers"] for row in sib_recall_rows
    ) / max(1, sum(row["total_id_fibers"] for row in sib_recall_rows))

    assert gold_sibling_fiber_recall == 1.0, f"sibling recall {gold_sibling_fiber_recall} != 1.0"
    assert full_identity_fiber_recall == 1.0, f"full identity fiber recall {full_identity_fiber_recall} != 1.0"
    assert ("torch" in sys.modules) == torch_at_entry, "fiberpin_deltas selftest unexpectedly imported torch!"
    if require_no_torch:
        assert "torch" not in sys.modules, "torch was unexpectedly imported during selftest!"

    return {
        "ok": True,
        "torch_loaded": ("torch" in sys.modules),
        "corpus_source": corpus_src,
        "prose_gated": prose_anchors["gated"],
        "prose_pins_count": len(prose_anchors["frame_pins"]) + len(prose_anchors["fiber_pins"]),
        "prompt_tokens": n_tok,
        "budget_B": 512,
        "kept_tokens": len(plan.indices),
        "boilerplate_pins": diag["boilerplate_pins"],
        "frame_pins_count": diag["frame_pins_count"],
        "fiber_pins_count": diag["fiber_pins_count"],
        "deltas_picks_count": diag["deltas_picks_count"],
        "need_attn_monotonic": True,
        "need_attn_range": [diag["need_attn_min"], diag["need_attn_max"]],
        "gold_sibling_fiber_recall": gold_sibling_fiber_recall,
        "full_identity_fiber_recall": round(full_identity_fiber_recall, 6),
        "sibling_details": sib_recall_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FiberPin-DeltaS Policy Selftest")
    parser.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest")
    args = parser.parse_args(argv)
    if args.selftest:
        report = run_selftest(require_no_torch=(__package__ in (None, "")))
        print(json.dumps(report, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
