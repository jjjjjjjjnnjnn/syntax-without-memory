"""H1-DeltaS-CD47: Hybrid Recurrent-Stream DeltaS Boundary Drift + Structural CD47 Anchors.

Pure modular policy helpers (CPU-testable with zero hardcoded machine paths) for
protecting critical ``<tools>`` schema boundaries and recurrent hidden-stream
transitions inside minority ``full_attention`` KV caches of hybrid models
(e.g. ``Qwen3.5-4B``: 24 ``linear_attention`` + 8 ``full_attention`` layers;
``Granite-4.0-H-Micro``: 36 ``mamba`` + 4 ``attention`` layers):

1. ``_extract_leading_system_block_multifamily`` & ``_prompt_has_tools``:
   Multi-family structural ``<tools>...</tools>`` gate supporting ChatML
   (``<|im_start|>system``), Llama-3.1 (``<|start_header_id|>system<|end_header_id|>``),
   and Granite-4.0 (``<|start_of_role|>system<|end_of_role|>``) so diagnostic
   prose containing ``"<tools>"`` mid-text NEVER triggers.
2. ``compute_deltas_boundary_scores``:
   Causal step-wise normalized hidden-stream drift
   ``DeltaS_t = 1 - cos(h_t, h_{t-1})`` (DeltaS 2609.27470 inspired, zero-vector
   safe via clamped norms).
3. ``locate_cd47_structural_anchors``:
   Deterministic ``B1 CD47`` ("Don't-Eat-Me") anchor locator protecting leading
   ``<tools>...</tools>`` boundary markers, tool signature headers, system role
   framing, and user query anchor within strict cap ``<= 25%`` of budget ``B``,
   exclusively when ``_prompt_has_tools(prompt_text)`` is true.
4. ``select_kv_indices_budget``:
   Exact matched-budget selection for ``sink``, ``random_attention_null``
   (Random Attention 2609.03430 null), ``cd47_only``, ``deltas_only``, and ``deltas_cd47``.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, List, Optional, Sequence, Tuple

from .sink import DEFAULT_K_SINK, KeepPlan, eviction_required, select_keep_indices

__all__ = [
    "HYBRID_EVICT_POLICIES",
    "UniformMiddleReservoir",
    "_extract_leading_system_block_multifamily",
    "_prompt_has_tools",
    "compute_deltas_boundary_scores",
    "locate_cd47_structural_anchors",
    "select_kv_indices_budget",
]

HYBRID_EVICT_POLICIES: Tuple[str, ...] = (
    "sink",
    "random_attention_null",
    "cd47_only",
    "deltas_only",
    "deltas_cd47",
)


class UniformMiddleReservoir:
    """Deterministic Algorithm R reservoir over non-sink, non-tail logical positions."""

    def __init__(self, capacity: int, *, seed: int = 20261125) -> None:
        self.capacity = max(0, int(capacity))
        self._rng = random.Random(int(seed))
        self.n_seen: int = 0
        self.selected: List[int] = []
        self._admitted: set[int] = set()

    def reset_capacity(self, capacity: int) -> None:
        self.capacity = max(0, int(capacity))
        if len(self.selected) > self.capacity:
            self.selected = self.selected[: self.capacity]

    def ingest(self, candidates: Sequence[int]) -> List[int]:
        """Ingest newly eligible middle logical positions uniformly via Algorithm R."""
        for pos in candidates:
            lp = int(pos)
            if lp in self._admitted:
                continue
            self._admitted.add(lp)
            self.n_seen += 1
            if self.capacity <= 0:
                continue
            if len(self.selected) < self.capacity:
                self.selected.append(lp)
            else:
                j = self._rng.randrange(self.n_seen)
                if j < self.capacity:
                    self.selected[j] = lp
        return list(self.selected)

_TOOL_SIG_RE = re.compile(
    r'\{"type"\s*:\s*"function"|"name"\s*:\s*"[A-Za-z0-9_\-]+"'
)


def _extract_leading_system_block_multifamily(prompt_text: str) -> Optional[str]:
    """Return the leading system turn block for ChatML, Llama-3.1, or Granite-4.0."""
    if not isinstance(prompt_text, str):
        return None
    stripped = prompt_text.lstrip()
    if stripped.startswith("<|begin_of_text|>"):
        stripped = stripped[len("<|begin_of_text|>") :].lstrip()

    chatml_open = "<|im_start|>system"
    if stripped.startswith(chatml_open):
        body = stripped[len(chatml_open) :]
        end_idx = body.find("<|im_end|>")
        return body[:end_idx] if end_idx >= 0 else body

    granite_open = "<|start_of_role|>system<|end_of_role|>"
    if stripped.startswith(granite_open):
        body = stripped[len(granite_open) :]
        end_idx = body.find("<|end_of_text|>")
        return body[:end_idx] if end_idx >= 0 else body

    llama_open = "<|start_header_id|>system<|end_header_id|>"
    if stripped.startswith(llama_open):
        body = stripped[len(llama_open) :]
        end_idx = body.find("<|eot_id|>")
        return body[:end_idx] if end_idx >= 0 else body

    return None


def _prompt_has_tools(
    prompt_text: str, *, require_hermes_json: bool = False
) -> bool:
    """Multi-family leading system-turn ``<tools>...</tools>`` gate (zero prose triggers)."""
    sys_block = _extract_leading_system_block_multifamily(prompt_text)
    if sys_block is None:
        return False
    open_idx = sys_block.find("<tools>")
    if open_idx < 0:
        return False
    close_idx = sys_block.find("</tools>", open_idx + len("<tools>"))
    if close_idx < 0:
        return False
    if require_hermes_json:
        tail_sys = sys_block[close_idx + len("</tools>") :]
        return ("<tool_call>" in tail_sys) and ('"arguments"' in tail_sys)
    return True


def _compute_deltas_python(
    seq: Sequence[Sequence[float]],
    prev_vec: Optional[Sequence[float]] = None,
) -> List[float]:
    n = len(seq)
    if n == 0:
        return []
    out: List[float] = []

    def _unit(v: Sequence[float]) -> Optional[Tuple[float, ...]]:
        sq = sum(float(x) * float(x) for x in v)
        if not math.isfinite(sq) or sq <= 1e-16:
            return None
        inv = 1.0 / max(1e-6, math.sqrt(sq))
        return tuple(float(x) * inv for x in v)

    prev_u = _unit(prev_vec) if prev_vec is not None else None
    for idx, vec in enumerate(seq):
        cur_u = _unit(vec)
        if idx == 0 and prev_vec is None:
            out.append(0.0)
        elif cur_u is None or prev_u is None:
            out.append(1.0)
        else:
            dot = sum(a * b for a, b in zip(cur_u, prev_u))
            dot = max(-1.0, min(1.0, dot))
            out.append(max(0.0, min(2.0, 1.0 - dot)))
        prev_u = cur_u
    return out


def compute_deltas_boundary_scores(
    hidden_states: Any,
    *,
    prev_hidden: Any = None,
) -> Any:
    """Compute causal normalized hidden-stream drift ``DeltaS_t = 1 - cos(h_t, h_{t-1})``.

    Supports ``torch.Tensor`` of shape ``(T, D)`` or ``(B, T, D)`` (returns float32
    tensor of shape ``(T,)`` or ``(B, T)``) as well as pure-Python 2D sequences
    ``Sequence[Sequence[float]]``. Zero vectors are clamped safely without NaN/Inf.
    """
    if not hasattr(hidden_states, "shape"):
        return _compute_deltas_python(hidden_states, prev_vec=prev_hidden)

    import torch

    h = hidden_states.detach().float()
    squeeze_batch = False
    if h.ndim == 2:
        h = h.unsqueeze(0)
        squeeze_batch = True
    elif h.ndim != 3:
        raise ValueError(f"expected 2D (T, D) or 3D (B, T, D) hidden_states, got shape {tuple(h.shape)}")

    bsz, seq_len, dim = h.shape
    if seq_len == 0:
        empty = torch.zeros((bsz, 0), dtype=torch.float32, device=h.device)
        return empty[0] if squeeze_batch else empty

    norms = torch.linalg.vector_norm(h, ord=2, dim=-1, keepdim=True)
    safe_norms = norms.clamp_min(1e-6)
    unit = torch.where(norms > 1e-8, h / safe_norms, torch.zeros_like(h))

    scores = torch.zeros((bsz, seq_len), dtype=torch.float32, device=h.device)
    if seq_len > 1:
        cos_inner = (unit[:, 1:, :] * unit[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
        scores[:, 1:] = (1.0 - cos_inner).clamp(0.0, 2.0)

    if prev_hidden is not None:
        p = prev_hidden.detach().float().to(device=h.device)
        if p.ndim == 1:
            p = p.view(1, 1, dim).expand(bsz, 1, dim)
        elif p.ndim == 2:
            p = p.unsqueeze(1)
        elif p.ndim == 3:
            p = p[:, -1:, :]
        else:
            raise ValueError(f"invalid prev_hidden shape {tuple(p.shape)}")
        p_norm = torch.linalg.vector_norm(p, ord=2, dim=-1, keepdim=True)
        p_unit = torch.where(p_norm > 1e-8, p / p_norm.clamp_min(1e-6), torch.zeros_like(p))
        cos0 = (unit[:, :1, :] * p_unit).sum(dim=-1).clamp(-1.0, 1.0)
        scores[:, 0] = (1.0 - cos0[:, 0]).clamp(0.0, 2.0)

    scores = torch.nan_to_num(scores, nan=0.0, posinf=2.0, neginf=0.0)
    return scores[0] if squeeze_batch else scores


def _char_spans_to_token_offsets(
    prompt_text: str,
    n_tokens: int,
    tokenizer: Any,
) -> List[Tuple[int, int]]:
    """Map each token index ``[0, n_tokens)`` to ``(char_start, char_end)``."""
    if n_tokens <= 0:
        return []
    if tokenizer is not None:
        for add_sp in (False, True):
            try:
                enc = tokenizer(
                    prompt_text,
                    add_special_tokens=add_sp,
                    return_offsets_mapping=True,
                )
                offsets = enc.get("offset_mapping")
                if offsets is not None and len(offsets) == n_tokens:
                    return [(int(s), int(e)) for s, e in offsets]
            except Exception:  # noqa: BLE001
                pass
    text_len = max(1, len(prompt_text))
    step = text_len / float(n_tokens)
    return [
        (int(math.floor(i * step)), int(math.ceil((i + 1) * step)))
        for i in range(n_tokens)
    ]


def _char_pos_to_token_idx(
    char_pos: int,
    offsets: Sequence[Tuple[int, int]],
    prompt_text: str,
    tokenizer: Any,
    n_tokens: int,
) -> int:
    if n_tokens <= 0:
        return 0
    cpos = max(0, min(len(prompt_text), int(char_pos)))
    if offsets and len(offsets) == n_tokens:
        for idx, (s, e) in enumerate(offsets):
            if e > s and s <= cpos < e:
                return idx
            if s >= cpos and e > s:
                return idx
    if tokenizer is not None and cpos > 0:
        try:
            prefix_ids = tokenizer(prompt_text[:cpos], add_special_tokens=False)["input_ids"]
            return max(0, min(n_tokens - 1, len(prefix_ids)))
        except Exception:  # noqa: BLE001
            pass
    approx = int(round((cpos / float(max(1, len(prompt_text)))) * (n_tokens - 1)))
    return max(0, min(n_tokens - 1, approx))


def _locate_user_query_char_span(prompt_text: str) -> Tuple[int, int]:
    """Locate the trailing user query instruction span via chat/paragraph delimiters."""
    for marker in (
        "<|im_start|>user",
        "<|start_of_role|>user<|end_of_role|>",
        "<|start_header_id|>user<|end_header_id|>",
    ):
        uidx = prompt_text.rfind(marker)
        if uidx >= 0:
            after_user = uidx + len(marker)
            while after_user < len(prompt_text) and prompt_text[after_user] in "\r\n":
                after_user += 1
            body_end = len(prompt_text)
            tail_end = len(prompt_text)
            for end_tok in ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>"):
                eidx = prompt_text.find(end_tok, after_user)
                if eidx >= 0:
                    body_end = eidx
                    tail_end = eidx + len(end_tok)
                    break
            probe_end = body_end
            while probe_end > after_user and prompt_text[probe_end - 1] in "\r\n \t":
                probe_end -= 1
            para_idx = prompt_text.rfind("\n\n", after_user, probe_end)
            if para_idx >= 0:
                q_start = para_idx + 2
            else:
                line_idx = prompt_text.rfind("\n", after_user, probe_end)
                q_start = (line_idx + 1) if line_idx >= 0 else after_user
            # Bound large multi-sentence paragraphs to the trailing anchor window
            if tail_end - q_start > 240:
                q_start = max(after_user, tail_end - 200)
            return q_start, tail_end
    return max(0, len(prompt_text) - 160), len(prompt_text)


def locate_cd47_structural_anchors(
    input_ids: Sequence[int],
    tokenizer: Any,
    prompt_text: str,
    *,
    budget_B: int = 512,
    max_pin_tokens: Optional[int] = None,
    k_sink: int = DEFAULT_K_SINK,
) -> Tuple[int, ...]:
    """Locate deterministic B1 CD47 ("Don't-Eat-Me") structural anchor positions.

    Protects leading ``<tools>...</tools>`` XML tags, tool signature boundaries,
    system format framing, and user query anchor tokens strictly within
    ``<= 25%`` of ``budget_B``. Returns ``()`` whenever ``_prompt_has_tools(prompt_text)``
    is false (guaranteeing zero side effects on prose).
    """
    n_tok = len(input_ids)
    if n_tok <= 0 or int(budget_B) <= 0:
        return ()
    if not _prompt_has_tools(prompt_text):
        return ()

    strict_cap = int(budget_B) // 4
    if max_pin_tokens is not None:
        cap = min(max(0, int(max_pin_tokens)), strict_cap)
    else:
        cap = strict_cap
    if cap <= 0:
        return ()

    sink_end = max(0, min(int(k_sink), n_tok))
    offsets = _char_spans_to_token_offsets(prompt_text, n_tok, tokenizer)

    def _tok_at(cpos: int) -> int:
        return _char_pos_to_token_idx(cpos, offsets, prompt_text, tokenizer, n_tok)

    # Identify leading system turn boundary and <tools>...</tools> span
    open_tools_c = prompt_text.find("<tools>")
    close_tools_c = (
        prompt_text.find("</tools>", open_tools_c + len("<tools>"))
        if open_tools_c >= 0
        else -1
    )
    if open_tools_c < 0 or close_tools_c < 0:
        return ()

    sys_end_c = close_tools_c + len("</tools>")
    for end_tok in ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>"):
        eidx = prompt_text.find(end_tok, sys_end_c)
        if eidx >= 0:
            sys_end_c = eidx + len(end_tok)
            break

    open_tools_t = _tok_at(open_tools_c)
    close_tools_t = _tok_at(close_tools_c)
    sys_end_t = _tok_at(min(len(prompt_text) - 1, sys_end_c))

    q_start_c, q_end_c = _locate_user_query_char_span(prompt_text)
    q_start_t = _tok_at(q_start_c)
    q_end_t = _tok_at(min(len(prompt_text) - 1, max(q_start_c, q_end_c - 1)))

    # Priority 1: Core framing boundaries (<tools> open, </tools> + format tail, system turn end)
    selected: List[int] = []
    seen = set(range(sink_end))

    def _add_idx(pos: int) -> bool:
        if len(selected) >= cap:
            return False
        if sink_end <= pos < n_tok and pos not in seen:
            seen.add(pos)
            selected.append(pos)
        return len(selected) < cap

    def _add_range(lo: int, hi: int) -> None:
        for p in range(max(sink_end, lo), min(n_tok, hi)):
            if not _add_idx(p):
                return

    # System opening after sink + <tools> tag boundary
    _add_range(sink_end, min(sink_end + 8, open_tools_t + 4))
    _add_range(max(sink_end, open_tools_t - 1), open_tools_t + 5)

    # </tools> closing boundary + Pydantic format/tool_call schema tail
    tail_cap_hi = min(sys_end_t + 2, close_tools_t + max(16, cap // 4))
    _add_range(max(sink_end, close_tools_t - 2), tail_cap_hi)

    # Priority 2: User query instruction anchor + assistant header boundary
    q_quota = max(8, cap // 4)
    q_span_end = min(q_end_t + 2, q_start_t + q_quota)
    _add_range(q_start_t, q_span_end)
    # Also ensure assistant start turn right before generation is pinned if room remains
    _add_range(max(sink_end, n_tok - 6), n_tok)

    # Priority 3: Tool signature headers distributed evenly across <tools>...</tools>
    rem = cap - len(selected)
    if rem > 0:
        tools_sub = prompt_text[open_tools_c:close_tools_c]
        sig_toks: List[int] = []
        for m in _TOOL_SIG_RE.finditer(tools_sub):
            st = _tok_at(open_tools_c + m.start())
            if st not in sig_toks:
                sig_toks.append(st)
        if not sig_toks:
            # Uniform grid inside <tools>...</tools> fallback
            span_lo = max(sink_end, open_tools_t)
            span_hi = max(span_lo + 1, close_tools_t)
            stride = max(1, (span_hi - span_lo) // max(1, rem))
            sig_toks = list(range(span_lo, span_hi, stride))

        # Give each signature up to k_per_sig tokens while respecting strict cap
        k_per_sig = max(2, min(6, rem // max(1, len(sig_toks))))
        for st in sig_toks:
            _add_range(st, st + k_per_sig)
            if len(selected) >= cap:
                break

        # If any cap budget remains, distribute uniformly across <tools> boundaries
        if len(selected) < cap and close_tools_t > open_tools_t:
            span_lo = max(sink_end, open_tools_t)
            span_hi = min(n_tok, close_tools_t)
            step = max(1, (span_hi - span_lo) // max(1, cap - len(selected)))
            for p in range(span_lo, span_hi, step):
                if not _add_idx(p):
                    break

    return tuple(sorted(selected[:cap]))


def select_kv_indices_budget(
    seq_len: int,
    budget_B: int,
    *,
    policy: str,
    k_sink: int = DEFAULT_K_SINK,
    cd47_anchors: Sequence[int] = (),
    pinned_random: Sequence[int] = (),
    deltas_scores: Optional[Sequence[float]] = None,
    tail_tokens: Optional[int] = None,
    seed: int = 20261125,
) -> KeepPlan:
    """Select exact matched-budget KV positions ``(<= budget_B)`` for hybrid policies.

    Supports:
    - ``"sink"``: ``[0..k_sink-1]`` + recency tail up to ``budget_B``.
    - ``"random_attention_null"``: ``[0..k_sink-1]`` + recency ``tail_tokens`` +
      seed-deterministic uniform random sample (and/or preserved ``pinned_random``
      middle positions up to ``budget_B - k_sink - tail_kept`` without any 25% cap).
    - ``"cd47_only"``: ``[0..k_sink-1]`` + CD47 structural pins (``<= 25% B``) +
      recency tail up to ``budget_B``.
    - ``"deltas_only"``: ``[0..k_sink-1]`` + top-``DeltaS_t`` boundary transitions
      (zero CD47 pins) + recency ``tail_tokens`` up to exact ``budget_B``.
    - ``"deltas_cd47"``: ``[0..k_sink-1]`` + CD47 pins (``<= 25% B``) + top-``DeltaS_t``
      boundary transitions + recency ``tail_tokens`` up to exact ``budget_B``.
    """
    if policy not in HYBRID_EVICT_POLICIES:
        raise ValueError(f"unsupported hybrid eviction policy {policy!r}; expected one of {HYBRID_EVICT_POLICIES}")
    if not isinstance(seq_len, int) or not isinstance(budget_B, int):
        raise TypeError("seq_len and budget_B must be int")
    if seq_len < 0 or budget_B < 1:
        raise ValueError(f"seq_len>=0 and budget_B>=1 required (got {seq_len}, {budget_B})")
    if not isinstance(k_sink, int) or k_sink < 0:
        raise ValueError(f"k_sink must be int >= 0 (got {k_sink!r})")

    if not eviction_required(seq_len, budget_B):
        return select_keep_indices(seq_len, budget_B, k_sink=k_sink, window=None)

    if policy == "sink":
        return select_keep_indices(seq_len, budget_B, k_sink=k_sink, window=None)

    sink_end = min(k_sink, seq_len, budget_B)
    sink_set = set(range(sink_end))

    if policy == "cd47_only":
        max_cd47 = max(0, min(budget_B // 4, budget_B - sink_end))
        prot = sorted({int(i) for i in cd47_anchors if sink_end <= int(i) < seq_len})[:max_cd47]
        return select_keep_indices(
            seq_len, budget_B, k_sink=k_sink, window=None, protected=prot
        )

    default_tail = max(1, min(seq_len - sink_end, max(64, budget_B // 2)))
    req_tail = default_tail if tail_tokens is None else max(0, int(tail_tokens))

    if policy == "random_attention_null":
        eff_tail = min(req_tail, max(0, budget_B - sink_end), max(0, seq_len - sink_end))
        tail_start = seq_len - eff_tail
        tail_idx = list(range(tail_start, seq_len))
        n_rand = max(0, budget_B - sink_end - len(tail_idx))
        mid_avail = max(0, tail_start - sink_end)
        if n_rand > mid_avail:
            # Expand tail to fill exact budget_B only when intermediate space is smaller than n_rand
            extra_tail = min(n_rand - mid_avail, mid_avail)
            tail_start -= extra_tail
            tail_idx = list(range(tail_start, seq_len))
            n_rand = max(0, budget_B - sink_end - len(tail_idx))
        # Preserve already-sampled middle positions up to the full n_rand slot budget (no 25% cap)
        pinned = sorted({int(i) for i in pinned_random if sink_end <= int(i) < tail_start})[:n_rand]
        pinned_set = set(pinned)
        need = max(0, n_rand - len(pinned))
        pool = [pos for pos in range(sink_end, tail_start) if pos not in pinned_set]
        rng = random.Random(int(seed))
        sampled = rng.sample(pool, min(need, len(pool))) if need > 0 and pool else []
        rand_idx = sorted(pinned_set | set(sampled))
        indices = tuple(sorted(set(sink_set) | set(rand_idx) | set(tail_idx)))
        return KeepPlan(
            indices=indices,
            kept=len(indices),
            dropped=seq_len - len(indices),
            budget=budget_B,
            k_sink=k_sink,
            window=None,
            tail_kept=len(tail_idx),
            protected_kept=len(rand_idx),
            edge=(len(indices) != budget_B),
            reason="random_attention_null",
        )

    # policy in ("deltas_only", "deltas_cd47")
    max_cd47 = max(0, min(budget_B // 4, budget_B - sink_end)) if policy == "deltas_cd47" else 0
    prot_cd47 = (
        sorted({int(i) for i in cd47_anchors if sink_end <= int(i) < seq_len})[:max_cd47]
        if max_cd47 > 0
        else []
    )
    mandatory = set(sink_set) | set(prot_cd47)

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
    score_vec: List[float]
    if deltas_scores is None:
        score_vec = [0.0] * seq_len
    elif hasattr(deltas_scores, "detach"):
        raw_list = deltas_scores.detach().float().reshape(-1).tolist()
        score_vec = [float(x) if math.isfinite(float(x)) else 0.0 for x in raw_list]
    else:
        score_vec = [float(x) if math.isfinite(float(x)) else 0.0 for x in deltas_scores]
    if len(score_vec) < seq_len:
        score_vec.extend([0.0] * (seq_len - len(score_vec)))

    candidates = [
        pos for pos in range(sink_end, seq_len) if pos not in mandatory and pos not in tail_set
    ]
    # Highest DeltaS_t first; recency breaks ties deterministically
    candidates.sort(key=lambda pos: (-score_vec[pos], -pos))
    deltas_picks = candidates[:n_deltas]

    kept_set = mandatory | tail_set | set(deltas_picks)
    if len(kept_set) < budget_B:
        for pos in range(seq_len - 1, -1, -1):
            if pos not in kept_set:
                kept_set.add(pos)
                if len(kept_set) == budget_B:
                    break

    indices = tuple(sorted(kept_set))
    return KeepPlan(
        indices=indices,
        kept=len(indices),
        dropped=seq_len - len(indices),
        budget=budget_B,
        k_sink=k_sink,
        window=None,
        tail_kept=len(tail_set),
        protected_kept=len(prot_cd47) + len(deltas_picks),
        edge=(len(indices) != budget_B),
        reason=policy,
    )
