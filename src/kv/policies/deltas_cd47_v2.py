"""H1-DeltaS-CD47 v2: Un-truncated FORMAT_TAIL_TEXT Anchors, 0.6-Depth Reader Weighting & SinkState Guard.

Clean-room v2 policy addressing three root causes diagnosed in H1-DeltaS-CD47 v1:
1. **Fixes the ``<tools></tools>`` preamble decoy + ``+32`` truncation bug
   (``deltas_cd47.py:358-365,403-405``):** v1 matched the literal empty phrase
   ``"within <tools></tools> XML tags"`` at the start of ``HERMES_SYSTEM`` and
   clamped ``close_tools_t + max(16, cap // 4)`` (``+32`` at ``B=512``), never
   protecting the ``113-115``-token ``FORMAT_TAIL_TEXT`` JSON protocol example.
   As a result, ``Qwen3.5-4B`` fell back to its native XML prior. v2 locates the
   populated ``<tools>...</tools>`` catalog block and hard-pins the ENTIRE
   ``close_tools_t..sys_end_t`` ``FORMAT_TAIL_TEXT`` span (keeping the full
   ``<tool_call>`` JSON example intact) as Priority-1 anchors inside ``cap``.
2. **0.6-Depth Reader Weighting (``LinearQuery`` principle, ``arXiv:2611.01909``):**
   Replaces uniform averaging across hybrid ``full_attention`` layers with a
   depth-centered Gaussian Reader kernel peaking at relative depth ``0.6``
   (e.g. layers 19/23 on ``Qwen3.5-4B`` and layer 25 on ``Granite-4.0-H-Micro``),
   preventing early encoding layers from diluting Softmax Reader boundary shifts.
3. **SinkState Rank-1 Attention Guard (``arXiv:2611.14246``) + Compressed Priority-3:**
   Causally estimates and projects out the dominant rank-1 recurrent/residual
   sink axis before scoring ``DeltaS_t = 1 - cos(h_perp_t, h_perp_{t-1})`` and
   suppresses spurious mid-sequence rank-1 sink spikes; compresses Priority-3
   distractor tool-name signatures so total pins strictly obey ``cap`` and ``budget_B``.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[3]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv.policies"

from ..prompts import FORMAT_TAIL_TEXT, _FORMAT_MARKER
from .deltas_cd47 import (
    UniformMiddleReservoir,
    _char_pos_to_token_idx,
    _char_spans_to_token_offsets,
    _extract_leading_system_block_multifamily,
    _locate_user_query_char_span,
    _prompt_has_tools,
    compute_deltas_boundary_scores,
)
from .sink import DEFAULT_K_SINK, KeepPlan, eviction_required, select_keep_indices

__all__ = [
    "HYBRID_EVICT_POLICIES_V2",
    "DEFAULT_READER_TARGET_DEPTH",
    "DEFAULT_READER_SIGMA",
    "SinkStateTracker",
    "compute_reader_depth_weights",
    "aggregate_reader_weighted_deltas",
    "compute_deltas_boundary_scores_v2",
    "compute_deltas_boundary_scores_per_tool_v2",
    "locate_populated_tools_char_span",
    "locate_cd47_structural_anchors_v2",
    "select_kv_indices_budget_v2",
]

HYBRID_EVICT_POLICIES_V2: Tuple[str, ...] = (
    "sink",
    "random_attention_null",
    "cd47_only",
    "deltas_only",
    "deltas_cd47_v1",
    "deltas_cd47_v2",
)

DEFAULT_READER_TARGET_DEPTH: float = 0.6
DEFAULT_READER_SIGMA: float = 0.25

_SYSTEM_END_MARKERS: Tuple[str, ...] = ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>")
_TOOL_NAME_VALUE_RE = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_\-]+)"')
_OFFSETS_CACHE: "OrderedDict[Tuple[int, int, str], Tuple[Any, List[Tuple[int, int]], List[int]]]" = OrderedDict()
_OFFSETS_CACHE_MAX = 128


def _cached_offsets_and_ends(prompt_text: str, n_tok: int, tokenizer: Any) -> Tuple[List[Tuple[int, int]], List[int]]:
    key = (id(tokenizer), n_tok, hashlib.sha256(prompt_text.encode("utf-8")).hexdigest())
    hit = _OFFSETS_CACHE.get(key)
    if hit is not None and hit[0] is tokenizer:
        _OFFSETS_CACHE.move_to_end(key)
        return hit[1], hit[2]
    offsets = _char_spans_to_token_offsets(prompt_text, n_tok, tokenizer)
    ends = [te for _ts, te in offsets]
    _OFFSETS_CACHE[key] = (tokenizer, offsets, ends)
    _OFFSETS_CACHE.move_to_end(key)
    while len(_OFFSETS_CACHE) > _OFFSETS_CACHE_MAX:
        _OFFSETS_CACHE.popitem(last=False)
    return offsets, ends


def compute_reader_depth_weights(
    full_attn_layers: Sequence[int],
    num_hidden_layers: int,
    *,
    target_depth: float = DEFAULT_READER_TARGET_DEPTH,
    sigma: float = DEFAULT_READER_SIGMA,
) -> Dict[int, float]:
    """Normalized Gaussian weights peaking at relative depth ``0.6`` (``LinearQuery``)."""
    layers = [int(li) for li in full_attn_layers]
    if not layers:
        return {}
    n_layers = max(1, int(num_hidden_layers))
    sig = max(1e-3, float(sigma))
    td = float(target_depth)
    raw: Dict[int, float] = {}
    for li in layers:
        rel_depth = (float(li) / float(n_layers - 1)) if n_layers > 1 else 0.5
        raw[li] = math.exp(-((rel_depth - td) ** 2) / (2.0 * sig * sig))
    total = sum(raw.values())
    if total <= 0.0 or not math.isfinite(total):
        uni = 1.0 / float(len(layers))
        return {li: uni for li in layers}
    return {li: w / total for li, w in raw.items()}


def aggregate_reader_weighted_deltas(
    per_layer_deltas: Dict[int, Sequence[float]],
    full_attn_layers: Sequence[int],
    num_hidden_layers: int,
    *,
    target_depth: float = DEFAULT_READER_TARGET_DEPTH,
    sigma: float = DEFAULT_READER_SIGMA,
) -> List[float]:
    """Weighted combination of per-layer ``DeltaS_t`` curves favoring ~0.6-depth Softmax readers."""
    weights = compute_reader_depth_weights(
        full_attn_layers,
        num_hidden_layers,
        target_depth=target_depth,
        sigma=sigma,
    )
    active_layers = [int(li) for li in full_attn_layers if li in per_layer_deltas]
    if not active_layers:
        return []
    n_tok = min(len(per_layer_deltas[li]) for li in active_layers)
    if n_tok <= 0:
        return []
    w_sum = sum(weights.get(li, 0.0) for li in active_layers)
    if w_sum <= 0.0:
        norm_w = {li: 1.0 / float(len(active_layers)) for li in active_layers}
    else:
        norm_w = {li: weights.get(li, 0.0) / w_sum for li in active_layers}

    out = [0.0] * n_tok
    for li in active_layers:
        w = norm_w[li]
        vals = per_layer_deltas[li]
        for j in range(n_tok):
            v = float(vals[j])
            if math.isfinite(v):
                out[j] += w * v
    return out


class SinkStateTracker:
    """Causal streaming estimator of the dominant rank-1 SinkState axis per layer."""

    def __init__(self, *, k_sink: int = DEFAULT_K_SINK, ema_alpha: float = 0.05) -> None:
        self.k_sink = max(1, int(k_sink))
        self.ema_alpha = max(0.0, min(1.0, float(ema_alpha)))
        self.seen_tokens: int = 0
        self.sink_unit: Any = None  # torch.Tensor of shape (D,) when torch input used

    def reset(self) -> None:
        self.seen_tokens = 0
        self.sink_unit = None

    def get_unit_axis(self, hidden_states: Any) -> Any:
        """Return causal unit rank-1 sink direction before/from the prefix sink tokens."""
        import torch

        h = hidden_states.detach().float()
        if h.ndim == 2:
            h = h.unsqueeze(0)
        bsz, seq_len, _dim = h.shape
        if self.sink_unit is None:
            n_init = min(self.k_sink, seq_len)
            if n_init <= 0 or bsz <= 0:
                return None
            anchor = h[:, :n_init, :].mean(dim=(0, 1))
            nrm = anchor.norm()
            if float(nrm.item()) > 1e-8 and torch.isfinite(nrm):
                self.sink_unit = (anchor / nrm.clamp_min(1e-6)).detach()
        if self.sink_unit is None:
            return None
        return self.sink_unit.to(device=h.device, dtype=torch.float32)

    def update(self, hidden_states: Any) -> None:
        """Causally update running rank-1 sink estimate after chunk scoring."""
        import torch

        h = hidden_states.detach().float()
        if h.ndim == 2:
            h = h.unsqueeze(0)
        bsz, seq_len, _dim = h.shape
        if seq_len <= 0 or bsz <= 0:
            return
        if self.sink_unit is None:
            self.get_unit_axis(h)
        elif self.ema_alpha > 0.0:
            # Project chunk mean along existing sink polarity to avoid cancelling antipodal noise
            axis = self.sink_unit.to(device=h.device, dtype=torch.float32)
            proj = (h * axis.view(1, 1, -1)).sum(dim=-1, keepdim=True)
            aligned = h * torch.sign(proj)
            batch_mean = aligned.mean(dim=(0, 1))
            nrm = batch_mean.norm()
            if float(nrm.item()) > 1e-8 and torch.isfinite(nrm):
                cand = batch_mean / nrm.clamp_min(1e-6)
                mixed = (1.0 - self.ema_alpha) * axis + self.ema_alpha * cand
                mn = mixed.norm()
                if float(mn.item()) > 1e-8:
                    self.sink_unit = (mixed / mn.clamp_min(1e-6)).detach()
        self.seen_tokens += seq_len


def _compute_deltas_v2_python(
    seq: Sequence[Sequence[float]],
    *,
    prev_vec: Optional[Sequence[float]] = None,
    sink_direction: Optional[Sequence[float]] = None,
    k_sink: int = DEFAULT_K_SINK,
    rank1_weight: float = 0.80,
    sink_suppress_threshold: float = 0.96,
    med_perp_override: Optional[float] = None,
) -> Tuple[List[float], List[float]]:
    n = len(seq)
    if n == 0:
        return [], []
    raw_scores = compute_deltas_boundary_scores(seq, prev_vec=prev_vec)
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
        return [float(x) for x in raw_scores], [0.0] * n

    def _perp(v: Sequence[float]) -> Tuple[Tuple[float, ...], float]:
        dot_s = sum(float(a) * float(b) for a, b in zip(v, s_unit))
        v_sq = sum(float(a) * float(a) for a in v)
        align = min(1.0, abs(dot_s) / max(1e-6, math.sqrt(max(0.0, v_sq)))) if v_sq > 1e-16 else 0.0
        p = tuple(float(a) - dot_s * float(b) for a, b in zip(v, s_unit))
        return p, align

    prev_p_u = _unit(_perp(prev_vec)[0]) if prev_vec is not None else None
    perp_norms: List[float] = []
    perp_vecs: List[Tuple[float, ...]] = []
    aligns: List[float] = []
    for vec in seq:
        perp_v, align = _perp(vec)
        perp_vecs.append(perp_v)
        aligns.append(align)
        perp_norms.append(math.sqrt(sum(float(a) * float(a) for a in perp_v)))
    nz_norms = sorted(x for x in perp_norms if x > 1e-8)
    med_perp = float(med_perp_override) if med_perp_override is not None else (nz_norms[len(nz_norms) // 2] if nz_norms else 0.0)

    out: List[float] = []
    rw = max(0.0, min(1.0, float(rank1_weight)))

    for idx, (perp_v, p_nrm, align) in enumerate(zip(perp_vecs, perp_norms, aligns)):
        cur_p_u = _unit(perp_v)
        if idx == 0 and prev_vec is None:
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
    return out, aligns


def compute_deltas_boundary_scores_v2(
    hidden_states: Any,
    *,
    prev_hidden: Any = None,
    sink_direction: Any = None,
    k_sink: int = DEFAULT_K_SINK,
    rank1_weight: float = 0.80,
    sink_suppress_threshold: float = 0.96,
    return_sink_alignment: bool = False,
    med_perp_override: Any = None,
) -> Any:
    """Compute SinkState-guarded normalized drift after deflating the rank-1 sink direction.

    Projects out the causal rank-1 ``SinkState`` axis ``u_sink`` so dominant GDN/Mamba
    sink bias does not collapse ``1 - cos(h_t, h_{t-1})`` toward zero, while damping
    tokens past ``k_sink`` whose alignment with ``u_sink`` exceeds ``sink_suppress_threshold``.
    """
    if not hasattr(hidden_states, "shape"):
        sc_py, al_py = _compute_deltas_v2_python(
            hidden_states,
            prev_vec=prev_hidden,
            sink_direction=sink_direction,
            k_sink=k_sink,
            rank1_weight=rank1_weight,
            sink_suppress_threshold=sink_suppress_threshold,
            med_perp_override=med_perp_override,
        )
        return (sc_py, al_py) if return_sink_alignment else sc_py

    import torch

    h = hidden_states.detach().float()
    squeeze_batch = False
    if h.ndim == 2:
        h = h.unsqueeze(0)
        squeeze_batch = True
    elif h.ndim != 3:
        raise ValueError(f"expected 2D (T, D) or 3D (B, T, D) hidden_states, got {tuple(h.shape)}")

    bsz, seq_len, dim = h.shape
    if seq_len == 0:
        empty = torch.zeros((bsz, 0), dtype=torch.float32, device=h.device)
        return (empty[0], empty[0]) if (return_sink_alignment and squeeze_batch) else (
            (empty, empty) if return_sink_alignment else (empty[0] if squeeze_batch else empty)
        )

    raw_scores = compute_deltas_boundary_scores(h, prev_hidden=prev_hidden)

    if sink_direction is not None:
        s_vec = sink_direction.detach().float().to(device=h.device)
        if s_vec.ndim == 1:
            s_vec = s_vec.view(1, 1, dim).expand(bsz, 1, dim)
        elif s_vec.ndim == 2:
            s_vec = s_vec.unsqueeze(1)
        elif s_vec.ndim == 3:
            s_vec = s_vec[:, :1, :]
        else:
            raise ValueError(f"invalid sink_direction shape {tuple(s_vec.shape)}")
    else:
        n_init = min(max(1, int(k_sink)), seq_len)
        s_vec = h[:, :n_init, :].mean(dim=1, keepdim=True)

    s_norm = torch.linalg.vector_norm(s_vec, ord=2, dim=-1, keepdim=True)
    has_sink = s_norm > 1e-8
    s_unit = torch.where(has_sink, s_vec / s_norm.clamp_min(1e-6), torch.zeros_like(s_vec))

    h_norm = torch.linalg.vector_norm(h, ord=2, dim=-1, keepdim=True)
    proj_coeff = (h * s_unit).sum(dim=-1, keepdim=True)
    sink_align = torch.where(
        (h_norm > 1e-8) & has_sink,
        proj_coeff.abs() / h_norm.clamp_min(1e-6),
        torch.zeros_like(h_norm),
    ).squeeze(-1).clamp(0.0, 1.0)

    h_perp = h - proj_coeff * s_unit
    p_norms = torch.linalg.vector_norm(h_perp, ord=2, dim=-1, keepdim=True)
    p_valid = p_norms > 1e-7
    p_unit = torch.where(p_valid, h_perp / p_norms.clamp_min(1e-6), torch.zeros_like(h_perp))

    d_perp = torch.zeros((bsz, seq_len), dtype=torch.float32, device=h.device)
    if seq_len > 1:
        both_valid = p_valid[:, 1:, 0] & p_valid[:, :-1, 0]
        cos_p = (p_unit[:, 1:, :] * p_unit[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
        d_perp[:, 1:] = torch.where(both_valid, (1.0 - cos_p).clamp(0.0, 2.0), torch.zeros_like(cos_p))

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
        p_proj = (p * s_unit).sum(dim=-1, keepdim=True)
        p_perp = p - p_proj * s_unit
        pp_norm = torch.linalg.vector_norm(p_perp, ord=2, dim=-1, keepdim=True)
        pp_unit = torch.where(pp_norm > 1e-7, p_perp / pp_norm.clamp_min(1e-6), torch.zeros_like(p_perp))
        both0 = p_valid[:, :1, 0] & (pp_norm[:, :1, 0] > 1e-7)
        cos0 = (p_unit[:, :1, :] * pp_unit).sum(dim=-1).clamp(-1.0, 1.0)
        d_perp[:, 0] = torch.where(both0[:, 0], (1.0 - cos0[:, 0]).clamp(0.0, 2.0), torch.zeros_like(cos0[:, 0]))

    rw = max(0.0, min(1.0, float(rank1_weight)))
    scores = torch.where(
        has_sink.squeeze(-1),
        rw * d_perp + (1.0 - rw) * raw_scores,
        raw_scores,
    )

    # SinkState rank-1 guard: suppress pure-sink attractors whose orthogonal residual collapses
    # relative to the sequence median, while NEVER suppressing semantic tokens with strong h_perp!
    guard_start = 0 if prev_hidden is not None else min(int(k_sink), seq_len)
    if guard_start < seq_len:
        p_nrm_2d = p_norms.squeeze(-1)  # (B, T)
        if med_perp_override is not None:
            if hasattr(med_perp_override, "to"):
                med_perp = med_perp_override.to(device=h.device, dtype=torch.float32).reshape(bsz, 1).clamp_min(1e-8)
            else:
                med_perp = torch.full((bsz, 1), max(1e-8, float(med_perp_override)), dtype=torch.float32, device=h.device)
        else:
            med_perp = torch.median(p_nrm_2d, dim=-1, keepdim=True).values.clamp_min(1e-8)
        pure_sink_mask = (sink_align[:, guard_start:] >= float(sink_suppress_threshold)) & (
            p_nrm_2d[:, guard_start:] < 0.20 * med_perp
        )
        damp = (1.0 - sink_align[:, guard_start:].pow(2)).clamp(0.0, 1.0)
        scores[:, guard_start:] = torch.where(
            pure_sink_mask, scores[:, guard_start:] * damp, scores[:, guard_start:]
        )

    scores = torch.nan_to_num(scores, nan=0.0, posinf=2.0, neginf=0.0).clamp(0.0, 2.0)
    if return_sink_alignment:
        return (scores[0], sink_align[0]) if squeeze_batch else (scores, sink_align)
    return scores[0] if squeeze_batch else scores


def compute_deltas_boundary_scores_per_tool_v2(
    hidden_states: Any,
    tool_spans: Sequence[Tuple[int, int]],
    *,
    sink_direction: Any = None,
    k_sink: int = DEFAULT_K_SINK,
    rank1_weight: float = 0.80,
    sink_suppress_threshold: float = 0.96,
    return_sink_alignment: bool = False,
    med_perp_override: Any = None,
) -> Any:
    """Order-invariant per-segment boundary deltas isolating prefix, each tool span, and suffix.

    Eliminates cross-tool physical boundary leakage at ``sp.tok_start`` and ``e_last`` by
    evaluating ``compute_deltas_boundary_scores_v2`` independently on ``prefix``, each tool
    ``[tok_start, tok_end)``, and ``suffix`` using a fixed prefix-derived ``sink_direction``.
    """
    is_tensor = hasattr(hidden_states, "shape")
    if not is_tensor:
        seq = list(hidden_states)
        n_tok = len(seq)
        if n_tok == 0:
            return ([], []) if return_sink_alignment else []
        ordered = sorted((int(s), int(e)) for s, e in tool_spans if int(e) > int(s))
        if not ordered:
            return compute_deltas_boundary_scores_v2(
                seq,
                sink_direction=sink_direction,
                k_sink=k_sink,
                rank1_weight=rank1_weight,
                sink_suppress_threshold=sink_suppress_threshold,
                return_sink_alignment=return_sink_alignment,
                med_perp_override=med_perp_override,
            )
        s0 = max(0, min(n_tok, ordered[0][0]))
        if sink_direction is None:
            n_init = min(max(1, int(k_sink)), max(1, s0) if s0 > 0 else n_tok)
            dim = len(seq[0])
            sink_dir = [sum(float(seq[i][j]) for i in range(n_init)) / float(n_init) for j in range(dim)]
        else:
            sink_dir = sink_direction
        segments: List[Tuple[int, int]] = []
        cur = 0
        for ts, te in ordered:
            ts_c = max(cur, min(n_tok, ts))
            te_c = max(ts_c, min(n_tok, te))
            if ts_c > cur:
                segments.append((cur, ts_c))
            if te_c > ts_c:
                segments.append((ts_c, te_c))
            cur = te_c
        if cur < n_tok:
            segments.append((cur, n_tok))

        scores_out = [0.0] * n_tok
        align_out = [0.0] * n_tok
        for seg_s, seg_e in segments:
            sc_seg, al_seg = compute_deltas_boundary_scores_v2(
                seq[seg_s:seg_e],
                prev_hidden=None,
                sink_direction=sink_dir,
                k_sink=(k_sink if seg_s == 0 else 0),
                rank1_weight=rank1_weight,
                sink_suppress_threshold=sink_suppress_threshold,
                return_sink_alignment=True,
                med_perp_override=med_perp_override,
            )
            scores_out[seg_s:seg_e] = sc_seg
            align_out[seg_s:seg_e] = al_seg
        return (scores_out, align_out) if return_sink_alignment else scores_out

    import torch

    h = hidden_states.detach().float()
    squeeze_batch = False
    if h.ndim == 2:
        h = h.unsqueeze(0)
        squeeze_batch = True
    elif h.ndim != 3:
        raise ValueError(f"expected 2D (T, D) or 3D (B, T, D) hidden_states, got {tuple(h.shape)}")

    bsz, n_tok, _dim = h.shape
    if n_tok == 0:
        empty = torch.zeros((bsz, 0), dtype=torch.float32, device=h.device)
        return (empty[0], empty[0]) if (return_sink_alignment and squeeze_batch) else (
            (empty, empty) if return_sink_alignment else (empty[0] if squeeze_batch else empty)
        )

    ordered = sorted((int(s), int(e)) for s, e in tool_spans if int(e) > int(s))
    if not ordered:
        return compute_deltas_boundary_scores_v2(
            hidden_states,
            sink_direction=sink_direction,
            k_sink=k_sink,
            rank1_weight=rank1_weight,
            sink_suppress_threshold=sink_suppress_threshold,
            return_sink_alignment=return_sink_alignment,
            med_perp_override=med_perp_override,
        )

    s0 = max(0, min(n_tok, ordered[0][0]))
    if sink_direction is None:
        n_init = min(max(1, int(k_sink)), max(1, s0) if s0 > 0 else n_tok)
        sink_dir = h[:, :n_init, :].mean(dim=1, keepdim=True)
    else:
        sink_dir = sink_direction

    segments = []
    cur = 0
    for ts, te in ordered:
        ts_c = max(cur, min(n_tok, ts))
        te_c = max(ts_c, min(n_tok, te))
        if ts_c > cur:
            segments.append((cur, ts_c))
        if te_c > ts_c:
            segments.append((ts_c, te_c))
        cur = te_c
    if cur < n_tok:
        segments.append((cur, n_tok))

    scores_t = torch.zeros((bsz, n_tok), dtype=torch.float32, device=h.device)
    align_t = torch.zeros((bsz, n_tok), dtype=torch.float32, device=h.device)
    for seg_s, seg_e in segments:
        sc_seg, al_seg = compute_deltas_boundary_scores_v2(
            h[:, seg_s:seg_e, :],
            prev_hidden=None,
            sink_direction=sink_dir,
            k_sink=(k_sink if seg_s == 0 else 0),
            rank1_weight=rank1_weight,
            sink_suppress_threshold=sink_suppress_threshold,
            return_sink_alignment=True,
            med_perp_override=med_perp_override,
        )
        scores_t[:, seg_s:seg_e] = sc_seg
        align_t[:, seg_s:seg_e] = al_seg

    if return_sink_alignment:
        return (scores_t[0], align_t[0]) if squeeze_batch else (scores_t, align_t)
    return scores_t[0] if squeeze_batch else scores_t


def locate_populated_tools_char_span(prompt_text: str) -> Optional[Tuple[int, int, int]]:
    """Locate the actual populated ``<tools>...</tools>`` catalog & system end char offsets.

    Unlike v1 ``prompt_text.find("<tools>")``, which matched the empty boilerplate
    ``"within <tools></tools> XML tags"`` at the top of ``HERMES_SYSTEM``, this helper
    locates the real catalog span immediately preceding ``FORMAT_TAIL_TEXT`` (or the
    longest non-empty ``<tools>...</tools>`` pair inside the leading system block).
    Returns ``None`` whenever ``_prompt_has_tools(prompt_text)`` is false.
    """
    if not _prompt_has_tools(prompt_text):
        return None
    sys_block = _extract_leading_system_block_multifamily(prompt_text)
    if sys_block is None:
        return None

    sys_body_start = prompt_text.find(sys_block)
    if sys_body_start < 0:
        return None
    sys_body_end = sys_body_start + len(sys_block)

    sys_end_c = sys_body_end
    for end_tok in _SYSTEM_END_MARKERS:
        if prompt_text.startswith(end_tok, sys_body_end):
            sys_end_c = sys_body_end + len(end_tok)
            break

    # Fast path: anchor right before FORMAT_TAIL_TEXT marker inside the system block
    fmt_c = prompt_text.find(_FORMAT_MARKER, sys_body_start, sys_body_end)
    if fmt_c >= 0:
        close_c = prompt_text.rfind("</tools>", sys_body_start, fmt_c)
        if close_c >= 0:
            open_c = prompt_text.rfind("<tools>", sys_body_start, close_c)
            if open_c >= 0:
                return open_c, close_c, sys_end_c

    # General multi-tag fallback: scan all non-overlapping <tools>...</tools> pairs inside system turn
    spans: List[Tuple[int, int]] = []
    cur = sys_body_start
    while cur < sys_body_end:
        oc = prompt_text.find("<tools>", cur, sys_body_end)
        if oc < 0:
            break
        cc = prompt_text.find("</tools>", oc + len("<tools>"), sys_body_end)
        if cc < 0:
            break
        spans.append((oc, cc))
        cur = cc + len("</tools>")
    if not spans:
        return None

    non_empty = [sp for sp in spans if prompt_text[sp[0] + len("<tools>") : sp[1]].strip()]
    best_open, best_close = max(non_empty, key=lambda sp: sp[1] - sp[0]) if non_empty else spans[-1]
    return best_open, best_close, sys_end_c


def _extract_compressed_tool_anchors(
    prompt_text: str,
    open_tools_c: int,
    close_tools_c: int,
    tok_at: Any,
    *,
    sink_end: int,
    n_tok: int,
    open_tools_t: int,
    close_tools_t: int,
    canonical_tool_order: bool = False,
) -> List[int]:
    """Extract 1 concise token anchor per unique tool name (dropping redundant JSON wrapper pins)."""
    tools_sub = prompt_text[open_tools_c:close_tools_c]
    seen_names: set[str] = set()
    named_anchors: List[Tuple[str, int]] = []
    for match in _TOOL_NAME_VALUE_RE.finditer(tools_sub):
        tname = match.group(1)
        if tname in seen_names:
            continue
        seen_names.add(tname)
        name_c = open_tools_c + match.start(1)
        tok_idx = int(tok_at(name_c))
        if sink_end <= tok_idx < n_tok:
            named_anchors.append((tname, tok_idx))

    if canonical_tool_order and named_anchors:
        named_anchors.sort(key=lambda item: (item[0], item[1]))
    anchors = [tok_idx for _nm, tok_idx in named_anchors]

    if not anchors and close_tools_t > open_tools_t:
        span_lo = max(sink_end, open_tools_t)
        span_hi = min(n_tok, close_tools_t)
        step = max(1, (span_hi - span_lo) // 12)
        anchors = list(range(span_lo, span_hi, step))
    return anchors


def locate_cd47_structural_anchors_v2(
    input_ids: Sequence[int],
    tokenizer: Any,
    prompt_text: str,
    *,
    budget_B: int = 512,
    max_pin_tokens: Optional[int] = None,
    k_sink: int = DEFAULT_K_SINK,
    tail_tokens: Optional[int] = None,
    return_details: bool = False,
    canonical_tool_order: bool = False,
) -> Any:
    """Clean-room v2 CD47 structural anchor locator with un-truncated ``FORMAT_TAIL_TEXT``.

    Priority order inside strict ``cap <= 25% B`` (or ``max_pin_tokens``):
    1. **Priority 1:** Full ``close_tools_t .. sys_end_t`` (``</tools>`` + ``FORMAT_TAIL_TEXT``
       including complete ``<tool_call>`` JSON exemplar + system turn end) with ZERO truncation,
       followed by ``<tools>`` opening marker (2 tokens) if room remains.
    2. **Priority 2:** User query span ONLY when it lies outside the recency tail window
       (preventing wasted pins on trailing queries already preserved by ``tail_tokens``).
    3. **Priority 3:** Compressed unique tool-name anchors evenly distributed across the
       remaining ``cap`` budget (skipping redundant ``{"type": "function"}`` wrapper pins).
    """
    n_tok = len(input_ids)
    empty_details = {
        "gated": False,
        "cap": 0,
        "pinned_count": 0,
        "format_tail_pinned_full": False,
        "format_tail_span_len": 0,
        "compressed_sig_count": 0,
    }
    if n_tok <= 0 or int(budget_B) <= 0:
        return ((), empty_details) if return_details else ()

    char_span = locate_populated_tools_char_span(prompt_text)
    if char_span is None:
        return ((), empty_details) if return_details else ()

    sink_end = max(0, min(int(k_sink), n_tok))
    strict_cap = int(budget_B) // 4
    if max_pin_tokens is not None:
        cap = min(max(0, int(max_pin_tokens)), max(0, int(budget_B) - sink_end))
    else:
        cap = min(strict_cap, max(0, int(budget_B) - sink_end))
    if cap <= 0:
        return ((), empty_details) if return_details else ()

    open_tools_c, close_tools_c, sys_end_c = char_span
    offsets, tok_ends = _cached_offsets_and_ends(prompt_text, n_tok, tokenizer)

    def _tok_at(cpos: int) -> int:
        if len(offsets) == n_tok and n_tok > 0:
            if cpos <= 0:
                return 0
            idx = bisect_right(tok_ends, cpos)
            if idx < n_tok and offsets[idx][0] <= cpos < offsets[idx][1]:
                return idx
        return _char_pos_to_token_idx(cpos, offsets, prompt_text, tokenizer, n_tok)

    open_tools_t = _tok_at(open_tools_c)
    close_tools_t = _tok_at(close_tools_c)
    sys_end_t = _tok_at(min(len(prompt_text) - 1, max(close_tools_c, sys_end_c - 1)))

    selected: List[int] = []
    seen = set(range(sink_end))

    def _add_idx(pos: int) -> bool:
        if len(selected) >= cap:
            return False
        if sink_end <= pos < n_tok and pos not in seen:
            seen.add(pos)
            selected.append(pos)
        return len(selected) < cap

    # Priority 1: ENTIRE close_tools_t .. sys_end_t FORMAT_TAIL_TEXT span (0 truncation)
    tail_span = list(range(max(sink_end, close_tools_t), min(n_tok, sys_end_t + 1)))
    if len(tail_span) <= cap:
        p1_targets = tail_span
    else:
        # Tight budget fallback (e.g. B < 512): preserve the trailing <tool_call> JSON exemplar
        # while reserving a bounded quota for Priority 1b/2/3 (<tools>, query, tool-name pins).
        reserve_non_fmt = min(max(1, cap // 4), max(0, cap - 1))
        p1_cap = max(1, cap - reserve_non_fmt)
        p1_targets = tail_span[-p1_cap:]
    for pos in p1_targets:
        if not _add_idx(pos):
            break
    format_tail_pinned_full = all((p < sink_end or p in seen) for p in tail_span) and bool(tail_span)

    # Priority 1b: <tools> opening tag boundary (up to 2 tokens)
    if len(selected) < cap:
        for pos in range(max(sink_end, open_tools_t), min(n_tok, close_tools_t, open_tools_t + 2)):
            if not _add_idx(pos):
                break

    # Priority 2: User query anchor ONLY if outside guaranteed recency tail
    default_tail = max(1, min(n_tok - sink_end, max(64, int(budget_B) // 2)))
    eff_tail = default_tail if tail_tokens is None else max(0, int(tail_tokens))
    tail_start_est = max(sink_end, n_tok - eff_tail)

    q_start_c, q_end_c = _locate_user_query_char_span(prompt_text)
    q_start_t = _tok_at(q_start_c)
    q_end_t = _tok_at(min(len(prompt_text) - 1, max(q_start_c, q_end_c - 1)))
    if len(selected) < cap and q_start_t < tail_start_est:
        q_max = 8 if cap < 96 else 16
        q_quota = min(q_max, cap - len(selected))
        for pos in range(max(sink_end, q_start_t), min(n_tok, q_end_t + 1, q_start_t + q_quota)):
            if not _add_idx(pos):
                break

    # Priority 3: Compressed distractor signatures across remaining cap slots
    comp_sig_count = 0
    rem = cap - len(selected)
    if rem > 0:
        sig_anchors = _extract_compressed_tool_anchors(
            prompt_text,
            open_tools_c,
            close_tools_c,
            _tok_at,
            sink_end=sink_end,
            n_tok=n_tok,
            open_tools_t=open_tools_t,
            close_tools_t=close_tools_t,
            canonical_tool_order=canonical_tool_order,
        )
        # Filter already seen
        avail_sigs = [s for s in sig_anchors if s not in seen]
        if avail_sigs:
            if len(avail_sigs) <= rem:
                # Spread any remaining extra slots as +1 follow-up token per tool name
                k_per = min(2, rem // len(avail_sigs))
                for st in avail_sigs:
                    for off in range(k_per):
                        if _add_idx(st + off):
                            pass
                        comp_sig_count += 1
                        if len(selected) >= cap:
                            break
                    if len(selected) >= cap:
                        break
            else:
                # Compress across tools evenly using deterministic stride
                picks = [
                    avail_sigs[(i * len(avail_sigs)) // rem]
                    for i in range(rem)
                ]
                for st in picks:
                    if st not in seen:
                        comp_sig_count += 1
                    if not _add_idx(st):
                        break

    out_tuple = tuple(sorted(selected[:cap]))
    if not return_details:
        return out_tuple

    details = {
        "gated": True,
        "cap": int(cap),
        "pinned_count": len(out_tuple),
        "open_tools_t": int(open_tools_t),
        "close_tools_t": int(close_tools_t),
        "sys_end_t": int(sys_end_t),
        "format_tail_span_len": len(tail_span),
        "format_tail_pinned_full": bool(format_tail_pinned_full),
        "compressed_sig_count": int(comp_sig_count),
        "format_tail_text_present_in_prompt": bool(FORMAT_TAIL_TEXT in prompt_text),
    }
    return out_tuple, details


def select_kv_indices_budget_v2(
    seq_len: int,
    budget_B: int,
    *,
    policy: str,
    k_sink: int = DEFAULT_K_SINK,
    cd47_anchors: Sequence[int] = (),
    pinned_random: Sequence[int] = (),
    deltas_scores: Optional[Sequence[float]] = None,
    sink_guard_indices: Sequence[int] = (),
    rank1_guard_cap: int = 4,
    tail_tokens: Optional[int] = None,
    seed: int = 20261125,
) -> KeepPlan:
    """Exact matched-budget KV selection (``== budget_B``) for ``deltas_cd47_v2`` & baselines."""
    if policy not in HYBRID_EVICT_POLICIES_V2:
        raise ValueError(
            f"unsupported policy {policy!r}; expected one of {HYBRID_EVICT_POLICIES_V2}"
        )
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

    # Delegate non-v2 baseline policies identically where semantics match
    if policy in ("random_attention_null", "cd47_only", "deltas_only", "deltas_cd47_v1"):
        from . import deltas_cd47 as v1

        v1_pol = "deltas_cd47" if policy == "deltas_cd47_v1" else policy
        return v1.select_kv_indices_budget(
            seq_len,
            budget_B,
            policy=v1_pol,
            k_sink=k_sink,
            cd47_anchors=cd47_anchors,
            pinned_random=pinned_random,
            deltas_scores=deltas_scores,
            tail_tokens=tail_tokens,
            seed=seed,
        )

    # policy == "deltas_cd47_v2"
    sink_end = min(k_sink, seq_len, budget_B)
    kept_mask = bytearray(seq_len)
    for pos in range(sink_end):
        kept_mask[pos] = 1
    mand_count = sink_end

    max_cd47 = max(0, min(budget_B // 4, budget_B - sink_end))
    prot_cd47 = sorted({int(i) for i in cd47_anchors if sink_end <= int(i) < seq_len})[:max_cd47]
    for pos in prot_cd47:
        if not kept_mask[pos]:
            kept_mask[pos] = 1
            mand_count += 1

    # Bounded SinkState rank-1 attention guard slots (only outside mandatory & within rank1_guard_cap)
    rem_for_guard = max(0, min(int(rank1_guard_cap), budget_B - mand_count - max(1, min(seq_len - sink_end, max(64, budget_B // 2)))))
    guard_picks = sorted(
        {int(i) for i in sink_guard_indices if sink_end <= int(i) < seq_len and not kept_mask[int(i)]}
    )[:rem_for_guard]
    for pos in guard_picks:
        kept_mask[pos] = 1
        mand_count += 1

    default_tail = max(1, min(seq_len - sink_end, max(64, budget_B // 2)))
    req_tail = default_tail if tail_tokens is None else max(0, int(tail_tokens))
    rem_after_mand = max(0, budget_B - mand_count)
    want_tail = min(req_tail, rem_after_mand)

    tail_kept_count = 0
    for pos in range(seq_len - 1, sink_end - 1, -1):
        if tail_kept_count >= want_tail:
            break
        if not kept_mask[pos]:
            kept_mask[pos] = 1
            tail_kept_count += 1

    n_deltas = max(0, budget_B - mand_count - tail_kept_count)
    if deltas_scores is None:
        score_vec = [0.0] * seq_len
    elif hasattr(deltas_scores, "detach"):
        raw_list = deltas_scores.detach().float().reshape(-1).tolist()
        isf = math.isfinite
        score_vec = [x if isf(x) else 0.0 for x in raw_list]
    else:
        isf = math.isfinite
        score_vec = [float(x) if isf(float(x)) else 0.0 for x in deltas_scores]
    if len(score_vec) < seq_len:
        score_vec.extend([0.0] * (seq_len - len(score_vec)))

    deltas_count = 0
    if n_deltas > 0:
        candidates = [pos for pos in range(sink_end, seq_len) if not kept_mask[pos]]
        candidates.sort(key=lambda pos: (-score_vec[pos], -pos))
        for pos in candidates[:n_deltas]:
            kept_mask[pos] = 1
            deltas_count += 1

    total_kept = mand_count + tail_kept_count + deltas_count
    if total_kept < budget_B:
        for pos in range(seq_len - 1, -1, -1):
            if not kept_mask[pos]:
                kept_mask[pos] = 1
                total_kept += 1
                if total_kept == budget_B:
                    break

    indices = tuple(pos for pos, flag in enumerate(kept_mask) if flag)
    return KeepPlan(
        indices=indices,
        kept=len(indices),
        dropped=seq_len - len(indices),
        budget=budget_B,
        k_sink=k_sink,
        window=None,
        tail_kept=tail_kept_count,
        protected_kept=len(prot_cd47) + len(guard_picks) + deltas_count,
        edge=(len(indices) != budget_B),
        reason="deltas_cd47_v2",
    )


def _resolve_local_model_dir(name: str) -> Path:
    env_root = os.environ.get("JUFO_MODELS_ROOT", "").strip()
    if env_root:
        return Path(env_root) / name
    return Path(__file__).resolve().parents[3] / "models" / name


def _selftest() -> int:
    """Pure-CPU selftest verifying full FORMAT_TAIL_TEXT retention, cap invariance, Reader weights & SinkState guard."""
    import torch
    from transformers import AutoTokenizer

    repo = Path(__file__).resolve().parents[3]
    b2_tools_list = json.loads((repo / "data" / "gold" / "p8_tools_b2.json").read_text(encoding="utf-8"))["tools"]
    b2_items = [
        json.loads(line)
        for line in (repo / "data" / "gold" / "p8_items_b2_120.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tool_by_name = {t["name"]: t for t in b2_tools_list}

    from ..prompts import INSTR_HERMES, HERMES_SYSTEM, hermes_tools_block, tool_base_text, typed_hints_for

    # 1. Verify full FORMAT_TAIL_TEXT retention (0 truncation) + exact cap invariance on Qwen3.5-4B & Granite-4.0-H-Micro
    tok_results: Dict[str, dict] = {}
    for ckpt_name, enable_think in (("Qwen3.5-4B", False), ("granite-4.0-h-micro", None)):
        mdir = _resolve_local_model_dir(ckpt_name)
        assert mdir.is_dir(), f"missing model dir {mdir}"
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)

        checked = 0
        for item in b2_items[:6]:
            window = [tool_by_name[n] for n in item["ordered_tools"]]
            gold = tool_by_name[item["gold_tool"]]
            sys_txt = HERMES_SYSTEM.replace("__TOOLS__", hermes_tools_block(window))
            instr = INSTR_HERMES["EN"].format(name=gold["name"], hints=typed_hints_for(gold))
            blocks = [tool_base_text(t, "EN") for t in window]
            filler: List[str] = []
            idx = 0
            while True:
                msgs = [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": "\n".join(filler + [instr])},
                ]
                kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
                if enable_think is not None:
                    kw["enable_thinking"] = enable_think
                ptxt = tok.apply_chat_template(msgs, **kw)
                pids = tok(ptxt, add_special_tokens=False)["input_ids"]
                if len(pids) >= 2048 or len(filler) >= 400:
                    break
                filler.append(blocks[idx % len(blocks)])
                idx += 1

            anchors, details = locate_cd47_structural_anchors_v2(
                pids, tok, ptxt, budget_B=512, k_sink=4, return_details=True
            )
            assert details["gated"] is True
            assert details["format_tail_pinned_full"] is True, f"{ckpt_name} truncated FORMAT_TAIL_TEXT: {details}"
            assert 1 <= len(anchors) <= 128, f"{ckpt_name} cap violated: {len(anchors)}"
            assert all(4 <= a < len(pids) for a in anchors)
            assert len(set(anchors)) == len(anchors) and list(anchors) == sorted(anchors)

            # Decode strictly the pinned Priority-1 FORMAT_TAIL_TEXT subset and confirm zero truncation of <tool_call> JSON exemplar
            pinned_tail_ids = [
                pids[p] for p in anchors if details["close_tools_t"] <= p <= details["sys_end_t"]
            ]
            decoded_tail = tok.decode(pinned_tail_ids, skip_special_tokens=False)
            assert FORMAT_TAIL_TEXT in decoded_tail, f"{ckpt_name} missing full FORMAT_TAIL_TEXT in pinned tokens"
            assert '<tool_call>\n{"arguments": <args-dict>, "name": <function-name>}\n</tool_call>' in decoded_tail

            # Verify select_kv_indices_budget_v2 keeps exact B=512 AND preserves every single FORMAT_TAIL_TEXT token
            plan = select_kv_indices_budget_v2(
                len(pids),
                512,
                policy="deltas_cd47_v2",
                k_sink=4,
                cd47_anchors=anchors,
                deltas_scores=[float(i % 19) / 19.0 for i in range(len(pids))],
            )
            assert plan.kept == 512 and len(plan.indices) == 512 and len(set(plan.indices)) == 512
            assert set(anchors).issubset(set(plan.indices))
            checked += 1

        # Verify diagnostic prose containing <tools>...</tools> mid-text gets ZERO pins
        diag_prose = "Paper Section 2 mentions <tools>\n{}\n</tools> and <tool_call> in prose."
        assert locate_populated_tools_char_span(diag_prose) is None
        assert locate_cd47_structural_anchors_v2([1] * 256, tok, diag_prose, budget_B=512) == ()

        tok_results[ckpt_name] = {"items_checked": checked, "full_format_tail_retained": True, "zero_truncation": True}

    # 2. Verify 0.6-depth Reader weighting peaks near 0.6 on both Qwen3.5-4B & Granite-4.0-H-Micro
    q_weights = compute_reader_depth_weights([3, 7, 11, 15, 19, 23, 27, 31], 32)
    assert abs(sum(q_weights.values()) - 1.0) < 1e-6
    assert max(q_weights, key=q_weights.get) == 19, f"expected L19 peak for 0.6*32, got {q_weights}"
    g_weights = compute_reader_depth_weights([5, 15, 25, 35], 40)
    assert abs(sum(g_weights.values()) - 1.0) < 1e-6
    assert max(g_weights, key=g_weights.get) == 25, f"expected L25 peak for 0.6*40, got {g_weights}"

    # 3. Verify SinkState rank-1 deflation uncovers orthogonal semantic jump masked by large sink bias
    torch.manual_seed(42)
    h = torch.zeros(1, 12, 16)
    h[:, :, 0] = 20.0  # massive rank-1 sink bias across all positions
    h[:, 4:6, 1] = 1.0  # tool/segment A orthogonal subspace
    h[:, 6:, 2] = 1.0   # sharp orthogonal boundary jump at t=6!
    raw = compute_deltas_boundary_scores(h)[0]
    v2_sc = compute_deltas_boundary_scores_v2(h, k_sink=4)[0]
    assert float(v2_sc[6]) > float(raw[6]) * 50.0 and float(v2_sc[6]) > 0.7, (raw[6], v2_sc[6])
    # Also verify pure-sink spike past k_sink (zero orthogonal content) is damped
    h_spike = h.clone()
    h_spike[:, 9, :] = 0.0
    h_spike[:, 9, 0] = 50.0
    v2_sp, aligns = compute_deltas_boundary_scores_v2(h_spike, k_sink=4, return_sink_alignment=True)
    assert float(aligns[0, 9]) > 0.99 and float(v2_sp[0, 9]) < 0.05

    print(json.dumps({
        "deltas_cd47_v2_selftest": "PASS",
        "tokenizers": tok_results,
        "qwen35_peak_layer": 19,
        "granite4_peak_layer": 25,
        "sinkstate_jump_gain": round(float(v2_sc[6] / raw[6].clamp_min(1e-6)), 2),
    }, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="H1-DeltaS-CD47 v2 policy & pure-CPU selftest")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU tokenizer & invariant selftest")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return _selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
