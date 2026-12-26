"""Poisson-Witness Horvitz-Thompson Omission Certifier & RefineKV Block Scorer (P1-1a).

Pure Python standard-library core (ZERO top-level ``torch`` or ``numpy`` imports)
with optional lazy PyTorch helpers for batched tensor evaluation on CPU/GPU.

Implements:
1. ``PoissonWitnessPager`` (``arXiv:2607.21475``):
   - Deterministically retains mandatory ``Tool-Atomic`` / ``cd47`` / ``sink``
     anchors with exact inclusion probability ``p_i = 1.0``.
   - Over non-core evicted tail tokens, draws a deterministic seed-pinned
     Poisson/Horvitz-Thompson witness subset (``witness_rate`` in ``(0, 0.2]``,
     storing ``1`` scalar inclusion probability ``p_i`` per sampled witness token).
   - Computes the unbiased Horvitz-Thompson tail mass estimator ``eta_ht`` and
     an Empirical Bernstein (plus Hoeffding comparison) certified upper bound
     ``eta_cert`` (``alpha=0.05``) that avoids deterministic ``1.00`` saturation
     on realistic sparse attention tails.
2. ``RefineKVBlockScorer`` (``arXiv:2611.28171``):
   - Scores KV pages using query-adaptive ``page_importance * cluster_distortion``
     (from ``rho_c`` / ``delta_perp``) for Copy-on-Write (CoW) page reopen
     escalation under a fixed page-open cap.
3. ``compute_roc_auc(scores, labels)``:
   - Pure-Python tie-aware rank-based ROC-AUC helper.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PoissonSamplePlan",
    "PoissonOmissionEstimate",
    "PoissonWitnessPager",
    "RefineKVPageScore",
    "RefineKVBlockScorer",
    "compute_roc_auc",
    "run_selftest",
    "main",
]


def _require_finite_float(val: Any, name: str = "value") -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be finite float, got bool")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _splitmix64_step(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _token_prf_u01(seed: int, layer_idx: int, tok_idx: int) -> float:
    """Stateless, order-invariant PRF returning ``u in (0, 1)``."""
    h = _splitmix64_step(int(seed) ^ 0x517CC1B727220A95)
    h = _splitmix64_step(h ^ (int(layer_idx) * 0x9E3779B185EBCA87))
    h = _splitmix64_step(h ^ (int(tok_idx) * 0xC2B2AE3D27D4EB4F))
    return (float(h >> 11) + 0.5) / float(1 << 53)


def compute_roc_auc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Tie-aware rank-based ROC-AUC in pure Python (returns ``None`` if single-class)."""
    if len(scores) != len(labels):
        raise ValueError(f"scores length {len(scores)} != labels length {len(labels)}")
    pairs = [(_require_finite_float(s, "score"), 1 if bool(y) else 0) for s, y in zip(scores, labels)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u_stat = rank_sum_pos - (float(n_pos * (n_pos + 1)) / 2.0)
    return round(u_stat / float(n_pos * n_neg), 6)


@dataclass(frozen=True)
class PoissonSamplePlan:
    """Deterministic anchor + Poisson witness sampling plan for one KV layer."""

    seq_len: int
    layer_idx: int
    seed: int
    witness_rate: float
    mandatory_indices: Tuple[int, ...]
    kept_core_indices: Tuple[int, ...]
    tail_indices: Tuple[int, ...]
    witness_indices: Tuple[int, ...]
    witness_probs: Dict[int, float]
    all_kept_indices: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "layer_idx": self.layer_idx,
            "seed": self.seed,
            "witness_rate": self.witness_rate,
            "n_mandatory": len(self.mandatory_indices),
            "n_kept_core": len(self.kept_core_indices),
            "n_tail": len(self.tail_indices),
            "n_witness": len(self.witness_indices),
            "n_total_retained": len(self.all_kept_indices),
            "witness_probs": {str(k): v for k, v in sorted(self.witness_probs.items())},
        }


@dataclass(frozen=True)
class PoissonOmissionEstimate:
    """Horvitz-Thompson tail mass estimate and Empirical Bernstein certificate."""

    eta_ht: float
    eta_cert: float
    eta_hoeffding: float
    var_ht: float
    var_eb: float
    radius_eb: float
    radius_hoeffding: float
    max_term_bound: float
    alpha: float
    n_kept: int
    n_witness: int
    n_tail: int
    saturated: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PoissonWitnessPager:
    """Poisson/Horvitz-Thompson witness sampler & Empirical Bernstein certifier."""

    def __init__(
        self,
        witness_rate: float = 0.10,
        *,
        alpha: float = 0.05,
        seed: int = 20261206,
    ) -> None:
        wr = _require_finite_float(witness_rate, "witness_rate")
        if not (0.0 < wr <= 0.2):
            raise ValueError(f"witness_rate must be in (0, 0.2], got {wr}")
        al = _require_finite_float(alpha, "alpha")
        if not (0.0 < al < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {al}")
        self.witness_rate = wr
        self.alpha = al
        self.seed = int(seed)

    def sample_witnesses(
        self,
        seq_len: int,
        *,
        mandatory_indices: Sequence[int] = (),
        kept_core_indices: Sequence[int] = (),
        tail_indices: Optional[Sequence[int]] = None,
        layer_idx: int = 0,
        item_seed: Optional[int] = None,
        per_token_rates: Optional[Mapping[int, float]] = None,
    ) -> PoissonSamplePlan:
        """Keep mandatory/core anchors (``p=1.0``) and draw Poisson witnesses from tail."""
        n = int(seq_len)
        if n < 0:
            raise ValueError(f"seq_len must be >= 0, got {n}")
        eff_seed = self.seed if item_seed is None else int(item_seed)

        mand_set = sorted({int(i) for i in mandatory_indices if 0 <= int(i) < n})
        mand_s = set(mand_set)
        core_set = sorted({int(i) for i in kept_core_indices if 0 <= int(i) < n and int(i) not in mand_s})
        all_core_s = mand_s | set(core_set)

        if tail_indices is None:
            cand_tail = [i for i in range(n) if i not in all_core_s]
        else:
            cand_tail = sorted({int(i) for i in tail_indices if 0 <= int(i) < n and int(i) not in all_core_s})

        witness_idx: List[int] = []
        witness_probs: Dict[int, float] = {}
        for tok in cand_tail:
            if per_token_rates is not None and tok in per_token_rates:
                p_i = _require_finite_float(per_token_rates[tok], f"rate[{tok}]")
                p_i = min(0.2, max(1e-6, p_i))
            else:
                p_i = self.witness_rate
            u = _token_prf_u01(eff_seed, int(layer_idx), tok)
            if u < p_i:
                witness_idx.append(tok)
                witness_probs[tok] = float(p_i)

        all_kept = tuple(sorted(all_core_s | set(witness_idx)))
        return PoissonSamplePlan(
            seq_len=n,
            layer_idx=int(layer_idx),
            seed=eff_seed,
            witness_rate=self.witness_rate,
            mandatory_indices=tuple(mand_set),
            kept_core_indices=tuple(core_set),
            tail_indices=tuple(cand_tail),
            witness_indices=tuple(witness_idx),
            witness_probs=witness_probs,
            all_kept_indices=all_kept,
        )

    def certify_tail_mass(
        self,
        kept_weights: Sequence[float],
        witness_weights: Sequence[float],
        witness_probs: Sequence[float],
        *,
        n_tail: Optional[int] = None,
        max_tail_weight: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> PoissonOmissionEstimate:
        """Compute unbiased HT tail mass ``eta_ht`` and Empirical Bernstein ``eta_cert``."""
        if len(witness_weights) != len(witness_probs):
            raise ValueError(
                f"witness_weights ({len(witness_weights)}) != witness_probs ({len(witness_probs)})"
            )
        al = self.alpha if alpha is None else _require_finite_float(alpha, "alpha")
        if not (0.0 < al < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {al}")

        k_vals = [_require_finite_float(w, "kept_weight") for w in kept_weights]
        if any(w < -1e-12 for w in k_vals):
            raise ValueError("kept_weights must be non-negative")

        w_vals: List[float] = []
        p_vals: List[float] = []
        for raw_w, raw_p in zip(witness_weights, witness_probs):
            w = _require_finite_float(raw_w, "witness_weight")
            p = _require_finite_float(raw_p, "witness_prob")
            if w < -1e-12:
                raise ValueError(f"witness_weight must be non-negative, got {w}")
            if not (0.0 < p <= 1.0):
                raise ValueError(f"witness_prob must be in (0, 1], got {p}")
            w_vals.append(max(0.0, w))
            p_vals.append(p)

        if n_tail is not None:
            m_tail = max(len(w_vals), int(n_tail))
        elif p_vals:
            m_tail = max(len(w_vals), int(round(sum(1.0 / p for p in p_vals))))
        else:
            m_tail = 0

        if m_tail == 0:
            return PoissonOmissionEstimate(
                eta_ht=0.0,
                eta_cert=0.0,
                eta_hoeffding=0.0,
                var_ht=0.0,
                var_eb=0.0,
                radius_eb=0.0,
                radius_hoeffding=0.0,
                max_term_bound=0.0,
                alpha=al,
                n_kept=len(k_vals),
                n_witness=0,
                n_tail=0,
                saturated=False,
            )

        log_two_over_alpha = math.log(2.0 / al)
        log_one_over_alpha = math.log(1.0 / al)

        if not w_vals:
            # Zero witness hits out of m_tail Bernoulli(witness_rate) trials.
            if max_tail_weight is not None:
                mw = max(0.0, _require_finite_float(max_tail_weight, "max_tail_weight"))
                b_y = mw / self.witness_rate
                rad_eb = (7.0 / 3.0) * (float(m_tail) / float(max(1, m_tail - 1))) * b_y * log_two_over_alpha
                rad_eb = max(rad_eb, mw * (log_one_over_alpha / self.witness_rate))
                rad_hoeff = b_y * math.sqrt(0.5 * float(m_tail) * log_one_over_alpha)
            else:
                b_y = 0.0
                rad_eb = log_one_over_alpha / max(1.0, float(m_tail) * self.witness_rate)
                rad_hoeff = 1.0
            eta_cert = min(1.0, max(0.0, rad_eb))
            eta_hoeff = min(1.0, max(0.0, rad_hoeff))
            return PoissonOmissionEstimate(
                eta_ht=0.0,
                eta_cert=eta_cert,
                eta_hoeffding=eta_hoeff,
                var_ht=0.0,
                var_eb=0.0,
                radius_eb=rad_eb,
                radius_hoeffding=rad_hoeff,
                max_term_bound=b_y,
                alpha=al,
                n_kept=len(k_vals),
                n_witness=0,
                n_tail=m_tail,
                saturated=(eta_cert >= 1.0 - 1e-12),
            )

        y_vals = [w / p for w, p in zip(w_vals, p_vals)]
        eta_ht = sum(y_vals)
        var_ht = sum(((1.0 - p) / (p * p)) * (w * w) for w, p in zip(w_vals, p_vals))
        sum_y_sq = sum(y * y for y in y_vals)
        if m_tail > 1:
            var_eb = (float(m_tail) / float(m_tail - 1)) * max(0.0, sum_y_sq - (eta_ht * eta_ht) / float(m_tail))
        else:
            var_eb = var_ht
        var_eff = max(var_ht, var_eb)

        y_obs_max = max(y_vals)
        p_min = min(p_vals)
        if max_tail_weight is not None:
            mw = max(0.0, _require_finite_float(max_tail_weight, "max_tail_weight"))
            b_y = max(y_obs_max, mw / p_min)
        else:
            b_y = y_obs_max

        scale_m = float(m_tail) / float(max(1, m_tail - 1))
        rad_eb = math.sqrt(2.0 * var_eff * log_two_over_alpha) + (7.0 / 3.0) * scale_m * b_y * log_two_over_alpha
        if rad_eb == 0.0:
            # All sampled witnesses had zero weight; include Poisson zero-hit floor.
            rad_eb = log_one_over_alpha / max(1.0, float(m_tail) * self.witness_rate)
        rad_hoeff = b_y * math.sqrt(0.5 * float(m_tail) * log_one_over_alpha)

        eta_cert = min(1.0, max(0.0, eta_ht + rad_eb))
        eta_hoeff = min(1.0, max(0.0, eta_ht + rad_hoeff))
        return PoissonOmissionEstimate(
            eta_ht=float(eta_ht),
            eta_cert=float(eta_cert),
            eta_hoeffding=float(eta_hoeff),
            var_ht=float(var_ht),
            var_eb=float(var_eb),
            radius_eb=float(rad_eb),
            radius_hoeffding=float(rad_hoeff),
            max_term_bound=float(b_y),
            alpha=al,
            n_kept=len(k_vals),
            n_witness=len(w_vals),
            n_tail=m_tail,
            saturated=(eta_cert >= 1.0 - 1e-12),
        )

    def certify_tail_mass_from_logits(
        self,
        kept_logits: Sequence[float],
        witness_logits: Sequence[float],
        witness_probs: Sequence[float],
        *,
        n_tail: Optional[int] = None,
        max_tail_logit: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> PoissonOmissionEstimate:
        """Compute HT tail mass & Bernstein bound from raw unnormalized attention logits."""
        k_logs = [_require_finite_float(x, "kept_logit") for x in kept_logits]
        w_logs = [_require_finite_float(x, "witness_logit") for x in witness_logits]
        p_vals = [_require_finite_float(p, "witness_prob") for p in witness_probs]
        if len(w_logs) != len(p_vals):
            raise ValueError("witness_logits and witness_probs length mismatch")

        all_l = k_logs + w_logs
        if max_tail_logit is not None:
            all_l.append(_require_finite_float(max_tail_logit, "max_tail_logit"))
        if not all_l:
            return self.certify_tail_mass((), (), (), n_tail=n_tail, alpha=alpha)

        m_ref = max(all_l)
        exp_k = [math.exp(x - m_ref) for x in k_logs]
        exp_w = [math.exp(x - m_ref) for x in w_logs]
        z_kept = sum(exp_k)
        z_tail_ht = sum(ew / p for ew, p in zip(exp_w, p_vals)) if exp_w else 0.0
        z_total = z_kept + z_tail_ht
        if z_total <= 0.0:
            return self.certify_tail_mass((), (), (), n_tail=n_tail, alpha=alpha)

        inv_z = 1.0 / z_total
        kept_w = [ek * inv_z for ek in exp_k]
        wit_w = [ew * inv_z for ew in exp_w]
        max_tw = (
            math.exp(_require_finite_float(max_tail_logit, "max_tail_logit") - m_ref) * inv_z
            if max_tail_logit is not None
            else None
        )
        return self.certify_tail_mass(
            kept_w,
            wit_w,
            p_vals,
            n_tail=n_tail,
            max_tail_weight=max_tw,
            alpha=alpha,
        )

    def certify_heads_from_logits_torch(
        self,
        kept_logits: Any,
        witness_logits: Any,
        witness_probs: Sequence[float],
        *,
        n_tail: int,
        max_tail_logits: Optional[Any] = None,
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Lazy-torch multi-head wrapper returning per-head ``eta_ht`` / ``eta_cert`` + ``p90``."""
        import torch

        kl = kept_logits.detach().to(dtype=torch.float64)
        wl = witness_logits.detach().to(dtype=torch.float64)
        if kl.ndim != 2 or wl.ndim != 2 or kl.shape[0] != wl.shape[0]:
            raise ValueError(
                f"Expected 2D [H, N] tensors with matching head count, got {tuple(kl.shape)} and {tuple(wl.shape)}"
            )
        n_h = int(kl.shape[0])
        p_list = [float(p) for p in witness_probs]

        per_head_ht: List[float] = []
        per_head_cert: List[float] = []
        per_head_hoeff: List[float] = []
        for h in range(n_h):
            mt = float(max_tail_logits[h].item()) if max_tail_logits is not None else None
            est = self.certify_tail_mass_from_logits(
                kl[h].tolist(),
                wl[h].tolist(),
                p_list,
                n_tail=n_tail,
                max_tail_logit=mt,
                alpha=alpha,
            )
            per_head_ht.append(est.eta_ht)
            per_head_cert.append(est.eta_cert)
            per_head_hoeff.append(est.eta_hoeffding)

        def _p90(vals: Sequence[float]) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            pos = 0.90 * float(len(s) - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            frac = pos - float(lo)
            return float(s[lo]) * (1.0 - frac) + float(s[hi]) * frac

        return {
            "per_head_eta_ht": per_head_ht,
            "per_head_eta_cert": per_head_cert,
            "per_head_eta_hoeffding": per_head_hoeff,
            "eta_ht_mean": sum(per_head_ht) / max(1, n_h),
            "eta_ht_p90": _p90(per_head_ht),
            "eta_cert_mean": sum(per_head_cert) / max(1, n_h),
            "eta_cert_p90": _p90(per_head_cert),
            "eta_cert_max": max(per_head_cert, default=0.0),
            "eta_hoeffding_p90": _p90(per_head_hoeff),
        }


@dataclass(frozen=True)
class RefineKVPageScore:
    """Query-adaptive ``page_importance * cluster_distortion`` score for one KV page."""

    page_id: int
    page_importance: float
    cluster_distortion: float
    rho_c: float
    delta_perp: float
    score: float


class RefineKVBlockScorer:
    """RefineKV (``arXiv:2611.28171``) query-adaptive block scorer for CoW page reopening."""

    def __init__(
        self,
        *,
        max_reopen_pages: int = 2,
        distortion_mode: str = "sum",
        eps: float = 1e-12,
    ) -> None:
        mr = int(max_reopen_pages)
        if mr < 0:
            raise ValueError(f"max_reopen_pages must be >= 0, got {mr}")
        if distortion_mode not in ("sum", "delta_perp", "rho_c", "product"):
            raise ValueError(
                f"Unsupported distortion_mode={distortion_mode!r}; expected sum/delta_perp/rho_c/product"
            )
        self.max_reopen_pages = mr
        self.distortion_mode = distortion_mode
        self.eps = _require_finite_float(eps, "eps")

    def combine_distortion(self, *, rho_c: float = 0.0, delta_perp: float = 0.0) -> float:
        rc = max(0.0, _require_finite_float(rho_c, "rho_c"))
        dp = max(0.0, _require_finite_float(delta_perp, "delta_perp"))
        if self.distortion_mode == "delta_perp":
            return dp
        if self.distortion_mode == "rho_c":
            return rc
        if self.distortion_mode == "product":
            return (1.0 + dp) * (1.0 + rc) - 1.0
        return dp + rc

    def score_page(
        self,
        page_id: int,
        *,
        page_importance: float,
        rho_c: float = 0.0,
        delta_perp: float = 0.0,
        cluster_distortion: Optional[float] = None,
    ) -> RefineKVPageScore:
        imp = max(0.0, _require_finite_float(page_importance, "page_importance"))
        rc = max(0.0, _require_finite_float(rho_c, "rho_c"))
        dp = max(0.0, _require_finite_float(delta_perp, "delta_perp"))
        dist = (
            max(0.0, _require_finite_float(cluster_distortion, "cluster_distortion"))
            if cluster_distortion is not None
            else self.combine_distortion(rho_c=rc, delta_perp=dp)
        )
        return RefineKVPageScore(
            page_id=int(page_id),
            page_importance=imp,
            cluster_distortion=dist,
            rho_c=rc,
            delta_perp=dp,
            score=imp * dist,
        )

    def score_pages(
        self,
        page_importance: Mapping[int, float],
        *,
        rho_c_by_page: Optional[Mapping[int, float]] = None,
        delta_perp_by_page: Optional[Mapping[int, float]] = None,
        cluster_distortion_by_page: Optional[Mapping[int, float]] = None,
        summaries: Optional[Sequence[Any]] = None,
    ) -> Dict[int, RefineKVPageScore]:
        """Score pages using explicit distortion maps or ``CertifiedSubspaceSummary`` objects."""
        rc_map: Dict[int, float] = {int(k): float(v) for k, v in (rho_c_by_page or {}).items()}
        dp_map: Dict[int, float] = {int(k): float(v) for k, v in (delta_perp_by_page or {}).items()}
        if summaries is not None:
            for s in summaries:
                pid = int(s["page_id"] if isinstance(s, Mapping) else s.page_id)
                rc = float(s["rho_c"] if isinstance(s, Mapping) else s.rho_c)
                dp = float(s["delta_perp"] if isinstance(s, Mapping) else s.delta_perp)
                rc_map[pid] = max(rc_map.get(pid, 0.0), rc)
                dp_map[pid] = max(dp_map.get(pid, 0.0), dp)

        out: Dict[int, RefineKVPageScore] = {}
        for raw_pid, imp in page_importance.items():
            pid = int(raw_pid)
            cd = (
                cluster_distortion_by_page.get(pid)
                if cluster_distortion_by_page is not None
                else None
            )
            out[pid] = self.score_page(
                pid,
                page_importance=float(imp),
                rho_c=rc_map.get(pid, 0.0),
                delta_perp=dp_map.get(pid, 0.0),
                cluster_distortion=cd,
            )
        return out

    def select_reopen_pages(
        self,
        evicted_page_ids: Sequence[int],
        scored_pages: Mapping[int, RefineKVPageScore],
        *,
        max_reopen_pages: Optional[int] = None,
        page_lengths: Optional[Mapping[int, int]] = None,
        budget_tokens: Optional[int] = None,
    ) -> List[int]:
        """Select evicted pages to reopen by descending RefineKV score under a fixed cap."""
        cap = self.max_reopen_pages if max_reopen_pages is None else max(0, int(max_reopen_pages))
        if cap <= 0:
            return []
        cands: List[Tuple[float, int]] = []
        seen: set[int] = set()
        for raw_pid in evicted_page_ids:
            pid = int(raw_pid)
            if pid in seen or pid not in scored_pages:
                continue
            seen.add(pid)
            sc = float(scored_pages[pid].score)
            if sc > self.eps:
                cands.append((sc, pid))

        cands.sort(key=lambda item: (-item[0], item[1]))
        selected: List[int] = []
        used_toks = 0
        for _sc, pid in cands:
            if len(selected) >= cap:
                break
            if budget_tokens is not None and page_lengths is not None:
                plen = int(page_lengths.get(pid, 0))
                if used_toks + plen > int(budget_tokens):
                    continue
                used_toks += plen
            selected.append(pid)
        return selected


def run_selftest() -> int:
    assert "torch" not in sys.modules, "torch must NOT be imported at import/selftest time"
    assert "numpy" not in sys.modules, "numpy must NOT be imported at import/selftest time"

    # 1. Verify mandatory anchors retained with p=1.0 and witness rates in (0, 0.2]
    pager = PoissonWitnessPager(witness_rate=0.15, alpha=0.05, seed=20261206)
    plan = pager.sample_witnesses(
        1024,
        mandatory_indices=[0, 1, 2, 3, 10, 11, 1020, 1021, 1022, 1023],
        kept_core_indices=list(range(16, 128)),
        layer_idx=3,
    )
    assert set(plan.mandatory_indices).issubset(set(plan.all_kept_indices))
    assert not (set(plan.witness_indices) & set(plan.mandatory_indices))
    assert not (set(plan.witness_indices) & set(plan.kept_core_indices))
    assert all(abs(p - 0.15) < 1e-12 for p in plan.witness_probs.values())

    # 2. Verify HT unbiasedness and Empirical Bernstein non-saturation on sparse tail
    n_tot = 1024
    kept_idx = list(range(256))
    tail_idx = list(range(256, n_tot))
    weights = [0.0] * n_tot
    for i in kept_idx:
        weights[i] = 0.90 / len(kept_idx)
    # Realistic sparse tail: 16 moderate tokens + 752 tiny tokens summing to 0.10
    for idx, i in enumerate(tail_idx):
        weights[i] = (0.04 / 16.0) if idx < 16 else (0.06 / (len(tail_idx) - 16))
    true_eta = sum(weights[i] for i in tail_idx)

    ht_ests: List[float] = []
    certs: List[float] = []
    for s in range(250):
        pl = pager.sample_witnesses(n_tot, kept_core_indices=kept_idx, layer_idx=0, item_seed=1000 + s)
        est = pager.certify_tail_mass(
            [weights[i] for i in kept_idx],
            [weights[i] for i in pl.witness_indices],
            [pl.witness_probs[i] for i in pl.witness_indices],
            n_tail=len(tail_idx),
            max_tail_weight=0.003,
        )
        ht_ests.append(est.eta_ht)
        certs.append(est.eta_cert)

    mean_ht = sum(ht_ests) / len(ht_ests)
    assert abs(mean_ht - true_eta) < 0.02, f"HT bias too large: {mean_ht} vs {true_eta}"
    assert max(certs) < 0.85, f"Bernstein bound saturated: max={max(certs)}"
    cov = sum(1 for c in certs if c >= true_eta) / len(certs)
    assert cov >= 0.95, f"Coverage < 0.95: {cov}"

    # 3. Verify RefineKV ordering & cap + pure-Python ROC-AUC
    scorer = RefineKVBlockScorer(max_reopen_pages=2)
    scored = scorer.score_pages(
        {1: 0.25, 2: 0.25, 3: 0.10},
        rho_c_by_page={1: 1.0, 2: 3.0, 3: 2.0},
        delta_perp_by_page={1: 0.5, 2: 2.0, 3: 0.5},
    )
    assert scored[2].score > scored[1].score > scored[3].score
    reopen = scorer.select_reopen_pages([1, 2, 3], scored)
    assert reopen == [2, 1]
    auc = compute_roc_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert auc == 1.0

    print(
        json.dumps(
            {
                "ok": True,
                "true_eta": round(true_eta, 6),
                "mean_eta_ht": round(mean_ht, 6),
                "max_eta_cert": round(max(certs), 6),
                "coverage": round(cov, 4),
                "reopen_selected": reopen,
                "roc_auc": auc,
                "torch_loaded": "torch" in sys.modules,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PoissonWitnessPager & RefineKVBlockScorer selftest")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args()
    if ns.selftest:
        return run_selftest()
    return run_selftest()


if __name__ == "__main__":
    raise SystemExit(main())
