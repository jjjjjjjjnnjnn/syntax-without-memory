"""Certified Dual-Subspace KV Pager v2 (`src/kv/certified_pager_v2.py`).

Pure Python standard-library core (ZERO top-level ``torch``, ``numpy``, ``scipy``,
or ``src.kv.*`` imports) with lazy ``import torch`` helpers for batched GPU/CPU
scoring.

Implements:
1. ``TightDualSubspacePager``:
   - Twice-reorthogonalized pivoted Modified Gram-Schmidt (MGS) on CPU / batched
     ``torch.linalg.qr`` in the torch helper to extract a top-``r`` orthonormal
     subspace ``V_r`` and residual norm ``delta_perp = max_t ||d_t - V_r^T c_t||_2``.
   - Explicit orthogonal query residual ``q_perp = q - V_r^T (V_r q)`` (avoiding
     catastrophic cancellation in ``||q||^2 - ||q_proj||^2``).
   - Forward-PSD regularized diagonal ellipsoid bound ``U_ellip(q)`` using
     ``s_j = sigma_diag[j] + ridge`` (ZERO ``Sigma^{-1/2}`` matrix inversion).
   - Axis-aligned box bound ``U_box(q) = <q, m_box> + <|q|, r_box>``.
   - Exact IEEE-754 safety guard ``eps_num`` guaranteeing ``max_violation <= 0.0``
     even at condition number ``cond = 1e16``, with ``U_star = min(U_subspace, U_box, U_ellip)``.
2. ``MultiHeadOmissionCertificate``:
   - Reports ``eta_omit_ub_max``, ``eta_omit_ub_p90``, ``eta_omit_ub_mean``, and
     ``eta_omit_ub_reader_weighted`` (single-layer uniform/explicit weights vs.
     cross-layer ``0.6``-depth reader bell weighting).
3. ``partition_tool_aligned_pages`` & ``select_certified_pages_v2``:
   - Tool-atomic paging (no page ever crosses tool boundaries) with SHA-256
     ``canon_hash`` tie-breaking for 4-permutation equivariance.
   - Eliminates the ``L655`` ``partial_tail_page is None`` deadlock via exact-budget
     variable-length multi-page swaps.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from operator import mul
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ToolAlignedPageSpan",
    "CertifiedSubspaceSummary",
    "TightDualSubspacePager",
    "MultiHeadOmissionCertificate",
    "partition_tool_aligned_pages",
    "select_certified_pages_v2",
    "spherical_conformal_tau",
    "calibrate_split_conformal_tau",
    "gamma_f32",
    "gamma_f64",
    "ieee754_numerical_safety_guard",
    "output_perturbation_bound_torch",
    "evaluate_conformal_coverage_cpu",
    "summary_byte_size",
    "estimate_batched_summary_bytes",
    "auto_chunk_pages_for_scratch_budget",
]


@dataclass(frozen=True)
class ToolAlignedPageSpan:
    """Contiguous KV page strictly aligned inside prefix, a single tool, or suffix."""

    page_id: int
    kind: str
    tool_name: Optional[str]
    subpage_idx: int
    tok_start: int
    tok_end: int
    canon_hash: str

    @property
    def length(self) -> int:
        return max(0, int(self.tok_end) - int(self.tok_start))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "kind": self.kind,
            "tool_name": self.tool_name,
            "subpage_idx": self.subpage_idx,
            "tok_start": self.tok_start,
            "tok_end": self.tok_end,
            "length": self.length,
            "canon_hash": self.canon_hash,
        }


def _page_canon_hash(
    kind: str,
    tool_name: Optional[str],
    subpage_idx: int,
    tok_start: int,
    tok_end: int,
    prompt_ids: Optional[Sequence[int]],
) -> str:
    nm = tool_name or ""
    if nm.isascii() and '"' not in nm and "\\" not in nm and all(ord(c) >= 32 for c in nm):
        if prompt_ids is not None:
            tok_s = "[" + ",".join(str(int(t)) for t in prompt_ids[tok_start:tok_end]) + "]"
        else:
            tok_s = str(int(tok_end - tok_start))
        raw = f'["{kind}","{nm}",{int(subpage_idx)},{tok_s}]'.encode("ascii")
        return hashlib.sha256(raw).hexdigest()[:16]
    tok_payload: Any = (
        [int(t) for t in prompt_ids[tok_start:tok_end]]
        if prompt_ids is not None
        else int(tok_end - tok_start)
    )
    raw = json.dumps(
        [kind, nm, int(subpage_idx), tok_payload],
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def partition_tool_aligned_pages(
    seq_len: int,
    tool_spans: Sequence[Any] = (),
    *,
    block_size: int = 16,
    prompt_ids: Optional[Sequence[int]] = None,
    tools_start: Optional[int] = None,
    tools_end: Optional[int] = None,
) -> List[ToolAlignedPageSpan]:
    """Partition ``[0, seq_len)`` into contiguous prefix/tool/suffix pages without tool crossing."""
    n = int(seq_len)
    bs = int(block_size)
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {bs}")
    if n < 0:
        raise ValueError(f"seq_len must be >= 0, got {n}")
    if prompt_ids is not None and len(prompt_ids) < n:
        raise ValueError(f"prompt_ids length {len(prompt_ids)} < seq_len {n}")

    parsed_tools: List[Tuple[int, int, str]] = []
    for sp in tool_spans:
        if hasattr(sp, "tok_start") and hasattr(sp, "tok_end") and hasattr(sp, "name"):
            parsed_tools.append((int(sp.tok_start), int(sp.tok_end), str(sp.name)))
        else:
            ts, te, nm = sp
            parsed_tools.append((int(ts), int(te), str(nm)))
    parsed_tools.sort(key=lambda item: item[0])

    pages: List[ToolAlignedPageSpan] = []

    def _emit_range(kind: str, tool_name: Optional[str], start: int, end: int) -> None:
        sub = 0
        pos = start
        while pos < end:
            nxt = min(end, pos + bs)
            pages.append(
                ToolAlignedPageSpan(
                    page_id=len(pages),
                    kind=kind,
                    tool_name=tool_name,
                    subpage_idx=sub,
                    tok_start=pos,
                    tok_end=nxt,
                    canon_hash=_page_canon_hash(kind, tool_name, sub, pos, nxt, prompt_ids),
                )
            )
            sub += 1
            pos = nxt

    if not parsed_tools:
        if tools_start is not None and tools_end is not None:
            s0 = max(0, min(n, int(tools_start)))
            e0 = max(s0, min(n, int(tools_end)))
            _emit_range("prefix", None, 0, s0)
            _emit_range("tool", "catalog", s0, e0)
            _emit_range("suffix", None, e0, n)
        else:
            _emit_range("prefix", None, 0, n)
        return pages

    s_0 = int(tools_start) if tools_start is not None else parsed_tools[0][0]
    e_last = int(tools_end) if tools_end is not None else parsed_tools[-1][1]
    if s_0 < 0 or e_last > n or s_0 > parsed_tools[0][0] or e_last < parsed_tools[-1][1]:
        raise ValueError(
            f"Invalid tool catalog bounds [{s_0}, {e_last}) for spans {parsed_tools} and seq_len={n}"
        )

    _emit_range("prefix", None, 0, s_0)
    cursor = s_0
    for ts, te, nm in parsed_tools:
        if ts < cursor or te <= ts:
            raise ValueError(f"Overlapping or invalid tool span ({ts}, {te}, {nm!r})")
        if ts > cursor:
            _emit_range("prefix", None, cursor, ts)
        _emit_range("tool", nm, ts, te)
        cursor = te
    if e_last > cursor:
        _emit_range("suffix", None, cursor, e_last)
    _emit_range("suffix", None, e_last, n)
    return pages


def _require_finite_float(val: Any, name: str = "value") -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be finite float, got bool")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _coerce_seq(obj: Any) -> Any:
    if not isinstance(obj, (list, tuple, dict, str, bytes)) and hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def _coerce_vector(vec: Any, name: str = "vector") -> List[float]:
    v = _coerce_seq(vec)
    if isinstance(v, (str, bytes, dict)) or not isinstance(v, Sequence):
        raise ValueError(f"{name} must be a 1D sequence")
    out = [_require_finite_float(x, name) for x in v]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def _coerce_matrix(mat: Any, name: str = "matrix") -> List[List[float]]:
    m = _coerce_seq(mat)
    if isinstance(m, (str, bytes, dict)) or not isinstance(m, Sequence) or len(m) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    rows: List[List[float]] = []
    width: Optional[int] = None
    for idx, row in enumerate(m):
        r = _coerce_vector(row, f"{name}[{idx}]")
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise ValueError(f"{name} row {idx} length {len(r)} != {width}")
        rows.append(r)
    return rows


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b))


def _norm2(v: Sequence[float]) -> float:
    return math.sqrt(sum(map(mul, v, v)))


def _perp_norm(vec: Sequence[float], basis: Sequence[Sequence[float]], coeffs: Sequence[float]) -> float:
    m_b = len(basis)
    if m_b == 0:
        return _norm2(vec)
    if m_b == 1:
        b0 = basis[0]
        c0 = coeffs[0]
        sq_perp = 0.0
        for xj, bj in zip(vec, b0):
            d = xj - c0 * bj
            sq_perp += d * d
        return math.sqrt(sq_perp)
    proj = [0.0] * len(vec)
    for c_m, b_m in zip(coeffs, basis):
        if c_m != 0.0:
            for j, bm_j in enumerate(b_m):
                proj[j] += c_m * bm_j
    sq_perp = 0.0
    for xj, pj in zip(vec, proj):
        diff_j = xj - pj
        sq_perp += diff_j * diff_j
    return math.sqrt(sq_perp)


@dataclass(frozen=True)
class CertifiedSubspaceSummary:
    """Certified subspace + box + forward-PSD diagonal ellipsoid summary for one page-head."""

    page_id: int
    head_id: int
    tok_start: int
    tok_end: int
    token_count: int
    canon_hash: str
    mu: Tuple[float, ...]
    m_box: Tuple[float, ...]
    r_box: Tuple[float, ...]
    sigma_diag: Tuple[float, ...]
    rho_c: float
    ridge: float
    basis_v_r: Tuple[Tuple[float, ...], ...]
    proj_coords: Tuple[Tuple[float, ...], ...]
    delta_perp: float
    max_key_norm: float
    max_centered_norm: float
    sum_v_norm: float
    max_v_norm: float
    r_perp_norms: Tuple[float, ...] = ()
    centered_norms: Tuple[float, ...] = ()
    orth_leak: float = 0.0
    gram_defect: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "head_id": self.head_id,
            "tok_start": self.tok_start,
            "tok_end": self.tok_end,
            "token_count": self.token_count,
            "canon_hash": self.canon_hash,
            "dim": len(self.mu),
            "rank_eff": len(self.basis_v_r),
            "rho_c": self.rho_c,
            "ridge": self.ridge,
            "delta_perp": self.delta_perp,
            "max_key_norm": self.max_key_norm,
            "max_centered_norm": self.max_centered_norm,
            "sum_v_norm": self.sum_v_norm,
            "max_v_norm": self.max_v_norm,
        }


def spherical_conformal_tau(
    dim: int,
    rank: int,
    *,
    alpha: float = 0.025,
    num_omitted_pages: int = 1,
) -> float:
    """Dimension-adaptive spherical concentration quantile with Bonferroni FWER ``alpha / |E|``."""
    d_eff = max(1, int(dim) - max(0, int(rank)))
    al = min(0.5, max(1e-12, _require_finite_float(alpha, "alpha")))
    m_omit = max(1, int(num_omitted_pages))
    alpha_eff = min(0.5, max(1e-15, al / float(m_omit)))
    return min(1.0, math.sqrt(2.0 * math.log(1.0 / alpha_eff) / float(d_eff)))


def calibrate_split_conformal_tau(
    cos_samples: Sequence[float],
    *,
    alpha: float = 0.05,
) -> float:
    """Exact finite-sample split-conformal quantile ``q_{1-alpha}`` over orthogonal cosines."""
    al = _require_finite_float(alpha, "alpha")
    if not (0.0 < al < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {al}")
    vals = sorted(_require_finite_float(x, "cos_sample") for x in cos_samples)
    n = len(vals)
    if n == 0:
        return 1.0
    rank_idx = min(n - 1, max(0, int(math.ceil(float(n + 1) * (1.0 - al))) - 1))
    return min(1.0, max(0.0, float(vals[rank_idx])))


def gamma_f32(n_ops: int, *, safety_factor: float = 16.0) -> float:
    """IEEE-754 float32 unit-roundoff safety guard ``safety_factor * (n * u) / (1 - n * u)``."""
    u_f32 = 5.960464477539063e-8  # 2**-24
    n = max(1, int(n_ops))
    nu = min(0.5, float(n) * u_f32)
    gamma_n = nu / max(1e-12, 1.0 - nu)
    return max(1e-4, float(safety_factor) * gamma_n)


def gamma_f64(n_ops: int, *, safety_factor: float = 16.0, min_floor: float = 0.0) -> float:
    """IEEE-754 float64 unit-roundoff safety guard ``safety_factor * (n * u) / (1 - n * u)``."""
    u_f64 = 1.1102230246251565e-16  # 2**-53
    n = max(1, int(n_ops))
    nu = min(0.5, float(n) * u_f64)
    gamma_n = nu / max(1e-15, 1.0 - nu)
    return max(float(min_floor), float(safety_factor) * gamma_n)


def ieee754_numerical_safety_guard(
    *,
    q_proj_norm: float,
    c_norm: float,
    gram_defect: float = 0.0,
    orth_leak: float = 0.0,
    q_perp_leak: float = 0.0,
    abs_q_mu_l1: float = 0.0,
    q_norm: float = 0.0,
    max_key_norm: float = 0.0,
    max_centered_norm: float = 0.0,
    dim: int = 128,
    rank: int = 8,
    page_len: int = 16,
    compute_dtype: str = "float64",
    safety_factor: float = 16.0,
) -> Dict[str, float]:
    """Lemma 1 (IEEE-754 Numerical Safety Guard): explicit cross-leakage + Higham ``gamma_n`` bound.

    Bounds the three finite-precision row-basis leakage terms in
    ``<q, d_t> = <q_||, c_t> + <q_perp, r_{perp,t}> + <q_||, (V_r V_r^T - I_r) c_t>
                 + <q_||, V_r r_{perp,t}> + <V_r q_perp, c_t>``:
      1. ``|<q_||, (V_r V_r^T - I_r) c_t>| <= ||V_r V_r^T - I_r||_F * ||q_|| ||_2 * ||c_t||_2``
      2. ``|<q_||, V_r r_{perp,t}>| <= ||q_|| ||_2 * orth_leak_c``
      3. ``|<V_r q_perp, c_t>| <= ||V_r q_perp||_2 * ||c_t||_2``
    combined with Higham accumulation rounding ``gamma_n``.
    """
    cd = str(compute_dtype or "float64").strip().lower()
    if cd not in ("float64", "float32"):
        raise ValueError(f"compute_dtype must be 'float64' or 'float32', got {compute_dtype!r}")
    qp = max(0.0, _require_finite_float(q_proj_norm, "q_proj_norm"))
    cn = max(0.0, _require_finite_float(c_norm, "c_norm"))
    gd = max(0.0, _require_finite_float(gram_defect, "gram_defect"))
    ol = max(0.0, _require_finite_float(orth_leak, "orth_leak"))
    ql = max(0.0, _require_finite_float(q_perp_leak, "q_perp_leak"))
    aqmu = max(0.0, _require_finite_float(abs_q_mu_l1, "abs_q_mu_l1"))
    qn = max(0.0, _require_finite_float(q_norm, "q_norm"))
    mkn = max(0.0, _require_finite_float(max_key_norm, "max_key_norm"))
    mcn = max(0.0, _require_finite_float(max_centered_norm, "max_centered_norm"))
    n_ops = max(1, int(dim)) + max(1, int(page_len)) + max(0, int(rank)) + 16
    sf = max(1.0, _require_finite_float(safety_factor, "safety_factor"))

    gram_leak_bound = gd * qp * cn
    orth_leak_bound = ol * qp
    q_perp_leak_bound = ql * cn
    cross_leak_total = gram_leak_bound + orth_leak_bound + q_perp_leak_bound

    if cd == "float32":
        g_n = gamma_f32(n_ops, safety_factor=sf)
        abs_floor = 1e-12
        mag = aqmu + qn * (max(mcn, cn) + mkn) + qp * cn
    else:
        g_n = gamma_f64(n_ops, safety_factor=sf)
        abs_floor = 1e-30
        mag = aqmu + qn * max(mcn, cn) + qp * cn
    rounding_bound = g_n * mag
    eps_num = cross_leak_total + rounding_bound + abs_floor
    return {
        "gram_leak_bound": gram_leak_bound,
        "orth_leak_bound": orth_leak_bound,
        "q_perp_leak_bound": q_perp_leak_bound,
        "cross_leak_total": cross_leak_total,
        "gamma_n": g_n,
        "rounding_bound": rounding_bound,
        "abs_floor": abs_floor,
        "eps_num": eps_num,
    }


def summary_byte_size(summary: CertifiedSubspaceSummary, *, bytes_per_float: int = 8) -> int:
    """Exact serialized float/metadata byte footprint of one ``CertifiedSubspaceSummary``."""
    bpf = max(1, int(bytes_per_float))
    n_floats = (
        len(summary.mu)
        + len(summary.m_box)
        + len(summary.r_box)
        + len(summary.sigma_diag)
        + sum(len(row) for row in summary.basis_v_r)
        + sum(len(row) for row in summary.proj_coords)
        + len(summary.r_perp_norms)
        + len(summary.centered_norms)
        + 7  # rho_c, ridge, delta_perp, max_key_norm, max_centered_norm, sum_v_norm, max_v_norm
    )
    return int(n_floats * bpf + 4 * 8)


def estimate_batched_summary_bytes(batched_summary: Mapping[str, Any]) -> int:
    """Exact byte count of all tensors held inside a ``fit_pages_batched_torch`` summary."""
    total = 0
    for key in (
        "counts",
        "valid_mask",
        "mu",
        "m_box",
        "r_box",
        "sigma_diag",
        "rho_c",
        "v_r",
        "proj_coords",
        "delta_perp",
        "r_perp_norms",
        "centered_norms",
        "max_key_norm",
        "max_centered_norm",
        "orth_leak",
        "gram_defect",
        "sum_v_norm",
        "max_v_norm",
        "v_centroid",
        "v_radius",
    ):
        val = batched_summary.get(key)
        if val is not None and hasattr(val, "numel") and hasattr(val, "element_size"):
            total += int(val.numel() * val.element_size())
    spans = batched_summary.get("spans")
    if isinstance(spans, Sequence):
        total += len(spans) * 8  # int32 (start, end)
    return int(total)


def auto_chunk_pages_for_scratch_budget(
    *,
    n_pages: int,
    bsz: int,
    n_heads: int,
    max_len: int,
    dim: int,
    rank: int,
    elem_bytes: int,
    scratch_budget_mb: float = 32.0,
    n_queries: int = 0,
    has_values: bool = False,
    d_val: int = 0,
    candidate_chunks: Sequence[int] = (64, 32, 16, 8, 4, 2, 1),
) -> int:
    """Select the largest clean tile size (up to 64 pages) fitting inside ``scratch_budget_mb``."""
    budget_mb = _require_finite_float(scratch_budget_mb, "scratch_budget_mb")
    if budget_mb <= 0.0:
        raise ValueError(f"scratch_budget_mb must be > 0, got {budget_mb}")
    budget_bytes = budget_mb * (1024.0 * 1024.0)
    bh = max(1, int(bsz) * int(n_heads))
    l_tok = max(1, int(max_len))
    d_k = max(1, int(dim))
    r_eff = max(1, int(rank))
    eb = max(1, int(elem_bytes))
    if int(n_queries) > 0:
        n_q = int(n_queries)
        floats_per_page = 6 * n_q * l_tok + 3 * n_q * d_k + 2 * l_tok * d_k
    else:
        val_floats = (4 * l_tok * max(0, int(d_val))) if has_values else 0
        floats_per_page = 4 * l_tok * d_k + 3 * l_tok * r_eff + 2 * r_eff * d_k + val_floats
    bytes_per_page = max(1, bh * eb * floats_per_page)
    sorted_cands = sorted({max(1, int(c)) for c in candidate_chunks}, reverse=True)
    for cand in sorted_cands:
        if float(cand * bytes_per_page) <= budget_bytes:
            return min(max(1, int(n_pages)), cand) if int(n_pages) > 0 else cand
    return 1


class TightDualSubspacePager:
    """Dual subspace + box + forward-PSD ellipsoid certifier (ZERO ``Sigma^{-1/2}``)."""

    def __init__(
        self,
        *,
        rank: int = 8,
        ridge: float = 1e-8,
        tol_ortho: float = 1e-10,
        compute_dtype: str = "float64",
        max_pages_per_chunk: Optional[int] = None,
        cert_mode: str = "legacy",
        conformal_tau: Optional[float] = None,
        compute_oracle: bool = False,
        use_bonferroni: bool = False,
        conformal_alpha: float = 0.025,
        streaming_qr: bool = False,
        streaming_scratch_budget_mb: float = 32.0,
    ) -> None:
        r = int(rank)
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {r}")
        rg = _require_finite_float(ridge, "ridge")
        if rg <= 0.0:
            raise ValueError(f"ridge must be > 0, got {rg}")
        to = _require_finite_float(tol_ortho, "tol_ortho")
        if to < 0.0:
            raise ValueError(f"tol_ortho must be >= 0, got {to}")
        cd = str(compute_dtype or "float64").strip().lower()
        if cd not in ("float64", "float32"):
            raise ValueError(f"compute_dtype must be 'float64' or 'float32', got {compute_dtype!r}")
        if max_pages_per_chunk is not None and int(max_pages_per_chunk) < 1:
            raise ValueError(f"max_pages_per_chunk must be >= 1 or None, got {max_pages_per_chunk}")
        cm = str(cert_mode or "legacy").strip().lower()
        if cm not in ("legacy", "tight_r2", "tight_r2_bonferroni"):
            raise ValueError(
                f"cert_mode must be 'legacy', 'tight_r2', or 'tight_r2_bonferroni', got {cert_mode!r}"
            )
        ctau: Optional[float] = None
        if conformal_tau is not None:
            ctau = _require_finite_float(conformal_tau, "conformal_tau")
            if not (0.0 <= ctau <= 1.0):
                raise ValueError(f"conformal_tau must lie in [0, 1], got {ctau}")
        calpha = _require_finite_float(conformal_alpha, "conformal_alpha")
        if not (0.0 < calpha < 1.0):
            raise ValueError(f"conformal_alpha must lie in (0, 1), got {calpha}")
        sb_mb = _require_finite_float(streaming_scratch_budget_mb, "streaming_scratch_budget_mb")
        if sb_mb <= 0.0:
            raise ValueError(f"streaming_scratch_budget_mb must be > 0, got {sb_mb}")
        self.rank = r
        self.ridge = rg
        self.tol_ortho = to
        self.compute_dtype = cd
        self.max_pages_per_chunk = None if max_pages_per_chunk is None else int(max_pages_per_chunk)
        self.cert_mode = cm
        self.conformal_tau = ctau
        self.compute_oracle = bool(compute_oracle)
        self.use_bonferroni = bool(use_bonferroni) or (cm == "tight_r2_bonferroni")
        self.conformal_alpha = calpha
        self.streaming_qr = bool(streaming_qr)
        self.streaming_scratch_budget_mb = sb_mb

    def fit_page_head(
        self,
        keys: Sequence[Sequence[float]],
        page_id: int,
        head_id: int,
        tok_start: int,
        tok_end: int,
        canon_hash: str = "",
        value_norms: Optional[Sequence[float]] = None,
    ) -> CertifiedSubspaceSummary:
        """Fit a tight subspace + box + forward-PSD ellipsoid summary on CPU (pure stdlib)."""
        rows = _coerce_matrix(keys, "keys")
        n_tok = len(rows)
        dim = len(rows[0])

        inv_n = 1.0 / float(n_tok)
        cols = list(zip(*rows))
        mu = [sum(col) * inv_n for col in cols]

        m_box: List[float] = []
        r_box: List[float] = []
        for col in cols:
            lo, hi = min(col), max(col)
            m_box.append(0.5 * (lo + hi))
            r_box.append(0.5 * (hi - lo))

        centered = [[x - muj for x, muj in zip(row, mu)] for row in rows]
        c_cols = list(zip(*centered))
        sigma_diag = [sum(map(mul, col, col)) * inv_n for col in c_cols]

        max_key_norm = max(_norm2(row) for row in rows)
        max_centered_norm = max(_norm2(row) for row in centered)
        inv_s_diag = [1.0 / (sd + self.ridge) for sd in sigma_diag]
        rho_c = max(
            math.sqrt(sum(dtj * dtj * inv_sj for dtj, inv_sj in zip(dt, inv_s_diag)))
            for dt in centered
        )

        # Pivoted twice-reorthogonalized Modified Gram-Schmidt for top-r orthonormal basis V_r
        thresh = max(self.tol_ortho, 1e-12 * max_centered_norm)
        basis: List[List[float]] = []
        res = [list(row) for row in centered]
        for _ in range(min(self.rank, n_tok, dim)):
            best_t = max(range(n_tok), key=lambda t: sum(x * x for x in res[t]))
            nrm = _norm2(res[best_t])
            if nrm <= thresh:
                break
            v = [x / nrm for x in res[best_t]]
            for _pass in range(2):
                for prev in basis:
                    dv = _dot(v, prev)
                    if dv != 0.0:
                        v = [a - dv * b for a, b in zip(v, prev)]
                nrm = _norm2(v)
                if nrm <= 1e-12:
                    v = []
                    break
                v = [x / nrm for x in v]
            if not v:
                break
            basis.append(v)
            for t in range(n_tok):
                rt = res[t]
                for _pass in range(2):
                    dr = _dot(rt, v)
                    if dr != 0.0:
                        rt = [a - dr * b for a, b in zip(rt, v)]
                res[t] = rt

        proj_coords: List[Tuple[float, ...]] = []
        r_perp_norms: List[float] = []
        centered_norms: List[float] = []
        delta_perp = 0.0
        orth_leak = 0.0
        for dt in centered:
            ct = tuple(_dot(dt, vm) for vm in basis)
            proj_coords.append(ct)
            if basis:
                r_perp = [
                    dt[j] - sum(ct[m] * basis[m][j] for m in range(len(basis)))
                    for j in range(dim)
                ]
                rp = _norm2(r_perp)
                ol_t = _norm2([_dot(vm, r_perp) for vm in basis])
                if ol_t > orth_leak:
                    orth_leak = ol_t
            else:
                rp = _norm2(dt)
            r_perp_norms.append(rp)
            centered_norms.append(_norm2(dt))
            if rp > delta_perp:
                delta_perp = rp

        gram_defect = 0.0
        if basis:
            sq_g = 0.0
            for a, va in enumerate(basis):
                for b, vb in enumerate(basis):
                    diff_ab = _dot(va, vb) - (1.0 if a == b else 0.0)
                    sq_g += diff_ab * diff_ab
            gram_defect = math.sqrt(sq_g)

        if value_norms is not None:
            vn = [_require_finite_float(x, "value_norms") for x in value_norms]
            if len(vn) != n_tok:
                raise ValueError(f"value_norms length {len(vn)} != token_count {n_tok}")
            sum_v_norm, max_v_norm = sum(vn), (max(vn) if vn else 0.0)
        else:
            sum_v_norm, max_v_norm = float(n_tok), 1.0

        return CertifiedSubspaceSummary(
            page_id=int(page_id),
            head_id=int(head_id),
            tok_start=int(tok_start),
            tok_end=int(tok_end),
            token_count=n_tok,
            canon_hash=str(canon_hash),
            mu=tuple(mu),
            m_box=tuple(m_box),
            r_box=tuple(r_box),
            sigma_diag=tuple(sigma_diag),
            rho_c=rho_c,
            ridge=self.ridge,
            basis_v_r=tuple(tuple(row) for row in basis),
            proj_coords=tuple(proj_coords),
            delta_perp=delta_perp,
            max_key_norm=max_key_norm,
            max_centered_norm=max_centered_norm,
            sum_v_norm=sum_v_norm,
            max_v_norm=max_v_norm,
            r_perp_norms=tuple(r_perp_norms),
            centered_norms=tuple(centered_norms),
            orth_leak=orth_leak,
            gram_defect=gram_defect,
        )

    def upper_bound_dot(
        self,
        summary: CertifiedSubspaceSummary,
        q: Sequence[float],
        *,
        cert_mode: Optional[str] = None,
        conformal_tau: Optional[float] = None,
        use_bonferroni: Optional[bool] = None,
        num_omitted_pages: int = 1,
        conformal_alpha: Optional[float] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        """Return exact sound upper bound ``(u_star, components)`` for ``max_{t in c} <q, k_t>``."""
        qv = _coerce_vector(q, "q")
        dim = len(summary.mu)
        if len(qv) != dim:
            raise ValueError(f"Query dim {len(qv)} != summary dim {dim}")
        eff_mode = str(cert_mode or self.cert_mode).strip().lower()
        eff_bonf = (
            (self.use_bonferroni if use_bonferroni is None else bool(use_bonferroni))
            or eff_mode == "tight_r2_bonferroni"
        )
        eff_alpha = self.conformal_alpha if conformal_alpha is None else _require_finite_float(conformal_alpha, "conformal_alpha")

        q_norm = _norm2(qv)
        q_dot_mu = _dot(qv, summary.mu)
        q_dot_mbox = _dot(qv, summary.m_box)

        abs_q_mu_l1 = sum(abs(qj * mj) for qj, mj in zip(qv, summary.mu))
        abs_q_box_l1 = sum(abs(qj) * (abs(mb) + rb) for qj, mb, rb in zip(qv, summary.m_box, summary.r_box))

        # 1. Axis-aligned box bound
        box_margin = sum(abs(qj) * rb for qj, rb in zip(qv, summary.r_box))
        u_box = q_dot_mbox + box_margin + 1e-11 * abs_q_box_l1 + 1e-30

        # 2. Forward-PSD diagonal ellipsoid bound (zero Sigma^{-1/2})
        ellip_sq = sum((sj + summary.ridge) * (qj * qj) for qj, sj in zip(qv, summary.sigma_diag))
        ellip_margin = summary.rho_c * math.sqrt(max(0.0, ellip_sq))
        u_ellip = q_dot_mu + ellip_margin + 1e-11 * (abs_q_mu_l1 + ellip_margin) + 1e-30

        # 3. Tight dual subspace bound with explicit q_perp = q - V_r^T (V_r q) + Lemma 1 cross-leakage
        basis = summary.basis_v_r
        if basis:
            q_proj = [_dot(qv, vm) for vm in basis]
            q_proj_norm = _norm2(q_proj)
            q_perp = [
                qv[j] - sum(q_proj[m] * basis[m][j] for m in range(len(basis)))
                for j in range(dim)
            ]
            q_perp_norm = _norm2(q_perp)
            q_perp_leak = _norm2([_dot(q_perp, vm) for vm in basis])
            row_active = [_norm2(vm) > 0.0 for vm in basis]
            sq_gram = 0.0
            for a, va in enumerate(basis):
                for b, vb in enumerate(basis):
                    target_ab = 1.0 if (a == b and row_active[a]) else 0.0
                    d_ab = _dot(va, vb) - target_ab
                    sq_gram += d_ab * d_ab
            gram_defect = max(float(getattr(summary, "gram_defect", 0.0)), math.sqrt(sq_gram))
            proj_dots = [_dot(q_proj, ct) for ct in summary.proj_coords]
            c_norms = [_norm2(ct) for ct in summary.proj_coords]
            max_proj_dot = max(proj_dots) if proj_dots else 0.0
            max_c_norm = max(c_norms) if c_norms else 0.0
        else:
            q_proj_norm = 0.0
            q_perp_norm = q_norm
            q_perp_leak = 0.0
            gram_defect = 0.0
            proj_dots = [0.0] * len(summary.proj_coords)
            c_norms = [0.0] * len(summary.proj_coords)
            max_proj_dot = 0.0
            max_c_norm = 0.0

        orth_leak_val = float(getattr(summary, "orth_leak", 0.0))
        guard_page = ieee754_numerical_safety_guard(
            q_proj_norm=q_proj_norm,
            c_norm=max_c_norm,
            gram_defect=gram_defect,
            orth_leak=orth_leak_val,
            q_perp_leak=q_perp_leak,
            abs_q_mu_l1=abs_q_mu_l1,
            q_norm=q_norm,
            max_key_norm=summary.max_key_norm,
            max_centered_norm=summary.max_centered_norm,
            dim=dim,
            rank=len(basis),
            page_len=summary.token_count,
            compute_dtype="float64",
        )
        eps_sub = guard_page["eps_num"]
        if eff_mode in ("tight_r2", "tight_r2_bonferroni") and summary.r_perp_norms and len(summary.r_perp_norms) == len(proj_dots):
            cnorms = summary.centered_norms if len(summary.centered_norms) == len(proj_dots) else [summary.max_centered_norm] * len(proj_dots)
            m_omit = max(1, int(num_omitted_pages)) if eff_bonf else 1
            tau_eff = (
                spherical_conformal_tau(dim, len(basis), alpha=eff_alpha, num_omitted_pages=m_omit)
                if conformal_tau is None and self.conformal_tau is None
                else float(conformal_tau if conformal_tau is not None else self.conformal_tau)
            )
            per_tok_sub: List[float] = []
            per_tok_ball: List[float] = []
            per_tok_det: List[float] = []
            per_tok_conf: List[float] = []
            for pd, rp, cn_tok, c_norm_tok in zip(proj_dots, summary.r_perp_norms, cnorms, c_norms):
                g_tok = ieee754_numerical_safety_guard(
                    q_proj_norm=q_proj_norm,
                    c_norm=c_norm_tok,
                    gram_defect=gram_defect,
                    orth_leak=orth_leak_val,
                    q_perp_leak=q_perp_leak,
                    abs_q_mu_l1=abs_q_mu_l1,
                    q_norm=q_norm,
                    max_key_norm=summary.max_key_norm,
                    max_centered_norm=summary.max_centered_norm,
                    dim=dim,
                    rank=len(basis),
                    page_len=summary.token_count,
                    compute_dtype="float64",
                )
                eps_tok = g_tok["eps_num"]
                eps_ball_tok = g_tok["rounding_bound"] + g_tok["abs_floor"]
                u_s_tok = q_dot_mu + pd + rp * q_perp_norm + eps_tok
                u_b_tok = q_dot_mu + cn_tok * q_norm + eps_ball_tok
                per_tok_sub.append(u_s_tok)
                per_tok_ball.append(u_b_tok)
                per_tok_det.append(min(u_s_tok, u_b_tok, u_box, u_ellip))
                per_tok_conf.append(min(q_dot_mu + pd + tau_eff * rp * q_perp_norm + eps_tok, u_box, u_ellip))
            u_subspace = max(per_tok_sub)
            u_star = max(per_tok_det)
            return u_star, {
                "u_subspace": u_subspace,
                "u_box": u_box,
                "u_ellip": u_ellip,
                "u_star": u_star,
                "u_star_conf": max(per_tok_conf),
                "per_tok_u_star": per_tok_det,
                "per_tok_u_star_conf": per_tok_conf,
                "conformal_tau": tau_eff,
                "gram_defect": gram_defect,
                "orth_leak": orth_leak_val,
                "q_perp_leak": q_perp_leak,
                "ieee754_guard": guard_page,
            }

        u_subspace = q_dot_mu + max_proj_dot + summary.delta_perp * q_perp_norm + eps_sub

        u_star = min(u_subspace, u_box, u_ellip)
        return u_star, {
            "u_subspace": u_subspace,
            "u_box": u_box,
            "u_ellip": u_ellip,
            "u_star": u_star,
            "gram_defect": gram_defect,
            "orth_leak": orth_leak_val,
            "q_perp_leak": q_perp_leak,
            "ieee754_guard": guard_page,
        }

    def page_omission_upper_bound(
        self,
        query: Sequence[float],
        dropped_summaries: Sequence[CertifiedSubspaceSummary],
        *,
        lse_kept: Optional[float] = None,
        kept_exact_dots: Optional[Sequence[float]] = None,
        scale: Optional[float] = None,
        cert_mode: Optional[str] = None,
        conformal_tau: Optional[float] = None,
        use_bonferroni: Optional[bool] = None,
        conformal_alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute exact softmax omission mass upper bound ``eta_omit_ub`` over dropped pages."""
        qv = _coerce_vector(query, "query")
        sc = (1.0 / math.sqrt(float(len(qv)))) if scale is None else _require_finite_float(scale, "scale")
        if sc <= 0.0:
            raise ValueError(f"scale must be > 0, got {sc}")
        eff_mode = str(cert_mode or self.cert_mode).strip().lower()
        eff_bonf = (
            (self.use_bonferroni if use_bonferroni is None else bool(use_bonferroni))
            or eff_mode == "tight_r2_bonferroni"
        )
        is_tight = eff_mode in ("tight_r2", "tight_r2_bonferroni")

        if lse_kept is None:
            if not kept_exact_dots:
                raise ValueError("Provide either lse_kept or non-empty kept_exact_dots")
            scaled_kept = [_require_finite_float(x, "kept_exact_dots") * sc for x in kept_exact_dots]
            m_k = max(scaled_kept)
            lse_k = m_k + math.log(sum(math.exp(v - m_k) for v in scaled_kept))
            l_kept_max = m_k
        else:
            lse_k = _require_finite_float(lse_kept, "lse_kept")
            l_kept_max = lse_k

        if not dropped_summaries:
            out_empty: Dict[str, Any] = {
                "eta_omit_ub": 0.0,
                "l1_weight_error_ub": 0.0,
                "per_page_u_star": {},
                "per_page_eta_contrib": {},
            }
            if is_tight:
                out_empty["eta_omit_ub_det"] = 0.0
                out_empty["eta_omit_ub_conf"] = 0.0
                out_empty["delta_u_rel_max"] = 0.0
            return out_empty

        if not is_tight:
            per_page_u_star: Dict[int, float] = {}
            log_terms: List[Tuple[int, float]] = []
            for s in dropped_summaries:
                u_star, _ = self.upper_bound_dot(s, qv, cert_mode="legacy")
                per_page_u_star[s.page_id] = u_star
                log_terms.append((s.page_id, math.log(float(max(1, s.token_count))) + sc * u_star))

            m_ref = max(lse_k, max(lt for _pid, lt in log_terms))
            z_kept = math.exp(lse_k - m_ref)
            m_vals = [(pid, math.exp(lt - m_ref)) for pid, lt in log_terms]
            z_omit = sum(mv for _pid, mv in m_vals)
            denom = z_kept + z_omit
            eta_omit_ub = min(1.0, max(0.0, z_omit / denom)) if denom > 0.0 else 0.0
            per_page_eta = {
                pid: (min(1.0, max(0.0, mv / denom)) if denom > 0.0 else 0.0)
                for pid, mv in m_vals
            }
            return {
                "eta_omit_ub": eta_omit_ub,
                "l1_weight_error_ub": min(2.0, 2.0 * eta_omit_ub),
                "per_page_u_star": per_page_u_star,
                "per_page_eta_contrib": per_page_eta,
            }

        m_omit_pages = len(dropped_summaries) if eff_bonf else 1
        per_page_u_star_r2: Dict[int, float] = {}
        det_page_logs: List[Tuple[int, float]] = []
        conf_page_logs: List[Tuple[int, float]] = []
        max_u_det_scaled = float("-inf")
        for s in dropped_summaries:
            u_star, comps = self.upper_bound_dot(
                s,
                qv,
                cert_mode=eff_mode,
                conformal_tau=conformal_tau,
                use_bonferroni=eff_bonf,
                num_omitted_pages=m_omit_pages,
                conformal_alpha=conformal_alpha,
            )
            per_page_u_star_r2[s.page_id] = u_star
            max_u_det_scaled = max(max_u_det_scaled, sc * u_star)
            tok_det = comps.get("per_tok_u_star")
            tok_conf = comps.get("per_tok_u_star_conf")
            if tok_det:
                m_td = max(sc * x for x in tok_det)
                det_page_logs.append((s.page_id, m_td + math.log(sum(math.exp(sc * x - m_td) for x in tok_det))))
            else:
                det_page_logs.append((s.page_id, math.log(float(max(1, s.token_count))) + sc * u_star))
            if tok_conf:
                m_tc = max(sc * x for x in tok_conf)
                conf_page_logs.append((s.page_id, m_tc + math.log(sum(math.exp(sc * x - m_tc) for x in tok_conf))))
            else:
                conf_page_logs.append(det_page_logs[-1])

        def _eta_from_logs(p_logs: Sequence[Tuple[int, float]]) -> Tuple[float, Dict[int, float]]:
            m_r = max(lse_k, max(lt for _pid, lt in p_logs))
            zk = math.exp(lse_k - m_r)
            mv = [(pid, math.exp(lt - m_r)) for pid, lt in p_logs]
            zo = sum(v for _pid, v in mv)
            den = zk + zo
            eta_v = min(1.0, max(0.0, zo / den)) if den > 0.0 else 0.0
            p_map = {pid: (min(1.0, max(0.0, v / den)) if den > 0.0 else 0.0) for pid, v in mv}
            return eta_v, p_map

        eta_det, _ = _eta_from_logs(det_page_logs)
        eta_conf, per_page_eta_conf = _eta_from_logs(conf_page_logs)
        return {
            "eta_omit_ub": eta_conf,
            "eta_omit_ub_det": eta_det,
            "eta_omit_ub_conf": eta_conf,
            "l1_weight_error_ub": min(2.0, 2.0 * eta_conf),
            "per_page_u_star": per_page_u_star_r2,
            "per_page_eta_contrib": per_page_eta_conf,
            "delta_u_rel_max": max_u_det_scaled - l_kept_max,
        }

    # ------------------------------------------------------------------
    # Lazy PyTorch Vectorized Batch Path (zero top-level torch import)
    # ------------------------------------------------------------------

    def resolve_streaming_chunk_size(
        self,
        *,
        bsz: int,
        n_heads: int,
        max_len: int,
        dim: int,
        rank: int,
        elem_bytes: int,
        max_pages_per_chunk: Optional[int] = None,
        streaming_qr: Optional[bool] = None,
        streaming_scratch_budget_mb: Optional[float] = None,
        n_queries: int = 0,
        has_values: bool = False,
        d_val: int = 0,
    ) -> Optional[int]:
        """Resolve effective chunk size respecting explicit overrides and <=32 MiB auto budget."""
        eff_streaming = self.streaming_qr if streaming_qr is None else bool(streaming_qr)
        if max_pages_per_chunk is not None:
            eff_chunk: Optional[int] = int(max_pages_per_chunk)
        elif self.max_pages_per_chunk is not None:
            eff_chunk = int(self.max_pages_per_chunk)
        elif eff_streaming or (streaming_scratch_budget_mb is not None):
            budget_mb = (
                self.streaming_scratch_budget_mb
                if streaming_scratch_budget_mb is None
                else _require_finite_float(streaming_scratch_budget_mb, "streaming_scratch_budget_mb")
            )
            eff_chunk = auto_chunk_pages_for_scratch_budget(
                n_pages=0,
                bsz=bsz,
                n_heads=n_heads,
                max_len=max_len,
                dim=dim,
                rank=rank,
                elem_bytes=elem_bytes,
                scratch_budget_mb=budget_mb,
                n_queries=n_queries,
                has_values=has_values,
                d_val=d_val,
            )
        else:
            eff_chunk = None
        if eff_chunk is not None and eff_chunk < 1:
            raise ValueError(f"max_pages_per_chunk must be >= 1, got {eff_chunk}")
        return eff_chunk

    def fit_pages_batched_torch(
        self,
        keys: Any,
        *,
        block_size: int = 16,
        page_spans: Optional[Sequence[Tuple[int, int]]] = None,
        compute_dtype: Optional[str] = None,
        max_pages_per_chunk: Optional[int] = None,
        values: Optional[Any] = None,
        streaming_qr: Optional[bool] = None,
        streaming_scratch_budget_mb: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Vectorized batched Thin-QR + box + forward-PSD ellipsoid fitting in PyTorch.

        Accepts ``keys`` of shape ``[B, H, S, D]`` (or ``[H, S, D]``), and optional
        ``values`` of shape ``[B, H, S, D_v]`` (or ``[H, S, D_v]``).
        Uses residual-pivoted twice-reorthogonalized batched MGS per page and
        ZERO ``Sigma^{-1/2}`` matrix inversion.
        When chunking or ``streaming_qr=True`` is active, pre-allocates output tensors
        and writes chunk slices in-place while explicitly releasing chunk scratch.
        """
        import torch

        eff_dtype_name = str(compute_dtype or self.compute_dtype).strip().lower()
        if eff_dtype_name not in ("float64", "float32"):
            raise ValueError(f"compute_dtype must be 'float64' or 'float32', got {eff_dtype_name!r}")
        work_dtype = torch.float32 if eff_dtype_name == "float32" else torch.float64
        elem_bytes = 4 if work_dtype == torch.float32 else 8
        eff_streaming = self.streaming_qr if streaming_qr is None else bool(streaming_qr)

        k = keys.detach()
        if k.ndim == 3:
            k = k.unsqueeze(0)
        if k.ndim != 4:
            raise ValueError(f"Expected 3D or 4D keys tensor, got shape {tuple(k.shape)}")

        bsz, n_heads, seq_len, dim = k.shape
        v_det: Optional[Any] = None
        d_v = 0
        if values is not None:
            v_det = values.detach()
            if v_det.ndim == 3:
                v_det = v_det.unsqueeze(0)
            if v_det.ndim != 4 or v_det.shape[:3] != (bsz, n_heads, seq_len):
                raise ValueError(
                    f"Expected values shape ({bsz}, {n_heads}, {seq_len}, D_v), got {tuple(v_det.shape)}"
                )
            d_v = int(v_det.shape[-1])

        if page_spans is None:
            bs = max(1, int(block_size))
            spans = [(s, min(seq_len, s + bs)) for s in range(0, seq_len, bs)]
        else:
            spans = [(int(s), int(e)) for s, e in page_spans]
        n_pages = len(spans)
        if n_pages == 0:
            raise ValueError("At least one page span is required")

        max_len = max(e - s for s, e in spans)
        if max_len <= 0:
            raise ValueError("Empty page span")
        r_eff = min(self.rank, max_len, dim)
        eff_chunk = self.resolve_streaming_chunk_size(
            bsz=bsz,
            n_heads=n_heads,
            max_len=max_len,
            dim=dim,
            rank=r_eff,
            elem_bytes=elem_bytes,
            max_pages_per_chunk=max_pages_per_chunk,
            streaming_qr=eff_streaming,
            streaming_scratch_budget_mb=streaming_scratch_budget_mb,
            has_values=(v_det is not None),
            d_val=d_v,
        )

        all_valid_py = all((e - s) == max_len for s, e in spans)
        all_uniform = (n_pages * max_len == seq_len) and all(
            s == pid * max_len and e == s + max_len for pid, (s, e) in enumerate(spans)
        )
        eps_f32 = 1.1920929e-7

        def _batched_mgs_reorth(c_mat: Any, r_cols: int, orig_norms_sq: Any) -> Any:
            # Residual-pivoted twice-reorthogonalized batched MGS on [M, L, D] -> [M, r_cols, D].
            m_b, l_b, d_b = c_mat.shape
            res = c_mat.clone()
            q_buf = torch.zeros((m_b, r_cols, d_b), dtype=c_mat.dtype, device=c_mat.device)
            abs_tol = (
                max(float(self.tol_ortho), 1e-12)
                if c_mat.dtype == torch.float64
                else max(float(self.tol_ortho), 1e-7)
            )
            rel_tol = 1e-11 if c_mat.dtype == torch.float64 else 1e-5
            orig_nrm = torch.sqrt(orig_norms_sq.reshape(m_b, l_b).clamp_min(0.0))
            tol_row = torch.clamp(rel_tol * orig_nrm, min=abs_tol)
            used_mask = torch.zeros((m_b, l_b), dtype=torch.bool, device=c_mat.device)
            active = torch.ones((m_b,), dtype=torch.bool, device=c_mat.device)
            batch_idx = torch.arange(m_b, dtype=torch.long, device=c_mat.device)
            for j in range(r_cols):
                res_sq = (res * res).sum(dim=-1)
                res_nrm = torch.sqrt(res_sq.clamp_min(0.0))
                eligible = (res_nrm > tol_row) & (~used_mask)
                active = active & eligible.any(dim=-1)
                if not bool(active.any().item()):
                    break
                elig_sq = torch.where(eligible, res_sq, -1.0)
                best_t = elig_sq.argmax(dim=-1)
                used_mask[batch_idx, best_t] = True
                v = res[batch_idx, best_t, :]
                v_orig_tol = tol_row[batch_idx, best_t].unsqueeze(-1)
                if j > 0:
                    q_prev = q_buf[:, :j, :]
                    q_prev_t = q_prev.transpose(-1, -2)
                    for _pass in range(2):
                        dots = torch.bmm(q_prev, v.unsqueeze(-1))
                        v = v - torch.bmm(q_prev_t, dots).squeeze(-1)
                    del q_prev, q_prev_t, dots
                nrm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
                keep_v = active.unsqueeze(-1) & (nrm > v_orig_tol)
                v = torch.where(keep_v, v / nrm.clamp_min(abs_tol), 0.0)
                active = active & keep_v.squeeze(-1)
                q_buf[:, j, :] = v
                v_col = v.unsqueeze(-1)
                v_row = v.unsqueeze(-2)
                for _pass in range(2):
                    proj_res = torch.bmm(res, v_col)
                    res = res - proj_res * v_row
                del res_sq, res_nrm, eligible, elig_sq, best_t, v, v_orig_tol, nrm, keep_v, v_col, v_row, proj_res
            out_q = q_buf.contiguous()
            del res, q_buf, orig_nrm, tol_row, used_mask, active, batch_idx
            return out_q

        def _pack_spans_vec(k_src: Any, sp_list: Sequence[Tuple[int, int]]) -> Tuple[Any, Any, Any, Optional[Any]]:
            p_n = len(sp_list)
            idx_list: List[int] = []
            vm_list: List[bool] = []
            cnt_list: List[float] = []
            for s_i, e_i in sp_list:
                ln = e_i - s_i
                if ln <= 0:
                    raise ValueError(f"Empty page span ({s_i}, {e_i})")
                idx_list.extend(range(s_i, e_i))
                if ln < max_len:
                    idx_list.extend([s_i] * (max_len - ln))
                vm_list.extend([True] * ln + [False] * (max_len - ln))
                cnt_list.append(float(ln))
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=k_src.device)
            vm_t = torch.tensor(vm_list, dtype=torch.bool, device=k_src.device).view(p_n, max_len)
            cnt_t = torch.tensor(cnt_list, dtype=work_dtype, device=k_src.device)
            pg_t = k_src.index_select(-2, idx_t).reshape(bsz, n_heads, p_n, max_len, dim)
            pg_t = torch.where(vm_t.view(1, 1, p_n, max_len, 1), pg_t, 0.0)
            return pg_t, vm_t, cnt_t, idx_t

        if eff_chunk is None or (n_pages <= eff_chunk and not eff_streaming):
            k_work = k.to(dtype=work_dtype)
            sum_v_norm: Optional[Any] = None
            max_v_norm: Optional[Any] = None
            v_centroid: Optional[Any] = None
            v_radius: Optional[Any] = None
            if all_uniform:
                paged = k_work.reshape(bsz, n_heads, n_pages, max_len, dim)
                valid_mask = torch.ones((n_pages, max_len), dtype=torch.bool, device=k.device)
                counts = torch.full((n_pages,), float(max_len), dtype=work_dtype, device=k.device)
                mu = paged.mean(dim=-2)  # [B, H, P, D]
                k_min = paged.min(dim=-2).values
                k_max = paged.max(dim=-2).values
                m_box = 0.5 * (k_min + k_max)
                r_box = 0.5 * (k_max - k_min)

                centered = paged - mu.unsqueeze(-2)  # [B, H, P, L, D]
                centered_sq = centered * centered
                sigma_diag = centered_sq.mean(dim=-2)  # [B, H, P, D]
                s_diag = sigma_diag + self.ridge

                qforms = torch.matmul(centered_sq, (1.0 / s_diag).unsqueeze(-1)).squeeze(-1)
                rho_c = torch.sqrt(qforms.clamp_min(0.0)).max(dim=-1).values

                max_key_norm = torch.linalg.vector_norm(paged, dim=-1).max(dim=-1).values
                c_norms_sq = centered_sq.sum(dim=-1)
                max_centered_norm = torch.sqrt(c_norms_sq.max(dim=-1).values.clamp_min(0.0))
                if v_det is not None:
                    v_paged_vec = v_det.to(dtype=work_dtype).reshape(bsz, n_heads, n_pages, max_len, d_v)
                    v_norms_p = torch.linalg.vector_norm(v_paged_vec, dim=-1)
                    sum_v_norm = v_norms_p.sum(dim=-1)
                    max_v_norm = v_norms_p.max(dim=-1).values
                    v_centroid = v_paged_vec.mean(dim=-2)
                    v_radius = (
                        torch.linalg.vector_norm(v_paged_vec - v_centroid.unsqueeze(-2), dim=-1)
                        .max(dim=-1)
                        .values
                    )
                    del v_paged_vec, v_norms_p
            else:
                paged, valid_mask, counts, idx_t_full = _pack_spans_vec(k_work, spans)

                vm = valid_mask.view(1, 1, n_pages, max_len, 1)
                cnt_view = counts.view(1, 1, n_pages, 1)

                mu = paged.sum(dim=-2) / cnt_view
                pos_inf = torch.tensor(float("inf"), dtype=work_dtype, device=k.device)
                neg_inf = torch.tensor(float("-inf"), dtype=work_dtype, device=k.device)
                k_min = torch.where(vm, paged, pos_inf).min(dim=-2).values
                k_max = torch.where(vm, paged, neg_inf).max(dim=-2).values
                m_box = 0.5 * (k_min + k_max)
                r_box = 0.5 * (k_max - k_min)

                centered = torch.where(vm, paged - mu.unsqueeze(-2), 0.0)
                centered_sq = centered * centered
                sigma_diag = centered_sq.sum(dim=-2) / cnt_view
                s_diag = sigma_diag + self.ridge

                qforms = torch.matmul(centered_sq, (1.0 / s_diag).unsqueeze(-1)).squeeze(-1)
                rho_c = torch.sqrt(qforms.clamp_min(0.0)).max(dim=-1).values

                max_key_norm = torch.linalg.vector_norm(paged, dim=-1).max(dim=-1).values
                c_norms_sq = centered_sq.sum(dim=-1)
                max_centered_norm = torch.sqrt(c_norms_sq.max(dim=-1).values.clamp_min(0.0))
                if v_det is not None:
                    v_work = v_det.to(dtype=work_dtype)
                    v_paged_vec = v_work.index_select(-2, idx_t_full).reshape(
                        bsz, n_heads, n_pages, max_len, d_v
                    )
                    v_paged_vec = torch.where(vm, v_paged_vec, 0.0)
                    v_norms_p = torch.linalg.vector_norm(v_paged_vec, dim=-1)
                    sum_v_norm = v_norms_p.sum(dim=-1)
                    max_v_norm = v_norms_p.max(dim=-1).values
                    v_centroid = v_paged_vec.sum(dim=-2) / cnt_view
                    v_diff = torch.where(vm, v_paged_vec - v_centroid.unsqueeze(-2), 0.0)
                    v_radius = torch.linalg.vector_norm(v_diff, dim=-1).max(dim=-1).values
                    del v_work, v_paged_vec, v_norms_p, v_diff
                del vm, cnt_view, pos_inf, neg_inf, idx_t_full

            if work_dtype == torch.float32:
                r_box = r_box + (2.0 * eps_f32) * torch.maximum(k_min.abs(), k_max.abs())
            del k_work, paged, k_min, k_max, centered_sq, s_diag, qforms

            centered_flat = centered.reshape(-1, max_len, dim)
            v_r_flat = _batched_mgs_reorth(centered_flat, r_eff, c_norms_sq)  # [M, r_eff, D]
            del centered
            v_r = v_r_flat.reshape(bsz, n_heads, n_pages, r_eff, dim)

            # Projected coordinates [B, H, P, L, r_eff] and residual delta_perp [B, H, P] via BLAS bmm
            vr_flat_t = v_r_flat.transpose(-1, -2)
            proj_flat = torch.bmm(centered_flat, vr_flat_t)  # [M, L, r_eff]
            recon_flat = torch.bmm(proj_flat, v_r_flat)  # [M, L, D]
            perp_flat = centered_flat - recon_flat
            del centered_flat, recon_flat
            if not all_uniform:
                perp_flat = torch.where(valid_mask.repeat(bsz * n_heads, 1).unsqueeze(-1), perp_flat, 0.0)
            proj_coords = proj_flat.reshape(bsz, n_heads, n_pages, max_len, r_eff)
            del proj_flat
            r_perp_norms = torch.linalg.vector_norm(perp_flat.reshape(bsz, n_heads, n_pages, max_len, dim), dim=-1)
            delta_perp = r_perp_norms.max(dim=-1).values
            centered_norms = torch.sqrt(c_norms_sq.clamp_min(0.0))
            del c_norms_sq

            leak_flat = torch.bmm(perp_flat, vr_flat_t)
            del perp_flat
            orth_leak = torch.linalg.vector_norm(
                leak_flat.reshape(bsz, n_heads, n_pages, max_len, r_eff), dim=-1
            ).max(dim=-1).values
            gram_mat = torch.bmm(v_r_flat, vr_flat_t)
            vr_active = (v_r_flat.abs().amax(dim=-1) > 0).to(dtype=work_dtype)
            gram_defect = torch.linalg.matrix_norm(
                gram_mat - torch.diag_embed(vr_active), ord="fro"
            ).reshape(bsz, n_heads, n_pages)
            del vr_flat_t, leak_flat, gram_mat, vr_active, v_r_flat

            res_single: Dict[str, Any] = {
                "spans": spans,
                "counts": counts,
                "valid_mask": valid_mask,
                "all_valid": all_valid_py,
                "mu": mu,
                "m_box": m_box,
                "r_box": r_box,
                "sigma_diag": sigma_diag,
                "rho_c": rho_c,
                "v_r": v_r,
                "proj_coords": proj_coords,
                "delta_perp": delta_perp,
                "r_perp_norms": r_perp_norms,
                "centered_norms": centered_norms,
                "max_key_norm": max_key_norm,
                "max_centered_norm": max_centered_norm,
                "orth_leak": orth_leak,
                "gram_defect": gram_defect,
                "ridge": self.ridge,
                "compute_dtype": eff_dtype_name,
            }
            if sum_v_norm is not None and max_v_norm is not None:
                res_single["sum_v_norm"] = sum_v_norm
                res_single["max_v_norm"] = max_v_norm
            if v_centroid is not None and v_radius is not None:
                res_single["v_centroid"] = v_centroid
                res_single["v_radius"] = v_radius
            return res_single

        # Streaming in-place chunked low-VRAM path: pre-allocates outputs and releases chunk scratch per iteration
        chunk_sz = min(n_pages, eff_chunk)
        pos_inf = torch.tensor(float("inf"), dtype=work_dtype, device=k.device)
        neg_inf = torch.tensor(float("-inf"), dtype=work_dtype, device=k.device)

        out_vm = torch.empty((n_pages, max_len), dtype=torch.bool, device=k.device)
        out_cnt = torch.empty((n_pages,), dtype=work_dtype, device=k.device)
        out_mu = torch.empty((bsz, n_heads, n_pages, dim), dtype=work_dtype, device=k.device)
        out_mbox = torch.empty((bsz, n_heads, n_pages, dim), dtype=work_dtype, device=k.device)
        out_rbox = torch.empty((bsz, n_heads, n_pages, dim), dtype=work_dtype, device=k.device)
        out_sdiag = torch.empty((bsz, n_heads, n_pages, dim), dtype=work_dtype, device=k.device)
        out_rhoc = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_vr = torch.empty((bsz, n_heads, n_pages, r_eff, dim), dtype=work_dtype, device=k.device)
        out_proj = torch.empty((bsz, n_heads, n_pages, max_len, r_eff), dtype=work_dtype, device=k.device)
        out_dperp = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_rpn = torch.empty((bsz, n_heads, n_pages, max_len), dtype=work_dtype, device=k.device)
        out_cn = torch.empty((bsz, n_heads, n_pages, max_len), dtype=work_dtype, device=k.device)
        out_mkn = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_mcn = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_leak = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_gram = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device)
        out_svn = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device) if v_det is not None else None
        out_mvn = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device) if v_det is not None else None
        out_vcen = torch.empty((bsz, n_heads, n_pages, d_v), dtype=work_dtype, device=k.device) if v_det is not None else None
        out_vrad = torch.empty((bsz, n_heads, n_pages), dtype=work_dtype, device=k.device) if v_det is not None else None

        for p0 in range(0, n_pages, chunk_sz):
            p1 = min(n_pages, p0 + chunk_sz)
            sub_spans = spans[p0:p1]
            p_c = len(sub_spans)
            for s, e in sub_spans:
                if e - s <= 0:
                    raise ValueError(f"Empty page span ({s}, {e})")
            c_all_full = all((e - s) == max_len for s, e in sub_spans)
            c_contig = c_all_full and all(
                sub_spans[i][0] == sub_spans[0][0] + i * max_len for i in range(p_c)
            )
            if c_contig:
                paged = (
                    k[:, :, sub_spans[0][0] : sub_spans[-1][1], :]
                    .to(dtype=work_dtype)
                    .reshape(bsz, n_heads, p_c, max_len, dim)
                )
                vm_c = torch.ones((p_c, max_len), dtype=torch.bool, device=k.device)
                cnt_c = torch.full((p_c,), float(max_len), dtype=work_dtype, device=k.device)
                if v_det is not None and out_svn is not None and out_mvn is not None and out_vcen is not None and out_vrad is not None:
                    vp_vec = (
                        v_det[:, :, sub_spans[0][0] : sub_spans[-1][1], :]
                        .to(dtype=work_dtype)
                        .reshape(bsz, n_heads, p_c, max_len, d_v)
                    )
                    vp_c = torch.linalg.vector_norm(vp_vec, dim=-1)
                    out_svn[:, :, p0:p1] = vp_c.sum(dim=-1)
                    out_mvn[:, :, p0:p1] = vp_c.max(dim=-1).values
                    vc_c = vp_vec.mean(dim=-2)
                    out_vcen[:, :, p0:p1, :] = vc_c
                    out_vrad[:, :, p0:p1] = (
                        torch.linalg.vector_norm(vp_vec - vc_c.unsqueeze(-2), dim=-1)
                        .max(dim=-1)
                        .values
                    )
                    del vp_vec, vp_c, vc_c
            else:
                s_min = min(s for s, _ in sub_spans)
                e_max = max(e for _, e in sub_spans)
                k_slice = k[:, :, s_min:e_max, :].to(dtype=work_dtype)
                rel_spans = [(s - s_min, e - s_min) for s, e in sub_spans]
                paged, vm_c, cnt_c, rel_idx_t = _pack_spans_vec(k_slice, rel_spans)
                del k_slice
                if v_det is not None and out_svn is not None and out_mvn is not None and out_vcen is not None and out_vrad is not None:
                    v_sl = v_det[:, :, s_min:e_max, :].to(dtype=work_dtype)
                    vp_vec = v_sl.index_select(-2, rel_idx_t).reshape(bsz, n_heads, p_c, max_len, d_v)
                    vm_v = vm_c.view(1, 1, p_c, max_len, 1)
                    vp_vec = torch.where(vm_v, vp_vec, 0.0)
                    vp_c = torch.linalg.vector_norm(vp_vec, dim=-1)
                    out_svn[:, :, p0:p1] = vp_c.sum(dim=-1)
                    out_mvn[:, :, p0:p1] = vp_c.max(dim=-1).values
                    if c_all_full:
                        vc_c = vp_vec.mean(dim=-2)
                        out_vrad[:, :, p0:p1] = (
                            torch.linalg.vector_norm(vp_vec - vc_c.unsqueeze(-2), dim=-1)
                            .max(dim=-1)
                            .values
                        )
                    else:
                        vc_c = vp_vec.sum(dim=-2) / cnt_c.view(1, 1, p_c, 1)
                        vdiff_c = torch.where(vm_v, vp_vec - vc_c.unsqueeze(-2), 0.0)
                        out_vrad[:, :, p0:p1] = torch.linalg.vector_norm(vdiff_c, dim=-1).max(dim=-1).values
                        del vdiff_c
                    out_vcen[:, :, p0:p1, :] = vc_c
                    del v_sl, vp_vec, vm_v, vp_c, vc_c
                del rel_idx_t

            out_vm[p0:p1, :] = vm_c
            out_cnt[p0:p1] = cnt_c
            vm = vm_c.view(1, 1, p_c, max_len, 1)
            cnt_view = cnt_c.view(1, 1, p_c, 1)

            if c_all_full:
                mu_c = paged.mean(dim=-2)
                k_min_c = paged.min(dim=-2).values
                k_max_c = paged.max(dim=-2).values
                centered_c = paged - mu_c.unsqueeze(-2)
                centered_sq_c = centered_c * centered_c
                sdiag_c = centered_sq_c.mean(dim=-2)
                mkn_c = torch.linalg.vector_norm(paged, dim=-1).max(dim=-1).values
                c_norms_sq_c = centered_sq_c.sum(dim=-1)
                mcn_c = torch.sqrt(c_norms_sq_c.max(dim=-1).values.clamp_min(0.0))
            else:
                mu_c = paged.sum(dim=-2) / cnt_view
                k_min_c = torch.where(vm, paged, pos_inf).min(dim=-2).values
                k_max_c = torch.where(vm, paged, neg_inf).max(dim=-2).values
                centered_c = torch.where(vm, paged - mu_c.unsqueeze(-2), 0.0)
                centered_sq_c = centered_c * centered_c
                sdiag_c = centered_sq_c.sum(dim=-2) / cnt_view
                mkn_c = torch.linalg.vector_norm(torch.where(vm, paged, 0.0), dim=-1).max(dim=-1).values
                c_norms_sq_c = centered_sq_c.sum(dim=-1)
                mcn_c = torch.sqrt(c_norms_sq_c.max(dim=-1).values.clamp_min(0.0))

            del paged, vm, cnt_view
            out_mu[:, :, p0:p1, :] = mu_c
            out_sdiag[:, :, p0:p1, :] = sdiag_c
            out_mkn[:, :, p0:p1] = mkn_c
            out_mcn[:, :, p0:p1] = mcn_c

            mbox_c = 0.5 * (k_min_c + k_max_c)
            rbox_c = 0.5 * (k_max_c - k_min_c)
            if work_dtype == torch.float32:
                # Account for float64->float32 cast + 0.5*(k_max - k_min) ULP rounding
                rbox_c = rbox_c + (2.0 * eps_f32) * torch.maximum(k_min_c.abs(), k_max_c.abs())
            out_mbox[:, :, p0:p1, :] = mbox_c
            out_rbox[:, :, p0:p1, :] = rbox_c
            del mu_c, k_min_c, k_max_c, mbox_c, rbox_c, mkn_c, mcn_c

            s_eff_c = sdiag_c + self.ridge
            qforms_c = torch.matmul(centered_sq_c, (1.0 / s_eff_c).unsqueeze(-1)).squeeze(-1)
            out_rhoc[:, :, p0:p1] = torch.sqrt(qforms_c.clamp_min(0.0)).max(dim=-1).values
            del sdiag_c, centered_sq_c, s_eff_c, qforms_c

            c_flat = centered_c.reshape(-1, max_len, dim)
            del centered_c
            vr_flat = _batched_mgs_reorth(c_flat, r_eff, c_norms_sq_c)
            out_vr[:, :, p0:p1, :, :] = vr_flat.reshape(bsz, n_heads, p_c, r_eff, dim)

            vr_flat_t = vr_flat.transpose(-1, -2)
            proj_flat = torch.bmm(c_flat, vr_flat_t)
            recon_flat = torch.bmm(proj_flat, vr_flat)
            perp_flat = c_flat - recon_flat
            del c_flat, recon_flat
            if not c_all_full:
                perp_flat = torch.where(vm_c.repeat(bsz * n_heads, 1).unsqueeze(-1), perp_flat, 0.0)
            del vm_c, cnt_c
            out_proj[:, :, p0:p1, :, :] = proj_flat.reshape(bsz, n_heads, p_c, max_len, r_eff)
            del proj_flat
            rpn_c = torch.linalg.vector_norm(perp_flat.reshape(bsz, n_heads, p_c, max_len, dim), dim=-1)
            out_rpn[:, :, p0:p1, :] = rpn_c
            out_dperp[:, :, p0:p1] = rpn_c.max(dim=-1).values
            del rpn_c
            out_cn[:, :, p0:p1, :] = torch.sqrt(c_norms_sq_c.clamp_min(0.0))
            del c_norms_sq_c

            leak_flat = torch.bmm(perp_flat, vr_flat_t)
            del perp_flat
            out_leak[:, :, p0:p1] = torch.linalg.vector_norm(
                leak_flat.reshape(bsz, n_heads, p_c, max_len, r_eff), dim=-1
            ).max(dim=-1).values
            del leak_flat
            gram_c_mat = torch.bmm(vr_flat, vr_flat_t)
            vr_c_act = (vr_flat.abs().amax(dim=-1) > 0).to(dtype=work_dtype)
            out_gram[:, :, p0:p1] = torch.linalg.matrix_norm(
                gram_c_mat - torch.diag_embed(vr_c_act), ord="fro"
            ).reshape(bsz, n_heads, p_c)
            del vr_flat, vr_flat_t, gram_c_mat, vr_c_act

        del pos_inf, neg_inf

        out: Dict[str, Any] = {
            "spans": spans,
            "counts": out_cnt,
            "valid_mask": out_vm,
            "all_valid": all_valid_py,
            "mu": out_mu,
            "m_box": out_mbox,
            "r_box": out_rbox,
            "sigma_diag": out_sdiag,
            "rho_c": out_rhoc,
            "v_r": out_vr,
            "proj_coords": out_proj,
            "delta_perp": out_dperp,
            "r_perp_norms": out_rpn,
            "centered_norms": out_cn,
            "max_key_norm": out_mkn,
            "max_centered_norm": out_mcn,
            "orth_leak": out_leak,
            "gram_defect": out_gram,
            "ridge": self.ridge,
            "compute_dtype": eff_dtype_name,
        }
        if out_svn is not None and out_mvn is not None:
            out["sum_v_norm"] = out_svn
            out["max_v_norm"] = out_mvn
        if out_vcen is not None and out_vrad is not None:
            out["v_centroid"] = out_vcen
            out["v_radius"] = out_vrad
        out["streaming_chunk_size"] = int(chunk_sz)
        return out

    def upper_bounds_batched_torch(
        self,
        queries: Any,
        batched_summary: Mapping[str, Any],
        *,
        compute_dtype: Optional[str] = None,
        max_pages_per_chunk: Optional[int] = None,
        cert_mode: Optional[str] = None,
        conformal_tau: Optional[float] = None,
        use_bonferroni: Optional[bool] = None,
        num_omitted_pages: Optional[int] = None,
        conformal_alpha: Optional[float] = None,
        streaming_qr: Optional[bool] = None,
        streaming_scratch_budget_mb: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Vectorized dual subspace + box + ellipsoid upper bounds ``[B, H, Q, P]``."""
        import torch

        eff_mode = str(cert_mode or self.cert_mode).strip().lower()
        if eff_mode not in ("legacy", "tight_r2", "tight_r2_bonferroni"):
            raise ValueError(
                f"cert_mode must be 'legacy', 'tight_r2', or 'tight_r2_bonferroni', got {eff_mode!r}"
            )
        eff_bonf = (
            (self.use_bonferroni if use_bonferroni is None else bool(use_bonferroni))
            or eff_mode == "tight_r2_bonferroni"
        )
        eff_alpha = (
            self.conformal_alpha
            if conformal_alpha is None
            else _require_finite_float(conformal_alpha, "conformal_alpha")
        )

        eff_dtype_name = str(
            compute_dtype or batched_summary.get("compute_dtype") or self.compute_dtype
        ).strip().lower()
        if eff_dtype_name not in ("float64", "float32"):
            raise ValueError(f"compute_dtype must be 'float64' or 'float32', got {eff_dtype_name!r}")
        work_dtype = torch.float32 if eff_dtype_name == "float32" else torch.float64
        elem_bytes = 4 if work_dtype == torch.float32 else 8

        q = queries.detach().to(dtype=work_dtype)
        if q.ndim == 3:
            q = q.unsqueeze(0)
        if q.ndim != 4:
            raise ValueError(f"Expected 3D or 4D queries tensor, got shape {tuple(q.shape)}")

        bsz, n_hq, n_q, dim = q.shape
        mu = batched_summary["mu"].to(dtype=work_dtype)  # [B, H_kv, P, D]
        n_hkv = int(mu.shape[1])
        if n_hq != n_hkv:
            if n_hq % n_hkv != 0:
                raise ValueError(f"Query heads {n_hq} not divisible by KV heads {n_hkv}")
            n_rep = n_hq // n_hkv
            q_view = q.view(bsz, n_hkv, n_rep, n_q, dim).reshape(bsz, n_hkv, n_rep * n_q, dim)
        else:
            n_rep = 1
            q_view = q

        m_box = batched_summary["m_box"].to(dtype=work_dtype)
        r_box = batched_summary["r_box"].to(dtype=work_dtype)
        sigma_diag = batched_summary["sigma_diag"].to(dtype=work_dtype)
        rho_c = batched_summary["rho_c"].to(dtype=work_dtype)
        v_r = batched_summary["v_r"].to(dtype=work_dtype)
        proj_coords = batched_summary["proj_coords"].to(dtype=work_dtype)
        delta_perp = batched_summary["delta_perp"].to(dtype=work_dtype)
        valid_mask = batched_summary["valid_mask"]
        max_centered_norm = batched_summary["max_centered_norm"].to(dtype=work_dtype)
        max_key_norm = batched_summary["max_key_norm"].to(dtype=work_dtype)
        r_perp_norms = batched_summary.get("r_perp_norms")
        centered_norms = batched_summary.get("centered_norms")
        if r_perp_norms is not None:
            r_perp_norms = r_perp_norms.to(dtype=work_dtype)
        if centered_norms is not None:
            centered_norms = centered_norms.to(dtype=work_dtype)
        orth_leak = batched_summary.get("orth_leak")
        if orth_leak is not None:
            orth_leak = orth_leak.to(dtype=work_dtype)
        gram_defect_sum = batched_summary.get("gram_defect")
        if gram_defect_sum is not None:
            gram_defect_sum = gram_defect_sum.to(dtype=work_dtype)
        ridge = float(batched_summary["ridge"])

        q_norm = torch.linalg.vector_norm(q_view, dim=-1, keepdim=True)  # [B, H_kv, Q_tot, 1]
        abs_q = q_view.abs()
        q_sq = q_view * q_view
        n_pages = int(mu.shape[2])
        n_q_tot = int(q_view.shape[2])
        r_eff = int(v_r.shape[3])
        max_len = int(valid_mask.shape[-1])
        use_tight_r2 = eff_mode in ("tight_r2", "tight_r2_bonferroni") and r_perp_norms is not None
        m_omit_eff = (
            max(1, int(num_omitted_pages))
            if num_omitted_pages is not None
            else (max(1, n_pages) if eff_bonf else 1)
        )
        eff_tau = (
            spherical_conformal_tau(dim, r_eff, alpha=eff_alpha, num_omitted_pages=m_omit_eff)
            if (conformal_tau is None and self.conformal_tau is None)
            else float(conformal_tau if conformal_tau is not None else self.conformal_tau)
        )

        if work_dtype == torch.float32:
            eps_coef = gamma_f32(dim + max_len + r_eff + 16)
            gamma_proj = eps_coef
            abs_floor = 1e-12
        else:
            eps_coef = 1e-11
            gamma_proj = gamma_f64(dim + max_len + r_eff + 16, safety_factor=2.0, min_floor=0.0)
            abs_floor = 1e-30

        eff_chunk = self.resolve_streaming_chunk_size(
            bsz=bsz,
            n_heads=n_hkv,
            max_len=max_len,
            dim=dim,
            rank=r_eff,
            elem_bytes=elem_bytes,
            max_pages_per_chunk=max_pages_per_chunk,
            streaming_qr=streaming_qr,
            streaming_scratch_budget_mb=streaming_scratch_budget_mb,
            n_queries=n_q_tot,
        )
        chunk_sz = eff_chunk if (eff_chunk is not None and n_pages > eff_chunk) else n_pages
        is_chunked = chunk_sz < n_pages
        if is_chunked:
            u_subspace = torch.empty((bsz, n_hkv, n_q_tot, n_pages), dtype=work_dtype, device=q.device)
            u_box = torch.empty((bsz, n_hkv, n_q_tot, n_pages), dtype=work_dtype, device=q.device)
            u_ellip = torch.empty((bsz, n_hkv, n_q_tot, n_pages), dtype=work_dtype, device=q.device)
            u_star = torch.empty((bsz, n_hkv, n_q_tot, n_pages), dtype=work_dtype, device=q.device)
            if use_tight_r2:
                pt_det_all = torch.empty((bsz, n_hkv, n_q_tot, n_pages, max_len), dtype=work_dtype, device=q.device)
                pt_conf_all = torch.empty((bsz, n_hkv, n_q_tot, n_pages, max_len), dtype=work_dtype, device=q.device)
                u_conf_all = torch.empty((bsz, n_hkv, n_q_tot, n_pages), dtype=work_dtype, device=q.device)
        all_valid = (
            bool(batched_summary["all_valid"])
            if "all_valid" in batched_summary
            else bool(valid_mask.all().item())
        )
        spans_opt = batched_summary.get("spans")
        neg_inf = None if all_valid else torch.tensor(float("-inf"), dtype=work_dtype, device=q.device)

        for p0 in range(0, n_pages, chunk_sz):
            p1 = min(n_pages, p0 + chunk_sz)
            pc = p1 - p0
            mu_c = mu[:, :, p0:p1, :]
            mbox_c = m_box[:, :, p0:p1, :]
            rbox_c = r_box[:, :, p0:p1, :]
            sdiag_c = sigma_diag[:, :, p0:p1, :]
            rhoc_c = rho_c[:, :, p0:p1]
            vr_c = v_r[:, :, p0:p1, :, :]
            proj_c = proj_coords[:, :, p0:p1, :, :]
            dperp_c = delta_perp[:, :, p0:p1]
            mcn_c = max_centered_norm[:, :, p0:p1]
            mkn_c = max_key_norm[:, :, p0:p1]
            vm_c = valid_mask[p0:p1, :]
            c_all_valid = (
                True
                if all_valid
                else (
                    all((spans_opt[pi][1] - spans_opt[pi][0]) == max_len for pi in range(p0, p1))
                    if isinstance(spans_opt, Sequence) and len(spans_opt) == n_pages
                    else bool(vm_c.all().item())
                )
            )

            # Direct BLAS matmul contractions avoid einsum overhead & large cat copies on CPU/GPU
            mu_c_t = mu_c.transpose(-1, -2)
            mbox_c_t = mbox_c.transpose(-1, -2)
            rbox_c_t = rbox_c.transpose(-1, -2)
            q_dot_mu = torch.matmul(q_view, mu_c_t)
            q_dot_mbox = torch.matmul(q_view, mbox_c_t)

            abs_q_mu_l1 = torch.matmul(abs_q, mu_c_t.abs())
            abs_q_box_l1 = torch.matmul(abs_q, mbox_c_t.abs() + rbox_c_t)
            box_margin = torch.matmul(abs_q, rbox_c_t)
            del mu_c_t, mbox_c_t, rbox_c_t
            if work_dtype == torch.float32:
                u_box_c = q_dot_mbox + box_margin + eps_coef * (abs_q_box_l1 + q_norm * mkn_c.unsqueeze(-2)) + abs_floor
            else:
                u_box_c = q_dot_mbox + box_margin + eps_coef * abs_q_box_l1 + abs_floor
            del q_dot_mbox, box_margin, abs_q_box_l1

            s_diag_c = sdiag_c + ridge
            ellip_q_norm = torch.sqrt(torch.matmul(q_sq, s_diag_c.transpose(-1, -2)).clamp_min(0.0))
            ellip_margin = rhoc_c.unsqueeze(-2) * ellip_q_norm
            if work_dtype == torch.float32:
                u_ellip_c = (
                    q_dot_mu
                    + ellip_margin
                    + eps_coef * (abs_q_mu_l1 + ellip_margin + q_norm * (mcn_c + mkn_c).unsqueeze(-2))
                    + abs_floor
                )
            else:
                u_ellip_c = q_dot_mu + ellip_margin + eps_coef * (abs_q_mu_l1 + ellip_margin) + abs_floor
            del s_diag_c, ellip_q_norm, ellip_margin

            q_proj = torch.matmul(
                q_view, vr_c.reshape(bsz, n_hkv, pc * r_eff, dim).transpose(-1, -2)
            ).view(bsz, n_hkv, n_q_tot, pc, r_eff)
            q_recon = torch.matmul(q_proj.transpose(2, 3), vr_c).transpose(2, 3)
            q_perp = q_view.unsqueeze(-2) - q_recon
            q_perp_norm = torch.linalg.vector_norm(q_perp, dim=-1)  # [B, H_kv, Q_tot, pc]
            q_proj_norm = torch.linalg.vector_norm(q_proj, dim=-1)  # [B, H_kv, Q_tot, pc]
            del q_recon, q_perp

            vr_c_flat = vr_c.reshape(-1, r_eff, dim)
            vr_gram = torch.bmm(vr_c_flat, vr_c_flat.transpose(-1, -2))
            vr_active = (vr_c_flat.abs().amax(dim=-1) > 0).to(dtype=work_dtype)
            gram_def_c = torch.linalg.matrix_norm(
                vr_gram - torch.diag_embed(vr_active), ord="fro"
            ).reshape(bsz, n_hkv, pc)
            del vr_c_flat, vr_gram, vr_active
            if gram_defect_sum is not None:
                gram_def_c = torch.maximum(gram_def_c, gram_defect_sum[:, :, p0:p1])
            q_perp_leak = gram_def_c.unsqueeze(-2) * q_proj_norm  # ||V_r q_perp||_2 <= ||V_r V_r^T - I_r||_F ||q_proj||_2

            c_norms_c = torch.linalg.vector_norm(proj_c, dim=-1)  # [B, H_kv, pc, L]
            if not c_all_valid:
                c_norms_c = torch.where(vm_c.view(1, 1, pc, max_len), c_norms_c, 0.0)
            max_c_norm_c = c_norms_c.max(dim=-1).values  # [B, H_kv, pc]
            orth_leak_c = orth_leak[:, :, p0:p1].unsqueeze(-2) if orth_leak is not None else 0.0

            dots_proj = torch.matmul(q_proj.transpose(2, 3), proj_c.transpose(-1, -2)).transpose(2, 3)  # [B, H_kv, Q_tot, pc, L]
            del q_proj
            if not c_all_valid:
                dots_proj = torch.where(vm_c.view(1, 1, 1, pc, max_len), dots_proj, neg_inf)

            if work_dtype == torch.float32:
                eps_round = eps_coef * (
                    abs_q_mu_l1
                    + q_norm * (torch.maximum(mcn_c, max_c_norm_c) + mkn_c).unsqueeze(-2)
                    + q_proj_norm * max_c_norm_c.unsqueeze(-2)
                ) + abs_floor
            else:
                eps_round = (
                    eps_coef * (abs_q_mu_l1 + q_norm * torch.maximum(mcn_c, max_c_norm_c).unsqueeze(-2))
                    + gamma_proj * (q_proj_norm * max_c_norm_c.unsqueeze(-2))
                    + abs_floor
                )
            del abs_q_mu_l1

            if use_tight_r2:
                rpn_c = r_perp_norms[:, :, p0:p1, :].unsqueeze(2)  # [B, H_kv, 1, pc, L]
                c_norms_5d = c_norms_c.unsqueeze(2)  # [B, H_kv, 1, pc, L]
                orth_leak_5d = orth_leak[:, :, p0:p1].unsqueeze(-2).unsqueeze(-1) * q_proj_norm.unsqueeze(-1) if orth_leak is not None else 0.0
                cross_leak_pt = (
                    gram_def_c.unsqueeze(-2).unsqueeze(-1) * q_proj_norm.unsqueeze(-1) * c_norms_5d
                    + orth_leak_5d
                    + q_perp_leak.unsqueeze(-1) * c_norms_5d
                )
                base_qmu = (q_dot_mu + eps_round).unsqueeze(-1)
                base_pt = base_qmu + dots_proj + cross_leak_pt
                perp_term = q_perp_norm.unsqueeze(-1) * rpn_c
                pt_sub = base_pt + perp_term
                del cross_leak_pt, orth_leak_5d, c_norms_5d, rpn_c, dots_proj
                if centered_norms is not None:
                    cn_c = centered_norms[:, :, p0:p1, :].unsqueeze(2)
                    pt_ball = base_qmu + q_norm.unsqueeze(-1) * cn_c
                    pt_sub_tight = torch.minimum(pt_sub, pt_ball)
                    del cn_c, pt_ball
                else:
                    pt_sub_tight = pt_sub
                del base_qmu
                box_ell_c = torch.minimum(u_box_c, u_ellip_c).unsqueeze(-1)
                pt_det = torch.minimum(pt_sub_tight, box_ell_c)
                pt_conf = torch.minimum(base_pt + eff_tau * perp_term, box_ell_c)
                del pt_sub_tight, box_ell_c, base_pt, perp_term
                if not c_all_valid:
                    vm_5d = vm_c.view(1, 1, 1, pc, max_len)
                    pt_sub = torch.where(vm_5d, pt_sub, neg_inf)
                    pt_det = torch.where(vm_5d, pt_det, neg_inf)
                    pt_conf = torch.where(vm_5d, pt_conf, neg_inf)
                    del vm_5d
                u_sub_c = pt_sub.max(dim=-1).values
                u_star_c = pt_det.max(dim=-1).values
                u_conf_c = pt_conf.max(dim=-1).values
                del pt_sub
                if is_chunked:
                    pt_det_all[:, :, :, p0:p1, :] = pt_det
                    pt_conf_all[:, :, :, p0:p1, :] = pt_conf
                    u_conf_all[:, :, :, p0:p1] = u_conf_c
                    del pt_det, pt_conf, u_conf_c
                else:
                    pt_det_all = pt_det
                    pt_conf_all = pt_conf
                    u_conf_all = u_conf_c
            else:
                cross_leak_page = (
                    gram_def_c.unsqueeze(-2) * q_proj_norm * max_c_norm_c.unsqueeze(-2)
                    + orth_leak_c * q_proj_norm
                    + q_perp_leak * max_c_norm_c.unsqueeze(-2)
                )
                eps_sub = eps_round + cross_leak_page
                max_proj_dot = dots_proj.max(dim=-1).values
                u_sub_c = q_dot_mu + max_proj_dot + dperp_c.unsqueeze(-2) * q_perp_norm + eps_sub
                u_star_c = torch.minimum(u_sub_c, torch.minimum(u_box_c, u_ellip_c))
                del cross_leak_page, eps_sub, max_proj_dot, dots_proj

            del q_dot_mu, q_perp_norm, q_proj_norm, q_perp_leak, gram_def_c, c_norms_c, max_c_norm_c, eps_round
            if is_chunked:
                u_subspace[:, :, :, p0:p1] = u_sub_c
                u_box[:, :, :, p0:p1] = u_box_c
                u_ellip[:, :, :, p0:p1] = u_ellip_c
                u_star[:, :, :, p0:p1] = u_star_c
                del u_sub_c, u_box_c, u_ellip_c, u_star_c
            else:
                u_subspace = u_sub_c
                u_box = u_box_c
                u_ellip = u_ellip_c
                u_star = u_star_c

        if n_rep > 1:
            u_subspace = u_subspace.view(bsz, n_hq, n_q, n_pages)
            u_box = u_box.view(bsz, n_hq, n_q, n_pages)
            u_ellip = u_ellip.view(bsz, n_hq, n_q, n_pages)
            u_star = u_star.view(bsz, n_hq, n_q, n_pages)
        out_ub: Dict[str, Any] = {
            "u_subspace": u_subspace,
            "u_box": u_box,
            "u_ellip": u_ellip,
            "u_star": u_star,
            "use_bonferroni": bool(eff_bonf),
        }
        if use_tight_r2:
            if n_rep > 1:
                pt_det_all = pt_det_all.view(bsz, n_hq, n_q, n_pages, max_len)
                pt_conf_all = pt_conf_all.view(bsz, n_hq, n_q, n_pages, max_len)
                u_conf_all = u_conf_all.view(bsz, n_hq, n_q, n_pages)
            out_ub["per_tok_u_star"] = pt_det_all
            out_ub["per_tok_u_star_conf"] = pt_conf_all
            out_ub["u_star_conf"] = u_conf_all
            out_ub["conformal_tau"] = float(eff_tau)
        return out_ub

    def certify_omission_batched_torch(
        self,
        *,
        keys_layer: Any,
        query_tail: Any,
        ub_dict: Mapping[str, Any],
        pages: Sequence[ToolAlignedPageSpan],
        kept_tokens: Sequence[int],
        scale: float,
        compute_dtype: Optional[str] = None,
        compute_oracle: Optional[bool] = None,
        return_diag: bool = False,
        values_layer: Optional[Any] = None,
        batched_summary: Optional[Mapping[str, Any]] = None,
        use_bonferroni: Optional[bool] = None,
    ) -> Any:
        """Compute ``MultiHeadOmissionCertificate`` (with ``compute_oracle=False`` fast path).

        Reuses precomputed per-page value norms, centroids, and intra-page radii
        ``r_{V,c}`` from ``batched_summary`` whenever a page is fully omitted, while
        falling back to direct ``values_layer`` slicing for partial pages and kept tokens.
        All ``Cert-DeltaO`` and ``NormVal-Score`` terms reflect last-prefill-query scope.
        """
        import torch

        eff_dtype_name = str(compute_dtype or self.compute_dtype).strip().lower()
        if eff_dtype_name not in ("float64", "float32"):
            raise ValueError(f"compute_dtype must be 'float64' or 'float32', got {eff_dtype_name!r}")
        dt = torch.float32 if eff_dtype_name == "float32" else torch.float64
        eff_oracle = self.compute_oracle if compute_oracle is None else bool(compute_oracle)
        eff_bonf = (
            bool(use_bonferroni)
            if use_bonferroni is not None
            else bool(ub_dict.get("use_bonferroni", self.use_bonferroni))
        )

        q_last = query_tail[0, :, -1:, :].to(dtype=dt)
        h_q = int(q_last.shape[0])
        h_kv = int(keys_layer.shape[1])
        n_rep = h_q // h_kv
        s_len = int(keys_layer.shape[-2])
        dim_k = int(keys_layer.shape[-1])
        dev = keys_layer.device

        kept_flags = bytearray(s_len)
        for t in kept_tokens:
            ti = int(t)
            if 0 <= ti < s_len:
                kept_flags[ti] = 1

        omit_pages_info: List[Tuple[int, ToolAlignedPageSpan, int]] = []
        for pg in pages:
            omit_cnt = kept_flags[pg.tok_start : pg.tok_end].count(0)
            if omit_cnt > 0:
                omit_pages_info.append((len(omit_pages_info), pg, omit_cnt))
        omit_pages: List[Tuple[int, int]] = [(pg.page_id, oc) for _li, pg, oc in omit_pages_info]

        if not omit_pages or not kept_tokens:
            zero_v = [0.0] * h_q if values_layer is not None else ()
            empty_cert = MultiHeadOmissionCertificate.from_head_etas(
                [0.0] * h_q,
                page_etas=(),
                per_head_delta_o_l2_ub=zero_v,
                per_head_delta_o_rel_ub=zero_v,
                per_head_cert_delta_o_l2_ub=zero_v,
                per_head_norm_val_score_heur=zero_v,
            )
            if not return_diag:
                return empty_cert
            has_v = values_layer is not None
            return empty_cert, {
                "eta_det_p90": 0.0,
                "eta_det_max": 0.0,
                "eta_conf_p90": 0.0,
                "eta_oracle_p90": 0.0 if eff_oracle else None,
                "viol_det_max": 0.0 if eff_oracle else None,
                "conf_head_viol_rate": 0.0 if eff_oracle else None,
                "delta_u_rel_max": 0.0,
                "delta_o_l2_ub_mean": 0.0 if has_v else None,
                "delta_o_l2_ub_p90": 0.0 if has_v else None,
                "delta_o_l2_ub_max": 0.0 if has_v else None,
                "delta_o_l2_ub_topk4": 0.0 if has_v else None,
                "delta_o_l2_ub_kept_mean": 0.0 if has_v else None,
                "delta_o_l2_ub_kept_p90": 0.0 if has_v else None,
                "delta_o_l2_ub_kept_max": 0.0 if has_v else None,
                "delta_o_l2_ub_kept_topk4": 0.0 if has_v else None,
                "delta_o_rel_ub_mean": 0.0 if has_v else None,
                "delta_o_rel_ub_p90": 0.0 if has_v else None,
                "delta_o_rel_ub_max": 0.0 if has_v else None,
                "delta_o_rel_ub_topk4": 0.0 if has_v else None,
                "cert_delta_o_l2_ub_mean": 0.0 if has_v else None,
                "cert_delta_o_l2_ub_p90": 0.0 if has_v else None,
                "cert_delta_o_l2_ub_max": 0.0 if has_v else None,
                "cert_delta_o_l2_ub_topk4": 0.0 if has_v else None,
                "cert_delta_o_scope": "last_prefill_query_only" if has_v else None,
                "cert_delta_o_sound_unfloored": True if has_v else None,
                "norm_val_score_heur_mean": 0.0 if has_v else None,
                "norm_val_score_heur_p90": 0.0 if has_v else None,
                "norm_val_score_heur_max": 0.0 if has_v else None,
                "norm_val_score_heur_topk4": 0.0 if has_v else None,
                "norm_val_score_is_heuristic": True if has_v else None,
                "norm_val_score_sound_guarantee": False if has_v else None,
                "reused_batched_value_stats": False,
                "use_bonferroni": eff_bonf,
                "num_omitted_pages": 0,
                "ieee754_guard_applied": True,
            }

        kept_t = torch.tensor(list(kept_tokens), dtype=torch.long, device=dev)
        k_kept_kv = keys_layer[0].index_select(1, kept_t).to(dtype=dt)
        if n_rep > 1:
            kept_logits = torch.bmm(q_last.view(h_kv, n_rep, -1), k_kept_kv.transpose(-1, -2)).reshape(h_q, -1) * float(scale)
        else:
            kept_logits = torch.bmm(q_last, k_kept_kv.transpose(-1, -2)).squeeze(1) * float(scale)

        # Higham gamma_n guard for kept_logits lower bound and softmax summation in deterministic branch
        q_last_norm = torch.linalg.vector_norm(q_last, dim=-1)  # [H_q, 1]
        k_kept_norm = torch.linalg.vector_norm(k_kept_kv, dim=-1)  # [H_kv, K]
        if n_rep > 1:
            k_kept_norm_hq = k_kept_norm.repeat_interleave(n_rep, dim=0)
        else:
            k_kept_norm_hq = k_kept_norm
        g_dot = gamma_f32(dim_k + 16, safety_factor=8.0) if dt == torch.float32 else gamma_f64(dim_k + 16, safety_factor=8.0)
        kept_logits_det = kept_logits - (g_dot * abs(float(scale))) * (q_last_norm * k_kept_norm_hq)

        def _p90_rows(mat: Any) -> List[float]:
            n_cols = int(mat.shape[1])
            if n_cols == 0:
                return []
            if n_cols == 1:
                return mat[:, 0].tolist()
            pos = 0.90 * float(n_cols - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            frac = pos - float(lo)
            s_mat, _ = torch.sort(mat, dim=-1)
            if lo == hi:
                return s_mat[:, lo].tolist()
            return (s_mat[:, lo] * (1.0 - frac) + s_mat[:, hi] * frac).tolist()

        def _compute_kept_value_stats() -> Tuple[Any, Any, Any, Any]:
            assert values_layer is not None
            v_kept_raw = values_layer[0].index_select(1, kept_t)  # [H_kv, K, D_v]
            v_kept_f64 = v_kept_raw.to(dtype=torch.float64)
            w_kept_f64 = torch.softmax(kept_logits.to(dtype=torch.float64), dim=-1)
            if n_rep > 1:
                o_kept_f64 = torch.bmm(w_kept_f64.view(h_kv, n_rep, -1), v_kept_f64).reshape(h_q, -1)
            else:
                o_kept_f64 = torch.bmm(w_kept_f64.unsqueeze(1), v_kept_f64).squeeze(1)
            o_kept_vec = o_kept_f64.to(dtype=dt)
            o_kept_n = torch.linalg.vector_norm(o_kept_f64, dim=-1).to(dtype=dt)

            v_kept_norms_kv = torch.linalg.vector_norm(v_kept_raw.to(dtype=dt), dim=-1)  # [H_kv, K]
            v_kept_norms_hq = v_kept_norms_kv.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_kept_norms_kv
            v_max_k = v_kept_norms_hq.max(dim=-1).values
            mean_kept_vn = v_kept_norms_hq.mean(dim=-1)
            return o_kept_vec, o_kept_n, v_max_k, mean_kept_vn

        def _prepare_value_stats() -> Tuple[Any, Any, Any, Any, bool]:
            assert values_layer is not None
            n_op = len(omit_pages_info)
            d_v = int(values_layer.shape[-1])
            v_sum_pg = torch.zeros((h_q, n_op), dtype=dt, device=dev)
            v_max_pg = torch.zeros((h_q, n_op), dtype=dt, device=dev)
            v_cent_pg = torch.zeros((h_q, n_op, d_v), dtype=dt, device=dev)
            v_rad_pg = torch.zeros((h_q, n_op), dtype=dt, device=dev)

            max_pid = max(pg.page_id for _li, pg, _oc in omit_pages_info)
            has_bsum_norms = (
                batched_summary is not None
                and "sum_v_norm" in batched_summary
                and "max_v_norm" in batched_summary
                and int(batched_summary["sum_v_norm"].shape[1]) == h_kv
                and int(batched_summary["sum_v_norm"].shape[2]) > max_pid
            )
            has_bsum_cent = (
                batched_summary is not None
                and "v_centroid" in batched_summary
                and "v_radius" in batched_summary
                and int(batched_summary["v_centroid"].shape[1]) == h_kv
                and int(batched_summary["v_centroid"].shape[2]) > max_pid
                and int(batched_summary["v_centroid"].shape[-1]) == d_v
            )

            bs_norm_locs: List[int] = []
            bs_norm_pids: List[int] = []
            bs_cent_locs: List[int] = []
            bs_cent_pids: List[int] = []
            direct_full_by_len: Dict[int, List[Tuple[int, ToolAlignedPageSpan]]] = {}
            direct_partial: List[Tuple[int, List[int]]] = []

            for loc_i, pg, omit_cnt in omit_pages_info:
                is_full = omit_cnt == pg.length
                need_norm = not (is_full and has_bsum_norms)
                need_cent = not (is_full and has_bsum_cent)
                if not need_norm:
                    bs_norm_locs.append(loc_i)
                    bs_norm_pids.append(pg.page_id)
                if not need_cent:
                    bs_cent_locs.append(loc_i)
                    bs_cent_pids.append(pg.page_id)
                if need_norm or need_cent:
                    if is_full:
                        direct_full_by_len.setdefault(pg.length, []).append((loc_i, pg))
                    else:
                        toks = [ti for ti in range(pg.tok_start, pg.tok_end) if not kept_flags[ti]]
                        direct_partial.append((loc_i, toks))

            reused_bsum = False
            if bs_norm_pids:
                assert batched_summary is not None
                pids_t = torch.tensor(bs_norm_pids, dtype=torch.long, device=batched_summary["sum_v_norm"].device)
                locs_t = torch.tensor(bs_norm_locs, dtype=torch.long, device=dev)
                s_src = batched_summary["sum_v_norm"][0].index_select(1, pids_t).to(device=dev, dtype=dt)
                m_src = batched_summary["max_v_norm"][0].index_select(1, pids_t).to(device=dev, dtype=dt)
                if n_rep > 1:
                    s_src = s_src.repeat_interleave(n_rep, dim=0)
                    m_src = m_src.repeat_interleave(n_rep, dim=0)
                v_sum_pg[:, locs_t] = s_src
                v_max_pg[:, locs_t] = m_src
                reused_bsum = True

            if bs_cent_pids:
                assert batched_summary is not None
                pids_t = torch.tensor(bs_cent_pids, dtype=torch.long, device=batched_summary["v_centroid"].device)
                locs_t = torch.tensor(bs_cent_locs, dtype=torch.long, device=dev)
                c_src = batched_summary["v_centroid"][0].index_select(1, pids_t).to(device=dev, dtype=dt)
                r_src = batched_summary["v_radius"][0].index_select(1, pids_t).to(device=dev, dtype=dt)
                if n_rep > 1:
                    c_src = c_src.repeat_interleave(n_rep, dim=0)
                    r_src = r_src.repeat_interleave(n_rep, dim=0)
                v_cent_pg[:, locs_t, :] = c_src
                v_rad_pg[:, locs_t] = r_src
                reused_bsum = True

            if direct_full_by_len:
                for p_len, items in direct_full_by_len.items():
                    idx_all: List[int] = []
                    locs_len: List[int] = []
                    for loc_i, pg in items:
                        idx_all.extend(range(pg.tok_start, pg.tok_end))
                        locs_len.append(loc_i)
                    idx_t = torch.tensor(idx_all, dtype=torch.long, device=dev)
                    locs_t = torch.tensor(locs_len, dtype=torch.long, device=dev)
                    v_blk = (
                        values_layer[0]
                        .index_select(1, idx_t)
                        .to(dtype=dt)
                        .reshape(h_kv, len(items), p_len, d_v)
                    )
                    vn_blk = torch.linalg.vector_norm(v_blk, dim=-1)
                    s_blk = vn_blk.sum(dim=-1)
                    m_blk = vn_blk.max(dim=-1).values
                    c_blk = v_blk.mean(dim=-2)
                    r_blk = torch.linalg.vector_norm(v_blk - c_blk.unsqueeze(-2), dim=-1).max(dim=-1).values
                    if n_rep > 1:
                        s_blk = s_blk.repeat_interleave(n_rep, dim=0)
                        m_blk = m_blk.repeat_interleave(n_rep, dim=0)
                        c_blk = c_blk.repeat_interleave(n_rep, dim=0)
                        r_blk = r_blk.repeat_interleave(n_rep, dim=0)
                    # Always fill missing slices (and overwrite only when not reused from bsum)
                    if not has_bsum_norms:
                        v_sum_pg[:, locs_t] = s_blk
                        v_max_pg[:, locs_t] = m_blk
                    if not has_bsum_cent:
                        v_cent_pg[:, locs_t, :] = c_blk
                        v_rad_pg[:, locs_t] = r_blk

            if direct_partial:
                for loc_i, toks in direct_partial:
                    idx_t = torch.tensor(toks, dtype=torch.long, device=dev)
                    v_p = values_layer[0].index_select(1, idx_t).to(dtype=dt)  # [H_kv, K_p, D_v]
                    vn_p = torch.linalg.vector_norm(v_p, dim=-1)
                    s_p = vn_p.sum(dim=-1)
                    m_p = vn_p.max(dim=-1).values
                    c_p = v_p.mean(dim=-2)
                    r_p = torch.linalg.vector_norm(v_p - c_p.unsqueeze(-2), dim=-1).max(dim=-1).values
                    if n_rep > 1:
                        s_p = s_p.repeat_interleave(n_rep, dim=0)
                        m_p = m_p.repeat_interleave(n_rep, dim=0)
                        c_p = c_p.repeat_interleave(n_rep, dim=0)
                        r_p = r_p.repeat_interleave(n_rep, dim=0)
                    v_sum_pg[:, loc_i] = s_p
                    v_max_pg[:, loc_i] = m_p
                    v_cent_pg[:, loc_i, :] = c_p
                    v_rad_pg[:, loc_i] = r_p

            return v_max_pg, v_sum_pg, v_cent_pg, v_rad_pg, reused_bsum

        pt_det = ub_dict.get("per_tok_u_star")
        pt_conf = ub_dict.get("per_tok_u_star_conf")
        if pt_det is None:
            ub_last = ub_dict["u_star"][:, :, -1, :]
            omit_pids = [pid for pid, _ in omit_pages]
            omit_cnts = torch.tensor([float(cnt) for _, cnt in omit_pages], dtype=dt, device=dev).view(1, -1)
            omit_ub = ub_last[0, :, omit_pids].to(dtype=dt) * float(scale)
            g_sum = (
                gamma_f32(len(kept_tokens) + sum(c for _, c in omit_pages) + 16, safety_factor=4.0)
                if dt == torch.float32
                else gamma_f64(len(kept_tokens) + sum(c for _, c in omit_pages) + 16, safety_factor=4.0)
            )
            m_ref = torch.maximum(kept_logits_det.max(dim=-1, keepdim=True).values, omit_ub.max(dim=-1, keepdim=True).values)
            z_kept = torch.exp(kept_logits_det - m_ref).sum(dim=-1, keepdim=True)
            exp_omit_each = torch.exp(omit_ub - m_ref)
            m_omit = omit_cnts * exp_omit_each
            z_omit = m_omit.sum(dim=-1, keepdim=True)
            denom = (z_kept + z_omit).clamp_min(1e-30)
            per_head_eta = ((1.0 + g_sum) * (z_omit / denom)).squeeze(-1).clamp(0.0, 1.0).tolist()
            page_etas = list(zip(omit_pids, _p90_rows((m_omit / denom).clamp(0.0, 1.0))))
            delta_o_res: Optional[Dict[str, Any]] = None
            per_head_do: Sequence[float] = ()
            per_head_do_rel: Sequence[float] = ()
            per_head_cert_do: Sequence[float] = ()
            per_head_norm_val: Sequence[float] = ()
            reused_bsum_flag = False
            if values_layer is not None:
                o_kept_vec, o_kept_n, v_max_k, mean_kept_vn = _compute_kept_value_stats()
                v_max_pg, v_sum_pg, v_cent_pg, v_rad_pg, reused_bsum_flag = _prepare_value_stats()
                delta_o_res = output_perturbation_bound_torch(
                    z_kept=z_kept.squeeze(-1),
                    z_omit_pages=m_omit,
                    max_exp_omit_pages=exp_omit_each,
                    v_max_kept=v_max_k,
                    v_max_omit_pages=v_max_pg,
                    v_sum_omit_pages=v_sum_pg,
                    o_kept_norm=o_kept_n,
                    v_centroid_omit=v_cent_pg,
                    v_radius_omit=v_rad_pg,
                    o_kept=o_kept_vec,
                    mean_kept_v_norm=mean_kept_vn,
                )
                per_head_do = delta_o_res["delta_o_l2_ub"].tolist()
                per_head_do_rel = delta_o_res["delta_o_rel_ub"].tolist()
                if delta_o_res.get("cert_delta_o_l2_ub") is not None:
                    per_head_cert_do = delta_o_res["cert_delta_o_l2_ub"].tolist()
                if delta_o_res.get("norm_val_score_heur") is not None:
                    per_head_norm_val = delta_o_res["norm_val_score_heur"].tolist()
            cert = MultiHeadOmissionCertificate.from_head_etas(
                per_head_eta,
                page_etas=page_etas,
                per_head_delta_o_l2_ub=per_head_do,
                per_head_delta_o_rel_ub=per_head_do_rel,
                per_head_cert_delta_o_l2_ub=per_head_cert_do,
                per_head_norm_val_score_heur=per_head_norm_val,
            )
            if not return_diag:
                return cert
            return cert, {
                "eta_det_p90": float(cert.eta_omit_ub_p90),
                "eta_det_max": float(cert.eta_omit_ub_max),
                "eta_conf_p90": float(cert.eta_omit_ub_p90),
                "eta_oracle_p90": None,
                "viol_det_max": None,
                "conf_head_viol_rate": None,
                "delta_u_rel_max": float((omit_ub.max(dim=-1).values - kept_logits.max(dim=-1).values).max().item()),
                "delta_o_l2_ub_mean": cert.delta_o_l2_ub_mean,
                "delta_o_l2_ub_p90": cert.delta_o_l2_ub_p90,
                "delta_o_l2_ub_max": cert.delta_o_l2_ub_max,
                "delta_o_l2_ub_topk4": cert.delta_o_l2_ub_topk4,
                "delta_o_l2_ub_kept_mean": delta_o_res.get("delta_o_l2_ub_kept_mean") if delta_o_res is not None else None,
                "delta_o_l2_ub_kept_p90": delta_o_res.get("delta_o_l2_ub_kept_p90") if delta_o_res is not None else None,
                "delta_o_l2_ub_kept_max": delta_o_res.get("delta_o_l2_ub_kept_max") if delta_o_res is not None else None,
                "delta_o_l2_ub_kept_topk4": delta_o_res.get("delta_o_l2_ub_kept_topk4") if delta_o_res is not None else None,
                "delta_o_rel_ub_mean": cert.delta_o_rel_ub_mean,
                "delta_o_rel_ub_p90": cert.delta_o_rel_ub_p90,
                "delta_o_rel_ub_max": cert.delta_o_rel_ub_max,
                "delta_o_rel_ub_topk4": cert.delta_o_rel_ub_topk4,
                "delta_o_l2_ub_global_max": float(delta_o_res["delta_o_l2_ub_global"].max().item()) if delta_o_res is not None else None,
                "cert_delta_o_l2_ub_mean": cert.cert_delta_o_l2_ub_mean,
                "cert_delta_o_l2_ub_p90": cert.cert_delta_o_l2_ub_p90,
                "cert_delta_o_l2_ub_max": cert.cert_delta_o_l2_ub_max,
                "cert_delta_o_l2_ub_topk4": cert.cert_delta_o_l2_ub_topk4,
                "cert_delta_o_scope": delta_o_res.get("cert_delta_o_scope") if delta_o_res is not None else None,
                "cert_delta_o_sound_unfloored": delta_o_res.get("cert_delta_o_sound_unfloored") if delta_o_res is not None else None,
                "norm_val_score_heur_mean": cert.norm_val_score_heur_mean,
                "norm_val_score_heur_p90": cert.norm_val_score_heur_p90,
                "norm_val_score_heur_max": cert.norm_val_score_heur_max,
                "norm_val_score_heur_topk4": cert.norm_val_score_heur_topk4,
                "norm_val_score_is_heuristic": delta_o_res.get("norm_val_score_is_heuristic") if delta_o_res is not None else None,
                "norm_val_score_sound_guarantee": delta_o_res.get("norm_val_score_sound_guarantee") if delta_o_res is not None else None,
                "reused_batched_value_stats": reused_bsum_flag,
                "use_bonferroni": eff_bonf,
                "num_omitted_pages": len(omit_pages),
                "ieee754_guard_applied": True,
            }

        omit_toks_all: List[int] = []
        omit_page_ids: List[int] = []
        omit_page_offs: List[int] = []
        omit_local_pidx: List[int] = []
        omit_unique_pids: List[int] = []
        for pg in pages:
            st, en = pg.tok_start, pg.tok_end
            if kept_flags[st:en].count(0) == 0:
                continue
            local_idx = len(omit_unique_pids)
            omit_unique_pids.append(pg.page_id)
            for ti in range(st, en):
                if not kept_flags[ti]:
                    omit_toks_all.append(ti)
                    omit_page_ids.append(pg.page_id)
                    omit_page_offs.append(ti - st)
                    omit_local_pidx.append(local_idx)
        n_omit_pages = len(omit_unique_pids)
        omit_t = torch.tensor(omit_toks_all, dtype=torch.long, device=dev) if eff_oracle or pt_det.ndim != 5 else None
        omit_pid_t = torch.tensor(omit_page_ids, dtype=torch.long, device=dev)
        omit_off_t = torch.tensor(omit_page_offs, dtype=torch.long, device=dev)
        omit_local_t = torch.tensor(omit_local_pidx, dtype=torch.long, device=dev).unsqueeze(0).expand(h_q, -1)
        g_sum = (
            gamma_f32(len(kept_tokens) + len(omit_toks_all) + 16, safety_factor=4.0)
            if dt == torch.float32
            else gamma_f64(len(kept_tokens) + len(omit_toks_all) + 16, safety_factor=4.0)
        )

        def _eta_from_tok_ub(
            tok_ub_src: Any, *, deterministic_guard: bool
        ) -> Tuple[Any, List[Tuple[int, float]], float, Any, Any, Any]:
            if tok_ub_src.ndim == 5:
                tok_ub = tok_ub_src[0, :, -1, omit_pid_t, omit_off_t].to(dtype=dt) * float(scale)
            else:
                assert omit_t is not None
                tok_ub = tok_ub_src[0, :, -1, :].index_select(-1, omit_t).to(dtype=dt) * float(scale)
            k_log = kept_logits_det if deterministic_guard else kept_logits
            m_ref = torch.maximum(k_log.max(dim=-1, keepdim=True).values, tok_ub.max(dim=-1, keepdim=True).values)
            z_kept = torch.exp(k_log - m_ref).sum(dim=-1, keepdim=True)
            z_tok = torch.exp(tok_ub - m_ref)
            z_omit = z_tok.sum(dim=-1, keepdim=True)
            denom = (z_kept + z_omit).clamp_min(1e-30)
            raw_eta = z_omit / denom
            if deterministic_guard:
                raw_eta = (1.0 + g_sum) * raw_eta
            head_eta = raw_eta.squeeze(-1).clamp(0.0, 1.0)
            m_omit = z_tok.new_zeros((h_q, n_omit_pages))
            m_omit.scatter_add_(1, omit_local_t, z_tok)
            m_tok_max = z_tok.new_zeros((h_q, n_omit_pages))
            m_tok_max.scatter_reduce_(1, omit_local_t, z_tok, reduce="amax", include_self=True)
            p_etas = list(zip(omit_unique_pids, _p90_rows((m_omit / denom).clamp(0.0, 1.0))))
            d_u_rel = float((tok_ub.max(dim=-1).values - k_log.max(dim=-1).values).max().item())
            return head_eta, p_etas, d_u_rel, z_kept.squeeze(-1), m_omit, m_tok_max

        head_det, page_etas_det, delta_u_det, z_kept_det, m_omit_det, m_tok_max_det = _eta_from_tok_ub(
            pt_det, deterministic_guard=True
        )
        if pt_conf is not None:
            head_conf, page_etas_conf, delta_u_conf, z_kept_conf, m_omit_conf, _mtc = _eta_from_tok_ub(
                pt_conf, deterministic_guard=False
            )
            delta_u_rel_max = delta_u_conf
        else:
            head_conf = head_det
            page_etas_conf = page_etas_det
            z_kept_conf = None
            m_omit_conf = None
            delta_u_rel_max = delta_u_det

        delta_o_res_det: Optional[Dict[str, Any]] = None
        per_head_do_det: Sequence[float] = ()
        per_head_do_rel_det: Sequence[float] = ()
        per_head_cert_do_det: Sequence[float] = ()
        per_head_norm_val_det: Sequence[float] = ()
        reused_bsum_flag = False
        if values_layer is not None:
            o_kept_vec, o_kept_n, v_max_k, mean_kept_vn = _compute_kept_value_stats()
            v_max_pg, v_sum_pg, v_cent_pg, v_rad_pg, reused_bsum_flag = _prepare_value_stats()
            delta_o_res_det = output_perturbation_bound_torch(
                z_kept=z_kept_det,
                z_omit_pages=m_omit_det,
                max_exp_omit_pages=m_tok_max_det,
                v_max_kept=v_max_k,
                v_max_omit_pages=v_max_pg,
                v_sum_omit_pages=v_sum_pg,
                o_kept_norm=o_kept_n,
                v_centroid_omit=v_cent_pg,
                v_radius_omit=v_rad_pg,
                o_kept=o_kept_vec,
                eta_conf=(head_conf if pt_conf is not None else None),
                z_omit_pages_conf=m_omit_conf,
                z_kept_conf=z_kept_conf,
                mean_kept_v_norm=mean_kept_vn,
            )
            per_head_do_det = delta_o_res_det["delta_o_l2_ub"].tolist()
            per_head_do_rel_det = delta_o_res_det["delta_o_rel_ub"].tolist()
            if delta_o_res_det.get("cert_delta_o_l2_ub") is not None:
                per_head_cert_do_det = delta_o_res_det["cert_delta_o_l2_ub"].tolist()
            if delta_o_res_det.get("norm_val_score_heur") is not None:
                per_head_norm_val_det = delta_o_res_det["norm_val_score_heur"].tolist()

        cert_det = MultiHeadOmissionCertificate.from_head_etas(
            head_det.tolist(),
            page_etas=page_etas_det,
            per_head_delta_o_l2_ub=per_head_do_det,
            per_head_delta_o_rel_ub=per_head_do_rel_det,
            per_head_cert_delta_o_l2_ub=per_head_cert_do_det,
            per_head_norm_val_score_heur=per_head_norm_val_det,
        )

        if pt_conf is not None:
            cert_out = MultiHeadOmissionCertificate.from_head_etas(
                head_conf.tolist(),
                page_etas=page_etas_conf,
                per_head_delta_o_l2_ub=per_head_do_det,
                per_head_delta_o_rel_ub=per_head_do_rel_det,
                per_head_cert_delta_o_l2_ub=per_head_cert_do_det,
                per_head_norm_val_score_heur=per_head_norm_val_det,
            )
        else:
            cert_out = cert_det

        eta_oracle_p90: Optional[float] = None
        viol_det_max: Optional[float] = None
        conf_head_viol_rate: Optional[float] = None
        if eff_oracle:
            if omit_t is None:
                omit_t = torch.tensor(omit_toks_all, dtype=torch.long, device=dev)
            k_omit_kv = keys_layer[0].index_select(1, omit_t).to(dtype=dt)
            if n_rep > 1:
                omit_logits_true = torch.bmm(q_last.view(h_kv, n_rep, -1), k_omit_kv.transpose(-1, -2)).reshape(h_q, -1) * float(scale)
            else:
                omit_logits_true = torch.bmm(q_last, k_omit_kv.transpose(-1, -2)).squeeze(1) * float(scale)
            m_ref_t = torch.maximum(kept_logits.max(dim=-1, keepdim=True).values, omit_logits_true.max(dim=-1, keepdim=True).values)
            z_kept_t = torch.exp(kept_logits - m_ref_t).sum(dim=-1, keepdim=True)
            z_omit_t = torch.exp(omit_logits_true - m_ref_t).sum(dim=-1, keepdim=True)
            head_true = (z_omit_t / (z_kept_t + z_omit_t).clamp_min(1e-30)).squeeze(-1).clamp(0.0, 1.0)
            viol_det_max = float((head_true - head_det).max().item())
            conf_head_viol_rate = float((head_true > head_conf + 1e-9).to(dtype=dt).mean().item())
            eta_oracle_p90 = float(_percentile_linear(sorted(head_true.tolist()), 0.90))

        if not return_diag:
            return cert_out
        return cert_out, {
            "eta_det_p90": float(cert_det.eta_omit_ub_p90),
            "eta_det_max": float(cert_det.eta_omit_ub_max),
            "eta_conf_p90": float(cert_out.eta_omit_ub_p90),
            "eta_oracle_p90": eta_oracle_p90,
            "viol_det_max": viol_det_max,
            "conf_head_viol_rate": conf_head_viol_rate,
            "delta_u_rel_max": float(delta_u_rel_max),
            "delta_o_l2_ub_mean": cert_det.delta_o_l2_ub_mean,
            "delta_o_l2_ub_p90": cert_det.delta_o_l2_ub_p90,
            "delta_o_l2_ub_max": cert_det.delta_o_l2_ub_max,
            "delta_o_l2_ub_topk4": cert_det.delta_o_l2_ub_topk4,
            "delta_o_l2_ub_kept_mean": delta_o_res_det.get("delta_o_l2_ub_kept_mean") if delta_o_res_det is not None else None,
            "delta_o_l2_ub_kept_p90": delta_o_res_det.get("delta_o_l2_ub_kept_p90") if delta_o_res_det is not None else None,
            "delta_o_l2_ub_kept_max": delta_o_res_det.get("delta_o_l2_ub_kept_max") if delta_o_res_det is not None else None,
            "delta_o_l2_ub_kept_topk4": delta_o_res_det.get("delta_o_l2_ub_kept_topk4") if delta_o_res_det is not None else None,
            "delta_o_rel_ub_mean": cert_det.delta_o_rel_ub_mean,
            "delta_o_rel_ub_p90": cert_det.delta_o_rel_ub_p90,
            "delta_o_rel_ub_max": cert_det.delta_o_rel_ub_max,
            "delta_o_rel_ub_topk4": cert_det.delta_o_rel_ub_topk4,
            "delta_o_l2_ub_global_max": float(delta_o_res_det["delta_o_l2_ub_global"].max().item()) if delta_o_res_det is not None else None,
            "cert_delta_o_l2_ub_mean": cert_det.cert_delta_o_l2_ub_mean,
            "cert_delta_o_l2_ub_p90": cert_det.cert_delta_o_l2_ub_p90,
            "cert_delta_o_l2_ub_max": cert_det.cert_delta_o_l2_ub_max,
            "cert_delta_o_l2_ub_topk4": cert_det.cert_delta_o_l2_ub_topk4,
            "cert_delta_o_scope": delta_o_res_det.get("cert_delta_o_scope") if delta_o_res_det is not None else None,
            "cert_delta_o_sound_unfloored": delta_o_res_det.get("cert_delta_o_sound_unfloored") if delta_o_res_det is not None else None,
            "norm_val_score_heur_mean": cert_out.norm_val_score_heur_mean,
            "norm_val_score_heur_p90": cert_out.norm_val_score_heur_p90,
            "norm_val_score_heur_max": cert_out.norm_val_score_heur_max,
            "norm_val_score_heur_topk4": cert_out.norm_val_score_heur_topk4,
            "norm_val_score_is_heuristic": delta_o_res_det.get("norm_val_score_is_heuristic") if delta_o_res_det is not None else None,
            "norm_val_score_sound_guarantee": delta_o_res_det.get("norm_val_score_sound_guarantee") if delta_o_res_det is not None else None,
            "reused_batched_value_stats": reused_bsum_flag,
            "use_bonferroni": eff_bonf,
            "num_omitted_pages": n_omit_pages,
            "ieee754_guard_applied": True,
        }


def _tensor_summary_stats(tensor: Any) -> Tuple[float, float, float, float]:
    flat = sorted(float(x) for x in tensor.reshape(-1).tolist())
    k_top = min(4, len(flat))
    return (
        sum(flat) / float(len(flat)),
        _percentile_linear(flat, 0.90),
        flat[-1],
        sum(flat[-k_top:]) / float(k_top),
    )


def output_perturbation_bound_torch(
    *,
    z_kept: Any,
    z_omit_pages: Any,
    max_exp_omit_pages: Any,
    v_max_kept: Any,
    v_max_omit_pages: Any,
    v_sum_omit_pages: Any,
    o_kept_norm: Optional[Any] = None,
    rel_eps: float = 1e-6,
    v_centroid_omit: Optional[Any] = None,
    v_radius_omit: Optional[Any] = None,
    o_kept: Optional[Any] = None,
    eta_conf: Optional[Any] = None,
    z_omit_pages_conf: Optional[Any] = None,
    z_kept_conf: Optional[Any] = None,
    mean_kept_v_norm: Optional[Any] = None,
    c0_norm_floor: float = 0.1,
) -> Dict[str, Any]:
    """Sound Eq. (12) output perturbation upper bound ``||Delta o||_2`` in PyTorch.

    Computes:
      1. Sound global bound ``eta_det * (v_max_kept + max_{c in E} v_max_c)``.
      2. Tighter sound per-page bound using independent per-page fractions
         ``eta_c^{ind} = Z_c_ub / (Z_K + Z_c_ub) >= eta_c^{true}`` and
         per-token max probability ``p_c_tok_ub = M_c / (Z_K + M_c)``:
         ``eta_det * v_max_kept + min(eta_det * max_c v_max_c, sum_c eta_c^{ind} v_max_c, sum_c p_c_tok_ub * S_{v,c})``.
      3. When ``o_kept_norm`` (``||o_kept||_2``) is provided, also computes the
         tighter kept-norm absolute bound ``eta_det * min(||o_kept||_2, v_max_kept) + omit_min``
         and dimensionless relative perturbation bound ``||Delta o||_2 / max(||o_kept||_2, rel_eps)``.
      4. ``Cert-DeltaO`` (``cert_delta_o_l2_ub*``, unfloored deterministic absolute bound,
         explicitly scoped to ``last_prefill_query_only``) when ``v_centroid_omit`` and
         ``v_radius_omit`` are supplied:
         ``min(eta_det * max_c (r_{V,c} + ||v_bar_c - o_kept||_2), sum_c eta_c^{ind} (r_{V,c} + ||v_bar_c - o_kept||_2))``.
      5. ``NormVal-Score`` (``norm_val_score_heur*``, explicitly labeled **HEURISTIC** with
         ``norm_val_score_sound_guarantee=False``, NO ``min(1, ...)`` truncation) using
         per-head conformal ``eta_conf`` (when supplied, else ``eta_det``) and denominator
         ``max(||o_kept||_2, 0.1 * mean_kept_v_norm)`` to neutralize cross-model scale shifts.
    """
    import torch

    zk = z_kept
    if zk.ndim == 0:
        zk = zk.unsqueeze(0)
    z_omit_tot = z_omit_pages.sum(dim=-1)
    denom_tot = (zk + z_omit_tot).clamp_min(1e-30)
    eta_det = (z_omit_tot / denom_tot).clamp(0.0, 1.0)
    has_ok_norm = (o_kept_norm is not None) or (o_kept is not None)
    has_centered = (v_centroid_omit is not None) and (v_radius_omit is not None)
    has_norm_val = (mean_kept_v_norm is not None) and has_ok_norm

    if z_omit_pages.shape[-1] == 0:
        zeros = torch.zeros_like(eta_det)
        return {
            "eta_det": eta_det,
            "eta_ind_pages": z_omit_pages,
            "delta_o_l2_ub_global": zeros,
            "delta_o_l2_ub": zeros,
            "per_head_delta_o_l2_ub": zeros,
            "delta_o_l2_ub_mean": 0.0,
            "delta_o_l2_ub_p90": 0.0,
            "delta_o_l2_ub_max": 0.0,
            "delta_o_l2_ub_topk4": 0.0,
            "delta_o_l2_ub_kept_norm": (zeros if has_ok_norm else None),
            "delta_o_l2_ub_kept_mean": (0.0 if has_ok_norm else None),
            "delta_o_l2_ub_kept_p90": (0.0 if has_ok_norm else None),
            "delta_o_l2_ub_kept_max": (0.0 if has_ok_norm else None),
            "delta_o_l2_ub_kept_topk4": (0.0 if has_ok_norm else None),
            "delta_o_rel_ub": (zeros if has_ok_norm else None),
            "per_head_delta_o_rel_ub": (zeros if has_ok_norm else ()),
            "delta_o_rel_ub_mean": (0.0 if has_ok_norm else None),
            "delta_o_rel_ub_p90": (0.0 if has_ok_norm else None),
            "delta_o_rel_ub_max": (0.0 if has_ok_norm else None),
            "delta_o_rel_ub_topk4": (0.0 if has_ok_norm else None),
            "cert_delta_o_l2_ub": (zeros if has_centered else None),
            "cert_delta_o_l2_ub_mean": (0.0 if has_centered else None),
            "cert_delta_o_l2_ub_p90": (0.0 if has_centered else None),
            "cert_delta_o_l2_ub_max": (0.0 if has_centered else None),
            "cert_delta_o_l2_ub_topk4": (0.0 if has_centered else None),
            "cert_delta_o_scope": ("last_prefill_query_only" if has_centered else None),
            "cert_delta_o_sound_unfloored": (True if has_centered else None),
            "norm_val_score_heur": (zeros if has_norm_val else None),
            "norm_val_score_heur_mean": (0.0 if has_norm_val else None),
            "norm_val_score_heur_p90": (0.0 if has_norm_val else None),
            "norm_val_score_heur_max": (0.0 if has_norm_val else None),
            "norm_val_score_heur_topk4": (0.0 if has_norm_val else None),
            "norm_val_score_is_heuristic": (True if has_norm_val else None),
            "norm_val_score_sound_guarantee": (False if has_norm_val else None),
        }

    v_max_omit_max = v_max_omit_pages.max(dim=-1).values
    delta_o_global = eta_det * (v_max_kept + v_max_omit_max)

    zk_u = zk.unsqueeze(-1)
    eta_ind_pages = (z_omit_pages / (zk_u + z_omit_pages).clamp_min(1e-30)).clamp(0.0, 1.0)
    term_ind = (eta_ind_pages * v_max_omit_pages).sum(dim=-1)

    p_tok_ub_pages = (max_exp_omit_pages / (zk_u + max_exp_omit_pages).clamp_min(1e-30)).clamp(0.0, 1.0)
    term_sum = (p_tok_ub_pages * v_sum_omit_pages).sum(dim=-1)

    term_global_omit = eta_det * v_max_omit_max
    omit_term_tight = torch.minimum(term_global_omit, torch.minimum(term_ind, term_sum))
    delta_o_tight = eta_det * v_max_kept + omit_term_tight
    do_mean, do_p90, do_max, do_topk4 = _tensor_summary_stats(delta_o_tight)

    ok_norm: Optional[Any] = None
    ok_vec: Optional[Any] = None
    if o_kept is not None:
        ok_vec = torch.as_tensor(o_kept, dtype=delta_o_tight.dtype, device=delta_o_tight.device)
        if ok_vec.ndim == 1 and zk.shape == (1,):
            ok_vec = ok_vec.unsqueeze(0)
        if o_kept_norm is None:
            ok_norm = torch.linalg.vector_norm(ok_vec, dim=-1)
    if o_kept_norm is not None:
        ok_norm = torch.as_tensor(o_kept_norm, dtype=delta_o_tight.dtype, device=delta_o_tight.device)
        if ok_norm.ndim == 0:
            ok_norm = ok_norm.unsqueeze(0)

    delta_o_kept_tight: Optional[Any] = None
    delta_o_rel: Optional[Any] = None
    kept_mean = kept_p90 = kept_max = kept_topk4 = None
    rel_mean = rel_p90 = rel_max = rel_topk4 = None
    if ok_norm is not None:
        kept_term = eta_det * torch.minimum(ok_norm, v_max_kept)
        delta_o_kept_tight = kept_term + omit_term_tight
        denom_rel = ok_norm.clamp_min(float(rel_eps))
        delta_o_rel = delta_o_kept_tight / denom_rel
        kept_mean, kept_p90, kept_max, kept_topk4 = _tensor_summary_stats(delta_o_kept_tight)
        rel_mean, rel_p90, rel_max, rel_topk4 = _tensor_summary_stats(delta_o_rel)

    cert_delta_o: Optional[Any] = None
    cert_mean = cert_p90 = cert_max = cert_topk4 = None
    page_rad: Optional[Any] = None
    if has_centered:
        v_cent = torch.as_tensor(v_centroid_omit, dtype=delta_o_tight.dtype, device=delta_o_tight.device)
        v_rad = torch.as_tensor(v_radius_omit, dtype=delta_o_tight.dtype, device=delta_o_tight.device).clamp_min(0.0)
        if ok_vec is not None:
            d_cent = torch.linalg.vector_norm(v_cent - ok_vec.unsqueeze(-2), dim=-1)
            if delta_o_tight.dtype == torch.float32:
                f32_guard = 4.0 * 1.1920929e-7 * (
                    torch.linalg.vector_norm(v_cent, dim=-1)
                    + torch.linalg.vector_norm(ok_vec, dim=-1).unsqueeze(-1)
                )
                d_cent = d_cent + f32_guard
        elif ok_norm is not None:
            d_cent = torch.linalg.vector_norm(v_cent, dim=-1) + ok_norm.unsqueeze(-1)
        else:
            d_cent = torch.linalg.vector_norm(v_cent, dim=-1) + v_max_kept.unsqueeze(-1)
        page_rad = v_rad + d_cent
        cert_global = eta_det * page_rad.max(dim=-1).values
        cert_ind = (eta_ind_pages * page_rad).sum(dim=-1)
        cert_delta_o = torch.minimum(cert_global, cert_ind)
        cert_mean, cert_p90, cert_max, cert_topk4 = _tensor_summary_stats(cert_delta_o)

    norm_val_score: Optional[Any] = None
    nv_mean = nv_p90 = nv_max = nv_topk4 = None
    if has_norm_val:
        assert ok_norm is not None
        if eta_conf is not None:
            eta_h = torch.as_tensor(eta_conf, dtype=delta_o_tight.dtype, device=delta_o_tight.device).clamp(0.0, 1.0)
            if eta_h.ndim == 0:
                eta_h = eta_h.unsqueeze(0)
        else:
            eta_h = eta_det
        if z_omit_pages_conf is not None and z_kept_conf is not None:
            zkc = torch.as_tensor(z_kept_conf, dtype=delta_o_tight.dtype, device=delta_o_tight.device)
            if zkc.ndim == 0:
                zkc = zkc.unsqueeze(0)
            zoc = torch.as_tensor(z_omit_pages_conf, dtype=delta_o_tight.dtype, device=delta_o_tight.device)
            eta_ind_h = (zoc / (zkc.unsqueeze(-1) + zoc).clamp_min(1e-30)).clamp(0.0, 1.0)
        else:
            eta_ind_h = eta_ind_pages
        if page_rad is not None:
            heur_num = torch.minimum(eta_h * page_rad.max(dim=-1).values, (eta_ind_h * page_rad).sum(dim=-1))
        else:
            heur_num = torch.minimum(
                eta_h * (torch.minimum(ok_norm, v_max_kept) + v_max_omit_max),
                eta_h * torch.minimum(ok_norm, v_max_kept) + (eta_ind_h * v_max_omit_pages).sum(dim=-1),
            )
        mkv = torch.as_tensor(mean_kept_v_norm, dtype=delta_o_tight.dtype, device=delta_o_tight.device).clamp_min(0.0)
        if mkv.ndim == 0:
            mkv = mkv.unsqueeze(0)
        c0_f = max(0.0, float(c0_norm_floor))
        heur_denom = torch.maximum(ok_norm, c0_f * mkv).clamp_min(1e-30)
        # Strictly heuristic normalized risk score: NO min(1, ...) truncation
        norm_val_score = heur_num / heur_denom
        nv_mean, nv_p90, nv_max, nv_topk4 = _tensor_summary_stats(norm_val_score)

    return {
        "eta_det": eta_det,
        "eta_ind_pages": eta_ind_pages,
        "delta_o_l2_ub_global": delta_o_global,
        "delta_o_l2_ub": delta_o_tight,
        "per_head_delta_o_l2_ub": delta_o_tight,
        "delta_o_l2_ub_mean": do_mean,
        "delta_o_l2_ub_p90": do_p90,
        "delta_o_l2_ub_max": do_max,
        "delta_o_l2_ub_topk4": do_topk4,
        "delta_o_l2_ub_kept_norm": delta_o_kept_tight,
        "delta_o_l2_ub_kept_mean": kept_mean,
        "delta_o_l2_ub_kept_p90": kept_p90,
        "delta_o_l2_ub_kept_max": kept_max,
        "delta_o_l2_ub_kept_topk4": kept_topk4,
        "delta_o_rel_ub": delta_o_rel,
        "per_head_delta_o_rel_ub": (delta_o_rel if delta_o_rel is not None else ()),
        "delta_o_rel_ub_mean": rel_mean,
        "delta_o_rel_ub_p90": rel_p90,
        "delta_o_rel_ub_max": rel_max,
        "delta_o_rel_ub_topk4": rel_topk4,
        "cert_delta_o_l2_ub": cert_delta_o,
        "cert_delta_o_l2_ub_mean": cert_mean,
        "cert_delta_o_l2_ub_p90": cert_p90,
        "cert_delta_o_l2_ub_max": cert_max,
        "cert_delta_o_l2_ub_topk4": cert_topk4,
        "cert_delta_o_scope": ("last_prefill_query_only" if has_centered else None),
        "cert_delta_o_sound_unfloored": (True if has_centered else None),
        "norm_val_score_heur": norm_val_score,
        "norm_val_score_heur_mean": nv_mean,
        "norm_val_score_heur_p90": nv_p90,
        "norm_val_score_heur_max": nv_max,
        "norm_val_score_heur_topk4": nv_topk4,
        "norm_val_score_is_heuristic": (True if has_norm_val else None),
        "norm_val_score_sound_guarantee": (False if has_norm_val else None),
    }


def evaluate_conformal_coverage_cpu(
    records: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Compute head-level and sequence-level empirical coverage across certificate variants.

    Each record should contain ``seq_id`` (or ``item_id``), ``eta_oracle``, and one or more
    predicted upper-bound keys among ``eta_uncorrected``, ``eta_bonferroni``,
    ``eta_split_conformal``, and ``eta_det``. Pure Python stdlib (zero torch/numpy).
    """
    methods = ("eta_uncorrected", "eta_bonferroni", "eta_split_conformal", "eta_det")
    eps = max(0.0, float(tol))
    head_tot: Dict[str, int] = {m: 0 for m in methods}
    head_cov: Dict[str, int] = {m: 0 for m in methods}
    seq_ok: Dict[str, Dict[str, bool]] = {m: {} for m in methods}

    for idx, row in enumerate(records):
        if "eta_oracle" not in row or row["eta_oracle"] is None:
            continue
        oracle = float(row["eta_oracle"])
        sid = str(row.get("seq_id", row.get("item_id", f"seq_{idx}")))
        for m in methods:
            if m not in row or row[m] is None:
                continue
            ub = float(row[m])
            covered = (ub + eps) >= oracle
            head_tot[m] += 1
            if covered:
                head_cov[m] += 1
            seq_ok[m][sid] = seq_ok[m].get(sid, True) and covered

    out: Dict[str, Any] = {"methods": {}}
    for m in methods:
        n_h = head_tot[m]
        n_s = len(seq_ok[m])
        s_cov = sum(1 for ok in seq_ok[m].values() if ok)
        out["methods"][m] = {
            "n_heads": n_h,
            "head_covered": head_cov[m],
            "head_coverage_rate": (head_cov[m] / float(n_h)) if n_h > 0 else None,
            "head_violation_rate": (1.0 - head_cov[m] / float(n_h)) if n_h > 0 else None,
            "n_sequences": n_s,
            "seq_covered": s_cov,
            "seq_coverage_rate": (s_cov / float(n_s)) if n_s > 0 else None,
            "seq_fwer_violation_rate": (1.0 - s_cov / float(n_s)) if n_s > 0 else None,
        }
    return out


def _percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _summarize_scalar_seq(
    vals: Sequence[float], name: str
) -> Tuple[Tuple[float, ...], Optional[float], Optional[float], Optional[float], Optional[float]]:
    cleaned = tuple(max(0.0, _require_finite_float(x, name)) for x in vals)
    if not cleaned:
        return (), None, None, None, None
    s_vals = sorted(cleaned)
    k_top = min(4, len(s_vals))
    return (
        cleaned,
        sum(cleaned) / float(len(cleaned)),
        _percentile_linear(s_vals, 0.90),
        s_vals[-1],
        sum(s_vals[-k_top:]) / float(k_top),
    )


def _aggregate_optional_head_metric(
    per_layer_certs: Mapping[int, "MultiHeadOmissionCertificate"],
    active_ids: Sequence[int],
    norm_w: Mapping[int, float],
    head_len: int,
    same_h: bool,
    heads_attr: str,
    mean_attr: str,
    max_attr: str,
) -> Tuple[Tuple[float, ...], Optional[float], Optional[float], Optional[float], Optional[float]]:
    layers = [li for li in active_ids if getattr(per_layer_certs[li], heads_attr)]
    if len(layers) != len(active_ids):
        return (), None, None, None, None
    if same_h and all(len(getattr(per_layer_certs[li], heads_attr)) == head_len for li in active_ids):
        agg_heads = tuple(
            sum(norm_w[li] * getattr(per_layer_certs[li], heads_attr)[h] for li in active_ids)
            for h in range(head_len)
        )
    else:
        agg_heads = ()
    pooled = sorted(x for li in active_ids for x in getattr(per_layer_certs[li], heads_attr))
    k_top = min(4, len(pooled))
    mean_v = sum(float(getattr(per_layer_certs[li], mean_attr) or 0.0) for li in active_ids) / float(len(active_ids))
    p90_v = _percentile_linear(pooled, 0.90)
    max_v = max(float(getattr(per_layer_certs[li], max_attr) or 0.0) for li in active_ids)
    topk4_v = sum(pooled[-k_top:]) / float(k_top)
    return agg_heads, mean_v, p90_v, max_v, topk4_v


@dataclass(frozen=True)
class MultiHeadOmissionCertificate:
    """Multi-head and cross-layer softmax omission certificate."""

    per_head_eta: Tuple[float, ...]
    eta_omit_ub_max: float
    eta_omit_ub_p90: float
    eta_omit_ub_mean: float
    eta_omit_ub_reader_weighted: float
    page_etas: Tuple[Tuple[int, float], ...] = ()
    eta_omit_ub_topk4: Optional[float] = None
    per_head_delta_o_l2_ub: Tuple[float, ...] = ()
    delta_o_l2_ub_mean: Optional[float] = None
    delta_o_l2_ub_p90: Optional[float] = None
    delta_o_l2_ub_max: Optional[float] = None
    delta_o_l2_ub_topk4: Optional[float] = None
    per_head_delta_o_rel_ub: Tuple[float, ...] = ()
    delta_o_rel_ub_mean: Optional[float] = None
    delta_o_rel_ub_p90: Optional[float] = None
    delta_o_rel_ub_max: Optional[float] = None
    delta_o_rel_ub_topk4: Optional[float] = None
    per_head_cert_delta_o_l2_ub: Tuple[float, ...] = ()
    cert_delta_o_l2_ub_mean: Optional[float] = None
    cert_delta_o_l2_ub_p90: Optional[float] = None
    cert_delta_o_l2_ub_max: Optional[float] = None
    cert_delta_o_l2_ub_topk4: Optional[float] = None
    per_head_norm_val_score_heur: Tuple[float, ...] = ()
    norm_val_score_heur_mean: Optional[float] = None
    norm_val_score_heur_p90: Optional[float] = None
    norm_val_score_heur_max: Optional[float] = None
    norm_val_score_heur_topk4: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_head_etas(
        cls,
        per_head_eta: Sequence[float],
        *,
        head_weights: Optional[Sequence[float]] = None,
        layer_depth: float = 0.6,
        page_etas: Sequence[Tuple[int, float]] = (),
        per_head_delta_o_l2_ub: Sequence[float] = (),
        per_head_delta_o_rel_ub: Sequence[float] = (),
        per_head_cert_delta_o_l2_ub: Sequence[float] = (),
        per_head_norm_val_score_heur: Sequence[float] = (),
    ) -> "MultiHeadOmissionCertificate":
        """Build single-layer multi-head certificate without fabricating a depth profile over head IDs."""
        del layer_depth  # single-layer call uses uniform 1/H unless caller supplies head_weights
        etas = tuple(min(1.0, max(0.0, _require_finite_float(x, "per_head_eta"))) for x in per_head_eta)
        if not etas:
            raise ValueError("per_head_eta must be non-empty")
        n_h = len(etas)
        if head_weights is not None:
            hw = [_require_finite_float(w, "head_weights") for w in head_weights]
            if len(hw) != n_h or any(w < 0.0 for w in hw):
                raise ValueError("head_weights must match per_head_eta length and be non-negative")
            tot_w = sum(hw)
            norm_w = [w / tot_w for w in hw] if tot_w > 0.0 else [1.0 / float(n_h)] * n_h
        else:
            norm_w = [1.0 / float(n_h)] * n_h

        s_etas = sorted(etas)
        k_top = min(4, n_h)
        eta_topk4 = sum(s_etas[-k_top:]) / float(k_top)

        do_vals, do_mean, do_p90, do_max, do_topk4 = _summarize_scalar_seq(
            per_head_delta_o_l2_ub, "per_head_delta_o_l2_ub"
        )
        rel_vals, rel_mean, rel_p90, rel_max, rel_topk4 = _summarize_scalar_seq(
            per_head_delta_o_rel_ub, "per_head_delta_o_rel_ub"
        )
        cdo_vals, cdo_mean, cdo_p90, cdo_max, cdo_topk4 = _summarize_scalar_seq(
            per_head_cert_delta_o_l2_ub, "per_head_cert_delta_o_l2_ub"
        )
        nv_vals, nv_mean, nv_p90, nv_max, nv_topk4 = _summarize_scalar_seq(
            per_head_norm_val_score_heur, "per_head_norm_val_score_heur"
        )

        return cls(
            per_head_eta=etas,
            eta_omit_ub_max=max(etas),
            eta_omit_ub_p90=_percentile_linear(s_etas, 0.90),
            eta_omit_ub_mean=sum(etas) / float(n_h),
            eta_omit_ub_reader_weighted=sum(w * e for w, e in zip(norm_w, etas)),
            page_etas=tuple((int(pid), min(1.0, max(0.0, float(v)))) for pid, v in page_etas),
            eta_omit_ub_topk4=eta_topk4,
            per_head_delta_o_l2_ub=do_vals,
            delta_o_l2_ub_mean=do_mean,
            delta_o_l2_ub_p90=do_p90,
            delta_o_l2_ub_max=do_max,
            delta_o_l2_ub_topk4=do_topk4,
            per_head_delta_o_rel_ub=rel_vals,
            delta_o_rel_ub_mean=rel_mean,
            delta_o_rel_ub_p90=rel_p90,
            delta_o_rel_ub_max=rel_max,
            delta_o_rel_ub_topk4=rel_topk4,
            per_head_cert_delta_o_l2_ub=cdo_vals,
            cert_delta_o_l2_ub_mean=cdo_mean,
            cert_delta_o_l2_ub_p90=cdo_p90,
            cert_delta_o_l2_ub_max=cdo_max,
            cert_delta_o_l2_ub_topk4=cdo_topk4,
            per_head_norm_val_score_heur=nv_vals,
            norm_val_score_heur_mean=nv_mean,
            norm_val_score_heur_p90=nv_p90,
            norm_val_score_heur_max=nv_max,
            norm_val_score_heur_topk4=nv_topk4,
        )

    @classmethod
    def aggregate_layer_certificates(
        cls,
        per_layer_certs: Mapping[int, "MultiHeadOmissionCertificate"],
        *,
        num_layers: int,
        center_depth: float = 0.6,
        sigma: float = 0.18,
    ) -> "MultiHeadOmissionCertificate":
        """Aggregate layer certificates using the 0.6-depth Gaussian Softmax Reader bell weight."""
        if not per_layer_certs:
            raise ValueError("per_layer_certs must be non-empty")
        n_layers = max(1, int(num_layers))
        sig = max(1e-3, _require_finite_float(sigma, "sigma"))
        cd = _require_finite_float(center_depth, "center_depth")

        active_ids = sorted(int(li) for li in per_layer_certs)
        raw_w: Dict[int, float] = {}
        for li in active_ids:
            d_l = (float(li) + 0.5) / float(n_layers)
            raw_w[li] = math.exp(-((d_l - cd) ** 2) / (2.0 * sig * sig))
        w_sum = sum(raw_w.values())
        norm_w = (
            {li: raw_w[li] / w_sum for li in active_ids}
            if w_sum > 0.0 and math.isfinite(w_sum)
            else {li: 1.0 / float(len(active_ids)) for li in active_ids}
        )

        head_len = len(per_layer_certs[active_ids[0]].per_head_eta)
        same_h = all(len(per_layer_certs[li].per_head_eta) == head_len for li in active_ids)
        if same_h:
            agg_heads = tuple(
                sum(norm_w[li] * per_layer_certs[li].per_head_eta[h] for li in active_ids)
                for h in range(head_len)
            )
        else:
            agg_heads = tuple(
                sum(norm_w[li] * per_layer_certs[li].eta_omit_ub_mean for li in active_ids)
                for _ in range(1)
            )

        pooled_heads = sorted(e for li in active_ids for e in per_layer_certs[li].per_head_eta)
        k_top = min(4, len(pooled_heads))
        eta_topk4 = sum(pooled_heads[-k_top:]) / float(k_top)
        page_accum: Dict[int, float] = {}
        for li in active_ids:
            w = norm_w[li]
            for pid, p_eta in per_layer_certs[li].page_etas:
                page_accum[pid] = page_accum.get(pid, 0.0) + w * float(p_eta)

        agg_do_heads, do_mean, do_p90, do_max, do_topk4 = _aggregate_optional_head_metric(
            per_layer_certs, active_ids, norm_w, head_len, same_h,
            "per_head_delta_o_l2_ub", "delta_o_l2_ub_mean", "delta_o_l2_ub_max",
        )
        agg_rel_heads, rel_mean, rel_p90, rel_max, rel_topk4 = _aggregate_optional_head_metric(
            per_layer_certs, active_ids, norm_w, head_len, same_h,
            "per_head_delta_o_rel_ub", "delta_o_rel_ub_mean", "delta_o_rel_ub_max",
        )
        agg_cdo_heads, cdo_mean, cdo_p90, cdo_max, cdo_topk4 = _aggregate_optional_head_metric(
            per_layer_certs, active_ids, norm_w, head_len, same_h,
            "per_head_cert_delta_o_l2_ub", "cert_delta_o_l2_ub_mean", "cert_delta_o_l2_ub_max",
        )
        agg_nv_heads, nv_mean, nv_p90, nv_max, nv_topk4 = _aggregate_optional_head_metric(
            per_layer_certs, active_ids, norm_w, head_len, same_h,
            "per_head_norm_val_score_heur", "norm_val_score_heur_mean", "norm_val_score_heur_max",
        )

        return cls(
            per_head_eta=agg_heads,
            eta_omit_ub_max=max(per_layer_certs[li].eta_omit_ub_max for li in active_ids),
            eta_omit_ub_p90=_percentile_linear(pooled_heads, 0.90),
            eta_omit_ub_mean=sum(per_layer_certs[li].eta_omit_ub_mean for li in active_ids) / float(len(active_ids)),
            eta_omit_ub_reader_weighted=sum(
                norm_w[li] * per_layer_certs[li].eta_omit_ub_reader_weighted for li in active_ids
            ),
            page_etas=tuple(sorted(page_accum.items())),
            eta_omit_ub_topk4=eta_topk4,
            per_head_delta_o_l2_ub=agg_do_heads,
            delta_o_l2_ub_mean=do_mean,
            delta_o_l2_ub_p90=do_p90,
            delta_o_l2_ub_max=do_max,
            delta_o_l2_ub_topk4=do_topk4,
            per_head_delta_o_rel_ub=agg_rel_heads,
            delta_o_rel_ub_mean=rel_mean,
            delta_o_rel_ub_p90=rel_p90,
            delta_o_rel_ub_max=rel_max,
            delta_o_rel_ub_topk4=rel_topk4,
            per_head_cert_delta_o_l2_ub=agg_cdo_heads,
            cert_delta_o_l2_ub_mean=cdo_mean,
            cert_delta_o_l2_ub_p90=cdo_p90,
            cert_delta_o_l2_ub_max=cdo_max,
            cert_delta_o_l2_ub_topk4=cdo_topk4,
            per_head_norm_val_score_heur=agg_nv_heads,
            norm_val_score_heur_mean=nv_mean,
            norm_val_score_heur_p90=nv_p90,
            norm_val_score_heur_max=nv_max,
            norm_val_score_heur_topk4=nv_topk4,
        )


def select_certified_pages_v2(
    pages: Sequence[ToolAlignedPageSpan],
    page_scores: Mapping[int, float],
    page_eta_contrib: Mapping[int, float],
    *,
    budget_B: int,
    tol: float,
    mandatory_page_ids: Sequence[int] = (),
    max_adaptive_pages: Optional[int] = None,
    score_tie_tol: float = 0.0,
    eta_tie_tol: float = 0.0,
) -> Dict[str, Any]:
    """Select exact-budget KV pages using ``canon_hash`` tie-breaking and deadlock-free multi-page swaps."""
    budget = max(0, int(budget_B))
    tol_val = _require_finite_float(tol, "tol")
    st_tol = max(0.0, _require_finite_float(score_tie_tol, "score_tie_tol"))
    et_tol = max(0.0, _require_finite_float(eta_tie_tol, "eta_tie_tol"))
    page_by_id: Dict[int, ToolAlignedPageSpan] = {p.page_id: p for p in pages}

    # kept_counts[pid] in [0, p.length]: full if == p.length, partial if 0 < x < p.length
    kept_counts: Dict[int, int] = {}
    mandatory_set: set[int] = set()
    used_tokens = 0

    for raw_pid in mandatory_page_ids:
        pid = int(raw_pid)
        if pid not in page_by_id or pid in mandatory_set:
            continue
        p = page_by_id[pid]
        rem = budget - used_tokens
        if rem <= 0:
            break
        take = min(p.length, rem)
        if take > 0:
            kept_counts[pid] = take
            used_tokens += take
            if take == p.length:
                mandatory_set.add(pid)
            else:
                mandatory_set.add(pid)
                break

    optional_pages = [p for p in pages if p.page_id not in mandatory_set]
    if st_tol > 0.0:
        optional_sorted = sorted(
            optional_pages,
            key=lambda p: (-int(round(float(page_scores.get(p.page_id, 0.0)) / st_tol)), p.canon_hash),
        )
    else:
        optional_sorted = sorted(
            optional_pages,
            key=lambda p: (-float(page_scores.get(p.page_id, 0.0)), p.canon_hash),
        )

    # Initial greedy packing: full pages first, then partial tail fallback
    for p in optional_sorted:
        rem = budget - used_tokens
        if rem <= 0:
            break
        if p.length <= rem:
            kept_counts[p.page_id] = p.length
            used_tokens += p.length

    rem = budget - used_tokens
    if rem > 0:
        for p in optional_sorted:
            if kept_counts.get(p.page_id, 0) == 0 and p.length > rem:
                kept_counts[p.page_id] = rem
                used_tokens += rem
                break

    # Precompute page attributes once to avoid O(P^3) repeated dict/property/int(..., 16) overhead.
    page_ids_list = [p.page_id for p in pages]
    page_lens = {p.page_id: p.length for p in pages}
    page_chash = {p.page_id: p.canon_hash for p in pages}
    page_neg_chash_int = {p.page_id: -int(p.canon_hash, 16) for p in pages}
    eta_per_tok = {
        p.page_id: (max(0.0, float(page_eta_contrib.get(p.page_id, 0.0))) / float(max(1, page_lens[p.page_id])))
        for p in pages
    }

    def _compute_eta() -> float:
        return min(
            1.0,
            sum(
                eta_per_tok[pid] * max(0, page_lens[pid] - kept_counts.get(pid, 0))
                for pid in page_ids_list
            ),
        )

    raw_eta_sum = sum(
        eta_per_tok[pid] * max(0, page_lens[pid] - kept_counts.get(pid, 0))
        for pid in page_ids_list
    )
    eta_before = min(1.0, raw_eta_sum)
    pages_opened = 0
    swaps: List[Dict[str, Any]] = []
    max_swaps = len(pages) if max_adaptive_pages is None else max(0, int(max_adaptive_pages))

    # Adaptive certified opening: NO `partial_tail_page is None` gate & supports variable-length swaps
    if eta_before > tol_val and max_swaps > 0:
        for _ in range(max_swaps):
            if min(1.0, raw_eta_sum) <= tol_val + 1e-14 and _compute_eta() <= tol_val:
                break

            candidates = []
            removable_all = []
            for pid in page_ids_list:
                if pid in mandatory_set:
                    continue
                plen = page_lens[pid]
                cur_k = kept_counts.get(pid, 0)
                ep = eta_per_tok[pid]
                if cur_k < plen and ep > 0.0:
                    need = plen - cur_k
                    candidates.append((ep * need, page_chash[pid], pid, need))
                if cur_k > 0:
                    removable_all.append(
                        (ep * cur_k, 0 if cur_k < plen else 1, page_neg_chash_int[pid], pid, cur_k)
                    )
            if not candidates:
                break
            if et_tol > 0.0:
                candidates.sort(key=lambda item: (-int(round(item[0] / et_tol)), item[1]))
                # Sort removable_all ONCE per outer swap iteration rather than for every candidate!
                removable_all.sort(key=lambda item: (int(round(item[0] / et_tol)), item[1], item[2]))
            else:
                candidates.sort(key=lambda item: (-item[0], item[1]))
                # Sort removable_all ONCE per outer swap iteration rather than for every candidate!
                removable_all.sort(key=lambda item: (item[0], item[1], item[2]))
            total_removable_toks = sum(item[4] for item in removable_all)

            did_swap = False
            rem_free = budget - used_tokens
            for gain_eta, _ch, cand_pid, need_tok in candidates:
                evict_plan: List[Tuple[int, int]] = []
                loss_sum = 0.0
                if need_tok > rem_free:
                    cand_kept = kept_counts.get(cand_pid, 0)
                    if rem_free + (total_removable_toks - cand_kept) < need_tok:
                        continue
                    freed = rem_free
                    for _el, _ip, _nrch, rpid, cur_kept in removable_all:
                        if rpid == cand_pid:
                            continue
                        if freed >= need_tok:
                            break
                        drop_toks = cur_kept if cur_kept < (need_tok - freed) else (need_tok - freed)
                        evict_plan.append((rpid, drop_toks))
                        freed += drop_toks
                        loss_sum += eta_per_tok[rpid] * drop_toks
                    min_eta_gain = et_tol if et_tol > 0.0 else 1e-15
                    if freed < need_tok or gain_eta <= loss_sum + min_eta_gain:
                        continue

                evicted_ids: List[int] = []
                freed_from_pages = 0
                for rpid, drop_toks in evict_plan:
                    new_cnt = kept_counts.get(rpid, 0) - drop_toks
                    if new_cnt <= 0:
                        kept_counts.pop(rpid, None)
                    else:
                        kept_counts[rpid] = new_cnt
                    used_tokens -= drop_toks
                    freed_from_pages += drop_toks
                    evicted_ids.append(rpid)

                kept_counts[cand_pid] = page_lens[cand_pid]
                used_tokens += need_tok
                raw_eta_sum = max(0.0, raw_eta_sum - gain_eta + loss_sum)
                pages_opened += 1
                swaps.append(
                    {
                        "opened_page_id": cand_pid,
                        "evicted_page_ids": evicted_ids,
                        "freed_tokens": freed_from_pages,
                        "opened_tokens": need_tok,
                    }
                )
                did_swap = True
                break

            if not did_swap:
                break

    eta_after = _compute_eta()
    kept_page_ids: List[int] = []
    partial_tail: Optional[Tuple[int, int]] = None
    partial_pages: List[Tuple[int, int]] = []
    kept_tokens: List[int] = []

    for p in sorted(pages, key=lambda sp: sp.tok_start):
        cnt = kept_counts.get(p.page_id, 0)
        if cnt <= 0:
            continue
        if cnt >= p.length:
            kept_page_ids.append(p.page_id)
            kept_tokens.extend(range(p.tok_start, p.tok_end))
        else:
            pt = (p.page_id, cnt)
            partial_tail = pt
            partial_pages.append(pt)
            kept_tokens.extend(range(p.tok_start, p.tok_start + cnt))

    return {
        "kept_page_ids": kept_page_ids,
        "kept_tokens": kept_tokens,
        "partial_tail": partial_tail,
        "partial_pages": partial_pages,
        "used_tokens": len(kept_tokens),
        "pages_opened": pages_opened,
        "swaps": swaps,
        "eta_before": eta_before,
        "eta_after": eta_after,
    }


def _roc_auc_pure_stdlib(scores: Sequence[float], labels: Sequence[bool]) -> float:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def run_selftest() -> int:
    """Pure-CPU, zero-torch/numpy mathematical and permutation-equivariance self-test."""
    assert "torch" not in sys.modules, "torch must NOT be imported on certified_pager_v2 import/selftest"
    assert "numpy" not in sys.modules, "numpy must NOT be imported on certified_pager_v2 import/selftest"

    rng = random.Random(20261205)
    pager = TightDualSubspacePager(rank=6, ridge=1e-8)

    # 1. 2,000+ random + cond=1e16 soundness & strict tightness checks
    checks = 0
    max_viol_all = 0.0
    strict_tight_all = True
    n_lt_d_star: List[float] = []
    n_lt_d_ellip: List[float] = []

    for trial in range(120):
        is_ill = trial % 3 == 0
        dim = 64 if trial < 90 else 256
        n_tok = 16
        keys: List[List[float]] = []
        base = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for _ in range(n_tok):
            row = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            if is_ill:
                row[0] = base[0] * 1e8 + rng.gauss(0.0, 1.0)
                row[-1] = rng.gauss(0.0, 1e-8)
            keys.append(row)
        summary = pager.fit_page_head(keys, page_id=trial, head_id=0, tok_start=0, tok_end=n_tok)
        for _q_idx in range(20):
            q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            if is_ill and _q_idx % 2 == 0:
                q[0] *= 1e-8
                q[-1] *= 1e4
            u_star, comps = pager.upper_bound_dot(summary, q)
            true_max = max(_dot(q, k) for k in keys)
            viol = true_max - u_star
            if viol > max_viol_all:
                max_viol_all = viol
            for bname in ("u_subspace", "u_box", "u_ellip"):
                v_b = true_max - comps[bname]
                if v_b > max_viol_all:
                    max_viol_all = v_b
            if not (u_star <= comps["u_ellip"] + 1e-15 and u_star <= comps["u_box"] + 1e-15):
                strict_tight_all = False
            if dim == 256 and not is_ill:
                n_lt_d_star.append(u_star)
                n_lt_d_ellip.append(comps["u_ellip"])
            checks += 1

    assert checks >= 2000, f"Expected >= 2000 checks, got {checks}"
    assert max_viol_all <= 0.0, f"Soundness violation detected: max_viol={max_viol_all}"
    assert strict_tight_all, "U_star failed strict tightness U_star <= min(U_ellip, U_box)"
    mean_u_star = sum(n_lt_d_star) / float(len(n_lt_d_star))
    mean_u_ellip = sum(n_lt_d_ellip) / float(len(n_lt_d_ellip))
    assert mean_u_star < mean_u_ellip, f"Expected mean(U_star) < mean(U_ellip) in N<<D: {mean_u_star} vs {mean_u_ellip}"

    # 2. Non-saturated eta_omit_ub_p90 vs eta_omit_ub_max collapse (ROC-AUC > 0.85)
    p90_scores: List[float] = []
    max_scores: List[float] = []
    fail_labels: List[bool] = []
    for idx in range(200):
        is_fail = idx >= 100
        if is_fail:
            # Majority of heads have elevated omission mass (0.55..0.92), plus 1 outlier at 1.0
            etas = [rng.uniform(0.55, 0.92) for _ in range(9)] + [1.0]
        else:
            # Clean majority (0.02..0.12) + 1 noisy outlier head saturating at 1.0
            etas = [rng.uniform(0.02, 0.12) for _ in range(9)] + [1.0]
        cert = MultiHeadOmissionCertificate.from_head_etas(etas)
        p90_scores.append(cert.eta_omit_ub_p90)
        max_scores.append(cert.eta_omit_ub_max)
        fail_labels.append(is_fail)
    auc_p90 = _roc_auc_pure_stdlib(p90_scores, fail_labels)
    auc_max = _roc_auc_pure_stdlib(max_scores, fail_labels)
    assert auc_p90 > 0.85, f"Expected eta_omit_ub_p90 ROC-AUC > 0.85, got {auc_p90}"
    assert auc_p90 > auc_max, f"Expected p90 AUC ({auc_p90}) > collapsed max AUC ({auc_max})"

    # 3. Cross-layer 0.6 reader-weighted certificate check
    layer_certs = {
        0: MultiHeadOmissionCertificate.from_head_etas([0.8, 0.8, 0.8, 0.8]),
        5: MultiHeadOmissionCertificate.from_head_etas([0.1, 0.1, 0.1, 0.1]),
        9: MultiHeadOmissionCertificate.from_head_etas([0.8, 0.8, 0.8, 0.8]),
    }
    agg_cert = MultiHeadOmissionCertificate.aggregate_layer_certificates(layer_certs, num_layers=10)
    assert agg_cert.eta_omit_ub_reader_weighted < agg_cert.eta_omit_ub_mean

    # 4. 4-permutation equivariance across PERM_MODES + non-multiple-of-16 budgets
    tool_defs = {
        "alpha": [100 + i for i in range(19)],
        "beta": [200 + i for i in range(11)],
        "gamma": [300 + i for i in range(23)],
        "delta": [400 + i for i in range(17)],
    }
    gold = "alpha"
    raw_names = ["alpha", "beta", "gamma", "delta"]
    others = [n for n in raw_names if n != gold]
    perms = {
        "canonical": list(raw_names),
        "reversed": list(reversed(raw_names)),
        "gold_middle": others[:2] + [gold] + others[2:],
        "gold_last": others + [gold],
    }

    # Deterministic per-token embeddings (order-invariant once RoPE & set-parallel isolate tools)
    def _tok_vec(tid: int, dim_k: int = 24) -> List[float]:
        trng = random.Random(tid * 997 + 17)
        return [trng.gauss(0.0, 1.0) for _ in range(dim_k)]

    q_test = [rng.gauss(0.0, 1.0) for _ in range(24)]
    prefix_ids = [10, 11, 12, 13, 14]
    suffix_ids = [900, 901, 902, 903, 904, 905]

    perm_u_by_hash: Dict[str, Dict[str, float]] = {}
    perm_cert_tuples: Dict[str, Tuple[float, float, float]] = {}
    perm_selected_hashes: Dict[str, Tuple[str, ...]] = {}

    for pname, order_names in perms.items():
        pids: List[int] = list(prefix_ids)
        spans: List[Tuple[int, int, str]] = []
        for nm in order_names:
            st = len(pids)
            pids.extend(tool_defs[nm])
            en = len(pids)
            spans.append((st, en, nm))
        t_start = spans[0][0]
        t_end = spans[-1][1]
        pids.extend(suffix_ids)

        pages = partition_tool_aligned_pages(
            len(pids),
            spans,
            block_size=16,
            prompt_ids=pids,
            tools_start=t_start,
            tools_end=t_end,
        )
        # Verify zero boundary crossing
        for pg in pages:
            if pg.kind == "tool":
                matching = [sp for sp in spans if sp[2] == pg.tool_name]
                assert len(matching) == 1
                assert matching[0][0] <= pg.tok_start < pg.tok_end <= matching[0][1]

        keys_seq = [_tok_vec(tid) for tid in pids]
        u_map: Dict[str, float] = {}
        summaries: List[CertifiedSubspaceSummary] = []
        for pg in pages:
            sm = pager.fit_page_head(
                keys_seq[pg.tok_start : pg.tok_end],
                page_id=pg.page_id,
                head_id=0,
                tok_start=pg.tok_start,
                tok_end=pg.tok_end,
                canon_hash=pg.canon_hash,
            )
            summaries.append(sm)
            u_val, _ = pager.upper_bound_dot(sm, q_test)
            u_map[pg.canon_hash] = u_val
        perm_u_by_hash[pname] = u_map

        kept_dots = [_dot(q_test, keys_seq[i]) for i in range(t_start)]
        dropped = [sm for sm, pg in zip(summaries, pages) if pg.kind == "tool"]
        om = pager.page_omission_upper_bound(q_test, dropped, kept_exact_dots=kept_dots)
        cert = MultiHeadOmissionCertificate.from_head_etas([om["eta_omit_ub"], om["eta_omit_ub"] * 0.5])
        perm_cert_tuples[pname] = (cert.eta_omit_ub_p90, cert.eta_omit_ub_mean, cert.eta_omit_ub_max)

        # Deterministic selection under non-multiple-of-16 budget=53
        page_scores = {
            pg.page_id: (10.0 if pg.kind == "prefix" else (0.1 if pg.tool_name == gold else 0.5))
            for pg in pages
        }
        page_eta = {
            pg.page_id: (0.60 if (pg.tool_name == gold and pg.subpage_idx == 0) else 0.02)
            for pg in pages
        }
        mand = [pg.page_id for pg in pages if pg.kind == "prefix"]
        sel = select_certified_pages_v2(
            pages,
            page_scores,
            page_eta,
            budget_B=53,
            tol=0.10,
            mandatory_page_ids=mand,
        )
        assert sel["pages_opened"] > 0 and sel["used_tokens"] <= 53
        perm_selected_hashes[pname] = tuple(sorted(pages[pid].canon_hash for pid in sel["kept_page_ids"]))

    base_u = perm_u_by_hash["canonical"]
    max_perm_diff = 0.0
    for pname in ("reversed", "gold_middle", "gold_last"):
        assert set(perm_u_by_hash[pname]) == set(base_u)
        for ch, val in base_u.items():
            max_perm_diff = max(max_perm_diff, abs(val - perm_u_by_hash[pname][ch]))
        for a, b in zip(perm_cert_tuples["canonical"], perm_cert_tuples[pname]):
            max_perm_diff = max(max_perm_diff, abs(a - b))
        assert perm_selected_hashes[pname] == perm_selected_hashes["canonical"]
    assert max_perm_diff < 1e-6, f"4-perm diff {max_perm_diff} >= 1e-6"

    # 5. Non-multiple-of-16 budgets deadlock regression check
    non_mult_opened: Dict[int, int] = {}
    sample_pages = partition_tool_aligned_pages(
        100,
        [(10, 29, "t0"), (29, 46, "t1"), (46, 67, "t2"), (67, 85, "t3")],
        block_size=16,
        prompt_ids=list(range(100)),
        tools_start=10,
        tools_end=85,
    )
    for b_val in (33, 53, 61, 77):
        scores_b = {pg.page_id: (0.9 if pg.subpage_idx == 1 else 0.2) for pg in sample_pages}
        etas_b = {pg.page_id: (0.45 if pg.tool_name == "t0" and pg.subpage_idx == 0 else 0.01) for pg in sample_pages}
        mand_b = [pg.page_id for pg in sample_pages if pg.kind == "prefix"]
        res_b = select_certified_pages_v2(
            sample_pages,
            scores_b,
            etas_b,
            budget_B=b_val,
            tol=0.10,
            mandatory_page_ids=mand_b,
        )
        assert res_b["used_tokens"] <= b_val
        assert res_b["pages_opened"] > 0, f"Deadlock at budget_B={b_val}: {res_b}"
        non_mult_opened[b_val] = res_b["pages_opened"]

    assert "torch" not in sys.modules and "numpy" not in sys.modules
    print(
        json.dumps(
            {
                "ok": True,
                "pure_stdlib": True,
                "soundness_checks": checks,
                "max_violation": max_viol_all,
                "strict_tightness": strict_tight_all,
                "n_lt_d_mean_u_star": round(mean_u_star, 6),
                "n_lt_d_mean_u_ellip": round(mean_u_ellip, 6),
                "eta_p90_roc_auc": round(auc_p90, 4),
                "eta_max_roc_auc": round(auc_max, 4),
                "perm_equivariance_max_abs_diff": max_perm_diff,
                "non_multiple_of_16_pages_opened": non_mult_opened,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CertifiedDualSubspacePager v2 Pure-CPU Self-Test")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args()
    if ns.selftest:
        raise SystemExit(run_selftest())
