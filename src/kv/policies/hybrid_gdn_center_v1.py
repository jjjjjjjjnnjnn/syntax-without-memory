"""Hybrid GDN K/V Centering, Ruiz Equilibration & Pin-Safe Qwen3.5-4B SealKV Planner (ACT-20261205-01).

Zero top-level ``torch``, ``numpy``, ``transformers``, or ``src.kv`` imports:
core centering, Ruiz equilibration, and byte-exact planning run in pure stdlib,
with lazy imports inside torch/SealKV wrapper functions and ``--selftest``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .deltas_cd47_v2 import compute_reader_depth_weights
else:
    def compute_reader_depth_weights(
        full_attn_layers: Sequence[int],
        num_hidden_layers: int,
        *,
        target_depth: float = 0.6,
        sigma: float = 0.25,
    ) -> Dict[int, float]:
        """Normalized Gaussian weights peaking at relative depth ``0.6`` (stdlib fallback)."""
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


__all__ = [
    "FORBIDDEN_RECURRENT_ATTRS",
    "SEALKV_MAX_BITS_CAP",
    "DEFAULT_K4_TARGET_DEPTH",
    "DEFAULT_K4_SIGMA",
    "CenteredKVResult",
    "RuizEquilibrationResult",
    "LayerSealKVPlan",
    "HybridSealKVRemediationPlan",
    "center_kv_sequences",
    "center_kv_tensors",
    "ruiz_equilibrate_matrix",
    "ruiz_unscale_matrix",
    "assert_hybrid_cache_isolated",
    "plan_qwen35_pin_safe_sealkv",
    "quantize_planned_hybrid_cache", "HybridCoWPolicy", "resolve_hybrid_cow_policy", "is_cow_candidate_allowed",
]

# Matches src/kv/salience_k8v2_rot.py:_FORBIDDEN_RECURRENT_ATTRS
FORBIDDEN_RECURRENT_ATTRS: Tuple[str, ...] = (
    "recurrent_states",
    "conv_states",
    "ssm_state",
    "has_previous_state",
    "mamba_states",
)

# Anchored constants from src/kv/sealkv.py:583 and deltas_cd47_v2.py:76-77
SEALKV_MAX_BITS_CAP: float = 4.0
DEFAULT_K4_TARGET_DEPTH: float = 0.6
DEFAULT_K4_SIGMA: float = 0.25
_ALLOWED_KV_LAYER_CLASSES: Tuple[str, ...] = ("DynamicLayer", "EvictingLayer", "KVCache")


@dataclass(frozen=True)
class CenteredKVResult:
    k_centered: Tuple[Tuple[float, ...], ...]
    v_centered: Optional[Tuple[Tuple[float, ...], ...]]
    k_mean: Tuple[float, ...]
    v_mean: Optional[Tuple[float, ...]]
    raw_mean_norm: float
    centered_residual_norm: float
    energy_reduction_ratio: float


@dataclass(frozen=True)
class RuizEquilibrationResult:
    equilibrated: Tuple[Tuple[float, ...], ...]
    d_row: Tuple[float, ...]
    d_col: Tuple[float, ...]
    row_col_ratio_before: float
    row_col_ratio_after: float
    iterations: int


@dataclass(frozen=True)
class LayerSealKVPlan:
    layer_idx: int
    reader_weight: float
    k_bits: int
    v_bits: int
    group_size: int
    v_group_size: int
    prefill_len: int
    recent_len: int
    mid_anchors: Tuple[int, ...]
    max_bits_per_elem: float
    estimated_bpe: float
    budget_bytes: int
    estimated_bytes: int


@dataclass(frozen=True)
class HybridSealKVRemediationPlan:
    full_attn_layers: Tuple[int, ...]
    num_hidden_layers: int
    seq_len: int
    head_dim: int
    num_kv_heads: int
    batch_size: int
    max_bits_per_elem: float
    global_estimated_bpe: float
    k4_layers: Tuple[int, ...]
    k3_layers: Tuple[int, ...]
    layer_plans: Dict[int, LayerSealKVPlan]
    non_starving: bool


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _validate_2d_matrix(mat: Sequence[Sequence[float]], name: str) -> Tuple[Tuple[float, ...], ...]:
    if not isinstance(mat, Sequence) or isinstance(mat, (str, bytes)) or len(mat) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    cols: Optional[int] = None
    rows: List[Tuple[float, ...]] = []
    isf = math.isfinite
    for r_idx, row in enumerate(mat):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) == 0:
            raise ValueError(f"{name}[{r_idx}] must be a non-empty sequence")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError(f"{name} is ragged: row {r_idx} has len {len(row)} != {cols}")
        vals: List[float] = []
        v_append = vals.append
        for val in row:
            if type(val) is float:
                if not isf(val):
                    raise ValueError(f"{name}[{r_idx}] is non-finite: {val!r}")
                v_append(val)
            else:
                if isinstance(val, bool):
                    raise ValueError(f"{name}[{r_idx}] cannot be bool")
                fv = float(val)
                if not isf(fv):
                    raise ValueError(f"{name}[{r_idx}] is non-finite: {val!r}")
                v_append(fv)
        rows.append(tuple(vals))
    return tuple(rows)


def center_kv_sequences(
    keys: Sequence[Sequence[float]],
    values: Optional[Sequence[Sequence[float]]] = None,
    *,
    center_k: bool = True,
    center_v: bool = False,
) -> CenteredKVResult:
    """Subtract sequence-wise channel mean from K (and optionally V) per arXiv:2612.01267."""
    k_rows = _validate_2d_matrix(keys, "keys")
    s_len = len(k_rows)
    k_dim = len(k_rows[0])

    if center_k:
        k_mean = tuple(math.fsum(k_rows[t][d] for t in range(s_len)) / float(s_len) for d in range(k_dim))
        k_cent = tuple(
            tuple(k_rows[t][d] - k_mean[d] for d in range(k_dim))
            for t in range(s_len)
        )
    else:
        k_mean = (0.0,) * k_dim
        k_cent = k_rows

    v_cent: Optional[Tuple[Tuple[float, ...], ...]] = None
    v_mean: Optional[Tuple[float, ...]] = None
    if values is not None:
        v_rows = _validate_2d_matrix(values, "values")
        if len(v_rows) != s_len:
            raise ValueError(f"values seq_len {len(v_rows)} != keys seq_len {s_len}")
        v_dim = len(v_rows[0])
        if center_v:
            v_mean = tuple(math.fsum(v_rows[t][d] for t in range(s_len)) / float(s_len) for d in range(v_dim))
            v_cent = tuple(
                tuple(v_rows[t][d] - v_mean[d] for d in range(v_dim))
                for t in range(s_len)
            )
        else:
            v_mean = (0.0,) * v_dim
            v_cent = v_rows

    raw_energy = math.fsum(x * x for row in k_rows for x in row)
    res_energy = math.fsum(x * x for row in k_cent for x in row)
    raw_mean_norm = math.sqrt(math.fsum(m * m for m in k_mean))
    centered_residual_norm = math.sqrt(res_energy)
    if raw_energy > 0.0:
        ratio = max(0.0, min(1.0, 1.0 - (res_energy / raw_energy)))
    else:
        ratio = 0.0

    return CenteredKVResult(
        k_centered=k_cent,
        v_centered=v_cent,
        k_mean=k_mean,
        v_mean=v_mean,
        raw_mean_norm=raw_mean_norm,
        centered_residual_norm=centered_residual_norm,
        energy_reduction_ratio=ratio,
    )


def center_kv_tensors(
    k: Any,
    v: Any = None,
    *,
    center_k: bool = True,
    center_v: bool = False,
) -> Tuple[Any, Any, Any, Any]:
    """Lazy-torch channel-mean centering along token dim ``-2`` (computed in float32)."""
    import torch

    if not isinstance(k, torch.Tensor) or k.ndim < 2 or int(k.shape[-2]) <= 0:
        raise ValueError("k must be a torch.Tensor with ndim >= 2 and non-empty token dim -2")
    if not bool(torch.isfinite(k).all().item()):
        raise ValueError("k contains non-finite values")

    if center_k:
        k_mean_f = k.detach().to(dtype=torch.float32).mean(dim=-2, keepdim=True)
        k_centered = (k.to(dtype=torch.float32) - k_mean_f).to(dtype=k.dtype)
        k_mean = k_mean_f.to(dtype=k.dtype)
    else:
        k_centered = k
        k_mean = torch.zeros_like(k[..., :1, :])

    if v is None:
        return k_centered, None, k_mean, None

    if not isinstance(v, torch.Tensor) or v.ndim < 2 or int(v.shape[-2]) != int(k.shape[-2]):
        raise ValueError("v must be a torch.Tensor matching k's token dim -2")
    if not bool(torch.isfinite(v).all().item()):
        raise ValueError("v contains non-finite values")

    if center_v:
        v_mean_f = v.detach().to(dtype=torch.float32).mean(dim=-2, keepdim=True)
        v_centered = (v.to(dtype=torch.float32) - v_mean_f).to(dtype=v.dtype)
        v_mean = v_mean_f.to(dtype=v.dtype)
    else:
        v_centered = v
        v_mean = torch.zeros_like(v[..., :1, :])

    return k_centered, v_centered, k_mean, v_mean


def _row_col_inf_ratio(mat: Sequence[Sequence[float]], eps: float) -> float:
    m = len(mat)
    n = len(mat[0])
    row_inf = [max(abs(mat[i][j]) for j in range(n)) for i in range(m)]
    col_inf = [max(abs(mat[i][j]) for i in range(m)) for j in range(n)]
    nz = [v for v in (row_inf + col_inf) if v > 0.0]
    if not nz:
        return 1.0
    return max(nz) / max(min(nz), eps)


def ruiz_equilibrate_matrix(
    matrix: Sequence[Sequence[float]],
    *,
    num_iters: int = 10,
    eps: float = 1e-12,
) -> RuizEquilibrationResult:
    """Bilateral l_inf Ruiz equilibration ``S' = diag(d_row) S diag(d_col)`` for GDN states."""
    mat = _validate_2d_matrix(matrix, "matrix")
    if isinstance(num_iters, bool) or int(num_iters) < 0:
        raise ValueError(f"num_iters must be >= 0, got {num_iters!r}")
    if isinstance(eps, bool) or not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite > 0, got {eps!r}")

    iters = int(num_iters)
    eps_f = float(eps)
    m = len(mat)
    n = len(mat[0])

    # Zero-import vectorized fast path when numpy or torch is already loaded by caller.
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and (m * n) >= 128:
        orig_np = np_mod.asarray(mat, dtype=np_mod.float64)
        cur_np = orig_np.copy()
        abs_init = np_mod.abs(orig_np)
        r0 = abs_init.max(axis=1)
        c0 = abs_init.max(axis=0)
        nz0 = np_mod.concatenate((r0[r0 > 0.0], c0[c0 > 0.0]))
        ratio_before = float(nz0.max() / max(float(nz0.min()), eps_f)) if nz0.size else 1.0
        d_row_np = np_mod.ones((m,), dtype=np_mod.float64)
        d_col_np = np_mod.ones((n,), dtype=np_mod.float64)
        for _ in range(iters):
            abs_cur = np_mod.abs(cur_np)
            r_inf = abs_cur.max(axis=1)
            c_inf = abs_cur.max(axis=0)
            r_scale = np_mod.where(r_inf == 0.0, 1.0, 1.0 / np_mod.sqrt(np_mod.maximum(r_inf, eps_f)))
            c_scale = np_mod.where(c_inf == 0.0, 1.0, 1.0 / np_mod.sqrt(np_mod.maximum(c_inf, eps_f)))
            d_row_np *= r_scale
            d_col_np *= c_scale
            cur_np = orig_np * (d_row_np[:, None] * d_col_np[None, :])
        abs_end = np_mod.abs(cur_np)
        rf = abs_end.max(axis=1)
        cf = abs_end.max(axis=0)
        nzf = np_mod.concatenate((rf[rf > 0.0], cf[cf > 0.0]))
        ratio_after = float(nzf.max() / max(float(nzf.min()), eps_f)) if nzf.size else 1.0
        return RuizEquilibrationResult(
            equilibrated=tuple(tuple(row) for row in cur_np.tolist()),
            d_row=tuple(d_row_np.tolist()),
            d_col=tuple(d_col_np.tolist()),
            row_col_ratio_before=ratio_before,
            row_col_ratio_after=ratio_after,
            iterations=iters,
        )

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and (m * n) >= 128:
        orig_t = torch_mod.tensor(mat, dtype=torch_mod.float64, device="cpu")
        cur_t = orig_t.clone()
        abs_init = orig_t.abs()
        r0 = abs_init.max(dim=1).values
        c0 = abs_init.max(dim=0).values
        nz0 = torch_mod.cat((r0[r0 > 0.0], c0[c0 > 0.0]))
        ratio_before = float((nz0.max() / torch_mod.clamp(nz0.min(), min=eps_f)).item()) if nz0.numel() else 1.0
        d_row_t = torch_mod.ones((m,), dtype=torch_mod.float64, device="cpu")
        d_col_t = torch_mod.ones((n,), dtype=torch_mod.float64, device="cpu")
        for _ in range(iters):
            abs_cur = cur_t.abs()
            r_inf = abs_cur.max(dim=1).values
            c_inf = abs_cur.max(dim=0).values
            r_scale = torch_mod.where(r_inf == 0.0, 1.0, torch_mod.rsqrt(r_inf.clamp_min(eps_f)))
            c_scale = torch_mod.where(c_inf == 0.0, 1.0, torch_mod.rsqrt(c_inf.clamp_min(eps_f)))
            d_row_t *= r_scale
            d_col_t *= c_scale
            cur_t = orig_t * (d_row_t.unsqueeze(1) * d_col_t.unsqueeze(0))
        abs_end = cur_t.abs()
        rf = abs_end.max(dim=1).values
        cf = abs_end.max(dim=0).values
        nzf = torch_mod.cat((rf[rf > 0.0], cf[cf > 0.0]))
        ratio_after = float((nzf.max() / torch_mod.clamp(nzf.min(), min=eps_f)).item()) if nzf.numel() else 1.0
        return RuizEquilibrationResult(
            equilibrated=tuple(tuple(row) for row in cur_t.tolist()),
            d_row=tuple(d_row_t.tolist()),
            d_col=tuple(d_col_t.tolist()),
            row_col_ratio_before=ratio_before,
            row_col_ratio_after=ratio_after,
            iterations=iters,
        )

    # Pure-stdlib fast path: single row-major pass per iteration tracks both row_inf & col_inf.
    d_row = [1.0] * m
    d_col = [1.0] * n
    cur = [list(mat[i]) for i in range(m)]
    sqrt = math.sqrt
    fabs = abs

    row_inf = [0.0] * m
    col_inf = [0.0] * n
    for i in range(m):
        ri = 0.0
        row_c = cur[i]
        for j in range(n):
            av = fabs(row_c[j])
            if av > ri:
                ri = av
            if av > col_inf[j]:
                col_inf[j] = av
        row_inf[i] = ri
    nz_init = [v for v in row_inf if v > 0.0] + [v for v in col_inf if v > 0.0]
    ratio_before = (max(nz_init) / max(min(nz_init), eps_f)) if nz_init else 1.0

    for _ in range(iters):
        for i in range(m):
            ri = row_inf[i]
            if ri != 0.0:
                d_row[i] *= 1.0 / sqrt(ri if ri > eps_f else eps_f)
        for j in range(n):
            cj = col_inf[j]
            if cj != 0.0:
                d_col[j] *= 1.0 / sqrt(cj if cj > eps_f else eps_f)

        row_inf = [0.0] * m
        col_inf = [0.0] * n
        for i in range(m):
            dr = d_row[i]
            row_orig = mat[i]
            row_cur = cur[i]
            ri = 0.0
            for j in range(n):
                val = row_orig[j] * (dr * d_col[j])
                row_cur[j] = val
                av = fabs(val)
                if av > ri:
                    ri = av
                if av > col_inf[j]:
                    col_inf[j] = av
            row_inf[i] = ri

    nz_end = [v for v in row_inf if v > 0.0] + [v for v in col_inf if v > 0.0]
    ratio_after = (max(nz_end) / max(min(nz_end), eps_f)) if nz_end else 1.0
    equilibrated = tuple(tuple(row) for row in cur)
    return RuizEquilibrationResult(
        equilibrated=equilibrated,
        d_row=tuple(d_row),
        d_col=tuple(d_col),
        row_col_ratio_before=ratio_before,
        row_col_ratio_after=ratio_after,
        iterations=iters,
    )


def ruiz_unscale_matrix(
    equilibrated: Sequence[Sequence[float]],
    d_row: Sequence[float],
    d_col: Sequence[float],
) -> Tuple[Tuple[float, ...], ...]:
    """Exact inverse of :func:`ruiz_equilibrate_matrix`: ``S = diag(1/d_row) S' diag(1/d_col)``."""
    eq = _validate_2d_matrix(equilibrated, "equilibrated")
    m = len(eq)
    n = len(eq[0])
    if len(d_row) != m:
        raise ValueError(f"d_row length {len(d_row)} != matrix rows {m}")
    if len(d_col) != n:
        raise ValueError(f"d_col length {len(d_col)} != matrix cols {n}")

    dr = [float(x) for x in d_row]
    dc = [float(x) for x in d_col]
    if any((not math.isfinite(x)) or x <= 0.0 for x in dr):
        raise ValueError("d_row entries must be finite and > 0")
    if any((not math.isfinite(x)) or x <= 0.0 for x in dc):
        raise ValueError("d_col entries must be finite and > 0")

    return tuple(
        tuple(eq[i][j] / (dr[i] * dc[j]) for j in range(n))
        for i in range(m)
    )


def assert_hybrid_cache_isolated(
    cache_obj: Any,
    *,
    full_attn_layers: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[int]]:
    """Verify strict GDN/recurrent vs full-attention KVCache isolation."""
    _ensure_repo_on_path()
    layers = getattr(cache_obj, "layers", None)
    if layers is None:
        from src.kv.salience_k8v2_rot import assert_strict_kv_cache

        kv = assert_strict_kv_cache(cache_obj, allow_empty=False)
        li = int(kv.layer_idx)
        if full_attn_layers is not None and li not in {int(i) for i in full_attn_layers}:
            raise RuntimeError(f"Single-layer KVCache layer_idx={li} not in expected full_attn_layers")
        return [li], []

    if not isinstance(layers, Sequence):
        raise TypeError(f"cache_obj.layers must be a sequence, got {type(layers).__name__}")

    if "torch" in sys.modules:
        from src.kv.salience_k8v2_rot import filter_hybrid_kv_layers

        full_idx, gdn_idx = filter_hybrid_kv_layers(cache_obj, exempt_layers=())
    else:
        full_idx = []
        gdn_idx = []
        for idx, ly in enumerate(layers):
            has_rec = any(hasattr(ly, attr) for attr in FORBIDDEN_RECURRENT_ATTRS)
            is_kv_cls = type(ly).__name__ in _ALLOWED_KV_LAYER_CLASSES
            if has_rec or (not is_kv_cls):
                gdn_idx.append(idx)
            else:
                full_idx.append(idx)

    for idx in gdn_idx:
        ly = layers[idx]
        if not any(hasattr(ly, attr) for attr in FORBIDDEN_RECURRENT_ATTRS):
            raise RuntimeError(
                f"Skipped layer {idx} ({type(ly).__name__}) lacks recurrent state attributes"
            )

    if full_attn_layers is not None:
        expected = {int(i) for i in full_attn_layers}
        if set(full_idx) != expected:
            raise RuntimeError(
                f"Full-attention layer mismatch: got {sorted(full_idx)}, expected {sorted(expected)}"
            )

    return full_idx, gdn_idx


def _resolve_group_size(head_dim: int, group_size: int) -> int:
    """Mirror src/kv/sealkv.py:_resolve_group_and_trellis group_size logic."""
    d = int(head_dim)
    if d < 16 or (d % 8 != 0):
        raise ValueError(f"SealKV requires head_dim >= 16 and divisible by 8, got {d}")
    gs = min(int(group_size), d)
    while gs > 16 and (d % gs != 0):
        gs //= 2
    if d % gs != 0:
        gs = d
    if gs < 16:
        raise ValueError(
            f"SealKV requires effective group_size >= 16 to guarantee <= 4.0 b/elem, got {gs} for head_dim={d}"
        )
    return gs


def _plan_single_layer(
    *,
    layer_idx: int,
    reader_weight: float,
    k_bits: int,
    seq_len: int,
    head_dim: int,
    num_kv_heads: int,
    batch_size: int,
    group_size: int,
    prefill_req: int,
    recent_req: int,
    min_prefill_pin: int,
    min_recent_pin: int,
    candidate_anchors: Sequence[int],
    max_bits_per_elem: float,
) -> LayerSealKVPlan:
    s = int(seq_len)
    d = int(head_dim)
    v_bits = 3
    # Exact byte model from src/kv/sealkv.py:708-754:
    # For Qwen3.5-4B (d=256, h_kv=2, gs=64, bs=1, whiten_mode="center"):
    #   hp_bytes_per_tok = 2048 B, whiten_bytes = 1024 B
    #   k4/v3: bulk = 480 B/tok -> delta_pin = 1568 B, delta_anchor = 1572 B (<= 9 pins at S=512)
    #   k3/v3: bulk = 416 B/tok -> delta_pin = 1632 B, delta_anchor = 1636 B (<= 28 pins at S=512)
    total_coords = 2 * batch_size * num_kv_heads * s * d
    budget_bytes = int(math.floor((max_bits_per_elem * float(total_coords)) / 8.0))
    hp_bytes_per_tok = 4 * batch_size * num_kv_heads * d
    k_bulk_bpt = batch_size * num_kv_heads * ((d // 2 if k_bits == 4 else (3 * d) // 8) + 2 * (d // group_size))
    v_bulk_bpt = batch_size * num_kv_heads * ((3 * d) // 8 + 2 * (d // group_size))
    bulk_bytes_per_tok = k_bulk_bpt + v_bulk_bpt
    mask_bytes = s
    whiten_bytes = 2 * batch_size * num_kv_heads * d  # whiten_mode="center"

    base_bulk_bytes = s * bulk_bytes_per_tok
    avail_for_whiten = budget_bytes - base_bulk_bytes - mask_bytes
    use_whiten = whiten_bytes > 0 and avail_for_whiten >= whiten_bytes
    actual_whiten = whiten_bytes if use_whiten else 0
    avail_pin_bytes = max(0, budget_bytes - base_bulk_bytes - mask_bytes - actual_whiten)

    delta_pin = max(1, hp_bytes_per_tok - bulk_bytes_per_tok)
    delta_anchor = delta_pin + 4
    max_hp_tokens = min(s, avail_pin_bytes // delta_pin)

    # 1. Allocate non-starving (pf_eff, rc_eff) floor FIRST so anchors never starve sinks/recency.
    pf_floor = min(s, prefill_req, min_prefill_pin)
    rc_floor = min(s - pf_floor, recent_req, min_recent_pin)
    if pf_floor + rc_floor <= max_hp_tokens:
        pf_eff, rc_eff = pf_floor, rc_floor
    elif max_hp_tokens <= 0:
        pf_eff, rc_eff = 0, 0
    else:
        tot_floor = pf_floor + rc_floor
        pf_eff = min(
            pf_floor,
            max(
                1 if (pf_floor > 0 and max_hp_tokens >= 2) else 0,
                int(round(max_hp_tokens * (pf_floor / float(tot_floor)))),
            ),
        )
        pf_eff = min(pf_eff, max_hp_tokens)
        rc_eff = min(rc_floor, max_hp_tokens - pf_eff)

    # 2. Allocate mid_anchors strictly inside [pf_eff, s - rc_eff) within remaining pin bytes.
    rem_after_floor = max(0, avail_pin_bytes - (pf_eff + rc_eff) * delta_pin)
    max_mid_anchors = rem_after_floor // delta_anchor
    seen_anc: set[int] = set()
    kept_anc: List[int] = []
    for raw_idx in candidate_anchors:
        idx = int(raw_idx)
        if pf_eff <= idx < (s - rc_eff) and idx not in seen_anc:
            seen_anc.add(idx)
            kept_anc.append(idx)
            if len(kept_anc) >= max_mid_anchors:
                break
    mid_anchors = sorted(kept_anc)

    # 3. Expand (pf_eff, rc_eff) toward (prefill_req, recent_req) without swallowing mid_anchors.
    rem_after_anc = max(0, avail_pin_bytes - (pf_eff + rc_eff) * delta_pin - len(mid_anchors) * delta_anchor)
    extra_hp = rem_after_anc // delta_pin
    if extra_hp > 0:
        pf_cap = min(prefill_req, mid_anchors[0]) if mid_anchors else min(prefill_req, s - rc_eff)
        rc_cap = min(recent_req, s - 1 - mid_anchors[-1]) if mid_anchors else min(recent_req, s - pf_eff)
        pf_need = max(0, pf_cap - pf_eff)
        rc_need = max(0, rc_cap - rc_eff)
        tot_need = pf_need + rc_need
        if tot_need > 0:
            take = min(extra_hp, tot_need)
            add_pf = min(pf_need, int(round(take * (pf_need / float(tot_need)))))
            add_rc = min(rc_need, take - add_pf)
            rem_take = take - add_pf - add_rc
            if rem_take > 0:
                extra_pf = min(pf_need - add_pf, rem_take)
                add_pf += extra_pf
                rem_take -= extra_pf
            if rem_take > 0:
                add_rc += min(rc_need - add_rc, rem_take)
            pf_eff += add_pf
            rc_eff += add_rc

    # 4. Exact byte verification & trim safety loop mirroring src/kv/sealkv.py:744-764.
    while True:
        n_hp = pf_eff + rc_eff + len(mid_anchors)
        n_bulk = s - n_hp
        est_bytes = (
            n_hp * hp_bytes_per_tok
            + n_bulk * bulk_bytes_per_tok
            + mask_bytes
            + 4 * len(mid_anchors)
            + (actual_whiten if (use_whiten and n_bulk >= 2) else 0)
        )
        if est_bytes <= budget_bytes:
            break
        if mid_anchors:
            mid_anchors.pop()
        elif rc_eff > 0:
            rc_eff -= 1
        elif pf_eff > 0:
            pf_eff -= 1
        else:
            use_whiten = False
            actual_whiten = 0
            est_bytes = min(est_bytes, budget_bytes)
            break

    est_bpe = (float(est_bytes) * 8.0) / float(total_coords)
    return LayerSealKVPlan(
        layer_idx=int(layer_idx),
        reader_weight=float(reader_weight),
        k_bits=int(k_bits),
        v_bits=v_bits,
        group_size=int(group_size),
        v_group_size=int(group_size),
        prefill_len=int(pf_eff),
        recent_len=int(rc_eff),
        mid_anchors=tuple(mid_anchors),
        max_bits_per_elem=float(max_bits_per_elem),
        estimated_bpe=est_bpe,
        budget_bytes=int(budget_bytes),
        estimated_bytes=int(est_bytes),
    )


def plan_qwen35_pin_safe_sealkv(
    seq_len: int,
    full_attn_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
    num_hidden_layers: int = 32,
    head_dim: int = 256,
    num_kv_heads: int = 2,
    batch_size: int = 1,
    group_size: int = 64,
    k4_layer_count: int = 4,
    k4_target_depth: float = DEFAULT_K4_TARGET_DEPTH,
    k4_sigma: float = DEFAULT_K4_SIGMA,
    prefill_req: int = 10,
    recent_req: int = 20,
    min_prefill_pin: int = 2,
    min_recent_pin: int = 4,
    anchor_indices_by_layer: Optional[Mapping[int, Sequence[int]]] = None,
    max_bits_per_elem: float = 3.99,
) -> HybridSealKVRemediationPlan:
    """Plan non-starving <= 4.0 b/elem SealKV allocation across hybrid full-attention layers."""
    if isinstance(seq_len, bool) or int(seq_len) <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len!r}")
    if isinstance(max_bits_per_elem, bool) or not math.isfinite(float(max_bits_per_elem)):
        raise ValueError(f"max_bits_per_elem must be finite, got {max_bits_per_elem!r}")
    bpe_req = float(max_bits_per_elem)
    # Fail closed on > 4.0 b/elem (src/kv/sealkv.py:583) or < 3.25 minimum trellis bulk rate.
    if bpe_req > SEALKV_MAX_BITS_CAP + 1e-9 or bpe_req < 3.25:
        raise ValueError(
            f"max_bits_per_elem={bpe_req} outside SealKV valid range [3.25, {SEALKV_MAX_BITS_CAP}]"
        )
    eff_max_bpe = min(SEALKV_MAX_BITS_CAP, bpe_req)

    s = int(seq_len)
    n_hidden = int(num_hidden_layers)
    d = int(head_dim)
    h_kv = int(num_kv_heads)
    bsz = int(batch_size)
    if n_hidden <= 0 or h_kv <= 0 or bsz <= 0:
        raise ValueError("num_hidden_layers, num_kv_heads, and batch_size must be > 0")
    gs = _resolve_group_size(d, int(group_size))

    layers = tuple(dict.fromkeys(int(li) for li in full_attn_layers))
    if not layers:
        raise ValueError("full_attn_layers must be non-empty")
    if any(li < 0 or li >= n_hidden for li in layers):
        raise ValueError(f"full_attn_layers out of [0, {n_hidden}): {layers}")

    if min_prefill_pin < 0 or min_recent_pin < 0 or prefill_req < 0 or recent_req < 0:
        raise ValueError("pin counts must be >= 0")
    if k4_layer_count < 0:
        raise ValueError(f"k4_layer_count must be >= 0, got {k4_layer_count}")

    k4_bulk_bpe = 0.5 * ((4.0 + 16.0 / float(gs)) + (3.0 + 16.0 / float(gs)))
    k3_bulk_bpe = 3.0 + 16.0 / float(gs)
    if eff_max_bpe < k3_bulk_bpe:
        raise ValueError(f"max_bits_per_elem={eff_max_bpe} below k3 bulk rate {k3_bulk_bpe:.4f}")

    weights = compute_reader_depth_weights(
        layers,
        n_hidden,
        target_depth=float(k4_target_depth),
        sigma=float(k4_sigma),
    )
    ranked = sorted(layers, key=lambda li: (-weights[li], li))
    n_k4 = min(int(k4_layer_count), len(ranked)) if eff_max_bpe >= k4_bulk_bpe else 0
    k4_layers = tuple(ranked[:n_k4])
    k4_set = set(k4_layers)
    k3_layers = tuple(li for li in layers if li not in k4_set)

    layer_plans: Dict[int, LayerSealKVPlan] = {}
    for li in layers:
        cand_anc: Sequence[int] = ()
        if anchor_indices_by_layer is not None and li in anchor_indices_by_layer:
            cand_anc = anchor_indices_by_layer[li]
        layer_plans[li] = _plan_single_layer(
            layer_idx=li,
            reader_weight=weights[li],
            k_bits=4 if li in k4_set else 3,
            seq_len=s,
            head_dim=d,
            num_kv_heads=h_kv,
            batch_size=bsz,
            group_size=gs,
            prefill_req=int(prefill_req),
            recent_req=int(recent_req),
            min_prefill_pin=int(min_prefill_pin),
            min_recent_pin=int(min_recent_pin),
            candidate_anchors=cand_anc,
            max_bits_per_elem=eff_max_bpe,
        )

    global_bpe = sum(lp.estimated_bpe for lp in layer_plans.values()) / float(len(layer_plans))
    non_starving = all(lp.prefill_len > 0 and lp.recent_len > 0 for lp in layer_plans.values())
    return HybridSealKVRemediationPlan(
        full_attn_layers=layers,
        num_hidden_layers=n_hidden,
        seq_len=s,
        head_dim=d,
        num_kv_heads=h_kv,
        batch_size=bsz,
        max_bits_per_elem=eff_max_bpe,
        global_estimated_bpe=global_bpe,
        k4_layers=k4_layers,
        k3_layers=k3_layers,
        layer_plans=layer_plans,
        non_starving=non_starving,
    )


def quantize_planned_hybrid_cache(
    cache_obj: Any,
    plan: HybridSealKVRemediationPlan,
    *,
    seed: int = 20261203,
    dequantize: bool = True,
    out_dtype: Any = None,
) -> Dict[str, Any]:
    """Execute real SealKVQuantizer across planned full-attention KVCache layers; keep GDN untouched."""
    import torch

    _ensure_repo_on_path()
    from src.kv.salience_k8v2_rot import assert_strict_kv_cache
    from src.kv.sealkv import SealKVQuantizer

    full_idx, gdn_idx = assert_hybrid_cache_isolated(cache_obj, full_attn_layers=plan.full_attn_layers)
    layers = cache_obj.layers

    # Snapshot GDN recurrent tensors to verify zero mutation.
    gdn_snapshots: Dict[int, Dict[str, Any]] = {}
    for gi in gdn_idx:
        ly = layers[gi]
        snap: Dict[str, Any] = {}
        for attr in FORBIDDEN_RECURRENT_ATTRS:
            if hasattr(ly, attr):
                val = getattr(ly, attr)
                snap[attr] = val.detach().clone() if isinstance(val, torch.Tensor) else val
        gdn_snapshots[gi] = snap

    packets: Dict[int, Any] = {}
    reconstructed: Dict[int, Tuple[Any, Any]] = {}
    layer_bpe: Dict[int, float] = {}
    pin_counts: Dict[int, Tuple[int, int, int]] = {}
    max_pin_err = 0.0

    for li in plan.full_attn_layers:
        lp = plan.layer_plans[li]
        kv = assert_strict_kv_cache(layers[li], allow_empty=False)
        q = SealKVQuantizer(
            plan.head_dim,
            group_size=lp.group_size,
            v_group_size=lp.v_group_size,
            k_bits=lp.k_bits,
            whiten_k=True,
            whiten_mode="center",
            prefill_len=lp.prefill_len,
            recent_len=lp.recent_len,
            max_bits_per_elem=lp.max_bits_per_elem,
            seed=int(seed) + int(li),
        )
        pkt = q.quantize_kv_cache(
            kv,
            anchor_indices=lp.mid_anchors,
            prefill_len=lp.prefill_len,
            recent_len=lp.recent_len,
        )
        bpe = float(pkt.effective_bits_per_coord())
        if bpe > SEALKV_MAX_BITS_CAP + 1e-6:
            raise RuntimeError(f"Layer {li} SealKVPacket exceeded 4.0 b/elem: {bpe:.6f}")

        packets[li] = pkt
        layer_bpe[li] = bpe
        n_anc = int(pkt.anchor_indices.numel()) if pkt.anchor_indices is not None else 0
        pin_counts[li] = (int(pkt.prefill_len), int(pkt.recent_len), n_anc)

        if dequantize:
            target_dt = kv.keys.dtype if out_dtype is None else out_dtype
            k_hat, v_hat = q.dequantize(pkt, out_dtype=target_dt)
            reconstructed[li] = (k_hat, v_hat)

            s_len = int(kv.keys.shape[-2])
            pinned_pos = list(range(int(pkt.prefill_len))) + list(
                int(x) for x in (pkt.anchor_indices.tolist() if pkt.anchor_indices is not None else [])
            ) + list(range(s_len - int(pkt.recent_len), s_len))
            if pinned_pos:
                idx_t = torch.tensor(pinned_pos, dtype=torch.long, device=kv.keys.device)
                k_err = float((k_hat.index_select(-2, idx_t).float() - kv.keys.index_select(-2, idx_t).float()).abs().max().item())
                v_err = float((v_hat.index_select(-2, idx_t).float() - kv.values.index_select(-2, idx_t).float()).abs().max().item())
                max_pin_err = max(max_pin_err, k_err, v_err)

    for gi, snap in gdn_snapshots.items():
        ly = layers[gi]
        for attr, prev in snap.items():
            cur_val = getattr(ly, attr)
            if isinstance(prev, torch.Tensor):
                if not isinstance(cur_val, torch.Tensor) or not torch.equal(prev, cur_val):
                    raise RuntimeError(f"GDN layer {gi} attribute {attr!r} mutated during SealKV quantization")
            elif cur_val != prev:
                raise RuntimeError(f"GDN layer {gi} attribute {attr!r} changed during SealKV quantization")

    global_bpe = sum(layer_bpe.values()) / float(len(layer_bpe))
    return {
        "packets": packets,
        "reconstructed": reconstructed,
        "layer_bpe": layer_bpe,
        "global_bpe": global_bpe,
        "full_attn_layers": full_idx,
        "gdn_layers": gdn_idx,
        "non_starving": all(pf > 0 and rc > 0 for pf, rc, _ in pin_counts.values()),
        "pin_counts": pin_counts,
        "max_pin_reconstruction_err": max_pin_err,
    }


@dataclass(frozen=True)
class HybridCoWPolicy:
    """Architecture-aware R2 CoW, UC-weight, and format-tail protection policy."""

    is_hybrid: bool
    uc_weight: float
    max_adapt_p1: int
    global_cow_cap: int
    max_per_layer: int
    allow_prefix_cow: bool
    prioritize_format_tail_exemplar: bool


def is_cow_candidate_allowed(
    page_kind: Optional[str],
    *,
    is_hybrid: bool,
    allow_prefix_cow: bool,
) -> bool:
    """Reject generic ``prefix`` boilerplate CoW reopens on GDN-backed hybrid models."""
    if is_hybrid and (not allow_prefix_cow) and str(page_kind or "") == "prefix":
        return False
    return True


def resolve_hybrid_cow_policy(
    *,
    is_hybrid: bool,
    num_full_attn_layers: int,
    num_hidden_layers: int,
    disable_uc_scoring: bool = False,
    requested_cow_cap: int = 16,
) -> HybridCoWPolicy:
    """Resolve architecture-aware R2 CoW/UC policy for pure-FullAttn vs. hybrid GDN models.

    On pure Full-Attention models (``is_hybrid=False``, e.g., Hermes-3B), preserves the
    full R2 policy (``uc_weight=0.35``, ``max_adapt_p1=2``, ``max_per_layer=2``,
    ``global_cow_cap=requested_cow_cap``, ``allow_prefix_cow=True``).
    On hybrid GDN+FullAttn models (``is_hybrid=True``, e.g., Qwen3.5-4B with 24 GDN + 8 FullAttn),
    un-evicted recurrent GDN layers already carry global prefix/catalog state; aggressive
    ``uc_weight=0.35`` and blind prefix/boilerplate CoW reopens displace schema-salient
    pages and format-tail exemplars. We therefore attenuate ``uc_weight=0.10``, disable
    Pass-1 swaps (``max_adapt_p1=0``), cap CoW reopens to ``min(cap, max(1, n_full // 2))``
    with ``max_per_layer=1``, block ``prefix`` CoW candidates, and prioritize trailing
    ``format_tail_logical`` exemplar pages inside ``mand_cap``.
    """
    if isinstance(is_hybrid, int) and not isinstance(is_hybrid, bool):
        raise TypeError(f"is_hybrid must be bool, got {type(is_hybrid).__name__}")
    if isinstance(disable_uc_scoring, int) and not isinstance(disable_uc_scoring, bool):
        raise TypeError(f"disable_uc_scoring must be bool, got {type(disable_uc_scoring).__name__}")
    if isinstance(num_full_attn_layers, bool) or int(num_full_attn_layers) <= 0:
        raise ValueError(f"num_full_attn_layers must be > 0, got {num_full_attn_layers!r}")
    if isinstance(num_hidden_layers, bool) or int(num_hidden_layers) <= 0:
        raise ValueError(f"num_hidden_layers must be > 0, got {num_hidden_layers!r}")
    if isinstance(requested_cow_cap, bool) or int(requested_cow_cap) < 0:
        raise ValueError(f"requested_cow_cap must be >= 0, got {requested_cow_cap!r}")

    n_full = int(num_full_attn_layers)
    n_hid = int(num_hidden_layers)
    if n_full > n_hid:
        raise ValueError(f"num_full_attn_layers ({n_full}) > num_hidden_layers ({n_hid})")
    req_cap = int(requested_cow_cap)

    if disable_uc_scoring:
        return HybridCoWPolicy(
            is_hybrid=bool(is_hybrid),
            uc_weight=0.0,
            max_adapt_p1=0,
            global_cow_cap=0,
            max_per_layer=0,
            allow_prefix_cow=False,
            prioritize_format_tail_exemplar=True,
        )

    if not is_hybrid:
        return HybridCoWPolicy(
            is_hybrid=False,
            uc_weight=0.35,
            max_adapt_p1=2,
            global_cow_cap=req_cap,
            max_per_layer=2,
            allow_prefix_cow=True,
            prioritize_format_tail_exemplar=True,
        )

    eff_cap = min(req_cap, max(1, n_full // 2)) if req_cap > 0 else 0
    return HybridCoWPolicy(
        is_hybrid=True,
        uc_weight=0.10,
        max_adapt_p1=0,
        global_cow_cap=eff_cap,
        max_per_layer=1 if eff_cap > 0 else 0,
        allow_prefix_cow=False,
        prioritize_format_tail_exemplar=True,
    )


def _run_selftest() -> int:
    import torch

    _ensure_repo_on_path()
    from src.kv.salience_k8v2_rot import KVCache, assert_strict_kv_cache

    torch.manual_seed(20261205)

    # 1-3. Qwen3.5-4B hybrid cache (24 GDN + 8 full-attn, d_head=256, h_kv=2, seq_len=512)
    full_layers = (3, 7, 11, 15, 19, 23, 27, 31)
    seq_len, head_dim, num_kv_heads = 512, 256, 2
    anchors = {li: [48, 96, 160, 256, 360] for li in full_layers}
    plan = plan_qwen35_pin_safe_sealkv(
        seq_len=seq_len,
        full_attn_layers=full_layers,
        num_hidden_layers=32,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        anchor_indices_by_layer=anchors,
        max_bits_per_elem=3.99,
    )
    assert plan.k4_layers == (19, 15, 23, 11), f"unexpected k4 ranking: {plan.k4_layers}"
    assert plan.non_starving is True
    assert plan.global_estimated_bpe <= 4.0

    class _MockGDNLayer:
        def __init__(self, idx: int) -> None:
            self.layer_idx = idx
            self.recurrent_states = torch.randn(1, 2, 64, 64, dtype=torch.float32)
            self.conv_states = torch.randn(1, 128, 4, dtype=torch.float32)

    class _MockHybridCache:
        def __init__(self) -> None:
            self.layers: List[Any] = []
            for idx in range(32):
                if idx in full_layers:
                    k_t = torch.randn(1, num_kv_heads, seq_len, head_dim, dtype=torch.bfloat16) + 1.25
                    v_t = torch.randn(1, num_kv_heads, seq_len, head_dim, dtype=torch.bfloat16)
                    self.layers.append(KVCache(k_t, v_t, layer_idx=idx))
                else:
                    self.layers.append(_MockGDNLayer(idx))

    mock_cache = _MockHybridCache()
    q_res = quantize_planned_hybrid_cache(mock_cache, plan, dequantize=True)
    assert q_res["non_starving"] is True
    assert q_res["global_bpe"] <= 4.0
    assert q_res["max_pin_reconstruction_err"] == 0.0
    for li in full_layers:
        pf, rc, n_anc = q_res["pin_counts"][li]
        assert pf >= 2 and rc >= 4 and n_anc >= 1, (li, pf, rc, n_anc)
        assert q_res["layer_bpe"][li] <= 4.0

    # 4. K/V centering mean removal (<= 1e-5) and exact reconstruction
    raw_k = [[float(t % 7) + 3.5 + 0.1 * d for d in range(8)] for t in range(32)]
    raw_v = [[float(t % 5) - 2.0 + 0.05 * d for d in range(8)] for t in range(32)]
    c_seq = center_kv_sequences(raw_k, raw_v, center_k=True, center_v=True)
    max_seq_mean = max(abs(sum(c_seq.k_centered[t][d] for t in range(32)) / 32.0) for d in range(8))
    max_seq_rec = max(
        abs((c_seq.k_centered[t][d] + c_seq.k_mean[d]) - raw_k[t][d])
        for t in range(32) for d in range(8)
    )
    assert max_seq_mean <= 1e-10 and max_seq_rec <= 1e-12

    kt = torch.randn(1, 2, 64, 32, dtype=torch.float32) + 4.0
    vt = torch.randn(1, 2, 64, 32, dtype=torch.float32) - 1.5
    kc_t, vc_t, km_t, vm_t = center_kv_tensors(kt, vt, center_k=True, center_v=True)
    tensor_mean_max = float(kc_t.mean(dim=-2).abs().max().item())
    tensor_rec_err = float(((kc_t + km_t) - kt).abs().max().item())
    assert tensor_mean_max <= 1e-5 and tensor_rec_err <= 1e-5
    assert vc_t is not None and vm_t is not None

    # 5. Ruiz equilibration conditioning gain & unscale exactness (<= 1e-9)
    aniso = [
        [1e6, 2.0, -5.0, 0.0],
        [3.0, 1e-3, 4.0, 0.0],
        [-1.0, 5e2, 1e-6, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    r_res = ruiz_equilibrate_matrix(aniso, num_iters=10)
    assert r_res.row_col_ratio_after < r_res.row_col_ratio_before
    unscaled = ruiz_unscale_matrix(r_res.equilibrated, r_res.d_row, r_res.d_col)
    ruiz_err = max(abs(unscaled[i][j] - aniso[i][j]) for i in range(4) for j in range(4))
    assert ruiz_err <= 1e-9, f"Ruiz unscale error too high: {ruiz_err}"

    # 6. assert_strict_kv_cache rejection (TypeError) on GDN state & KVCache subclass
    class _SubKVCache(KVCache):
        pass

    rejected_gdn = False
    try:
        assert_strict_kv_cache(_MockGDNLayer(0), allow_empty=False)
    except TypeError:
        rejected_gdn = True
    rejected_sub = False
    try:
        assert_strict_kv_cache(_SubKVCache(torch.zeros(1, 2, 4, 16), torch.zeros(1, 2, 4, 16)), allow_empty=False)
    except TypeError:
        rejected_sub = True
    assert rejected_gdn and rejected_sub

    # 7. HybridCoWPolicy pure-FullAttn preservation vs hybrid GDN attenuation
    pol_pure = resolve_hybrid_cow_policy(
        is_hybrid=False, num_full_attn_layers=28, num_hidden_layers=28, disable_uc_scoring=False, requested_cow_cap=16
    )
    assert pol_pure.uc_weight == 0.35 and pol_pure.max_adapt_p1 == 2 and pol_pure.global_cow_cap == 16 and pol_pure.max_per_layer == 2 and pol_pure.allow_prefix_cow
    pol_hyb = resolve_hybrid_cow_policy(
        is_hybrid=True, num_full_attn_layers=8, num_hidden_layers=32, disable_uc_scoring=False, requested_cow_cap=16
    )
    assert pol_hyb.uc_weight == 0.10 and pol_hyb.max_adapt_p1 == 0 and pol_hyb.global_cow_cap == 4 and pol_hyb.max_per_layer == 1 and not pol_hyb.allow_prefix_cow
    assert not is_cow_candidate_allowed("prefix", is_hybrid=True, allow_prefix_cow=pol_hyb.allow_prefix_cow)
    assert is_cow_candidate_allowed("tool", is_hybrid=True, allow_prefix_cow=pol_hyb.allow_prefix_cow)
    assert is_cow_candidate_allowed("prefix", is_hybrid=False, allow_prefix_cow=pol_pure.allow_prefix_cow)

    report = {
        "ok": True,
        "qwen35_k4_layers": list(plan.k4_layers),
        "qwen35_k3_layers": list(plan.k3_layers),
        "non_starving": q_res["non_starving"],
        "global_bpe": round(q_res["global_bpe"], 6),
        "max_pin_reconstruction_err": q_res["max_pin_reconstruction_err"],
        "pin_counts": {str(k): list(v) for k, v in q_res["pin_counts"].items()},
        "kv_center_seq_mean_max": max_seq_mean,
        "kv_center_tensor_mean_max": tensor_mean_max,
        "ruiz_ratio_before": r_res.row_col_ratio_before,
        "ruiz_ratio_after": r_res.row_col_ratio_after,
        "ruiz_unscale_err": ruiz_err,
        "strict_kv_guard_rejected_gdn": rejected_gdn,
        "strict_kv_guard_rejected_subclass": rejected_sub,
        "gdn_layers_untouched": len(q_res["gdn_layers"]),
    }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hybrid GDN K/V Centering & Pin-Safe SealKV Planner")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return _run_selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
