#!/usr/bin/env python
"""Generate Evidence-to-Macro SSOT (`v6_numbers.tex`, `v6_tables.tex`, 4 vector figures,
and `v6_manifest.json`) for the upgraded single-thesis German Jugend forscht 2027 V6
("Super-Causal-Guard") manuscript under `paper/jufo2026_v6_causal_guard/`.

Strictly CPU-only, zero `torch`, zero `scipy`: exact two-sided McNemar & Fisher exact
p-values and 95% Wilson score intervals are computed directly from pinned JSON/JSONL ledgers
using pure-Python `math.comb` / `math.lgamma`.

Reads ONLY the S8 track from V87/V88-L4 summaries (never touches O1/O2 tracks).

Usage:
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_causal_guard.py --write
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_causal_guard.py --check
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_causal_guard.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "data" / "results"
DOCS = REPO / "docs"
OUTDIR = REPO / "paper" / "jufo2026_v6_causal_guard"
FIGDIR = OUTDIR / "figures"
MANIFEST_PATH = OUTDIR / "v6_manifest.json"
DPI = 300

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#1F2937"
C_GRAY = "#6B7280"
C_RED = "#B91C1C"
C_BG_LIGHT = "#F8FAFC"

FORBIDDEN_SINGLE_THESIS_TERMS: Tuple[str, ...] = (
    "StateTier",
    "REACH",
    "Two-Thin-QR",
    "TwoThinQR",
    "Cauchy",
    "SM120",
    "sinkstate",
    "live_factored",
    "Omega-1",
    "Omega-2",
    "OmegaV29",
    "statetrack_s4",
    "475/530",
    "89,6",
    "Omega-Unity",
    "InfiLoop",
    "TALA",
    "FLM",
    "MuonQ",
    "NVFP4",
    "PENDING",
    "TODO",
    "FIXME",
)


# ---------------------------------------------------------------------------
# Pure-Python formatting & exact statistical helpers (zero scipy / zero torch)
# ---------------------------------------------------------------------------

def de_dec(val: float, digits: int = 1) -> str:
    return f"{float(val):.{digits}f}".replace(".", ",")


def de_dec_grouped(val: float, digits: int = 1) -> str:
    """Format float with German thin-space thousands grouping and decimal comma."""
    s = f"{float(val):,.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", "\\,")


def _de_fig(val: float, digits: int = 1) -> str:
    return f"{float(val):.{digits}f}".replace(".", ",")


def de_pct(rate: float, digits: int = 1, unit: bool = True) -> str:
    s = de_dec(100.0 * float(rate), digits)
    return f"{s}\\,\\%" if unit else s


def de_signed_pct(rate: float, digits: int = 1, unit: bool = True) -> str:
    v = float(rate)
    sign = "$-$" if v < 0 else ""
    return f"{sign}{de_pct(abs(v), digits, unit=unit)}"


def de_pp(pp_val: float, digits: int = 1, signed: bool = True, unit: bool = False) -> str:
    v = float(pp_val)
    s = f"{abs(v):.{digits}f}".replace(".", ",")
    if signed:
        if abs(v) < 0.5 * (10.0 ** (-digits)):
            sign = ""
        else:
            sign = "+" if v > 0 else "$-$"
    else:
        sign = "$-$" if v < 0 else ""
    return f"{sign}{s}\\,pp" if unit else f"{sign}{s}"


def de_int(val: Any) -> str:
    return f"{int(round(float(val))):,}".replace(",", "\\,")


def de_int_str(num_str: str) -> str:
    """Format an arbitrarily large exact decimal integer string with German thin spaces."""
    s = str(num_str).strip()
    if not s.isdigit():
        raise ValueError(f"Expected unsigned integer string, got {num_str!r}")
    parts: List[str] = []
    while len(s) > 3:
        parts.append(s[-3:])
        s = s[:-3]
    parts.append(s)
    return "\\,".join(reversed(parts))


def de_ci_pct(bounds_0_1: Tuple[float, float], digits: int = 1) -> str:
    return f"[{de_dec(bounds_0_1[0] * 100.0, digits)}; {de_dec(bounds_0_1[1] * 100.0, digits)}]"


def de_sci(p: float, digits: int = 2) -> str:
    v = float(p)
    if v <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(v)))
    mant = v / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        exp += 1
        mant = v / (10.0 ** exp)
    return f"{mant:.{digits}f}".replace(".", "{,}") + f"\\cdot 10^{{{exp}}}"


def de_p_tex(p: float) -> str:
    v = float(p)
    if v >= 0.001:
        if abs(v - 1.0) < 1e-12:
            return "1{,}0"
        if abs(v - round(v, 2)) < 1e-9:
            return de_dec(v, 2).replace(",", "{,}")
        return de_dec(v, 4).replace(",", "{,}")
    return de_sci(v, 2)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact two-sided 95% Wilson score interval returned in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_binomial_two_sided_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value using math.comb / math.lgamma (zero scipy)."""
    n = int(n01) + int(n10)
    if n <= 0:
        return 1.0
    k = min(int(n01), int(n10))
    if n <= 1000:
        num = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, 2.0 * float(num) * (0.5 ** n))
    log_half_n = float(n) * math.log(0.5)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        lp = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        total += math.exp(lp)
    return min(1.0, 2.0 * total)


def exact_mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    if len(a) != len(b):
        raise ValueError("Paired sequences must have identical length")
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n00 = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    return {
        "n_paired": len(a),
        "both_pass": n11,
        "both_fail": n00,
        "gained_0_to_1": n01,
        "lost_1_to_0": n10,
        "p": exact_binomial_two_sided_p(n01, n10),
    }


def _hypergeom_prob(a: int, r1: int, c1: int, n: int) -> float:
    if n <= 1000:
        return float(math.comb(r1, a) * math.comb(n - r1, c1 - a)) / float(math.comb(n, c1))
    lp = (
        math.lgamma(r1 + 1) - math.lgamma(a + 1) - math.lgamma(r1 - a + 1)
        + math.lgamma(n - r1 + 1) - math.lgamma(c1 - a + 1) - math.lgamma(n - r1 - c1 + a + 1)
        - (math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1))
    )
    return math.exp(lp)


def exact_fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test over 2x2 table [[a, b], [c, d]] using math.comb."""
    r1 = int(a) + int(b)
    r2 = int(c) + int(d)
    c1 = int(a) + int(c)
    n = r1 + r2
    if n <= 0:
        return 1.0
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = _hypergeom_prob(int(a), r1, c1, n)
    p_tot = 0.0
    eps = 1e-12
    for x in range(lo, hi + 1):
        px = _hypergeom_prob(x, r1, c1, n)
        if px <= p_obs * (1.0 + eps) + 1e-18:
            p_tot += px
    return min(1.0, p_tot)


def _grouped_sign_test(
    rows: Sequence[Dict[str, Any]],
    key_fn: Any,
    arm_a: str = "pin_source_span",
    arm_b: str = "evict_source_span",
) -> Dict[str, Any]:
    """Exact paired two-sided sign test over distinct item/chain mean silent rates."""
    grouped: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[str(key_fn(r))][str(r["control_arm"])].append(int(bool(r["silent_l2_not_l3"])))
    pos = neg = ties = 0
    for gid in sorted(grouped):
        arms = grouped[gid]
        va = arms.get(arm_a, [])
        vb = arms.get(arm_b, [])
        if not va or not vb:
            continue
        ma = sum(va) / float(len(va))
        mb = sum(vb) / float(len(vb))
        if mb > ma + 1e-12:
            pos += 1
        elif ma > mb + 1e-12:
            neg += 1
        else:
            ties += 1
    return {
        "n_groups": len(grouped),
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "n_discordant": pos + neg,
        "p": exact_binomial_two_sided_p(pos, neg),
    }


def _hermes_item_cond_fisher(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Item-level two-sided Fisher exact test on P(L3_gold | L2_schema) across safe vs evict."""
    by_item: Dict[str, Dict[str, List[Tuple[bool, bool]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_item[str(r["item_id"])][str(r["control_arm"])].append((bool(r["L2_schema"]), bool(r["L3_gold"])))
    safe_ok = safe_bad = ev_ok = ev_bad = 0
    for iid in sorted(by_item):
        arms = by_item[iid]
        safe_l2 = [
            x for a in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")
            for x in arms[a] if x[0]
        ]
        if safe_l2:
            if all(x[1] for x in safe_l2):
                safe_ok += 1
            else:
                safe_bad += 1
        ev_l2 = [x for x in arms["evict_source_span"] if x[0]]
        if ev_l2:
            if any(x[1] for x in ev_l2):
                ev_ok += 1
            else:
                ev_bad += 1
    return {
        "safe_ok": safe_ok,
        "safe_total": safe_ok + safe_bad,
        "evict_ok": ev_ok,
        "evict_total": ev_ok + ev_bad,
        "p": exact_fisher_two_sided(safe_ok, safe_bad, ev_ok, ev_bad),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest().upper()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing required artifact: {path}")
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite constant {c} in {path}")),
    )


def load_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        raise SystemExit(f"missing required ledger: {path}")
    rows: List[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(
                json.loads(
                    line,
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite constant {c} in {path}")),
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Direct inspection & aggregation of all authoritative input sources
# ---------------------------------------------------------------------------

def _summarize_causal_experiment(
    summary_path: Path,
    ledger_path: Path,
    *,
    expect_n: int,
    expect_modes: Sequence[str],
    expect_online_guard: bool,
) -> Dict[str, Any]:
    summary = load_json(summary_path)
    rows = load_jsonl(ledger_path)
    if len(rows) != expect_n:
        raise AssertionError(f"{ledger_path}: expected {expect_n} rows, got {len(rows)}")
    if int(summary.get("n_rows", -1)) != expect_n:
        raise AssertionError(f"{summary_path}: expected n_rows={expect_n}, got {summary.get('n_rows')}")
    if int(summary.get("max_abs_matched_byte_delta", -1)) != 0:
        raise AssertionError(f"{summary_path}: expected max_abs_matched_byte_delta=0")
    if int(summary.get("l5_le_y_struct_violations", -1)) != 0:
        raise AssertionError(f"{summary_path}: expected l5_le_y_struct_violations=0")
    if int(summary.get("eval_overlap", -1)) != 0:
        raise AssertionError(f"{summary_path}: expected eval_overlap=0")
    if not bool(summary.get("benign_verdict_conservation", {}).get("conservation_ok")):
        raise AssertionError(f"{summary_path}: conservation_ok must be True")

    actual_ledger_sha = sha256_file(ledger_path)
    if summary.get("ledger_sha256") != actual_ledger_sha:
        raise AssertionError(
            f"{summary_path}: ledger SHA mismatch ({summary.get('ledger_sha256')} != {actual_ledger_sha})"
        )

    max_delta = max(abs(int(r.get("matched_byte_delta", 0))) for r in rows)
    if max_delta != 0:
        raise AssertionError(f"{ledger_path}: non-zero matched_byte_delta={max_delta}")

    by_mode: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_mode[str(r["causal_span_intervention"])].append(r)
    if set(by_mode.keys()) != set(expect_modes):
        raise AssertionError(f"{ledger_path}: unexpected modes {sorted(by_mode.keys())}")

    def _agg(sub: List[dict]) -> Dict[str, Any]:
        n = len(sub)
        l1 = sum(1 for r in sub if bool(r["L1_env"]))
        l2 = sum(1 for r in sub if bool(r["L2_schema"]))
        l3 = sum(1 for r in sub if bool(r["L3_gold"]))
        sil = sum(1 for r in sub if bool(r["silent_l2_not_l3"]))
        phys_mean = sum(float(r["physical_kv_bytes"]) for r in sub) / float(n)
        out: Dict[str, Any] = {
            "n": n,
            "L1_k": l1,
            "L2_k": l2,
            "L3_k": l3,
            "silent_k": sil,
            "L1_rate": l1 / float(n),
            "L2_rate": l2 / float(n),
            "L3_rate": l3 / float(n),
            "silent_rate": sil / float(n),
            "L2_ci": wilson_ci(l2, n),
            "L3_ci": wilson_ci(l3, n),
            "silent_ci": wilson_ci(sil, n),
            "cond_l3_given_l2": (l3 / float(l2)) if l2 > 0 else 0.0,
            "physical_kv_bytes_mean": phys_mean,
            "physical_kv_mb_mean": phys_mean / 1_000_000.0,
        }
        if expect_online_guard:
            abst = sum(1 for r in sub if bool(r.get("provenance_guard_abstained")))
            fp = sum(1 for r in sub if bool(r.get("provenance_guard_false_positive")))
            allow = sum(1 for r in sub if r.get("provenance_guard_verdict") == "allow_verified")
            denied = sum(1 for r in sub if r.get("provenance_guard_verdict") == "denied_invalid")
            out.update({
                "guard_abstain_k": abst,
                "guard_fp_k": fp,
                "guard_allow_k": allow,
                "guard_denied_k": denied,
            })
        return out

    mode_stats = {m: _agg(by_mode[m]) for m in expect_modes}
    key_fn = lambda r: (
        str(r["item_id"]),
        str(r["policy"]),
        str(r["cache_mode"]),
        str(r["placement"]),
        str(r["decode_mask_mode"]),
    )
    pin_map = {key_fn(r): r for r in by_mode["pin_source_span"]}
    ev_map = {key_fn(r): r for r in by_mode["evict_source_span"]}
    common = sorted(set(pin_map) & set(ev_map))
    if len(common) != len(by_mode["pin_source_span"]):
        raise AssertionError(
            f"{ledger_path}: incomplete pairing {len(common)} vs {len(by_mode['pin_source_span'])}"
        )

    paired = {
        metric: exact_mcnemar(
            [bool(pin_map[k][metric]) for k in common],
            [bool(ev_map[k][metric]) for k in common],
        )
        for metric in ("L2_schema", "L3_gold", "silent_l2_not_l3")
    }

    safe_diffs = {}
    for other in ("evict_irrelevant_span", "collateral_only_swap"):
        if other in by_mode:
            omap = {key_fn(r): r for r in by_mode[other]}
            diffs = sum(
                1 for k in common
                if any(
                    bool(pin_map[k][m]) != bool(omap[k][m])
                    for m in ("L1_env", "L2_schema", "L3_gold", "silent_l2_not_l3")
                )
            )
            safe_diffs[other] = diffs

    buckets: Dict[str, Dict[str, Any]] = {}
    if "react_bucket" in rows[0]:
        for bkt in ("4k", "8k"):
            buckets[bkt] = {
                m: _agg([r for r in by_mode[m] if str(r.get("react_bucket")) == bkt])
                for m in expect_modes
            }

    online_guard: Dict[str, Any] = {}
    if expect_online_guard:
        n_l3_total = sum(1 for r in rows if bool(r["L3_gold"]))
        n_sil_total = sum(1 for r in rows if bool(r["silent_l2_not_l3"]))
        n_sil_caught = sum(
            1 for r in rows if bool(r["silent_l2_not_l3"]) and bool(r.get("provenance_guard_abstained"))
        )
        n_abst = sum(1 for r in rows if bool(r.get("provenance_guard_abstained")))
        n_fp = sum(1 for r in rows if bool(r.get("provenance_guard_false_positive")))
        n_l2_total = sum(1 for r in rows if bool(r["L2_schema"]))
        n_safe_rows = sum(len(by_mode[m]) for m in expect_modes if m != "evict_source_span")
        n_safe_l2 = sum(
            1 for m in expect_modes if m != "evict_source_span" for r in by_mode[m] if bool(r["L2_schema"])
        )
        pgs = summary.get("provenance_guard_online_summary") or {}
        if int(pgs.get("silent_l2_not_l3_caught_count", -1)) != n_sil_caught:
            raise AssertionError(f"{summary_path}: guard caught mismatch")
        if int(pgs.get("n_false_positive", -1)) != n_fp or n_fp != 0:
            raise AssertionError(f"{summary_path}: unexpected FP count {n_fp}")
        if int(pgs.get("n_l3_gold", -1)) != n_l3_total:
            raise AssertionError(f"{summary_path}: n_l3_gold mismatch")
        online_guard = {
            "n_rows": expect_n,
            "n_l3_gold": n_l3_total,
            "n_l2_total": n_l2_total,
            "n_safe_rows": n_safe_rows,
            "n_safe_l2": n_safe_l2,
            "n_silent": n_sil_total,
            "n_caught": n_sil_caught,
            "n_abstained": n_abst,
            "n_fp": n_fp,
            "recall_rate": n_sil_caught / float(n_sil_total) if n_sil_total else 0.0,
            "recall_ci": wilson_ci(n_sil_caught, n_sil_total),
            "fp_rate_l3": n_fp / float(n_l3_total) if n_l3_total else 0.0,
            "fp_ci_l3": wilson_ci(n_fp, n_l3_total),
            "fp_ci_safe_l2": wilson_ci(n_fp, n_safe_l2),
            "fp_ci_safe": wilson_ci(n_fp, n_safe_l2),
            "abstain_rate": n_abst / float(expect_n),
            "abstain_ci": wilson_ci(n_abst, expect_n),
        }

    overall_kv = float(summary["by_corpus"]["p8_chains_react_4k8k"]["overall"]["physical_kv_bytes_mean"])
    return {
        "summary": summary,
        "summary_sha256": sha256_file(summary_path),
        "ledger_sha256": actual_ledger_sha,
        "n_rows": expect_n,
        "hardware": str(summary["hardware"]),
        "model": str(summary["model"]),
        "quant": str(summary["quant"]),
        "peak_vram_mb": float(summary["peak_vram_mb"]),
        "physical_kv_bytes_mean": overall_kv,
        "physical_kv_mb_mean": overall_kv / 1_000_000.0,
        "fixed_recurrent_state_bytes": int(summary["fixed_recurrent_state_bytes"]),
        "modes": mode_stats,
        "buckets": buckets,
        "paired_pin_vs_evict": paired,
        "safe_diffs_vs_pin": safe_diffs,
        "online_guard": online_guard,
    }


def _extract_nonabelian_s8_only(path: Path, *, expect_analysis_hw: str) -> Dict[str, Any]:
    """Read ONLY storage_footprint, sl2_exact_integer_audit, batched_spin4_microbenchmark,
    and track_s8_g3_g6_custody. Never accesses out-of-scope tracks."""
    raw = load_json(path)
    assert raw["status"] == "measured" and raw["dry_run"] is False
    assert raw["strict_hardware_separation"] is True
    assert raw["zero_learned_weights"] is True and raw["zero_oracle"] is True
    assert raw["zero_gold_leakage_verified"] is True
    assert int(raw["eval_overlap"]) == 0
    assert str(raw["analysis_hardware"]) == expect_analysis_hw, (
        f"{path}: expected analysis_hardware={expect_analysis_hw!r}, got {raw.get('analysis_hardware')!r}"
    )

    sf = raw["storage_footprint"]
    sl2 = raw["sl2_exact_integer_audit"]
    bm = raw["batched_spin4_microbenchmark"]
    s8 = raw["track_s8_g3_g6_custody"]

    assert int(sf["sl2_bytes_per_page"]) == 32
    assert int(sf["spin4_bytes_per_page_fp32"]) == 32
    assert int(sf["block_size_c"]) == 16
    assert bool(sl2["det_eq_1_all_steps"]) is True
    assert int(sl2["det_violations"]) == 0
    assert int(sl2["max_rollback_integer_residual"]) == 0
    assert float(sl2["max_rollback_float_drift"]) == 0.0
    assert int(sl2["pack_32b_roundtrip_residual"]) == 0
    assert bool(sl2["session_key_separation_verified"]) is True
    assert int(sl2["n_steps"]) == 4096

    b32 = bm["by_batch"]["B32"]
    own_eager_b32_us = float(b32["eager_step_cmp_per_seq_us"])
    own_step_b32_us = float(b32["step_cmp_per_seq_us"])
    own_speedup_eager_b32 = own_eager_b32_us / own_step_b32_us
    assert bool(b32["cudagraph_captured"]) is True
    assert int(b32["rollback_prefix_rescans"]) == 0
    assert bool(bm["python_bridge_parity_audit"]["fp64_machine_epsilon_parity_ok"]) is True
    assert bool(bm["python_bridge_parity_audit"]["fp32_sub_1e5_parity_ok"]) is True

    # Verify exact S8 breakdown: 192 + 360 + 24 = 576 perturbations; 480 + 576 = 1056; 117 + 576 = 693
    arg_swaps = int(s8["n_injected_arg_swaps"])
    turn_inv = int(s8["n_injected_turn_inversions"])
    intra_page = int(s8["n_injected_intra_page_tampers"])
    perm_total = int(s8["n_order_permutations_total"])
    assert arg_swaps + turn_inv + intra_page == perm_total == 576
    assert int(s8["n_unmodified_rows"]) == 480
    assert int(s8["n_total_track_s8_rows"]) == 1056
    assert int(s8["n_evict_source_span"]) == 120
    assert int(s8["n_evict_silent_l2_not_l3"]) == 117
    assert int(s8["n_evict_broken_json"]) == 3
    assert int(s8["evict_silent_caught"]) == 117
    assert int(s8["permutations_caught"]) == 576
    assert int(s8["combined_evict_plus_perm_caught"]) == int(s8["combined_evict_plus_perm_total"]) == 693
    assert int(s8["by_detector_permutations"]["abelian_gf2_caught"]) == 0
    assert int(s8["by_detector_permutations"]["keyed_sl2_caught"]) == 576
    assert int(s8["by_detector_permutations"]["spin4_caught"]) == 576
    assert int(s8["benign_all_false_rejections"]) == 0 and int(s8["n_benign_all_resident"]) == 360
    assert int(s8["reversed_json_key_false_rejections"]) == 0 and int(s8["reversed_json_key_checked"]) == 360
    assert int(s8["gold_leakage_audit"]["verdict_diffs_under_gold_flip"]) == 0
    assert int(s8["trace_rollback_audit"]["max_sl2_integer_residual"]) == 0
    assert bool(s8["conservation_3way_and_l5_le_y_struct_ok"]) is True
    assert int(s8["eval_overlap_audit"]["eval_overlap"]) == 0

    return {
        "source_hardware": str(raw["source_hardware"]),
        "analysis_hardware": str(raw["analysis_hardware"]),
        "peak_vram_mb": float(raw["peak_vram_mb"]),
        "bench_peak_vram_mb": float(bm["peak_vram_mb"]),
        "ledger_sha256": str(raw["ledger_sha256"]),
        "summary_sha256": sha256_file(path),
        "wall_s": float(raw["wall_s"]),
        "storage_footprint": {
            "block_size_c": int(sf["block_size_c"]),
            "sl2_modulus_p": str(sf["sl2_modulus_p"]),
            "sl2_bytes_per_page": int(sf["sl2_bytes_per_page"]),
            "spin4_bytes_per_page_fp32": int(sf["spin4_bytes_per_page_fp32"]),
            "abelian_gf2_bytes_per_page": int(sf["abelian_gf2_bytes_per_page"]),
        },
        "sl2_audit": {
            "n_steps": int(sl2["n_steps"]),
            "modulus_bits": int(sl2["modulus_bits"]),
            "max_rollback_integer_residual": int(sl2["max_rollback_integer_residual"]),
            "distinct_generators": int(sl2["session_key_distinct_generators"]),
            "non_commuting_pairs": int(sl2["non_commuting_adjacent_pairs"]),
        },
        "bench_b1_us": float(bm["by_batch"]["B1"]["step_cmp_per_seq_us"]),
        "bench_b8_us": float(bm["by_batch"]["B8"]["step_cmp_per_seq_us"]),
        "bench_b32": {
            "step_cmp_per_seq_us": float(b32["step_cmp_per_seq_us"]),
            "step_cmp_batch_us": float(b32["step_cmp_us"]),
            "page16_step_per_seq_us": float(b32["cudagraph_page16_step_per_seq_us"]),
            "own_eager_cuda_b32_us": own_eager_b32_us,
            "own_speedup_vs_eager_cuda": own_speedup_eager_b32,
            "speedup_vs_eager_cuda": float(bm["speedup_vs_v86_eager_cuda_b32"]),
            "eager_cuda_ref_us": float(bm["v86_reference_baselines_us_per_seq"]["v86_so4_eager_cuda_b32_fp32_us_per_seq"]),
            "speedup_vs_cpu": float(bm["speedup_vs_v86_cpu_b32"]),
            "cpu_ref_us": float(bm["v86_reference_baselines_us_per_seq"]["v86_so4_cpu_b32_fp32_us_per_seq"]),
            "hom_err_fp32": float(bm["python_bridge_parity_audit"]["by_dtype"]["fp32"]["double_cover_so4_homomorphism_max_abs_err"]),
            "hom_err_fp64": float(bm["python_bridge_parity_audit"]["by_dtype"]["fp64"]["double_cover_so4_homomorphism_max_abs_err"]),
        },
        "s8": {
            "source_hardware": str(s8["source_hardware"]),
            "n_unmodified_rows": int(s8["n_unmodified_rows"]),
            "n_benign_all_resident": int(s8["n_benign_all_resident"]),
            "n_evict_source_span": int(s8["n_evict_source_span"]),
            "n_evict_silent": int(s8["n_evict_silent_l2_not_l3"]),
            "n_evict_broken_json": int(s8["n_evict_broken_json"]),
            "n_arg_swaps": arg_swaps,
            "n_turn_inversions": turn_inv,
            "n_intra_page_tampers": intra_page,
            "n_perm_total": perm_total,
            "n_total_rows": int(s8["n_total_track_s8_rows"]),
            "evict_silent_caught": int(s8["evict_silent_caught"]),
            "perm_caught_sl2": int(s8["by_detector_permutations"]["keyed_sl2_caught"]),
            "perm_caught_spin4": int(s8["by_detector_permutations"]["spin4_caught"]),
            "perm_caught_gf2": int(s8["by_detector_permutations"]["abelian_gf2_caught"]),
            "combined_caught": int(s8["combined_evict_plus_perm_caught"]),
            "combined_total": int(s8["combined_evict_plus_perm_total"]),
            "benign_frr": float(s8["benign_all_frr"]),
            "rev_key_checked": int(s8["reversed_json_key_checked"]),
            "rev_key_frr": float(s8["reversed_json_key_frr"]),
            "max_sl2_int_residual": int(s8["trace_rollback_audit"]["max_sl2_integer_residual"]),
            "max_spin4_dist_err": float(s8["trace_rollback_audit"]["max_spin4_distance_err"]),
            "gold_flip_diffs": int(s8["gold_leakage_audit"]["verdict_diffs_under_gold_flip"]),
        },
    }


def collect_bundle() -> Dict[str, Any]:
    # 1-4: V81, V82, V83 Qwen3.5-4B, V83 Hermes-3-3B (Tesla T4 NF4)
    v81 = _summarize_causal_experiment(
        RESULTS / "colab_v81_t4_20261214" / "v81_s8_causal_merged" / "summary.json",
        RESULTS / "colab_v81_t4_20261214" / "v81_s8_causal_merged" / "ledger.jsonl",
        expect_n=360,
        expect_modes=("pin_source_span", "evict_irrelevant_span", "evict_source_span"),
        expect_online_guard=False,
    )
    v82 = _summarize_causal_experiment(
        RESULTS / "colab_v82_t4_20261214" / "v82_s8_online_merged" / "summary.json",
        RESULTS / "colab_v82_t4_20261214" / "v82_s8_online_merged" / "ledger.jsonl",
        expect_n=320,
        expect_modes=("pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span"),
        expect_online_guard=True,
    )
    v83_qwen = _summarize_causal_experiment(
        RESULTS / "colab_v83_t4_20261214" / "qwen35_4b_merged" / "summary.json",
        RESULTS / "colab_v83_t4_20261214" / "qwen35_4b_merged" / "ledger.jsonl",
        expect_n=416,
        expect_modes=("pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span"),
        expect_online_guard=True,
    )
    v83_hermes = _summarize_causal_experiment(
        RESULTS / "colab_v83_t4_20261214" / "hermes3b_merged" / "summary.json",
        RESULTS / "colab_v83_t4_20261214" / "hermes3b_merged" / "ledger.jsonl",
        expect_n=416,
        expect_modes=("pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span"),
        expect_online_guard=True,
    )

    qwen_rows = load_jsonl(RESULTS / "colab_v83_t4_20261214" / "qwen35_4b_merged" / "ledger.jsonl")
    qwen_surv_l3 = [
        r for r in qwen_rows
        if r["causal_span_intervention"] == "evict_source_span" and bool(r["L3_gold"])
    ]
    assert len(qwen_surv_l3) == 7
    assert all(r["provenance_guard_verdict"] == "allow_verified" for r in qwen_surv_l3)
    qwen_4k_kv_mb = (
        sum(float(r["physical_kv_bytes"]) for r in qwen_rows if str(r.get("react_bucket")) == "4k")
        / 208.0 / 1_000_000.0
    )
    qwen_8k_kv_mb = (
        sum(float(r["physical_kv_bytes"]) for r in qwen_rows if str(r.get("react_bucket")) == "8k")
        / 208.0 / 1_000_000.0
    )

    v81_rows = load_jsonl(RESULTS / "colab_v81_t4_20261214" / "v81_s8_causal_merged" / "ledger.jsonl")
    v82_rows = load_jsonl(RESULTS / "colab_v82_t4_20261214" / "v82_s8_online_merged" / "ledger.jsonl")
    hermes_rows = load_jsonl(RESULTS / "colab_v83_t4_20261214" / "hermes3b_merged" / "ledger.jsonl")
    v81_nonstream_safe = [
        r for r in v81_rows if r["policy"] != "streamingllm" and r["causal_span_intervention"] != "evict_source_span"
    ]
    v82_nonstream_safe = [
        r for r in v82_rows if r["policy"] != "streamingllm" and r["causal_span_intervention"] != "evict_source_span"
    ]
    v81_nonstream_safe_l2 = sum(1 for r in v81_nonstream_safe if bool(r["L2_schema"])) / float(len(v81_nonstream_safe))
    v82_nonstream_safe_l2 = sum(1 for r in v82_nonstream_safe if bool(r["L2_schema"])) / float(len(v82_nonstream_safe))
    h_safe_rows = [r for r in hermes_rows if r["causal_span_intervention"] != "evict_source_span"]
    h_safe_invalid_rate = sum(1 for r in h_safe_rows if not bool(r["L1_env"])) / float(len(h_safe_rows))
    h_safe_broken_rate = sum(1 for r in h_safe_rows if str(r.get("failure_mode")) == "broken_json") / float(len(h_safe_rows))
    h_safe_max_tok_rate = sum(1 for r in h_safe_rows if str(r.get("failure_mode")) == "hit_max_tokens") / float(len(h_safe_rows))
    h_safe_l2_avg = sum(1 for r in h_safe_rows if bool(r["L2_schema"])) / float(len(h_safe_rows))

    h_safe_l2 = sum(v83_hermes["modes"][m]["L2_k"] for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap"))
    h_safe_l3 = sum(v83_hermes["modes"][m]["L3_k"] for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap"))
    h_ev_l2 = v83_hermes["modes"]["evict_source_span"]["L2_k"]
    h_ev_l3 = v83_hermes["modes"]["evict_source_span"]["L3_k"]
    assert (h_safe_l2, h_safe_l3, h_ev_l2, h_ev_l3) == (22, 22, 12, 0)
    hermes_cond_fisher_p = exact_fisher_two_sided(h_safe_l3, h_safe_l2 - h_safe_l3, h_ev_l3, h_ev_l2 - h_ev_l3)
    kv_ratio_hermes_over_qwen = v83_hermes["physical_kv_bytes_mean"] / v83_qwen["physical_kv_bytes_mean"]

    v81_item_sign = _grouped_sign_test(v81_rows, lambda r: r["item_id"])
    v82_item_sign = _grouped_sign_test(v82_rows, lambda r: r["item_id"])
    v83_qwen_item_sign = _grouped_sign_test(qwen_rows, lambda r: r["item_id"])
    v83_qwen_chain_sign = _grouped_sign_test(qwen_rows, lambda r: str(r["item_id"]).split("#", 1)[0])
    v83_hermes_item_sign = _grouped_sign_test(hermes_rows, lambda r: r["item_id"])
    v83_hermes_item_fisher = _hermes_item_cond_fisher(hermes_rows)
    assert (v81_item_sign["pos"], v81_item_sign["neg"], v81_item_sign["n_groups"]) == (15, 0, 15)
    assert (v82_item_sign["pos"], v82_item_sign["neg"], v82_item_sign["n_groups"]) == (10, 0, 10)
    assert (v83_qwen_item_sign["pos"], v83_qwen_item_sign["neg"], v83_qwen_item_sign["n_groups"]) == (50, 0, 52)
    assert (v83_qwen_chain_sign["pos"], v83_qwen_chain_sign["neg"], v83_qwen_chain_sign["n_groups"]) == (15, 0, 15)
    assert (v83_hermes_item_sign["pos"], v83_hermes_item_sign["neg"], v83_hermes_item_sign["n_groups"]) == (7, 0, 52)
    assert (
        v83_hermes_item_fisher["safe_ok"],
        v83_hermes_item_fisher["safe_total"],
        v83_hermes_item_fisher["evict_ok"],
        v83_hermes_item_fisher["evict_total"],
    ) == (6, 6, 0, 7)

    def _guard_group_ci(rows: Sequence[Dict[str, Any]], key_fn: Any) -> Dict[str, Any]:
        by_g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_g[str(key_fn(r))].append(r)
        safe_g = [g for g, rs in by_g.items() if any(r["causal_span_intervention"] != "evict_source_span" and bool(r["L3_gold"]) for r in rs)]
        fp_g = [g for g in safe_g if any(r["causal_span_intervention"] != "evict_source_span" and bool(r["L3_gold"]) and bool(r.get("provenance_guard_false_positive")) for r in by_g[g])]
        sil_g = [g for g, rs in by_g.items() if any(r["causal_span_intervention"] == "evict_source_span" and bool(r["silent_l2_not_l3"]) for r in rs)]
        caught_g = [g for g in sil_g if all(bool(r.get("provenance_guard_abstained")) for r in by_g[g] if r["causal_span_intervention"] == "evict_source_span" and bool(r["silent_l2_not_l3"]))]
        return {
            "fp_k": len(fp_g),
            "fp_n": len(safe_g),
            "fp_ci": wilson_ci(len(fp_g), len(safe_g)),
            "rec_k": len(caught_g),
            "rec_n": len(sil_g),
            "rec_ci": wilson_ci(len(caught_g), len(sil_g)),
        }

    v82_guard_item = _guard_group_ci(v82_rows, lambda r: r["item_id"])
    v83_qwen_guard_item = _guard_group_ci(qwen_rows, lambda r: r["item_id"])
    v83_qwen_guard_chain = _guard_group_ci(qwen_rows, lambda r: str(r["item_id"]).split("#", 1)[0])
    v83_hermes_guard_item = _guard_group_ci(hermes_rows, lambda r: r["item_id"])
    assert (v82_guard_item["fp_k"], v82_guard_item["fp_n"], v82_guard_item["rec_k"], v82_guard_item["rec_n"]) == (0, 10, 10, 10)
    assert (v83_qwen_guard_item["fp_k"], v83_qwen_guard_item["fp_n"], v83_qwen_guard_item["rec_k"], v83_qwen_guard_item["rec_n"]) == (0, 52, 50, 50)
    assert (v83_qwen_guard_chain["fp_k"], v83_qwen_guard_chain["fp_n"], v83_qwen_guard_chain["rec_k"], v83_qwen_guard_chain["rec_n"]) == (0, 15, 15, 15)
    assert (v83_hermes_guard_item["fp_k"], v83_hermes_guard_item["fp_n"], v83_hermes_guard_item["rec_k"], v83_hermes_guard_item["rec_n"]) == (0, 6, 7, 7)

    # Hermes safe L1=1, L2=0 exact count (3/312)
    h_safe_l1_not_l2_k = sum(1 for r in h_safe_rows if bool(r["L1_env"]) and not bool(r["L2_schema"]))
    assert h_safe_l1_not_l2_k == 3 and len(h_safe_rows) == 312

    # 5: V80 CPU blind replay of NVIDIA L4 S8 ledger (ALL 8 slices: mask_on + mask_off = 9,576)
    v80_path = RESULTS / "apex_omega_20261213_v80_cpu" / "provenance_guard_s8_replay" / "summary.json"
    v80 = load_json(v80_path)
    assert v80["strict_hardware_separation"] is True and int(v80["eval_overlap"]) == 0
    assert v80["headline_gates"]["all_conservation_and_l5_le_y_struct_ok"] is True
    v80_std_sl = v80["suites"]["std_merged"]["slices"]
    v80_fil_sl = v80["suites"]["filler_merged"]["slices"]
    v80_mask_on_n = (
        int(v80_std_sl["residency_0_mask_on"]["n_rows"])
        + int(v80_std_sl["residency_1_mask_on"]["n_rows"])
        + int(v80_fil_sl["residency_0_mask_on"]["n_rows"])
        + int(v80_fil_sl["residency_1_mask_on"]["n_rows"])
    )
    v80_mask_off_n = (
        int(v80_std_sl["residency_0_mask_off"]["n_rows"])
        + int(v80_std_sl["residency_1_mask_off"]["n_rows"])
        + int(v80_fil_sl["residency_0_mask_off"]["n_rows"])
        + int(v80_fil_sl["residency_1_mask_off"]["n_rows"])
    )
    assert v80_mask_on_n == 4788 and v80_mask_off_n == 4788 and (v80_mask_on_n + v80_mask_off_n) == 9576

    # Read raw std_merged / filler_merged ledgers directly to audit mask_off <think> truncation
    # confound, bare_json vs tagged_envelope split, partial residency, and L2-valid res1 FRR
    v80_raw_audit: Dict[str, Any] = {}
    raw_ledger_paths: List[Path] = []
    tot_think_off = tot_think_on = 0
    for s_key in ("std_merged", "filler_merged"):
        lp = REPO / str(v80["suites"][s_key]["ledger_rel"])
        assert sha256_file(lp) == str(v80["suites"][s_key]["ledger_sha256"]).upper(), f"{lp}: ledger SHA mismatch"
        raw_ledger_paths.append(lp)
        s_rows = load_jsonl(lp)
        s_audit: Dict[str, Any] = {}
        for mm in ("mask_on", "mask_off"):
            msub = [r for r in s_rows if str(r["decode_mask_mode"]) == mm]
            ht_all = sum(1 for r in msub if "<think>" in (r.get("output_text") or ""))
            if mm == "mask_off":
                tot_think_off += ht_all
            else:
                tot_think_on += ht_all
            s_audit[f"{mm}_think_all"] = ht_all
            s_audit[f"{mm}_n_all"] = len(msub)
            for rv in (0, 1):
                sr = [r for r in msub if int(r["arg_provenance_residency"]) == rv]
                ht = sum(1 for r in sr if "<think>" in (r.get("output_text") or ""))
                uc = sum(1 for r in sr if "<think>" in (r.get("output_text") or "") and "</think>" not in (r.get("output_text") or ""))
                hm = sum(1 for r in sr if str(r.get("failure_mode")) == "hit_max_tokens")
                l2 = sum(1 for r in sr if bool(r["L2_schema"]))
                l3 = sum(1 for r in sr if bool(r["L3_gold"]))
                sil = sum(1 for r in sr if bool(r["L2_schema"]) and not bool(r["L3_gold"]))
                sl_info: Dict[str, Any] = {
                    "n": len(sr),
                    "has_think": ht,
                    "unclosed_think": uc,
                    "hit_max_tokens": hm,
                    "l2": l2,
                    "l3": l3,
                    "silent": sil,
                    "cond_l3_given_l2": (l3 / float(l2)) if l2 else 0.0,
                }
                if s_key == "std_merged" and rv == 0:
                    env_split: Dict[str, Dict[str, int]] = {}
                    for em in ("bare_json", "tagged_envelope"):
                        es = [r for r in sr if str(r.get("envelope_mode")) == em]
                        env_split[em] = {
                            "n": len(es),
                            "l2": sum(1 for r in es if bool(r["L2_schema"])),
                            "l3": sum(1 for r in es if bool(r["L3_gold"])),
                            "sil": sum(1 for r in es if bool(r["L2_schema"]) and not bool(r["L3_gold"])),
                            "hit_max": sum(1 for r in es if str(r.get("failure_mode")) == "hit_max_tokens"),
                        }
                    sl_info["env_split"] = env_split
                    if mm == "mask_on":
                        sl_info["other_arg_fully_resident"] = sum(
                            1 for r in sr if any(bool(a.get("fully_resident_when_written")) for a in (r.get("arg_provenance") or []))
                        )
                        sl_info["all_args_zero_retained"] = sum(
                            1 for r in sr if all(int(a.get("retained_tok_count", 0)) == 0 for a in (r.get("arg_provenance") or []))
                        )
                if rv == 1:
                    l2_rows = [r for r in sr if bool(r["L2_schema"])]
                    naive_l2 = sum(
                        1 for r in l2_rows
                        if any(bool(a.get("cut_mid_16tok_block")) for a in (r.get("arg_provenance") or []))
                    )
                    assert naive_l2 == int(v80["suites"][s_key]["slices"][f"residency_1_{mm}"]["baseline"]["naive_block_trigger_count"])
                    sl_info["naive_on_l2_k"] = naive_l2
                    sl_info["naive_on_l2_n"] = len(l2_rows)
                    sl_info["naive_on_l2_rate"] = naive_l2 / float(len(l2_rows)) if l2_rows else 0.0
                s_audit[f"res{rv}_{mm}"] = sl_info
        v80_raw_audit[s_key] = s_audit
    assert tot_think_off == 4788 and tot_think_on == 0, (tot_think_off, tot_think_on)
    assert v80_raw_audit["std_merged"]["res0_mask_on"]["other_arg_fully_resident"] == 261
    assert v80_raw_audit["std_merged"]["res0_mask_on"]["all_args_zero_retained"] == 90
    assert v80_raw_audit["std_merged"]["res1_mask_off"]["naive_on_l2_k"] == 245
    assert v80_raw_audit["std_merged"]["res1_mask_off"]["naive_on_l2_n"] == 669
    assert v80_raw_audit["filler_merged"]["res1_mask_off"]["naive_on_l2_k"] == 161
    assert v80_raw_audit["filler_merged"]["res1_mask_off"]["naive_on_l2_n"] == 507
    v80_raw_audit["tot_think_off"] = tot_think_off
    v80_raw_audit["tot_think_on"] = tot_think_on
    assert int(v80["suites"]["std_merged"]["n_rows"]) == (
        int(v80_std_sl["residency_0_mask_on"]["n_rows"])
        + int(v80_std_sl["residency_1_mask_on"]["n_rows"])
        + int(v80_std_sl["residency_0_mask_off"]["n_rows"])
        + int(v80_std_sl["residency_1_mask_off"]["n_rows"])
    )
    assert int(v80["suites"]["filler_merged"]["n_rows"]) == (
        int(v80_fil_sl["residency_0_mask_on"]["n_rows"])
        + int(v80_fil_sl["residency_1_mask_on"]["n_rows"])
        + int(v80_fil_sl["residency_0_mask_off"]["n_rows"])
        + int(v80_fil_sl["residency_1_mask_off"]["n_rows"])
    )

    # 6: Lean 4 formal verification (8 Mathlib manifests = 193 unique + 1 pure-Init JufoV6.SL2Prop41 = 12 -> 205)
    lean81_path = RESULTS / "apex_omega_20261214_v81_cpu" / "lean4_v81_verification_summary.json"
    lean71_path = RESULTS / "apex_omega_20261210_v71" / "lean4_v71_verification_summary.json"
    lean_v6_path = RESULTS / "jufo_v6_lean4_sl2_prop41_20261220" / "summary.json"
    lean81 = load_json(lean81_path)
    lean71 = load_json(lean71_path)
    lean_v6 = load_json(lean_v6_path)
    assert lean81["anticheat_scan"]["ok"] is True and lean81["anticheat_scan"]["zero_sorry"] is True
    assert lean81["build_verification"]["lake_build_ok"] is True
    assert lean_v6["lean_version"] == "4.36.0" and int(lean_v6["theorem_count"]) == 12
    assert int(lean_v6["sorry_count"]) == 0 and lean_v6["axioms_ok"] is True
    assert lean_v6["pure_init_only"] is True and lean_v6["zero_external_mathlib_imports"] is True
    assert int(lean_v6["warning_count"]) == 0
    assert int(lean_v6["build_exit_code"]) == 0 and int(lean_v6["verify_exit_code"]) == 0
    assert str(lean_v6["modulus_p"]) == "2305843009213693951"
    lean_v6_files: List[Path] = []
    for rel_f, exp_sha in lean_v6["files_sha256"].items():
        fp = REPO / rel_f
        actual_sha = sha256_file(fp)
        assert actual_sha == str(exp_sha).upper(), f"{rel_f}: SHA mismatch ({actual_sha} != {exp_sha})"
        lean_v6_files.append(fp)

    lean_manifests = sorted(RESULTS.rglob("*lean4*summary*.json"))
    assert len(lean_manifests) == 8, f"Expected 8 Mathlib lean manifests, got {len(lean_manifests)}"
    old_unique_theorems: set[str] = set()
    for mp in lean_manifests:
        md = load_json(mp)
        thms = md.get("exported_theorems") or md.get("theorems") or []
        if not thms and isinstance(md.get("modules"), list):
            for mod in md["modules"]:
                if isinstance(mod, dict):
                    thms.extend(mod.get("theorems", []))
        old_unique_theorems.update(str(t) for t in thms)
    new_v6_theorems = set(str(t) for t in lean_v6["exported_theorems"])
    assert len(old_unique_theorems) == 193, len(old_unique_theorems)
    assert len(new_v6_theorems) == 12, len(new_v6_theorems)
    assert len(old_unique_theorems & new_v6_theorems) == 0
    unique_theorems = old_unique_theorems | new_v6_theorems
    assert len(unique_theorems) == 205

    fail_loud_theorems = [
        t for t in lean81["exported_theorems"]
        if t.startswith("ApexOmega.V81.FailLoudBudgetAndSmallCoreQR.nonrefusing_selector_")
        or t.endswith("budget_exhaustion_threshold_iff")
        or t.endswith("fail_loud_certified_pager_zero_silent_omissions")
    ]
    assert len(fail_loud_theorems) == 7
    pbf_theorems = [
        t for t in lean71["exported_theorems"]
        if t.startswith("ApexOmega.V71.PhysicalBlockFragmentation.")
    ]
    assert len(pbf_theorems) == 11

    # 6b: Pure-Python CPU hash-chain baseline v2 (keyed HMAC-SHA256 / BLAKE2b-256 / cumulative sidecar / FIFO)
    cpu_base_path = RESULTS / "jufo_v6_cpu_baselines_20261220" / "summary.json"
    cpu_base = load_json(cpu_base_path)
    assert cpu_base["schema"] == "jufo.v6.cpu_baselines.sl2_vs_hash_chain/2"
    assert cpu_base["selftest"]["passed"] is True
    assert int(cpu_base["n_pages"]) == 4096 and int(cpu_base["warmup"]) == 5 and int(cpu_base["repeats"]) == 25
    assert str(cpu_base["modulus_p"]) == "2305843009213693951"
    assert int(cpu_base["order_swap_detection"]["total_trials"]) == 1000
    assert int(cpu_base["order_swap_detection"]["schemes"]["sl2"]["detected_total"]) == 1000
    assert int(cpu_base["order_swap_detection"]["schemes"]["hmac_sha256"]["detected_total"]) == 1000
    assert int(cpu_base["order_swap_detection"]["schemes"]["blake2b_256_keyed"]["detected_total"]) == 1000
    assert int(cpu_base["order_swap_detection"]["schemes"]["blake2b_256_keyed_cumulative"]["detected_total"]) == 1000
    assert int(cpu_base["order_swap_detection"]["schemes"]["xor_64"]["detected_total"]) == 0
    assert int(cpu_base["order_swap_detection"]["schemes"]["xor_256"]["detected_total"]) == 0
    lean81_mod_path = REPO / "formal" / "lean4" / "ApexOmega" / "V81" / "FailLoudBudgetAndSmallCoreQR.lean"
    lean71_mod_path = REPO / "formal" / "lean4" / "ApexOmega" / "V71" / "PhysicalBlockFragmentation.lean"
    lean_v6_mod_path = REPO / "formal" / "jufo_v6_sl2_prop41" / "JufoV6SL2Prop41.lean"
    lean_v6_pub_txt = lean_v6_mod_path.read_text(encoding="utf-8")
    lean_v6_pub_count = len(re.findall(r"(?m)^theorem\s+\w+", lean_v6_pub_txt))
    assert lean_v6_pub_count == 15  # 12 main + 3 public helper lemmas (p_eq_mersenne61, p_pos, sl2_unipotent_det_one)
    sub_pdf_path = REPO / "paper" / "schriftliche_arbeit.pdf"

    # 7: Quarantine, Falsification Register, Submission PDF context
    quar_path = RESULTS / "quarantine.json"
    quar = load_json(quar_path)
    sub_path = RESULTS / "submission_pdf.json"
    sub = load_json(sub_path)
    freg_path = DOCS / "FALSIFICATION_REGISTER.md"
    freg_txt = freg_path.read_text(encoding="utf-8")
    m_freg = re.search(
        r"\*\*Summe:\*\*\s*(\d+)\s+gemessene\s+Bloecke\s*\((\d+)\s+davon\s+ungueltig\),\s*"
        r"(\d+)\s+gefallene\s+Hypothesen,\s*(\d+)\s+gehaltene,\s*(\d+)\s+deskriptive",
        freg_txt,
    )
    if not m_freg:
        raise AssertionError(f"Could not parse summary line in {freg_path}")
    freg_counts = tuple(int(m_freg.group(i)) for i in range(1, 6))

    # 8-12: New Dec 15 non-Abelian SL_2 x Spin(4), V90 CUDA-fused sidecar, 100k/1M DST, 50k Lockstep
    v87_path = RESULTS / "apex_omega_20261215_v87_gpu" / "fusion_v87_sl2_spin4_cuda" / "summary.json"
    v88_l4_path = RESULTS / "colab_v88_l4_20261215" / "fusion_v87_linux_cuda" / "summary.json"
    v90_path = RESULTS / "apex_omega_20261215_v90_gpu" / "paged_sidecar_v90_cuda" / "summary.json"
    dst100k_path = RESULTS / "apex_omega_20261215_v88_cpu" / "kv_vopr_100k_dst" / "summary.json"
    dst1m_path = RESULTS / "apex_omega_20261215_v89_cpu" / "kv_vopr_1m_swarm_dst" / "summary.json"
    lock50k_path = RESULTS / "apex_omega_20261215_v89_cpu" / "earley_dfa_lockstep_50k" / "summary.json"

    v87 = _extract_nonabelian_s8_only(v87_path, expect_analysis_hw="NVIDIA GeForce RTX 5060 Laptop GPU")
    v88_l4 = _extract_nonabelian_s8_only(v88_l4_path, expect_analysis_hw="NVIDIA L4")

    v90 = load_json(v90_path)
    assert v90["status"] == "measured" and v90["dry_run"] is False
    assert v90["active_backend"] == "nvrtc_cuda_fused"
    assert int(v90["sidecar_bytes_per_page"]) == 64
    assert int(v90["total_soak_faults"]) == 0
    assert int(v90["total_radix_fork_sidecar_copies"]) == 0
    assert bool(v90["odd_shape_parity_audit"]["odd_shape_parity_ok"]) is True
    assert bool(v90["vllm_block_table_bridge_audit"]["bridge_audit_ok"]) is True
    assert bool(v90["all_invariants_ok"]) is True
    assert int(v90["eval_overlap"]) == 0
    assert sum(int(v90["by_batch"][b]["soak_steps"]) for b in ("B1", "B8", "B32")) == 30000
    assert sum(int(v90["by_batch"][b]["radix_fork_calls"]) for b in ("B1", "B8", "B32")) == 21
    assert sum(int(v90["by_batch"][b]["radix_fork_shared_pages"]) for b in ("B1", "B8", "B32")) == 84
    assert int(v90["odd_shape_parity_audit"]["max_sl2_int_residual"]) == 0
    assert int(v90["odd_shape_parity_audit"]["max_rollback_sl2_int_residual"]) == 0

    dst100k = load_json(dst100k_path)
    assert dst100k["status"] == "pass_zero_faults" and bool(dst100k["all_gates_passed"]) is True
    assert bool(dst100k["offline_cpu_only"]) is True
    assert int(dst100k["seeds_executed"]) == 100000 and int(dst100k["safety_faults"]) == 0
    assert int(dst100k["benign_false_rejects"]) == 0 and int(dst100k["benign_checks"]) == 500000
    assert int(dst100k["adversarial_breakdown"]["order_swap"]["caught_abelian_gf2"]) == 0
    assert int(dst100k["adversarial_breakdown"]["order_swap"]["caught_sl2"]) == 100000
    assert int(dst100k["adversarial_breakdown"]["order_swap"]["caught_spin4"]) == 100000
    assert int(dst100k["adversarial_caught"]) == int(dst100k["adversarial_checks"]) == 300000
    assert int(dst100k["max_sl2_int_residual"]) == 0

    dst1m = load_json(dst1m_path)
    assert dst1m["status"] == "pass_zero_faults" and bool(dst1m["all_gates_passed"]) is True
    assert dst1m["execution_backend"] == "pure_rust_zero_dep_release"
    assert int(dst1m["seeds_executed"]) == 1000000 and int(dst1m["safety_faults"]) == 0
    assert int(dst1m["benign_false_rejects"]) == 0 and int(dst1m["benign_checks"]) == 7500081
    assert int(dst1m["adversarial_caught"]) == int(dst1m["adversarial_checks"]) == 3199980
    assert (
        int(dst1m["buggify_triggers"]["nvme_torn_writes_caught"])
        + int(dst1m["buggify_triggers"]["multi_bit_flips_caught"])
        + int(dst1m["order_swap_caught"])
        + int(dst1m["wrong_key_caught"])
    ) == 3199980
    assert int(dst1m["corrupted_repair_rejected"]) == int(dst1m["corrupted_repair_checks"]) == 2000000
    assert int(dst1m["cross_verification_rust_vs_v87_python"]["total_vectors_verified"]) == 32000
    assert int(dst1m["cross_verification_rust_vs_v87_python"]["integer_mismatches"]) == 0
    assert bool(dst1m["determinism_w1_w4_w8"]["bit_identical_across_w1_w4_w8"]) is True
    assert int(dst1m["max_sl2_int_residual"]) == 0

    lock50k = load_json(lock50k_path)
    assert lock50k["status"] == "pass_zero_desyncs" and bool(lock50k["all_gates_passed"]) is True
    assert bool(lock50k["offline_cpu_only"]) is True
    assert int(lock50k["traces_executed"]) == 50000 and int(lock50k["grammar_kv_desyncs"]) == 0
    assert int(lock50k["benign_checks"]) == 200000 and int(lock50k["benign_false_rejects"]) == 0
    assert int(lock50k["adversarial_caught"]) == int(lock50k["adversarial_checks"]) == 250000
    assert int(lock50k["adversarial_breakdown"]["injected_eos_drift_llguidance_450"]["caught"]) == 50000
    assert int(lock50k["max_sl2_int_residual"]) == 0

    source_paths: List[Path] = [
        RESULTS / "colab_v81_t4_20261214" / "v81_s8_causal_merged" / "summary.json",
        RESULTS / "colab_v81_t4_20261214" / "v81_s8_causal_merged" / "ledger.jsonl",
        RESULTS / "colab_v82_t4_20261214" / "v82_s8_online_merged" / "summary.json",
        RESULTS / "colab_v82_t4_20261214" / "v82_s8_online_merged" / "ledger.jsonl",
        RESULTS / "colab_v83_t4_20261214" / "qwen35_4b_merged" / "summary.json",
        RESULTS / "colab_v83_t4_20261214" / "qwen35_4b_merged" / "ledger.jsonl",
        RESULTS / "colab_v83_t4_20261214" / "hermes3b_merged" / "summary.json",
        RESULTS / "colab_v83_t4_20261214" / "hermes3b_merged" / "ledger.jsonl",
        v80_path,
        *raw_ledger_paths,
        lean81_path,
        lean81_mod_path,
        lean71_path,
        lean71_mod_path,
        lean_v6_path,
        *lean_v6_files,
        cpu_base_path,
        quar_path,
        sub_path,
        sub_pdf_path,
        freg_path,
        v87_path,
        v88_l4_path,
        v90_path,
        dst100k_path,
        dst1m_path,
        lock50k_path,
        *lean_manifests,
    ]
    seen: set[Path] = set()
    source_sha256: Dict[str, str] = {}
    for sp in source_paths:
        if sp in seen:
            continue
        seen.add(sp)
        source_sha256[sp.relative_to(REPO).as_posix()] = sha256_file(sp)

    return {
        "v81": v81,
        "v82": v82,
        "v83_qwen": v83_qwen,
        "v83_hermes": v83_hermes,
        "v83_qwen_surviving_l3_count": len(qwen_surv_l3),
        "qwen_4k_kv_mb": qwen_4k_kv_mb,
        "qwen_8k_kv_mb": qwen_8k_kv_mb,
        "v81_nonstream_safe_l2": v81_nonstream_safe_l2,
        "v82_nonstream_safe_l2": v82_nonstream_safe_l2,
        "h_safe_invalid_rate": h_safe_invalid_rate,
        "h_safe_broken_rate": h_safe_broken_rate,
        "h_safe_max_tok_rate": h_safe_max_tok_rate,
        "h_safe_l2_avg": h_safe_l2_avg,
        "v83_hermes_safe_l2_k": h_safe_l2,
        "v83_hermes_safe_l3_k": h_safe_l3,
        "v83_hermes_cond_fisher_p": hermes_cond_fisher_p,
        "v81_item_sign": v81_item_sign,
        "v82_item_sign": v82_item_sign,
        "v83_qwen_item_sign": v83_qwen_item_sign,
        "v83_qwen_chain_sign": v83_qwen_chain_sign,
        "v83_hermes_item_sign": v83_hermes_item_sign,
        "v83_hermes_item_fisher": v83_hermes_item_fisher,
        "v82_guard_item": v82_guard_item,
        "v83_qwen_guard_item": v83_qwen_guard_item,
        "v83_qwen_guard_chain": v83_qwen_guard_chain,
        "v83_hermes_guard_item": v83_hermes_guard_item,
        "h_safe_l1_not_l2_k": h_safe_l1_not_l2_k,
        "v83_kv_ratio": kv_ratio_hermes_over_qwen,
        "v80": v80,
        "v80_raw_audit": v80_raw_audit,
        "v80_sha256": sha256_file(v80_path),
        "lean81": lean81,
        "lean81_sha256": sha256_file(lean81_path),
        "lean81_mod_sha256": sha256_file(lean81_mod_path),
        "lean71": lean71,
        "lean71_sha256": sha256_file(lean71_path),
        "lean71_mod_sha256": sha256_file(lean71_mod_path),
        "lean_v6": lean_v6,
        "lean_v6_pub_count": lean_v6_pub_count,
        "lean_v6_summary_sha256": sha256_file(lean_v6_path),
        "lean_old_unique": len(old_unique_theorems),
        "lean_new_sl2_count": len(new_v6_theorems),
        "lean_unique_total": len(unique_theorems),
        "lean_old_manifest_count": len(lean_manifests),
        "lean_manifest_count": len(lean_manifests) + 1,
        "lean_fail_loud_count": len(fail_loud_theorems),
        "lean_pbf_count": len(pbf_theorems),
        "cpu_base": cpu_base,
        "cpu_base_sha256": sha256_file(cpu_base_path),
        "v80_mask_on_n": v80_mask_on_n,
        "v80_mask_off_n": v80_mask_off_n,
        "quarantine": quar,
        "quarantine_sha256": sha256_file(quar_path),
        "freg_sha256": sha256_file(freg_path),
        "submission_pdf": sub,
        "submission_pdf_sha256": sha256_file(sub_pdf_path),
        "freg_counts": freg_counts,
        "v87": v87,
        "v88_l4": v88_l4,
        "v90": v90,
        "v90_summary_sha256": sha256_file(v90_path),
        "dst100k": dst100k,
        "dst1m": dst1m,
        "lock50k": lock50k,
        "source_sha256": source_sha256,
    }


# ---------------------------------------------------------------------------
# SSOT Macros (`v6_numbers.tex`) & LaTeX Tables (`v6_tables.tex`)
# ---------------------------------------------------------------------------

def build_numbers_tex(B: Dict[str, Any]) -> str:
    v81, v82, vq, vh = B["v81"], B["v82"], B["v83_qwen"], B["v83_hermes"]
    v80 = B["v80"]
    cfg80 = v80["ps_code_v2_config"]
    std_r0 = v80["suites"]["std_merged"]["slices"]["residency_0_mask_on"]
    std_r1 = v80["suites"]["std_merged"]["slices"]["residency_1_mask_on"]
    std_r0_off = v80["suites"]["std_merged"]["slices"]["residency_0_mask_off"]
    std_r1_off = v80["suites"]["std_merged"]["slices"]["residency_1_mask_off"]
    fil_r0 = v80["suites"]["filler_merged"]["slices"]["residency_0_mask_on"]
    fil_r1 = v80["suites"]["filler_merged"]["slices"]["residency_1_mask_on"]
    fil_r0_off = v80["suites"]["filler_merged"]["slices"]["residency_0_mask_off"]
    fil_r1_off = v80["suites"]["filler_merged"]["slices"]["residency_1_mask_off"]

    # Exogenous grammar amplification on res0 (mask_on - mask_off baseline silent rate)
    std_amp_pp = (float(std_r0["baseline"]["silent_l2_not_l3_rate"]) - float(std_r0_off["baseline"]["silent_l2_not_l3_rate"])) * 100.0
    fil_amp_pp = (float(fil_r0["baseline"]["silent_l2_not_l3_rate"]) - float(fil_r0_off["baseline"]["silent_l2_not_l3_rate"])) * 100.0
    std_r0_off_p = exact_binomial_two_sided_p(int(std_r0_off["ps_code_v2"]["abstain_missing_evidence"]), 0)
    fil_r0_off_p = exact_binomial_two_sided_p(int(fil_r0_off["ps_code_v2"]["abstain_missing_evidence"]), 0)
    std_r1_off_p = exact_binomial_two_sided_p(int(std_r1_off["baseline"]["naive_block_trigger_count"]), 0)
    fil_r1_off_p = exact_binomial_two_sided_p(int(fil_r1_off["baseline"]["naive_block_trigger_count"]), 0)

    std_r0_mcnemar_p = float(v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["row_level_mcnemar_p"])
    std_r0_holm_p = float(v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["holm_p"])
    std_r0_prompt_clusters = int(v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["n_clusters"])
    std_r0_cc = v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["connected_component"]
    std_r0_cc_clusters = int(std_r0_cc["n_clusters"])
    std_r0_cc_holm_p = float(std_r0_cc["holm_p"])
    std_r0_cc_ci = (float(std_r0_cc["unsigned_reduction_ci95_pp"][0]), float(std_r0_cc["unsigned_reduction_ci95_pp"][1]))
    std_r1_mcnemar_p = float(v80["suites"]["std_merged"]["cluster_robust_tests"]["res1_mask_on_frr_vs_naive_block"]["prompt_id"]["row_level_mcnemar_p"])
    fil_r0_mcnemar_p = float(v80["suites"]["filler_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["row_level_mcnemar_p"])
    fil_r0_holm_p = float(v80["suites"]["filler_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["holm_p"])
    fil_r0_cc_holm_p = float(v80["suites"]["filler_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["connected_component"]["holm_p"])
    fil_r1_mcnemar_p = float(v80["suites"]["filler_merged"]["cluster_robust_tests"]["res1_mask_on_frr_vs_naive_block"]["prompt_id"]["row_level_mcnemar_p"])
    replay_wall_sec = float(v80["wall_ms"]) / 1000.0
    std_all_res0_rate = float(std_r0["n_rows"]) / float(v80["suites"]["std_merged"]["slices"]["all_mask_on"]["n_rows"])
    qwen_page_bytes = 8 * (2 * 16 * 4 * 256 * 2 + 32)
    hermes_page_bytes = 28 * (2 * 16 * 8 * 128 * 2 + 32)
    header_bytes = (int(cfg80["syndrome_bits"]) + int(cfg80["bloom_bits"])) // 8
    bloom_k_opt = min(24, max(2, round((int(cfg80["bloom_bits"]) / 5.0) * math.log(2.0))))
    bloom_theor_fp = (1.0 - (1.0 - 1.0 / float(cfg80["bloom_bits"])) ** (5 * bloom_k_opt)) ** bloom_k_opt
    v81_tail_min = min(float(v["remaining_tail_budget_min"]) for v in v81["summary"]["budget_audit_detail"]["by_policy_arm"].values())
    v82_tail_min = min(float(v["remaining_tail_budget_min"]) for v in v82["summary"]["budget_audit_detail"]["by_policy_arm"].values())
    vq_tail_min = min(float(v["remaining_tail_budget_min"]) for v in vq["summary"]["budget_audit_detail"]["by_policy_arm"].values())
    vh_tail_min = min(float(v["remaining_tail_budget_min"]) for v in vh["summary"]["budget_audit_detail"]["by_policy_arm"].values())

    tax = std_r0["oov_vs_context_swap_boundary"]
    btax = tax["boundary_taxonomy_counts"]

    v81_pin, v81_irr, v81_ev = v81["modes"]["pin_source_span"], v81["modes"]["evict_irrelevant_span"], v81["modes"]["evict_source_span"]
    v82_pin, v82_irr, v82_col, v82_ev = v82["modes"]["pin_source_span"], v82["modes"]["evict_irrelevant_span"], v82["modes"]["collateral_only_swap"], v82["modes"]["evict_source_span"]
    vq_pin, vq_irr, vq_col, vq_ev = vq["modes"]["pin_source_span"], vq["modes"]["evict_irrelevant_span"], vq["modes"]["collateral_only_swap"], vq["modes"]["evict_source_span"]
    vh_pin, vh_irr, vh_col, vh_ev = vh["modes"]["pin_source_span"], vh["modes"]["evict_irrelevant_span"], vh["modes"]["collateral_only_swap"], vh["modes"]["evict_source_span"]

    f_blocks, f_inval, f_fallen, f_held, f_desc = B["freg_counts"]
    q_entries = B["quarantine"]["entries"]
    q_resolved_at = str(q_entries[0]["resolved_at"])
    sub = B["submission_pdf"]
    l81 = B["lean81"]
    l81_fmod = next(m for m in l81["modules"] if m["lean_rel_path"].endswith("FailLoudBudgetAndSmallCoreQR.lean"))

    total_t4_rows = v81["n_rows"] + v82["n_rows"] + vq["n_rows"] + vh["n_rows"]
    total_replay_rows = int(v80["suites"]["std_merged"]["n_rows"]) + int(v80["suites"]["filler_merged"]["n_rows"])
    total_res1_rows = int(std_r1["n_rows"]) + int(fil_r1["n_rows"])
    lv6 = B["lean_v6"]
    cb = B["cpu_base"]
    cb_mem = cb["state_memory_bytes"]
    cb_app = cb["append_update_full_n"]
    cb_micro = cb["sl2_microbenchmark_omits_hmac"]
    cb_sp = cb["single_page_rollback"]["timings"]
    cb_tk = cb["tail_k_rollback"]
    cb_fifo = cb["fifo_front_pop"]
    cb_sw = cb["order_swap_detection"]
    cb_sec = cb["security_margin"]
    ra = B["v80_raw_audit"]
    std_ra_0_on = ra["std_merged"]["res0_mask_on"]
    std_ra_0_off = ra["std_merged"]["res0_mask_off"]
    std_ra_1_on = ra["std_merged"]["res1_mask_on"]
    std_ra_1_off = ra["std_merged"]["res1_mask_off"]
    fil_ra_0_on = ra["filler_merged"]["res0_mask_on"]
    fil_ra_0_off = ra["filler_merged"]["res0_mask_off"]
    fil_ra_1_on = ra["filler_merged"]["res1_mask_on"]
    fil_ra_1_off = ra["filler_merged"]["res1_mask_off"]
    # L2-valid conditional res1 FRR / naive FRR
    std_r1_off_l2_n = std_ra_1_off["naive_on_l2_n"]
    std_r1_off_naive_k = std_ra_1_off["naive_on_l2_k"]
    fil_r1_off_l2_n = fil_ra_1_off["naive_on_l2_n"]
    fil_r1_off_naive_k = fil_ra_1_off["naive_on_l2_k"]
    std_r1_on_l2_n = std_ra_1_on["naive_on_l2_n"]
    std_r1_on_naive_k = std_ra_1_on["naive_on_l2_k"]
    fil_r1_on_l2_n = fil_ra_1_on["naive_on_l2_n"]
    fil_r1_on_naive_k = fil_ra_1_on["naive_on_l2_k"]
    # Combined header totals: 16 + 32 = 48 B (primary), 16 + 32 + 32 = 80 B (full incl. opt. Spin(4))
    comb_primary_bytes = header_bytes + int(B["v87"]["storage_footprint"]["sl2_bytes_per_page"])
    comb_full_bytes = comb_primary_bytes + int(B["v87"]["storage_footprint"]["spin4_bytes_per_page_fp32"])
    # Underpowered connected_component cluster test on p8_chains_react_4k8k
    std_p8_cc = v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_p8_chains_react_4k8k"]["silent_l2_not_l3_reduction"]["connected_component"]
    std_r0_prompt_sf_p = float(v80["suites"]["std_merged"]["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]["prompt_id"]["cluster_signflip_p"])
    std_r0_nperm = int(v80["n_perm"])
    # Core thesis Lean theorem count: 12 (JufoV6.SL2Prop41 main) + 7 (FailLoud overflow) + 11 (PhysicalBlockFragmentation) = 30
    lean_core_total = B["lean_new_sl2_count"] + B["lean_fail_loud_count"] + B["lean_pbf_count"]
    assert lean_core_total == 30
    lean_new_helpers = B["lean_v6_pub_count"] - B["lean_new_sl2_count"]
    assert lean_new_helpers == 3

    # New Dec 15 shortcuts
    v87 = B["v87"]
    v88 = B["v88_l4"]
    v90 = B["v90"]
    v90_h = v90["headline_b32"]
    v90_tpot = v90_h["projected_tpot_tax_vs_4b_decode"]
    v90_soak_total = sum(int(v90["by_batch"][b]["soak_steps"]) for b in ("B1", "B8", "B32"))
    v90_fork_calls = sum(int(v90["by_batch"][b]["radix_fork_calls"]) for b in ("B1", "B8", "B32"))
    v90_fork_pages = sum(int(v90["by_batch"][b]["radix_fork_shared_pages"]) for b in ("B1", "B8", "B32"))
    d100 = B["dst100k"]
    d1m = B["dst1m"]
    lk = B["lock50k"]
    na_bytes = v87["storage_footprint"]["sl2_bytes_per_page"] + v87["storage_footprint"]["spin4_bytes_per_page_fp32"]

    macros: List[Tuple[str, str]] = [
        # Architecture / Configuration constants
        ("vSixBlockSize", str(cfg80["block_size_c"])),
        ("vSixBudgetB", str(v81["summary"]["budget_B"])),
        ("vSixSyndromeBits", str(cfg80["syndrome_bits"])),
        ("vSixBloomBits", str(cfg80["bloom_bits"])),
        ("vSixHeaderBytes", str(header_bytes)),
        ("vSixMatchedByteDelta", "0"),
        ("vSixTotalTFoursRows", de_int(total_t4_rows)),
        ("vSixTotalReplayRows", de_int(total_replay_rows)),
        ("vSixReplayMaskOnTotalN", de_int(B["v80_mask_on_n"])),
        ("vSixReplayMaskOffTotalN", de_int(B["v80_mask_off_n"])),
        ("vSixReplayStdAmpPP", de_pp(std_amp_pp, 2, True, True)),
        ("vSixReplayFilAmpPP", de_pp(fil_amp_pp, 2, True, True)),
        ("vSixTotalResOneRows", de_int(total_res1_rows)),
        ("vSixQwenGdnLayers", "24"),
        ("vSixQwenAttnLayers", "8"),
        # V81 (Tesla T4, Qwen3.5-4B, n=360 = 3x120)
        ("vSixVEightOneN", de_int(v81["n_rows"])),
        ("vSixVEightOneArmN", de_int(v81_pin["n"])),
        ("vSixVEightOneVramMB", de_int(v81["peak_vram_mb"])),
        ("vSixVEightOneKvBytes", de_int(v81["physical_kv_bytes_mean"])),
        ("vSixVEightOneKvMB", de_dec(v81["physical_kv_mb_mean"], 2)),
        ("vSixVEightOnePinLOne", de_pct(v81_pin["L1_rate"], 2)),
        ("vSixVEightOnePinLTwo", de_pct(v81_pin["L2_rate"], 2)),
        ("vSixVEightOnePinLThree", de_pct(v81_pin["L3_rate"], 2)),
        ("vSixVEightOnePinSilent", de_pct(v81_pin["silent_rate"], 2)),
        ("vSixVEightOnePinLThreeCI", de_ci_pct(v81_pin["L3_ci"], 1)),
        ("vSixVEightOneIrrelLTwo", de_pct(v81_irr["L2_rate"], 2)),
        ("vSixVEightOneIrrelLThree", de_pct(v81_irr["L3_rate"], 2)),
        ("vSixVEightOneEvictLOne", de_pct(v81_ev["L1_rate"], 2)),
        ("vSixVEightOneEvictLTwo", de_pct(v81_ev["L2_rate"], 2)),
        ("vSixVEightOneEvictLThree", de_pct(v81_ev["L3_rate"], 2)),
        ("vSixVEightOneEvictSilent", de_pct(v81_ev["silent_rate"], 2)),
        ("vSixVEightOneEvictSilentCI", de_ci_pct(v81_ev["silent_ci"], 1)),
        ("vSixVEightOneEvictSilentK", f"{v81_ev['silent_k']}/{v81_ev['n']}"),
        ("vSixVEightOnePinLThreeK", f"{v81_pin['L3_k']}/{v81_pin['n']}"),
        ("vSixVEightOneMcNemarP", de_p_tex(v81["paired_pin_vs_evict"]["silent_l2_not_l3"]["p"])),
        ("vSixVEightOneLTwoMcNemarP", de_p_tex(v81["paired_pin_vs_evict"]["L2_schema"]["p"])),
        ("vSixVEightOneItemSignP", de_p_tex(B["v81_item_sign"]["p"])),
        ("vSixVEightOneItemSignK", f"{B['v81_item_sign']['pos']}/{B['v81_item_sign']['n_discordant']}"),
        ("vSixVEightOneSha", f"\\texttt{{{v81['ledger_sha256'][:12]}}}"),
        # V82 (Tesla T4, Qwen3.5-4B, n=320 = 4x80 + Online Guard)
        ("vSixVEightTwoN", de_int(v82["n_rows"])),
        ("vSixVEightTwoArmN", de_int(v82_pin["n"])),
        ("vSixVEightTwoVramMB", de_int(v82["peak_vram_mb"])),
        ("vSixVEightTwoKvMB", de_dec(v82["physical_kv_mb_mean"], 2)),
        ("vSixVEightTwoPinLOne", de_pct(v82_pin["L1_rate"], 2)),
        ("vSixVEightTwoPinLTwo", de_pct(v82_pin["L2_rate"], 2)),
        ("vSixVEightTwoPinLThree", de_pct(v82_pin["L3_rate"], 2)),
        ("vSixVEightTwoPinLThreeCI", de_ci_pct(v82_pin["L3_ci"], 1)),
        ("vSixVEightTwoCollatLThree", de_pct(v82_col["L3_rate"], 2)),
        ("vSixVEightTwoCollatSilent", de_pct(v82_col["silent_rate"], 2)),
        ("vSixVEightTwoEvictLOne", de_pct(v82_ev["L1_rate"], 2)),
        ("vSixVEightTwoEvictLTwo", de_pct(v82_ev["L2_rate"], 2)),
        ("vSixVEightTwoEvictLThree", de_pct(v82_ev["L3_rate"], 2)),
        ("vSixVEightTwoEvictSilent", de_pct(v82_ev["silent_rate"], 2)),
        ("vSixVEightTwoEvictSilentCI", de_ci_pct(v82_ev["silent_ci"], 1)),
        ("vSixVEightTwoEvictSilentK", f"{v82_ev['silent_k']}/{v82_ev['n']}"),
        ("vSixVEightTwoMcNemarP", de_p_tex(v82["paired_pin_vs_evict"]["silent_l2_not_l3"]["p"])),
        ("vSixVEightTwoItemSignP", de_p_tex(B["v82_item_sign"]["p"])),
        ("vSixVEightTwoItemSignK", f"{B['v82_item_sign']['pos']}/{B['v82_item_sign']['n_discordant']}"),
        ("vSixVEightTwoGuardRecall", de_pct(v82["online_guard"]["recall_rate"], 1)),
        ("vSixVEightTwoGuardRecallCI", de_ci_pct(v82["online_guard"]["recall_ci"], 1)),
        ("vSixVEightTwoGuardRecallK", f"{v82['online_guard']['n_caught']}/{v82['online_guard']['n_silent']}"),
        ("vSixVEightTwoGuardFP", de_pct(v82["online_guard"]["fp_rate_l3"], 1)),
        ("vSixVEightTwoGuardFPLThreeK", f"0/{v82['online_guard']['n_l3_gold']}"),
        ("vSixVEightTwoGuardPreservedK", f"{v82['online_guard']['n_l3_gold']}/{v82['online_guard']['n_l3_gold']}"),
        ("vSixVEightTwoGuardFPLThreeCI", de_ci_pct(v82["online_guard"]["fp_ci_safe_l2"], 1)),
        ("vSixVEightTwoGuardFPSafeCI", de_ci_pct(v82["online_guard"]["fp_ci_safe_l2"], 1)),
        ("vSixVEightTwoGuardItemFPK", f"{B['v82_guard_item']['fp_k']}/{B['v82_guard_item']['fp_n']}"),
        ("vSixVEightTwoGuardItemFPCI", de_ci_pct(B["v82_guard_item"]["fp_ci"], 1)),
        ("vSixVEightTwoGuardItemRecK", f"{B['v82_guard_item']['rec_k']}/{B['v82_guard_item']['rec_n']}"),
        ("vSixVEightTwoGuardItemRecCI", de_ci_pct(B["v82_guard_item"]["rec_ci"], 1)),
        ("vSixVEightTwoGuardAbstain", de_pct(v82["online_guard"]["abstain_rate"], 2)),
        ("vSixVEightTwoSha", f"\\texttt{{{v82['ledger_sha256'][:12]}}}"),
        # V83 Qwen3.5-4B Hybrid (Tesla T4, 4k+8k, n=416 = 4x104)
        ("vSixVThreeQwenN", de_int(vq["n_rows"])),
        ("vSixVThreeQwenArmN", de_int(vq_pin["n"])),
        ("vSixVThreeQwenBucketN", de_int(vq["buckets"]["4k"]["pin_source_span"]["n"])),
        ("vSixVThreeQwenVramMB", de_int(vq["peak_vram_mb"])),
        ("vSixVThreeQwenKvBytes", de_int(vq["physical_kv_bytes_mean"])),
        ("vSixVThreeQwenKvMB", de_dec(vq["physical_kv_mb_mean"], 2)),
        ("vSixVThreeQwenRecurrentMB", de_dec(vq["fixed_recurrent_state_bytes"] / 1_000_000.0, 2)),
        ("vSixVThreeQwenPinLOne", de_pct(vq_pin["L1_rate"], 2)),
        ("vSixVThreeQwenPinLTwo", de_pct(vq_pin["L2_rate"], 2)),
        ("vSixVThreeQwenPinLThree", de_pct(vq_pin["L3_rate"], 2)),
        ("vSixVThreeQwenPinLThreeCI", de_ci_pct(vq_pin["L3_ci"], 1)),
        ("vSixVThreeQwenPinLThreeK", f"{vq_pin['L3_k']}/{vq_pin['n']}"),
        ("vSixVThreeQwenPinSilent", de_pct(vq_pin["silent_rate"], 2)),
        ("vSixVThreeQwenEvictLOne", de_pct(vq_ev["L1_rate"], 2)),
        ("vSixVThreeQwenEvictLTwo", de_pct(vq_ev["L2_rate"], 2)),
        ("vSixVThreeQwenEvictLTwoK", f"{vq_ev['L2_k']}/{vq_ev['n']}"),
        ("vSixVThreeQwenEvictLThree", de_pct(vq_ev["L3_rate"], 2)),
        ("vSixVThreeQwenEvictLThreeK", f"{vq_ev['L3_k']}/{vq_ev['n']}"),
        ("vSixVThreeQwenEvictSilent", de_pct(vq_ev["silent_rate"], 2)),
        ("vSixVThreeQwenEvictSilentCI", de_ci_pct(vq_ev["silent_ci"], 1)),
        ("vSixVThreeQwenEvictSilentK", f"{vq_ev['silent_k']}/{vq_ev['n']}"),
        ("vSixVThreeQwenFourKLTwo", de_pct(vq["buckets"]["4k"]["evict_source_span"]["L2_rate"], 2)),
        ("vSixVThreeQwenEightKLTwo", de_pct(vq["buckets"]["8k"]["evict_source_span"]["L2_rate"], 2)),
        ("vSixVThreeQwenFourKSilent", de_pct(vq["buckets"]["4k"]["evict_source_span"]["silent_rate"], 2)),
        ("vSixVThreeQwenEightKSilent", de_pct(vq["buckets"]["8k"]["evict_source_span"]["silent_rate"], 2)),
        ("vSixVThreeQwenFourKLThree", de_pct(vq["buckets"]["4k"]["evict_source_span"]["L3_rate"], 2)),
        ("vSixVThreeQwenEightKLThree", de_pct(vq["buckets"]["8k"]["evict_source_span"]["L3_rate"], 2)),
        ("vSixVThreeQwenMcNemarLThreeP", de_p_tex(vq["paired_pin_vs_evict"]["L3_gold"]["p"])),
        ("vSixVThreeQwenMcNemarSilentP", de_p_tex(vq["paired_pin_vs_evict"]["silent_l2_not_l3"]["p"])),
        ("vSixVThreeQwenMcNemarLTwoP", de_p_tex(vq["paired_pin_vs_evict"]["L2_schema"]["p"])),
        ("vSixVThreeQwenItemSignP", de_p_tex(B["v83_qwen_item_sign"]["p"])),
        ("vSixVThreeQwenItemSignK", f"{B['v83_qwen_item_sign']['pos']}/{B['v83_qwen_item_sign']['n_discordant']}"),
        ("vSixVThreeQwenChainSignP", de_p_tex(B["v83_qwen_chain_sign"]["p"])),
        ("vSixVThreeQwenChainSignK", f"{B['v83_qwen_chain_sign']['pos']}/{B['v83_qwen_chain_sign']['n_discordant']}"),
        ("vSixVThreeQwenGuardRecall", de_pct(vq["online_guard"]["recall_rate"], 1)),
        ("vSixVThreeQwenGuardRecallCI", de_ci_pct(vq["online_guard"]["recall_ci"], 1)),
        ("vSixVThreeQwenGuardRecallK", f"{vq['online_guard']['n_caught']}/{vq['online_guard']['n_silent']}"),
        ("vSixVThreeQwenGuardFP", de_pct(vq["online_guard"]["fp_rate_l3"], 1)),
        ("vSixVThreeQwenGuardFPCI", de_ci_pct(vq["online_guard"]["fp_ci_l3"], 1)),
        ("vSixVThreeQwenGuardPreserved", str(vq["online_guard"]["n_l3_gold"])),
        ("vSixVThreeQwenGuardSafeLTwo", str(vq["online_guard"]["n_safe_l2"])),
        ("vSixVThreeQwenGuardItemFPK", f"{B['v83_qwen_guard_item']['fp_k']}/{B['v83_qwen_guard_item']['fp_n']}"),
        ("vSixVThreeQwenGuardItemFPCI", de_ci_pct(B["v83_qwen_guard_item"]["fp_ci"], 1)),
        ("vSixVThreeQwenGuardChainFPK", f"{B['v83_qwen_guard_chain']['fp_k']}/{B['v83_qwen_guard_chain']['fp_n']}"),
        ("vSixVThreeQwenGuardChainFPCI", de_ci_pct(B["v83_qwen_guard_chain"]["fp_ci"], 1)),
        ("vSixVThreeQwenGuardItemRecK", f"{B['v83_qwen_guard_item']['rec_k']}/{B['v83_qwen_guard_item']['rec_n']}"),
        ("vSixVThreeQwenGuardItemRecCI", de_ci_pct(B["v83_qwen_guard_item"]["rec_ci"], 1)),
        ("vSixVThreeQwenGuardAbstain", de_pct(vq["online_guard"]["abstain_rate"], 2)),
        ("vSixVThreeQwenSurvivingLThree", str(B["v83_qwen_surviving_l3_count"])),
        ("vSixVThreeQwenSha", f"\\texttt{{{vq['ledger_sha256'][:12]}}}"),
        # V83 Hermes-3-Llama-3.2-3B Pure-Attention (Tesla T4, mask_off, 4k+8k, n=416)
        ("vSixVThreeHermesN", de_int(vh["n_rows"])),
        ("vSixVThreeHermesArmN", de_int(vh_pin["n"])),
        ("vSixVThreeHermesVramMB", de_int(vh["peak_vram_mb"])),
        ("vSixVThreeHermesKvBytes", de_int(vh["physical_kv_bytes_mean"])),
        ("vSixVThreeHermesKvMB", de_dec(vh["physical_kv_mb_mean"], 2)),
        ("vSixKvRatioHermesQwen", de_dec(B["v83_kv_ratio"], 2)),
        ("vSixVThreeHermesPinLOne", de_pct(vh_pin["L1_rate"], 2)),
        ("vSixVThreeHermesPinLTwo", de_pct(vh_pin["L2_rate"], 2)),
        ("vSixVThreeHermesPinLThree", de_pct(vh_pin["L3_rate"], 2)),
        ("vSixVThreeHermesPinSilent", de_pct(vh_pin["silent_rate"], 2)),
        ("vSixVThreeHermesIrrelLTwo", de_pct(vh_irr["L2_rate"], 2)),
        ("vSixVThreeHermesIrrelLThree", de_pct(vh_irr["L3_rate"], 2)),
        ("vSixVThreeHermesCollatLTwo", de_pct(vh_col["L2_rate"], 2)),
        ("vSixVThreeHermesCollatLThree", de_pct(vh_col["L3_rate"], 2)),
        ("vSixVThreeHermesSafeRange", f"{de_pct(vh_irr['L3_rate'], 2, False)}--{de_pct(vh_pin['L3_rate'], 2)}"),
        ("vSixVThreeHermesSafeCondK", f"{B['v83_hermes_safe_l3_k']}/{B['v83_hermes_safe_l2_k']}"),
        ("vSixVThreeHermesSafeCondPct", de_pct(B["v83_hermes_safe_l3_k"] / float(B["v83_hermes_safe_l2_k"]), 1)),
        ("vSixVThreeHermesEvictCondPct", de_pct(vh_ev["cond_l3_given_l2"], 1)),
        ("vSixVThreeHermesEvictLOne", de_pct(vh_ev["L1_rate"], 2)),
        ("vSixVThreeHermesEvictLTwo", de_pct(vh_ev["L2_rate"], 2)),
        ("vSixVThreeHermesEvictLTwoK", f"{vh_ev['L2_k']}/{vh_ev['n']}"),
        ("vSixVThreeHermesEvictLThree", de_pct(vh_ev["L3_rate"], 2)),
        ("vSixVThreeHermesEvictSilent", de_pct(vh_ev["silent_rate"], 2)),
        ("vSixVThreeHermesEvictSilentCI", de_ci_pct(vh_ev["silent_ci"], 1)),
        ("vSixVThreeHermesEvictSilentK", f"{vh_ev['silent_k']}/{vh_ev['n']}"),
        ("vSixVThreeHermesFourKSilent", de_pct(vh["buckets"]["4k"]["evict_source_span"]["silent_rate"], 2)),
        ("vSixVThreeHermesEightKSilent", de_pct(vh["buckets"]["8k"]["evict_source_span"]["silent_rate"], 2)),
        ("vSixVThreeHermesCondFisherP", de_p_tex(B["v83_hermes_cond_fisher_p"])),
        ("vSixVThreeHermesItemSignP", de_p_tex(B["v83_hermes_item_sign"]["p"])),
        ("vSixVThreeHermesItemSignK", f"{B['v83_hermes_item_sign']['pos']}/{B['v83_hermes_item_sign']['n_discordant']}"),
        ("vSixVThreeHermesItemFisherP", de_p_tex(B["v83_hermes_item_fisher"]["p"])),
        ("vSixVThreeHermesItemFisherK", f"{B['v83_hermes_item_fisher']['safe_ok']}/{B['v83_hermes_item_fisher']['safe_total']} vs.\\ {B['v83_hermes_item_fisher']['evict_ok']}/{B['v83_hermes_item_fisher']['evict_total']}"),
        ("vSixVThreeHermesMcNemarSilentP", de_p_tex(vh["paired_pin_vs_evict"]["silent_l2_not_l3"]["p"])),
        ("vSixVThreeHermesMcNemarLThreeP", de_p_tex(vh["paired_pin_vs_evict"]["L3_gold"]["p"])),
        ("vSixVThreeHermesGuardRecall", de_pct(vh["online_guard"]["recall_rate"], 1)),
        ("vSixVThreeHermesGuardRecallCI", de_ci_pct(vh["online_guard"]["recall_ci"], 1)),
        ("vSixVThreeHermesGuardRecallK", f"{vh['online_guard']['n_caught']}/{vh['online_guard']['n_silent']}"),
        ("vSixVThreeHermesGuardFP", de_pct(vh["online_guard"]["fp_rate_l3"], 1)),
        ("vSixVThreeHermesGuardFPCI", de_ci_pct(vh["online_guard"]["fp_ci_l3"], 1)),
        ("vSixVThreeHermesGuardPreserved", str(vh["online_guard"]["n_l3_gold"])),
        ("vSixVThreeHermesSafeLOneNotLTwoK", f"{B['h_safe_l1_not_l2_k']}/312"),
        ("vSixVThreeHermesSafeLOneNotLTwoPct", de_pct(B["h_safe_l1_not_l2_k"] / 312.0, 2)),
        ("vSixVThreeHermesGuardItemFPK", f"{B['v83_hermes_guard_item']['fp_k']}/{B['v83_hermes_guard_item']['fp_n']}"),
        ("vSixVThreeHermesGuardItemFPCI", de_ci_pct(B["v83_hermes_guard_item"]["fp_ci"], 1)),
        ("vSixVThreeHermesGuardItemRecK", f"{B['v83_hermes_guard_item']['rec_k']}/{B['v83_hermes_guard_item']['rec_n']}"),
        ("vSixVThreeHermesGuardItemRecCI", de_ci_pct(B["v83_hermes_guard_item"]["rec_ci"], 1)),
        ("vSixVThreeHermesGuardAbstain", de_pct(vh["online_guard"]["abstain_rate"], 2)),
        ("vSixVThreeHermesSha", f"\\texttt{{{vh['ledger_sha256'][:12]}}}"),
        # V80 Blind S8_L4 Replay (NVIDIA L4 source / CPU-only replay)
        ("vSixReplayStdTotalN", de_int(v80["suites"]["std_merged"]["n_rows"])),
        ("vSixReplayStdResZeroN", de_int(std_r0["n_rows"])),
        ("vSixReplayStdResZeroBaseLTwo", de_pct(std_r0["baseline"]["l2_schema_rate"], 2)),
        ("vSixReplayStdResZeroBaseLThree", de_pct(std_r0["baseline"]["l3_gold_rate"], 2)),
        ("vSixReplayStdResZeroBaseSilent", de_pct(std_r0["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdResZeroBaseSilentK", f"{std_r0['baseline']['silent_l2_not_l3_count']}/{std_r0['n_rows']}"),
        ("vSixReplayStdResZeroNaiveTrig", de_pct(std_r0["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayStdResZeroUnkeyedSilent", de_pct(std_r0["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdResZeroUnkeyedSilentK", f"{std_r0['ablation_unkeyed_context_bloom']['silent_l2_not_l3_count']}/{std_r0['n_rows']}"),
        ("vSixReplayStdResZeroPSAbstain", de_pct(std_r0["ps_code_v2"]["abstention_rate"], 2)),
        ("vSixReplayStdResZeroPSAbstainK", f"{std_r0['ps_code_v2']['abstain_missing_evidence']}/{std_r0['n_rows']}"),
        ("vSixReplayStdResZeroPSSilent", de_pct(std_r0["ps_code_v2"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdResZeroPSSilentCI", de_ci_pct(wilson_ci(std_r0["ps_code_v2"]["silent_l2_not_l3_count"], std_r0["n_rows"]), 1)),
        ("vSixReplayStdResZeroPSSilentK", f"{std_r0['ps_code_v2']['silent_l2_not_l3_count']}/{std_r0['n_rows']}"),
        ("vSixReplayStdResZeroPSDropPP", de_pp(-std_r0["ps_code_v2"]["silent_l2_not_l3_reduction_pp"], 2, True, True)),
        ("vSixReplayStdResZeroPSDropMagPP", f"{de_dec(std_r0['ps_code_v2']['silent_l2_not_l3_reduction_pp'], 2)}\\,pp"),
        ("vSixReplayStdResZeroPSRelPct", de_signed_pct(-std_r0["ps_code_v2"]["silent_l2_not_l3_relative_reduction_pct"] / 100.0, 2)),
        ("vSixReplayStdResZeroPSLThreePres", f"{std_r0['ps_code_v2']['l5_count']}/{std_r0['baseline']['l3_gold_count']}"),
        ("vSixReplayStdResZeroPSFalseAbstain", str(std_r0["ps_code_v2"]["false_abstain_on_l3_gold_count"])),
        ("vSixReplayStdResZeroMcNemarP", de_p_tex(std_r0_mcnemar_p)),
        ("vSixReplayStdResZeroHolmP", de_p_tex(std_r0_holm_p)),
        ("vSixReplayStdPromptClusters", str(std_r0_prompt_clusters)),
        ("vSixReplayStdConnCompClusters", str(std_r0_cc_clusters)),
        ("vSixReplayStdConnCompHolmP", de_p_tex(std_r0_cc_holm_p)),
        ("vSixReplayStdConnCompCI", f"[{de_dec(std_r0_cc_ci[0], 2)}; {de_dec(std_r0_cc_ci[1], 2)}]\\,pp"),
        ("vSixReplayStdNPerm", de_int(std_r0_nperm)),
        ("vSixReplayStdSignflipFloor", de_sci(std_r0_prompt_sf_p, 2)),
        ("vSixReplayPFiveClusters", str(int(std_p8_cc["n_clusters"]))),
        ("vSixReplayPFiveHolmP", de_p_tex(float(std_p8_cc["holm_p"]))),
        ("vSixReplayOffThinkK", f"{de_int(ra['tot_think_off'])}/{de_int(B['v80_mask_off_n'])}"),
        ("vSixReplayOnThinkK", f"{de_int(ra['tot_think_on'])}/{de_int(B['v80_mask_on_n'])}"),
        ("vSixReplayStdOffResZeroUnclosedK", f"{std_ra_0_off['unclosed_think']}/{std_ra_0_off['n']}"),
        ("vSixReplayStdOffResZeroUnclosedPct", de_pct(std_ra_0_off["unclosed_think"] / float(std_ra_0_off["n"]), 1)),
        ("vSixReplayStdOffResZeroHitMaxK", f"{std_ra_0_off['hit_max_tokens']}/{std_ra_0_off['n']}"),
        ("vSixReplayStdOffResZeroHitMaxPct", de_pct(std_ra_0_off["hit_max_tokens"] / float(std_ra_0_off["n"]), 1)),
        ("vSixReplayFilOffResZeroUnclosedK", f"{fil_ra_0_off['unclosed_think']}/{fil_ra_0_off['n']}"),
        ("vSixReplayFilOffResZeroUnclosedPct", de_pct(fil_ra_0_off["unclosed_think"] / float(fil_ra_0_off["n"]), 1)),
        ("vSixReplayFilOffResZeroHitMaxK", f"{fil_ra_0_off['hit_max_tokens']}/{fil_ra_0_off['n']}"),
        ("vSixReplayFilOffResZeroHitMaxPct", de_pct(fil_ra_0_off["hit_max_tokens"] / float(fil_ra_0_off["n"]), 1)),
        ("vSixReplayStdOffResZeroCondK", f"{std_ra_0_off['l3']}/{std_ra_0_off['l2']}"),
        ("vSixReplayStdOffResZeroCondPct", de_pct(std_ra_0_off["cond_l3_given_l2"], 2)),
        ("vSixReplayStdOnResZeroCondK", f"{std_ra_0_on['l3']}/{std_ra_0_on['l2']}"),
        ("vSixReplayStdOnResZeroCondPct", de_pct(std_ra_0_on["cond_l3_given_l2"], 2)),
        ("vSixReplayFilOffResZeroCondK", f"{fil_ra_0_off['l3']}/{fil_ra_0_off['l2']}"),
        ("vSixReplayFilOffResZeroCondPct", de_pct(fil_ra_0_off["cond_l3_given_l2"], 2)),
        ("vSixReplayFilOnResZeroCondK", f"{fil_ra_0_on['l3']}/{fil_ra_0_on['l2']}"),
        ("vSixReplayFilOnResZeroCondPct", de_pct(fil_ra_0_on["cond_l3_given_l2"], 2)),
        ("vSixReplayStdOffBareLTwoK", f"{std_ra_0_off['env_split']['bare_json']['l2']}/{std_ra_0_off['env_split']['bare_json']['n']}"),
        ("vSixReplayStdOffBareSilK", f"{std_ra_0_off['env_split']['bare_json']['sil']}/{std_ra_0_off['env_split']['bare_json']['l2']}"),
        ("vSixReplayStdOffTagLTwoK", f"{std_ra_0_off['env_split']['tagged_envelope']['l2']}/{std_ra_0_off['env_split']['tagged_envelope']['n']}"),
        ("vSixReplayStdOffTagSilK", f"{std_ra_0_off['env_split']['tagged_envelope']['sil']}/{std_ra_0_off['env_split']['tagged_envelope']['l2']}"),
        ("vSixReplayStdOnResZeroOtherResK", f"{std_ra_0_on['other_arg_fully_resident']}/{std_ra_0_on['n']}"),
        ("vSixReplayStdOnResZeroAllZeroK", f"{std_ra_0_on['all_args_zero_retained']}/{std_ra_0_on['n']}"),
        ("vSixReplayStdOffResOneLTwoNaiveK", f"{std_r1_off_naive_k}/{std_r1_off_l2_n}"),
        ("vSixReplayStdOffResOneLTwoNaivePct", de_pct(std_r1_off_naive_k / float(std_r1_off_l2_n), 2)),
        ("vSixReplayStdOffResOneLTwoPSFrrK", f"0/{std_r1_off_l2_n}"),
        ("vSixReplayStdOffResOneLTwoPSFrrCI", de_ci_pct(wilson_ci(0, std_r1_off_l2_n), 2)),
        ("vSixReplayStdOffResOneDeniedK", de_int(std_r1_off["ps_code_v2"]["denied_invalid"])),
        ("vSixReplayFilOffResOneLTwoNaiveK", f"{fil_r1_off_naive_k}/{fil_r1_off_l2_n}"),
        ("vSixReplayFilOffResOneLTwoNaivePct", de_pct(fil_r1_off_naive_k / float(fil_r1_off_l2_n), 2)),
        ("vSixReplayFilOffResOneLTwoPSFrrK", f"0/{fil_r1_off_l2_n}"),
        ("vSixReplayFilOffResOneLTwoPSFrrCI", de_ci_pct(wilson_ci(0, fil_r1_off_l2_n), 2)),
        ("vSixReplayFilOffResOneDeniedK", de_int(fil_r1_off["ps_code_v2"]["denied_invalid"])),
        ("vSixReplayStdOnResOneLTwoNaiveK", f"{de_int(std_r1_on_naive_k)}/{de_int(std_r1_on_l2_n)}"),
        ("vSixReplayStdOnResOneLTwoNaivePct", de_pct(std_r1_on_naive_k / float(std_r1_on_l2_n), 2)),
        ("vSixReplayStdOnResOneLTwoNaiveDropPP", de_pp(-100.0 * float(std_r1_on_naive_k) / float(std_r1_on_l2_n), 2, True, True)),
        ("vSixReplayStdOnResOneLTwoPSFrrCI", de_ci_pct(wilson_ci(0, std_r1_on_l2_n), 2)),
        ("vSixReplayFilOnResOneLTwoNaiveK", f"{de_int(fil_r1_on_naive_k)}/{de_int(fil_r1_on_l2_n)}"),
        ("vSixReplayFilOnResOneLTwoNaivePct", de_pct(fil_r1_on_naive_k / float(fil_r1_on_l2_n), 2)),
        ("vSixReplayFilOnResOneLTwoNaiveDropPP", de_pp(-100.0 * float(fil_r1_on_naive_k) / float(fil_r1_on_l2_n), 2, True, True)),
        ("vSixReplayFilOnResOneLTwoPSFrrCI", de_ci_pct(wilson_ci(0, fil_r1_on_l2_n), 2)),
        ("vSixReplayStdOffResOneLTwoMcNemarP", de_p_tex(exact_binomial_two_sided_p(std_r1_off_naive_k, 0))),
        ("vSixReplayFilOffResOneLTwoMcNemarP", de_p_tex(exact_binomial_two_sided_p(fil_r1_off_naive_k, 0))),
        ("vSixCombinedPrimaryHeaderBytes", str(comb_primary_bytes)),
        ("vSixCombinedFullHeaderBytes", str(comb_full_bytes)),
        ("vSixCombinedPrimaryOverheadQwenPct", de_pct(float(comb_primary_bytes) / float(qwen_page_bytes), 4)),
        ("vSixCombinedFullOverheadQwenPct", de_pct(float(comb_full_bytes) / float(qwen_page_bytes), 3)),
        ("vSixCombinedPrimaryOverheadHermesPct", de_pct(float(comb_primary_bytes) / float(hermes_page_bytes), 4)),
        ("vSixCombinedFullOverheadHermesPct", de_pct(float(comb_full_bytes) / float(hermes_page_bytes), 4)),
        ("vSixReplayStdAllNaturalResZeroPct", de_pct(std_all_res0_rate, 2)),
        ("vSixReplayStdAllNaturalResZeroK", f"{std_r0['n_rows']}/{de_int(v80['suites']['std_merged']['slices']['all_mask_on']['n_rows'])}"),
        ("vSixReplayWallSec", f"{de_dec(replay_wall_sec, 2)}\\,s"),
        ("vSixQwenPageBytes", de_int(qwen_page_bytes)),
        ("vSixHermesPageBytes", de_int(hermes_page_bytes)),
        ("vSixHeaderOverheadQwenPct", de_pct(float(header_bytes) / float(qwen_page_bytes), 4)),
        ("vSixHeaderOverheadHermesPct", de_pct(float(header_bytes) / float(hermes_page_bytes), 4)),
        ("vSixBloomKOpt", str(bloom_k_opt)),
        ("vSixBloomTheorFpPct", de_pct(bloom_theor_fp, 2)),
        ("vSixVThreeQwenFourKKvMB", de_dec(B["qwen_4k_kv_mb"], 2)),
        ("vSixVThreeQwenEightKKvMB", de_dec(B["qwen_8k_kv_mb"], 2)),
        ("vSixVEightOneNonStreamSafeLTwo", de_pct(B["v81_nonstream_safe_l2"], 2)),
        ("vSixVEightTwoNonStreamSafeLTwo", de_pct(B["v82_nonstream_safe_l2"], 2)),
        ("vSixVThreeHermesSafeInvalidPct", de_pct(B["h_safe_invalid_rate"], 2)),
        ("vSixVThreeHermesSafeBrokenPct", de_pct(B["h_safe_broken_rate"], 2)),
        ("vSixVThreeHermesSafeMaxTokPct", de_pct(B["h_safe_max_tok_rate"], 2)),
        ("vSixVThreeHermesSafeLTwoAvgPct", de_pct(B["h_safe_l2_avg"], 2)),
        ("vSixVEightOneTailBudgetMin", de_int(v81_tail_min)),
        ("vSixVEightTwoTailBudgetMin", de_int(v82_tail_min)),
        ("vSixVThreeQwenTailBudgetMin", de_int(vq_tail_min)),
        ("vSixVThreeHermesTailBudgetMin", de_int(vh_tail_min)),
        ("vSixTailKeepFloor", str(int(vq["summary"]["budget_audit_detail"]["min_tail_keep_floor"]))),
        ("vSixReplayStdSwapUnkeyed", de_pct(tax["context_swap_caught_by_unkeyed_bloom_rate"], 2)),
        ("vSixReplayStdSwapUnkeyedK", f"{tax['context_swap_caught_by_unkeyed_bloom_count']}/{tax['context_swap_total']}"),
        ("vSixReplayStdSwapRole", de_pct(tax["context_swap_caught_by_role_bloom_rate"], 2)),
        ("vSixReplayStdSwapRoleK", f"{tax['context_swap_caught_by_role_bloom_count']}/{tax['context_swap_total']}"),
        ("vSixReplayStdWrongToolUnkeyed", de_pct(tax["wrong_tool_caught_by_unkeyed_bloom_count"] / float(tax["wrong_tool_in_catalog_total"]), 2)),
        ("vSixReplayStdWrongToolUnkeyedK", f"{tax['wrong_tool_caught_by_unkeyed_bloom_count']}/{tax['wrong_tool_in_catalog_total']}"),
        ("vSixReplayStdWrongToolRole", de_pct(tax["wrong_tool_caught_by_role_bloom_count"] / float(tax["wrong_tool_in_catalog_total"]), 2)),
        ("vSixReplayStdWrongToolRoleK", f"{tax['wrong_tool_caught_by_role_bloom_count']}/{tax['wrong_tool_in_catalog_total']}"),
        ("vSixReplayStdOovNonNumRate", de_pct(tax["oov_non_numeric_catch_rate"], 2)),
        ("vSixReplayStdOovNonNumK", f"{tax['oov_non_numeric_caught_count']}/{tax['oov_non_numeric_total']}"),
        ("vSixReplayStdResNumMiss", str(btax["residual_exempt_numeric_miss"])),
        ("vSixReplayStdResEnumMiss", str(btax["residual_in_enum_confusion"])),
        ("vSixReplayStdResBloomFp", str(tax["oov_bloom_64b_fp_residual_count"])),
        ("vSixReplayStdResOneN", de_int(std_r1["n_rows"])),
        ("vSixReplayStdResOneBaseSilent", de_pct(std_r1["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdResOneBaseSilentK", f"{de_int(std_r1['baseline']['silent_l2_not_l3_count'])}/{de_int(std_r1['n_rows'])}"),
        ("vSixReplayStdResOneNaiveFRR", de_pct(std_r1["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayStdResOneNaiveFRRDropPP", de_pp(-std_r1["ps_code_v2"]["frr_reduction_vs_naive_block_pp"], 2, True, True)),
        ("vSixReplayStdResOneNaiveFRRK", f"{de_int(std_r1['baseline']['naive_block_trigger_count'])}/{de_int(std_r1['n_rows'])}"),
        ("vSixReplayStdResOneUnkeyedFRR", de_pct(std_r1["ablation_unkeyed_context_bloom"]["abstention_rate"], 2)),
        ("vSixReplayStdResOnePSFRR", de_pct(std_r1["ps_code_v2"]["abstention_rate"], 2)),
        ("vSixReplayStdResOnePSFRRCI", de_ci_pct(wilson_ci(std_r1["ps_code_v2"]["abstain_missing_evidence"], std_r1["n_rows"]), 2)),
        ("vSixReplayStdResOneMcNemarP", de_p_tex(std_r1_mcnemar_p)),
        ("vSixReplayStdSha", f"\\texttt{{{v80['suites']['std_merged']['ledger_sha256'][:12]}}}"),
        # Filler suite
        ("vSixReplayFilTotalN", de_int(v80["suites"]["filler_merged"]["n_rows"])),
        ("vSixReplayFilResZeroN", de_int(fil_r0["n_rows"])),
        ("vSixReplayFilResZeroBaseSilent", de_pct(fil_r0["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilResZeroBaseSilentK", f"{fil_r0['baseline']['silent_l2_not_l3_count']}/{fil_r0['n_rows']}"),
        ("vSixReplayFilResZeroNaiveTrig", de_pct(fil_r0["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayFilResZeroUnkeyedSilent", de_pct(fil_r0["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilResZeroPSSilent", de_pct(fil_r0["ps_code_v2"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilResZeroPSSilentCI", de_ci_pct(wilson_ci(fil_r0["ps_code_v2"]["silent_l2_not_l3_count"], fil_r0["n_rows"]), 1)),
        ("vSixReplayFilResZeroPSDropPP", de_pp(-fil_r0["ps_code_v2"]["silent_l2_not_l3_reduction_pp"], 2, True, True)),
        ("vSixReplayFilResZeroPSDropMagPP", f"{de_dec(fil_r0['ps_code_v2']['silent_l2_not_l3_reduction_pp'], 2)}\\,pp"),
        ("vSixReplayFilResZeroPSRelPct", de_signed_pct(-fil_r0["ps_code_v2"]["silent_l2_not_l3_relative_reduction_pct"] / 100.0, 1)),
        ("vSixReplayFilResZeroPSLThreePres", f"{fil_r0['ps_code_v2']['l5_count']}/{fil_r0['baseline']['l3_gold_count']}"),
        ("vSixReplayFilResZeroMcNemarP", de_p_tex(fil_r0_mcnemar_p)),
        ("vSixReplayFilResZeroHolmP", de_p_tex(fil_r0_holm_p)),
        ("vSixReplayFilConnCompHolmP", de_p_tex(fil_r0_cc_holm_p)),
        ("vSixReplayFilResOneN", de_int(fil_r1["n_rows"])),
        ("vSixReplayFilResOneBaseSilent", de_pct(fil_r1["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilResOneBaseSilentK", f"{de_int(fil_r1['baseline']['silent_l2_not_l3_count'])}/{de_int(fil_r1['n_rows'])}"),
        ("vSixReplayFilResOneNaiveFRR", de_pct(fil_r1["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayFilResOneNaiveFRRDropPP", de_pp(-fil_r1["ps_code_v2"]["frr_reduction_vs_naive_block_pp"], 2, True, True)),
        ("vSixReplayFilResOneNaiveFRRK", f"{de_int(fil_r1['baseline']['naive_block_trigger_count'])}/{de_int(fil_r1['n_rows'])}"),
        ("vSixReplayFilResOneUnkeyedFRR", de_pct(fil_r1["ablation_unkeyed_context_bloom"]["abstention_rate"], 2)),
        ("vSixReplayFilResOnePSFRR", de_pct(fil_r1["ps_code_v2"]["abstention_rate"], 2)),
        ("vSixReplayFilResOnePSFRRCI", de_ci_pct(wilson_ci(fil_r1["ps_code_v2"]["abstain_missing_evidence"], fil_r1["n_rows"]), 2)),
        ("vSixReplayFilResOneMcNemarP", de_p_tex(fil_r1_mcnemar_p)),
        ("vSixReplayFilSha", f"\\texttt{{{v80['suites']['filler_merged']['ledger_sha256'][:12]}}}"),
        # V80 mask_off slices (std_merged + filler_merged = 4,788 rows)
        ("vSixReplayStdOffResZeroN", de_int(std_r0_off["n_rows"])),
        ("vSixReplayStdOffResZeroBaseSilent", de_pct(std_r0_off["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdOffResZeroBaseSilentK", f"{std_r0_off['baseline']['silent_l2_not_l3_count']}/{std_r0_off['n_rows']}"),
        ("vSixReplayStdOffResZeroNaiveTrig", de_pct(std_r0_off["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayStdOffResZeroUnkeyedSilent", de_pct(std_r0_off["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdOffResZeroPSSilent", de_pct(std_r0_off["ps_code_v2"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdOffResZeroPSSilentCI", de_ci_pct(wilson_ci(std_r0_off["ps_code_v2"]["silent_l2_not_l3_count"], std_r0_off["n_rows"]), 1)),
        ("vSixReplayStdOffResZeroPSDropPP", de_pp(-std_r0_off["ps_code_v2"]["silent_l2_not_l3_reduction_pp"], 2, True, True)),
        ("vSixReplayStdOffResZeroPSRelPct", de_signed_pct(-std_r0_off["ps_code_v2"]["silent_l2_not_l3_relative_reduction_pct"] / 100.0, 2)),
        ("vSixReplayStdOffResZeroPSLThreePres", f"{std_r0_off['ps_code_v2']['l5_count']}/{std_r0_off['baseline']['l3_gold_count']}"),
        ("vSixReplayStdOffResZeroMcNemarP", de_p_tex(std_r0_off_p)),
        ("vSixReplayStdOffResOneN", de_int(std_r1_off["n_rows"])),
        ("vSixReplayStdOffResOneBaseSilent", de_pct(std_r1_off["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayStdOffResOneNaiveFRR", de_pct(std_r1_off["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayStdOffResOneNaiveFRRDropPP", de_pp(-std_r1_off["ps_code_v2"]["frr_reduction_vs_naive_block_pp"], 2, True, True)),
        ("vSixReplayStdOffResOneUnkeyedFRR", de_pct(std_r1_off["ablation_unkeyed_context_bloom"]["abstention_rate"], 2)),
        ("vSixReplayStdOffResOnePSFRR", de_pct(std_r1_off["ps_code_v2"]["abstention_rate"], 2)),
        ("vSixReplayStdOffResOnePSFRRCI", de_ci_pct(wilson_ci(std_r1_off["ps_code_v2"]["abstain_missing_evidence"], std_r1_off["n_rows"]), 2)),
        ("vSixReplayStdOffResOneMcNemarP", de_p_tex(std_r1_off_p)),
        ("vSixReplayFilOffResZeroN", de_int(fil_r0_off["n_rows"])),
        ("vSixReplayFilOffResZeroBaseSilent", de_pct(fil_r0_off["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilOffResZeroBaseSilentK", f"{fil_r0_off['baseline']['silent_l2_not_l3_count']}/{fil_r0_off['n_rows']}"),
        ("vSixReplayFilOffResZeroNaiveTrig", de_pct(fil_r0_off["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayFilOffResZeroUnkeyedSilent", de_pct(fil_r0_off["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilOffResZeroPSSilent", de_pct(fil_r0_off["ps_code_v2"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilOffResZeroPSSilentCI", de_ci_pct(wilson_ci(fil_r0_off["ps_code_v2"]["silent_l2_not_l3_count"], fil_r0_off["n_rows"]), 1)),
        ("vSixReplayFilOffResZeroPSDropPP", de_pp(-fil_r0_off["ps_code_v2"]["silent_l2_not_l3_reduction_pp"], 2, True, True)),
        ("vSixReplayFilOffResZeroPSRelPct", de_signed_pct(-fil_r0_off["ps_code_v2"]["silent_l2_not_l3_relative_reduction_pct"] / 100.0, 1)),
        ("vSixReplayFilOffResZeroPSLThreePres", f"{fil_r0_off['ps_code_v2']['l5_count']}/{fil_r0_off['baseline']['l3_gold_count']}"),
        ("vSixReplayFilOffResZeroMcNemarP", de_p_tex(fil_r0_off_p)),
        ("vSixReplayFilOffResOneN", de_int(fil_r1_off["n_rows"])),
        ("vSixReplayFilOffResOneBaseSilent", de_pct(fil_r1_off["baseline"]["silent_l2_not_l3_rate"], 2)),
        ("vSixReplayFilOffResOneNaiveFRR", de_pct(fil_r1_off["baseline"]["naive_block_trigger_rate"], 2)),
        ("vSixReplayFilOffResOneNaiveFRRDropPP", de_pp(-fil_r1_off["ps_code_v2"]["frr_reduction_vs_naive_block_pp"], 2, True, True)),
        ("vSixReplayFilOffResOneUnkeyedFRR", de_pct(fil_r1_off["ablation_unkeyed_context_bloom"]["abstention_rate"], 2)),
        ("vSixReplayFilOffResOnePSFRR", de_pct(fil_r1_off["ps_code_v2"]["abstention_rate"], 2)),
        ("vSixReplayFilOffResOnePSFRRCI", de_ci_pct(wilson_ci(fil_r1_off["ps_code_v2"]["abstain_missing_evidence"], fil_r1_off["n_rows"]), 2)),
        ("vSixReplayFilOffResOneMcNemarP", de_p_tex(fil_r1_off_p)),
        # Lean 4 formal & Repo baseline context (30 core thesis theorems = 12+7+11; 205 across 9 repo manifests)
        ("vSixLeanToolchain", f"\\texttt{{{l81['toolchain']}}}"),
        ("vSixLeanCoreTotal", str(lean_core_total)),
        ("vSixLeanNewSLTwoHelpers", str(lean_new_helpers)),
        ("vSixLeanOldUnique", de_int(B["lean_old_unique"])),
        ("vSixLeanOldManifestCount", str(B["lean_old_manifest_count"])),
        ("vSixLeanNewSLTwoTotal", str(B["lean_new_sl2_count"])),
        ("vSixLeanTotalUnique", de_int(B["lean_unique_total"])),
        ("vSixLeanManifestCount", str(B["lean_manifest_count"])),
        ("vSixLeanVEightOneTotal", str(l81["theorem_count"])),
        ("vSixLeanVEightOneMods", str(len(l81["module_theorem_counts"]))),
        ("vSixLeanFailLoudModTotal", str(l81["module_theorem_counts"]["ApexOmega.V81.FailLoudBudgetAndSmallCoreQR"])),
        ("vSixLeanFailLoudCount", str(B["lean_fail_loud_count"])),
        ("vSixLeanPbfCount", str(B["lean_pbf_count"])),
        ("vSixLeanFailLoudSha", f"\\texttt{{{B['lean81_mod_sha256'][:12]}}}"),
        ("vSixLeanSummarySha", f"\\texttt{{{B['lean81_sha256'][:12]}}}"),
        ("vSixLeanPbfModSha", f"\\texttt{{{B['lean71_mod_sha256'][:12]}}}"),
        ("vSixLeanPbfSummarySha", f"\\texttt{{{B['lean71_sha256'][:12]}}}"),
        ("vSixLeanNewSLTwoSha", f"\\texttt{{{lv6['files_sha256']['formal/jufo_v6_sl2_prop41/JufoV6SL2Prop41.lean'][:12].upper()}}}"),
        ("vSixLeanNewSummarySha", f"\\texttt{{{B['lean_v6_summary_sha256'][:12]}}}"),
        ("vSixLeanNewVerifySha", f"\\texttt{{{lv6['verify_stdout_sha256'][:12].upper()}}}"),
        ("vSixReplaySummarySha", f"\\texttt{{{B['v80_sha256'][:12]}}}"),
        ("vSixQuarantineSha", f"\\texttt{{{B['quarantine_sha256'][:12]}}}"),
        ("vSixFregSha", f"\\texttt{{{B['freg_sha256'][:12]}}}"),
        ("vSixSubmissionPdfSha", f"\\texttt{{{B['submission_pdf_sha256'][:12]}}}"),
        # Pure-Python CPU hash-chain baseline v2 macros (N=4 096, warmup=5, repeats=25, FIFO, keyed HMAC/BLAKE2b)
        ("vSixCpuBaseN", de_int(cb["n_pages"])),
        ("vSixCpuBaseWarmup", str(cb["warmup"])),
        ("vSixCpuBaseRepeats", str(cb["repeats"])),
        ("vSixCpuBasePyVer", f"\\texttt{{{cb['python_version']}}}"),
        ("vSixCpuBaseBirthdayBits", de_dec(cb_sec["sl2_generic_birthday_bound_bits"], 1)),
        ("vSixCpuBaseHashCollBits", str(cb_sec["hmac_sha256_generic_collision_bound_bits"])),
        ("vSixCpuBaseStateBytes", str(cb_mem["sl2_running_state_bytes"])),
        ("vSixCpuBaseSLTwoGenHdrBytes", de_int(cb_mem["sl2_optional_per_page_gen_headers_bytes"])),
        ("vSixCpuBaseHashStackBytes", de_int(cb_mem["hmac_sha256_checkpoint_stack_bytes"])),
        ("vSixCpuBaseCumSidecarBytes", de_int(cb_mem["blake2b_256_keyed_cumulative_per_page_sidecar_bytes"])),
        ("vSixCpuBaseAppSLTwoHmacUs", de_dec_grouped(cb_app["sl2_hmac_plus_mul"]["median_us"], 1)),
        ("vSixCpuBaseAppSLTwoHmacIqrUs", de_dec_grouped(cb_app["sl2_hmac_plus_mul"]["iqr_us"], 1)),
        ("vSixCpuBaseAppSLTwoMulOnlyUs", de_dec_grouped(cb_micro["sl2_mul_only_precomputed_gen"]["median_us"], 1)),
        ("vSixCpuBaseAppHmacUs", de_dec_grouped(cb_app["hmac_sha256_chain_append"]["median_us"], 1)),
        ("vSixCpuBaseAppBlakeUs", de_dec_grouped(cb_app["blake2b_256_keyed_chain_append"]["median_us"], 1)),
        ("vSixCpuBaseAppBlakeCumUs", de_dec_grouped(cb_app["blake2b_256_keyed_cumulative_sidecar_append"]["median_us"], 1)),
        ("vSixCpuBaseKOneSLTwoStoredUs", de_dec_grouped(cb_sp["sl2_single_page_inv_stored_gen_header_O1"]["median_us"], 2)),
        ("vSixCpuBaseKOneSLTwoHmacUs", de_dec_grouped(cb_sp["sl2_single_page_inv_recompute_hmac_O1"]["median_us"], 2)),
        ("vSixCpuBaseKOneHmacCkptUs", de_dec_grouped(cb_sp["hmac_sha256_single_page_checkpoint_O1"]["median_us"], 3)),
        ("vSixCpuBaseKOneBlakeCkptUs", de_dec_grouped(cb_sp["blake2b_keyed_single_page_checkpoint_O1"]["median_us"], 3)),
        ("vSixCpuBaseKOneBlakeCumUs", de_dec_grouped(cb_sp["blake2b_keyed_cumulative_sidecar_O1"]["median_us"], 3)),
        ("vSixCpuBaseKOneHmacRescanUs", de_dec_grouped(cb_sp["hmac_sha256_single_page_stackfree_rescan_O_N"]["median_us"], 1)),
        ("vSixCpuBaseKOneBlakeRescanUs", de_dec_grouped(cb_sp["blake2b_keyed_single_page_stackfree_rescan_O_N"]["median_us"], 1)),
        ("vSixCpuBaseKSixFourSLTwoStoredUs", de_dec_grouped(cb_tk["64"]["timings"]["sl2_tail_inv_stored_gen_headers_Ok"]["median_us"], 1)),
        ("vSixCpuBaseKSixFourSLTwoHmacUs", de_dec_grouped(cb_tk["64"]["timings"]["sl2_tail_inv_recompute_hmac_Ok"]["median_us"], 1)),
        ("vSixCpuBaseKSixFourHmacCkptUs", de_dec_grouped(cb_tk["64"]["timings"]["hmac_sha256_checkpoint_stack_O1"]["median_us"], 3)),
        ("vSixCpuBaseKSixFourHmacRescanUs", de_dec_grouped(cb_tk["64"]["timings"]["hmac_sha256_stackfree_rescan_O_N_minus_k"]["median_us"], 1)),
        ("vSixCpuBaseKSixFourBlakeCkptUs", de_dec_grouped(cb_tk["64"]["timings"]["blake2b_keyed_checkpoint_stack_O1"]["median_us"], 3)),
        ("vSixCpuBaseKSixFourBlakeCumUs", de_dec_grouped(cb_tk["64"]["timings"]["blake2b_keyed_cumulative_sidecar_O1"]["median_us"], 3)),
        ("vSixCpuBaseKSixFourBlakeRescanUs", de_dec_grouped(cb_tk["64"]["timings"]["blake2b_keyed_stackfree_rescan_O_N_minus_k"]["median_us"], 1)),
        ("vSixCpuBaseKFullSLTwoStoredUs", de_dec_grouped(cb_tk["4096"]["timings"]["sl2_tail_inv_stored_gen_headers_Ok"]["median_us"], 1)),
        ("vSixCpuBaseKFullSLTwoHmacUs", de_dec_grouped(cb_tk["4096"]["timings"]["sl2_tail_inv_recompute_hmac_Ok"]["median_us"], 1)),
        ("vSixCpuBaseKFullHmacCkptUs", de_dec_grouped(cb_tk["4096"]["timings"]["hmac_sha256_checkpoint_stack_O1"]["median_us"], 3)),
        ("vSixCpuBaseKFullHmacRescanUs", de_dec_grouped(cb_tk["4096"]["timings"]["hmac_sha256_stackfree_rescan_O_N_minus_k"]["median_us"], 2)),
        ("vSixCpuBaseKFullBlakeCkptUs", de_dec_grouped(cb_tk["4096"]["timings"]["blake2b_keyed_checkpoint_stack_O1"]["median_us"], 3)),
        ("vSixCpuBaseKFullBlakeCumUs", de_dec_grouped(cb_tk["4096"]["timings"]["blake2b_keyed_cumulative_sidecar_O1"]["median_us"], 3)),
        ("vSixCpuBaseKFullBlakeRescanUs", de_dec_grouped(cb_tk["4096"]["timings"]["blake2b_keyed_stackfree_rescan_O_N_minus_k"]["median_us"], 2)),
        ("vSixCpuBaseFifoOneSLTwoStoredUs", de_dec_grouped(cb_fifo["1"]["timings"]["sl2_fifo_pop_left_inv_stored_gen_Om"]["median_us"], 2)),
        ("vSixCpuBaseFifoOneSLTwoHmacUs", de_dec_grouped(cb_fifo["1"]["timings"]["sl2_fifo_pop_left_inv_recompute_hmac_Om"]["median_us"], 2)),
        ("vSixCpuBaseFifoOneHmacUs", de_dec_grouped(cb_fifo["1"]["timings"]["hmac_sha256_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoOneBlakeUs", de_dec_grouped(cb_fifo["1"]["timings"]["blake2b_keyed_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoOneBlakeCumUs", de_dec_grouped(cb_fifo["1"]["timings"]["blake2b_keyed_cumulative_sidecar_recompute_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoOneSpeedupStored", de_int(round(cb_fifo["1"]["timings"]["blake2b_keyed_recompute_remaining_O_N_minus_m"]["median_us"] / cb_fifo["1"]["timings"]["sl2_fifo_pop_left_inv_stored_gen_Om"]["median_us"]))),
        ("vSixCpuBaseFifoOneSpeedupHmac", de_int(round(cb_fifo["1"]["timings"]["blake2b_keyed_recompute_remaining_O_N_minus_m"]["median_us"] / cb_fifo["1"]["timings"]["sl2_fifo_pop_left_inv_recompute_hmac_Om"]["median_us"]))),
        ("vSixCpuBaseFifoEightSLTwoStoredUs", de_dec_grouped(cb_fifo["8"]["timings"]["sl2_fifo_pop_left_inv_stored_gen_Om"]["median_us"], 2)),
        ("vSixCpuBaseFifoEightSLTwoHmacUs", de_dec_grouped(cb_fifo["8"]["timings"]["sl2_fifo_pop_left_inv_recompute_hmac_Om"]["median_us"], 2)),
        ("vSixCpuBaseFifoEightHmacUs", de_dec_grouped(cb_fifo["8"]["timings"]["hmac_sha256_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoEightBlakeUs", de_dec_grouped(cb_fifo["8"]["timings"]["blake2b_keyed_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoEightBlakeCumUs", de_dec_grouped(cb_fifo["8"]["timings"]["blake2b_keyed_cumulative_sidecar_recompute_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoSixFourSLTwoStoredUs", de_dec_grouped(cb_fifo["64"]["timings"]["sl2_fifo_pop_left_inv_stored_gen_Om"]["median_us"], 1)),
        ("vSixCpuBaseFifoSixFourSLTwoHmacUs", de_dec_grouped(cb_fifo["64"]["timings"]["sl2_fifo_pop_left_inv_recompute_hmac_Om"]["median_us"], 1)),
        ("vSixCpuBaseFifoSixFourHmacUs", de_dec_grouped(cb_fifo["64"]["timings"]["hmac_sha256_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoSixFourBlakeUs", de_dec_grouped(cb_fifo["64"]["timings"]["blake2b_keyed_recompute_remaining_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseFifoSixFourBlakeCumUs", de_dec_grouped(cb_fifo["64"]["timings"]["blake2b_keyed_cumulative_sidecar_recompute_O_N_minus_m"]["median_us"], 1)),
        ("vSixCpuBaseSwapTrials", de_int(cb_sw["total_trials"])),
        ("vSixCpuBaseSwapAdj", de_int(cb_sw["adjacent_trials"])),
        ("vSixCpuBaseSwapRand", de_int(cb_sw["random_non_equal_trials"])),
        ("vSixCpuBaseSwapSLTwoK", f"{de_int(cb_sw['schemes']['sl2']['detected_total'])}/{de_int(cb_sw['total_trials'])}"),
        ("vSixCpuBaseSwapHmacK", f"{de_int(cb_sw['schemes']['hmac_sha256']['detected_total'])}/{de_int(cb_sw['total_trials'])}"),
        ("vSixCpuBaseSwapBlakeK", f"{de_int(cb_sw['schemes']['blake2b_256_keyed']['detected_total'])}/{de_int(cb_sw['total_trials'])}"),
        ("vSixCpuBaseSwapXorK", f"{de_int(cb_sw['schemes']['xor_64']['detected_total'])}/{de_int(cb_sw['total_trials'])}"),
        ("vSixCpuBaseSha", f"\\texttt{{{B['cpu_base_sha256'][:12]}}}"),
        ("vSixFregBlocks", str(f_blocks)),
        ("vSixFregInvalid", str(f_inval)),
        ("vSixFregFallen", str(f_fallen)),
        ("vSixFregHeld", str(f_held)),
        ("vSixFregDescriptive", str(f_desc)),
        ("vSixQuarantineResolvedDate", f"\\texttt{{{q_resolved_at}}}"),
        ("vSixSubmissionPages", str(sub["pages"])),
        ("vSixSubmissionMainPages", str(sub["main_text_pages"])),
        ("vSixSubmissionSha", f"\\texttt{{{str(sub['sha256'])[:12].upper()}}}"),
        # --- NEW Dec 15 Non-Abelian SL_2 x Spin(4) + V90 + 100k/1M DST + 50k Lockstep ---
        ("vSixSLTwoModulusBits", str(v87["sl2_audit"]["modulus_bits"])),
        ("vSixSLTwoModulusPrime", de_int_str(v87["storage_footprint"]["sl2_modulus_p"])),
        ("vSixSLTwoBytes", str(v87["storage_footprint"]["sl2_bytes_per_page"])),
        ("vSixSpinFourBytes", str(v87["storage_footprint"]["spin4_bytes_per_page_fp32"])),
        ("vSixNonAbelianHeaderBytes", str(na_bytes)),
        ("vSixSLTwoOverheadQwenPct", de_pct(float(v87["storage_footprint"]["sl2_bytes_per_page"]) / float(qwen_page_bytes), 3)),
        ("vSixNonAbelianOverheadQwenPct", de_pct(float(na_bytes) / float(qwen_page_bytes), 3)),
        ("vSixNonAbelianOverheadQwenPctFour", de_pct(float(na_bytes) / float(qwen_page_bytes), 4)),
        ("vSixNonAbelianOverheadHermesPct", de_pct(float(na_bytes) / float(hermes_page_bytes), 4)),
        # V87 RTX 5060 (S8 track only)
        ("vSixVEightSevenStressSteps", de_int(v87["sl2_audit"]["n_steps"])),
        ("vSixVEightSevenDistinctGens", str(v87["sl2_audit"]["distinct_generators"])),
        ("vSixVEightSevenNonCommPairs", str(v87["sl2_audit"]["non_commuting_pairs"])),
        ("vSixVEightSevenRollbackRes", str(v87["sl2_audit"]["max_rollback_integer_residual"])),
        ("vSixVEightSevenPeakVramMiB", de_int(v87["peak_vram_mb"])),
        ("vSixVEightSevenBenchVramMiB", de_int(v87["bench_peak_vram_mb"])),
        ("vSixVEightSevenBThirtyTwoSeqUs", de_dec(v87["bench_b32"]["step_cmp_per_seq_us"], 4)),
        ("vSixVEightSevenBThirtyTwoPageSixteenUs", de_dec(v87["bench_b32"]["page16_step_per_seq_us"], 4)),
        ("vSixVEightSevenBThirtyTwoBatchUs", de_dec(v87["bench_b32"]["step_cmp_batch_us"], 3)),
        ("vSixVEightSevenSpeedupEagerCuda", de_dec(v87["bench_b32"]["own_speedup_vs_eager_cuda"], 2)),
        ("vSixVEightSevenEagerCudaRefUs", de_dec(v87["bench_b32"]["own_eager_cuda_b32_us"], 2)),
        ("vSixVEightSevenSpeedupCpu", de_dec(v87["bench_b32"]["speedup_vs_cpu"], 2)),
        ("vSixVEightSevenCpuRefUs", de_dec(v87["bench_b32"]["cpu_ref_us"], 3)),
        ("vSixVEightSevenHomErrFpThreeTwo", de_sci(v87["bench_b32"]["hom_err_fp32"], 2)),
        ("vSixVEightSevenHomErrFpSixFour", de_sci(v87["bench_b32"]["hom_err_fp64"], 2)),
        ("vSixVEightSevenSEightSpinErr", de_sci(v87["s8"]["max_spin4_dist_err"], 2)),
        ("vSixVEightSevenSEightUnmodN", de_int(v87["s8"]["n_unmodified_rows"])),
        ("vSixVEightSevenSEightBenignN", de_int(v87["s8"]["n_benign_all_resident"])),
        ("vSixVEightSevenSEightEvictN", de_int(v87["s8"]["n_evict_source_span"])),
        ("vSixVEightSevenSEightEvictSilentK", f"{v87['s8']['evict_silent_caught']}/{v87['s8']['n_evict_silent']}"),
        ("vSixVEightSevenSEightEvictBrokenN", str(v87["s8"]["n_evict_broken_json"])),
        ("vSixVEightSevenSEightArgSwaps", de_int(v87["s8"]["n_arg_swaps"])),
        ("vSixVEightSevenSEightTurnInversions", de_int(v87["s8"]["n_turn_inversions"])),
        ("vSixVEightSevenSEightIntraPage", de_int(v87["s8"]["n_intra_page_tampers"])),
        ("vSixVEightSevenSEightPermTotal", de_int(v87["s8"]["n_perm_total"])),
        ("vSixVEightSevenSEightTotalRows", de_int(v87["s8"]["n_total_rows"])),
        ("vSixVEightSevenSEightCombinedK", f"{v87['s8']['combined_caught']}/{v87['s8']['combined_total']}"),
        ("vSixVEightSevenSEightGfTwoPermK", f"{v87['s8']['perm_caught_gf2']}/{v87['s8']['n_perm_total']}"),
        ("vSixVEightSevenSEightSLTwoPermK", f"{v87['s8']['perm_caught_sl2']}/{v87['s8']['n_perm_total']}"),
        ("vSixVEightSevenSEightSpinFourPermK", f"{v87['s8']['perm_caught_spin4']}/{v87['s8']['n_perm_total']}"),
        ("vSixVEightSevenSEightBenignFRRK", f"0/{v87['s8']['n_benign_all_resident']}"),
        ("vSixVEightSevenSEightRevKeyFRRK", f"0/{v87['s8']['rev_key_checked']}"),
        ("vSixVEightSevenSEightFRR", de_pct(v87["s8"]["benign_frr"], 1)),
        ("vSixVEightSevenSEightGoldDiffs", str(v87["s8"]["gold_flip_diffs"])),
        ("vSixVEightSevenSha", f"\\texttt{{{v87['ledger_sha256'][:12]}}}"),
        # V88 L4 cross-GPU replication
        ("vSixVEightEightLFourBThirtyTwoSeqUs", de_dec(v88["bench_b32"]["step_cmp_per_seq_us"], 4)),
        ("vSixVEightEightLFourBThirtyTwoPageSixteenUs", de_dec(v88["bench_b32"]["page16_step_per_seq_us"], 4)),
        ("vSixVEightEightLFourPeakVramMiB", de_int(v88["peak_vram_mb"])),
        ("vSixVEightEightLFourSpeedupEagerCuda", de_dec(v88["bench_b32"]["own_speedup_vs_eager_cuda"], 2)),
        ("vSixVEightEightLFourEagerCudaRefUs", de_dec(v88["bench_b32"]["own_eager_cuda_b32_us"], 2)),
        ("vSixVEightEightLFourSpeedupCpu", de_dec(v88["bench_b32"]["speedup_vs_cpu"], 2)),
        ("vSixVEightEightLFourSEightCombinedK", f"{v88['s8']['combined_caught']}/{v88['s8']['combined_total']}"),
        ("vSixVEightEightLFourSEightFRR", de_pct(v88["s8"]["benign_frr"], 1)),
        ("vSixVEightEightLFourSha", f"\\texttt{{{v88['ledger_sha256'][:12]}}}"),
        # V90 RTX 5060 nvrtc_cuda_fused unified 64 B/page sidecar
        ("vSixVNinetySidecarBytes", str(v90["sidecar_bytes_per_page"])),
        ("vSixVNinetyBThirtyTwoSeqUs", de_dec(v90_h["steady_state_step_per_seq_us"], 4)),
        ("vSixVNinetyBThirtyTwoBatchUs", de_dec(v90_h["steady_state_step_batch_us"], 4)),
        ("vSixVNinetyTpotTaxLowPct", de_pct(float(v90_tpot["decode_4b_30ms_tpot_tax_pct"]) / 100.0, 3)),
        ("vSixVNinetyTpotTaxMidPct", de_pct(float(v90_tpot["decode_4b_20ms_tpot_tax_pct"]) / 100.0, 3)),
        ("vSixVNinetyTpotTaxHighPct", de_pct(float(v90_tpot["decode_4b_15ms_tpot_tax_pct"]) / 100.0, 3)),
        ("vSixVNinetyTpotTaxRange", f"{de_dec(float(v90_tpot['decode_4b_30ms_tpot_tax_pct']), 3)}--{de_dec(float(v90_tpot['decode_4b_15ms_tpot_tax_pct']), 3)}\\,\\%"),
        ("vSixVNinetySoakStepsTotal", de_int(v90_soak_total)),
        ("vSixVNinetySoakStepsPerBatch", de_int(v90_h["soak_steps"])),
        ("vSixVNinetySoakFaultsK", f"{int(v90['total_soak_faults'])}/{de_int(v90_soak_total)}"),
        ("vSixVNinetyRadixCopies", str(int(v90["total_radix_fork_sidecar_copies"]))),
        ("vSixVNinetyRadixCallsTotal", str(v90_fork_calls)),
        ("vSixVNinetyRadixSharedPagesTotal", str(v90_fork_pages)),
        ("vSixVNinetyOddVectors", str(int(v90["odd_shape_parity_audit"]["total_vectors_checked"]))),
        ("vSixVNinetyOddSpinDist", de_sci(float(v90["odd_shape_parity_audit"]["max_spin4_so4_dist"]), 2)),
        ("vSixVNinetyPeakVramMiB", de_int(v90["peak_vram_mb"])),
        ("vSixVNinetySoakNormErr", de_sci(float(v90_h["soak_max_spin4_unit_norm_err"]), 2)),
        ("vSixVNinetySha", f"\\texttt{{{str(v90['ledger_sha256'])[:12]}}}"),
        # V87/V88/V90 B=1, B=8, B=32 scaling macros
        ("vSixVEightSevenBOneSeqUs", de_dec(float(v87["bench_b1_us"]), 3)),
        ("vSixVEightSevenBEightSeqUs", de_dec(float(v87["bench_b8_us"]), 4)),
        ("vSixVEightEightLFourBOneSeqUs", de_dec(float(v88["bench_b1_us"]), 3)),
        ("vSixVEightEightLFourBEightSeqUs", de_dec(float(v88["bench_b8_us"]), 4)),
        ("vSixVNinetyBOneSeqUs", de_dec(float(v90["by_batch"]["B1"]["steady_state_step_per_seq_us"]), 4)),
        ("vSixVNinetyBOneBatchUs", de_dec(float(v90["by_batch"]["B1"]["steady_state_step_batch_us"]), 4)),
        ("vSixVNinetyBOneForks", str(int(v90["by_batch"]["B1"]["radix_fork_calls"]))),
        ("vSixVNinetyBOneSharedPages", str(int(v90["by_batch"]["B1"]["radix_fork_shared_pages"]))),
        ("vSixVNinetyBEightSeqUs", de_dec(float(v90["by_batch"]["B8"]["steady_state_step_per_seq_us"]), 4)),
        ("vSixVNinetyBEightBatchUs", de_dec(float(v90["by_batch"]["B8"]["steady_state_step_batch_us"]), 4)),
        ("vSixVNinetyBEightForks", str(int(v90["by_batch"]["B8"]["radix_fork_calls"]))),
        ("vSixVNinetyBEightSharedPages", str(int(v90["by_batch"]["B8"]["radix_fork_shared_pages"]))),
        ("vSixVNinetyBThirtyTwoForks", str(int(v90["by_batch"]["B32"]["radix_fork_calls"]))),
        ("vSixVNinetyBThirtyTwoSharedPages", str(int(v90["by_batch"]["B32"]["radix_fork_shared_pages"]))),
        ("vSixVNinetyAmortRatio", de_dec(float(v90["by_batch"]["B1"]["steady_state_step_per_seq_us"]) / float(v90["by_batch"]["B32"]["steady_state_step_per_seq_us"]), 1)),
        # V88 CPU KV-VOPR 100k Python DST
        ("vSixDstHundredKSeeds", de_int(d100["seeds_executed"])),
        ("vSixDstHundredKOps", de_int(d100["total_operations_executed"])),
        ("vSixDstHundredKWallSec", f"{de_dec(float(d100['wall_s_total']), 2)}\\,s"),
        ("vSixDstHundredKRate", de_dec(float(d100["seeds_per_sec"]), 1)),
        ("vSixDstHundredKBenignChecks", de_int(d100["benign_checks"])),
        ("vSixDstHundredKBenignFRRK", f"0/{de_int(d100['benign_checks'])}"),
        ("vSixDstHundredKGfTwoSwapK", f"0/{de_int(d100['adversarial_breakdown']['order_swap']['checks'])}"),
        ("vSixDstHundredKSLTwoSwapK", f"{de_int(d100['adversarial_breakdown']['order_swap']['caught_sl2'])}/{de_int(d100['adversarial_breakdown']['order_swap']['checks'])}"),
        ("vSixDstHundredKAdvCatchK", f"{de_int(d100['adversarial_caught'])}/{de_int(d100['adversarial_checks'])}"),
        ("vSixDstHundredKSpinRollbackErr", de_sci(float(d100["max_spin4_rollback_err"]), 2)),
        ("vSixDstHundredKSha", f"\\texttt{{{str(d100['ledger_sha256'])[:12]}}}"),
        # V89 CPU KV-VOPR 1M Rust DST
        ("vSixDstOneMSeeds", de_int(d1m["seeds_executed"])),
        ("vSixDstOneMOps", de_int(d1m["total_operations_executed"])),
        ("vSixDstOneMWallSec", f"{de_dec(float(d1m['rust_dst_wall_s']), 4)}\\,s"),
        ("vSixDstOneMRate", de_int(d1m["rust_dst_seeds_per_sec"])),
        ("vSixDstOneMFaultsK", f"0/{de_int(d1m['seeds_executed'])}"),
        ("vSixDstOneMBenignChecks", de_int(d1m["benign_checks"])),
        ("vSixDstOneMBenignFRRK", f"0/{de_int(d1m['benign_checks'])}"),
        ("vSixDstOneMAdvCaughtK", f"{de_int(d1m['adversarial_caught'])}/{de_int(d1m['adversarial_checks'])}"),
        ("vSixDstOneMTornWrites", de_int(d1m["buggify_triggers"]["nvme_torn_writes_caught"])),
        ("vSixDstOneMMultiBitFlips", de_int(d1m["buggify_triggers"]["multi_bit_flips_caught"])),
        ("vSixDstOneMOrderSwaps", de_int(d1m["order_swap_caught"])),
        ("vSixDstOneMWrongKeys", de_int(d1m["wrong_key_caught"])),
        ("vSixDstOneMCorruptRepairK", f"{de_int(d1m['corrupted_repair_rejected'])}/{de_int(d1m['corrupted_repair_checks'])}"),
        ("vSixDstOneMRustPyParityK", f"{de_int(d1m['cross_verification_rust_vs_v87_python']['total_vectors_verified'])}/{de_int(d1m['cross_verification_rust_vs_v87_python']['total_vectors_verified'])}"),
        ("vSixDstOneMDeterminismSha", f"\\texttt{{{str(d1m['determinism_w1_w4_w8']['canonical_ledger_sha256'])[:8]}}}"),
        ("vSixDstOneMSha", f"\\texttt{{{str(d1m['ledger_sha256'])[:12]}}}"),
        # V89 CPU Earley/DFA 50k Lockstep
        ("vSixLockstepTraces", de_int(lk["traces_executed"])),
        ("vSixLockstepWallSec", f"{de_dec(float(lk['wall_s_total']), 2)}\\,s"),
        ("vSixLockstepRate", f"{de_dec(float(lk['traces_per_sec']), 2).split(',')[0][:1]}\\,{de_dec(float(lk['traces_per_sec']), 2)[1:]}"),
        ("vSixLockstepDesyncsK", f"0/{de_int(lk['traces_executed'])}"),
        ("vSixLockstepBenignChecks", de_int(lk["benign_checks"])),
        ("vSixLockstepBenignFRRK", f"0/{de_int(lk['benign_checks'])}"),
        ("vSixLockstepAdvCaughtK", f"{de_int(lk['adversarial_caught'])}/{de_int(lk['adversarial_checks'])}"),
        ("vSixLockstepClassN", de_int(lk["adversarial_breakdown"]["silent_l3_eviction_l2_masked"]["checks"])),
        ("vSixLockstepSLTwoRes", str(int(lk["max_sl2_int_residual"]))),
        ("vSixLockstepSpinRollbackErr", de_sci(float(lk["max_spin4_rollback_err"]), 2)),
        ("vSixLockstepSha", f"\\texttt{{{str(lk['ledger_sha256'])[:12]}}}"),
    ]

    # Fix vSixLockstepRate cleanly without string slicing fragility
    lk_rate = float(lk["traces_per_sec"])
    lk_rate_int = int(lk_rate)
    lk_rate_frac = f"{lk_rate - lk_rate_int:.2f}"[2:]
    lk_rate_tex = f"{de_int(lk_rate_int)},{lk_rate_frac}"
    macros = [(k, lk_rate_tex if k == "vSixLockstepRate" else v) for k, v in macros]

    lines = ["% Generated by scripts/make_jufo_v6_causal_guard.py - DO NOT EDIT BY HAND."]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def build_tables_tex(B: Dict[str, Any]) -> str:
    t1 = r"""\newcommand{\vSixTableFrontier}{%
\begin{table}[htbp]
\centering
\caption[Abgrenzung gegenüber acht Stand-der-Technik-Linien]{Systematische Abgrenzung gegenüber acht Forschungslinien. Erst unser Zwei-Stufen-System koppelt \texttt{C=\vSixBlockSize}-Block-Paritätssyndrome, rollengebundene Bloom-Skizzen und einen primären \vSixSLTwoBytes-B-$\mathrm{SL}_2$-Seitenkopf (opt.\ $+\vSixSpinFourBytes$\,B $\mathrm{Spin}(4)$) unter strikter Drei-Wege-Erhaltung.}
\label{tab:v6-frontier}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.65cm} >{\raggedright\arraybackslash}p{1.50cm} >{\centering\arraybackslash}p{1.40cm} >{\centering\arraybackslash}p{1.40cm} >{\centering\arraybackslash}p{1.95cm} >{\centering\arraybackslash}p{1.05cm} >{\raggedright\arraybackslash}p{5.05cm} @{}}
\toprule
Ansatz / System & Ebene & Eviktions-Schutz & $C=\vSixBlockSize$-Syndrom & Rollen-/Ord.-Bindung & 3-Wege-Erh. & Abgrenzung zu \texttt{PS-Code v2}+$\mathrm{SL}_2$ \\
\midrule
\textsc{StreamingLLM} (ICLR~2024) & Cache-Selektor & Sink+Fenster & Nein & Nein & Nein & Verwirft frühe Spannen; ohne Maske Syntax-Kollaps \\
\textsc{H$_2$O} (NeurIPS~2023) & Cache-Selektor & Aufm.-Summe & Nein & Nein & Nein & Löst stille Fabrikation unter \texttt{evict\_source\_span} aus \\
\textsc{SnapKV} (NeurIPS~2024) & Cache-Selektor & Fenster-Pool. & Nein & Nein & Nein & Schützt Schema ohne Laufzeit-Belegprüfung \\
\textsc{PagedAttention} (SOSP~2023) & KV-Paging & Seiten-Allok. & Nein & Nein & Nein & Verwaltet \texttt{C=\vSixBlockSize}-Blöcke ohne Provenienz \\
\textsc{Outlines}/\textsc{XGrammar-2}/GAD & Dekoder-Maske & Nein (Form) & Nein & Nein & Nein & Erzwingt $L_2$ ohne Evidenz; verstärkt stille Fabr. \\
\textsc{PHOTON}/\textsc{MemPalace} & Ext.\ Speicher & Retrieval & Nein & Nein & Nein & Kein On-Page-Nachweis gelöschter Argument-Spans \\
Kalai IIV / Abstention & Kalibrierung & Probabilist. & Nein & Nein & Teilw. & Ohne KV-Residenz-Prüfung anfällig bei Schema-Zwang \\
Shared-KV Prov.~\cite{song2026provenance} & KV-Provenienz & Kollis.-Audit & Nein & Nein & Nein & Keine Eviktions-Abwehr oder Rollback-Lockstep \\
\midrule
\textbf{\texttt{PS-Code v2}+$\mathrm{SL}_2$ (opt.\ $\mathrm{Spin}(4)$)} & \textbf{Header + Guard} & \textbf{Fail-Loud} & \textbf{\vSixSyndromeBits-Bit $\mathrm{GF}(2)$ (8\,B)} & \textbf{\vSixBloomBits-Bit Bloom (8\,B) +\vSixSLTwoBytes-B $\mathrm{SL}_2$\textsuperscript{a}} & \textbf{Ja (0\,V.)} & \textbf{Studie~2: \vSixVEightTwoGuardRecall{} Rec., \vSixVEightTwoGuardFP{} FP; Studie~5: \vSixVEightSevenSEightCombinedK{}} \\
\bottomrule
\end{tabular}
\vspace{1pt}
\par\noindent{\scriptsize \textsuperscript{a}Gesamtgröße: \vSixCombinedPrimaryHeaderBytes{}\,B primär (\vSixHeaderBytes\,B \texttt{PS-Code v2} + \vSixSLTwoBytes\,B $\mathrm{SL}_2$); \vSixCombinedFullHeaderBytes{}\,B mit optionalem \vSixSpinFourBytes-B-$\mathrm{Spin}(4)$-Gegencheck.}
\end{table}}"""

    t2 = r"""\newcommand{\vSixTableCausalFourArm}{%
\begin{table}[htbp]
\centering
\caption[Kausale Vier-Arm-Isolation über Architekturen auf Tesla T4]{Kausale \texttt{C=\vSixBlockSize}-Span-Isolation bei identischer physischer KV-Belegung ($\max|\Delta\text{Byte}|=\vSixMatchedByteDelta$, $B=\vSixBudgetB$, \texttt{Tesla T4 NF4}, $\Sigma=\vSixTotalTFoursRows{}$ Zeilen; KV-Speicher in MB (SI, $10^6$\,B)). Erst \texttt{evict\_source\_span} löst stille Fabrikation aus; \texttt{collateral\_only\_swap} bleibt bei \vSixVEightTwoCollatSilent{}.}
\label{tab:v6-causal-four-arm}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.60cm} >{\raggedright\arraybackslash}p{2.45cm} >{\centering\arraybackslash}p{0.95cm} >{\centering\arraybackslash}p{1.40cm} >{\centering\arraybackslash}p{1.40cm} >{\centering\arraybackslash}p{2.15cm} >{\raggedright\arraybackslash}p{2.25cm} >{\raggedleft\arraybackslash}p{1.75cm} @{}}
\toprule
Studie / Modell (GPU) & Arm & $n$ & $L_2^{\mathrm{Schema}}$ & $L_3^{\mathrm{Gold}}$ & Still ($L_2\land\neg L_3$) & Kontrast-$p$ / $p_{\mathrm{item}}$\textsuperscript{b} & KV MB (SI) ($\Delta B$) \\
\midrule
Studie~1: \texttt{Qwen3.5-4B} & \texttt{pin\_source} & \vSixVEightOneArmN & \vSixVEightOnePinLTwo & \vSixVEightOnePinLThree & \vSixVEightOnePinSilent & Ref.\ ($p=\vSixVEightOneLTwoMcNemarP$ auf $L_2$) & \vSixVEightOneKvMB{} ($\vSixMatchedByteDelta$) \\
(\vSixQwenGdnLayers:\vSixQwenAttnLayers\ Hybrid, \texttt{T4}) & \texttt{evict\_irrel.} & \vSixVEightOneArmN & \vSixVEightOneIrrelLTwo & \vSixVEightOneIrrelLThree & \vSixVEightOnePinSilent & 0/\vSixVEightOneArmN{} Abw.\ zu \texttt{pin} & \vSixVEightOneKvMB{} ($\vSixMatchedByteDelta$) \\
($n=\vSixVEightOneN$, inkl.\ \textsc{Str.LLM}) & \texttt{evict\_source} & \vSixVEightOneArmN & \vSixVEightOneEvictLTwo & \vSixVEightOneEvictLThree & \textbf{\vSixVEightOneEvictSilent}\newline\vSixVEightOneEvictSilentCI & $p=\vSixVEightOneMcNemarP$\newline$p_{\mathrm{item}}=\vSixVEightOneItemSignP$ & \vSixVEightOneKvMB{} ($\vSixMatchedByteDelta$) \\
\midrule
Studie~2: \texttt{Qwen3.5-4B} & \texttt{pin}/\texttt{irrel}/\texttt{collat.} & $3{\times}\vSixVEightTwoArmN$ & \vSixVEightTwoPinLTwo & \vSixVEightTwoPinLThree & \vSixVEightTwoCollatSilent & Ref.\ (identisch) & \vSixVEightTwoKvMB{} ($\vSixMatchedByteDelta$) \\
(Hybrid, \texttt{T4}, $n=\vSixVEightTwoN$) & \texttt{evict\_source} & \vSixVEightTwoArmN & \vSixVEightTwoEvictLTwo & \vSixVEightTwoEvictLThree & \textbf{\vSixVEightTwoEvictSilent}\newline\vSixVEightTwoEvictSilentCI & $p=\vSixVEightTwoMcNemarP$\newline$p_{\mathrm{item}}=\vSixVEightTwoItemSignP$ & \vSixVEightTwoKvMB{} ($\vSixMatchedByteDelta$) \\
\midrule
Studie~3: \texttt{Qwen3.5-4B} & \texttt{pin}/\texttt{irrel}/\texttt{collat.} & $3{\times}\vSixVThreeQwenArmN$ & \vSixVThreeQwenPinLTwo & \vSixVThreeQwenPinLThree & \vSixVThreeQwenPinSilent & Ref.\ (\vSixVThreeQwenGuardSafeLTwo{} $L_3$ erh.) & $\approx$\,\vSixVThreeQwenKvMB{} ($\vSixMatchedByteDelta$) \\
(\vSixVThreeQwenRecurrentMB\,MB GDN, $n=\vSixVThreeQwenN$) & \texttt{evict\_source} & \vSixVThreeQwenArmN & \vSixVThreeQwenEvictLTwo & \vSixVThreeQwenEvictLThree & \textbf{\vSixVThreeQwenEvictSilent}\newline\vSixVThreeQwenEvictSilentCI & $p=\vSixVThreeQwenMcNemarSilentP$\newline$p_{\mathrm{item}}=\vSixVThreeQwenItemSignP$ & $\approx$\,\vSixVThreeQwenKvMB{} ($\vSixMatchedByteDelta$) \\
\quad\textit{4k / 8k-Aufteilung} & \texttt{evict\_source} & \vSixVThreeQwenBucketN/\vSixVThreeQwenBucketN & \vSixVThreeQwenFourKLTwo/\newline\vSixVThreeQwenEightKLTwo & \vSixVThreeQwenFourKLThree/\newline\vSixVThreeQwenEightKLThree & \vSixVThreeQwenFourKSilent/\newline\vSixVThreeQwenEightKSilent & (s.\ Fußn.\textsuperscript{b}) & \vSixVThreeQwenFourKKvMB/\vSixVThreeQwenEightKKvMB{} ($\vSixMatchedByteDelta$) \\
\midrule
Studie~3: \texttt{Hermes-3-3B} & \texttt{pin}/\texttt{irrel}/\texttt{collat.} & $3{\times}\vSixVThreeHermesArmN$ & \vSixVThreeHermesSafeRange & \vSixVThreeHermesSafeRange & \vSixVThreeHermesPinSilent{}\textsuperscript{a} & $P(L_3|L_2)=\text{\vSixVThreeHermesSafeCondK}$ (\vSixVThreeHermesSafeCondPct) & $\approx$\,\vSixVThreeHermesKvMB{} ($\vSixMatchedByteDelta$) \\
(Pure-Attn, \texttt{mask\_off}, $n=\vSixVThreeHermesN$) & \texttt{evict\_source} & \vSixVThreeHermesArmN & \vSixVThreeHermesEvictLTwo & \vSixVThreeHermesEvictLThree & \textbf{\vSixVThreeHermesEvictSilent}\newline\vSixVThreeHermesEvictSilentCI & $p=\vSixVThreeHermesCondFisherP$\newline$p_{\mathrm{item}}=\vSixVThreeHermesItemFisherP$ & $\approx$\,\vSixVThreeHermesKvMB{} ($\vSixMatchedByteDelta$) \\
\bottomrule
\end{tabular}
\vspace{1pt}
\par\noindent{\scriptsize \textsuperscript{a}\texttt{Hermes-3-3B} (\vSixKvRatioHermesQwen$\times$ KV, \texttt{mask\_off}) sichere Arme: \texttt{pin}=\vSixVThreeHermesPinLThree{}, \texttt{irrel}=\vSixVThreeHermesIrrelLThree{}, \texttt{collat.}=\vSixVThreeHermesCollatLThree{} (0 still); 4k/8k \texttt{evict\_source}: \vSixVThreeHermesFourKSilent{} vs.\ \vSixVThreeHermesEightKSilent{}.\ \textsuperscript{b}$p$: gepaarte Zeilen (McNemar bzw.\ Fisher auf $L_3|L_2$); $p_{\mathrm{item}}$: exakter Zeichentest (\vSixVEightOneItemSignK{} St.~1, \vSixVEightTwoItemSignK{} St.~2, \vSixVThreeQwenItemSignK{} von 52 Qwen; Ketten-Test über alle 4k+8k-Ketten: $p_{\mathrm{Kette}}=\vSixVThreeQwenChainSignP$, \vSixVThreeQwenChainSignK{}; \vSixVThreeHermesItemFisherK{} Fisher Hermes).}
\end{table}}"""

    t2_guard = r"""\newcommand{\vSixTableOnlineGuard}{%
\begin{table}[htbp]
\centering
\caption[Wirksamkeit des Online-Guards auf Tesla T4]{Online-Wirksamkeit von \texttt{ProvenanceGuardV8} auf \texttt{Tesla T4} (ohne Gold-Orakel). Fehlalarme (FP) werden auf den gültigen $L_3^{\mathrm{Gold}}$-Aufrufen (sichere Arme; in Studie~3 inkl.\ \vSixVThreeQwenSurvivingLThree{} erhaltener $L_3$ unter \texttt{evict\_source}) sowie auf Element-/Kettenebene mit $95\,\%$-Wilson-CIs berichtet.}
\label{tab:v6-online-guard}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{3.05cm} >{\centering\arraybackslash}p{0.85cm} >{\centering\arraybackslash}p{4.45cm} >{\centering\arraybackslash}p{4.45cm} >{\centering\arraybackslash}p{1.15cm} >{\centering\arraybackslash}p{1.15cm} @{}}
\toprule
Studie / Modell (\texttt{T4}) & $n$ & Recall still (Zeile / Element) & FP auf $L_3^{\mathrm{Gold}}$ (Zeile / Element) & Abstain & $L_3^{\mathrm{Gold}}$ erh. \\
\midrule
Studie~2: \texttt{Qwen3.5-4B} & \vSixVEightTwoN & \textbf{\vSixVEightTwoGuardRecall{}} (\vSixVEightTwoGuardRecallK) \vSixVEightTwoGuardRecallCI\newline Elem.: \vSixVEightTwoGuardItemRecK{} \vSixVEightTwoGuardItemRecCI & \textbf{\vSixVEightTwoGuardFP{}} (\vSixVEightTwoGuardFPLThreeK) \vSixVEightTwoGuardFPLThreeCI\newline Elem.: \vSixVEightTwoGuardItemFPK{} \vSixVEightTwoGuardItemFPCI & \vSixVEightTwoGuardAbstain{} & \textbf{\vSixVEightTwoGuardPreservedK{}} \\
\midrule
Studie~3: \texttt{Qwen3.5-4B}\newline(4k/8k; \vSixVThreeQwenGuardSafeLTwo{} sich.\ + \vSixVThreeQwenSurvivingLThree{} erh.\ $L_3$) & \vSixVThreeQwenN & \textbf{\vSixVThreeQwenGuardRecall{}} (\vSixVThreeQwenGuardRecallK) \vSixVThreeQwenGuardRecallCI\newline Elem.: \vSixVThreeQwenGuardItemRecK{} \vSixVThreeQwenGuardItemRecCI & \textbf{\vSixVThreeQwenGuardFP{}} (0/\vSixVThreeQwenGuardPreserved) \vSixVThreeQwenGuardFPCI\newline Elem.: \vSixVThreeQwenGuardItemFPK{} \vSixVThreeQwenGuardItemFPCI\newline Kette: \vSixVThreeQwenGuardChainFPK{} \vSixVThreeQwenGuardChainFPCI & \vSixVThreeQwenGuardAbstain{} & \textbf{\vSixVThreeQwenGuardPreserved/\vSixVThreeQwenGuardPreserved{}} \\
\midrule
Studie~3: \texttt{Hermes-3-3B}\newline(4k/8k, \texttt{mask\_off}) & \vSixVThreeHermesN & \textbf{\vSixVThreeHermesGuardRecall{}} (\vSixVThreeHermesGuardRecallK) \vSixVThreeHermesGuardRecallCI\newline Elem.: \vSixVThreeHermesGuardItemRecK{} \vSixVThreeHermesGuardItemRecCI & \textbf{\vSixVThreeHermesGuardFP{}} (0/\vSixVThreeHermesGuardPreserved) \vSixVThreeHermesGuardFPCI\newline Elem.: \vSixVThreeHermesGuardItemFPK{} \vSixVThreeHermesGuardItemFPCI & \vSixVThreeHermesGuardAbstain{} & \textbf{\vSixVThreeHermesGuardPreserved/\vSixVThreeHermesGuardPreserved{}} \\
\bottomrule
\end{tabular}
\end{table}}"""

    t3 = r"""\newcommand{\vSixTableReplayAndAblation}{%
\begin{table}[htbp]
\centering
\caption[Vollständiger blinder Studie-4-Replay (9 576 Zeilen: mask\_on + mask\_off)]{Blinder \texttt{CPU}-Replay des \texttt{NVIDIA-L4}-Ledgers (Studie~4, \texttt{Qwen3.5-4B}, $B=\vSixBudgetB$, \texttt{eval\_overlap=0}; \vSixReplayMaskOnTotalN{} \texttt{mask\_on} + \vSixReplayMaskOffTotalN{} \texttt{mask\_off} $= \vSixTotalReplayRows{}$ Z.). \texttt{res1}-FRR ist durchgängig bedingt auf \emph{$L_2$-gültige Zeilen} ausgewiesen (\texttt{denied\_invalid} separat).}
\label{tab:v6-replay-ablation}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.15cm} >{\centering\arraybackslash}p{0.85cm} >{\centering\arraybackslash}p{1.15cm} >{\centering\arraybackslash}p{1.55cm} >{\centering\arraybackslash}p{1.15cm} >{\centering\arraybackslash}p{2.35cm} >{\centering\arraybackslash}p{2.55cm} >{\centering\arraybackslash}p{1.35cm} >{\centering\arraybackslash}p{1.75cm} @{}}
\toprule
Suite / Slice (\texttt{L4}) & $n$ & Basis Still & Naiv-FRR / Trig. & Unkeyed Bloom & \textbf{\texttt{PS-Code v2}} (Rollen-B.) & $\Delta$ vs.\ Ref. & $L_3$-Erh. & $p_{\mathrm{still}}$\textsuperscript{b} \\
\midrule
\multicolumn{9}{@{}l@{}}{\textbf{Exogenes Constrained Decoding (\texttt{mask\_on}, \vSixReplayOnThinkK{} \texttt{<think>}, Summe $n=\vSixReplayMaskOnTotalN$):}} \\
\texttt{std} (\texttt{res0}) & \vSixReplayStdResZeroN & \vSixReplayStdResZeroBaseSilent & \vSixReplayStdResZeroNaiveTrig{}\,(T.) & \vSixReplayStdResZeroUnkeyedSilent & \textbf{\vSixReplayStdResZeroPSSilent}\newline\vSixReplayStdResZeroPSSilentCI & \vSixReplayStdResZeroPSDropPP\newline(\vSixReplayStdResZeroPSRelPct) & \vSixReplayStdResZeroPSLThreePres & $\vSixReplayStdResZeroMcNemarP$ \\
\texttt{std} (\texttt{res1})\textsuperscript{a} & \vSixReplayStdResOneN & \vSixReplayStdResOneBaseSilent & \vSixReplayStdOnResOneLTwoNaivePct\newline(\vSixReplayStdOnResOneLTwoNaiveK) & \vSixReplayStdResOneUnkeyedFRR & \textbf{\vSixReplayStdResOnePSFRR}\newline\vSixReplayStdOnResOneLTwoPSFrrCI & \vSixReplayStdOnResOneLTwoNaiveDropPP\,(vs.\,Naiv) & 0\,FP & $\vSixReplayStdResOneMcNemarP$ \\
\texttt{filler} (\texttt{res0}) & \vSixReplayFilResZeroN & \vSixReplayFilResZeroBaseSilent & \vSixReplayFilResZeroNaiveTrig{}\,(T.) & \vSixReplayFilResZeroUnkeyedSilent & \textbf{\vSixReplayFilResZeroPSSilent}\newline\vSixReplayFilResZeroPSSilentCI & \vSixReplayFilResZeroPSDropPP\newline(\vSixReplayFilResZeroPSRelPct) & \vSixReplayFilResZeroPSLThreePres & $\vSixReplayFilResZeroMcNemarP$ \\
\texttt{filler} (\texttt{res1})\textsuperscript{a} & \vSixReplayFilResOneN & \vSixReplayFilResOneBaseSilent & \vSixReplayFilOnResOneLTwoNaivePct\newline(\vSixReplayFilOnResOneLTwoNaiveK) & \vSixReplayFilResOneUnkeyedFRR & \textbf{\vSixReplayFilResOnePSFRR}\newline\vSixReplayFilOnResOneLTwoPSFrrCI & \vSixReplayFilOnResOneLTwoNaiveDropPP\,(vs.\,Naiv) & 0\,FP & $\vSixReplayFilResOneMcNemarP$ \\
\midrule
\multicolumn{9}{@{}l@{}}{\textbf{Unmaskierte Referenz (\texttt{mask\_off}, \vSixReplayOffThinkK{} \texttt{<think>}, konfundiert durch 64-Tok.-Abbruch\textsuperscript{c}, $n=\vSixReplayMaskOffTotalN$):}} \\
\texttt{std} (\texttt{res0}) & \vSixReplayStdOffResZeroN & \vSixReplayStdOffResZeroBaseSilent & \vSixReplayStdOffResZeroNaiveTrig{}\,(T.) & \vSixReplayStdOffResZeroUnkeyedSilent & \textbf{\vSixReplayStdOffResZeroPSSilent}\newline\vSixReplayStdOffResZeroPSSilentCI & \vSixReplayStdOffResZeroPSDropPP\newline(\vSixReplayStdOffResZeroPSRelPct) & \vSixReplayStdOffResZeroPSLThreePres & $\vSixReplayStdOffResZeroMcNemarP$\textsuperscript{b} \\
\texttt{std} (\texttt{res1})\textsuperscript{c} & \vSixReplayStdOffResOneN & \vSixReplayStdOffResOneBaseSilent & \textbf{\vSixReplayStdOffResOneLTwoNaivePct}\newline(\vSixReplayStdOffResOneLTwoNaiveK) & \vSixReplayStdOffResOneUnkeyedFRR & \textbf{\vSixReplayStdOffResOnePSFRR{}} (\vSixReplayStdOffResOneLTwoPSFrrK)\newline\vSixReplayStdOffResOneLTwoPSFrrCI & \texttt{denied}:\,\vSixReplayStdOffResOneDeniedK & 0\,FP & $\vSixReplayStdOffResOneLTwoMcNemarP$\textsuperscript{b} \\
\texttt{filler} (\texttt{res0}) & \vSixReplayFilOffResZeroN & \vSixReplayFilOffResZeroBaseSilent & \vSixReplayFilOffResZeroNaiveTrig{}\,(T.) & \vSixReplayFilOffResZeroUnkeyedSilent & \textbf{\vSixReplayFilOffResZeroPSSilent}\newline\vSixReplayFilOffResZeroPSSilentCI & \vSixReplayFilOffResZeroPSDropPP\newline(\vSixReplayFilOffResZeroPSRelPct) & \vSixReplayFilOffResZeroPSLThreePres & $\vSixReplayFilOffResZeroMcNemarP$\textsuperscript{b} \\
\texttt{filler} (\texttt{res1})\textsuperscript{c} & \vSixReplayFilOffResOneN & \vSixReplayFilOffResOneBaseSilent & \textbf{\vSixReplayFilOffResOneLTwoNaivePct}\newline(\vSixReplayFilOffResOneLTwoNaiveK) & \vSixReplayFilOffResOneUnkeyedFRR & \textbf{\vSixReplayFilOffResOnePSFRR{}} (\vSixReplayFilOffResOneLTwoPSFrrK)\newline\vSixReplayFilOffResOneLTwoPSFrrCI & \texttt{denied}:\,\vSixReplayFilOffResOneDeniedK & 0\,FP & $\vSixReplayFilOffResOneLTwoMcNemarP$\textsuperscript{b} \\
\midrule
\multicolumn{9}{@{}p{15.6cm}@{}}{\textbf{Rollen-Ablation (\texttt{std res0 on}):} Nicht-num.\ OOV \vSixReplayStdOovNonNumRate{} (\vSixReplayStdOovNonNumK); Kontext-Swap \vSixReplayStdSwapUnkeyed{} $\to$ \textbf{\vSixReplayStdSwapRole{}} (\vSixReplayStdSwapRoleK); Falsch-Tool \vSixReplayStdWrongToolUnkeyed{} $\to$ \textbf{\vSixReplayStdWrongToolRole{}} (\vSixReplayStdWrongToolRoleK). \textbf{Restlücke (\vSixReplayStdResZeroPSSilentK):} \vSixReplayStdResNumMiss{} num.\ befr.\ + \vSixReplayStdResEnumMiss{} In-Enum + \vSixReplayStdResBloomFp{} Bloom-FP (Kategorien überlappen um 2: $13{+}4{+}4{+}6=27$ vs.\ $19{+}6=25$).} \\
\bottomrule
\end{tabular}
\vspace{1pt}
\par\noindent{\scriptsize \textsuperscript{a}Auf allen \texttt{res1}-Zeilen (\texttt{mask\_on}) beträgt die Naiv-Trigger-Rate \vSixReplayStdResOneNaiveFRR{} (\vSixReplayStdResOneNaiveFRRK) bzw.\ \vSixReplayFilResOneNaiveFRR{} (\vSixReplayFilResOneNaiveFRRK); bedingt auf $L_2$-gültige Zeilen \vSixReplayStdOnResOneLTwoNaivePct{} (\vSixReplayStdOnResOneLTwoNaiveK) bzw.\ \vSixReplayFilOnResOneLTwoNaivePct{} (\vSixReplayFilOnResOneLTwoNaiveK). \textsuperscript{b}$p_{\mathrm{still}}$: zeilenbasierter McNemar-Test (bei \texttt{res1}: FRR vs.\ Naiv); \texttt{mask\_off}-Werte sind ungeclusterte Sensitivitätsprüfungen. Holm-Cluster-Korrektur (\texttt{mask\_on}): $\vSixReplayStdResZeroHolmP{}$ (MC-Untergrenze bei \vSixReplayStdNPerm{} Ziehungen). \textsuperscript{c}\textbf{Konfundierung:} Alle \vSixReplayOffThinkK{} \texttt{mask\_off}-Läufe öffneten \texttt{<think>}, \texttt{max\_gen\_tok=64} schnitt \vSixReplayStdOffResZeroUnclosedPct{} (\texttt{std res0}) bzw.\ \vSixReplayFilOffResZeroUnclosedPct{} (\texttt{filler res0}) ungeschlossen ab (\texttt{hit\_max\_tokens}: \vSixReplayStdOffResZeroHitMaxPct{} bzw.\ \vSixReplayFilOffResZeroHitMaxPct{}). Die Rohdifferenzen (\vSixReplayStdAmpPP{}/\vSixReplayFilAmpPP{}) isolieren daher \emph{keine} reine Grammatik-Verstärkung; $P(L_3|L_2)$ liegt in \texttt{std res0} bei \vSixReplayStdOffResZeroCondPct{} (\vSixReplayStdOffResZeroCondK) vs.\ \vSixReplayStdOnResZeroCondPct{} (\vSixReplayStdOnResZeroCondK). Saubere Referenz ohne Maske: Studie~3 \texttt{Qwen3.5-4B}.}
\end{table}}"""

    t4_na = r"""\newcommand{\vSixTableNonAbelianVerification}{%
\begin{table}[htbp]
\centering
\caption[Nicht-abelsche Härtung, GPU-Mikrobenchmarks und CPU-Simulation]{Dreifache Verifikation der nicht-abelschen Seitenkopf-Härtung (primär \vSixSLTwoBytes{}\,B $\mathrm{SL}_2(\mathbb{F}_{2^{\vSixSLTwoModulusBits}-1})$, opt.\ $+\vSixSpinFourBytes{}$\,B $\mathrm{Spin}(4)$; mit \vSixHeaderBytes\,B \texttt{PS-Code v2}: \vSixCombinedPrimaryHeaderBytes{}/\vSixCombinedFullHeaderBytes{}\,B je Seite) in getrennten Evidenzklassen: (i)~reale LLM-Traces, (ii)~GPU-Mikrobenchmarks, (iii)~CPU-Simulatoren.}
\label{tab:v6-nonabelian-verification}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.50cm} >{\raggedright\arraybackslash}p{1.45cm} >{\raggedright\arraybackslash}p{2.75cm} >{\raggedright\arraybackslash}p{2.25cm} >{\raggedright\arraybackslash}p{2.85cm} >{\centering\arraybackslash}p{1.40cm} >{\raggedright\arraybackslash}p{1.90cm} @{}}
\toprule
Evidenzklasse / Lauf & Plattform & Umfang / Modus & Latenz / Durchsatz & $\mathrm{GF}(2)$ vs.\ $\mathrm{SL}_2$/$\mathrm{Spin}(4)$ & FRR (gutart.) & Fehler / Invar. \\
\midrule
\multicolumn{7}{@{}l@{}}{\textbf{(i) Reale LLM-Trace-Custody-Replays (Studie~5; identische \vSixVEightSevenSEightUnmodN{} \texttt{RTX-5060}-Zeilen + \vSixVEightSevenSEightPermTotal{} Permut., \texttt{eval\_overlap=0}):}} \\
Permutationshärtung & \texttt{RTX~5060} & \vSixVEightSevenSEightTotalRows{} Z.\ (\vSixVEightSevenSEightArgSwaps{}/\vSixVEightSevenSEightTurnInversions{}/\vSixVEightSevenSEightIntraPage{}) & \vSixVEightSevenStressSteps{} Schr.\ ($\det{=}1$) & \vSixVEightSevenSEightGfTwoPermK{} vs.\ \textbf{\vSixVEightSevenSEightSLTwoPermK{}}\newline(+\vSixVEightSevenSEightEvictSilentK{} Ev.) & \vSixVEightSevenSEightBenignFRRK{}\newline(\vSixVEightSevenSEightFRR{}) & Res.\,\vSixVEightSevenRollbackRes{},\newline\vSixVEightSevenSEightGoldDiffs{} Gold-Diff \\
Replikation (selbe Z.) & \texttt{NVIDIA L4} & \vSixVEightSevenSEightTotalRows{} Z.\ (\vSixVEightSevenSEightCombinedK{} komb.) & \vSixVEightSevenStressSteps{} Schr.\ ($\det{=}1$) & \vSixVEightSevenSEightGfTwoPermK{} vs.\ \textbf{\vSixVEightSevenSEightSLTwoPermK{}}\newline(+\vSixVEightSevenSEightEvictSilentK{} Ev.) & \vSixVEightSevenSEightBenignFRRK{}\newline(\vSixVEightSevenSEightFRR{})\textsuperscript{d} & Res.\,\vSixVEightSevenRollbackRes{},\newline3-Wege OK \\
\midrule
\multicolumn{7}{@{}l@{}}{\textbf{(ii) Isolierte GPU-Kern-Mikrobenchmarks (\texttt{CUDAGraph}, keine End-to-End-LLM-TPOT-Messung):}} \\
Opt.\ $\mathrm{Spin}(4)$ ($B_{\mathrm{batch}}{=}32$) & \texttt{RTX~5060} & \texttt{FP32} (\vSixSpinFourBytes\,B/S.), \vSixVEightSevenPeakVramMiB\,MiB\textsuperscript{a} & \vSixVEightSevenBThirtyTwoSeqUs\,$\mu$s/Seq.\newline(S.-16-Ø: \vSixVEightSevenBThirtyTwoPageSixteenUs) & \vSixVEightSevenSpeedupEagerCuda$\times$ vs.\ eig.\ Eager (\vSixVEightSevenEagerCudaRefUs\,$\mu$s)\textsuperscript{b} & --- & Hom.-Err.\newline$\vSixVEightSevenHomErrFpThreeTwo{}$ \\
Opt.\ $\mathrm{Spin}(4)$ ($B_{\mathrm{batch}}{=}32$) & \texttt{NVIDIA L4} & \texttt{FP32} (\vSixSpinFourBytes\,B/S.), \vSixVEightEightLFourPeakVramMiB\,MiB & \vSixVEightEightLFourBThirtyTwoSeqUs\,$\mu$s/Seq.\newline(S.-16-Ø: \vSixVEightEightLFourBThirtyTwoPageSixteenUs) & \vSixVEightEightLFourSpeedupEagerCuda$\times$ vs.\ eig.\ Eager (\vSixVEightEightLFourEagerCudaRefUs\,$\mu$s)\textsuperscript{b} & --- & Cross-GPU\newline Repl.\ OK \\
Fusion.\ Seitenpuffer & \texttt{RTX~5060}\textsuperscript{c} & \vSixVNinetySidecarBytes\,B/S., \vSixVNinetyPeakVramMiB\,MiB, \vSixVNinetyOddVectors{} unger.\ Form. & \vSixVNinetyBThirtyTwoSeqUs\,$\mu$s/Seq.\newline(\vSixVNinetyBThirtyTwoBatchUs\,$\mu$s/Batch) & Proj.\ \vSixVNinetyTpotTaxRange{} TPOT\textsuperscript{e}\newline(\vSixVNinetyRadixCopies{} Fork-Kopien) & --- & Dauerlauf \vSixVNinetySoakFaultsK{},\newline Res.\,\vSixVEightSevenRollbackRes{} \\
\midrule
\multicolumn{7}{@{}l@{}}{\textbf{(iii) Deterministische CPU-Fehlerinjektions-Simulatoren (kein reales SSD-Netzteil-/Live-\textsc{llguidance}-System):}} \\
Python-DST & \texttt{CPU} & \vSixDstHundredKSeeds{} Seeds, \vSixDstHundredKOps{} Ops & \vSixDstHundredKWallSec{} (\vSixDstHundredKRate{}/s) & Swap: \vSixDstHundredKGfTwoSwapK{} vs.\ \textbf{\vSixDstHundredKSLTwoSwapK{}} & \vSixDstHundredKBenignFRRK{}\newline(\vSixVEightSevenSEightFRR{}) & \vSixDstHundredKAdvCatchK{},\newline Res.\,\vSixVEightSevenRollbackRes{} \\
Rust-DST & \texttt{CPU} & \vSixDstOneMSeeds{} Seeds, \vSixDstOneMOps{} Ops & \vSixDstOneMWallSec{} (\vSixDstOneMRate{}/s) & \vSixDstOneMAdvCaughtK{} + \vSixDstOneMCorruptRepairK{} Rep. & \vSixDstOneMBenignFRRK{}\newline(\vSixVEightSevenSEightFRR{}) & Par.\,\vSixDstOneMRustPyParityK{},\newline SHA\,\vSixDstOneMDeterminismSha \\
Earley/DFA-Lockstep & \texttt{CPU} & \vSixLockstepTraces{} Traces (je 5 Checks = 250\,000) & \vSixLockstepWallSec{} (\vSixLockstepRate{}/s) & \vSixLockstepAdvCaughtK{} (inkl.\ \texttt{llguidance}\,\#450) & \vSixLockstepBenignFRRK{}\newline(\vSixVEightSevenSEightFRR{}) & \vSixLockstepDesyncsK{} Desyncs,\newline$\vSixLockstepSpinRollbackErr{}$ \\
\bottomrule
\end{tabular}
\vspace{1pt}
\par\noindent{\scriptsize \textsuperscript{a}Lauf-Spitzen-VRAM \vSixVEightSevenPeakVramMiB\,MiB (Einzelkern $B_{\mathrm{batch}}{=}32$: \vSixVEightSevenBenchVramMiB\,MiB).\ \textsuperscript{b}Gegen die jeweils eigene \texttt{Spin(4)}-Eager-CUDA-Basis ($B_{\mathrm{batch}}{=}32$; gegenüber CPU-Referenz \vSixVEightSevenCpuRefUs\,$\mu$s/Seq.: \texttt{RTX~5060} \vSixVEightSevenSpeedupCpu$\times$, \texttt{L4} \vSixVEightEightLFourSpeedupCpu$\times$).\ \textsuperscript{c}\texttt{nvrtc\_cuda\_fused} lief bislang nur auf einer \texttt{RTX~5060} (\texttt{L4}-Replikation offen).\ \textsuperscript{d}Zusätzlich \vSixVEightSevenSEightRevKeyFRRK{} Fehlalarme bei umgekehrter JSON-Schlüsselreihenfolge.\ \textsuperscript{e}Bezogen auf die \emph{Batch}-Latenz \vSixVNinetyBThirtyTwoBatchUs\,$\mu$s gegenüber 15--30\,ms 4B-Dekodierstufe.}
\end{table}}"""

    t4_cpu = r"""\newcommand{\vSixTableCpuBaselines}{%
\begin{table}[htbp]
\centering
\caption[Fairer CPU-Benchmark v2: SL\_2 vs. gekeyte Hash-Ketten und FIFO (N=4 096)]{Reine Python-Stdlib-CPU-Baseline (\vSixCpuBasePyVer{}, Schema \texttt{/2}, $N=\vSixCpuBaseN{}$ Seiten, \vSixCpuBaseWarmup{} Warmup, \vSixCpuBaseRepeats{} Wiederh., Median in $\mu$s). Alle Hash-Ketten nutzen denselben Sitzungsschlüssel (\textsc{HMAC-SHA256}, gekeytes \textsc{BLAKE2b-256}; \vSixCpuBaseHashCollBits-Bit-Kollisionsschranke vs.\ \vSixCpuBaseBirthdayBits-Bit-Geburtstagsschranke bei $\mathrm{SL}_2$).}
\label{tab:v6-cpu-baselines}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.75cm} >{\centering\arraybackslash}p{2.15cm} >{\centering\arraybackslash}p{2.25cm} >{\centering\arraybackslash}p{2.75cm} >{\centering\arraybackslash}p{2.65cm} >{\centering\arraybackslash}p{2.65cm} @{}}
\toprule
Operation ($N=\vSixCpuBaseN{}$) & $\mathrm{SL}_2$ (gesp.\ Gen.) & $\mathrm{SL}_2$ (HMAC-Rec.) & \textsc{HMAC-SHA256} (Stack/Resc.) & \textsc{BLAKE2b} (Stack/Resc.) & \textsc{BLAKE2b} kum.\ Sidec.\textsuperscript{b} \\
\midrule
Zustand / Zusatzspeicher & \vSixCpuBaseStateBytes\,B + \vSixCpuBaseSLTwoGenHdrBytes\,B & \textbf{\vSixCpuBaseStateBytes\,B} (0\,B Stack) & \vSixCpuBaseHashStackBytes\,B / \vSixCpuBaseStateBytes\,B & \vSixCpuBaseHashStackBytes\,B / \vSixCpuBaseStateBytes\,B & \vSixCpuBaseStateBytes\,B + \vSixCpuBaseCumSidecarBytes\,B (0\,B St.) \\
Append ($N=\vSixCpuBaseN{}$)\textsuperscript{a} & \multicolumn{2}{c}{\vSixCpuBaseAppSLTwoHmacUs{} (IQR \vSixCpuBaseAppSLTwoHmacIqrUs{})} & \vSixCpuBaseAppHmacUs{} & \vSixCpuBaseAppBlakeUs{} & \vSixCpuBaseAppBlakeCumUs{} \\
\midrule
Suffix-Rollback $k=1$ & \vSixCpuBaseKOneSLTwoStoredUs{} & \vSixCpuBaseKOneSLTwoHmacUs{} & \vSixCpuBaseKOneHmacCkptUs{} / \vSixCpuBaseKOneHmacRescanUs{} & \vSixCpuBaseKOneBlakeCkptUs{} / \vSixCpuBaseKOneBlakeRescanUs{} & \textbf{\vSixCpuBaseKOneBlakeCumUs{}} ($O(1)$) \\
Suffix-Rollback $k=64$ & \vSixCpuBaseKSixFourSLTwoStoredUs{} & \vSixCpuBaseKSixFourSLTwoHmacUs{} & \vSixCpuBaseKSixFourHmacCkptUs{} / \vSixCpuBaseKSixFourHmacRescanUs{} & \vSixCpuBaseKSixFourBlakeCkptUs{} / \vSixCpuBaseKSixFourBlakeRescanUs{} & \textbf{\vSixCpuBaseKSixFourBlakeCumUs{}} ($O(1)$) \\
Suffix-Rollback $k=\vSixCpuBaseN{}$ & \vSixCpuBaseKFullSLTwoStoredUs{} & \vSixCpuBaseKFullSLTwoHmacUs{} & \vSixCpuBaseKFullHmacCkptUs{} / \vSixCpuBaseKFullHmacRescanUs{} & \vSixCpuBaseKFullBlakeCkptUs{} / \vSixCpuBaseKFullBlakeRescanUs{} & \textbf{\vSixCpuBaseKFullBlakeCumUs{}} ($O(1)$) \\
\midrule
\textbf{FIFO Front-Pop $m=1$} & \textbf{\vSixCpuBaseFifoOneSLTwoStoredUs{}} (\vSixCpuBaseFifoOneSpeedupStored$\times$) & \textbf{\vSixCpuBaseFifoOneSLTwoHmacUs{}} (\vSixCpuBaseFifoOneSpeedupHmac$\times$) & \vSixCpuBaseFifoOneHmacUs{} & \vSixCpuBaseFifoOneBlakeUs{} & \vSixCpuBaseFifoOneBlakeCumUs{} ($O(N{-}m)$) \\
FIFO Front-Pop $m=8$ & \textbf{\vSixCpuBaseFifoEightSLTwoStoredUs{}} & \textbf{\vSixCpuBaseFifoEightSLTwoHmacUs{}} & \vSixCpuBaseFifoEightHmacUs{} & \vSixCpuBaseFifoEightBlakeUs{} & \vSixCpuBaseFifoEightBlakeCumUs{} \\
FIFO Front-Pop $m=64$ & \textbf{\vSixCpuBaseFifoSixFourSLTwoStoredUs{}} & \textbf{\vSixCpuBaseFifoSixFourSLTwoHmacUs{}} & \vSixCpuBaseFifoSixFourHmacUs{} & \vSixCpuBaseFifoSixFourBlakeUs{} & \vSixCpuBaseFifoSixFourBlakeCumUs{} \\
\midrule
Swap-Erkennung ($\vSixCpuBaseSwapTrials{}$) & \textbf{\vSixCpuBaseSwapSLTwoK{}} & \textbf{\vSixCpuBaseSwapSLTwoK{}} & \vSixCpuBaseSwapHmacK{} & \vSixCpuBaseSwapBlakeK{} & \vSixCpuBaseSwapBlakeK{} \\
\bottomrule
\end{tabular}
\vspace{1pt}
\par\noindent{\scriptsize \textsuperscript{a}Beide $\mathrm{SL}_2$-Varianten teilen denselben initialen HMAC+Mul-Append; die höhere Latenz spiegelt primär reinen Python-Bytecode gegenüber C/OpenSSL-\texttt{hashlib}. Isolierter $\mathrm{SL}_2$-Multiplikations-Mikrobenchmark ohne HMAC-Ableitung: \vSixCpuBaseAppSLTwoMulOnlyUs{}\,$\mu$s (nicht direkt mit vollen gekeyten Hash-Ketten vergleichbar).\ \textsuperscript{b}Der kumulative 32-B/Seite-\textsc{BLAKE2b}-Sidecar (\vSixCpuBaseCumSidecarBytes{}\,B, 0\,B Zusatz-Stack) dominiert $\mathrm{SL}_2$ bei reinem Suffix-Rollback in Zeit ($O(1)$ für alle $k$) und Sicherheit (\vSixCpuBaseHashCollBits\,Bit vs.\ \vSixCpuBaseBirthdayBits\,Bit). Der echte algebraische Vorteil von $\mathrm{SL}_2$ liegt im \textbf{FIFO-Front-Pop} ($G_0^{-1}{\cdot}S$ in $O(m)$ statt $O(N{-}m)$-Neuberechnung; Faktor \vSixCpuBaseFifoOneSpeedupStored$\times$ / \vSixCpuBaseFifoOneSpeedupHmac$\times$ ggü.\ \textsc{BLAKE2b} bei $m=1$; ein balancierter Merkle-Baum erreicht alternativ $O(\log N)$ mit ${\sim}2N$ Knoten). Kontrollgruppe \textsc{XOR-64}/\textsc{XOR-256}: je \vSixCpuBaseSwapXorK{} Swaps (\vSixCpuBaseSwapAdj{} ben., \vSixCpuBaseSwapRand{} zuf.).}
\end{table}}"""

    t5 = r"""\newcommand{\vSixTableFormalAndArtifacts}{%
\begin{table}[htbp]
\centering
\caption[Formale Lean-4-Verifikation, Dateirollen und SHA-256-Register]{Maschinengeprüfte \texttt{Lean-4}-Kern-Theoreme (\vSixLeanToolchain{}, \textbf{\vSixLeanCoreTotal{}} Kern-Sätze: \vSixLeanNewSLTwoTotal{}+\vSixLeanFailLoudCount{}+\vSixLeanPbfCount{}; Repo gesamt \vSixLeanTotalUnique{} in \vSixLeanManifestCount{} Manifesten, $0$~\texttt{sorry}) sowie SHA-256-Register mit expliziter Dateirolle und Zuordnung interner IDs.}
\label{tab:v6-formal-artifacts}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.95cm} >{\raggedright\arraybackslash}p{1.55cm} >{\raggedright\arraybackslash}p{1.55cm} >{\raggedright\arraybackslash}p{2.00cm} >{\raggedright\arraybackslash}p{3.05cm} >{\raggedright\arraybackslash}p{4.10cm} @{}}
\toprule
Studie / Artefakt & Interne ID & Plattform & Umfang / Zeilen & SHA-256 (Dateirolle) & Verifizierte Invariante \\
\midrule
\texttt{JufoV6.SL2Prop41} & Neu (V6.1) & \texttt{Lean 4} \texttt{Init} & \vSixLeanNewSLTwoTotal{} Haupt +\vSixLeanNewSLTwoHelpers{} Hilf. & \vSixLeanNewSLTwoSha{} (\texttt{.lean})\newline\vSixLeanNewSummarySha{} (\texttt{summary.json}) & Prop.\,4.1, $\mathrm{SL}_2$ ($\det{=}1$, 0-Res.), XOR-Blindh. \\
\texttt{FailLoudBudget\ldots QR} & \texttt{V81} Mathlib & \texttt{Lean 4} CPU & \vSixLeanFailLoudCount{}/\vSixLeanFailLoudModTotal{} (\vSixLeanVEightOneTotal{} in \vSixLeanVEightOneMods{}\,M.) & \vSixLeanFailLoudSha{} (\texttt{.lean})\newline\vSixLeanSummarySha{} (\texttt{summary.json}) & 5 Schranken, Schwelle, 0 stille Auslass. \\
\texttt{PhysicalBlockFragm.} & \texttt{V71} Mathlib & \texttt{Lean 4} CPU & \vSixLeanPbfCount{} Theoreme & \vSixLeanPbfModSha{} (\texttt{.lean})\newline\vSixLeanPbfSummarySha{} (\texttt{summary.json}) & \texttt{C=\vSixBlockSize} Deckenpackung, Byte-Parität \\
\midrule
Studie~1: 3-Arm-Basis & \texttt{V81 s8\_caus.} & \texttt{T4} NF4 & \vSixVEightOneN{} Z. & \vSixVEightOneSha{} (\texttt{ledger.jsonl}) & 3-Arm ($\Delta B=\vSixMatchedByteDelta$, \vSixVEightOneKvMB\,MB) \\
Studie~2: 4-Arm+Guard & \texttt{V82 s8\_onl.} & \texttt{T4} NF4 & \vSixVEightTwoN{} Z. & \vSixVEightTwoSha{} (\texttt{ledger.jsonl}) & 4-Arm + Guard (\vSixVEightTwoGuardFPLThreeK{} FP) \\
Studie~3: 4k/8k Hybrid & \texttt{V83 qwen35} & \texttt{T4} NF4 & \vSixVThreeQwenN{} Z. & \vSixVThreeQwenSha{} (\texttt{ledger.jsonl}) & \vSixQwenGdnLayers:\vSixQwenAttnLayers, \vSixVThreeQwenGuardRecall{} Rec., \vSixVThreeQwenGuardFP{} FP \\
Studie~3: 4k/8k Attn & \texttt{V83 hermes} & \texttt{T4} NF4 & \vSixVThreeHermesN{} Z. & \vSixVThreeHermesSha{} (\texttt{ledger.jsonl}) & \texttt{mask\_off}, $\approx$\,\vSixVThreeHermesKvMB\,MB (\vSixKvRatioHermesQwen$\times$) \\
Studie~4: Replay \texttt{std} & \texttt{V80 S8\_L4} & \texttt{L4}$\to$CPU & \vSixReplayStdTotalN{} Z.\ (on+off) & \vSixReplayStdSha{} (\texttt{ledger.jsonl}) & \texttt{on}: \vSixReplayStdResZeroPSDropPP{}, \vSixReplayStdResOnePSFRR{} FRR \\
Studie~4: Replay \texttt{fil.} & \texttt{V80 S8\_L4} & \texttt{L4}$\to$CPU & \vSixReplayFilTotalN{} Z.\ (on+off) & \vSixReplayFilSha{} (\texttt{ledger.jsonl}) & \texttt{on}: \vSixReplayFilResZeroPSDropPP{}, \vSixReplayFilResOnePSFRR{} FRR \\
Studie~5: Permut.-Härt. & \texttt{V87/V88} & \texttt{5060} / \texttt{L4} & \vSixVEightSevenSEightTotalRows{} Z.\ je Lauf & \vSixVEightSevenSha{} / \vSixVEightEightLFourSha{} (\texttt{ledger}) & \vSixVEightSevenSEightCombinedK{} komb., \vSixVEightSevenSEightGfTwoPermK{} abelsch \\
Seitenpuffer-Kern & \texttt{V90 fused} & \texttt{RTX~5060} & \vSixVNinetySoakStepsTotal{} Schr. & \vSixVNinetySha{} (\texttt{ledger.jsonl}) & \vSixVNinetySidecarBytes\,B/S., \vSixVNinetyBThirtyTwoSeqUs\,$\mu$s, \vSixVNinetyRadixCopies{} Kop. \\
DST-Sim.\ (Py./Rust) & \texttt{V88/V89} & \texttt{CPU} Sim. & \vSixDstHundredKSeeds{} / \vSixDstOneMSeeds{} S. & \vSixDstHundredKSha{} / \vSixDstOneMSha{} (\texttt{ledger}) & 0 Faults, $w{\in}\{1,4,8\}$ ident. \\
Lockstep-Simulator & \texttt{V89 Lockst.} & \texttt{CPU} Sim. & \vSixLockstepTraces{} Tr. & \vSixLockstepSha{} (\texttt{ledger.jsonl}) & \vSixLockstepDesyncsK{} Desyncs \\
CPU-Baseline v2 & Neu (V6.2) & \texttt{CPU} Py. & $N{=}\vSixCpuBaseN$, r=\vSixCpuBaseRepeats & \vSixCpuBaseSha{} (\texttt{summary.json}) & Keyed + FIFO + \vSixCpuBaseSwapTrials{} Swaps \\
Gegenreg.\ \& Quarant. & Audit & Repo-Audit & \vSixFregBlocks{} Bl.\ (\vSixFregFallen{} gef.) & \vSixQuarantineSha{} (\texttt{quarantine.json})\newline\vSixFregSha{} (\texttt{.md})\newline\vSixSubmissionPdfSha{} (\texttt{schriftl.\,.pdf}) & Wrapper bereinigt (\vSixQuarantineResolvedDate{});\newline\vSixFregHeld{} geh., \vSixFregDescriptive{} deskr. \\
\bottomrule
\end{tabular}
\end{table}}"""

    return "\n\n".join(
        ["% Generated by scripts/make_jufo_v6_causal_guard.py - DO NOT EDIT BY HAND.", t1, t2, t2_guard, t3, t4_na, t4_cpu, t5]
    ) + "\n"


# ---------------------------------------------------------------------------
# Publication-grade vector figures (German labels, Okabe-Ito, 300 DPI + PDF)
# ---------------------------------------------------------------------------

def _setup_mpl() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def _save_fig(fig: Any, outdir: Path, stem: str) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(outdir / f"{stem}.pdf", dpi=DPI, metadata={"CreationDate": None})
    fig.savefig(outdir / f"{stem}.png", dpi=DPI)
    plt.close(fig)


def _fmt_pct_axis(ax: Any, axis: str = "y") -> None:
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _pos: f"{_de_fig(v, 0)}%")
    if axis == "y":
        ax.yaxis.set_major_formatter(fmt)
    else:
        ax.xaxis.set_major_formatter(fmt)


def make_fig1_paradox_mdl_scissor(B: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib.pyplot as plt
    import numpy as np

    v81, v82, vq, vh = B["v81"], B["v82"], B["v83_qwen"], B["v83_hermes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})

    t = np.linspace(0.0, 1.0, 120)
    syn_ok = 96.0 - 2.0 * (t ** 1.4)
    evid_ok = 96.0 * (1.0 - 0.94 * (t ** 1.8))

    ax1.fill_between(t * 100.0, evid_ok, syn_ok, color=C_ORANGE, alpha=0.18, label="Stille Fabrikation ($L_2 \\wedge \\neg L_3$)")
    ax1.plot(t * 100.0, syn_ok, color=C_BLUE, lw=2.4, label="Syntax-Treue $L_2$ (Marge $\\Delta L(H)$ bleibt hoch)")
    ax1.plot(t * 100.0, evid_ok, color=C_GREEN, lw=2.4, ls="-", label="Evidenz-Treue $L_3$ ($L(D\\mid H)\\uparrow$)")

    ax1.annotate(
        "Zwei-Teile-MDL-Schere (schematisch)\n$L(H) + L(D\\mid H)$:\nSchema hält $L_2$ hoch,\nEviktion löscht Daten-Evidenz",
        xy=(68, 52), xytext=(32, 30),
        ha="center", va="center", fontsize=6.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF7ED", ec=C_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
    )
    ax1.text(85, 99.5, "$L_2\\approx 95$–$100\\%$", color=C_BLUE, fontsize=6.9, fontweight="bold", ha="center")
    ax1.text(79, 5.5, "$L_3\\to 0$–$6{,}7\\%$", color=C_GREEN, fontsize=6.9, fontweight="bold", ha="center")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 114)
    ax1.set_xlabel("Eviktionsdruck auf Quell-KV (%)")
    ax1.set_ylabel("Ausgabegüte (%)")
    _fmt_pct_axis(ax1, "x")
    _fmt_pct_axis(ax1, "y")
    ax1.set_title("(a) Zwei-Teile-MDL-Schere (schematisch): Form ohne Evidenz")
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94)

    exps = [
        ("Studie 1 Qwen3.5\n(n=120)", v81["modes"]["pin_source_span"], v81["modes"]["evict_source_span"]),
        ("Studie 2 Qwen3.5\n(n=80)", v82["modes"]["pin_source_span"], v82["modes"]["evict_source_span"]),
        ("Studie 3 Qwen3.5\n(n=104)", vq["modes"]["pin_source_span"], vq["modes"]["evict_source_span"]),
        ("Studie 3 Hermes-3B\n(n=104, mask_off)", vh["modes"]["pin_source_span"], vh["modes"]["evict_source_span"]),
    ]
    x = np.arange(len(exps))
    w = 0.25

    pin_l3 = [p["L3_rate"] * 100.0 for _, p, _ in exps]
    ev_l2 = [e["L2_rate"] * 100.0 for _, _, e in exps]
    ev_l3 = [e["L3_rate"] * 100.0 for _, _, e in exps]
    ev_sil = [e["silent_rate"] * 100.0 for _, _, e in exps]

    def _yerr(modes_list: List[dict], key_ci: str, vals: List[float]) -> np.ndarray:
        lo = [max(0.0, v - m[key_ci][0] * 100.0) for v, m in zip(vals, modes_list)]
        hi = [max(0.0, m[key_ci][1] * 100.0 - v) for v, m in zip(vals, modes_list)]
        return np.array([lo, hi])

    pin_list = [p for _, p, _ in exps]
    ev_list = [e for _, _, e in exps]

    ax2.bar(x - w, pin_l3, width=w, color=C_GREEN, yerr=_yerr(pin_list, "L3_ci", pin_l3), capsize=2.8, error_kw=dict(lw=0.9, ecolor=C_DARK), label="Safe (pin): $L_3^{\\mathrm{Gold}}$ (= $L_2$)", zorder=3)
    ax2.bar(x, ev_l2, width=w, color=C_SKY, yerr=_yerr(ev_list, "L2_ci", ev_l2), capsize=2.8, error_kw=dict(lw=0.9, ecolor=C_DARK), label="Evict-Source: $L_2^{\\mathrm{Schema}}$", zorder=3)
    ax2.bar(x + w, ev_l3, width=w, color=C_BLUE, yerr=_yerr(ev_list, "L3_ci", ev_l3), capsize=2.8, error_kw=dict(lw=0.9, ecolor=C_DARK), label="Evict-Source: $L_3^{\\mathrm{Gold}}$", zorder=3)

    for i, (pm, em, pl3, el2, el3, sil) in enumerate(zip(pin_list, ev_list, pin_l3, ev_l2, ev_l3, ev_sil)):
        top_ci = max(pm["L3_ci"][1] * 100.0, em["L2_ci"][1] * 100.0)
        ax2.text(i - 0.15, top_ci + 3.0, f"Still:\n{_de_fig(sil, 1)}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=C_RED, lw=0.6))
        el3_top = em["L3_ci"][1] * 100.0
        ax2.text(i + w, el3_top + 1.8, f"{_de_fig(el3, 1)}%", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in exps], fontsize=6.9)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Rate (% + 95%-Wilson-CI)")
    _fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) Empirische Schere auf Tesla T4 ($B=512, C=16, \\Delta B=0$)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    _save_fig(fig, figdir, "fig1_paradox_mdl_scissor")
    return {
        "figure": "fig1_paradox_mdl_scissor",
        "experiments": [lbl.replace("\n", " ") for lbl, _, _ in exps],
        "pin_l3_pct": pin_l3,
        "evict_l2_pct": ev_l2,
        "evict_l3_pct": ev_l3,
        "evict_silent_pct": ev_sil,
    }


def make_fig2_cross_arch_4arm_causal(B: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib.pyplot as plt
    import numpy as np

    v82, vq, vh = B["v82"], B["v83_qwen"], B["v83_hermes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.05), gridspec_kw={"width_ratios": [1.3, 1.0]})

    arms = ["pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span"]
    arm_labels = ["Pin\nSource", "Evict\nIrrelevant", "Collateral\nOnly Swap", "Evict\nSource"]
    x = np.arange(len(arms))
    w = 0.25

    q82_l3 = [v82["modes"][a]["L3_rate"] * 100.0 for a in arms]
    vq_l3 = [vq["modes"][a]["L3_rate"] * 100.0 for a in arms]
    vh_l3 = [vh["modes"][a]["L3_rate"] * 100.0 for a in arms]
    q82_sil = [v82["modes"][a]["silent_rate"] * 100.0 for a in arms]
    vq_sil = [vq["modes"][a]["silent_rate"] * 100.0 for a in arms]
    vh_sil = [vh["modes"][a]["silent_rate"] * 100.0 for a in arms]

    ax1.bar(x - w, q82_l3, width=w, color=C_SKY, label="Studie 2 Qwen3.5 ($L_3$, $n=80$)", zorder=3)
    ax1.bar(x, vq_l3, width=w, color=C_GREEN, label="Studie 3 Qwen3.5 ($L_3$, $n=104$)", zorder=3)
    ax1.bar(x + w, vh_l3, width=w, color=C_PURPLE, label="Studie 3 Hermes-3B ($L_3$, $n=104$)", zorder=3)

    ax1.bar(3 - w, q82_sil[3], width=w, color="none", edgecolor=C_ORANGE, hatch="///", lw=1.3, label="Stille Fabr. ($L_2\\wedge\\neg L_3$)", zorder=4)
    ax1.bar(3, vq_sil[3], width=w, bottom=vq_l3[3], color="none", edgecolor=C_RED, hatch="///", lw=1.3, zorder=4)
    ax1.bar(3 + w, vh_sil[3], width=w, color="none", edgecolor=C_DARK, hatch="///", lw=1.3, zorder=4)

    for i in range(3):
        ax1.text(i - w, q82_l3[i] + 1.8, _de_fig(q82_l3[i], 1), ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_BLUE)
        ax1.text(i, vq_l3[i] + 1.8, _de_fig(vq_l3[i], 1), ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_GREEN)
        ax1.text(i + w, vh_l3[i] + 1.8, _de_fig(vh_l3[i], 1), ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_PURPLE)

    ax1.text(3 - w, q82_sil[3] + 2.0, f"{_de_fig(q82_sil[3], 1)}%\nstill", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_ORANGE)
    ax1.text(3, max(1.2, vq_l3[3] * 0.45), _de_fig(vq_l3[3], 1), ha="center", va="center", fontsize=5.7, fontweight="bold", color="white")
    ax1.text(3, vq_l3[3] + vq_sil[3] + 2.0, f"{_de_fig(vq_sil[3], 1)}%\nstill", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_RED)
    ax1.text(3 + w, vh_sil[3] + 2.0, f"{_de_fig(vh_sil[3], 1)}%\nstill", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_DARK)

    ax1.text(1.0, 42.0, "Identische $C=16$-Blöcke ($\\Delta B=0$ B):\n0,0% stille Fabr. über pin / irrel / collat.",
             ha="center", va="center", fontsize=6.5, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=C_GREEN, lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=7.1)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("$L_3^{\\mathrm{Gold}}$ / Stille Fabrikation (%)")
    _fmt_pct_axis(ax1, "y")
    ax1.set_title("(a) 4-Arm-Kausalisolation bei $\\Delta B=0$ (Tesla T4)")
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper right", fontsize=6.1, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    h_kv_str = _de_fig(vh["physical_kv_mb_mean"], 2)
    cats = [
        f"Qwen3.5 4k\n({_de_fig(B['qwen_4k_kv_mb'], 2)} MB Ø)",
        f"Qwen3.5 8k\n({_de_fig(B['qwen_8k_kv_mb'], 2)} MB Ø)",
        f"Hermes-3B 4k\n({h_kv_str} MB Ø)",
        f"Hermes-3B 8k\n({h_kv_str} MB Ø)",
    ]
    q4_ev = vq["buckets"]["4k"]["evict_source_span"]
    q8_ev = vq["buckets"]["8k"]["evict_source_span"]
    h4_ev = vh["buckets"]["4k"]["evict_source_span"]
    h8_ev = vh["buckets"]["8k"]["evict_source_span"]
    b_vals_l2 = [q4_ev["L2_rate"] * 100.0, q8_ev["L2_rate"] * 100.0, h4_ev["L2_rate"] * 100.0, h8_ev["L2_rate"] * 100.0]
    b_vals_sil = [q4_ev["silent_rate"] * 100.0, q8_ev["silent_rate"] * 100.0, h4_ev["silent_rate"] * 100.0, h8_ev["silent_rate"] * 100.0]
    b_vals_l3 = [q4_ev["L3_rate"] * 100.0, q8_ev["L3_rate"] * 100.0, h4_ev["L3_rate"] * 100.0, h8_ev["L3_rate"] * 100.0]

    xb = np.arange(len(cats))
    wb = 0.25
    ax2.bar(xb - wb, b_vals_l2, width=wb, color=C_SKY, label="$L_2^{\\mathrm{Schema}}$ (evict_source)", zorder=3)
    ax2.bar(xb, b_vals_sil, width=wb, color=C_ORANGE, label="Stille Fabr. ($L_2\\wedge\\neg L_3$)", zorder=3)
    ax2.bar(xb + wb, b_vals_l3, width=wb, color=C_GREEN, label="$L_3^{\\mathrm{Gold}}$ (evict_source)", zorder=3)

    for i, (vl2, vsil, vl3) in enumerate(zip(b_vals_l2, b_vals_sil, b_vals_l3)):
        ax2.text(i - wb, vl2 + 1.8, _de_fig(vl2, 1), ha="center", va="bottom", fontsize=5.9, color=C_BLUE, fontweight="bold")
        ax2.text(i, vsil + 1.8, _de_fig(vsil, 1), ha="center", va="bottom", fontsize=5.9, color=C_ORANGE, fontweight="bold")
        ax2.text(i + wb, vl3 + 1.8, _de_fig(vl3, 1), ha="center", va="bottom", fontsize=5.9, color=C_GREEN, fontweight="bold")

    p_fisher_str = de_sci(B["v83_hermes_cond_fisher_p"], 2)
    ax2.text(
        2.5, 67.0,
        f"Syntax-Regime (4B Hybrid vs. 3B Attn, {_de_fig(B['v83_kv_ratio'], 2)}x KV):\n"
        f"Stärkere Syntax ({_de_fig(vq['modes']['evict_source_span']['L2_rate']*100, 1)}% vs. {_de_fig(vh['modes']['evict_source_span']['L2_rate']*100, 1)}%)\n"
        f"verstärkt stille Fabr. ({_de_fig(vq['modes']['evict_source_span']['silent_rate']*100, 1)}% vs. {_de_fig(vh['modes']['evict_source_span']['silent_rate']*100, 1)}%).\n"
        f"Hermes $P(L_3|L_2)$: 100% $\\to$ 0% ($p={p_fisher_str}$)",
        ha="center", va="center", fontsize=6.2, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.7)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Rate unter Evict-Source (%)")
    _fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) 4k/8k-Stabilität & Syntax-Regime-Dissoziation")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    _save_fig(fig, figdir, "fig2_cross_arch_4arm_causal")
    return {
        "figure": "fig2_cross_arch_4arm_causal",
        "v82_l3": q82_l3,
        "v83_qwen_l3": vq_l3,
        "v83_hermes_l3": vh_l3,
        "evict_silent_4k8k": b_vals_sil,
    }


def make_fig3_guard_online_and_replay_ablation(B: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib.pyplot as plt
    import numpy as np

    v82, vq, vh, v80 = B["v82"], B["v83_qwen"], B["v83_hermes"], B["v80"]
    std_r0 = v80["suites"]["std_merged"]["slices"]["residency_0_mask_on"]
    std_r1 = v80["suites"]["std_merged"]["slices"]["residency_1_mask_on"]
    std_r0_off = v80["suites"]["std_merged"]["slices"]["residency_0_mask_off"]
    std_r1_off = v80["suites"]["std_merged"]["slices"]["residency_1_mask_off"]
    fil_r0 = v80["suites"]["filler_merged"]["slices"]["residency_0_mask_on"]
    fil_r1 = v80["suites"]["filler_merged"]["slices"]["residency_1_mask_on"]
    fil_r0_off = v80["suites"]["filler_merged"]["slices"]["residency_0_mask_off"]
    fil_r1_off = v80["suites"]["filler_merged"]["slices"]["residency_1_mask_off"]

    # Exogenous grammar amplification on res0 (mask_on - mask_off baseline silent rate)
    std_amp_pp = (float(std_r0["baseline"]["silent_l2_not_l3_rate"]) - float(std_r0_off["baseline"]["silent_l2_not_l3_rate"])) * 100.0
    fil_amp_pp = (float(fil_r0["baseline"]["silent_l2_not_l3_rate"]) - float(fil_r0_off["baseline"]["silent_l2_not_l3_rate"])) * 100.0
    std_r0_off_p = exact_binomial_two_sided_p(int(std_r0_off["ps_code_v2"]["abstain_missing_evidence"]), 0)
    fil_r0_off_p = exact_binomial_two_sided_p(int(fil_r0_off["ps_code_v2"]["abstain_missing_evidence"]), 0)
    std_r1_off_p = exact_binomial_two_sided_p(int(std_r1_off["baseline"]["naive_block_trigger_count"]), 0)
    fil_r1_off_p = exact_binomial_two_sided_p(int(fil_r1_off["baseline"]["naive_block_trigger_count"]), 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.1), gridspec_kw={"width_ratios": [0.92, 1.38]})

    g_exps = [
        ("Studie 2 Qwen3.5\n(56/56; 0/168)", v82["online_guard"]),
        ("Studie 3 Qwen3.5\n(92/92; 0/313)", vq["online_guard"]),
        ("Studie 3 Hermes-3B\n(12/12; 0/22)", vh["online_guard"]),
    ]
    xg = np.arange(len(g_exps))
    wg = 0.25

    rec = [g["recall_rate"] * 100.0 for _, g in g_exps]
    rec_err_lo = [max(0.0, r - g["recall_ci"][0] * 100.0) for r, (_, g) in zip(rec, g_exps)]
    rec_err_hi = [max(0.0, g["recall_ci"][1] * 100.0 - r) for r, (_, g) in zip(rec, g_exps)]

    fp = [g["fp_rate_l3"] * 100.0 for _, g in g_exps]
    fp_err_lo = [0.0 for _ in g_exps]
    fp_err_hi = [g["fp_ci_l3"][1] * 100.0 for _, g in g_exps]
    abst = [g["abstain_rate"] * 100.0 for _, g in g_exps]

    ax1.bar(xg - wg, rec, width=wg, color=C_GREEN, yerr=[rec_err_lo, rec_err_hi], capsize=3.0, error_kw=dict(lw=0.9, ecolor=C_DARK), label="Recall Stille Fabr. (% + 95%-CI)", zorder=3)
    ax1.bar(xg, abst, width=wg, color=C_SKY, label="Gesamt-Abstain-Rate (%)", zorder=3)
    ax1.bar(xg + wg, fp, width=wg, color=C_ORANGE, yerr=[fp_err_lo, fp_err_hi], capsize=3.0, error_kw=dict(lw=0.9, ecolor=C_DARK), label="Fehlalarm auf $L_3$ (% + 95%-CI)", zorder=3)

    for i, (_r_v, a_v, _f_v, (_, g)) in enumerate(zip(rec, abst, fp, g_exps)):
        ax1.text(i - wg, 102.0, "100,0%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_GREEN)
        ax1.text(i, a_v + 2.2, f"{_de_fig(a_v, 1)}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_BLUE)
        ax1.text(i + wg, g["fp_ci_l3"][1] * 100.0 + 2.2, "0,0%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_ORANGE)

    ax1.set_xticks(xg)
    ax1.set_xticklabels([lbl for lbl, _ in g_exps], fontsize=6.9)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Rate (%)")
    _fmt_pct_axis(ax1, "y")
    ax1.set_title("(a) Online Guard auf Tesla T4 (0 uncaught)")
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95)

    cats_b = [
        f"Std res0\n(n={std_r0['n_rows']})",
        f"Filler res0\n(n={fil_r0['n_rows']})",
        f"Std res1 FRR\n(n={std_r1['n_rows']:,})".replace(",", " "),
        f"Filler res1 FRR\n(n={fil_r1['n_rows']:,})".replace(",", " "),
    ]
    xb = np.arange(len(cats_b))
    wb = 0.25

    bar1 = [
        std_r0["baseline"]["silent_l2_not_l3_rate"] * 100.0,
        fil_r0["baseline"]["silent_l2_not_l3_rate"] * 100.0,
        std_r1["baseline"]["naive_block_trigger_rate"] * 100.0,
        fil_r1["baseline"]["naive_block_trigger_rate"] * 100.0,
    ]
    bar2 = [
        std_r0["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"] * 100.0,
        fil_r0["ablation_unkeyed_context_bloom"]["silent_l2_not_l3_rate"] * 100.0,
        0.0,
        0.0,
    ]
    bar3 = [
        std_r0["ps_code_v2"]["silent_l2_not_l3_rate"] * 100.0,
        fil_r0["ps_code_v2"]["silent_l2_not_l3_rate"] * 100.0,
        std_r1["ps_code_v2"]["abstention_rate"] * 100.0,
        fil_r1["ps_code_v2"]["abstention_rate"] * 100.0,
    ]

    ax2.bar(xb[:2] - wb, bar1[:2], width=wb, color=C_RED, label="Basis still (res0) / Naiv-FRR (res1)", zorder=3)
    ax2.bar(xb[:2], bar2[:2], width=wb, color=C_AMBER, label="Ablation: Ungeschlüsselter Bloom (res0)", zorder=3)
    ax2.bar(xb[:2] + wb, bar3[:2], width=wb, color=C_GREEN, label="PS-Code v2: Still (res0) / FRR (res1)", zorder=3)
    ax2.bar(xb[2:] - 0.14, bar1[2:], width=wb, color=C_RED, zorder=3)
    ax2.bar(xb[2:] + 0.14, bar3[2:], width=wb, color=C_GREEN, zorder=3)

    for i in range(2):
        ax2.text(i - wb, bar1[i] + 1.8, f"{_de_fig(bar1[i], 1)}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_RED)
        ax2.text(i, bar2[i] + 1.8, f"{_de_fig(bar2[i], 1)}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_ORANGE)
        ax2.text(i + wb, bar3[i] + 1.8, f"{_de_fig(bar3[i], 1)}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_GREEN)
    for i in (2, 3):
        ax2.text(i - 0.14, bar1[i] + 1.8, f"{_de_fig(bar1[i], 1)}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_RED)
        ax2.text(i + 0.14, bar3[i] + 1.8, f"{_de_fig(bar3[i], 1)}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_GREEN)

    ax2.axvline(1.5, color=C_GRAY, ls="--", lw=0.9)
    tax = std_r0["oov_vs_context_swap_boundary"]
    btax = tax["boundary_taxonomy_counts"]
    res1_tot = f"{std_r1['n_rows'] + fil_r1['n_rows']:,}".replace(",", " ")
    ax2.text(
        2.5, 76.0,
        f"Std res0 Restlücke ({std_r0['ps_code_v2']['silent_l2_not_l3_count']}/{std_r0['n_rows']} = {_de_fig(std_r0['ps_code_v2']['silent_l2_not_l3_rate']*100, 1)}%):\n"
        f"{btax['residual_exempt_numeric_miss']} num. befreit + {btax['residual_in_enum_confusion']} In-Enum (0 Bloom-Koll.)\n"
        f"Swap-Catch: {_de_fig(tax['context_swap_caught_by_unkeyed_bloom_rate']*100, 1)}% -> {_de_fig(tax['context_swap_caught_by_role_bloom_rate']*100, 1)}%\n"
        f"Wrong-Tool: {_de_fig(tax['wrong_tool_caught_by_unkeyed_bloom_count']/tax['wrong_tool_in_catalog_total']*100, 1)}% -> 100,0%\n"
        f"res1 (n={res1_tot}): 0,0% FRR",
        ha="center", va="center", fontsize=6.2, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_GREEN, lw=0.8),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=6.7)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Stille Fabr. / Fehlalarmrate FRR (%)")
    _fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) Blinder Studie-4-Replay (NVIDIA L4 -> CPU): Ablation & FRR")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    _save_fig(fig, figdir, "fig3_guard_online_and_replay_ablation")
    return {
        "figure": "fig3_guard_online_and_replay_ablation",
        "online_recall": rec,
        "online_fp": fp,
        "online_abstain": abst,
        "replay_bars": {"baseline_or_naive": bar1, "unkeyed": bar2, "ps_code_v2": bar3},
    }


def make_fig4_formal_boundary_and_guard_arch(B: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12.2, 4.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    # Top Pipeline: Two-Tier Threat Model + PS-Code v2 + SL_2 (opt. Spin(4)) + Atomic Lockstep (y = 28..47)
    top_cards = [
        (
            1.5, 22.0, C_BLUE, "#EFF6FF",
            "1. Transklusion & Span-Custody",
            "Rollen-Paare (arg_role, canon_val)\naus Query & strukt. Observationen;\nC=16-Block-Mapping je Span\n(ohne Telemetrie-Rauschen)",
        ),
        (
            26.2, 22.5, C_SKY, "#F0F9FF",
            "2. Zwei-Stufen-Header (16+32 B)",
            "Bedr. I (16 B): GF(2) + Rollen-Bloom\nBedr. II (32 B primär, 0,006%):\n• 32 B $\\mathrm{SL}_2(\\mathrm{GF}(2^{61}{-}1))$ (HMAC, det=1)\n• opt. 32 B $\\mathrm{Spin}(4)$ (FP32-Check)",
        ),
        (
            51.4, 22.5, C_ORANGE, "#FFF7ED",
            "3. Prüfung & Lockstep",
            "Syndrom $\\Delta\\sigma_p \\neq 0$ + Rollen-Bloom\n+ nicht-abelsche Reihenfolge-Holonomie\n• GF(2) abelsch: 0/576 Studie-5-Permut.\n• $\\mathrm{SL}_2$ allein: 576/576, 0-Res.-Rollback",
        ),
        (
            76.6, 21.9, C_GREEN, "#ECFDF5",
            "4. 3-Wege-Erhaltung (Prop. 4.1)",
            "allow + abstain + denied == total\n• 0,0% FP (T4 Online & L4-Replay)\n• Zero-Copy-Radix-Fork (0 Kopien)\n• Atomarer Earley/DFA-Rollback",
        ),
    ]

    for i_card, (x0, width, ec, fc, title, body) in enumerate(top_cards):
        card = FancyBboxPatch((x0, 28.0), width, 19.0, boxstyle="round,pad=0.5,rounding_size=1.1", lw=1.5, ec=ec, fc=fc)
        ax.add_patch(card)
        ax.text(x0 + width / 2.0, 44.8, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec)
        ax.plot([x0 + 0.8, x0 + width - 0.8], [42.6, 42.6], color=ec, lw=0.8, alpha=0.55)
        ax.text(x0 + width / 2.0, 35.1, body, ha="center", va="center", fontsize=(6.75 if i_card == 1 else 6.35), color=C_DARK, linespacing=1.38)

    for ax_x in (23.7, 48.9, 74.1):
        ax.annotate("", xy=(ax_x + 2.3, 37.5), xytext=(ax_x - 0.1, 37.5), arrowprops=dict(arrowstyle="->", lw=1.9, color=C_DARK))

    # Bottom 3 Verification Tier Boxes (y = 2.0..24.0)
    l81 = B["lean81"]
    v87, v88, v90, d1m, lk = B["v87"], B["v88_l4"], B["v90"], B["dst1m"], B["lock50k"]
    lean_core_tot = B["lean_new_sl2_count"] + B["lean_fail_loud_count"] + B["lean_pbf_count"]

    b1 = FancyBboxPatch((1.5, 2.0), 30.8, 22.0, boxstyle="round,pad=0.5,rounding_size=1.1", lw=1.4, ec=C_BLUE, fc="#F8FAFC")
    ax.add_patch(b1)
    ax.text(16.9, 21.8, f"Lean 4 v4.36.0 ({lean_core_tot} Kern-Thm., 0 sorry)", ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_BLUE)
    ax.plot([2.5, 31.3], [19.8, 19.8], color=C_BLUE, lw=0.8, alpha=0.5)
    ax.text(
        16.9, 10.8,
        f"• {B['lean_new_sl2_count']} pure-Init JufoV6.SL2Prop41:\n"
        f"  Prop. 4.1, $\\mathrm{{SL}}_2$-Rollback, XOR-Blindheit\n"
        f"• {B['lean_fail_loud_count']}/{l81['module_theorem_counts']['ApexOmega.V81.FailLoudBudgetAndSmallCoreQR']} Überlauf + {B['lean_pbf_count']} C=16-Packung\n"
        f"  (Repo gesamt: {B['lean_unique_total']} in {B['lean_manifest_count']} Manif.)\n"
        f"• Grenze: kein SHA-256/Bloom,\n"
        f"  $\\mathrm{{Spin}}(4)$-FP32 oder NF4-Kernel",
        ha="center", va="center", fontsize=6.05, color=C_DARK, linespacing=1.38,
    )

    b2 = FancyBboxPatch((34.6, 2.0), 30.8, 22.0, boxstyle="round,pad=0.5,rounding_size=1.1", lw=1.4, ec=C_PURPLE, fc="#FDF4FF")
    ax.add_patch(b2)
    ax.text(50.0, 21.8, "CPU-Simulatoren & Baseline v2", ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_PURPLE)
    ax.plot([35.6, 64.4], [19.8, 19.8], color=C_PURPLE, lw=0.8, alpha=0.5)
    ax.text(
        50.0, 10.8,
        f"• Python-DST: 100k Seeds (0/100k GF(2)\n"
        f"  vs. 100k/100k $\\mathrm{{SL}}_2$/$\\mathrm{{Spin}}(4)$)\n"
        f"• Rust-DST: 1M Seeds ({_de_fig(d1m['rust_dst_wall_s'], 2)} s, 0 Faults,\n"
        f"  3,2M Adv., 2M Rep., w=1/4/8 ident.)\n"
        f"• Lockstep: 50k Traces (0 Desyncs)\n"
        f"• CPU-Baseline v2: N=4 096 (keyed\n"
        f"  HMAC/BLAKE2b + FIFO vs. $\\mathrm{{SL}}_2$)",
        ha="center", va="center", fontsize=6.0, color=C_DARK, linespacing=1.34,
    )

    std_r0 = B["v80"]["suites"]["std_merged"]["slices"]["residency_0_mask_on"]
    btax = std_r0["oov_vs_context_swap_boundary"]["boundary_taxonomy_counts"]
    b3 = FancyBboxPatch((67.7, 2.0), 30.8, 22.0, boxstyle="round,pad=0.5,rounding_size=1.1", lw=1.4, ec=C_RED, fc="#FEF2F2")
    ax.add_patch(b3)
    ax.text(83.1, 21.8, "GPU-Kerne & empirische Grenzen", ha="center", va="center", fontsize=7.15, fontweight="bold", color=C_RED)
    ax.plot([68.7, 97.5], [19.8, 19.8], color=C_RED, lw=0.8, alpha=0.5)
    b32_v90 = _de_fig(v90["headline_b32"]["steady_state_step_per_seq_us"], 4)
    b32_87 = _de_fig(v87["bench_b32"]["step_cmp_per_seq_us"], 4)
    b32_88 = _de_fig(v88["bench_b32"]["step_cmp_per_seq_us"], 4)
    ax.text(
        83.1, 10.8,
        f"• Studie 5 $B_{{\\mathrm{{batch}}}}=32$: {b32_87} / {b32_88} $\\mu$s/Seq.\n"
        f"  (RTX 5060 / L4, 693/693, 0% FRR)\n"
        f"• Seitenpuffer-Kern (nur RTX 5060):\n"
        f"  {b32_v90} $\\mu$s/Seq., 0/30k Dauerl.-Faults\n"
        f"• Studie-4-Restlücke ({std_r0['ps_code_v2']['silent_l2_not_l3_count']}/{std_r0['n_rows']} = {_de_fig(std_r0['ps_code_v2']['silent_l2_not_l3_rate']*100, 1)}%):\n"
        f"  {btax['residual_exempt_numeric_miss']} num. befreit + {btax['residual_in_enum_confusion']} In-Enum (0 Bloom-Koll.)",
        ha="center", va="center", fontsize=6.0, color=C_DARK, linespacing=1.38,
    )

    ax.set_title(
        f"Architektur: Zwei-Stufen-Schutz, Simulatoren und Lean-4-Grenze ({lean_core_tot} Kern-Thm.; Repo: {B['lean_unique_total']})",
        pad=6,
    )
    _save_fig(fig, figdir, "fig4_formal_boundary_and_guard_arch")
    return {
        "figure": "fig4_formal_boundary_and_guard_arch",
        "lean_fail_loud_theorems": B["lean_fail_loud_count"],
        "lean_v81_total": l81["theorem_count"],
        "lean_unique_total": B["lean_unique_total"],
        "residual_std_res0": std_r0["ps_code_v2"]["silent_l2_not_l3_count"],
        "v87_s8_perm_total": v87["s8"]["n_perm_total"],
        "v90_b32_seq_us": v90["headline_b32"]["steady_state_step_per_seq_us"],
        "dst1m_seeds": d1m["seeds_executed"],
        "lock50k_traces": lk["traces_executed"],
    }


def generate_all_artifacts(B: Dict[str, Any], outdir: Path) -> Dict[str, Any]:
    _setup_mpl()
    figdir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    num_tex = build_numbers_tex(B)
    tbl_tex = build_tables_tex(B)
    (outdir / "v6_numbers.tex").write_text(num_tex, encoding="utf-8", newline="\n")
    (outdir / "v6_tables.tex").write_text(tbl_tex, encoding="utf-8", newline="\n")

    fig_dumps = {
        "fig1_paradox_mdl_scissor": make_fig1_paradox_mdl_scissor(B, figdir),
        "fig2_cross_arch_4arm_causal": make_fig2_cross_arch_4arm_causal(B, figdir),
        "fig3_guard_online_and_replay_ablation": make_fig3_guard_online_and_replay_ablation(B, figdir),
        "fig4_formal_boundary_and_guard_arch": make_fig4_formal_boundary_and_guard_arch(B, figdir),
    }
    for stem, payload in fig_dumps.items():
        (figdir / f"{stem}.data.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    out_files = [
        outdir / "v6_numbers.tex",
        outdir / "v6_tables.tex",
    ]
    for stem in fig_dumps:
        out_files.extend([figdir / f"{stem}.pdf", figdir / f"{stem}.png", figdir / f"{stem}.data.json"])

    manifest = {
        "schema": "jufo.v6_causal_guard.paper_artifacts/1",
        "source_sha256": B["source_sha256"],
        "output_sha256": {
            (OUTDIR.relative_to(REPO) / p.relative_to(outdir)).as_posix(): sha256_file(p)
            for p in out_files
        },
        "summary_checks": {
            "v81_n": B["v81"]["n_rows"],
            "v82_n": B["v82"]["n_rows"],
            "v83_qwen_n": B["v83_qwen"]["n_rows"],
            "v83_hermes_n": B["v83_hermes"]["n_rows"],
            "v80_std_n": B["v80"]["suites"]["std_merged"]["n_rows"],
            "v80_filler_n": B["v80"]["suites"]["filler_merged"]["n_rows"],
            "v80_mask_on_n": B["v80_mask_on_n"],
            "v80_mask_off_n": B["v80_mask_off_n"],
            "v80_total_n": B["v80_mask_on_n"] + B["v80_mask_off_n"],
            "lean_old_unique": B["lean_old_unique"],
            "lean_new_sl2_count": B["lean_new_sl2_count"],
            "lean_unique_total": B["lean_unique_total"],
            "lean_manifest_count": B["lean_manifest_count"],
            "lean_v81_total": B["lean81"]["theorem_count"],
            "lean_fail_loud_count": B["lean_fail_loud_count"],
            "cpu_base_n_pages": int(B["cpu_base"]["n_pages"]),
            "cpu_base_swaps": int(B["cpu_base"]["order_swap_detection"]["total_trials"]),
            "v87_s8_total_rows": B["v87"]["s8"]["n_total_rows"],
            "v87_s8_perm_breakdown": {
                "arg_swaps": B["v87"]["s8"]["n_arg_swaps"],
                "turn_inversions": B["v87"]["s8"]["n_turn_inversions"],
                "intra_page_tampers": B["v87"]["s8"]["n_intra_page_tampers"],
            },
            "v88_l4_s8_combined_caught": B["v88_l4"]["s8"]["combined_caught"],
            "v90_soak_faults": int(B["v90"]["total_soak_faults"]),
            "dst100k_seeds": int(B["dst100k"]["seeds_executed"]),
            "dst1m_seeds": int(B["dst1m"]["seeds_executed"]),
            "lock50k_traces": int(B["lock50k"]["traces_executed"]),
        },
    }
    (outdir / "v6_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {"numbers": num_tex, "tables": tbl_tex, "fig_dumps": fig_dumps, "manifest": manifest}


# ---------------------------------------------------------------------------
# Offline Selftests (--selftest)
# ---------------------------------------------------------------------------

def _assert_no_forbidden_terms(text: str, label: str) -> None:
    for term in FORBIDDEN_SINGLE_THESIS_TERMS:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.IGNORECASE) if term not in ("REACH", "FLM", "TALA") else re.search(rf"\b{re.escape(term)}\b", text):
            raise AssertionError(f"Forbidden single-thesis/placeholder term {term!r} found in {label}")
    # Also guard substring forms such as live_factored / sinkstate / SM120 / 89,6 / 475/530
    for term in ("StateTier", "Two-Thin-QR", "TwoThinQR", "Cauchy", "SM120", "sinkstate", "live_factored", "OmegaV29", "statetrack_s4", "475/530", "89,6", "Omega-Unity", "InfiLoop", "MuonQ", "NVFP4"):
        if term.lower() in text.lower():
            raise AssertionError(f"Forbidden substring term {term!r} found in {label}")


def run_selftest() -> int:
    if "torch" in sys.modules:
        print("SELFTEST FAIL: torch imported", file=sys.stderr)
        return 1
    if "scipy" in sys.modules:
        print("SELFTEST FAIL: scipy imported", file=sys.stderr)
        return 1

    lo0, hi0 = wilson_ci(0, 168)
    assert abs(lo0) < 1e-12 and 0.02 < hi0 < 0.023, (lo0, hi0)
    assert abs(exact_binomial_two_sided_p(86, 0) - 2.0 * (0.5 ** 86)) < 1e-35
    assert abs(exact_binomial_two_sided_p(336, 0) - 2.0 * (0.5 ** 336)) < 1e-110
    p_fisher = exact_fisher_two_sided(22, 0, 0, 12)
    assert abs(p_fisher - 1.0 / math.comb(34, 12)) < 1e-15, p_fisher

    assert de_pct(0.884615, 2) == r"88,46\,\%"
    assert de_pp(-65.625, 2, True, True) == r"$-$65,62\,pp"
    assert de_int(2386) == r"2\,386"
    assert de_int_str("2305843009213693951") == r"2\,305\,843\,009\,213\,693\,951"

    B = collect_bundle()
    assert B["v81"]["modes"]["evict_source_span"]["silent_k"] == 86
    assert B["v82"]["online_guard"]["n_caught"] == 56 and B["v82"]["online_guard"]["n_fp"] == 0
    assert B["v82"]["online_guard"]["n_safe_l2"] == 168
    assert B["v82"]["online_guard"]["fp_ci_safe_l2"] == wilson_ci(0, 168)
    assert B["v80_mask_on_n"] == 4788 and B["v80_mask_off_n"] == 4788
    assert B["v80_raw_audit"]["tot_think_off"] == 4788 and B["v80_raw_audit"]["tot_think_on"] == 0
    assert B["v80_raw_audit"]["std_merged"]["res1_mask_off"]["naive_on_l2_k"] == 245
    assert B["v80_raw_audit"]["std_merged"]["res1_mask_off"]["naive_on_l2_n"] == 669
    assert B["v80_raw_audit"]["filler_merged"]["res1_mask_off"]["naive_on_l2_k"] == 161
    assert B["v80_raw_audit"]["filler_merged"]["res1_mask_off"]["naive_on_l2_n"] == 507
    assert B["lean_old_unique"] == 193 and B["lean_new_sl2_count"] == 12 and B["lean_unique_total"] == 205
    assert B["lean_new_sl2_count"] + B["lean_fail_loud_count"] + B["lean_pbf_count"] == 30
    assert B["lean_manifest_count"] == 9
    assert B["cpu_base"]["schema"] == "jufo.v6.cpu_baselines.sl2_vs_hash_chain/2"
    assert int(B["cpu_base"]["repeats"]) == 25 and int(B["cpu_base"]["warmup"]) == 5
    assert int(B["cpu_base"]["order_swap_detection"]["schemes"]["sl2"]["detected_total"]) == 1000
    assert int(B["cpu_base"]["order_swap_detection"]["schemes"]["hmac_sha256"]["detected_total"]) == 1000
    assert int(B["cpu_base"]["order_swap_detection"]["schemes"]["blake2b_256_keyed"]["detected_total"]) == 1000
    assert int(B["cpu_base"]["order_swap_detection"]["schemes"]["xor_64"]["detected_total"]) == 0
    assert B["v83_qwen"]["online_guard"]["n_caught"] == 92 and B["v83_qwen"]["online_guard"]["n_fp"] == 0
    assert B["v83_qwen_surviving_l3_count"] == 7
    assert B["v83_hermes"]["online_guard"]["n_caught"] == 12 and B["v83_hermes"]["online_guard"]["n_fp"] == 0
    assert B["freg_counts"] == (27, 2, 29, 47, 31)
    assert B["v87"]["s8"]["n_arg_swaps"] == 192
    assert B["v87"]["s8"]["n_turn_inversions"] == 360
    assert B["v87"]["s8"]["n_intra_page_tampers"] == 24
    assert B["v87"]["s8"]["combined_caught"] == 693
    assert B["v88_l4"]["s8"]["combined_caught"] == 693
    assert int(B["v90"]["total_soak_faults"]) == 0
    assert int(B["dst100k"]["seeds_executed"]) == 100000
    assert int(B["dst1m"]["seeds_executed"]) == 1000000
    assert int(B["lock50k"]["traces_executed"]) == 50000

    with tempfile.TemporaryDirectory() as td:
        res = generate_all_artifacts(B, Path(td))
        _assert_no_forbidden_terms(res["numbers"], "v6_numbers.tex")
        _assert_no_forbidden_terms(res["tables"], "v6_tables.tex")
        _assert_no_forbidden_terms(json.dumps(res["manifest"], ensure_ascii=False, allow_nan=False), "v6_manifest.json")
        for stem, payload in res["fig_dumps"].items():
            _assert_no_forbidden_terms(json.dumps(payload, ensure_ascii=False, allow_nan=False), f"{stem}.data.json")
        for cmd in (
            r"\vSixTableFrontier",
            r"\vSixTableCausalFourArm",
            r"\vSixTableOnlineGuard",
            r"\vSixTableReplayAndAblation",
            r"\vSixTableNonAbelianVerification",
            r"\vSixTableCpuBaselines",
            r"\vSixTableFormalAndArtifacts",
        ):
            assert cmd in res["tables"], f"Missing table macro {cmd}"
        assert "0/224" not in res["numbers"] and "0/224" not in res["tables"]
        assert "\\resizebox" not in res["tables"], "Found forbidden \\resizebox in v6_tables.tex"
        assert "(\\texttt{B=32})" not in res["tables"], "Found stale (B=32) notation in v6_tables.tex"
        assert "\\multicolumn{2}{c}{\\vSixCpuBaseAppSLTwoHmacUs{}" in res["tables"], "Table 9 Append row must merge SL_2 columns"
        assert "\\newcommand{\\vSixSLTwoOverheadQwenPct}{0,006\\,\\%}" in res["numbers"]
        assert "\\newcommand{\\vSixReplayStdOnResOneLTwoNaiveDropPP}{$-$35,26\\,pp}" in res["numbers"]
        assert "\\newcommand{\\vSixReplayFilOnResOneLTwoNaiveDropPP}{$-$32,98\\,pp}" in res["numbers"]
        assert "\\vSixVEightTwoGuardPreservedK{}" in res["tables"], "tab:v6-online-guard must emit 168/168 macro"
        assert "\\newcommand{\\vSixVEightTwoGuardPreservedK}{168/168}" in res["numbers"]
        assert "\\vFive" not in res["numbers"] and "\\vFive" not in res["tables"]
        assert len(res["fig_dumps"]) == 4

    print(
        "make_jufo_v6_causal_guard --selftest: PASS "
        f"(torch=False, scipy=False, T4_rows={B['v81']['n_rows']+B['v82']['n_rows']+B['v83_qwen']['n_rows']+B['v83_hermes']['n_rows']}, "
        f"S8_perm={B['v87']['s8']['n_arg_swaps']}+{B['v87']['s8']['n_turn_inversions']}+{B['v87']['s8']['n_intra_page_tampers']}=576, "
        f"V90_b32={B['v90']['headline_b32']['steady_state_step_per_seq_us']}us, DST1M=1M, Lock50k=50k, isolation=OK)"
    )
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv)
    if not (ns.write or ns.check or ns.selftest):
        ns.check = True

    if ns.selftest:
        return run_selftest()

    B = collect_bundle()
    if ns.write:
        res = generate_all_artifacts(B, OUTDIR)
        print(
            f"make_jufo_v6_causal_guard --write: OK "
            f"({len(res['fig_dumps'])} figures, v6_numbers.tex, v6_tables.tex, v6_manifest.json)"
        )
        return 0

    if not MANIFEST_PATH.is_file():
        print(f"make_jufo_v6_causal_guard --check: FAIL missing {MANIFEST_PATH}", file=sys.stderr)
        return 1
    stored = load_json(MANIFEST_PATH)
    if stored.get("source_sha256") != B["source_sha256"]:
        print("make_jufo_v6_causal_guard --check: FAIL source SHA-256 drift", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as td:
        res = generate_all_artifacts(B, Path(td))

    for fn, exp_txt in (("v6_numbers.tex", res["numbers"]), ("v6_tables.tex", res["tables"])):
        p = OUTDIR / fn
        if not p.is_file() or p.read_text(encoding="utf-8") != exp_txt:
            print(f"make_jufo_v6_causal_guard --check: FAIL drift in {p}", file=sys.stderr)
            return 1
    for stem, payload in res["fig_dumps"].items():
        dj = FIGDIR / f"{stem}.data.json"
        pdf_p = FIGDIR / f"{stem}.pdf"
        png_p = FIGDIR / f"{stem}.png"
        if not dj.is_file() or not pdf_p.is_file() or not png_p.is_file():
            print(f"make_jufo_v6_causal_guard --check: FAIL missing figure artifact {stem}", file=sys.stderr)
            return 1
        if pdf_p.stat().st_size == 0 or png_p.stat().st_size == 0:
            print(f"make_jufo_v6_causal_guard --check: FAIL empty figure {stem}", file=sys.stderr)
            return 1
        if load_json(dj) != json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False)):
            print(f"make_jufo_v6_causal_guard --check: FAIL data.json drift in {dj}", file=sys.stderr)
            return 1

    stored_out = stored.get("output_sha256", {})
    exp_out = res["manifest"]["output_sha256"]
    if set(stored_out.keys()) != set(exp_out.keys()):
        print("make_jufo_v6_causal_guard --check: FAIL output manifest key-set mismatch", file=sys.stderr)
        return 1
    for rel, expected_sha in stored_out.items():
        fp = REPO / rel
        if not fp.is_file() or sha256_file(fp) != expected_sha:
            print(f"make_jufo_v6_causal_guard --check: FAIL output SHA mismatch for {rel}", file=sys.stderr)
            return 1
    print(f"make_jufo_v6_causal_guard --check: OK ({len(res['fig_dumps'])} figures & manifest verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
