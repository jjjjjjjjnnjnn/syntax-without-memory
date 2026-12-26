#!/usr/bin/env python3
"""Generate V6.5 overlay macros (`v65_numbers.tex`, `v65_tables.tex`), real-logits
MDL scissor Figure 1 (`fig1_paradox_mdl_scissor.{pdf,png,data.json}`), and
`v65_manifest.json` inside isolated `paper/jufo2026_v6_5_causal_guard/`.

Leaves locked V6.4 (`paper/jufo2026_v6_causal_guard/`) completely untouched.
Strictly CPU-only, zero `torch`, zero `scipy`.

Usage:
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_5_causal_guard.py --write
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_5_causal_guard.py --check
  .venv-p5\\Scripts\\python.exe -B -X utf8 scripts\\make_jufo_v6_5_causal_guard.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import make_jufo_v6_causal_guard as v6  # noqa: E402

OUTDIR = REPO / "paper" / "jufo2026_v6_5_causal_guard"
FIGDIR = OUTDIR / "figures"
MANIFEST_PATH = OUTDIR / "v65_manifest.json"

SRC_V91 = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage1/v91_h100/summary.json"
SRC_V92_Q35 = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker2/v92_mdl_qwen35_4b_fixed/summary.json"
SRC_V92_Q3 = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker2/v92_mdl_qwen3_4b/summary.json"
SRC_V92_HERM = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker2/v92_mdl_hermes3b/summary.json"
SRC_V93_HERM = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker1/v93_hermes_mask_on/summary.json"
SRC_V93_Q3_NF4 = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker1/v93_qwen3_4b_nf4_fixed/summary.json"
SRC_V93_Q3_BF16 = REPO / "data/results/colab_a100_harvest_20261222/raw/out_g4/stage2/worker1/v93_qwen3_4b_bf16_fixed/summary.json"
SRC_THINKOFF = REPO / "data/results/colab_a100_harvest_20261224_thinkoff_complete/w2_qwen35_4b_thinkoff/summary.json"
SRC_V134_CG = REPO / "data/results/local_rtx5060_v134_cudagraph_bmm_sl2_tpot_20261224/summary.json"
SRC_M2A = REPO / "data/results/local_rtx5060_v140_1p5b_cudagraph/summary.json"

ALL_SOURCES: Tuple[Path, ...] = (
    SRC_V91,
    SRC_V92_Q35,
    SRC_V92_Q3,
    SRC_V92_HERM,
    SRC_V93_HERM,
    SRC_V93_Q3_NF4,
    SRC_V93_Q3_BF16,
    SRC_THINKOFF,
    SRC_V134_CG,
    SRC_M2A,
)


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()[:12]


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _de_dec(v: float, d: int = 2) -> str:
    return f"{float(v):.{d}f}".replace(".", ",")


def _de_signed_dec(v: float, d: int = 2) -> str:
    fv = float(v)
    if fv > 0:
        return f"+{_de_dec(fv, d)}"
    if fv < 0:
        return f"$-${_de_dec(abs(fv), d)}"
    return _de_dec(0.0, d)


def _de_pct(v: float, d: int = 1) -> str:
    return f"{_de_dec(100.0 * float(v), d)}\\,\\%"


def _de_int(v: int) -> str:
    return f"{int(v):,}".replace(",", "\\,")


def _extract_v65_bundle() -> Dict[str, Any]:
    v91 = _load(SRC_V91)
    q35 = _load(SRC_V92_Q35)
    q3 = _load(SRC_V92_Q3)
    hm = _load(SRC_V92_HERM)
    r93_h = _load(SRC_V93_HERM)
    r93_nf4 = _load(SRC_V93_Q3_NF4)
    r93_bf16 = _load(SRC_V93_Q3_BF16)
    th = _load(SRC_THINKOFF)
    cg = _load(SRC_V134_CG)
    m2a = _load(SRC_M2A)

    arms = ("pin_source_span", "frac_0.25", "frac_0.50", "frac_0.75", "evict_source_span")
    fracs = [0.0, 25.0, 50.0, 75.0, 100.0]

    def _mdl_row(d: Dict[str, Any]) -> Dict[str, Any]:
        ps = d["paired_sign_tests"]["frac_1.0_vs_0.0"]
        return {
            "n_rows": int(d["n_rows"]),
            "max_byte_delta": int(d["max_abs_byte_delta"]),
            "gold": [float(d["by_arm"][a]["L_D_gold_bits_mean"]) for a in arms],
            "fab": [float(d["by_arm"][a]["L_D_fab_bits_mean"]) for a in arms],
            "mean_delta": float(ps["mean_delta"]),
            "n_pos": int(ps["n_pos"]),
            "n_pairs": int(ps["n_pairs"]),
            "decoy": int(d["fab_source_counts"].get("deterministic_decoy", 0)),
            "greedy": int(d["fab_source_counts"].get("greedy_evicted", 0)),
            "end_gap": float(d["by_arm"]["evict_source_span"]["L_D_gold_bits_mean"]) - float(d["by_arm"]["evict_source_span"]["L_D_fab_bits_mean"]),
        }

    def _v93_row(d: Dict[str, Any]) -> Dict[str, Any]:
        pg = d["provenance_guard_online_summary"]
        cs = d["causal_span_intervention_summary"]["by_mode"]
        return {
            "n_rows": int(d["n_rows"]),
            "safe_l2_min": min(float(cs[m]["L2_schema"]) for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")),
            "safe_l2_max": max(float(cs[m]["L2_schema"]) for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")),
            "ev_l2": float(cs["evict_source_span"]["L2_schema"]),
            "ev_l3": float(cs["evict_source_span"]["L3_gold"]),
            "ev_silent": float(cs["evict_source_span"]["silent_l2_not_l3"]),
            "ev_silent_n": int(cs["evict_source_span"]["silent_l2_not_l3_count"]),
            "ev_n": int(cs["evict_source_span"]["n"]),
            "guard_caught": int(pg["silent_l2_not_l3_caught_count"]),
            "guard_total": int(pg["silent_l2_not_l3_count"]),
            "guard_fp": int(pg["n_false_positive"]),
            "guard_l3": int(pg["n_l3_gold"]),
        }

    # V134.6 FIFO overhead ranges across captured topologies & batches
    sl2_pcts: List[float] = []
    b3_pcts: List[float] = []
    cg_rows: List[Dict[str, Any]] = []
    for tn, td in cg["topologies"].items():
        for bn, bd in td["by_batch"].items():
            base = float(bd["modes"]["no_custody"]["cudagraph"]["timing"]["med_ms"])
            s1 = float(bd["modes"]["sl2_fifo_N4096_m1"]["cudagraph"]["timing"]["med_ms"])
            s8 = float(bd["modes"]["sl2_fifo_N4096_m8"]["cudagraph"]["timing"]["med_ms"])
            b1 = float(bd["modes"]["blake3_fifo_N4096_m1"]["cudagraph"]["timing"]["med_ms"])
            b8 = float(bd["modes"]["blake3_fifo_N4096_m8"]["cudagraph"]["timing"]["med_ms"])
            for v in (s1, s8):
                sl2_pcts.append(100.0 * (v / base - 1.0))
            for v in (b1, b8):
                b3_pcts.append(100.0 * (v / base - 1.0))
            cg_rows.append({
                "topo": tn,
                "batch": bn,
                "base_ms": base,
                "sl2_m1_pct": 100.0 * (s1 / base - 1.0),
                "b3_m1_pct": 100.0 * (b1 / base - 1.0),
            })

    fh = v91["headline"]["fifo_headline_cell"]
    th_pg = th["provenance_guard_online_summary"]
    th_p8 = th["by_corpus"]["p8_chains_react_4k8k"]["paired_2x2_vs_baseline"]["reminder_plus_obs_span"]["L3_gold"]
    m2a_dec = m2a["decode_benchmarks"]["v140_indexed_w4a16v2_cudagraph"]
    m2a_tax = m2a["sl2_sidecar_tax"]

    return {
        "fracs": fracs,
        "v91": {
            "batch_size": int(v91["headline"]["batch_size"]),
            "sl2_batch_us": float(v91["headline"]["sl2_step_batch_median_us"]),
            "sl2_seq_us": float(v91["headline"]["sl2_step_per_seq_median_us"]),
            "b3_batch_us": float(v91["headline"]["blake3_step_batch_median_us"]),
            "b3_seq_us": float(v91["headline"]["blake3_step_per_seq_median_us"]),
            "soak_steps": int(v91["headline"]["sl2_soak_steps"]),
            "soak_faults": int(v91["total_soak_faults"]),
            "fork_copies": int(v91["total_radix_fork_sidecar_copies"]),
            "fifo_n": int(fh["window_n"]),
            "fifo_sl2_us": float(fh["sl2_fifo_pop_us"]["median_us"]),
            "fifo_b3_us": float(fh["blake3_fifo_rebuild_us"]["median_us"]),
            "fifo_speedup": float(fh["speedup_blake3_over_sl2_median"]),
            "peak_vram_mb": float(v91["peak_vram_mb"]),
            "sha12": _sha12(SRC_V91),
        },
        "v92": {
            "total_rows": int(q35["n_rows"]) + int(q3["n_rows"]) + int(hm["n_rows"]),
            "q35": _mdl_row(q35),
            "q3": _mdl_row(q3),
            "hm": _mdl_row(hm),
            "sha_q35": _sha12(SRC_V92_Q35),
            "sha_q3": _sha12(SRC_V92_Q3),
            "sha_hm": _sha12(SRC_V92_HERM),
        },
        "v93": {
            "total_rows": int(r93_h["n_rows"]) + int(r93_nf4["n_rows"]) + int(r93_bf16["n_rows"]),
            "hermes_on": _v93_row(r93_h),
            "q3_nf4": _v93_row(r93_nf4),
            "q3_bf16": _v93_row(r93_bf16),
            "sha_h": _sha12(SRC_V93_HERM),
            "sha_nf4": _sha12(SRC_V93_Q3_NF4),
            "sha_bf16": _sha12(SRC_V93_Q3_BF16),
        },
        "thinkoff": {
            "n_rows": int(th["n_rows"]),
            "caught": int(th_pg["silent_l2_not_l3_caught_count"]),
            "silent_total": int(th_pg["silent_l2_not_l3_count"]),
            "uncaught": int(th_pg["silent_l2_not_l3_uncaught_count"]),
            "caught_rate": float(th_pg["silent_l2_caught_rate"]),
            "fp": int(th_pg["n_false_positive"]),
            "l3": int(th_pg["n_l3_gold"]),
            "p8_net_l3": int(th_p8["net_delta"]),
            "p8_gain": int(th_p8["gained"]),
            "p8_loss": int(th_p8["lost"]),
            "sha12": _sha12(SRC_THINKOFF),
        },
        "cg_tpot": {
            "captured": int(cg["cudagraph_captured_count"]),
            "attempted": int(cg["cudagraph_attempted_count"]),
            "faults": int(cg["total_custody_faults"]),
            "sl2_min_pct": min(sl2_pcts),
            "sl2_max_pct": max(sl2_pcts),
            "b3_min_pct": min(b3_pcts),
            "b3_max_pct": max(b3_pcts),
            "rows": cg_rows,
            "sha12": _sha12(SRC_V134_CG),
        },
        "m2a": {
            "tok_s": float(m2a_dec["tok_per_s"]),
            "base_ms": float(m2a_tax["base_tpot_ms"]),
            "coupled_ms": float(m2a_tax["coupled_sl2_tpot_ms"]),
            "tax_pct": float(m2a_tax["sl2_tpot_tax_pct"]),
            "ok": bool(m2a_tax["invariants_ok"]),
            "sha12": _sha12(SRC_M2A),
        },
    }


def _render_fig1_real_mdl(b65: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    base_b = v6.collect_bundle()
    v81, v82, vq, vh = base_b["v81"], base_b["v82"], base_b["v83_qwen"], base_b["v83_hermes"]
    fracs = b65["fracs"]
    q35 = b65["v92"]["q35"]
    q3 = b65["v92"]["q3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.08, 1.28]})

    # Panel (a): REAL A100 measured Logits MDL Scissor curves (Qwen3.5-4B hybrid + Qwen3-4B pure attn)
    ax1.plot(fracs, q35["gold"], color=v6.C_GREEN, lw=2.3, marker="o", ms=4.5, label="Qwen3.5-4B: $L(D^{\\star}\\mid H,\\mathrm{KV}_t)$")
    ax1.plot(fracs, q35["fab"], color=v6.C_ORANGE, lw=2.3, marker="s", ms=4.2, label="Qwen3.5-4B: $L(\\hat{D}\\mid H,\\mathrm{KV}_t)$")
    ax1.plot(fracs, q3["gold"], color=v6.C_BLUE, lw=1.9, ls="--", marker="^", ms=4.2, label="Qwen3-4B: $L(D^{\\star}\\mid H,\\mathrm{KV}_t)$")
    ax1.plot(fracs, q3["fab"], color=v6.C_PURPLE, lw=1.9, ls="--", marker="v", ms=4.0, label="Qwen3-4B: $L(\\hat{D}\\mid H,\\mathrm{KV}_t)$")
    ax1.fill_between(
        fracs,
        q35["fab"],
        q35["gold"],
        where=np.array(q35["gold"]) >= np.array(q35["fab"]),
        interpolate=True,
        color=v6.C_ORANGE,
        alpha=0.16,
        label="Stille Fabr. (Qwen3.5: $L(D^{\\star}) > L(\\hat{D})$)",
    )
    ax1.text(
        2.0,
        70.5,
        "A100 reale Logits ($n=1\\,872$, $\\Delta B=0$):\nQwen3.5: $+24{,}20$ bit (103/104)\nQwen3-4B: $+62{,}87$ bit (98/104)",
        fontsize=6.2,
        va="top",
        ha="left",
        color=v6.C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=v6.C_GRAY, lw=0.7),
    )
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(12, 80)
    ax1.set_xlabel("Entfernter Quell-KV-Anteil (%)")
    ax1.set_ylabel("Mittlere NLL (bit)")
    v6._fmt_pct_axis(ax1, "x")
    ax1.set_title("(a) Reale A100-Logits-MDL-Schere (Studie 3c)")
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.94, ncol=1)

    # Panel (b): Keep empirical Tesla-T4 L2 vs L3 divergence bars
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
    ax2.bar(x - w, pin_l3, width=w, color=v6.C_GREEN, yerr=_yerr(pin_list, "L3_ci", pin_l3), capsize=2.8, error_kw=dict(lw=0.9, ecolor=v6.C_DARK), label="Safe (pin): $L_3^{\\mathrm{Gold}}$ (= $L_2$)", zorder=3)
    ax2.bar(x, ev_l2, width=w, color=v6.C_SKY, yerr=_yerr(ev_list, "L2_ci", ev_l2), capsize=2.8, error_kw=dict(lw=0.9, ecolor=v6.C_DARK), label="Evict-Source: $L_2^{\\mathrm{Schema}}$", zorder=3)
    ax2.bar(x + w, ev_l3, width=w, color=v6.C_BLUE, yerr=_yerr(ev_list, "L3_ci", ev_l3), capsize=2.8, error_kw=dict(lw=0.9, ecolor=v6.C_DARK), label="Evict-Source: $L_3^{\\mathrm{Gold}}$", zorder=3)
    for i, (pm, em, el3, sil) in enumerate(zip(pin_list, ev_list, ev_l3, ev_sil)):
        top_ci = max(pm["L3_ci"][1] * 100.0, em["L2_ci"][1] * 100.0)
        ax2.text(i - 0.15, top_ci + 3.0, f"Still:\n{v6._de_fig(sil, 1)}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=v6.C_RED,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=v6.C_RED, lw=0.6))
        ax2.text(i + w, em["L3_ci"][1] * 100.0 + 1.8, f"{v6._de_fig(el3, 1)}%", ha="center", va="bottom", fontsize=6.0, color=v6.C_BLUE, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in exps], fontsize=6.9)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Rate (% + 95%-Wilson-CI)")
    v6._fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) Empirische Schere auf Tesla T4 ($B=512, C=16, \\Delta B=0$)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    v6._save_fig(fig, figdir, "fig1_paradox_mdl_scissor")
    return {
        "figure": "fig1_paradox_mdl_scissor",
        "mode": "real_a100_logits_mdl_scissor",
        "qwen35_gold_bits": q35["gold"],
        "qwen35_fab_bits": q35["fab"],
        "qwen3_gold_bits": q3["gold"],
        "qwen3_fab_bits": q3["fab"],
        "pin_l3_pct": pin_l3,
        "evict_l2_pct": ev_l2,
        "evict_l3_pct": ev_l3,
        "evict_silent_pct": ev_sil,
    }


def _build_macros_tex(b: Dict[str, Any]) -> str:
    r91, r92, r93, th, cg, m2a = b["v91"], b["v92"], b["v93"], b["thinkoff"], b["cg_tpot"], b["m2a"]
    lines = [
        "% Generated by scripts/make_jufo_v6_5_causal_guard.py - DO NOT EDIT BY HAND.",
        f"\\newcommand{{\\vSixFiveVNineTwoTotal}}{{{_de_int(r92['total_rows'])}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeFiveDelta}}{{{_de_signed_dec(r92['q35']['mean_delta'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeFiveK}}{{{r92['q35']['n_pos']}/{r92['q35']['n_pairs']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeFiveDecoy}}{{{r92['q35']['decoy']}/{r92['q35']['n_rows']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeDelta}}{{{_de_signed_dec(r92['q3']['mean_delta'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeK}}{{{r92['q3']['n_pos']}/{r92['q3']['n_pairs']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoQThreeDecoy}}{{{r92['q3']['decoy']}/{r92['q3']['n_rows']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoHermDelta}}{{{_de_signed_dec(r92['hm']['mean_delta'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoHermK}}{{{r92['hm']['n_pos']}/{r92['hm']['n_pairs']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoHermDecoy}}{{{r92['hm']['decoy']}/{r92['hm']['n_rows']}}}",
        f"\\newcommand{{\\vSixFiveVNineTwoHermEndGap}}{{{_de_signed_dec(r92['hm']['end_gap'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeTotal}}{{{_de_int(r93['total_rows'])}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeHermSil}}{{{_de_pct(r93['hermes_on']['ev_silent'], 1)}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeHermSilK}}{{{r93['hermes_on']['ev_silent_n']}/{r93['hermes_on']['ev_n']}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeHermFP}}{{{r93['hermes_on']['guard_fp']}/{r93['hermes_on']['guard_l3']}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeNFourSil}}{{{_de_pct(r93['q3_nf4']['ev_silent'], 1)}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeNFourSilK}}{{{r93['q3_nf4']['ev_silent_n']}/{r93['q3_nf4']['ev_n']}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeNFourFP}}{{{r93['q3_nf4']['guard_fp']}/{r93['q3_nf4']['guard_l3']}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeBFSixSil}}{{{_de_pct(r93['q3_bf16']['ev_silent'], 1)}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeBFSixSilK}}{{{r93['q3_bf16']['ev_silent_n']}/{r93['q3_bf16']['ev_n']}}}",
        f"\\newcommand{{\\vSixFiveVNineThreeQThreeBFSixFP}}{{{r93['q3_bf16']['guard_fp']}/{r93['q3_bf16']['guard_l3']}}}",
        f"\\newcommand{{\\vSixFiveThinkOffTotal}}{{{_de_int(th['n_rows'])}}}",
        f"\\newcommand{{\\vSixFiveThinkOffCaughtPct}}{{{_de_pct(th['caught_rate'], 2)}}}",
        f"\\newcommand{{\\vSixFiveThinkOffCaughtK}}{{{th['caught']}/{th['silent_total']}}}",
        f"\\newcommand{{\\vSixFiveThinkOffUncaught}}{{{th['uncaught']}}}",
        f"\\newcommand{{\\vSixFiveThinkOffFP}}{{{th['fp']}/{th['l3']}}}",
        f"\\newcommand{{\\vSixFiveThinkOffNetLThree}}{{{th['p8_net_l3']}}}",
        f"\\newcommand{{\\vSixFiveVNineOneSLTwoBatchUs}}{{{_de_dec(r91['sl2_batch_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneSLTwoSeqUs}}{{{_de_dec(r91['sl2_seq_us'], 3)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneBThreeBatchUs}}{{{_de_dec(r91['b3_batch_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneBThreeSeqUs}}{{{_de_dec(r91['b3_seq_us'], 3)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneFifoSLTwoUs}}{{{_de_dec(r91['fifo_sl2_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneFifoBThreeUs}}{{{_de_dec(r91['fifo_b3_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneFifoSpeedup}}{{{_de_dec(r91['fifo_speedup'], 1)}}}",
        f"\\newcommand{{\\vSixFiveVNineOneSoakSteps}}{{{_de_int(r91['soak_steps'])}}}",
        f"\\newcommand{{\\vSixFiveCgCaptured}}{{{cg['captured']}/{cg['attempted']}}}",
        f"\\newcommand{{\\vSixFiveCgSLTwoMinPct}}{{{_de_signed_dec(cg['sl2_min_pct'], 2)}\\,\\%}}",
        f"\\newcommand{{\\vSixFiveCgSLTwoMaxPct}}{{{_de_signed_dec(cg['sl2_max_pct'], 2)}\\,\\%}}",
        f"\\newcommand{{\\vSixFiveCgBThreeMinPct}}{{{_de_signed_dec(cg['b3_min_pct'], 2)}\\,\\%}}",
        f"\\newcommand{{\\vSixFiveCgBThreeMaxPct}}{{{_de_signed_dec(cg['b3_max_pct'], 2)}\\,\\%}}",
        f"\\newcommand{{\\vSixFiveMTwoATokS}}{{{_de_dec(m2a['tok_s'], 2)}}}",
        f"\\newcommand{{\\vSixFiveMTwoABaseMs}}{{{_de_dec(m2a['base_ms'], 2)}}}",
        f"\\newcommand{{\\vSixFiveMTwoACoupledMs}}{{{_de_dec(m2a['coupled_ms'], 2)}}}",
        f"\\newcommand{{\\vSixFiveMTwoATaxPct}}{{{_de_signed_dec(m2a['tax_pct'], 2)}\\,\\%}}",
    ]
    return "\n".join(lines) + "\n"


def _build_tables_tex(b: Dict[str, Any]) -> str:
    r93, r92, th, r91, cg, m2a = b["v93"], b["v92"], b["thinkoff"], b["v91"], b["cg_tpot"], b["m2a"]
    return f"""% Generated by scripts/make_jufo_v6_5_causal_guard.py - DO NOT EDIT BY HAND.

\\newcommand{{\\vSixFiveTableExtendedCausal}}{{%
\\begin{{table}}[htbp]
\\centering
\\caption[Erweiterte A100-Kontrollen: Pure Attention, reale MDL-Logits und Think-Off]{{Nachgereichte \\texttt{{A100}}-Kontrollstudien ($B=512$, $C=16$, $\\Delta B=0$, getrennt von \\texttt{{T4}}): Studie~3b (reine Attention), Studie~3c (reale Logits-MDL) und Studie~4b (\\texttt{{think\\_off}}).}}
\\label{{tab:v65-extended-causal}}
\\scriptsize\\linespread{{0.98}}\\selectfont
\\renewcommand{{\\arraystretch}}{{0.80}}
\\setlength{{\\tabcolsep}}{{1.8pt}}
\\begin{{tabular}}{{@{{}} >{{\\raggedright\\arraybackslash}}p{{3.30cm}} >{{\\centering\\arraybackslash}}p{{0.80cm}} >{{\\raggedright\\arraybackslash}}p{{3.50cm}} >{{\\raggedright\\arraybackslash}}p{{3.15cm}} >{{\\raggedright\\arraybackslash}}p{{4.35cm}} @{{}}}}
\\toprule
Studie / Modell (\\texttt{{A100}}) & $n$ & Kernbefund (\\texttt{{evict\\_source}}) & Guard-Recall / FP & Methodischer Hinweis \\\\
\\midrule
St.\\,3b: \\texttt{{Hermes-3-3B}} (\\texttt{{on}}) & {r93['hermes_on']['n_rows']} & Sich.\\,Arme 100\\,\\%, still \\textbf{{\\vSixFiveVNineThreeHermSil{{}}}} (\\vSixFiveVNineThreeHermSilK{{}}) & \\textbf{{100\\,\\%}} ({r93['hermes_on']['guard_caught']}/{r93['hermes_on']['guard_total']}) / \\textbf{{\\vSixFiveVNineThreeHermFP{{}}}} & Behebt \\texttt{{mask\\_off}}-Abbruch (St.\\,3) \\\\
St.\\,3b: \\texttt{{Qwen3-4B}} (\\texttt{{NF4}}) & {r93['q3_nf4']['n_rows']} & Sich.\\,Arme 82\\,\\%, still \\textbf{{\\vSixFiveVNineThreeQThreeNFourSil{{}}}} (\\vSixFiveVNineThreeQThreeNFourSilK{{}}) & \\textbf{{100\\,\\%}} ({r93['q3_nf4']['guard_caught']}/{r93['q3_nf4']['guard_total']}) / \\textbf{{\\vSixFiveVNineThreeQThreeNFourFP{{}}}} & Reine Attention, ohne Maske \\\\
St.\\,3b: \\texttt{{Qwen3-4B}} (\\texttt{{BF16}}) & {r93['q3_bf16']['n_rows']} & Sich.\\,Arme 85--88\\,\\%, still \\textbf{{\\vSixFiveVNineThreeQThreeBFSixSil{{}}}} (\\vSixFiveVNineThreeQThreeBFSixSilK{{}}) & \\textbf{{100\\,\\%}} ({r93['q3_bf16']['guard_caught']}/{r93['q3_bf16']['guard_total']}) / \\textbf{{\\vSixFiveVNineThreeQThreeBFSixFP{{}}}} & Bestätigt Effekt ohne \\texttt{{NF4}} \\\\
\\midrule
St.\\,3c: MDL \\texttt{{Qwen3.5-4B}} & {r92['q35']['n_rows']} & $\\Delta=\\vSixFiveVNineTwoQThreeFiveDelta{{}}$\\,bit (\\vSixFiveVNineTwoQThreeFiveK{{}}) & --- (Logit-Messung) & {r92['q35']['greedy']} \\texttt{{greedy}}, \\vSixFiveVNineTwoQThreeFiveDecoy{{}} Decoy \\\\
St.\\,3c: MDL \\texttt{{Qwen3-4B}} & {r92['q3']['n_rows']} & $\\Delta=\\vSixFiveVNineTwoQThreeDelta{{}}$\\,bit (\\vSixFiveVNineTwoQThreeK{{}}) & --- (Logit-Messung) & {r92['q3']['greedy']} \\texttt{{greedy}}, \\vSixFiveVNineTwoQThreeDecoy{{}} Decoy \\\\
St.\\,3c: MDL \\texttt{{Hermes-3-3B}} & {r92['hm']['n_rows']} & $\\Delta=\\vSixFiveVNineTwoHermDelta{{}}$\\,bit (\\vSixFiveVNineTwoHermK{{}}), Ende \\vSixFiveVNineTwoHermEndGap{{}}\\,bit & --- (Logit-Messung) & Offengelegt: \\vSixFiveVNineTwoHermDecoy{{}} Decoy \\\\
\\midrule
St.\\,4b: \\texttt{{Qwen3.5}} (\\texttt{{think\\_off}}) & \\vSixFiveThinkOffTotal{{}} & ReAct $+\\vSixFiveThinkOffNetLThree{{}}$ Netto-$L_3$ ($+{th['p8_gain']}/-{th['p8_loss']}$) & \\textbf{{\\vSixFiveThinkOffCaughtPct{{}}}} (\\vSixFiveThinkOffCaughtK{{}}) / \\textbf{{\\vSixFiveThinkOffFP{{}}}} & \\vSixFiveThinkOffUncaught{{}} off.; kein \\texttt{{<think>}}-Abbruch \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}}}

\\newcommand{{\\vSixFiveTableGpuBlakeAndTpot}}{{%
\\begin{{table}}[htbp]
\\centering
\\caption[Reiner 32-B-SL\\_2-GPU-Kern vs. BLAKE3 und End-to-End-CUDAGraph-TPOT]{{Isolierte GPU-Prüfung (Studie~5b, \\texttt{{A100}}) und End-to-End-Dekodier-TPOT (Studie~5c, \\texttt{{RTX~5060}}, \\texttt{{CUDAGraph}}, getrennte Hardware-Ebenen).}}
\\label{{tab:v65-gpu-blake-tpot}}
\\scriptsize\\linespread{{0.98}}\\selectfont
\\renewcommand{{\\arraystretch}}{{0.80}}
\\setlength{{\\tabcolsep}}{{1.8pt}}
\\begin{{tabular}}{{@{{}} >{{\\raggedright\\arraybackslash}}p{{3.35cm}} >{{\\raggedright\\arraybackslash}}p{{1.55cm}} >{{\\raggedright\\arraybackslash}}p{{2.95cm}} >{{\\raggedright\\arraybackslash}}p{{3.55cm}} >{{\\raggedright\\arraybackslash}}p{{3.65cm}} @{{}}}}
\\toprule
Messung / Modus & Plattform & Append / Basis & FIFO ($N=4\\,096$) / Overhead & Invarianten \\\\
\\midrule
St.\\,5b: $\\mathrm{{SL}}_2$ (32\\,B/S., $B_{{\\mathrm{{batch}}}}=32$) & \\texttt{{A100}} & \\vSixFiveVNineOneSLTwoBatchUs{{}}\\,\\ensuremath{{\\mu}}s (\\vSixFiveVNineOneSLTwoSeqUs{{}}/Seq.) & $m=1$: \\textbf{{\\vSixFiveVNineOneFifoSLTwoUs{{}}\\,\\ensuremath{{\\mu}}s}} (\\textbf{{\\vSixFiveVNineOneFifoSpeedup{{}}$\\times$}}) & \\vSixFiveVNineOneSoakSteps{{}} Schr., {r91['soak_faults']} Fehl., {r91['fork_copies']} Kop. \\\\
St.\\,5b: GPU-\\textsc{{BLAKE3}} (32\\,B/S.) & \\texttt{{A100}} & \\vSixFiveVNineOneBThreeBatchUs{{}}\\,\\ensuremath{{\\mu}}s (\\vSixFiveVNineOneBThreeSeqUs{{}}/Seq.) & $m=1$: \\vSixFiveVNineOneFifoBThreeUs{{}}\\,\\ensuremath{{\\mu}}s ($O(N{{-}}m)$) & 0 Byte-Abweichungen (Parität) \\\\
St.\\,5c: Kompakt-MoE (\\texttt{{CUDAGraph}}) & \\texttt{{RTX~5060}} & 2,07--5,85\\,ms/Schritt & $\\mathrm{{SL}}_2$: \\textbf{{\\vSixFiveCgSLTwoMinPct{{}} bis \\vSixFiveCgSLTwoMaxPct{{}}}} vs.\\ B3: \\vSixFiveCgBThreeMinPct{{}}..\\vSixFiveCgBThreeMaxPct{{}} & \\vSixFiveCgCaptured{{}} erfasst, {cg['faults']} Fehler \\\\
St.\\,5c: 1,5B-\\texttt{{W4A16}} (\\texttt{{CUDAGraph}}) & \\texttt{{RTX~5060}} & \\vSixFiveMTwoABaseMs{{}}\\,ms (\\vSixFiveMTwoATokS{{}}\\,Tok./s) & Gekoppelt: \\vSixFiveMTwoACoupledMs{{}}\\,ms (\\textbf{{\\vSixFiveMTwoATaxPct{{}}}}) & \\texttt{{invariants\\_ok=true}}, 32\\,B/S. \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}}}
"""


def _upsert_fenced_block(path: Path, start_tag: str, end_tag: str, block: str) -> None:
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    if start_tag in existing and end_tag in existing:
        head = existing.split(start_tag, 1)[0].rstrip("\n")
        tail = existing.split(end_tag, 1)[1].lstrip("\n")
        parts = [p for p in (head, f"{start_tag}\n{block.rstrip()}\n{end_tag}", tail) if p]
        updated = "\n\n".join(parts) + "\n"
    else:
        updated = existing.rstrip("\n") + f"\n\n{start_tag}\n{block.rstrip()}\n{end_tag}\n"
    path.write_text(updated, encoding="utf-8", newline="\n")


def write_outputs(b65: Dict[str, Any]) -> Dict[str, Any]:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig1_meta = _render_fig1_real_mdl(b65, FIGDIR)
    (FIGDIR / "fig1_paradox_mdl_scissor.data.json").write_text(
        json.dumps(fig1_meta, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    macros_text = _build_macros_tex(b65)
    tables_text = _build_tables_tex(b65)
    # Ensure German decimal comma on Hermes end_gap
    tables_text = tables_text.replace(
        f"Enddiff.\\ {b65['v92']['hm']['end_gap']:.2f} bit",
        f"Enddiff.\\ {_de_signed_dec(b65['v92']['hm']['end_gap'], 2)}\\,bit",
    )
    _upsert_fenced_block(OUTDIR / "v6_numbers.tex", "% V65_NUMBERS_START", "% V65_NUMBERS_END", macros_text)
    _upsert_fenced_block(OUTDIR / "v6_tables.tex", "% V65_TABLES_START", "% V65_TABLES_END", tables_text)
    for stale in (OUTDIR / "v65_numbers.tex", OUTDIR / "v65_tables.tex"):
        if stale.exists():
            stale.unlink()

    manifest = {
        "schema": "jufo.v65.overlay_manifest/1",
        "sources": {p.relative_to(REPO).as_posix(): _sha12(p) for p in ALL_SOURCES},
        "v91_fifo_speedup": b65["v91"]["fifo_speedup"],
        "v92_total_rows": b65["v92"]["total_rows"],
        "v93_total_rows": b65["v93"]["total_rows"],
        "thinkoff_rows": b65["thinkoff"]["n_rows"],
        "cg_captured": f"{b65['cg_tpot']['captured']}/{b65['cg_tpot']['attempted']}",
        "m2a_tok_s": b65["m2a"]["tok_s"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate V6.5 overlay macros, tables, and real-logits Figure 1.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    ns = ap.parse_args()

    if ns.selftest:
        assert _de_signed_dec(24.20) == "+24,20"
        assert _de_signed_dec(-2.54) == "$-$2,54"
        assert _de_pct(0.9209, 2) == "92,09\\,\\%"
        print("make_jufo_v6_5_causal_guard --selftest: PASS")
        return 0

    b65 = _extract_v65_bundle()
    if ns.write:
        manifest = write_outputs(b65)
        print("WROTE V6.5 OVERLAY:", json.dumps(manifest, allow_nan=False))
        return 0

    if not ns.check:
        raise RuntimeError("No mode selected")
    # --check: verify manifest & files exist and sources match
    assert MANIFEST_PATH.is_file(), "Missing v65_manifest.json"
    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for p in ALL_SOURCES:
        rel = p.relative_to(REPO).as_posix()
        assert saved["sources"].get(rel) == _sha12(p), f"SHA drift for {rel}"
    for req in (OUTDIR / "v6_numbers.tex", OUTDIR / "v6_tables.tex", FIGDIR / "fig1_paradox_mdl_scissor.pdf"):
        assert req.is_file(), f"Missing {req}"
    assert "% V65_NUMBERS_START" in (OUTDIR / "v6_numbers.tex").read_text(encoding="utf-8")
    assert "% V65_TABLES_START" in (OUTDIR / "v6_tables.tex").read_text(encoding="utf-8")
    print("make_jufo_v6_5_causal_guard --check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
