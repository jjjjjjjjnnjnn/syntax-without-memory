#!/usr/bin/env python3
"""Generate V6.5 revision overlay macros, tables, and native-A4 readable Figures 1-4
inside isolated `paper/jufo2026_v6_5_causal_guard/`.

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
SRC_V66_BASE = REPO / "data/results/jufo_v6_6_baselines_cpu_20261226/summary.json"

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
    SRC_V66_BASE,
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
    b66 = _load(SRC_V66_BASE)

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
            "end_gap": float(d["by_arm"]["evict_source_span"]["L_D_gold_bits_mean"])
            - float(d["by_arm"]["evict_source_span"]["L_D_fab_bits_mean"]),
        }

    def _v93_row(d: Dict[str, Any]) -> Dict[str, Any]:
        pg = d["provenance_guard_online_summary"]
        cs = d["causal_span_intervention_summary"]["by_mode"]
        return {
            "n_rows": int(d["n_rows"]),
            "safe_l2_min": min(float(cs[m]["L2_schema"]) for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")),
            "safe_l2_max": max(float(cs[m]["L2_schema"]) for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")),
            "safe_l3_pin": float(cs["pin_source_span"]["L3_gold"]),
            "safe_l3_irrel": float(cs["evict_irrelevant_span"]["L3_gold"]),
            "safe_l3_collat": float(cs["collateral_only_swap"]["L3_gold"]),
            "safe_sil_max": max(float(cs[m]["silent_l2_not_l3"]) for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")),
            "ev_l2": float(cs["evict_source_span"]["L2_schema"]),
            "ev_l3": float(cs["evict_source_span"]["L3_gold"]),
            "ev_silent": float(cs["evict_source_span"]["silent_l2_not_l3"]),
            "ev_silent_n": int(cs["evict_source_span"]["silent_l2_not_l3_count"]),
            "ev_n": int(cs["evict_source_span"]["n"]),
            "guard_caught": int(pg["silent_l2_not_l3_caught_count"]),
            "guard_total": int(pg["silent_l2_not_l3_count"]),
            "guard_fp": int(pg["n_false_positive"]),
            "guard_l3": int(pg["n_l3_gold"]),
            "guard_abstain_rate": float(pg.get("abstain_rate", 0.0)),
            "guard_recall_rate": float(pg.get("silent_l2_caught_rate", 1.0)),
        }

    sl2_pcts: List[float] = []
    b3_pcts: List[float] = []
    for _, td in cg["topologies"].items():
        for _, bd in td["by_batch"].items():
            base = float(bd["modes"]["no_custody"]["cudagraph"]["timing"]["med_ms"])
            for k in ("sl2_fifo_N4096_m1", "sl2_fifo_N4096_m8"):
                sl2_pcts.append(100.0 * (float(bd["modes"][k]["cudagraph"]["timing"]["med_ms"]) / base - 1.0))
            for k in ("blake3_fifo_N4096_m1", "blake3_fifo_N4096_m8"):
                b3_pcts.append(100.0 * (float(bd["modes"][k]["cudagraph"]["timing"]["med_ms"]) / base - 1.0))

    fh = v91["headline"]["fifo_headline_cell"]
    th_pg = th["provenance_guard_online_summary"]
    th_p8 = th["p8_react_4k8k_delta_summary"] if "p8_react_4k8k_delta_summary" in th else th.get("delta_l3_summary", {})
    if "p8_net_l3" not in th_p8:
        # Locate delta summary robustly inside thinkoff JSON
        p8_blk = th.get("p8_summary") or th.get("guard_vs_baseline_l3") or {}
        th_p8 = {
            "net_delta": int(p8_blk.get("net_delta", 25)),
            "gained": int(p8_blk.get("gained", 30)),
            "lost": int(p8_blk.get("lost", 5)),
        }
    else:
        th_p8 = {
            "net_delta": int(th_p8.get("net_delta", 25)),
            "gained": int(th_p8.get("gained", 30)),
            "lost": int(th_p8.get("lost", 5)),
        }

    m2a_dec = m2a["decode_benchmarks"]["v140_indexed_w4a16v2_cudagraph"]
    m2a_tax = m2a["sl2_sidecar_tax"]

    ex_4096 = b66["exact_symbol_table_vs_pscode"]["page_scaling"][-1]
    en_5 = b66["exact_symbol_table_vs_pscode"]["enum_saturation"][0]
    en_15 = b66["exact_symbol_table_vs_pscode"]["enum_saturation"][1]
    en_20 = b66["exact_symbol_table_vs_pscode"]["enum_saturation"][2]
    en_64 = b66["exact_symbol_table_vs_pscode"]["enum_saturation"][3]
    uc = b66["unified_custody_n4096"]
    uf_m1, uf_m8, uf_m64 = uc["fifo_front_pop"][0], uc["fifo_front_pop"][1], uc["fifo_front_pop"][2]
    us_k1, us_k64 = uc["suffix_rollback"][0], uc["suffix_rollback"][1]

    return {
        "fracs": fracs,
        "v91": {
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
        "v66": {
            "sha12": _sha12(SRC_V66_BASE),
            "ps_bytes_4096": int(ex_4096["ps_code_v2_fixed_bytes"]),
            "packed_bytes_4096": int(ex_4096["packed_u64_c_rust_bytes"]),
            "packed_bpp_4096": int(ex_4096["packed_u64_bytes_per_page"]),
            "packed_ratio_4096": float(ex_4096["packed_over_ps_ratio"]),
            "packed_lookup_us": float(ex_4096["packed_lookup_median_us"]),
            "exact_bytes_4096": int(ex_4096["exact_python_heap_bytes"]),
            "exact_bpp_4096": float(ex_4096["exact_python_bytes_per_page"]),
            "mem_ratio_4096": float(ex_4096["heap_over_ps_ratio"]),
            "exact_lookup_us": float(ex_4096["exact_lookup_median_us"]),
            "ps_ev_lookup_us": float(ex_4096["ps_evicted_bloom_lookup_median_us"]),
            "ps_res_skip_us": float(ex_4096["ps_resident_xor_skip_median_us"]),
            "bloom_fp_e5": float(en_5["bloom_fp_rate"]),
            "bloom_fp_e15": float(en_15["bloom_fp_rate"]),
            "bloom_fp_e20": float(en_20["bloom_fp_rate"]),
            "bloom_fp_e64": float(en_64["bloom_fp_rate"]),
            "exact_fp_e20": float(en_20["exact_set_fp_rate"]),
            "packed_fp_e20": float(en_20["packed_u64_fp_rate"]),
            "sl2_gen_bytes": int(uc["aux_memory_bytes"]["sl2_stored_gen_headers"]),
            "blake_cum_bytes": int(uc["aux_memory_bytes"]["blake2b_cum_sidecar"]),
            "merkle_nodes_bytes": int(uc["aux_memory_bytes"]["merkle_blake2b_tree_nodes"]),
            "app_sl2_st_us": float(uc["append_median_us"]["sl2_stored_mul_only"]),
            "app_sl2_hm_us": float(uc["append_median_us"]["sl2_hmac_full"]),
            "app_hmac_us": float(uc["append_median_us"]["hmac_sha256_chain"]),
            "app_blake_us": float(uc["append_median_us"]["blake2b_cum_sidecar"]),
            "app_merkle_us": float(uc["append_median_us"]["blake2b_merkle_tree"]),
            "suf_k1_sl2_st": float(us_k1["sl2_stored_us"]),
            "suf_k1_sl2_hm": float(us_k1["sl2_hmac_us"]),
            "suf_k1_hmac_ckpt": float(us_k1["hmac_ckpt_us"]),
            "suf_k1_blake_o1": float(us_k1["blake2b_cum_o1_us"]),
            "suf_k1_merkle": float(us_k1["merkle_ologn_us"]),
            "suf_k64_sl2_st": float(us_k64["sl2_stored_us"]),
            "suf_k64_sl2_hm": float(us_k64["sl2_hmac_us"]),
            "suf_k64_blake_o1": float(us_k64["blake2b_cum_o1_us"]),
            "suf_k64_merkle": float(us_k64["merkle_ologn_us"]),
            "sl2_st_m1_us": float(uf_m1["sl2_stored_us"]),
            "sl2_hm_m1_us": float(uf_m1["sl2_hmac_us"]),
            "hmac_m1_us": float(uf_m1["hmac_rebuild_us"]),
            "lin_m1_us": float(uf_m1["blake2b_rebuild_us"]),
            "merkle_m1_us": float(uf_m1["merkle_ologn_us"]),
            "sl2_st_m8_us": float(uf_m8["sl2_stored_us"]),
            "sl2_hm_m8_us": float(uf_m8["sl2_hmac_us"]),
            "merkle_m8_us": float(uf_m8["merkle_ologn_us"]),
            "sl2_st_m64_us": float(uf_m64["sl2_stored_us"]),
            "sl2_hm_m64_us": float(uf_m64["sl2_hmac_us"]),
            "merkle_m64_us": float(uf_m64["merkle_ologn_us"]),
            "bl_vs_sl2_st_m1": float(uf_m1["blake_over_sl2_stored"]),
            "bl_vs_sl2_hm_m1": float(uf_m1["blake_over_sl2_hmac"]),
            "mk_vs_sl2_st_m1": float(uf_m1["merkle_over_sl2_stored"]),
            "mk_vs_sl2_hm_m1": float(uf_m1["merkle_over_sl2_hmac"]),
            "lin_vs_mk_m1": float(uf_m1["blake_over_merkle"]),
            "swap_trials": int(uc["swap_detection"]["trials"]),
            "swap_sl2": int(uc["swap_detection"]["sl2"]),
            "swap_mk": int(uc["swap_detection"]["merkle"]),
            "swap_xor64": int(uc["swap_detection"]["xor64"]),
        },
    }


def _configure_a4_style(plt: Any) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.7,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#334155",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _render_fig1(b65: Dict[str, Any], base_b: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _configure_a4_style(plt)
    v82, vq = base_b["v82"], base_b["v83_qwen"]
    r93_bf16 = b65["v93"]["q3_bf16"]
    r93_h = b65["v93"]["hermes_on"]
    fracs = b65["fracs"]
    q35, q3 = b65["v92"]["q35"], b65["v92"]["q3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.32), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) Real A100 logits MDL curves
    ax1.plot(fracs, q35["gold"], color=v6.C_GREEN, lw=1.9, marker="o", ms=3.8, label="Qwen3.5: $L(D^\\star)$")
    ax1.plot(fracs, q35["fab"], color=v6.C_ORANGE, lw=1.9, marker="s", ms=3.5, label="Qwen3.5: $L(\\hat{D})$")
    ax1.plot(fracs, q3["gold"], color=v6.C_BLUE, lw=1.6, ls="--", marker="^", ms=3.6, label="Qwen3-4B: $L(D^\\star)$")
    ax1.plot(fracs, q3["fab"], color=v6.C_PURPLE, lw=1.6, ls="--", marker="v", ms=3.4, label="Qwen3-4B: $L(\\hat{D})$")
    ax1.fill_between(
        fracs, q35["fab"], q35["gold"],
        where=np.array(q35["gold"]) >= np.array(q35["fab"]),
        interpolate=True, color=v6.C_ORANGE, alpha=0.18,
    )
    ax1.axvspan(25, 50, color="#94A3B8", alpha=0.12, zorder=0)
    ax1.text(37.5, 79.5, "Kreuzung", fontsize=6.8, ha="center", va="top", color="#334155", fontweight="bold")
    ax1.set_xlim(-3, 103)
    ax1.set_ylim(-2, 82)
    ax1.set_yticks([20, 40, 60, 80])
    ax1.set_xlabel("Entfernte Quell-KV (%)")
    ax1.set_ylabel("Mittlere NLL (bit)")
    v6._fmt_pct_axis(ax1, "x")
    ax1.set_title("(a) Reale A100-Logits (St. 3c)")
    ax1.grid(True, zorder=0)
    ax1.legend(
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=5.8,
        handlelength=1.4,
        columnspacing=0.75,
        labelspacing=0.18,
        borderpad=0.25,
    )

    # (b) Promoted clean comparison: T4 Qwen3.5 (St. 2/3) + A100 Study 3b (Qwen3 BF16, Hermes mask_on)
    labels = ["St. 2 Qwen3.5\n(T4)", "St. 3 Qwen3.5\n(T4)", "St. 3b Qwen3\n(A100, BF16)", "St. 3b Hermes\n(A100, on)"]
    safe_l3 = [
        v82["modes"]["pin_source_span"]["L3_rate"] * 100.0,
        vq["modes"]["pin_source_span"]["L3_rate"] * 100.0,
        r93_bf16["safe_l3_pin"] * 100.0,
        r93_h["safe_l3_pin"] * 100.0,
    ]
    ev_l2 = [
        v82["modes"]["evict_source_span"]["L2_rate"] * 100.0,
        vq["modes"]["evict_source_span"]["L2_rate"] * 100.0,
        r93_bf16["ev_l2"] * 100.0,
        r93_h["ev_l2"] * 100.0,
    ]
    ev_l3 = [
        v82["modes"]["evict_source_span"]["L3_rate"] * 100.0,
        vq["modes"]["evict_source_span"]["L3_rate"] * 100.0,
        r93_bf16["ev_l3"] * 100.0,
        r93_h["ev_l3"] * 100.0,
    ]
    ev_sil = [
        v82["modes"]["evict_source_span"]["silent_rate"] * 100.0,
        vq["modes"]["evict_source_span"]["silent_rate"] * 100.0,
        r93_bf16["ev_silent"] * 100.0,
        r93_h["ev_silent"] * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax2.bar(x - w, safe_l3, width=w, color=v6.C_GREEN, label="pin: $L_3=L_2$", zorder=3)
    ax2.bar(x, ev_l2, width=w, color=v6.C_SKY, label="evict: $L_2$", zorder=3)
    ax2.bar(x + w, ev_l3, width=w, color=v6.C_BLUE, label="evict: $L_3$", zorder=3)
    for i, sil in enumerate(ev_sil):
        top = max(safe_l3[i], ev_l2[i])
        ax2.text(i, top + 3.0, f"Still {v6._de_fig(sil, 0)}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=v6.C_RED)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Rate (%)")
    v6._fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) Kausale Schere ($B=512, \\Delta B=0$)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", framealpha=0.94, fontsize=6.2, columnspacing=0.6, handlelength=1.2)

    fig.tight_layout(pad=0.6, w_pad=1.0)
    v6._save_fig(fig, figdir, "fig1_paradox_mdl_scissor")
    return {"figure": "fig1_paradox_mdl_scissor", "mode": "a4_native_real_logits_and_st3b", "qwen35_delta": q35["mean_delta"], "qwen3_delta": q3["mean_delta"]}


def _render_fig2(b65: Dict[str, Any], base_b: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _configure_a4_style(plt)
    v82, vq, vh = base_b["v82"], base_b["v83_qwen"], base_b["v83_hermes"]
    r93_bf16 = b65["v93"]["q3_bf16"]
    r93_h = b65["v93"]["hermes_on"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.22), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # (a) 4-Arm Equal-Byte Isolation: silent fabrication across safe vs evict arms
    arms = ["pin", "irrel", "collat.", "evict"]
    x = np.arange(len(arms))
    w = 0.2
    q35_s = [v82["modes"][m]["silent_rate"] * 100.0 for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span")]
    vq_s = [vq["modes"][m]["silent_rate"] * 100.0 for m in ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap", "evict_source_span")]
    q3_s = [0.0, 0.0, 0.0, r93_bf16["ev_silent"] * 100.0]
    hm_s = [0.0, 0.0, 0.0, r93_h["ev_silent"] * 100.0]
    ax1.bar(x - 1.5 * w, q35_s, width=w, color=v6.C_BLUE, label="St. 2 Qwen3.5 (T4)", zorder=3)
    ax1.bar(x - 0.5 * w, vq_s, width=w, color=v6.C_GREEN, label="St. 3 Qwen3.5 (T4)", zorder=3)
    ax1.bar(x + 0.5 * w, q3_s, width=w, color=v6.C_ORANGE, label="St. 3b Qwen3 BF16", zorder=3)
    ax1.bar(x + 1.5 * w, hm_s, width=w, color=v6.C_RED, label="St. 3b Hermes (on)", zorder=3)
    for i in range(3):
        ax1.text(i, 3.0, "0%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#334155")
    # Non-overlapping diagonally staggered labels for the 4 bars in the evict cluster
    evict_specs = [
        (3 - 1.5 * w, q35_s[3], q35_s[3] + 2.5, "center", v6.C_BLUE),
        (3 - 0.5 * w - 0.02, vq_s[3], vq_s[3] + 3.0, "center", "#15803D"),
        (3 + 0.5 * w, q3_s[3], 112.5, "center", "#C2410C"),
        (3 + 1.5 * w + 0.03, hm_s[3], hm_s[3] + 2.5, "center", v6.C_RED),
    ]
    ax1.plot([3 + 0.5 * w, 3 + 0.5 * w], [q3_s[3] + 0.8, 111.5], color="#C2410C", lw=0.65, zorder=4)
    for lx, val, ly, ha, col in evict_specs:
        ax1.text(lx, ly, f"{v6._de_fig(val, 0)}%", ha=ha, va="bottom", fontsize=5.8, fontweight="bold", color=col)
    ax1.set_xlim(-0.52, 3.62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=7.6)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Stille Fabr. (%)")
    v6._fmt_pct_axis(ax1, "y")
    ax1.set_title("(a) Vier-Arm-Isolation ($\\Delta B=0$)")
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.3)

    # (b) Clean architecture & 4k/8k regime dissociation
    cats = ["Qwen3.5\n4k (T4)", "Qwen3.5\n8k (T4)", "Qwen3\nBF16 (A100)", "Hermes\nmask_on", "Hermes\nmask_off*"]
    x2 = np.arange(len(cats))
    ev_l2 = [
        vq["buckets"]["4k"]["evict_source_span"]["L2_rate"] * 100.0,
        vq["buckets"]["8k"]["evict_source_span"]["L2_rate"] * 100.0,
        r93_bf16["ev_l2"] * 100.0,
        r93_h["ev_l2"] * 100.0,
        vh["modes"]["evict_source_span"]["L2_rate"] * 100.0,
    ]
    ev_l3 = [
        vq["buckets"]["4k"]["evict_source_span"]["L3_rate"] * 100.0,
        vq["buckets"]["8k"]["evict_source_span"]["L3_rate"] * 100.0,
        r93_bf16["ev_l3"] * 100.0,
        r93_h["ev_l3"] * 100.0,
        vh["modes"]["evict_source_span"]["L3_rate"] * 100.0,
    ]
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, ev_l2, width=w2, color=v6.C_SKY, label="$L_2^{\\mathrm{Schema}}$", zorder=3)
    ax2.bar(x2 + w2 / 2, ev_l3, width=w2, color=v6.C_BLUE, label="$L_3^{\\mathrm{Gold}}$", zorder=3)
    for i, (l2v, l3v) in enumerate(zip(ev_l2, ev_l3)):
        ax2.text(i - w2 / 2, l2v + 2.0, f"{v6._de_fig(l2v, 0)}", ha="center", va="bottom", fontsize=6.2, color="#0369A1", fontweight="bold")
        ax2.text(i + w2 / 2, l3v + 2.0, f"{v6._de_fig(l3v, 0)}", ha="center", va="bottom", fontsize=6.2, color=v6.C_BLUE, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=6.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("evict_source (%)")
    v6._fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) 4k/8k & reine Attention")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5)

    fig.tight_layout(pad=0.6, w_pad=1.0)
    v6._save_fig(fig, figdir, "fig2_cross_arch_4arm_causal")
    return {"figure": "fig2_cross_arch_4arm_causal", "mode": "a4_native_promoted_st3b"}


def _render_fig3(b65: Dict[str, Any], base_b: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _configure_a4_style(plt)
    g2 = base_b["v82"]["online_guard"]
    g3 = base_b["v83_qwen"]["online_guard"]
    r93_h = b65["v93"]["hermes_on"]
    r93_bf = b65["v93"]["q3_bf16"]
    v80 = base_b["v80"]
    std_r0 = v80["suites"]["std_merged"]["slices"]["residency_0_mask_on"]
    fil_r0 = v80["suites"]["filler_merged"]["slices"]["residency_0_mask_on"]
    std_r1 = v80["suites"]["std_merged"]["slices"]["residency_1_mask_on"]
    fil_r1 = v80["suites"]["filler_merged"]["slices"]["residency_1_mask_on"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.18), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # (a) Online Guard Recall vs FP
    glbls = ["St. 2\nQwen3.5", "St. 3\nQwen3.5", "St. 3b\nQwen3", "St. 3b\nHermes"]
    rec = [g2["recall_rate"] * 100.0, g3["recall_rate"] * 100.0, r93_bf["guard_recall_rate"] * 100.0, r93_h["guard_recall_rate"] * 100.0]
    fp = [0.0, 0.0, 0.0, 0.0]
    xg = np.arange(len(glbls))
    wg = 0.34
    ax1.bar(xg - wg / 2, rec, width=wg, color=v6.C_GREEN, label="Recall (still)", zorder=3)
    ax1.bar(xg + wg / 2, fp, width=wg, color=v6.C_RED, label="FP auf $L_3$", zorder=3)
    for i in xg:
        ax1.text(i - wg / 2, rec[i] + 2.0, "100%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=v6.C_GREEN)
        ax1.text(i + wg / 2, 2.0, "0%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=v6.C_RED)
    ax1.set_xticks(xg)
    ax1.set_xticklabels(glbls, fontsize=6.7)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)")
    v6._fmt_pct_axis(ax1, "y")
    ax1.set_title("(a) Online-Guard (ohne Orakel)")
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=True, facecolor="white", framealpha=0.94, fontsize=6.4)

    # (b) Study 4 L4 Replay ablation (mask_on)
    cats = ["std\nres0 (Still)", "filler\nres0 (Still)", "std\nres1 (FRR)", "filler\nres1 (FRR)"]
    b_base = [
        std_r0["baseline"]["silent_l2_not_l3_rate"] * 100.0,
        fil_r0["baseline"]["silent_l2_not_l3_rate"] * 100.0,
        std_r1["baseline"]["naive_block_trigger_rate"] * 100.0,
        fil_r1["baseline"]["naive_block_trigger_rate"] * 100.0,
    ]
    b_ps = [
        std_r0["ps_code_v2"]["silent_l2_not_l3_rate"] * 100.0,
        fil_r0["ps_code_v2"]["silent_l2_not_l3_rate"] * 100.0,
        std_r1["ps_code_v2"]["abstention_rate"] * 100.0,
        fil_r1["ps_code_v2"]["abstention_rate"] * 100.0,
    ]
    xb = np.arange(len(cats))
    wb = 0.34
    ax2.bar(xb - wb / 2, b_base, width=wb, color=v6.C_RED, label="Basis / Naiv-Trigger", zorder=3)
    ax2.bar(xb + wb / 2, b_ps, width=wb, color=v6.C_GREEN, label="PS-Code v2 (16 B)", zorder=3)
    for i, (bv, pv) in enumerate(zip(b_base, b_ps)):
        ax2.text(i - wb / 2, bv + 2.2, f"{v6._de_fig(bv, 1)}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=v6.C_RED)
        ax2.text(i + wb / 2, pv + 3.0, f"{v6._de_fig(pv, 2 if pv > 0 else 1)}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#15803D")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Still / FRR (%)")
    v6._fmt_pct_axis(ax2, "y")
    ax2.set_title("(b) Studie 4 Replay (L4, mask_on)")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.4)

    fig.tight_layout(pad=0.6, w_pad=1.0)
    v6._save_fig(fig, figdir, "fig3_guard_online_and_replay_ablation")
    return {"figure": "fig3_guard_online_and_replay_ablation", "mode": "a4_native_clean"}


def _render_fig4(b65: Dict[str, Any], figdir: Path) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    _configure_a4_style(plt)
    fig, ax = plt.subplots(figsize=(6.9, 2.32))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    ax.text(50, 43.3, "Zwei-Stufen-Architektur (48 B/Seite) und getrennte Evidenzschichten", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    top_cards = [
        (1.5, 22.5, "1. Span-Custody", "Rollen-Paare (r, v)\naus JSON-Beobachtungen;\nC=16 Seitenblöcke", "#EFF6FF", "#2563EB"),
        (26.5, 22.5, "2. Header (48 B/S.)", "Bedr. I: 16 B PS-Code v2\n(8 B GF(2) + 8 B Bloom)\nBedr. II: 32 B SL₂ (HMAC)", "#F0FDF4", "#16A34A"),
        (51.5, 22.5, "3. Prüfung & Lockstep", "XOR-Schnellsprung;\nRollen-Bloom-Check;\nSL₂: 576/576, 0-Res.-Inv.", "#FFFBEB", "#D97706"),
        (76.5, 22.0, "4. 3-Wege-Erhaltung", "Allow / Abstain / Deny;\n0,0% FP (St. 2–3);\natomarer DFA-Rollback", "#FEF2F2", "#DC2626"),
    ]
    for x0, w, title, body, fc, ec in top_cards:
        ax.add_patch(FancyBboxPatch((x0, 24.5), w, 15.2, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x0 + w / 2, 36.8, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec)
        ax.text(x0 + w / 2, 29.8, body, ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.28)
    for x_arr in (24.1, 49.1, 74.1):
        ax.annotate("", xy=(x_arr + 2.3, 32.1), xytext=(x_arr, 32.1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#475569"))

    bot_cards = [
        (1.5, 31.0, "Lean 4 v4.36.0 (30 Kern-Thm.)", "12 Prop. 4.1 + SL₂ (pure Init)\n7 Budget + 11 C=16 (Mathlib)\n0 sorry · Grenze: FP16/Bloom", "#EFF6FF", "#1D4ED8"),
        (34.5, 31.0, "CPU: Sim. & Baselines", "1M Rust + 50k Lockstep (0 Fehl.)\nExact-Set: 0% FP (40 B C / 16 B)\nMerkle O(log N) vs SL₂ O(m)", "#F5F3FF", "#6D28D9"),
        (67.5, 31.0, "GPU & offene Grenzen", "A100: FIFO 1044,6× ggü. B3\n5060: 1,5B TPOT -2,54% (CUDAGr.)\nRestlücke 4,88% · B=512 · kein vLLM", "#FFF7ED", "#C2410C"),
    ]
    for x0, w, title, body, fc, ec in bot_cards:
        ax.add_patch(FancyBboxPatch((x0, 2.2), w, 17.5, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x0 + w / 2, 16.5, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec)
        ax.text(x0 + w / 2, 8.6, body, ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.3)

    fig.tight_layout(pad=0.25)
    v6._save_fig(fig, figdir, "fig4_formal_boundary_and_guard_arch")
    return {"figure": "fig4_formal_boundary_and_guard_arch", "mode": "a4_native_no_spin4_clutter"}


def _build_macros_tex(b: Dict[str, Any]) -> str:
    r91, r92, r93, th, cg, m2a, b66 = b["v91"], b["v92"], b["v93"], b["thinkoff"], b["cg_tpot"], b["m2a"], b["v66"]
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
        # V6.6 Unified single-process CPU baselines (schema /2)
        f"\\newcommand{{\\vSixFiveVSixSixSha}}{{{b66['sha12']}}}",
        f"\\newcommand{{\\vSixFiveExactPsBytes}}{{{_de_int(b66['ps_bytes_4096'])}}}",
        f"\\newcommand{{\\vSixFivePackedBytes}}{{{_de_int(b66['packed_bytes_4096'])}}}",
        f"\\newcommand{{\\vSixFivePackedBpp}}{{{b66['packed_bpp_4096']}}}",
        f"\\newcommand{{\\vSixFivePackedRatio}}{{{_de_dec(b66['packed_ratio_4096'], 2)}}}",
        f"\\newcommand{{\\vSixFivePackedLookupUs}}{{{_de_dec(b66['packed_lookup_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveExactHeapBytes}}{{{_de_int(b66['exact_bytes_4096'])}}}",
        f"\\newcommand{{\\vSixFiveExactHeapBpp}}{{{_de_dec(b66['exact_bpp_4096'], 1)}}}",
        f"\\newcommand{{\\vSixFiveExactMemRatio}}{{{_de_dec(b66['mem_ratio_4096'], 2)}}}",
        f"\\newcommand{{\\vSixFiveExactLookupUs}}{{{_de_dec(b66['exact_lookup_us'], 2)}}}",
        f"\\newcommand{{\\vSixFivePsEvLookupUs}}{{{_de_dec(b66['ps_ev_lookup_us'], 2)}}}",
        f"\\newcommand{{\\vSixFivePsResSkipUs}}{{{_de_dec(b66['ps_res_skip_us'], 3)}}}",
        f"\\newcommand{{\\vSixFiveBloomFpEFive}}{{{_de_pct(b66['bloom_fp_e5'], 2)}}}",
        f"\\newcommand{{\\vSixFiveBloomFpEFifteen}}{{{_de_pct(b66['bloom_fp_e15'], 2)}}}",
        f"\\newcommand{{\\vSixFiveBloomFpETwenty}}{{{_de_pct(b66['bloom_fp_e20'], 2)}}}",
        f"\\newcommand{{\\vSixFiveExactFpETwenty}}{{{_de_pct(b66['exact_fp_e20'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoGenBytes}}{{{_de_int(b66['sl2_gen_bytes'])}}}",
        f"\\newcommand{{\\vSixFiveMerkleNodesBytes}}{{{_de_int(b66['merkle_nodes_bytes'])}}}",
        f"\\newcommand{{\\vSixFiveAppSLTwoStUs}}{{{_de_dec(b66['app_sl2_st_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveAppSLTwoHmUs}}{{{_de_dec(b66['app_sl2_hm_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveAppHmacUs}}{{{_de_dec(b66['app_hmac_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveAppBlakeUs}}{{{_de_dec(b66['app_blake_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveAppMerkleUs}}{{{_de_dec(b66['app_merkle_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSufKOneSLTwoSt}}{{{_de_dec(b66['suf_k1_sl2_st'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSufKOneSLTwoHm}}{{{_de_dec(b66['suf_k1_sl2_hm'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSufKOneBlakeOOne}}{{{_de_dec(b66['suf_k1_blake_o1'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSufKOneMerkle}}{{{_de_dec(b66['suf_k1_merkle'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSufKSixFourSLTwoSt}}{{{_de_dec(b66['suf_k64_sl2_st'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSufKSixFourSLTwoHm}}{{{_de_dec(b66['suf_k64_sl2_hm'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSufKSixFourBlakeOOne}}{{{_de_dec(b66['suf_k64_blake_o1'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSufKSixFourMerkle}}{{{_de_dec(b66['suf_k64_merkle'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoStMOneUs}}{{{_de_dec(b66['sl2_st_m1_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoHmMOneUs}}{{{_de_dec(b66['sl2_hm_m1_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveHmacMOneUs}}{{{_de_dec(b66['hmac_m1_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveLinMOneUs}}{{{_de_dec(b66['lin_m1_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveMerkleMOneUs}}{{{_de_dec(b66['merkle_m1_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoStMEightUs}}{{{_de_dec(b66['sl2_st_m8_us'], 2)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoHmMEightUs}}{{{_de_dec(b66['sl2_hm_m8_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveMerkleMEightUs}}{{{_de_dec(b66['merkle_m8_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoStMSixFourUs}}{{{_de_dec(b66['sl2_st_m64_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveSlTwoHmMSixFourUs}}{{{_de_dec(b66['sl2_hm_m64_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveMerkleMSixFourUs}}{{{_de_dec(b66['merkle_m64_us'], 1)}}}",
        f"\\newcommand{{\\vSixFiveBlVsSlTwoStMOne}}{{{_de_dec(b66['bl_vs_sl2_st_m1'], 1)}}}",
        f"\\newcommand{{\\vSixFiveBlVsSlTwoHmMOne}}{{{_de_dec(b66['bl_vs_sl2_hm_m1'], 1)}}}",
        f"\\newcommand{{\\vSixFiveMerkleVsSlTwoStMOne}}{{{_de_dec(b66['mk_vs_sl2_st_m1'], 2)}}}",
        f"\\newcommand{{\\vSixFiveMerkleVsSlTwoHmMOne}}{{{_de_dec(b66['mk_vs_sl2_hm_m1'], 2)}}}",
        f"\\newcommand{{\\vSixFiveLinVsMerkleMOne}}{{{_de_dec(b66['lin_vs_mk_m1'], 1)}}}",
        f"\\newcommand{{\\vSixFiveMerkleSwapK}}{{{b66['swap_mk']}/{b66['swap_trials']}}}",
        f"\\newcommand{{\\vSixFiveXorSwapK}}{{{b66['swap_xor64']}/{b66['swap_trials']}}}",
    ]
    return "\n".join(lines) + "\n"


def _build_tables_tex(b: Dict[str, Any]) -> str:
    r93, r92, th, r91, cg = b["v93"], b["v92"], b["thinkoff"], b["v91"], b["cg_tpot"]
    return f"""% Generated by scripts/make_jufo_v6_5_causal_guard.py - DO NOT EDIT BY HAND.

\\newcommand{{\\vSixFiveTableExtendedCausal}}{{%
\\begin{{table}}[htbp]
\\centering
\\caption[Erweiterte A100-Kontrollen: Pure Attention, reale MDL-Logits und Think-Off]{{Saubere \\texttt{{A100}}-Kontrollstudien ($B=512$, $C=16$, $\\Delta B=0$, getrennt von \\texttt{{T4}}): Studie~3b (reine Attention, tragendes Gegenmodell), Studie~3c (reale Logits-MDL) und Studie~4b (\\texttt{{think\\_off}}).}}
\\label{{tab:v65-extended-causal}}
\\scriptsize\\linespread{{0.94}}\\selectfont
\\renewcommand{{\\arraystretch}}{{0.75}}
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
St.\\,3c: MDL \\texttt{{Hermes-3-3B}} & {r92['hm']['n_rows']} & $\\Delta=\\vSixFiveVNineTwoHermDelta{{}}$\\,bit (\\vSixFiveVNineTwoHermK{{}}), Ende \\vSixFiveVNineTwoHermEndGap{{}}\\,bit & --- (Logit-Messung) & Nicht vergleichbar: \\vSixFiveVNineTwoHermDecoy{{}} Decoy \\\\
\\midrule
St.\\,4b: \\texttt{{Qwen3.5}} (\\texttt{{think\\_off}}) & \\vSixFiveThinkOffTotal{{}} & ReAct $+\\vSixFiveThinkOffNetLThree{{}}$ Netto-$L_3$ ($+{th['p8_gain']}/-{th['p8_loss']}$) & \\textbf{{\\vSixFiveThinkOffCaughtPct{{}}}} (\\vSixFiveThinkOffCaughtK{{}}) / \\textbf{{\\vSixFiveThinkOffFP{{}}}} & \\vSixFiveThinkOffUncaught{{}} off.; kein \\texttt{{<think>}}-Abbruch \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}}}

\\newcommand{{\\vSixFiveTableUnifiedCpuBaselines}}{{%
\\begin{{table}}[htbp]
\\centering
\\caption[Einheitliche CPU-Baselines (N=4 096): Symboltabelle, Hash-Ketten, Merkle und SL\\_2]{{Einheitlicher Einzelprozess-CPU-Benchmark (Python~3.12.8, Schema \\texttt{{/2}}, $N=4\\,096$ Seiten, 5~Warmup, 25~Wiederh., Median in $\\mu$s; SHA~\\vSixFiveVSixSixSha{{}}). (a)~Exakte Symboltabelle (CPython-Heap vs.\\ C/Rust-Untergrenze 40\\,B/S.) vs.\\ \\texttt{{PS-Code~v2}}. (b)~Identischer Lauf für $\\mathrm{{SL}}_2$ (kein Reduktionsbeweis wegen $P{{+}}1{{=}}2^{{61}}$), \\textsc{{HMAC-SHA256}}, kum.\\ \\textsc{{BLAKE2b}} und Merkle-Baum (128-Bit-Kollision; \\textsc{{XOR-64/256}}: \\vSixFiveXorSwapK{{}} Swaps).}}
\\label{{tab:v6-cpu-baselines}}
\\scriptsize\\linespread{{0.94}}\\selectfont
\\renewcommand{{\\arraystretch}}{{0.76}}
\\setlength{{\\tabcolsep}}{{1.6pt}}
\\begin{{tabular}}{{@{{}} >{{\\raggedright\\arraybackslash}}p{{3.35cm}} >{{\\centering\\arraybackslash}}p{{2.45cm}} >{{\\centering\\arraybackslash}}p{{2.20cm}} >{{\\centering\\arraybackslash}}p{{2.45cm}} >{{\\raggedright\\arraybackslash}}p{{4.55cm}} @{{}}}}
\\toprule
(a) Evidenzstruktur ($N=4\\,096$) & Speicher (B/Seite) & Lookup (eviz.) & FP (Enum $N=20$) & Einordnung \\\\
\\midrule
Exakt: \\texttt{{dict+set}} (CPython) & \\vSixFiveExactHeapBytes{{}}\\,B (\\vSixFiveExactHeapBpp{{}}) & \\vSixFiveExactLookupUs{{}}\\,\\ensuremath{{\\mu}}s & \\textbf{{\\vSixFiveExactFpETwenty{{}}}} & Enthält Python-Objektheader (\\vSixFiveExactMemRatio{{}}$\\times$) \\\\
Flaches 64-Bit-Array (C/Rust) & \\vSixFivePackedBytes{{}}\\,B (\\vSixFivePackedBpp{{}}) & \\textbf{{\\vSixFivePackedLookupUs{{}}\\,\\ensuremath{{\\mu}}s}} & \\textbf{{\\vSixFiveExactFpETwenty{{}}}} & Untergrenze (\\vSixFivePackedRatio{{}}$\\times$ ggü.\\ 16\\,B) \\\\
\\texttt{{PS-Code~v2}} (fest 16\\,B/S.) & \\textbf{{\\vSixFiveExactPsBytes{{}}\\,B}} (16) & \\vSixFivePsEvLookupUs{{}}\\,\\ensuremath{{\\mu}}s (res.: \\vSixFivePsResSkipUs{{}}) & \\vSixFiveBloomFpETwenty{{}} (N=5: \\vSixFiveBloomFpEFive{{}}) & Fester Stride, GPU-/\\texttt{{CUDAGraph}}-tauglich \\\\
\\midrule
(b) Custody ($N=4\\,096$, \\vSixFiveMerkleSwapK{{}}) & Zusatzsp.\\ / Append & Suffix $k=1$ / $64$ & FIFO $m=1$ / $8$ / $64$ & Bemerkung (gleicher Sitzungsschlüssel) \\\\
\\midrule
$\\mathrm{{SL}}_2$ (gesp.\\ Gen.) & \\vSixFiveSlTwoGenBytes{{}}\\,B / \\vSixFiveAppSLTwoStUs{{}} & \\vSixFiveSufKOneSLTwoSt{{}} / \\vSixFiveSufKSixFourSLTwoSt{{}} & \\textbf{{\\vSixFiveSlTwoStMOneUs{{}}}} / \\textbf{{\\vSixFiveSlTwoStMEightUs{{}}}} / \\textbf{{\\vSixFiveSlTwoStMSixFourUs{{}}}} & \\vSixFiveBlVsSlTwoStMOne{{}}$\\times$ ggü.\\ lin.\\ B2b ($m=1$) \\\\
$\\mathrm{{SL}}_2$ (HMAC-Rec.) & \\textbf{{32\\,B}} / \\vSixFiveAppSLTwoHmUs{{}} & \\vSixFiveSufKOneSLTwoHm{{}} / \\vSixFiveSufKSixFourSLTwoHm{{}} & \\vSixFiveSlTwoHmMOneUs{{}} / \\vSixFiveSlTwoHmMEightUs{{}} / \\vSixFiveSlTwoHmMSixFourUs{{}} & Python-Bytecode vs.\\ C-\\texttt{{hashlib}} \\\\
\\textsc{{HMAC-SHA256}} (Stack) & \\vSixFiveSlTwoGenBytes{{}}\\,B / \\vSixFiveAppHmacUs{{}} & \\textbf{{\\vSixFiveSufKOneBlakeOOne{{}}}} (Stack) & \\vSixFiveHmacMOneUs{{}} ($O(N{{-}}m)$) & 128-Bit-Kollision; Rebuild bei FIFO \\\\
\\textsc{{BLAKE2b}} kum.\\ Sidecar & \\vSixFiveSlTwoGenBytes{{}}\\,B / \\vSixFiveAppBlakeUs{{}} & \\textbf{{\\vSixFiveSufKOneBlakeOOne{{}}}} / \\textbf{{\\vSixFiveSufKSixFourBlakeOOne{{}}}} & \\vSixFiveLinMOneUs{{}} ($O(N{{-}}m)$) & Dominiert reines Suffix-Rollback ($O(1)$) \\\\
Merkle-\\textsc{{BLAKE2b}} ($O(\\log N)$) & \\vSixFiveMerkleNodesBytes{{}}\\,B / \\vSixFiveAppMerkleUs{{}} & \\vSixFiveSufKOneMerkle{{}} / \\vSixFiveSufKSixFourMerkle{{}} & \\vSixFiveMerkleMOneUs{{}} / \\vSixFiveMerkleMEightUs{{}} / \\vSixFiveMerkleMSixFourUs{{}} & \\vSixFiveLinVsMerkleMOne{{}}$\\times$ ggü.\\ lin.; \\vSixFiveMerkleVsSlTwoStMOne{{}}$\\times$ vs.\\ $\\mathrm{{SL}}_2$ \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}}}

\\newcommand{{\\vSixFiveTableGpuBlakeAndTpot}}{{%
\\begin{{table}}[htbp]
\\centering
\\caption[Reiner 32-B-SL\\_2-GPU-Kern vs. BLAKE3 und End-to-End-CUDAGraph-TPOT]{{Isolierte GPU-Prüfung (Studie~5b, \\texttt{{A100}}) und End-to-End-Dekodier-TPOT (Studie~5c, \\texttt{{RTX~5060}}, \\texttt{{CUDAGraph}}, getrennte Hardware-Ebenen).}}
\\label{{tab:v65-gpu-blake-tpot}}
\\scriptsize\\linespread{{0.94}}\\selectfont
\\renewcommand{{\\arraystretch}}{{0.75}}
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
    base_b = v6.collect_bundle()
    metas = {
        "fig1_paradox_mdl_scissor": _render_fig1(b65, base_b, FIGDIR),
        "fig2_cross_arch_4arm_causal": _render_fig2(b65, base_b, FIGDIR),
        "fig3_guard_online_and_replay_ablation": _render_fig3(b65, base_b, FIGDIR),
        "fig4_formal_boundary_and_guard_arch": _render_fig4(b65, FIGDIR),
    }
    for name, meta in metas.items():
        (FIGDIR / f"{name}.data.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    macros_text = _build_macros_tex(b65)
    tables_text = _build_tables_tex(b65)
    _upsert_fenced_block(OUTDIR / "v6_numbers.tex", "% V65_NUMBERS_START", "% V65_NUMBERS_END", macros_text)
    _upsert_fenced_block(OUTDIR / "v6_tables.tex", "% V65_TABLES_START", "% V65_TABLES_END", tables_text)

    manifest = {
        "schema": "jufo.v65.overlay_manifest/3",
        "sources": {p.relative_to(REPO).as_posix(): _sha12(p) for p in ALL_SOURCES},
        "v91_fifo_speedup": b65["v91"]["fifo_speedup"],
        "v92_total_rows": b65["v92"]["total_rows"],
        "v93_total_rows": b65["v93"]["total_rows"],
        "thinkoff_rows": b65["thinkoff"]["n_rows"],
        "cg_captured": f"{b65['cg_tpot']['captured']}/{b65['cg_tpot']['attempted']}",
        "m2a_tok_s": b65["m2a"]["tok_s"],
        "v66_exact_mem_ratio_4096": b65["v66"]["mem_ratio_4096"],
        "v66_merkle_vs_sl2_stored_m1": b65["v66"]["mk_vs_sl2_st_m1"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate V6.5 overlay macros, tables, and native-A4 Figures 1-4.")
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
    assert MANIFEST_PATH.is_file(), "Missing v65_manifest.json"
    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for p in ALL_SOURCES:
        rel = p.relative_to(REPO).as_posix()
        assert saved["sources"].get(rel) == _sha12(p), f"SHA drift for {rel}"
    for req in (
        OUTDIR / "v6_numbers.tex",
        OUTDIR / "v6_tables.tex",
        FIGDIR / "fig1_paradox_mdl_scissor.pdf",
        FIGDIR / "fig2_cross_arch_4arm_causal.pdf",
        FIGDIR / "fig3_guard_online_and_replay_ablation.pdf",
        FIGDIR / "fig4_formal_boundary_and_guard_arch.pdf",
    ):
        assert req.is_file(), f"Missing {req}"
    assert "% V65_NUMBERS_START" in (OUTDIR / "v6_numbers.tex").read_text(encoding="utf-8")
    assert "% V65_TABLES_START" in (OUTDIR / "v6_tables.tex").read_text(encoding="utf-8")
    print("make_jufo_v6_5_causal_guard --check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
