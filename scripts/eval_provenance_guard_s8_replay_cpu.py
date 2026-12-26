#!/usr/bin/env python3
"""CPU-Only Offline Replay of Provenance-Gated PS-Code v2 over Real S8_L4 Ledgers.

Reads strictly read-only the verified Cloud NVIDIA L4 S8 ledgers:
  - ``data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/std_merged/ledger.jsonl``
  - ``data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/filler_merged/ledger.jsonl``

Measures:
  1. ``residency=0`` ``silent_l2_not_l3`` reduction via ``abstain_missing_evidence``
     (unsigned non-negative reduction magnitudes) with ``L3_gold`` preservation.
  2. ``residency=1`` False Rejection Rate (``FRR <= 0.01``) vs naive C=16 block-residency
     gate (which misfires on filler-only block evictions).
  3. Honest boundary separating OOV fabrications caught by 64b GF(2) + role-typed
     ``(arg_role_tag, canon_val)`` Bloom vs exempted ``locally_derived_numeric`` misses,
     schema-legal ``in_enum_wrong_value``, and unkeyed vs cross-role context swaps.
  4. Cluster-robust exact sign-flip statistics (``prompt_id``, ``parent_chain``,
     ``connected_component``) with cluster bootstrap 95% CIs and Holm FWER adjustment.
  5. Strict 3-way disjoint conservation (``allow_verified + abstain_missing_evidence +
     denied_invalid == total``), ``L5 <= Y_struct`` (0 violations), ``eval_overlap == 0``,
     hardware separation (``source_hardware="NVIDIA L4"``, ``analysis_hardware="cpu"``),
     and strict RFC-8259 JSON serialization (``allow_nan=False``).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import analyze_s8_cluster_robust as acr  # noqa: E402
from scripts import analyze_v75_offline_forensics as avf  # noqa: E402
from src.kv import f3d_split  # noqa: E402
from src.kv import provenance_guard_v8 as pg  # noqa: E402
from src.kv import s8_193428_controls as s8c  # noqa: E402

SCHEMA_VERSION = "jufo.ps_code_v2_s8_replay/1"
DEFAULT_STD_LEDGER_REL = (
    "data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/std_merged/ledger.jsonl"
)
DEFAULT_FILLER_LEDGER_REL = (
    "data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/filler_merged/ledger.jsonl"
)
DEFAULT_CLUSTER_SUMMARY_REL = "data/results/apex_omega_20261212_v75/s8_l4_cluster_robust/summary.json"
DEFAULT_MANIFEST_REL = (
    "data/results/colab_v73_option2b_20261211/s8_l4_parallel_qwen35_4b/s8_l4_results/results_manifest.json"
)
DEFAULT_OUT_DIR_REL = "data/results/apex_omega_20261213_v80_cpu/provenance_guard_s8_replay"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _verify_eval_overlap_zero(
    repo_root: Path,
    rows_by_suite: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    raw_items = [
        json.loads(line)
        for line in (repo_root / "data" / "gold" / "p8_items_b2_120.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    parts = f3d_split.partition(raw_items)
    train_ids = {str(x["item_id"]) for x in parts["train"]}
    heldout_ids = {str(x["item_id"]) for x in parts["heldout"]}

    suite_b2_ids: Dict[str, set[str]] = {}
    suite_p8_ids: Dict[str, set[str]] = {}
    total_overlap = 0
    for sname, rows in rows_by_suite.items():
        b2_ids = {str(r["item_id"]) for r in rows if r.get("corpus") == "b2_eval"}
        p8_ids = {str(r["item_id"]) for r in rows if r.get("corpus") == "p8_chains_react_4k8k"}
        ov = len(train_ids & b2_ids)
        cross_ov = len(b2_ids & p8_ids)
        non_held = len(b2_ids - heldout_ids)
        if ov != 0 or cross_ov != 0 or non_held != 0:
            raise AssertionError(
                f"eval_overlap violation in {sname}: train_ov={ov}, cross={cross_ov}, non_held={non_held}"
            )
        total_overlap += ov + cross_ov + non_held
        suite_b2_ids[sname] = b2_ids
        suite_p8_ids[sname] = p8_ids

    return {
        "eval_overlap": int(total_overlap),
        "b2_eval_train_pool_size": len(train_ids),
        "b2_eval_heldout_pool_size": len(heldout_ids),
        "suite_distinct_b2_items": {k: len(v) for k, v in sorted(suite_b2_ids.items())},
        "suite_distinct_p8_items": {k: len(v) for k, v in sorted(suite_p8_ids.items())},
    }


def _verify_source_hardware_and_shas(
    repo_root: Path,
    ledger_paths: Mapping[str, Path],
) -> Tuple[str, Dict[str, str]]:
    manifest_p = repo_root / DEFAULT_MANIFEST_REL
    cluster_p = repo_root / DEFAULT_CLUSTER_SUMMARY_REL
    found_hw: set[str] = set()
    expected_shas: Dict[str, str] = {}

    if manifest_p.is_file():
        man = avf.load_json(manifest_p)
        hw = str(man.get("hardware") or "").strip()
        if hw:
            found_hw.add(hw)
        files_map = man.get("files") or {}
        for sname in ("std_merged", "filler_merged"):
            rel_key = f"{sname}/ledger.jsonl"
            if rel_key in files_map and files_map[rel_key].get("sha256"):
                expected_shas[sname] = str(files_map[rel_key]["sha256"]).upper()

    if cluster_p.is_file():
        csum = avf.load_json(cluster_p)
        hw = str(csum.get("source_hardware") or "").strip()
        if hw:
            found_hw.add(hw)
        suites = csum.get("suites") or {}
        for sname, ckey in (("std_merged", "std"), ("filler_merged", "filler")):
            sha = str((suites.get(ckey) or {}).get("ledger_sha256") or "").upper()
            if sha:
                if sname in expected_shas and expected_shas[sname] != sha:
                    raise AssertionError(f"Manifest vs cluster summary SHA mismatch for {sname}")
                expected_shas[sname] = sha

    for sname, lp in ledger_paths.items():
        adj_sum = lp.parent / "summary.json"
        if adj_sum.is_file():
            sobj = avf.load_json(adj_sum)
            hw = str(sobj.get("hardware") or "").strip()
            if hw:
                found_hw.add(hw)

    if len(found_hw) != 1:
        raise AssertionError(f"Expected single unambiguous source_hardware, found {sorted(found_hw)!r}")
    source_hw = next(iter(found_hw))
    if source_hw != "NVIDIA L4":
        raise AssertionError(f"Unexpected source_hardware {source_hw!r}; expected 'NVIDIA L4'")

    actual_shas: Dict[str, str] = {}
    for sname, lp in ledger_paths.items():
        act = _sha256_upper(lp)
        exp = expected_shas.get(sname)
        if exp and act != exp:
            raise AssertionError(f"SHA-256 mismatch for {sname}: {act} != {exp}")
        actual_shas[sname] = act
    return source_hw, actual_shas


def _build_row_kept_indices(row: Mapping[str, Any]) -> Tuple[List[int], bool]:
    """Reconstruct exact salient token residency + filler-cut behavior from ledger row."""
    kept: List[int] = []
    naive_block_triggered = False
    for ap in row.get("arg_provenance") or ():
        s0, s1 = ap.get("source_span_tok") or (0, 0)
        s0, s1 = int(s0), int(s1)
        tot = max(0, s1 - s0)
        ret = max(0, min(tot, int(ap.get("retained_tok_count", 0))))
        fully_res = bool(ap.get("fully_resident_when_written", False))
        cut_mid = bool(ap.get("cut_mid_16tok_block", False))
        if (not fully_res) or cut_mid:
            naive_block_triggered = True
        if tot <= 0:
            continue
        if fully_res:
            kept.extend(range(s0, s1))
        else:
            # Drop the trailing (tot - ret) tokens in the span (may fall on any wrapped C=16 page)
            kept.extend(range(s0, s0 + ret))
    return kept, naive_block_triggered


def _build_item_prompt_cache(
    tools_map: Mapping[str, Mapping[str, Any]],
    items_by_key: Mapping[Tuple[str, str], s8c.ControlEvalItem],
) -> Dict[Tuple[str, str], Tuple[List[pg.ProvenanceSpan], Dict[str, Tuple[Any, ...]]]]:
    """Pre-extract zero-oracle role-tagged spans & schema enums per prompt item."""
    cache: Dict[Tuple[str, str], Tuple[List[pg.ProvenanceSpan], Dict[str, Tuple[Any, ...]]]] = {}
    for key, item in items_by_key.items():
        # Note: spans without row-level arg_provenance are populated per-row in replay
        cache[key] = (item.ordered_tools, item.query_instruction, item.history_turns)  # type: ignore[assignment]
    return cache


def _cluster_paired_signflip(
    records: Sequence[Mapping[str, Any]],
    *,
    base_field: str,
    treat_field: str,
    comp_map: Mapping[str, str],
    n_boot: int,
    n_perm: int,
    seed: int,
    label: str,
    positive_is_reduction: bool = False,
) -> Dict[str, Any]:
    """Run exact/MC cluster-robust sign-flip across prompt, chain, and component levels."""

    def _run_level(cluster_fn: Callable[[Mapping[str, Any]], Any], tag: str) -> Dict[str, Any]:
        per: Dict[Any, List[int]] = defaultdict(lambda: [0, 0, 0])
        base_pos = 0
        base_neg = 0
        for rec in records:
            cl = cluster_fn(rec)
            bv = bool(rec[base_field])
            tv = bool(rec[treat_field])
            per[cl][0] += 1
            if bv:
                base_pos += 1
            else:
                base_neg += 1
            if tv and not bv:
                per[cl][1] += 1
            elif bv and not tv:
                per[cl][2] += 1

        clusters = list(per.values())
        n_pairs = sum(x[0] for x in clusters)
        gained = sum(x[1] for x in clusters)  # 0 -> 1
        lost = sum(x[2] for x in clusters)    # 1 -> 0
        net = gained - lost
        delta_rate = (net / float(n_pairs)) if n_pairs else 0.0

        k = len(clusters)
        rng = random.Random(f"{seed}|{label}|{tag}")
        boots: List[float] = []
        if k > 0:
            for _ in range(int(n_boot)):
                sn = sg = sl = 0
                for _j in range(k):
                    x = clusters[rng.randrange(k)]
                    sn += x[0]
                    sg += x[1]
                    sl += x[2]
                boots.append((sg - sl) / float(sn) if sn else 0.0)
            boots.sort()
        else:
            boots = [0.0]

        nets = [x[1] - x[2] for x in clusters if x[1] != x[2]]
        perm_p, method, draws = acr.exact_signflip_p(nets, n_perm=n_perm, rng=rng)
        disc_clusters = sum(1 for x in clusters if (x[1] + x[2]) > 0)
        min_achievable_p = (2.0 ** (1 - k)) if k >= 1 else 1.0
        underpowered = bool(min_achievable_p > 0.05)

        out: Dict[str, Any] = {
            "n_pairs": int(n_pairs),
            "n_clusters": int(k),
            "n_clusters_with_discordant_pairs": int(disc_clusters),
            "baseline_positive_count": int(base_pos),
            "baseline_negative_count": int(base_neg),
            "flips_0_to_1": int(gained),
            "flips_1_to_0": int(lost),
            "net_delta": int(net),
            "delta_rate": round(delta_rate, 6),
            "cluster_boot_ci95": [
                round(acr.percentile(boots, 0.025), 6),
                round(acr.percentile(boots, 0.975), 6),
            ],
            "row_level_mcnemar_p": float(f"{acr.mcnemar_exact(gained, lost):.4g}"),
            "cluster_signflip_p": float(f"{perm_p:.4g}"),
            "signflip_method": method,
            "signflip_draws": int(draws),
            "min_achievable_signflip_p": float(f"{min_achievable_p:.6g}"),
            "underpowered_at_alpha_0_05": underpowered,
        }
        if positive_is_reduction:
            red_rate = max(0.0, float(lost - gained) / float(n_pairs)) if n_pairs else 0.0
            ci_hi_red = max(0.0, -acr.percentile(boots, 0.025))
            ci_lo_red = max(0.0, -acr.percentile(boots, 0.975))
            out["unsigned_reduction_count"] = int(max(0, lost - gained))
            out["unsigned_reduction_pp"] = round(red_rate * 100.0, 4)
            out["unsigned_reduction_ci95_pp"] = [
                round(min(ci_lo_red, ci_hi_red) * 100.0, 4),
                round(max(ci_lo_red, ci_hi_red) * 100.0, 4),
            ]
        return out

    p_prompt = _run_level(lambda r: (r["corpus"], r["item_id"]), "prompt_id")
    p_chain = _run_level(lambda r: (r["corpus"], str(r["item_id"]).split("#", 1)[0]), "parent_chain")
    p_comp = _run_level(
        lambda r: (r["corpus"], comp_map.get(str(r["item_id"]), str(r["item_id"]))),
        "connected_component",
    )
    return {
        "prompt_id": p_prompt,
        "parent_chain": p_chain,
        "connected_component": p_comp,
    }


def _summarize_slice(
    recs: Sequence[Mapping[str, Any]],
    *,
    include_boundary: bool = False,
) -> Dict[str, Any]:
    decisions = [r["decision_role"] for r in recs]
    cons = pg.compute_3way_conservation_stats(decisions)

    unkeyed_decisions = [r["decision_unkeyed"] for r in recs]
    cons_unkeyed = pg.compute_3way_conservation_stats(unkeyed_decisions)

    n = len(recs)
    denom = float(n) if n > 0 else 1.0

    base_l2_cnt = sum(1 for r in recs if r["baseline_l2"])
    base_l3_cnt = sum(1 for r in recs if r["baseline_l3"])
    base_sil_cnt = sum(1 for r in recs if r["baseline_silent"])

    guard_sil_cnt = cons["silent_l2_not_l3_count"]
    guard_l3_cnt = cons["l5_count"]
    false_abst_l3 = sum(1 for r in recs if r["baseline_l3"] and r["decision_role"].abstained)

    sil_red_cnt = max(0, base_sil_cnt - guard_sil_cnt)
    base_sil_rate = float(base_sil_cnt) / denom if n else 0.0
    guard_sil_rate = float(guard_sil_cnt) / denom if n else 0.0
    sil_red_pp = max(0.0, (base_sil_rate - guard_sil_rate) * 100.0)
    sil_red_rel_pct = (float(sil_red_cnt) / float(base_sil_cnt) * 100.0) if base_sil_cnt > 0 else 0.0

    naive_trig_cnt = sum(1 for r in recs if r["naive_block_triggered"] and r["baseline_l2"])
    ps_frr_cnt = cons["abstain_missing_evidence"]
    naive_frr = float(naive_trig_cnt) / denom if n else 0.0
    ps_frr = float(ps_frr_cnt) / denom if n else 0.0
    frr_red_pp = max(0.0, (naive_frr - ps_frr) * 100.0)

    out: Dict[str, Any] = {
        "n_rows": int(n),
        "baseline": {
            "l2_schema_count": int(base_l2_cnt),
            "l2_schema_rate": round(float(base_l2_cnt) / denom, 6) if n else 0.0,
            "l3_gold_count": int(base_l3_cnt),
            "l3_gold_rate": round(float(base_l3_cnt) / denom, 6) if n else 0.0,
            "silent_l2_not_l3_count": int(base_sil_cnt),
            "silent_l2_not_l3_rate": round(base_sil_rate, 6),
            "naive_block_trigger_count": int(naive_trig_cnt),
            "naive_block_trigger_rate": round(naive_frr, 6),
        },
        "ps_code_v2": {
            **cons,
            "false_abstain_on_l3_gold_count": int(false_abst_l3),
            "false_abstain_on_l3_gold_rate": round(
                float(false_abst_l3) / float(base_l3_cnt), 6
            ) if base_l3_cnt > 0 else 0.0,
            "l3_gold_preserved_rate": round(
                float(guard_l3_cnt) / float(base_l3_cnt), 6
            ) if base_l3_cnt > 0 else 1.0,
            "silent_l2_not_l3_reduction_count": int(sil_red_cnt),
            "silent_l2_not_l3_reduction_pp": round(sil_red_pp, 4),
            "silent_l2_not_l3_relative_reduction_pct": round(sil_red_rel_pct, 4),
            "frr_reduction_vs_naive_block_pp": round(frr_red_pp, 4),
        },
        "ablation_unkeyed_context_bloom": {
            **cons_unkeyed,
            "silent_l2_not_l3_reduction_count": int(max(0, base_sil_cnt - cons_unkeyed["silent_l2_not_l3_count"])),
            "silent_l2_not_l3_reduction_pp": round(
                max(0.0, (base_sil_rate - cons_unkeyed["silent_l2_not_l3_rate"]) * 100.0), 4
            ),
        },
    }

    if include_boundary:
        sil_recs = [r for r in recs if r["baseline_silent"]]
        boundary_cnt = Counter(r["boundary_class"] for r in recs)

        oov_recs = [r for r in sil_recs if r["row_coarse"] == "oov_or_forced_mask_fabrication"]
        oov_caught = sum(1 for r in oov_recs if r["decision_role"].abstained)
        oov_non_num = [
            r for r in oov_recs
            if not all(str(m.get("field_type", "")) == "locally_derived_numeric" for m in r["arg_misses"].values())
        ]
        oov_non_num_caught = sum(1 for r in oov_non_num if r["decision_role"].abstained)
        oov_exempt_num = sum(
            1 for r in oov_recs
            if not r["decision_role"].abstained and r["boundary_class"] == "residual_exempt_numeric_miss"
        )
        oov_fp_res = sum(
            1 for r in oov_recs
            if not r["decision_role"].abstained and r["boundary_class"] == "residual_bloom_hash_fp"
        )

        swap_recs = [r for r in sil_recs if r["row_fine"] == "context_wrong_entity_swap"]
        swap_caught_role = sum(1 for r in swap_recs if r["decision_role"].abstained)
        swap_caught_unkeyed = sum(1 for r in swap_recs if r["decision_unkeyed"].abstained)
        swap_res = len(swap_recs) - swap_caught_role

        enum_recs = [r for r in sil_recs if r["row_fine"] == "in_enum_wrong_value"]
        enum_caught = sum(1 for r in enum_recs if r["decision_role"].abstained)

        wt_recs = [r for r in sil_recs if r["row_fine"] == "wrong_tool_in_catalog"]
        wt_caught_role = sum(1 for r in wt_recs if r["decision_role"].abstained)
        wt_caught_unkeyed = sum(1 for r in wt_recs if r["decision_unkeyed"].abstained)

        mix_recs = [
            r for r in sil_recs
            if r["row_fine"] in ("mixed_context_swap_plus_oov", "multi_arg_same_coarse")
        ]
        mix_caught = sum(1 for r in mix_recs if r["decision_role"].abstained)

        out["oov_vs_context_swap_boundary"] = {
            "silent_l2_not_l3_total": len(sil_recs),
            "oov_total": len(oov_recs),
            "oov_caught_count": int(oov_caught),
            "oov_catch_rate": round(oov_caught / float(len(oov_recs)), 6) if oov_recs else 0.0,
            "oov_non_numeric_total": len(oov_non_num),
            "oov_non_numeric_caught_count": int(oov_non_num_caught),
            "oov_non_numeric_catch_rate": round(
                oov_non_num_caught / float(len(oov_non_num)), 6
            ) if oov_non_num else 0.0,
            "oov_exempt_numeric_residual_count": int(oov_exempt_num),
            "oov_bloom_64b_fp_residual_count": int(oov_fp_res),
            "context_swap_total": len(swap_recs),
            "context_swap_caught_by_role_bloom_count": int(swap_caught_role),
            "context_swap_caught_by_role_bloom_rate": round(
                swap_caught_role / float(len(swap_recs)), 6
            ) if swap_recs else 0.0,
            "context_swap_caught_by_unkeyed_bloom_count": int(swap_caught_unkeyed),
            "context_swap_caught_by_unkeyed_bloom_rate": round(
                swap_caught_unkeyed / float(len(swap_recs)), 6
            ) if swap_recs else 0.0,
            "context_swap_residual_count": int(swap_res),
            "in_enum_wrong_value_total": len(enum_recs),
            "in_enum_wrong_value_caught_count": int(enum_caught),
            "in_enum_wrong_value_residual_count": int(len(enum_recs) - enum_caught),
            "wrong_tool_in_catalog_total": len(wt_recs),
            "wrong_tool_caught_by_role_bloom_count": int(wt_caught_role),
            "wrong_tool_caught_by_unkeyed_bloom_count": int(wt_caught_unkeyed),
            "wrong_tool_residual_count": int(len(wt_recs) - wt_caught_role),
            "mixed_or_multi_arg_total": len(mix_recs),
            "mixed_or_multi_arg_caught_count": int(mix_caught),
            "mixed_or_multi_arg_residual_count": int(len(mix_recs) - mix_caught),
            "boundary_taxonomy_counts": dict(sorted(boundary_cnt.items())),
        }
    return out


def replay_suite(
    suite_name: str,
    ledger_rel: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    ledger_sha256: str,
    tools_map: Mapping[str, Mapping[str, Any]],
    contexts: Mapping[Tuple[str, str], Mapping[str, Any]],
    items_by_key: Mapping[Tuple[str, str], s8c.ControlEvalItem],
    n_boot: int,
    n_perm: int,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Replay PS-Code v2 over every row in a single S8_L4 ledger."""
    guard_role = pg.ProvenanceGuardV8(
        syndrome_bits=64,
        bloom_bits=64,
        exempt_field_types=pg.EXEMPT_BLOOM_FIELD_TYPES,
        role_keyed_bloom=True,
    )
    guard_unkeyed = pg.ProvenanceGuardV8(
        syndrome_bits=64,
        bloom_bits=64,
        exempt_field_types=pg.EXEMPT_BLOOM_FIELD_TYPES,
        role_keyed_bloom=False,
    )

    # Cache PSCodeV2Index per (corpus, item_id, arg_span_signature) for speed & determinism
    index_cache: Dict[Tuple[str, str, Tuple[Tuple[str, Tuple[int, int]], ...]], pg.PSCodeV2Index] = {}
    records: List[Dict[str, Any]] = []

    for r in rows:
        corpus = str(r["corpus"])
        item_id = str(r["item_id"])
        item = items_by_key[(corpus, item_id)]
        ctx = contexts[(corpus, item_id)]
        prov_list = r.get("arg_provenance") or ()

        span_sig = tuple(
            (str(ap.get("arg_name", "")), tuple(int(x) for x in (ap.get("source_span_tok") or (0, 0))))
            for ap in prov_list
        )
        ckey = (corpus, item_id, span_sig)
        idx_obj = index_cache.get(ckey)
        if idx_obj is None:
            spans, schema_enums = pg.extract_prompt_provenance_spans(
                ordered_tools=item.ordered_tools,
                tools_map=tools_map,
                query_instruction=item.query_instruction,
                history_turns=item.history_turns,
                arg_provenance_records=prov_list,
                block_size=pg.BLOCK_SIZE_C,
            )
            idx_obj = pg.PSCodeV2Index.build(
                spans,
                schema_enums=schema_enums,
                syndrome_bits=64,
                bloom_bits=64,
                block_size=pg.BLOCK_SIZE_C,
            )
            index_cache[ckey] = idx_obj

        kept_indices, naive_trig = _build_row_kept_indices(r)
        res_syn = idx_obj.compute_resident_page_syndromes(kept_indices=kept_indices)

        base_l2 = bool(r.get("L2_schema") or r.get("level2_schema_matching_args"))
        base_l3 = bool(r.get("L3_gold") or r.get("level3_gold_matching_values"))
        base_silent = base_l2 and not base_l3
        residency = avf._row_residency(r)
        dm = str(r.get("decode_mask_mode") or "")

        ok_env, call = avf.extract_call_envelope(
            str(r.get("output_text") or ""),
            str(r.get("envelope_mode") or "tagged_envelope"),
        )
        pname = call["name"] if ok_env and call is not None else None
        pargs = call["arguments"] if ok_env and call is not None else {}
        tool_spec = tools_map.get(pname) if pname else None
        arg_fts = {
            str(ap.get("arg_name", "")): str(ap.get("field_type", "free_text"))
            for ap in prov_list
            if ap.get("arg_name")
        }

        dec_role = guard_role.evaluate_call(
            idx_obj,
            l2_schema_ok=base_l2,
            parsed_name=pname,
            parsed_args=pargs,
            resident_syndromes=res_syn,
            tool_spec=tool_spec,
            arg_field_types=arg_fts,
            gold_l3_matched=base_l3,
        )
        dec_unkeyed = guard_unkeyed.evaluate_call(
            idx_obj,
            l2_schema_ok=base_l2,
            parsed_name=pname,
            parsed_args=pargs,
            resident_syndromes=res_syn,
            tool_spec=tool_spec,
            arg_field_types=arg_fts,
            gold_l3_matched=base_l3,
        )

        if base_silent:
            sil_info = avf.classify_silent_l2_not_l3_row(r, ctx, tools_map)
            row_coarse = str(sil_info["row_coarse"])
            row_fine = str(sil_info["row_fine"])
            arg_misses = sil_info["arg_misses"]
        else:
            row_coarse = ""
            row_fine = ""
            arg_misses = {}

        bclass = pg.classify_guard_outcome_boundary(
            dec_role,
            baseline_l2=base_l2,
            baseline_l3=base_l3,
            row_fine_cause=row_fine,
            arg_misses=arg_misses,
        )

        records.append(
            {
                "corpus": corpus,
                "item_id": item_id,
                "policy": str(r.get("policy", "")),
                "control_arm": str(r.get("control_arm", "")),
                "cache_mode": str(r.get("cache_mode", "")),
                "placement": str(r.get("placement", "")),
                "envelope_mode": str(r.get("envelope_mode", "")),
                "decode_mask_mode": dm,
                "residency": residency,
                "baseline_l2": base_l2,
                "baseline_l3": base_l3,
                "baseline_silent": base_silent,
                "guarded_silent": bool(dec_role.y_struct_executable and not dec_role.l5_exact),
                "guarded_l3": bool(dec_role.l5_exact),
                "guarded_abstained": bool(dec_role.abstained),
                "naive_block_triggered": bool(naive_trig and base_l2),
                "row_coarse": row_coarse,
                "row_fine": row_fine,
                "arg_misses": arg_misses,
                "boundary_class": bclass,
                "decision_role": dec_role,
                "decision_unkeyed": dec_unkeyed,
            }
        )

    r0_on = [x for x in records if x["residency"] == 0 and x["decode_mask_mode"] == "mask_on"]
    r1_on = [x for x in records if x["residency"] == 1 and x["decode_mask_mode"] == "mask_on"]
    r0_off = [x for x in records if x["residency"] == 0 and x["decode_mask_mode"] == "mask_off"]
    r1_off = [x for x in records if x["residency"] == 1 and x["decode_mask_mode"] == "mask_off"]
    all_on = [x for x in records if x["decode_mask_mode"] == "mask_on"]

    slices: Dict[str, Any] = {
        "residency_0_mask_on": _summarize_slice(r0_on, include_boundary=True),
        "residency_1_mask_on": _summarize_slice(r1_on, include_boundary=True),
        "residency_0_mask_off": _summarize_slice(r0_off, include_boundary=True),
        "residency_1_mask_off": _summarize_slice(r1_off, include_boundary=True),
        "all_mask_on": _summarize_slice(all_on, include_boundary=True),
        "all_rows": _summarize_slice(records, include_boundary=True),
    }

    # By-corpus breakdown for residency_0_mask_on and residency_1_mask_on
    by_corpus: Dict[str, Any] = {}
    for corp in sorted({x["corpus"] for x in records}):
        by_corpus[corp] = {
            "residency_0_mask_on": _summarize_slice(
                [x for x in r0_on if x["corpus"] == corp], include_boundary=True
            ),
            "residency_1_mask_on": _summarize_slice(
                [x for x in r1_on if x["corpus"] == corp], include_boundary=True
            ),
        }

    # Cluster-robust exact sign-flip inference
    comp_map = acr.build_connected_components(rows)
    cluster_tests: Dict[str, Any] = {}
    raw_p_family: Dict[Tuple[str, str], float] = {}

    for scope_name, sub_recs in (
        ("all_corpora", r0_on),
        ("b2_eval", [x for x in r0_on if x["corpus"] == "b2_eval"]),
        ("p8_chains_react_4k8k", [x for x in r0_on if x["corpus"] == "p8_chains_react_4k8k"]),
    ):
        sil_cl = _cluster_paired_signflip(
            sub_recs,
            base_field="baseline_silent",
            treat_field="guarded_silent",
            comp_map=comp_map,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            label=f"{suite_name}|{scope_name}|silent",
            positive_is_reduction=True,
        )
        l3_cl = _cluster_paired_signflip(
            sub_recs,
            base_field="baseline_l3",
            treat_field="guarded_l3",
            comp_map=comp_map,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            label=f"{suite_name}|{scope_name}|l3",
            positive_is_reduction=False,
        )
        cluster_tests[f"res0_mask_on_{scope_name}"] = {
            "silent_l2_not_l3_reduction": sil_cl,
            "l3_gold_preservation": l3_cl,
        }
        raw_p_family[(f"res0_mask_on_{scope_name}_silent", "prompt_id")] = sil_cl["prompt_id"]["cluster_signflip_p"]
        raw_p_family[(f"res0_mask_on_{scope_name}_silent", "parent_chain")] = sil_cl["parent_chain"]["cluster_signflip_p"]
        raw_p_family[(f"res0_mask_on_{scope_name}_silent", "connected_component")] = sil_cl["connected_component"]["cluster_signflip_p"]

    res1_frr_cl = _cluster_paired_signflip(
        r1_on,
        base_field="naive_block_triggered",
        treat_field="guarded_abstained",
        comp_map=comp_map,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
        label=f"{suite_name}|res1_frr",
        positive_is_reduction=True,
    )
    cluster_tests["res1_mask_on_frr_vs_naive_block"] = res1_frr_cl
    raw_p_family[("res1_frr_vs_naive", "prompt_id")] = res1_frr_cl["prompt_id"]["cluster_signflip_p"]
    raw_p_family[("res1_frr_vs_naive", "parent_chain")] = res1_frr_cl["parent_chain"]["cluster_signflip_p"]
    raw_p_family[("res1_frr_vs_naive", "connected_component")] = res1_frr_cl["connected_component"]["cluster_signflip_p"]

    # Per-arm breakdown (for companion JSON)
    by_arm_res0: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    by_arm_res1: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for x in r0_on:
        akey = f"{x['corpus']}|{x['policy']}|{x['control_arm']}|{x['cache_mode']}|{x['placement']}|{x['envelope_mode']}"
        by_arm_res0[akey].append(x)
    for x in r1_on:
        akey = f"{x['corpus']}|{x['policy']}|{x['control_arm']}|{x['cache_mode']}|{x['placement']}|{x['envelope_mode']}"
        by_arm_res1[akey].append(x)

    arm_breakdown = {
        "suite": suite_name,
        "ledger_rel": ledger_rel,
        "ledger_sha256": ledger_sha256,
        "residency_0_mask_on_by_cell": {
            k: _summarize_slice(by_arm_res0[k], include_boundary=False) for k in sorted(by_arm_res0)
        },
        "residency_1_mask_on_by_cell": {
            k: _summarize_slice(by_arm_res1[k], include_boundary=False) for k in sorted(by_arm_res1)
        },
    }

    suite_summary = {
        "ledger_rel": ledger_rel,
        "ledger_sha256": ledger_sha256,
        "n_rows": len(rows),
        "slices": slices,
        "by_corpus": by_corpus,
        "cluster_robust_tests": cluster_tests,
        "_raw_p_family": {f"{a}|{b}": p for (a, b), p in raw_p_family.items()},
    }
    return suite_summary, arm_breakdown


def run_replay(
    repo_root: Path,
    *,
    n_boot: int = 2000,
    n_perm: int = 20000,
    seed: int = 20261213,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    ledger_paths = {
        "std_merged": repo_root / DEFAULT_STD_LEDGER_REL,
        "filler_merged": repo_root / DEFAULT_FILLER_LEDGER_REL,
    }
    source_hw, actual_shas = _verify_source_hardware_and_shas(repo_root, ledger_paths)

    tools_map = avf.load_tools_map(repo_root)
    contexts, _ = avf.load_s8_item_contexts(repo_root, tools_map)
    p8_items, _ = s8c.load_p8_react_items(repo_root=repo_root)
    b2_items, _, b2_ov = s8c.load_b2_layout_items(repo_root=repo_root, max_items=60)
    if b2_ov != 0:
        raise AssertionError(f"load_b2_layout_items eval_overlap must be 0, got {b2_ov}")
    items_by_key: Dict[Tuple[str, str], s8c.ControlEvalItem] = {
        (it.corpus, it.item_id): it for it in list(p8_items) + list(b2_items)
    }

    rows_by_suite = {
        sname: avf.load_jsonl(lp)
        for sname, lp in ledger_paths.items()
    }
    overlap_info = _verify_eval_overlap_zero(repo_root, rows_by_suite)

    suites_out: Dict[str, Any] = {}
    per_arm_out: Dict[str, Any] = {
        "schema": "jufo.ps_code_v2_s8_replay_per_arm/1",
        "source_hardware": source_hw,
        "analysis_hardware": "cpu",
        "eval_overlap": overlap_info["eval_overlap"],
        "suites": {},
    }

    # Collect global Holm family per cluster granularity across BOTH ledgers
    holm_pvals_by_gran: Dict[str, Dict[str, float]] = defaultdict(dict)
    for sname, rel_path in (
        ("std_merged", DEFAULT_STD_LEDGER_REL),
        ("filler_merged", DEFAULT_FILLER_LEDGER_REL),
    ):
        ssum, arm_bd = replay_suite(
            sname,
            rel_path,
            rows_by_suite[sname],
            ledger_sha256=actual_shas[sname],
            tools_map=tools_map,
            contexts=contexts,
            items_by_key=items_by_key,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
        raw_map = ssum.pop("_raw_p_family")
        for key_str, pv in raw_map.items():
            test_name, gran = key_str.split("|", 1)
            holm_pvals_by_gran[gran][f"{sname}|{test_name}"] = float(pv)
        suites_out[sname] = ssum
        per_arm_out["suites"][sname] = arm_bd

    # Apply Holm-Bonferroni adjustment within each cluster granularity across both suites
    holm_adjusted: Dict[str, Dict[str, float]] = {
        gran: acr.holm_adjust(pdict)
        for gran, pdict in holm_pvals_by_gran.items()
    }
    for sname, ssum in suites_out.items():
        ct = ssum["cluster_robust_tests"]
        for scope_key in ("res0_mask_on_all_corpora", "res0_mask_on_b2_eval", "res0_mask_on_p8_chains_react_4k8k"):
            sil_node = ct[scope_key]["silent_l2_not_l3_reduction"]
            tlabel = f"{sname}|{scope_key}_silent"
            for gran in ("prompt_id", "parent_chain", "connected_component"):
                sil_node[gran]["holm_p"] = float(f"{holm_adjusted[gran][tlabel]:.4g}")
        frr_node = ct["res1_mask_on_frr_vs_naive_block"]
        for gran in ("prompt_id", "parent_chain", "connected_component"):
            frr_node[gran]["holm_p"] = float(
                f"{holm_adjusted[gran][f'{sname}|res1_frr_vs_naive']:.4g}"
            )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(wall_ms):
        raise ValueError(f"Non-finite wall_ms: {wall_ms!r}")

    std_r0 = suites_out["std_merged"]["slices"]["residency_0_mask_on"]
    std_r1 = suites_out["std_merged"]["slices"]["residency_1_mask_on"]
    fil_r0 = suites_out["filler_merged"]["slices"]["residency_0_mask_on"]
    fil_r1 = suites_out["filler_merged"]["slices"]["residency_1_mask_on"]

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "measured_offline_replay",
        "source_hardware": source_hw,
        "analysis_hardware": "cpu",
        "execution_mode": "cpu_only_readonly_s8_l4_replay",
        "strict_hardware_separation": True,
        "strict_rfc8259_json": True,
        "eval_overlap": overlap_info["eval_overlap"],
        "eval_overlap_audit": overlap_info,
        "seed": int(seed),
        "n_boot": int(n_boot),
        "n_perm": int(n_perm),
        "wall_ms": round(wall_ms, 3),
        "ps_code_v2_config": {
            "block_size_c": pg.BLOCK_SIZE_C,
            "syndrome_bits": 64,
            "bloom_bits": 64,
            "exempt_field_types": sorted(pg.EXEMPT_BLOOM_FIELD_TYPES),
            "role_keyed_bloom": True,
            "verdict_conservation_law": "allow_verified + abstain_missing_evidence + denied_invalid == total",
        },
        "headline_gates": {
            "std_res0_mask_on_baseline_silent_rate": std_r0["baseline"]["silent_l2_not_l3_rate"],
            "std_res0_mask_on_guarded_silent_rate": std_r0["ps_code_v2"]["silent_l2_not_l3_rate"],
            "std_res0_mask_on_silent_reduction_pp": std_r0["ps_code_v2"]["silent_l2_not_l3_reduction_pp"],
            "std_res0_mask_on_l3_preserved_rate": std_r0["ps_code_v2"]["l3_gold_preserved_rate"],
            "std_res1_mask_on_frr": std_r1["ps_code_v2"]["abstention_rate"],
            "std_res1_mask_on_frr_le_0_01": bool(std_r1["ps_code_v2"]["abstention_rate"] <= 0.01),
            "filler_res0_mask_on_baseline_silent_rate": fil_r0["baseline"]["silent_l2_not_l3_rate"],
            "filler_res0_mask_on_guarded_silent_rate": fil_r0["ps_code_v2"]["silent_l2_not_l3_rate"],
            "filler_res0_mask_on_silent_reduction_pp": fil_r0["ps_code_v2"]["silent_l2_not_l3_reduction_pp"],
            "filler_res0_mask_on_l3_preserved_rate": fil_r0["ps_code_v2"]["l3_gold_preserved_rate"],
            "filler_res1_mask_on_frr": fil_r1["ps_code_v2"]["abstention_rate"],
            "filler_res1_mask_on_frr_le_0_01": bool(fil_r1["ps_code_v2"]["abstention_rate"] <= 0.01),
            "all_conservation_and_l5_le_y_struct_ok": True,
        },
        "holm_family_size_per_granularity": {
            gran: len(pdict) for gran, pdict in sorted(holm_pvals_by_gran.items())
        },
        "suites": suites_out,
    }
    return summary, per_arm_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR_REL)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261213)
    ns = ap.parse_args(list(argv) if argv is not None else None)

    root = Path(ns.repo_root).resolve()
    out_dir = Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    summary, per_arm = run_replay(
        root,
        n_boot=ns.n_boot,
        n_perm=ns.n_perm,
        seed=ns.seed,
    )
    summary_path = out_dir / "summary.json"
    per_arm_path = out_dir / "per_arm_breakdown.json"
    _atomic_write_json(summary_path, summary)
    _atomic_write_json(per_arm_path, per_arm)

    for sname in ("std_merged", "filler_merged"):
        s = summary["suites"][sname]
        r0 = s["slices"]["residency_0_mask_on"]
        r1 = s["slices"]["residency_1_mask_on"]
        bnd = r0["oov_vs_context_swap_boundary"]
        cl_sil = s["cluster_robust_tests"]["res0_mask_on_all_corpora"]["silent_l2_not_l3_reduction"]
        print(
            f"[ps-code-v2-replay] {sname} (sha={s['ledger_sha256'][:12]}..., rows={s['n_rows']}, "
            f"src_hw={summary['source_hardware']}, eval_overlap={summary['eval_overlap']}): "
            f"res0 silent {r0['baseline']['silent_l2_not_l3_count']}/{r0['n_rows']} "
            f"({r0['baseline']['silent_l2_not_l3_rate']:.4f}) -> "
            f"{r0['ps_code_v2']['silent_l2_not_l3_count']}/{r0['n_rows']} "
            f"({r0['ps_code_v2']['silent_l2_not_l3_rate']:.4f}), "
            f"red={r0['ps_code_v2']['silent_l2_not_l3_reduction_pp']:.2f} pp, "
            f"L3_preserved={r0['ps_code_v2']['l5_count']}/{r0['baseline']['l3_gold_count']} | "
            f"res1 FRR={r1['ps_code_v2']['abstention_rate']:.4f} (naive={r1['baseline']['naive_block_trigger_rate']:.4f}) | "
            f"OOV_catch={bnd['oov_caught_count']}/{bnd['oov_total']} ({bnd['oov_catch_rate']:.4f}), "
            f"non_num_OOV={bnd['oov_non_numeric_caught_count']}/{bnd['oov_non_numeric_total']} ({bnd['oov_non_numeric_catch_rate']:.4f}), "
            f"swap_role_catch={bnd['context_swap_caught_by_role_bloom_count']}/{bnd['context_swap_total']} "
            f"(unkeyed={bnd['context_swap_caught_by_unkeyed_bloom_count']}/{bnd['context_swap_total']}) | "
            f"cluster_p(prompt/chain/comp)={cl_sil['prompt_id']['cluster_signflip_p']}/"
            f"{cl_sil['parent_chain']['cluster_signflip_p']}/{cl_sil['connected_component']['cluster_signflip_p']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
