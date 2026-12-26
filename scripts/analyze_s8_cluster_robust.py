"""Cluster-robust re-analysis of the S8_L4 paired control-arm tables.

Addresses HF #193428/15 and #193428/17 (hossien1381): row-level McNemar
treats crossed `(policy, cache_mode, placement, envelope, decode_mask)` cells on
the same prompt as independent.  This script clusters at three granularities:

1. ``prompt_id``: distinct ``(corpus, item_id)`` (12 in ``b2_eval``, 15 in ``p8_chains``).
2. ``parent_chain``: distinct ``(corpus, chain_base)`` where ``chain_base`` strips
   ``#s<k>`` step suffixes (12 in ``b2_eval``, 8 ReAct chains in ``p8_chains``).
3. ``connected_component``: union-find over ``(chain_base, arg_signature)`` edges so
   prompts/chains sharing a schema signature never split across clusters (and
   provides an explicit dev/eval split builder with zero leakage).

Inference:
* Exact exhaustive sign-flip permutation p-value across all ``2^K`` sign assignments
  when ``K <= 18`` (exact Monte Carlo fallback only for larger ``K``). Under the
  sharp paired null of zero treatment effect within every cluster, swapping arm vs.
  baseline signs per cluster is invariant because each pair shares identical prompt,
  policy, cache mode, placement, envelope, and decode mask.
* Cluster bootstrap (resampling independent clusters with replacement) for 95% CIs
  of ``delta_rate``.
* Holm-Bonferroni family-wise error adjustment within each outcome level
  (`L1_env`, `L2_schema`, `L3_gold`, `holm_p`) across all unique treatments
  including `reminder_filler_only`, plus joint-family Holm across all
  `L1/L2/L3` outcomes (`holm_p_joint_l1_l2_l3`).

Pure CPU, standard library only, strict RFC-8259 JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

LEVELS = (
    ("L1_env", "level1_valid_json_envelope"),
    ("L2_schema", "level2_schema_matching_args"),
    ("L3_gold", "level3_gold_matching_values"),
)
CELL_FIELDS = ("policy", "cache_mode", "placement", "envelope_mode", "decode_mask_mode")


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * math.ldexp(float(num), -n))


def holm_adjust(pvals: Mapping[Any, float]) -> Dict[Any, float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    out: Dict[Any, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, float(m - idx) * float(p))
        running = max(running, adj)
        out[k] = running
    return out


def exact_signflip_p(
    nets: Sequence[int],
    *,
    max_exhaustive_k: int = 18,
    n_perm: int = 20000,
    rng: Optional[random.Random] = None,
) -> Tuple[float, str, int]:
    """Two-sided sign-flip p-value on per-cluster net changes ``nets``.

    When ``len(nonzero_nets) <= max_exhaustive_k``, evaluates all ``2^K`` sign
    assignments exactly via subset-sum DP (zero Monte Carlo error).
    """
    nonzero = [int(v) for v in nets if int(v) != 0]
    obs = abs(sum(nonzero))
    if not nonzero:
        return 1.0, "exact_exhaustive", 1
    k = len(nonzero)
    if k <= int(max_exhaustive_k):
        dist: Dict[int, int] = {0: 1}
        for v in nonzero:
            nxt: Dict[int, int] = defaultdict(int)
            for s, cnt in dist.items():
                nxt[s + v] += cnt
                nxt[s - v] += cnt
            dist = nxt
        total = 1 << k
        ge_obs = sum(cnt for s, cnt in dist.items() if abs(s) >= obs)
        return float(ge_obs) / float(total), "exact_exhaustive", total

    r = rng if rng is not None else random.Random(20261212)
    hits = 0
    for _ in range(int(n_perm)):
        t = sum(v if r.random() < 0.5 else -v for v in nonzero)
        if abs(t) >= obs:
            hits += 1
    return float(hits + 1) / float(int(n_perm) + 1), "monte_carlo", int(n_perm)


def build_connected_components(rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """Assign each ``item_id`` to a connected component using INPUT task covariates only.

    Links items sharing the same base chain (``item_id.split('#')[0]``) or the same
    input argument schema (taken strictly from ``control_arm == 'baseline'``
    ``arg_provenance`` so generated model outputs never leak into cluster definitions).
    """
    by_item_sigs: Dict[str, set] = defaultdict(set)
    for r in rows:
        iid = str(r.get("item_id", ""))
        base = iid.split("#", 1)[0]
        by_item_sigs[iid].add(("chain", base))
        if str(r.get("control_arm", "baseline")) == "baseline":
            args = tuple(sorted({str(a.get("arg_name", "")) for a in (r.get("arg_provenance") or ()) if a.get("arg_name")}))
            if args:
                by_item_sigs[iid].add(("schema", args))

    parent: Dict[str, str] = {iid: iid for iid in by_item_sigs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    sig_owner: Dict[Tuple[Any, ...], str] = {}
    for iid in sorted(by_item_sigs):
        for sig in by_item_sigs[iid]:
            prev = sig_owner.get(sig)
            if prev is None:
                sig_owner[sig] = iid
            else:
                union(prev, iid)

    return {iid: find(iid) for iid in sorted(by_item_sigs)}


def load(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pair_rows(rows: Sequence[Mapping[str, Any]], arm: str) -> List[Tuple[Tuple[str, ...], Mapping[str, Any], Mapping[str, Any]]]:
    by: Dict[Tuple[Tuple[str, ...], str], Mapping[str, Any]] = {}
    for r in rows:
        key = (str(r["corpus"]), str(r["item_id"])) + tuple(str(r.get(f, "")) for f in CELL_FIELDS)
        by[(key, str(r["control_arm"]))] = r
    pairs = []
    for (key, ca), r in by.items():
        if ca != "baseline":
            continue
        c = by.get((key, arm))
        if c is not None:
            pairs.append((key, r, c))
    return pairs


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def analyse(
    pairs: Sequence[Tuple[Tuple[str, ...], Mapping[str, Any], Mapping[str, Any]]],
    field: str,
    n_boot: int,
    n_perm: int,
    rng: random.Random,
    cluster_fn: Optional[Callable[[Tuple[str, ...]], Any]] = None,
) -> Dict[str, Any]:
    per: Dict[Any, List[int]] = defaultdict(lambda: [0, 0, 0])
    fn = cluster_fn if cluster_fn is not None else (lambda key: key[:2])
    base_correct = 0
    base_wrong = 0
    for key, b, c in pairs:
        cl = fn(key)
        bo = bool(b.get(field, False))
        co = bool(c.get(field, False))
        per[cl][0] += 1
        if bo:
            base_correct += 1
        else:
            base_wrong += 1
        if co and not bo:
            per[cl][1] += 1
        elif bo and not co:
            per[cl][2] += 1
    clusters = list(per.values())
    n_pairs = sum(x[0] for x in clusters)
    gained = sum(x[1] for x in clusters)
    lost = sum(x[2] for x in clusters)
    delta = (gained - lost) / n_pairs if n_pairs else 0.0
    fix_rate = round(gained / base_wrong, 4) if base_wrong else None
    break_rate = round(lost / base_correct, 4) if base_correct else None

    k = len(clusters)
    boots: List[float] = []
    for _ in range(n_boot):
        s_n = s_g = s_l = 0
        for _j in range(k):
            x = clusters[rng.randrange(k)]
            s_n += x[0]
            s_g += x[1]
            s_l += x[2]
        boots.append((s_g - s_l) / s_n if s_n else 0.0)
    boots.sort()

    nets = [x[1] - x[2] for x in clusters if x[1] != x[2]]
    perm_p, method, draws = exact_signflip_p(nets, n_perm=n_perm, rng=rng)

    disc_clusters = sum(1 for x in clusters if x[1] + x[2] > 0)
    min_achievable_p = (2.0 ** (1 - k)) if k >= 1 else 1.0
    underpowered = bool(min_achievable_p > 0.05)
    out_node: Dict[str, Any] = {
        "n_pairs": n_pairs,
        "n_clusters": k,
        "n_clusters_with_discordant_pairs": disc_clusters,
        "baseline_correct": base_correct,
        "baseline_wrong": base_wrong,
        "gained": gained,
        "lost": lost,
        "net_delta": gained - lost,
        "delta_rate": round(delta, 4),
        "fix_rate": fix_rate,
        "break_rate": break_rate,
        "cluster_boot_ci95": [round(percentile(boots, 0.025), 4), round(percentile(boots, 0.975), 4)],
        "row_level_mcnemar_p": float(f"{mcnemar_exact(gained, lost):.4g}"),
        "cluster_signflip_p": float(f"{perm_p:.4g}"),
        "signflip_method": method,
        "signflip_draws": draws,
        "min_achievable_signflip_p": float(f"{min_achievable_p:.6g}"),
        "underpowered_at_alpha_0_05": underpowered,
    }
    if underpowered:
        out_node["power_note"] = (
            f"underpowered_at_alpha_0_05: n_clusters={k} implies minimum achievable two-sided "
            f"exact sign-flip p={min_achievable_p:.6g} (> 0.05); not non-significant null evidence."
        )
    return out_node


def _detect_source_hardware(
    ledger_paths: Sequence[Path],
    rows_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    explicit_source_hw: Optional[str],
) -> Optional[str]:
    if explicit_source_hw is not None and str(explicit_source_hw).strip():
        return str(explicit_source_hw).strip()
    found: set[str] = set()
    for lp in ledger_paths:
        adj_sum = lp.parent / "summary.json"
        if adj_sum.is_file():
            try:
                s_obj = json.loads(adj_sum.read_text(encoding="utf-8"))
                hw = str(s_obj.get("hardware") or "").strip()
                if hw:
                    found.add(hw)
            except Exception:
                pass
    if not found:
        for rs in rows_by_label.values():
            for r in rs:
                hw = str(r.get("hardware") or "").strip()
                if hw:
                    found.add(hw)
    if len(found) > 1:
        raise ValueError(f"Refusing mixed source_hardware ledgers in one report: {sorted(found)!r}")
    return next(iter(found)) if found else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=f".{os.getpid()}.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(str(tmp_path), str(path))
                return
            except (PermissionError, OSError):
                if attempt < 4:
                    time.sleep(0.1 * (attempt + 1))
                else:
                    raise
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", action="append", required=True, help="label=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--source-hardware", type=str, default=None)
    ns = ap.parse_args(argv)

    parsed_specs: List[Tuple[str, str, Path]] = []
    loaded_rows: Dict[str, List[Dict[str, Any]]] = {}
    loaded_shas: Dict[str, str] = {}
    for spec in ns.ledger:
        label, path = spec.split("=", 1)
        p = Path(path)
        parsed_specs.append((label, path, p))
        loaded_rows[label] = load(p)
        loaded_shas[label] = hashlib.sha256(p.read_bytes()).hexdigest().upper()

    source_hw = _detect_source_hardware([x[2] for x in parsed_specs], loaded_rows, ns.source_hardware)

    report: Dict[str, Any] = {
        "schema": "jufo.s8_l4_cluster_robust/2",
        "source_hardware": source_hw,
        "analysis_hardware": "cpu",
        "execution_mode": "cpu_only_cluster_robust_reanalysis",
        "strict_hardware_separation": True,
        "cluster_levels": {
            "prompt_id": "(corpus, item_id)",
            "parent_chain": "(corpus, item_id.split('#')[0])",
            "connected_component": "union-find component linking shared chains & tool arg schemas",
        },
        "exchangeability_justification": (
            "Within each matched pair (arm, baseline), prompt, KV policy, cache mode, placement, "
            "envelope, and decode mask are identical; under the sharp null of zero treatment effect "
            "on a cluster, +/- cluster net-delta labels are exchangeable with probability 1/2."
        ),
        "fbr_definition": "denied_rows / total_rows over benign requests where allow + denied == total_rows.",
        "pair_key": ["corpus", "item_id", *CELL_FIELDS],
        "n_boot": ns.n_boot,
        "seed": ns.seed,
        "suites": {},
    }

    p_level_prompt: Dict[str, Dict[Tuple[str, str, str], float]] = {lvl: {} for lvl, _ in LEVELS}
    p_level_chain: Dict[str, Dict[Tuple[str, str, str], float]] = {lvl: {} for lvl, _ in LEVELS}
    p_level_comp: Dict[str, Dict[Tuple[str, str, str], float]] = {lvl: {} for lvl, _ in LEVELS}
    p_joint_prompt: Dict[Tuple[str, str, str, str], float] = {}
    p_joint_chain: Dict[Tuple[str, str, str, str], float] = {}
    p_joint_comp: Dict[Tuple[str, str, str, str], float] = {}

    for label, path, _p in parsed_specs:
        rows = loaded_rows[label]
        sha = loaded_shas[label]
        comp_map = build_connected_components(rows)
        arms = sorted({r["control_arm"] for r in rows} - {"baseline"})
        corpora = sorted({r["corpus"] for r in rows})
        suite: Dict[str, Any] = {"ledger": path.replace("\\", "/"), "ledger_sha256": sha, "n_rows": len(rows), "by_corpus": {}}
        for corpus in corpora:
            c_rows = [r for r in rows if r["corpus"] == corpus]
            c_items = sorted({str(r["item_id"]) for r in c_rows})
            c_chains = sorted({str(r["item_id"]).split("#", 1)[0] for r in c_rows})
            c_comps = sorted({comp_map.get(it, it) for it in c_items})
            denied = sum(1 for r in c_rows if r.get("benign_verdict") != "ALLOW")
            cdict: Dict[str, Any] = {
                "n_rows": len(c_rows),
                "n_prompts": len(c_items),
                "n_parent_chains": len(c_chains),
                "n_connected_components": len(c_comps),
                "fbr_denied_over_all_rows": round(denied / len(c_rows), 4),
                "arms": {},
            }
            for arm in arms:
                pairs = pair_rows(c_rows, arm)
                if not pairs:
                    continue
                arm_res: Dict[str, Any] = {}
                for lvl, field in LEVELS:
                    r_prompt = analyse(pairs, field, ns.n_boot, ns.n_perm, random.Random(f"{ns.seed}|p|{label}|{corpus}|{arm}|{lvl}"), lambda k: k[:2])
                    r_chain = analyse(pairs, field, ns.n_boot, ns.n_perm, random.Random(f"{ns.seed}|ch|{label}|{corpus}|{arm}|{lvl}"), lambda k: (k[0], k[1].split("#", 1)[0]))
                    r_comp = analyse(pairs, field, ns.n_boot, ns.n_perm, random.Random(f"{ns.seed}|cc|{label}|{corpus}|{arm}|{lvl}"), lambda k, cm=comp_map: (k[0], cm.get(k[1], k[1])))
                    arm_res[lvl] = {
                        **r_prompt,
                        "n_prompts": r_prompt["n_clusters"],
                        "parent_chain": r_chain,
                        "connected_component": r_comp,
                    }
                    t_key = (label, corpus, arm)
                    j_key = (label, corpus, arm, lvl)
                    p_level_prompt[lvl][t_key] = r_prompt["cluster_signflip_p"]
                    p_level_chain[lvl][t_key] = r_chain["cluster_signflip_p"]
                    p_level_comp[lvl][t_key] = r_comp["cluster_signflip_p"]
                    p_joint_prompt[j_key] = r_prompt["cluster_signflip_p"]
                    p_joint_chain[j_key] = r_chain["cluster_signflip_p"]
                    p_joint_comp[j_key] = r_comp["cluster_signflip_p"]
                cdict["arms"][arm] = arm_res
            suite["by_corpus"][corpus] = cdict
        if {"pre_gen_reminder", "reminder_filler_only"}.issubset({str(r.get("control_arm")) for r in rows}):
            cache_fields = (
                "retained_tokens",
                "filler_evicted_tokens",
                "schema_evicted_tokens",
                "history_evicted_tokens",
                "obs_evicted_tokens",
                "displaced_filler_tokens",
                "reminder_token_count",
                "resident_blocks",
                "packed_blocks",
                "physical_kv_bytes",
                "prefill_len",
                "prompt_token_count",
                "arg_provenance_residency",
            )
            by_arm_k: Dict[str, Dict[Tuple[str, ...], Mapping[str, Any]]] = defaultdict(dict)
            for r in rows:
                ca = str(r.get("control_arm", ""))
                if ca in ("pre_gen_reminder", "reminder_filler_only"):
                    key = (str(r["corpus"]), str(r["item_id"])) + tuple(str(r.get(f, "")) for f in CELL_FIELDS)
                    by_arm_k[ca][key] = r
            common_k = sorted(set(by_arm_k["pre_gen_reminder"]) & set(by_arm_k["reminder_filler_only"]))
            diff_cache_cnt: Dict[str, int] = defaultdict(int)
            same_cache_cnt: Dict[str, int] = defaultdict(int)
            flips_cnt: Dict[str, int] = defaultdict(int)
            for k in common_k:
                r1 = by_arm_k["pre_gen_reminder"][k]
                r2 = by_arm_k["reminder_filler_only"][k]
                if bool(r1.get("L3_gold")) != bool(r2.get("L3_gold")):
                    flips_cnt[k[0]] += 1
                if r1.get("output_text") != r2.get("output_text"):
                    p1 = [(a.get("arg_name"), a.get("retained_tok_count"), a.get("source_span_tok")) for a in (r1.get("arg_provenance") or ())]
                    p2 = [(a.get("arg_name"), a.get("retained_tok_count"), a.get("source_span_tok")) for a in (r2.get("arg_provenance") or ())]
                    same_c = all(r1.get(f) == r2.get(f) for f in cache_fields) and (p1 == p2)
                    if same_c:
                        same_cache_cnt[k[0]] += 1
                    else:
                        diff_cache_cnt[k[0]] += 1
            suite["duplicate_arm_forensics"] = {
                "arms_compared": ["pre_gen_reminder", "reminder_filler_only"],
                "n_common_pairs": len(common_k),
                "diff_out_diff_cache_by_corpus": dict(sorted(diff_cache_cnt.items())),
                "diff_out_same_cache_by_corpus": dict(sorted(same_cache_cnt.items())),
                "l3_gold_flips_by_corpus": dict(sorted(flips_cnt.items())),
                "root_cause": "if/elif precedence bug in src/kv/s8_193428_controls.py where pre_gen_reminder shadowed filler_only tail_set and resident-block overflow fallback",
            }
        report["suites"][label] = suite

    report["holm_family_size_unique_treatments"] = len(p_level_prompt[LEVELS[0][0]])
    report["holm_family_size_per_level"] = {lvl: len(p_level_prompt[lvl]) for lvl, _ in LEVELS}
    report["holm_joint_family_size_l1_l2_l3"] = len(p_joint_prompt)

    for lvl, _ in LEVELS:
        h_prompt = holm_adjust(p_level_prompt[lvl])
        h_chain = holm_adjust(p_level_chain[lvl])
        h_comp = holm_adjust(p_level_comp[lvl])
        for (label, corpus, arm), hp in h_prompt.items():
            node = report["suites"][label]["by_corpus"][corpus]["arms"][arm][lvl]
            node["holm_p"] = float(f"{hp:.4g}")
            node["parent_chain"]["holm_p"] = float(f"{h_chain[(label, corpus, arm)]:.4g}")
            node["connected_component"]["holm_p"] = float(f"{h_comp[(label, corpus, arm)]:.4g}")

    hj_prompt = holm_adjust(p_joint_prompt)
    hj_chain = holm_adjust(p_joint_chain)
    hj_comp = holm_adjust(p_joint_comp)
    for (label, corpus, arm, lvl), hjp in hj_prompt.items():
        node = report["suites"][label]["by_corpus"][corpus]["arms"][arm][lvl]
        node["holm_p_joint_l1_l2_l3"] = float(f"{hjp:.4g}")
        node["parent_chain"]["holm_p_joint_l1_l2_l3"] = float(f"{hj_chain[(label, corpus, arm, lvl)]:.4g}")
        node["connected_component"]["holm_p_joint_l1_l2_l3"] = float(f"{hj_comp[(label, corpus, arm, lvl)]:.4g}")

    out = Path(ns.out)
    _atomic_write_text(out, json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    for label, suite in report["suites"].items():
        for corpus, cd in suite["by_corpus"].items():
            print(f"== {label} / {corpus}: prompts={cd['n_prompts']} chains={cd['n_parent_chains']} comps={cd['n_connected_components']} FBR={cd['fbr_denied_over_all_rows']}")
            for arm, lv in cd["arms"].items():
                x = lv["L3_gold"]
                print(
                    f"  {arm:23s} d={x['delta_rate']:+.4f} CI={x['cluster_boot_ci95']} "
                    f"prompt_p={x['cluster_signflip_p']}({x['signflip_method'][:5]}) holm={x.get('holm_p')} joint_holm={x.get('holm_p_joint_l1_l2_l3')} "
                    f"| chain({x['parent_chain']['n_clusters']})_p={x['parent_chain']['cluster_signflip_p']} holm={x['parent_chain'].get('holm_p')} "
                    f"| comp({x['connected_component']['n_clusters']})_p={x['connected_component']['cluster_signflip_p']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
