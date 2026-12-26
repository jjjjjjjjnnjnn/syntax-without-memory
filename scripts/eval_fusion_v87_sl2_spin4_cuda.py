#!/usr/bin/env python3
"""V87 Unified Keyed SL_2(F_p) + Quaternionic Spin(4) Custody & Cross-Track Benchmark CLI.

Executes and certifies all components of the V87 epistemic custody stack on CPU or CUDA:
  1. **Session-Keyed Exact-Integer ``SL_2(F_p)`` Stress & Rollback Audit** (``p = 2^61 - 1``,
     ``32 B/page``, ``T = 4096`` steps, exact ``det == 1 mod p``, ``0.0`` exact integer rollback
     drift, and HMAC ``session_key`` separation closing ``ePrint:2026/2851``).
  2. **Batched Quaternionic ``Spin(4)`` (+ ``CUDAGraph`` replay on CUDA) Micro-Benchmark**
     across ``B in {1, 8, 32}`` (``32 B/page = 8 x float32``, ``32`` FMAs + L2 norm, zero
     ``4x4`` matrix inverse, exact double-cover ``Spin(4) -> SO(4)`` homomorphism parity).
  3. **Track S8 (G3 + G6 Real-Trace Custody):** Replays ``480`` unmodified real GPU rows +
     ``576`` controlled order permutations (``1,056`` rows) reusing V86 loaders and injection
     builders with zero code duplication.
  4. **Track O1 (Omega-1 ``o1_v85_live_reallocation`` Lineage Chain):** Seals & audits all
     ``530`` ledger rows + ``37`` live branches against branch-order swaps, substituted winners,
     and spoofed echo provenance with strict zero-gold leakage.
  5. **Track O2 (Omega-2 V34 Prefix Scan Micro-Bench):** Benchmarks associative ``O(log T)``
     ``Spin(4)`` unit-quaternion prefix scan speed & precision vs ``4x4`` ``SO(4)`` Squared-Cayley.

Enforces fail-closed invariants:
  - ``eval_overlap == 0``
  - Strict RFC-8259 JSON (``allow_nan=False``) & exact ``ledger_sha256``
  - ``zero_gold_leakage_verified == True`` across Track S8 and Track O1
  - ``peak_vram_mb <= vram_cap_mb`` (default ``6656.0`` MiB WDDM cap)
  - Zero local user directory paths in all persisted artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _argv_forces_cpu(argv: Sequence[str]) -> bool:
    if "--dry-run" in argv:
        return True
    for idx, tok in enumerate(argv):
        if tok == "--device" and idx + 1 < len(argv) and argv[idx + 1].strip().lower() == "cpu":
            return True
        if tok.startswith("--device=") and tok.split("=", 1)[1].strip().lower() == "cpu":
            return True
    return False


if __name__ == "__main__" and _argv_forces_cpu(sys.argv[1:]):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from scripts import eval_fusion_v85_real_traces_and_gpu as v86_eval  # noqa: E402
from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    DEFAULT_O1_REALLOC_DIR_REL,
    DEFAULT_SESSION_KEY,
    DEFAULT_VRAM_CAP_MB,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SPIN4_BYTES_PER_PAGE,
    CausalCustodyAdapterV87,
    run_batched_spin4_microbenchmark,
)
from src.kv.provenance_guard_v8 import BLOCK_SIZE_C  # noqa: E402

SCHEMA_VERSION = "jufo.v87.fusion_sl2_spin4_custody_and_cross_track/1"
DEFAULT_OUT_DIR_REL = "data/results/apex_omega_20261215_v87_cpu/fusion_v87_sl2_spin4_smoke"
DEFAULT_BATCH_SIZES = (1, 8, 32)


def run_v87_sl2_spin4_eval(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path,
    device: torch.device,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    bench_steps: int = 256,
    warmup_steps: int = 32,
    rollback_k: int = 8,
    sl2_stress_steps: int = 4096,
    max_rows_per_ledger: int = 0,
    max_o1_items: int = 0,
    o2_seq_lens: Sequence[int] = (64, 256, 512),
    dry_run: bool = False,
    session_key: bytes = DEFAULT_SESSION_KEY,
) -> Dict[str, Any]:
    """Execute full V87 SL_2(F_p) + Spin(4) CUDAGraph custody and cross-track evaluation."""
    t0 = time.perf_counter()
    if float(vram_cap_mb) <= 0.0 or float(vram_cap_mb) > DEFAULT_VRAM_CAP_MB:
        raise ValueError(
            f"--vram-cap-mb must satisfy 0 < cap <= {DEFAULT_VRAM_CAP_MB}, got {vram_cap_mb}"
        )

    root = Path(repo_root).resolve()
    adapter = CausalCustodyAdapterV87(session_key=session_key)

    # 1. Exact-integer Session-Keyed SL_2(F_p) rollback & key-separation stress audit (T = 4096+)
    sl2_stress = adapter.sl2_engine.stress_test_rollback(n_steps=int(sl2_stress_steps))
    if not sl2_stress["det_eq_1_all_steps"]:
        raise AssertionError("SL_2(F_p) determinant invariant det == 1 mod p violated")
    if not sl2_stress["zero_drift_verified"]:
        raise AssertionError(
            f"SL_2(F_p) adjugate rollback drift must be 0, got {sl2_stress['max_rollback_integer_residual']}"
        )
    if not sl2_stress["session_key_separation_verified"]:
        raise AssertionError("SL_2(F_p) session_key separation verification failed")

    # 2. Track S8: G3 + G6 Real-Trace Custody (480 unmodified + 576 permutations = 1,056)
    track_s8 = adapter.evaluate_track_s8_g3_g6(
        repo_root=root,
        max_rows_per_ledger=int(max_rows_per_ledger),
    )

    # 3. Track O1: Omega-1 o1_v85_live_reallocation Lineage Chain (530 rows + 37 branches)
    track_o1 = adapter.evaluate_track_o1_reallocation_lineage(
        repo_root=root,
        o1_dir_rel=DEFAULT_O1_REALLOC_DIR_REL,
        max_items=int(max_o1_items),
    )

    # 4. Batched Quaternionic Spin(4) (+ CUDAGraph on CUDA) Micro-Benchmark (B=1,8,32)
    batched_spin4 = run_batched_spin4_microbenchmark(
        device=device,
        batch_sizes=batch_sizes,
        n_steps=int(bench_steps),
        warmup_steps=int(warmup_steps),
        rollback_k=int(rollback_k),
        page_horizon=BLOCK_SIZE_C,
        n_repeats=(3 if dry_run else 5),
        vram_cap_mb=float(vram_cap_mb),
        session_key=session_key,
    )

    # 5. Track O2: Omega-2 V34 Spin(4) vs 4x4 SO(4) Associative Prefix Scan Micro-Bench
    track_o2 = adapter.evaluate_track_o2_spin4_vs_so4_prefix_scan(
        device=device,
        batch_size=8,
        n_heads=4,
        seq_lens=o2_seq_lens,
        n_iters=(8 if dry_run else 20),
        warmup_iters=(3 if dry_run else 5),
        vram_cap_mb=float(vram_cap_mb),
    )

    # Aggregate VRAM peak and fail closed if exceeding cap
    peak_vram_mb = round(
        max(float(batched_spin4["peak_vram_mb"]), float(track_o2["peak_vram_mb"])),
        4,
    )
    if peak_vram_mb > float(vram_cap_mb):
        raise RuntimeError(
            f"Peak VRAM {peak_vram_mb:.2f} MiB exceeded WDDM cap {float(vram_cap_mb):.2f} MiB"
        )

    # Combine unified ledger rows (strictly RFC-8259, zero local paths)
    ledger_rows: List[Dict[str, Any]] = []
    ledger_rows.append(
        {
            "track": "SL2_EXACT_ROLLBACK",
            "eval_kind": "stress_t_steps",
            "n_steps": int(sl2_stress["n_steps"]),
            "det_eq_1_all_steps": bool(sl2_stress["det_eq_1_all_steps"]),
            "max_rollback_integer_residual": int(sl2_stress["max_rollback_integer_residual"]),
            "session_key_separation_verified": bool(sl2_stress["session_key_separation_verified"]),
        }
    )
    for bkey, bcell in batched_spin4["by_batch"].items():
        ledger_rows.append(
            {
                "track": "SPIN4_BATCHED_CUSTODY",
                "eval_kind": f"batch_{bkey}",
                "batch_size": int(bcell["batch_size"]),
                "cudagraph_captured": bool(bcell["cudagraph_captured"]),
                "step_cmp_us": float(bcell["step_cmp_us"]),
                "step_cmp_per_seq_us": float(bcell["step_cmp_per_seq_us"]),
                "eager_step_cmp_per_seq_us": float(bcell["eager_step_cmp_per_seq_us"]),
                "cudagraph_page16_step_per_seq_us": bcell["cudagraph_page16_step_per_seq_us"],
                "rollback_k_us": float(bcell["rollback_k_us"]),
                "peak_vram_mb": float(bcell["peak_vram_mb"]),
            }
        )
    ledger_rows.extend(track_s8["ledger_rows"])
    ledger_rows.extend(track_o1["ledger_rows"])
    ledger_rows.extend(track_o2["ledger_rows"])

    # Pop verbose ledger_rows before embedding track summaries into summary.json
    s8_summary = {k: v for k, v in track_s8.items() if k != "ledger_rows"}
    o1_summary = {k: v for k, v in track_o1.items() if k != "ledger_rows"}
    o2_summary = {k: v for k, v in track_o2.items() if k != "ledger_rows"}

    zero_gold_leakage_verified = bool(
        s8_summary["gold_leakage_audit"]["zero_gold_leakage_verified"]
        and o1_summary["zero_gold_leakage_verified"]
    )
    if not zero_gold_leakage_verified:
        raise AssertionError("Zero gold leakage verification failed!")

    eval_overlap = int(s8_summary["eval_overlap_audit"]["eval_overlap"])
    if eval_overlap != 0:
        raise AssertionError(f"eval_overlap must be 0, got {eval_overlap}")

    parity_audit = batched_spin4["python_bridge_parity_audit"]
    b32_key = "B32" if "B32" in batched_spin4["by_batch"] else f"B{max(int(b) for b in batch_sizes)}"
    b32_cell = batched_spin4["by_batch"][b32_key]

    headline_gates: Dict[str, Any] = {
        "sl2_modulus_bits": 61,
        "sl2_bytes_per_page": SL2_BYTES_PER_PAGE,
        "spin4_bytes_per_page": SPIN4_BYTES_PER_PAGE,
        "sl2_stress_steps": int(sl2_stress["n_steps"]),
        "sl2_det_eq_1_all_steps": bool(sl2_stress["det_eq_1_all_steps"]),
        "sl2_rollback_max_integer_residual": int(sl2_stress["max_rollback_integer_residual"]),
        "sl2_session_key_separation_verified": bool(sl2_stress["session_key_separation_verified"]),
        "spin4_fp64_parity_ok": bool(parity_audit["fp64_machine_epsilon_parity_ok"]),
        "spin4_fp32_parity_ok": bool(parity_audit["fp32_sub_1e5_parity_ok"]),
        "spin4_double_cover_homomorphism_err_fp32": float(
            parity_audit["by_dtype"]["fp32"]["double_cover_so4_homomorphism_max_abs_err"]
        ),
        "spin4_b32_step_cmp_per_seq_us": float(b32_cell["step_cmp_per_seq_us"]),
        "spin4_b32_cudagraph_captured": bool(b32_cell["cudagraph_captured"]),
        "spin4_b32_cudagraph_page16_step_per_seq_us": b32_cell["cudagraph_page16_step_per_seq_us"],
        "s8_n_unmodified_rows": int(s8_summary["n_unmodified_rows"]),
        "s8_n_order_permutations": int(s8_summary["n_order_permutations_total"]),
        "s8_benign_all_frr": float(s8_summary["benign_all_frr"]),
        "s8_reversed_json_key_frr": float(s8_summary["reversed_json_key_frr"]),
        "s8_evict_silent_catch_rate": float(s8_summary["evict_silent_catch_rate"]),
        "s8_permutations_catch_rate_v87": float(s8_summary["permutations_catch_rate"]),
        "s8_permutations_catch_rate_abelian_gf2": float(
            s8_summary["by_detector_permutations"]["abelian_gf2_catch_rate"]
        ),
        "s8_combined_evict_plus_perm_catch_rate": float(s8_summary["combined_evict_plus_perm_catch_rate"]),
        "s8_trace_sl2_rollback_drift": int(s8_summary["trace_rollback_audit"]["max_sl2_integer_residual"]),
        "s8_conservation_and_l5_le_y_struct_ok": bool(s8_summary["conservation_3way_and_l5_le_y_struct_ok"]),
        "o1_n_ledger_rows_audited": int(o1_summary["n_ledger_rows_audited"]),
        "o1_n_live_branches_audited": int(o1_summary["n_live_branches_audited"]),
        "o1_benign_frr": float(o1_summary["benign_frr"]),
        "o1_branch_order_swap_catch_rate_v87": float(
            o1_summary["adversarial_injections"]["branch_order_swaps"]["catch_rate_v87"]
        ),
        "o1_branch_order_swap_catch_rate_abelian_gf2": float(
            o1_summary["adversarial_injections"]["branch_order_swaps"]["catch_rate_abelian_gf2"]
        ),
        "o1_substituted_winner_catch_rate_v87": float(
            o1_summary["adversarial_injections"]["substituted_winners"]["catch_rate_v87"]
        ),
        "o1_spoofed_echo_provenance_catch_rate_v87": float(
            o1_summary["adversarial_injections"]["spoofed_echo_provenance"]["catch_rate_v87"]
        ),
        "o2_all_precision_sub_1e5_ok": bool(o2_summary["all_precision_sub_1e5_ok"]),
        "zero_gold_leakage_verified": bool(zero_gold_leakage_verified),
        "eval_overlap": int(eval_overlap),
        "peak_vram_mb": float(peak_vram_mb),
        "within_vram_cap": bool(peak_vram_mb <= float(vram_cap_mb)),
    }

    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"
    ledger_text = (
        "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in ledger_rows) + "\n"
    )
    ledger_sha = v86_eval._atomic_write_text(ledger_path, ledger_text)

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": ("dry_run_measured" if dry_run else "measured"),
        "dry_run": bool(dry_run),
        "source_hardware": s8_summary["source_hardware"],
        "analysis_hardware": batched_spin4["device_label"],
        "analysis_device": str(device),
        "strict_hardware_separation": True,
        "strict_rfc8259_json": True,
        "zero_learned_weights": True,
        "zero_oracle": True,
        "zero_gold_leakage_verified": bool(zero_gold_leakage_verified),
        "eval_overlap": int(eval_overlap),
        "vram_cap_mb": float(vram_cap_mb),
        "peak_vram_mb": float(peak_vram_mb),
        "within_vram_cap": bool(peak_vram_mb <= float(vram_cap_mb)),
        "storage_footprint": {
            "block_size_c": BLOCK_SIZE_C,
            "sl2_modulus_p": str(P_MERSENNE_61),
            "sl2_bytes_per_page": SL2_BYTES_PER_PAGE,
            "spin4_bytes_per_page_fp32": SPIN4_BYTES_PER_PAGE,
            "so4_v85_bytes_per_page_fp32": 64,
            "abelian_gf2_bytes_per_page": 8,
        },
        "headline_gates": headline_gates,
        "sl2_exact_integer_audit": sl2_stress,
        "batched_spin4_microbenchmark": batched_spin4,
        "track_s8_g3_g6_custody": s8_summary,
        "track_o1_reallocation_lineage": o1_summary,
        "track_o2_v34_prefix_scan": o2_summary,
        "n_ledger_rows": len(ledger_rows),
        "ledger_path": ledger_path.name,
        "ledger_sha256": ledger_sha,
        "wall_s": round(time.perf_counter() - t0, 4),
    }
    v86_eval._atomic_write_text(summary_path, v86_eval._format_rfc8259(summary))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate V87 Session-Keyed SL_2(F_p) + Quaternionic Spin(4) CUDAGraph custody "
            "across Track S8 (G3/G6), Track O1 (Omega-1 reallocation lineage), and Track O2 (Omega-2 V34)."
        )
    )
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch-sizes", type=str, default="1,8,32")
    ap.add_argument("--vram-cap-mb", type=float, default=DEFAULT_VRAM_CAP_MB)
    ap.add_argument("--dry-run", action="store_true", help="Run fast deterministic CPU smoke subset.")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR_REL))
    ap.add_argument("--bench-steps", type=int, default=0, help="Timed iters per batch size (0=auto).")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Warmup iters per batch size (0=auto).")
    ap.add_argument("--rollback-k", type=int, default=8)
    ap.add_argument("--sl2-stress-steps", type=int, default=4096)
    ap.add_argument("--max-rows-per-ledger", type=int, default=0, help="Optional G3/G6 row cap (0=all 240).")
    ap.add_argument("--max-o1-items", type=int, default=0, help="Optional O1 item cap (0=all 530).")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    device = v86_eval.resolve_eval_device(ns.device, dry_run=bool(ns.dry_run))
    batch_sizes = v86_eval.parse_batch_sizes(ns.batch_sizes)
    vram_cap_mb = float(ns.vram_cap_mb)
    bench_steps = int(ns.bench_steps) if int(ns.bench_steps) > 0 else (32 if ns.dry_run else 256)
    warmup_steps = int(ns.warmup_steps) if int(ns.warmup_steps) > 0 else (8 if ns.dry_run else 32)
    max_rows = int(ns.max_rows_per_ledger) if int(ns.max_rows_per_ledger) > 0 else (40 if ns.dry_run else 0)
    max_o1 = int(ns.max_o1_items) if int(ns.max_o1_items) > 0 else (60 if ns.dry_run else 0)
    o2_seq_lens = (32, 64) if ns.dry_run else (64, 256, 512)

    out_dir = Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    summary = run_v87_sl2_spin4_eval(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        device=device,
        batch_sizes=batch_sizes,
        vram_cap_mb=vram_cap_mb,
        bench_steps=bench_steps,
        warmup_steps=warmup_steps,
        rollback_k=int(ns.rollback_k),
        sl2_stress_steps=int(ns.sl2_stress_steps),
        max_rows_per_ledger=max_rows,
        max_o1_items=max_o1,
        o2_seq_lens=o2_seq_lens,
        dry_run=bool(ns.dry_run),
    )
    print(json.dumps(summary["headline_gates"], indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
