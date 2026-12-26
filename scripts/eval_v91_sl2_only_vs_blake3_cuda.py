#!/usr/bin/env python3
"""V91 Evaluation CLI: SL_2-Only (32 B/page) vs Keyed BLAKE3-256 (32 B/page) on CUDA/CPU.

Benchmarks on the same GPU (Colab NVIDIA L4 / Blackwell) or pure CPU (--dry-run):
  1. Pure-Python BLAKE3 reference self-check + odd-shape / scattered-page / edge-F61 parity.
  2. SL_2-only 32 B/page single-kernel CUDAGraph soak (10,000 steps across B in {1,8,32},
     0 faults, det == 1 mod P61, 0 int residual vs Python, 0 Radix-Fork copies).
  3. Keyed BLAKE3-256 32 B/page single-kernel CUDAGraph step (B in {1,8,32}, bit-for-bit
     parity vs pure-Python BLAKE3).
  4. Head-to-head FIFO front-pop (N in {256,1024,4096}, m in {1,8,64}): SL_2 O(m) algebraic
     left-inverse vs BLAKE3-256 O(N-m) sequential rebuild, reporting median + IQR + speedup.

Writes strict RFC-8259 summary.json and ledger.jsonl + ledger_sha256 atomically with zero
local user paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _argv_forces_cpu(argv: Sequence[str]) -> bool:
    if "--dry-run" in argv or "--selftest" in argv:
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

from src.kv.holonomy_custody_v87_sl2_spin4 import DEFAULT_VRAM_CAP_MB  # noqa: E402
from src.kv.paged_sidecar_v91_sl2_only_cuda import (  # noqa: E402
    BLAKE3_BYTES_PER_PAGE,
    DEFAULT_SOAK_STEPS,
    PAGE_TOKENS_C,
    SCHEMA_VERSION,
    SL2_ONLY_BYTES_PER_PAGE,
    run_v91_blake3_step_benchmark,
    run_v91_fifo_head_to_head,
    run_v91_odd_shape_and_parity_audit,
    run_v91_selftest,
    run_v91_sl2_soak_benchmark,
)

DEFAULT_OUT_DIR_REL = "data/results/apex_omega_20261221_v91_cpu/sl2_only_vs_blake3_smoke"


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _parse_int_csv(raw: str, name: str) -> Tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not vals:
        raise ValueError(f"At least one value required for {name}")
    if any(v <= 0 for v in vals):
        raise ValueError(f"All values for {name} must be > 0, got {vals}")
    return vals


def run_v91_eval(
    *,
    out_dir: Path,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 8, 32),
    soak_steps: int = DEFAULT_SOAK_STEPS,
    window_sizes: Sequence[int] = (256, 1024, 4096),
    fifo_m: Sequence[int] = (1, 8, 64),
    warmup_steps: int = 32,
    lat_iters: int = 1000,
    lat_repeats: int = 15,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    dry_run: bool = False,
    seed: int = 20261291,
) -> Dict[str, Any]:
    """Run full V91 SL_2-only vs keyed BLAKE3-256 suite and emit atomic summary + ledger."""
    t0 = time.perf_counter()

    odd_audit = run_v91_odd_shape_and_parity_audit(
        device=device,
        odd_batch_sizes=((1, 7, 17) if dry_run else (1, 2, 7, 31, 33, 65)),
        seed=int(seed),
    )

    sl2_by_batch: Dict[str, Dict[str, Any]] = {}
    b3_by_batch: Dict[str, Dict[str, Any]] = {}
    ledger_rows: List[Dict[str, Any]] = []
    peak_vram_max = 0.0
    total_soak_faults = 0
    total_fork_copies = 0

    for bsz in batch_sizes:
        b = int(bsz)
        key = f"B{b}"
        sl2_rep = run_v91_sl2_soak_benchmark(
            device=device,
            batch_size=b,
            soak_steps=int(soak_steps),
            warmup_steps=int(warmup_steps),
            lat_iters=int(lat_iters),
            lat_repeats=int(lat_repeats),
            vram_cap_mb=float(vram_cap_mb),
            seed=int(seed) + b,
        )
        b3_rep = run_v91_blake3_step_benchmark(
            device=device,
            batch_size=b,
            parity_steps=(4 if dry_run else 16),
            warmup_steps=int(warmup_steps),
            lat_iters=int(lat_iters),
            lat_repeats=int(lat_repeats),
            seed=int(seed) + b,
        )
        sl2_by_batch[key] = sl2_rep
        b3_by_batch[key] = b3_rep
        peak_vram_max = max(peak_vram_max, float(sl2_rep["peak_vram_mb"]))
        total_soak_faults += int(sl2_rep["soak_faults"])
        total_fork_copies += int(sl2_rep["radix_fork_sidecar_copies"])

        ledger_rows.append(
            {
                "kind": "step",
                "batch_size": b,
                "active_backend": str(sl2_rep["active_backend"]),
                "sl2_soak_steps": int(sl2_rep["soak_steps"]),
                "sl2_soak_faults": int(sl2_rep["soak_faults"]),
                "sl2_det_violations": int(sl2_rep["soak_sl2_det_violations"]),
                "sl2_radix_fork_copies": int(sl2_rep["radix_fork_sidecar_copies"]),
                "sl2_step_batch_median_us": float(sl2_rep["steady_state_step_batch_us"]["median_us"]),
                "sl2_step_batch_iqr_us": float(sl2_rep["steady_state_step_batch_us"]["iqr_us"]),
                "sl2_step_per_seq_median_us": float(sl2_rep["steady_state_step_per_seq_median_us"]),
                "blake3_parity_mismatches": int(b3_rep["parity_byte_mismatches"]),
                "blake3_step_batch_median_us": float(b3_rep["steady_state_step_batch_us"]["median_us"]),
                "blake3_step_batch_iqr_us": float(b3_rep["steady_state_step_batch_us"]["iqr_us"]),
                "blake3_step_per_seq_median_us": float(b3_rep["steady_state_step_per_seq_median_us"]),
                "peak_vram_mb": float(sl2_rep["peak_vram_mb"]),
            }
        )

    fifo_rows = run_v91_fifo_head_to_head(
        device=device,
        batch_sizes=batch_sizes,
        window_sizes=window_sizes,
        fifo_m=fifo_m,
        warmup_steps=max(4, int(warmup_steps) // 2),
        lat_repeats=(3 if dry_run else int(lat_repeats)),
        dry_run=dry_run,
        seed=int(seed),
    )
    for row in fifo_rows:
        ledger_rows.append(
            {
                "kind": "fifo_front_pop",
                "batch_size": int(row["batch_size"]),
                "window_n": int(row["window_n"]),
                "fifo_m": int(row["fifo_m"]),
                "remaining_pages": int(row["remaining_pages"]),
                "sl2_parity_max_int_residual": int(row["sl2_parity_max_int_residual"]),
                "blake3_parity_byte_mismatches": int(row["blake3_parity_byte_mismatches"]),
                "sl2_median_us": float(row["sl2_fifo_pop_us"]["median_us"]),
                "sl2_iqr_us": float(row["sl2_fifo_pop_us"]["iqr_us"]),
                "blake3_median_us": float(row["blake3_fifo_rebuild_us"]["median_us"]),
                "blake3_iqr_us": float(row["blake3_fifo_rebuild_us"]["iqr_us"]),
                "speedup_blake3_over_sl2_median": float(row["speedup_blake3_over_sl2_median"]),
            }
        )

    hl_key = "B32" if "B32" in sl2_by_batch else f"B{max(int(b) for b in batch_sizes)}"
    sl2_hl = sl2_by_batch[hl_key]
    b3_hl = b3_by_batch[hl_key]

    # Pick largest (N, m) headline cell for the largest batch size
    hl_bsz = int(sl2_hl["batch_size"])
    hl_fifo_candidates = [r for r in fifo_rows if int(r["batch_size"]) == hl_bsz]
    hl_fifo_best = (
        max(hl_fifo_candidates, key=lambda r: (int(r["window_n"]), -int(r["fifo_m"])))
        if hl_fifo_candidates
        else None
    )

    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"
    ledger_txt = (
        "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in ledger_rows) + "\n"
    )
    ledger_sha = _atomic_write_text(ledger_path, ledger_txt)

    all_ok = bool(
        total_soak_faults == 0
        and total_fork_copies == 0
        and odd_audit["odd_shape_parity_ok"]
        and all(int(r["sl2_parity_max_int_residual"]) == 0 for r in fifo_rows)
        and all(int(r["blake3_parity_byte_mismatches"]) == 0 for r in fifo_rows)
        and all(bool(v["all_invariants_ok"]) for v in sl2_by_batch.values())
        and all(bool(v["all_invariants_ok"]) for v in b3_by_batch.values())
    )

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "dry_run" if dry_run else "measured",
        "dry_run": bool(dry_run),
        "hardware": sl2_hl["hardware"],
        "device": str(device),
        "active_backend": sl2_hl["active_backend"],
        "strict_rfc8259_json": True,
        "sl2_bytes_per_page": SL2_ONLY_BYTES_PER_PAGE,
        "blake3_bytes_per_page": BLAKE3_BYTES_PER_PAGE,
        "spin4_included": False,
        "page_tokens_c": PAGE_TOKENS_C,
        "total_soak_faults": int(total_soak_faults),
        "total_radix_fork_sidecar_copies": int(total_fork_copies),
        "odd_shape_parity_audit": odd_audit,
        "headline": {
            "batch_size": hl_bsz,
            "sl2_step_batch_median_us": float(sl2_hl["steady_state_step_batch_us"]["median_us"]),
            "sl2_step_batch_iqr_us": float(sl2_hl["steady_state_step_batch_us"]["iqr_us"]),
            "sl2_step_per_seq_median_us": float(sl2_hl["steady_state_step_per_seq_median_us"]),
            "blake3_step_batch_median_us": float(b3_hl["steady_state_step_batch_us"]["median_us"]),
            "blake3_step_batch_iqr_us": float(b3_hl["steady_state_step_batch_us"]["iqr_us"]),
            "blake3_step_per_seq_median_us": float(b3_hl["steady_state_step_per_seq_median_us"]),
            "sl2_soak_steps": int(sl2_hl["soak_steps"]),
            "sl2_soak_faults": int(sl2_hl["soak_faults"]),
            "sl2_soak_cudagraph_captured": bool(sl2_hl["soak_cudagraph_captured"]),
            "fifo_headline_cell": hl_fifo_best,
        },
        "sl2_by_batch": sl2_by_batch,
        "blake3_by_batch": b3_by_batch,
        "fifo_head_to_head": fifo_rows,
        "vram_cap_mb": float(vram_cap_mb),
        "peak_vram_mb": round(peak_vram_max, 4),
        "within_vram_cap": bool(peak_vram_max <= float(vram_cap_mb)),
        "all_invariants_ok": all_ok,
        "n_ledger_rows": len(ledger_rows),
        "ledger_path": ledger_path.name,
        "ledger_sha256": ledger_sha,
        "wall_s": round(time.perf_counter() - t0, 4),
    }
    _atomic_write_text(
        summary_path,
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch-sizes", type=str, default="1,8,32")
    ap.add_argument("--soak-steps", type=int, default=DEFAULT_SOAK_STEPS)
    ap.add_argument("--window-sizes", type=str, default="256,1024,4096")
    ap.add_argument("--fifo-m", type=str, default="1,8,64")
    ap.add_argument("--warmup-steps", type=int, default=32)
    ap.add_argument("--lat-iters", type=int, default=1000)
    ap.add_argument("--lat-repeats", type=int, default=15)
    ap.add_argument("--vram-cap-mb", type=float, default=DEFAULT_VRAM_CAP_MB)
    ap.add_argument("--seed", type=int, default=20261291)
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU smoke subset.")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU correctness selftest.")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR_REL))
    ns = ap.parse_args(list(argv) if argv is not None else None)

    if ns.selftest:
        rep = run_v91_selftest()
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    use_cuda = ns.device == "cuda" and not ns.dry_run and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    batch_sizes = _parse_int_csv(ns.batch_sizes, "--batch-sizes")
    window_sizes = _parse_int_csv(ns.window_sizes, "--window-sizes")
    fifo_m = _parse_int_csv(ns.fifo_m, "--fifo-m")
    soak_steps = int(ns.soak_steps)
    warmup = int(ns.warmup_steps)
    lat_iters = int(ns.lat_iters)
    lat_repeats = int(ns.lat_repeats)

    if ns.dry_run:
        if ns.batch_sizes == "1,8,32":
            batch_sizes = (1, 8)
        if ns.window_sizes == "256,1024,4096":
            window_sizes = (32, 64)
        if ns.fifo_m == "1,8,64":
            fifo_m = (1, 8)
        if ns.soak_steps == DEFAULT_SOAK_STEPS:
            soak_steps = 64
        if ns.warmup_steps == 32:
            warmup = 4
        if ns.lat_iters == 1000:
            lat_iters = 4
        if ns.lat_repeats == 15:
            lat_repeats = 3

    out_dir = Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    summary = run_v91_eval(
        out_dir=out_dir,
        device=device,
        batch_sizes=batch_sizes,
        soak_steps=soak_steps,
        window_sizes=window_sizes,
        fifo_m=fifo_m,
        warmup_steps=warmup,
        lat_iters=lat_iters,
        lat_repeats=lat_repeats,
        vram_cap_mb=float(ns.vram_cap_mb),
        dry_run=bool(ns.dry_run),
        seed=int(ns.seed),
    )
    print(json.dumps(summary["headline"], indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
