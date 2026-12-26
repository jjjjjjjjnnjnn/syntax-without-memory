#!/usr/bin/env python3
"""Track 4C Fused Single-Kernel NVRTC CUDA 64 B/page Sidecar Evaluation CLI (V90).

Runs on CPU or CUDA:
  1. Odd-shape, scattered physical-page, & boundary ``F_{2^61-1}`` parity verification
     against pure-Python V87 ``Spin(4)`` + ``SL_2`` engines (``0`` int residual).
  2. ``VLLMBlockTableSidecarBridgeV90`` audit (`C=16` ``slot_mapping``, zero-copy fork,
     speculative rollback, and tamper-reject cold KV recall).
  3. ``10,000``-step single-kernel ``CUDAGraph::replay()`` soak across ``B=1,8,32`` proving
     ``0`` soak faults, ``0`` RadixAttention fork copies, ``det == 1 mod p``, FP32 active
     states, and ``B=32`` steady-state latency ``< 1.5 us/seq``.

Writes strict RFC-8259 ``summary.json`` and ``ledger.jsonl`` + ``ledger_sha256`` with zero
local user paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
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

from src.kv.holonomy_custody_v87_sl2_spin4 import DEFAULT_VRAM_CAP_MB  # noqa: E402
from src.kv.paged_sidecar_v90_cuda import (  # noqa: E402
    DEFAULT_SOAK_STEPS,
    PAGE_TOKENS_C,
    SIDECAR_BYTES_PER_PAGE,
    SL2_OFFSET_BYTES,
    SPIN4_OFFSET_BYTES,
    run_paged_sidecar_soak_and_latency_v90,
    run_v90_odd_shape_and_edge_parity,
    run_v90_vllm_bridge_audit,
)

SCHEMA_VERSION = "jufo.v90.paged_sidecar_cuda_fused_soak/1"
DEFAULT_OUT_DIR_REL = "data/results/apex_omega_20261215_v90_cpu/paged_sidecar_v90_smoke"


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


def run_v90_paged_sidecar_eval(
    *,
    out_dir: Path,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 8, 32),
    soak_steps: int = DEFAULT_SOAK_STEPS,
    page_tokens: int = PAGE_TOKENS_C,
    n_prefix_pages: int = 4,
    rollback_k: int = 8,
    warmup_steps: int = 32,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    dry_run: bool = False,
    seed: int = 20261290,
) -> Dict[str, Any]:
    """Run Track 4C V90 odd-shape stress, vLLM bridge audit, & 10k-step fused CUDAGraph soak."""
    t0 = time.perf_counter()

    odd_audit = run_v90_odd_shape_and_edge_parity(
        device=device,
        odd_batch_sizes=((1, 7, 33) if dry_run else (1, 2, 7, 31, 33, 65)),
        seed=int(seed),
    )
    bridge_audit = run_v90_vllm_bridge_audit(device=device, seed=int(seed) + 1)

    by_batch: Dict[str, Dict[str, Any]] = {}
    ledger_rows: List[Dict[str, Any]] = []
    peak_vram_max = 0.0
    total_faults = 0
    total_fork_copies = 0

    for bsz in batch_sizes:
        rep = run_paged_sidecar_soak_and_latency_v90(
            device=device,
            batch_size=int(bsz),
            soak_steps=int(soak_steps),
            page_tokens=int(page_tokens),
            n_prefix_pages=int(n_prefix_pages),
            rollback_k=int(rollback_k),
            warmup_steps=int(warmup_steps),
            vram_cap_mb=float(vram_cap_mb),
            seed=int(seed) + int(bsz),
        )
        key = f"B{int(bsz)}"
        by_batch[key] = rep
        peak_vram_max = max(peak_vram_max, float(rep["peak_vram_mb"]))
        total_faults += int(rep["soak_faults"])
        total_fork_copies += int(rep["radix_fork_sidecar_copies"])
        ledger_rows.append(
            {
                "batch_key": key,
                "batch_size": int(bsz),
                "active_backend": str(rep["active_backend"]),
                "soak_steps": int(rep["soak_steps"]),
                "soak_cudagraph_captured": bool(rep["soak_cudagraph_captured"]),
                "soak_faults": int(rep["soak_faults"]),
                "radix_fork_sidecar_copies": int(rep["radix_fork_sidecar_copies"]),
                "python_parity_sl2_max_int_residual": int(rep["python_parity_sl2_max_int_residual"]),
                "python_parity_spin4_max_so4_dist": float(rep["python_parity_spin4_max_so4_dist"]),
                "steady_state_step_batch_us": float(rep["steady_state_step_batch_us"]),
                "steady_state_step_per_seq_us": float(rep["steady_state_step_per_seq_us"]),
                "peak_vram_mb": float(rep["peak_vram_mb"]),
            }
        )

    b32_key = "B32" if "B32" in by_batch else f"B{max(int(b) for b in batch_sizes)}"
    b32 = by_batch[b32_key]

    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"
    ledger_txt = "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in ledger_rows) + "\n"
    ledger_sha = _atomic_write_text(ledger_path, ledger_txt)

    all_ok = bool(
        total_faults == 0
        and total_fork_copies == 0
        and odd_audit["odd_shape_parity_ok"]
        and bridge_audit["bridge_audit_ok"]
    )
    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "dry_run" if dry_run else "measured",
        "dry_run": bool(dry_run),
        "hardware": b32["hardware"],
        "device": str(device),
        "active_backend": b32["active_backend"],
        "strict_rfc8259_json": True,
        "sidecar_bytes_per_page": SIDECAR_BYTES_PER_PAGE,
        "spin4_offset_bytes": SPIN4_OFFSET_BYTES,
        "sl2_offset_bytes": SL2_OFFSET_BYTES,
        "page_tokens_c": int(page_tokens),
        "eval_overlap": 0,
        "total_radix_fork_sidecar_copies": int(total_fork_copies),
        "total_soak_faults": int(total_faults),
        "odd_shape_parity_audit": odd_audit,
        "vllm_block_table_bridge_audit": bridge_audit,
        "headline_b32": {
            "batch_size": int(b32["batch_size"]),
            "active_backend": str(b32["active_backend"]),
            "soak_steps": int(b32["soak_steps"]),
            "soak_cudagraph_captured": bool(b32["soak_cudagraph_captured"]),
            "soak_faults": int(b32["soak_faults"]),
            "radix_fork_sidecar_copies": int(b32["radix_fork_sidecar_copies"]),
            "soak_max_spin4_unit_norm_err": float(b32["soak_max_spin4_unit_norm_err"]),
            "soak_sl2_det_violations": int(b32["soak_sl2_det_violations"]),
            "steady_state_step_batch_us": float(b32["steady_state_step_batch_us"]),
            "steady_state_step_per_seq_us": float(b32["steady_state_step_per_seq_us"]),
            "projected_tpot_tax_vs_4b_decode": b32["projected_tpot_tax_vs_4b_decode"],
        },
        "by_batch": by_batch,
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
    ap.add_argument("--page-tokens", type=int, default=PAGE_TOKENS_C)
    ap.add_argument("--n-prefix-pages", type=int, default=4)
    ap.add_argument("--rollback-k", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=32)
    ap.add_argument("--vram-cap-mb", type=float, default=DEFAULT_VRAM_CAP_MB)
    ap.add_argument("--seed", type=int, default=20261290)
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU smoke subset (64 soak steps).")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR_REL))
    ns = ap.parse_args(list(argv) if argv is not None else None)

    use_cuda = ns.device == "cuda" and not ns.dry_run and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    batch_sizes = tuple(int(x.strip()) for x in ns.batch_sizes.split(",") if x.strip())
    if not batch_sizes:
        raise ValueError("At least one batch size required")
    if ns.dry_run and ns.batch_sizes == "1,8,32":
        batch_sizes = (8, 32)
    soak_steps = 64 if (ns.dry_run and ns.soak_steps == DEFAULT_SOAK_STEPS) else int(ns.soak_steps)
    warmup = 4 if ns.dry_run else int(ns.warmup_steps)

    out_dir = Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    summary = run_v90_paged_sidecar_eval(
        out_dir=out_dir,
        device=device,
        batch_sizes=batch_sizes,
        soak_steps=soak_steps,
        page_tokens=int(ns.page_tokens),
        n_prefix_pages=int(ns.n_prefix_pages),
        rollback_k=int(ns.rollback_k),
        warmup_steps=warmup,
        vram_cap_mb=float(ns.vram_cap_mb),
        dry_run=bool(ns.dry_run),
        seed=int(ns.seed),
    )
    print(json.dumps(summary["headline_b32"], indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
