#!/usr/bin/env python3
"""V92 Security & Allocator Custody Evaluation: arXiv:2612.15100 + Partial KV Rollback.

Evaluates on CPU (``--dry-run`` -> ``data/results/apex_omega_20261215_v92_cpu/keyed_custody_rollback``)
or CUDA GPU (``--device cuda`` -> ``data/results/apex_omega_20261215_v92_gpu/keyed_custody_rollback``):

  1. ``arXiv:2612.15100`` (Yingchareonthawornchai & Zuzic): adaptive Pinning / Chase-Replay
     adversarial workload across ``N in (512, 2048, 8192)`` comparing ``unkeyed_deterministic``
     vs ``keyed_feistel_siphash`` (``_derive_seq_session_key`` + SipHash-2-4 + 4-round Feistel).
  2. Partial mid-stream KV cache + ``OmegaServingFabricV91`` (``C=16``) rollbacks across
     ``k in (1, 5, 16, 17, 31)`` verifying exact ``SL_2`` residual ``0``, ``Spin(4)`` tolerance
     ``<= 1e-6``, bit-exact KV payload SHA-256 restoration, before/after physical allocator
     conservation (``free_pages``, ``refcounts``, ``block_table``, ``slot_mapping``), and
     copy-on-write RadixAttention prefix fork isolation.
  3. On non-dry-run GPU, loads offline ``models/MiniCPM5-2B`` / ``models/Hermes-3-Llama-3.2-3B``
     in ``bfloat16`` (``local_files_only=True``, ``output_hidden_states=False``, sliced logits
     ``[:, -1:, :]``) inside ``<= 5,800 MiB`` target / ``<= 6,656 MiB`` WDDM cap; on CPU /
     ``--dry-run``, runs deterministic mock transformer ``DynamicCache`` tensors.

Emits strict UTF-8 LF RFC-8259 ``summary.json``, ``ledger.jsonl``, and ``ledger_sha256`` with
zero local user-home paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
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

from src.kv.keyed_engram_custody_v92 import (  # noqa: E402
    DEFAULT_LOCAL_MODEL_PRIORITY_V92,
    DEFAULT_ROLLBACK_KS,
    TARGET_VRAM_MIB_V92,
    WDDM_VRAM_CAP_MIB,
    RealModelPartialRollbackAllocatorHarnessV92,
    run_pinning_chase_replay_benchmark_v92,
    scrub_local_paths,
)

SCHEMA_VERSION = "jufo.v92.keyed_custody_partial_rollback/1"
DEFAULT_CPU_OUT_DIR_REL = "data/results/apex_omega_20261215_v92_cpu/keyed_custody_rollback"
DEFAULT_GPU_OUT_DIR_REL = "data/results/apex_omega_20261215_v92_gpu/keyed_custody_rollback"
VRAM_CAP_MB: float = 6656.0
_LOCAL_PATH_GUARD_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]" + r"Users[/\\][^\\/\s'\"]+|/home/[^/\s'\"]+|/Users/[^/\s'\"]+)",
    re.IGNORECASE,
)


def _reject_nan_constant(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 JSON constant forbidden: {tok!r}")


def _strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    txt = json.dumps(obj, indent=indent, ensure_ascii=False, allow_nan=False)
    json.loads(txt, parse_constant=_reject_nan_constant)
    return txt


def _assert_no_local_paths(text: str) -> None:
    if _LOCAL_PATH_GUARD_RE.search(text):
        raise ValueError("Refusing to write artifact containing local user-home directory path")
    home_str = str(Path.home())
    if home_str and (home_str in text or home_str.replace("\\", "/") in text):
        raise ValueError("Refusing to write artifact containing Path.home()")


def _atomic_write_utf8_lf(path: Path, text: str) -> str:
    clean_text = scrub_local_paths(text).replace("\r\n", "\n")
    _assert_no_local_paths(clean_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(clean_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_v92_eval(
    *,
    out_dir: Path,
    device: torch.device,
    dry_run: bool = False,
    n_sizes: Sequence[int] = (512, 2048, 8192),
    model_path: Optional[str] = None,
    vram_cap_mb: float = VRAM_CAP_MB,
    seed: int = 20261292,
) -> Dict[str, Any]:
    """Run full V92 keyed dictionary + partial KV rollback & live allocator custody audit."""
    t_start = time.perf_counter()
    eff_cap = min(float(vram_cap_mb), WDDM_VRAM_CAP_MIB)
    use_mock = bool(dry_run) or (device.type != "cuda")

    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # (a) arXiv:2612.15100 deterministic vs keyed dynamic KV/Engram table separation
    arxiv_bench = run_pinning_chase_replay_benchmark_v92(
        n_sizes=tuple(int(n) for n in n_sizes),
        seed=int(seed),
    )

    ledger_rows: List[Dict[str, Any]] = []
    for row in arxiv_bench["results_by_n"]:
        ledger_rows.append(
            {
                "row_type": "arxiv_2612_15100_table_separation",
                "N": row["N"],
                "table_size_m": row["table_size_m"],
                "unkeyed_eviction_cascades": row["unkeyed_deterministic"]["eviction_cascades"],
                "unkeyed_lookup_max_probes": row["unkeyed_deterministic"]["lookup_probes"]["max"],
                "unkeyed_insert_max_probes": row["unkeyed_deterministic"]["insert_probes"]["max"],
                "keyed_eviction_cascades": row["keyed_feistel_siphash"]["eviction_cascades"],
                "keyed_lookup_max_probes": row["keyed_feistel_siphash"]["lookup_probes"]["max"],
                "keyed_insert_max_probes": row["keyed_feistel_siphash"]["insert_probes"]["max"],
                "worst_case_lookup_probe_ratio": row["worst_case_lookup_probe_ratio"],
                "worst_case_insert_probe_ratio": row["worst_case_insert_probe_ratio"],
                "mean_lookup_probe_ratio": row["mean_lookup_probe_ratio"],
            }
        )

    # (b) & (c) Partial mid-stream rollbacks k in (1, 5, 16, 17, 31) + allocator snapshots + CoW fork
    model_priority = (
        (str(model_path),) if model_path is not None else DEFAULT_LOCAL_MODEL_PRIORITY_V92
    )
    harness: Optional[RealModelPartialRollbackAllocatorHarnessV92] = None
    try:
        harness = RealModelPartialRollbackAllocatorHarnessV92(
            device=device,
            use_mock_model=use_mock,
            model_priority=model_priority,
            max_num_pages=128,
            max_seqs=16,
            max_blocks_per_seq=16,
            vram_cap_mb=eff_cap,
            target_vram_mb=TARGET_VRAM_MIB_V92,
            repo_root=REPO_ROOT,
        )
        rollback_suite = harness.run_full_suite(
            k_values=DEFAULT_ROLLBACK_KS,
            seed=int(seed),
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(scrub_local_paths(f"{type(exc).__name__}: {exc}")) from None
    finally:
        if harness is not None:
            harness.close()
            harness = None

    for case in rollback_suite["partial_rollback_matrix"]["cases"]:
        ledger_rows.append(
            {
                "row_type": "partial_rollback_case",
                "k": case["k"],
                "boundary_kind": case["boundary_kind"],
                "pre_step_count": case["pre_step_count"],
                "target_step_count": case["target_step_count"],
                "sl2_residual": case["sl2_residual"],
                "l3_sl2_residual": case["l3_sl2_residual"],
                "spin4_distance": case["spin4_distance"],
                "expected_pages_freed": case["expected_pages_freed"],
                "actual_pages_freed": case["actual_pages_freed"],
                "kv_bit_exact_restored": case["kv_bit_exact_restored"],
                "lockstep_hash_matched": case["lockstep_hash_matched"],
                "allocator_conserved": case["allocator_conserved"],
                "next_token_matched_after_rollback": case["next_token_matched_after_rollback"],
                "before_free_pages_count": case["before_snapshot"]["free_pages_count"],
                "after_free_pages_count": case["after_snapshot"]["free_pages_count"],
                "before_resident_pages": case["before_snapshot"]["resident_pages"],
                "after_resident_pages": case["after_snapshot"]["resident_pages"],
                "passed": case["passed"],
            }
        )

    cow = rollback_suite["cow_prefix_fork_isolation"]
    ledger_rows.append(
        {
            "row_type": "cow_prefix_fork_isolation",
            "fork_sidecar_copies": cow["fork_sidecar_copies"],
            "cow_copies_triggered": cow["cow_copies_triggered"],
            "root_slab_untouched": cow["root_slab_untouched"],
            "root_kv_untouched": cow["root_kv_untouched"],
            "child_b_prefix_untouched": cow["child_b_prefix_untouched"],
            "child_a_kv_restored_31_bit_exact": cow["child_a_kv_restored_31_bit_exact"],
            "child_a_sl2_residual": cow["child_a_sl2_residual"],
            "child_a_spin4_distance": cow["child_a_spin4_distance"],
            "pool_fully_reclaimed": cow["pool_fully_reclaimed"],
            "cow_isolation_ok": cow["cow_isolation_ok"],
        }
    )

    if device.type == "cuda" and torch.cuda.is_available():
        alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        reserved_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
        peak_vram_mb = round(max(alloc_mb, reserved_mb), 2)
        hardware_name = str(torch.cuda.get_device_name(device.index if device.index is not None else 0)).strip()
    else:
        alloc_mb = 0.0
        reserved_mb = 0.0
        peak_vram_mb = 0.0
        hardware_name = "CPU_ONLY"

    if peak_vram_mb > 6656.0 or peak_vram_mb > eff_cap:
        raise RuntimeError(f"Peak VRAM {peak_vram_mb:.2f} MiB > WDDM cap {eff_cap:.2f} MiB")

    all_invariants_ok = bool(
        arxiv_bench["keyed_constant_o1_verified"]
        and arxiv_bench["adversarial_separation_verified"]
        and rollback_suite["all_passed"]
        and peak_vram_mb <= eff_cap
    )
    if not all_invariants_ok:
        raise AssertionError("V92 keyed custody & partial rollback invariant failure")

    ledger_path = out_dir / "ledger.jsonl"
    sha_path = out_dir / "ledger_sha256"
    summary_path = out_dir / "summary.json"

    ledger_txt = "\n".join(_strict_json_dumps(r) for r in ledger_rows) + "\n"
    ledger_sha = _atomic_write_utf8_lf(ledger_path, ledger_txt)
    _atomic_write_utf8_lf(sha_path, ledger_sha + "\n")

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "dry_run" if dry_run else ("measured_cuda" if device.type == "cuda" else "measured_cpu"),
        "dry_run": bool(dry_run),
        "hardware": hardware_name,
        "device": str(device),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "strict_rfc8259_json": True,
        "zero_local_path_leaks": True,
        "arxiv_2612_15100_separation": arxiv_bench,
        "partial_rollback_and_allocator_custody": rollback_suite,
        "peak_vram_allocated_mb": round(alloc_mb, 2),
        "peak_vram_reserved_mb": round(reserved_mb, 2),
        "peak_vram_mb": peak_vram_mb,
        "target_vram_mb": round(TARGET_VRAM_MIB_V92, 2),
        "vram_cap_mb": round(eff_cap, 2),
        "within_target_5800_mib": bool(peak_vram_mb <= TARGET_VRAM_MIB_V92),
        "within_wddm_6656_mib": bool(peak_vram_mb <= 6656.0),
        "all_invariants_ok": all_invariants_ok,
        "n_ledger_rows": len(ledger_rows),
        "ledger_path": ledger_path.name,
        "ledger_sha256": ledger_sha,
        "wall_s": round(time.perf_counter() - t_start, 4),
    }
    _atomic_write_utf8_lf(summary_path, _strict_json_dumps(summary, indent=2) + "\n")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline CPU verification run with deterministic mock transformer DynamicCache.",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model-path", type=str, default=None)
    ap.add_argument("--vram-cap-mb", type=float, default=6656.0)
    ap.add_argument("--seed", type=int, default=20261292)
    ap.add_argument("--n-sizes", type=int, nargs="+", default=[512, 2048, 8192])
    ns = ap.parse_args(list(argv) if argv is not None else None)

    use_cuda = (ns.device == "cuda") and (not ns.dry_run)
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")

    if ns.out_dir is not None:
        out_dir = Path(ns.out_dir)
    else:
        rel = DEFAULT_GPU_OUT_DIR_REL if use_cuda else DEFAULT_CPU_OUT_DIR_REL
        out_dir = Path(rel)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    summary = run_v92_eval(
        out_dir=out_dir,
        device=device,
        dry_run=bool(ns.dry_run),
        n_sizes=[int(x) for x in ns.n_sizes],
        model_path=ns.model_path,
        vram_cap_mb=float(ns.vram_cap_mb),
        seed=int(ns.seed),
    )

    headline = {
        "schema": summary["schema"],
        "status": summary["status"],
        "device": summary["device"],
        "min_worst_case_lookup_probe_ratio": summary["arxiv_2612_15100_separation"][
            "min_worst_case_lookup_probe_ratio"
        ],
        "max_keyed_eviction_cascades": summary["arxiv_2612_15100_separation"][
            "max_keyed_eviction_cascades"
        ],
        "kv_backend": summary["partial_rollback_and_allocator_custody"]["kv_backend"],
        "selected_model": summary["partial_rollback_and_allocator_custody"]["model_meta"][
            "selected_model"
        ],
        "rollback_ks_passed": [
            c["k"]
            for c in summary["partial_rollback_and_allocator_custody"]["partial_rollback_matrix"][
                "cases"
            ]
            if c["passed"]
        ],
        "cow_isolation_ok": summary["partial_rollback_and_allocator_custody"][
            "cow_prefix_fork_isolation"
        ]["cow_isolation_ok"],
        "peak_vram_mb": summary["peak_vram_mb"],
        "within_target_5800_mib": summary["within_target_5800_mib"],
        "all_invariants_ok": summary["all_invariants_ok"],
        "ledger_sha256": summary["ledger_sha256"],
    }
    print(json.dumps(headline, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
