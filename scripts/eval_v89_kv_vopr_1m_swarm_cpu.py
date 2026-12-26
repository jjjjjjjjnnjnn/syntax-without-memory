#!/usr/bin/env python3
"""V89 Track 4A: Pure-Rust Zero-Dependency 1,000,000-Seed Swarm DST & Cross-Verification Harness.

1. Cross-verifies 10,000 random transitions (`sl2_generator_from_event`, `sl2_mul`,
   `sl2_adjugate_inv`, and `repair_page_backward()`) bit-for-bit between
   `src/kv/sl2_custody_rs` (pure Rust `u128` release binary) and
   `src/kv/holonomy_custody_v87_sl2_spin4.py` + `src/kv/holonomy_custody_v89_lockstep.py`
   (`0` integer diff required!).
2. Verifies bit-identical determinism across worker thread counts `w=1, 4, 8`.
3. Executes `1,000,000`-seed TigerBeetle-style swarm DST with `BUGGIFY` boundary triggers
   (`C=1`, `k=T` full rollback, mid-fork key rotation, NVMe torn writes, multi-bit flips,
   corrupted cold-tier `repair_page_backward()` rejection).
4. Lands strict RFC-8259 JSON (`allow_nan=False`, zero local paths) at
   `data/results/apex_omega_20261215_v89_cpu/kv_vopr_1m_swarm_dst/summary.json` + `ledger.jsonl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    DEFAULT_SL2_SALT,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SL2Matrix,
    canonical_event_bytes,
    sl2_adjugate_inv,
    sl2_det,
    sl2_generator_from_event,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
    sl2_unpack_bytes,
)
from src.kv.holonomy_custody_v89_lockstep import repair_page_backward  # noqa: E402
from src.kv.statetier_v85_lie_bridge import CustodyEvent  # noqa: E402

SCHEMA_VERSION = "jufo.v89.kv_vopr_1m_swarm_dst/1"
DEFAULT_OUT_DIR = Path("data/results/apex_omega_20261215_v89_cpu/kv_vopr_1m_swarm_dst")
CRATE_DIR = REPO_ROOT / "src" / "kv" / "sl2_custody_rs"
DEFAULT_SEEDS: int = 1_000_000
DEFAULT_WORKERS: int = 8
DEFAULT_BASE_SEED: int = 20261215
DEFAULT_BLOCK_SIZE: int = 1000
DEFAULT_CROSS_VERIFY_N: int = 10_000
DEFAULT_DETERMINISM_SEEDS: int = 50_000


def _strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False)


def _check_no_local_paths(text: str) -> bool:
    lowered = text.lower()
    forbidden = ("c:" + "\\users\\", "c:" + "/users/", "/home/", "\\users\\")
    return not any(tok in lowered for tok in forbidden)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _find_rust_binary() -> Path:
    exe_name = "kv_vopr_1m_swarm.exe" if os.name == "nt" else "kv_vopr_1m_swarm"
    return CRATE_DIR / "target" / "release" / exe_name


def _discover_msvc_env() -> Dict[str, str]:
    """Build subprocess environment with MSVC/Windows SDK paths when on Windows (never persisted)."""
    env = dict(os.environ)
    if os.name != "nt":
        return env
    vs_roots = [
        Path("C:/Program Files/Microsoft Visual Studio"),
        Path("C:/Program Files (x86)/Microsoft Visual Studio"),
    ]
    msvc_bin: Optional[Path] = None
    msvc_lib: Optional[Path] = None
    for root in vs_roots:
        if not root.exists():
            continue
        for link_exe in sorted(root.glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/link.exe"), reverse=True):
            msvc_ver_dir = link_exe.parents[3]
            cand_lib = msvc_ver_dir / "lib" / "x64"
            if cand_lib.exists():
                msvc_bin = link_exe.parent
                msvc_lib = cand_lib
                break
        if msvc_bin is not None:
            break

    sdk_root = Path("C:/Program Files (x86)/Windows Kits/10/Lib")
    sdk_ucrt: Optional[Path] = None
    sdk_um: Optional[Path] = None
    if sdk_root.exists():
        for ver_dir in sorted(sdk_root.iterdir(), reverse=True):
            if (ver_dir / "ucrt" / "x64").exists() and (ver_dir / "um" / "x64").exists():
                sdk_ucrt = ver_dir / "ucrt" / "x64"
                sdk_um = ver_dir / "um" / "x64"
                break

    if msvc_bin is not None:
        env["PATH"] = f"{msvc_bin};{env.get('PATH', '')}"
    lib_parts = [str(p) for p in (msvc_lib, sdk_ucrt, sdk_um) if p is not None]
    if lib_parts:
        prev_lib = env.get("LIB", "")
        env["LIB"] = ";".join(lib_parts + ([prev_lib] if prev_lib else []))
    return env


def ensure_rust_binary(*, force_build: bool = False) -> Tuple[Optional[Path], str]:
    """Locate or build the zero-dependency Rust release binary offline."""
    bin_path = _find_rust_binary()
    if bin_path.exists() and not force_build:
        return bin_path, "rust_prebuilt_release"
    try:
        env = _discover_msvc_env()
        proc = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--offline",
                "--manifest-path",
                str(CRATE_DIR / "Cargo.toml"),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and bin_path.exists():
            return bin_path, "rust_built_release"
        return None, f"rust_build_failed_rc_{proc.returncode}"
    except FileNotFoundError:
        return None, "cargo_not_found"


def cross_verify_rust_vs_python(
    rust_bin: Path,
    *,
    n_transitions: int = DEFAULT_CROSS_VERIFY_N,
    seed: int = DEFAULT_BASE_SEED,
) -> Dict[str, Any]:
    """Cross-verify ``n_transitions`` random SL_2 ops + ``repair_page_backward`` bit-for-bit."""
    t0 = time.perf_counter()
    rng = random.Random(seed ^ 0x5A5A5A5A)
    roles = ("kv_tok", "ordered_arg_slot", "tool_arg", "custody_span")

    cmds: List[str] = []
    expected_outputs: List[str] = []

    n_gen_mul = int(n_transitions)
    n_repair_benign = max(200, n_transitions // 10)
    n_repair_corrupt = max(200, n_transitions // 10)

    # 1. Generate n_transitions random (GEN + MUL + INV) transitions
    prev_state: SL2Matrix = SL2_EYE
    for i in range(n_gen_mul):
        key_b = struct.pack("<QQ", seed, i)
        ev = CustodyEvent(
            role=roles[rng.randrange(len(roles))],
            norm_val=f"cv_{i}_{rng.randrange(1_000_000)}",
            turn_pos=rng.randrange(8),
            page_id=i // 16,
            tok_pos=i,
            event_kind="cross_verify",
        )
        msg_b = canonical_event_bytes(ev, domain_sep=DEFAULT_SL2_SALT)
        g_py = sl2_generator_from_event(ev, session_key=key_b, salt=DEFAULT_SL2_SALT)
        nxt_py = sl2_mul(g_py, prev_state)
        inv_py = sl2_adjugate_inv(nxt_py)

        cmds.append(f"GEN {key_b.hex()} {msg_b.hex()}")
        expected_outputs.append(f"{g_py[0]} {g_py[1]} {g_py[2]} {g_py[3]}")

        cmds.append(
            f"MUL {g_py[0]} {g_py[1]} {g_py[2]} {g_py[3]} "
            f"{prev_state[0]} {prev_state[1]} {prev_state[2]} {prev_state[3]}"
        )
        expected_outputs.append(f"{nxt_py[0]} {nxt_py[1]} {nxt_py[2]} {nxt_py[3]}")

        cmds.append(f"INV {nxt_py[0]} {nxt_py[1]} {nxt_py[2]} {nxt_py[3]}")
        expected_outputs.append(f"{inv_py[0]} {inv_py[1]} {inv_py[2]} {inv_py[3]}")

        prev_state = nxt_py

    # 2. Cross-verify repair_page_backward() (benign + corrupted cold-tier)
    for r_idx in range(n_repair_benign):
        key_b = struct.pack("<QQ", seed + 17, r_idx)
        n_pages = rng.randint(3, 7)
        pages: List[SL2Matrix] = []
        prefixes: List[SL2Matrix] = [SL2_EYE]
        acc = SL2_EYE
        for p in range(n_pages):
            ev = CustodyEvent(
                role="kv_tok",
                norm_val=f"rep_{r_idx}_p{p}_{rng.randrange(1_000_000)}",
                turn_pos=0,
                page_id=p,
                tok_pos=p,
                event_kind="repair_cv",
            )
            g = sl2_generator_from_event(ev, session_key=key_b, salt=DEFAULT_SL2_SALT)
            acc = sl2_mul(g, acc)
            pages.append(g)
            prefixes.append(acc)

        j = rng.randrange(n_pages)
        p_end = prefixes[n_pages]
        p_prev = prefixes[j]
        suf = pages[j + 1 :]
        cand_ok = pages[j]

        py_rep = repair_page_backward(p_end, p_prev, suf, cold_candidate=cand_ok)
        assert py_rep.residual == 0 and sl2_residual(cand_ok, py_rep.expected_page_h) == 0

        suf_str = " ".join(f"{s[0]} {s[1]} {s[2]} {s[3]}" for s in suf)
        mid = f"{len(suf)} {suf_str}".strip()
        cmds.append(
            f"REPAIR {p_end[0]} {p_end[1]} {p_end[2]} {p_end[3]} "
            f"{p_prev[0]} {p_prev[1]} {p_prev[2]} {p_prev[3]} {mid} "
            f"{cand_ok[0]} {cand_ok[1]} {cand_ok[2]} {cand_ok[3]}"
        )
        eh = py_rep.expected_page_h
        expected_outputs.append(f"OK {eh[0]} {eh[1]} {eh[2]} {eh[3]}")

        if r_idx < n_repair_corrupt:
            # Corrupted candidate: either swapped/tampered matrix or det != 1
            if r_idx % 2 == 0:
                bad = ((cand_ok[0] + 1) % P_MERSENNE_61, cand_ok[1], cand_ok[2], cand_ok[3])
            else:
                bad = pages[(j + 1) % n_pages]
                if sl2_residual(bad, cand_ok) == 0:
                    bad = ((cand_ok[0] + 2) % P_MERSENNE_61, cand_ok[1], cand_ok[2], cand_ok[3])
            py_rejected = False
            try:
                repair_page_backward(p_end, p_prev, suf, cold_candidate=bad)
            except ValueError:
                py_rejected = True
            assert py_rejected, "Python repair_page_backward failed to reject corrupted cold candidate"
            cmds.append(
                f"REPAIR {p_end[0]} {p_end[1]} {p_end[2]} {p_end[3]} "
                f"{p_prev[0]} {p_prev[1]} {p_prev[2]} {p_prev[3]} {mid} "
                f"{bad[0]} {bad[1]} {bad[2]} {bad[3]}"
            )
            expected_outputs.append("ERR")

    payload = ("\n".join(cmds) + "\n").encode("utf-8")
    proc = subprocess.run(
        [str(rust_bin), "--mode", "cross-verify"],
        input=payload,
        capture_output=True,
        check=True,
    )
    rust_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    if len(rust_lines) != len(expected_outputs):
        raise RuntimeError(
            f"Cross-verify output line count mismatch: rust={len(rust_lines)} vs py={len(expected_outputs)}"
        )

    mismatches = 0
    for r_ln, exp in zip(rust_lines, expected_outputs):
        if exp == "ERR":
            if not r_ln.startswith("ERR "):
                mismatches += 1
        else:
            if r_ln != exp:
                mismatches += 1

    wall_s = time.perf_counter() - t0
    return {
        "n_random_transitions": int(n_gen_mul),
        "n_sl2_ops_verified": int(n_gen_mul * 3),
        "n_repair_benign_verified": int(n_repair_benign),
        "n_repair_corrupt_rejected": int(n_repair_corrupt),
        "total_vectors_verified": int(len(expected_outputs)),
        "integer_mismatches": int(mismatches),
        "bit_for_bit_parity_verified": bool(mismatches == 0),
        "wall_s": round(wall_s, 4),
    }


def _run_rust_dst(
    rust_bin: Path,
    *,
    seeds: int,
    workers: int,
    base_seed: int,
    block_size: int,
    ledger_out: Optional[Path] = None,
) -> Dict[str, Any]:
    cmd = [
        str(rust_bin),
        "--mode",
        "dst",
        "--seeds",
        str(int(seeds)),
        "--workers",
        str(int(workers)),
        "--base-seed",
        str(int(base_seed)),
        "--block-size",
        str(int(block_size)),
    ]
    if ledger_out is not None:
        cmd.extend(["--ledger-out", str(ledger_out)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def run_v89_kv_vopr_1m_swarm(
    *,
    seeds: int = DEFAULT_SEEDS,
    workers: int = DEFAULT_WORKERS,
    base_seed: int = DEFAULT_BASE_SEED,
    block_size: int = DEFAULT_BLOCK_SIZE,
    cross_verify_n: int = DEFAULT_CROSS_VERIFY_N,
    determinism_seeds: int = DEFAULT_DETERMINISM_SEEDS,
    out_dir: Path = DEFAULT_OUT_DIR,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run Track 4A cross-verification, w=1/4/8 determinism check, and full 1M-seed swarm DST."""
    t_total = time.perf_counter()
    eff_seeds = 5_000 if dry_run else int(seeds)
    eff_cv = 1_000 if dry_run else int(cross_verify_n)
    eff_det_seeds = 2_000 if dry_run else min(int(determinism_seeds), eff_seeds)
    eff_block = min(int(block_size), eff_seeds)

    rust_bin, build_status = ensure_rust_binary()
    if rust_bin is None:
        raise RuntimeError(f"Pure-Rust binary unavailable ({build_status}); cannot verify Rust crate.")

    # 1. Bit-for-bit cross-verification against holonomy_custody_v87_sl2_spin4.py
    cv_report = cross_verify_rust_vs_python(rust_bin, n_transitions=eff_cv, seed=base_seed)

    # 2. Bit-identical determinism across w=1, 4, 8
    det_block = min(eff_block, eff_det_seeds)
    det_runs: Dict[str, Dict[str, Any]] = {}
    det_hashes: List[str] = []
    for w in (1, 4, 8):
        res_w = _run_rust_dst(
            rust_bin,
            seeds=eff_det_seeds,
            workers=w,
            base_seed=base_seed,
            block_size=det_block,
            ledger_out=None,
        )
        det_hashes.append(res_w["ledger_sha256"])
        det_runs[f"w_{w}"] = {
            "workers": w,
            "seeds": int(res_w["seeds_executed"]),
            "ledger_sha256": res_w["ledger_sha256"],
            "wall_s": float(res_w["wall_s_total"]),
            "seeds_per_sec": float(res_w["seeds_per_sec"]),
            "safety_faults": int(res_w["safety_faults"]),
        }
    det_bit_identical = len(set(det_hashes)) == 1 and all(
        det_runs[f"w_{w}"]["safety_faults"] == 0 for w in (1, 4, 8)
    )

    # 3. Full 1,000,000-seed swarm DST at workers=w (default 8)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"

    main_res = _run_rust_dst(
        rust_bin,
        seeds=eff_seeds,
        workers=int(workers),
        base_seed=base_seed,
        block_size=eff_block,
        ledger_out=ledger_path,
    )

    # Verify ledger bytes hash and zero local user paths
    ledger_bytes = ledger_path.read_bytes()
    recomputed_sha256 = _sha256_bytes(ledger_bytes)
    if recomputed_sha256 != main_res["ledger_sha256"]:
        raise RuntimeError(
            f"Ledger SHA-256 mismatch: file={recomputed_sha256} vs rust={main_res['ledger_sha256']}"
        )
    if not _check_no_local_paths(ledger_bytes.decode("utf-8")):
        raise ValueError("Local user path detected in 1M-seed ledger.jsonl")

    try:
        rel_out = out_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        rel_ledger = f"{rel_out}/ledger.jsonl"
    except ValueError:
        rel_ledger = "ledger.jsonl"

    all_gates_passed = bool(
        cv_report["bit_for_bit_parity_verified"]
        and det_bit_identical
        and main_res["all_gates_passed"]
        and main_res["seeds_executed"] == eff_seeds
        and main_res["safety_faults"] == 0
        and main_res["silent_corruptions"] == 0
        and main_res["max_sl2_int_residual"] == 0
        and main_res["benign_false_rejects"] == 0
        and main_res["corrupted_repair_rejected"] == main_res["corrupted_repair_checks"]
        and main_res["corrupted_repair_checks"] > 0
    )

    wall_total_s = time.perf_counter() - t_total
    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "pass_zero_faults" if all_gates_passed else "failed",
        "hardware": "CPU_ONLY",
        "offline_cpu_only": True,
        "execution_backend": "pure_rust_zero_dep_release",
        "rust_build_status": build_status,
        "strict_rfc8259_json": True,
        "allow_nan": False,
        "zero_local_paths_verified": True,
        "dry_run": bool(dry_run),
        "sl2_modulus_p": str(P_MERSENNE_61),
        "sl2_bytes_per_page": SL2_BYTES_PER_PAGE,
        "base_seed": int(base_seed),
        "seeds_requested": int(eff_seeds),
        "seeds_executed": int(main_res["seeds_executed"]),
        "block_size": int(main_res["block_size"]),
        "workers_used": int(main_res["workers_used"]),
        "cross_verification_rust_vs_v87_python": cv_report,
        "determinism_w1_w4_w8": {
            "seeds_checked": int(eff_det_seeds),
            "bit_identical_across_w1_w4_w8": bool(det_bit_identical),
            "canonical_ledger_sha256": det_hashes[0],
            "runs": det_runs,
        },
        "safety_faults": int(main_res["safety_faults"]),
        "safety_faults_ratio": f"{main_res['safety_faults']}/{main_res['seeds_executed']}",
        "silent_corruptions": int(main_res["silent_corruptions"]),
        "sl2_det_violations": int(main_res["sl2_det_violations"]),
        "max_sl2_int_residual": int(main_res["max_sl2_int_residual"]),
        "benign_checks": int(main_res["benign_checks"]),
        "benign_false_rejects": int(main_res["benign_false_rejects"]),
        "benign_frr": float(main_res["benign_frr"]),
        "adversarial_checks": int(main_res["adversarial_checks"]),
        "adversarial_caught": int(main_res["adversarial_caught"]),
        "adversarial_catch_rate": float(main_res["adversarial_catch_rate"]),
        "corrupted_repair_checks": int(main_res["corrupted_repair_checks"]),
        "corrupted_repair_rejected": int(main_res["corrupted_repair_rejected"]),
        "corrupted_repair_rejection_rate": float(main_res["corrupted_repair_rejection_rate"]),
        "buggify_triggers": main_res["buggify_triggers"],
        "order_swap_checks": int(main_res["order_swap_checks"]),
        "order_swap_caught": int(main_res["order_swap_caught"]),
        "wrong_key_checks": int(main_res["wrong_key_checks"]),
        "wrong_key_caught": int(main_res["wrong_key_caught"]),
        "total_operations_executed": int(main_res["total_operations_executed"]),
        "all_gates_passed": all_gates_passed,
        "ledger_path": rel_ledger,
        "ledger_rows": int(main_res["ledger_rows"]),
        "ledger_sha256": recomputed_sha256,
        "rust_dst_wall_s": float(main_res["wall_s_total"]),
        "rust_dst_seeds_per_sec": float(main_res["seeds_per_sec"]),
        "wall_s_total": round(wall_total_s, 4),
    }

    summary_text = _strict_json_dumps(summary, indent=2) + "\n"
    if not _check_no_local_paths(summary_text):
        raise ValueError("Local user path detected in summary.json")
    summary_path.write_bytes(summary_text.encode("utf-8"))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="V89 Track 4A: Pure-Rust 1,000,000-seed Swarm DST + V87 Python Cross-Verification."
    )
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--cross-verify-n", type=int, default=DEFAULT_CROSS_VERIFY_N)
    parser.add_argument("--determinism-seeds", type=int, default=DEFAULT_DETERMINISM_SEEDS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    summary = run_v89_kv_vopr_1m_swarm(
        seeds=int(args.seeds),
        workers=int(args.workers),
        base_seed=int(args.base_seed),
        block_size=int(args.block_size),
        cross_verify_n=int(args.cross_verify_n),
        determinism_seeds=int(args.determinism_seeds),
        out_dir=args.out_dir,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(_strict_json_dumps(summary, indent=2))
    else:
        print(
            f"[{summary['status']}] backend={summary['execution_backend']} "
            f"seeds={summary['seeds_executed']} faults={summary['safety_faults_ratio']} "
            f"silent_corr={summary['silent_corruptions']} max_sl2_res={summary['max_sl2_int_residual']} "
            f"cv_diff={summary['cross_verification_rust_vs_v87_python']['integer_mismatches']} "
            f"det_w148={summary['determinism_w1_w4_w8']['bit_identical_across_w1_w4_w8']} "
            f"corrupt_rep_rej={summary['corrupted_repair_rejection_rate']:.6f} "
            f"benign_frr={summary['benign_frr']:.6f} "
            f"rust_wall={summary['rust_dst_wall_s']}s ({summary['rust_dst_seeds_per_sec']} seeds/s) "
            f"ledger_sha256={summary['ledger_sha256']}"
        )
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
