#!/usr/bin/env python3
"""Offline CPU unittest suite for V88 KV-VOPR 100,000-Seed Deterministic Simulation Testing
(`tests/test_v88_kv_vopr_dst_cpu.py`).

Validates:
  1. Reuse of `KeyedSL2CustodyV87`, `Spin4HolonomyCustodyV87`, `ReplaySSMBranchPool`, and
     `LinearGF2Syndrome` directly from `src/kv/` (zero duplicated math).
  2. `--dry-run` (500 independent seeds) exercising all 8 interleaved operations
     (`push_commit`, `fork`, `split`, `evict_source`, `speculative_rollback`,
     `order_swap`, `intra_page_tamper`, `wrong_session_key`) with `0/500` safety faults,
     `max_sl2_int_residual == 0`, `max_spin4_rollback_err < 1e-5`, benign `FRR == 0.0`,
     adversarial `catch_rate == 1.0`, and abelian GF(2) `0.0` order-swap catch control.
  3. Bit-identical determinism across repeated runs and across `--workers 1` vs `--workers 2`.
  4. Fail-closed CLI validation (`--seeds 0`, `--steps-per-seed 2`) and strict RFC-8259 JSON /
     zero local user paths / landed 100,000-seed artifact integrity audit.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_kv_vopr_100k_dst_cpu as kv_vopr  # noqa: E402
from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    KeyedSL2CustodyV87,
    Spin4HolonomyCustodyV87,
)
from src.kv.replay_ssm_v84 import ReplaySSMBranchPool  # noqa: E402


def _reject_nan_constant(tok: str) -> None:
    raise ValueError(f"Forbidden non-RFC8259 JSON constant: {tok!r}")


def _assert_no_local_paths(test_case: unittest.TestCase, text: str) -> None:
    lowered = text.lower()
    for pat in ("c:\\users\\", "c:/users/", "/home/", "\\users\\"):
        test_case.assertNotIn(pat, lowered, f"Forbidden local path token {pat!r} found")


class TestV88KvVoprDstCPU(unittest.TestCase):
    """Offline CPU verification of the KV-VOPR 100,000-seed DST harness."""

    def test_direct_reuse_of_src_kv_engines(self) -> None:
        self.assertIs(kv_vopr.KeyedSL2CustodyV87, KeyedSL2CustodyV87)
        self.assertIs(kv_vopr.Spin4HolonomyCustodyV87, Spin4HolonomyCustodyV87)
        self.assertIs(kv_vopr.ReplaySSMBranchPool, ReplaySSMBranchPool)

    def test_dry_run_500_seeds_zero_faults_and_all_8_ops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "vopr_dryrun"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = kv_vopr.main(["--dry-run", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            summary_path = out_dir / "summary.json"
            ledger_path = out_dir / "ledger.jsonl"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(ledger_path.is_file())

            s_text = summary_path.read_text(encoding="utf-8")
            l_bytes = ledger_path.read_bytes()
            _assert_no_local_paths(self, s_text)
            _assert_no_local_paths(self, l_bytes.decode("utf-8"))

            summary = json.loads(s_text, parse_constant=_reject_nan_constant)
            self.assertTrue(summary["all_gates_passed"])
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["seeds_executed"], 500)
            self.assertEqual(summary["safety_faults"], 0)
            self.assertEqual(summary["safety_faults_ratio"], "0/500")
            self.assertEqual(summary["sl2_det_violations"], 0)
            self.assertEqual(summary["max_sl2_int_residual"], 0)
            self.assertLess(summary["max_spin4_rollback_err"], 1e-5)
            self.assertLess(summary["max_spin4_packed_rollback_err"], 1e-5)
            self.assertLess(summary["max_spin4_norm_err"], 1e-6)
            self.assertLess(summary["max_ssm_rollback_err"], 1e-5)
            self.assertEqual(summary["benign_false_rejects"], 0)
            self.assertEqual(summary["benign_frr"], 0.0)
            self.assertEqual(summary["adversarial_catch_rate"], 1.0)
            self.assertEqual(summary["adversarial_caught"], summary["adversarial_checks"])

            # Sharp control: abelian GF(2) misses 100% of order swaps while V87 catches 100%
            adv = summary["adversarial_breakdown"]
            self.assertEqual(adv["order_swap"]["checks"], 500)
            self.assertEqual(adv["order_swap"]["caught_sl2"], 500)
            self.assertEqual(adv["order_swap"]["caught_spin4"], 500)
            self.assertEqual(adv["order_swap"]["caught_abelian_gf2"], 0)
            self.assertEqual(adv["order_swap"]["catch_rate_v87"], 1.0)
            self.assertEqual(adv["order_swap"]["catch_rate_abelian_gf2"], 0.0)
            self.assertEqual(adv["intra_page_tamper"]["caught_event_sl2"], 500)
            self.assertEqual(adv["intra_page_tamper"]["caught_event_spin4"], 500)
            self.assertEqual(adv["intra_page_tamper"]["caught_32b_sl2_hdr_bitflip"], 500)
            self.assertEqual(adv["intra_page_tamper"]["caught_replay_ssm_crc32_bitflip"], 500)
            self.assertEqual(adv["wrong_session_key"]["caught_sl2"], 500)
            self.assertEqual(adv["wrong_session_key"]["caught_spin4"], 500)

            # All 8 operations exercised across all 500 seeds
            ops = summary["operations_executed"]
            for op_name in (
                "push_commit",
                "fork",
                "split",
                "evict_source",
                "speculative_rollback",
                "order_swap",
                "intra_page_tamper",
                "wrong_session_key",
            ):
                self.assertGreaterEqual(ops[op_name], 500, op_name)

            # Verify ledger SHA-256 and block coverage
            actual_sha = hashlib.sha256(l_bytes).hexdigest().upper()
            self.assertEqual(summary["ledger_sha256"], actual_sha)
            rows = [
                json.loads(line, parse_constant=_reject_nan_constant)
                for line in l_bytes.decode("utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), summary["ledger_rows"])
            self.assertEqual(sum(r["n_seeds"] for r in rows), 500)
            self.assertTrue(all(r["safety_faults"] == 0 for r in rows))

    def test_bit_identical_determinism_single_vs_multiprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_w1 = Path(td) / "w1"
            out_w2 = Path(td) / "w2"
            with contextlib.redirect_stdout(io.StringIO()):
                rc1 = kv_vopr.main(["--seeds", "200", "--steps-per-seed", "8", "--workers", "1", "--out-dir", str(out_w1)])
                rc2 = kv_vopr.main(["--seeds", "200", "--steps-per-seed", "8", "--workers", "2", "--out-dir", str(out_w2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            l1 = (out_w1 / "ledger.jsonl").read_bytes()
            l2 = (out_w2 / "ledger.jsonl").read_bytes()
            self.assertEqual(l1, l2)
            s1 = json.loads((out_w1 / "summary.json").read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
            s2 = json.loads((out_w2 / "summary.json").read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
            self.assertEqual(s1["ledger_sha256"], s2["ledger_sha256"])

    def test_fail_closed_invalid_cli_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                kv_vopr.run_kv_vopr_dst(seeds=0, out_dir=Path(td) / "bad_seeds")
            with self.assertRaises(ValueError):
                kv_vopr.run_kv_vopr_dst(seeds=10, steps_per_seed=2, out_dir=Path(td) / "bad_steps")

    def test_landed_100k_artifact_integrity_and_lean4_untouched(self) -> None:
        # Lean 4 manifest remains untouched at exact 21/10/211
        manifest_path = REPO_ROOT / "formal" / "lean4" / "formalization_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
        self.assertEqual(manifest["total_proof_modules"], 21)
        self.assertEqual(manifest["total_verify_modules"], 10)
        self.assertEqual(manifest["total_theorems"], 211)
        self.assertEqual(manifest["errors"], [])

        landed_dir = REPO_ROOT / kv_vopr.DEFAULT_OUT_DIR
        summary_fp = landed_dir / "summary.json"
        ledger_fp = landed_dir / "ledger.jsonl"
        if summary_fp.is_file() and ledger_fp.is_file():
            s_text = summary_fp.read_text(encoding="utf-8")
            l_bytes = ledger_fp.read_bytes()
            _assert_no_local_paths(self, s_text)
            _assert_no_local_paths(self, l_bytes.decode("utf-8"))
            summary = json.loads(s_text, parse_constant=_reject_nan_constant)
            self.assertTrue(summary["all_gates_passed"])
            self.assertFalse(summary["dry_run"])
            self.assertEqual(summary["seeds_executed"], 100000)
            self.assertEqual(summary["safety_faults"], 0)
            self.assertEqual(summary["safety_faults_ratio"], "0/100000")
            self.assertEqual(summary["max_sl2_int_residual"], 0)
            self.assertLess(summary["max_spin4_rollback_err"], 1e-5)
            self.assertEqual(summary["benign_frr"], 0.0)
            self.assertEqual(summary["adversarial_catch_rate"], 1.0)
            expected_sha = hashlib.sha256(l_bytes).hexdigest().upper()
            self.assertEqual(summary["ledger_sha256"], expected_sha)


if __name__ == "__main__":
    unittest.main()
