#!/usr/bin/env python3
"""Offline CPU verification suite for Track 4C Fused CUDA 64 B/page Sidecar & vLLM Bridge (V90)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import eval_v90_paged_sidecar_cuda as sidecar_v90_cli  # noqa: E402
from src.kv.holonomy_custody_v87_sl2_spin4 import P_MERSENNE_61  # noqa: E402
from src.kv.paged_sidecar_v90_cuda import (  # noqa: E402
    _FUSED_SIDECAR_CUDA_SRC,
    PAGE_TOKENS_C,
    SIDECAR_BYTES_PER_PAGE,
    SL2_OFFSET_BYTES,
    SPIN4_OFFSET_BYTES,
    PagedHolonomySidecarV90,
    VLLMBlockTableSidecarBridgeV90,
    run_v90_odd_shape_and_edge_parity,
    run_v90_vllm_bridge_audit,
)

_LOCAL_PATH_RE = re.compile(r"[A-Za-z]:\\|/home/|/Users/|\\Users\\")


def _reject_nan(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 constant forbidden: {tok!r}")


class TestV90PagedSidecarCPU(unittest.TestCase):
    """Prove V90 64 B/page fused sidecar, odd-shape parity, vLLM bridge, and CLI JSON hygiene."""

    def test_cuda_kernel_source_uses_umul64hi_and_fp32_only(self) -> None:
        self.assertIn("fused_sidecar_step_v90", _FUSED_SIDECAR_CUDA_SRC)
        self.assertIn("fused_sidecar_rollback_v90", _FUSED_SIDECAR_CUDA_SRC)
        self.assertIn("__umul64hi", _FUSED_SIDECAR_CUDA_SRC)
        self.assertNotIn("nv_bfloat16", _FUSED_SIDECAR_CUDA_SRC)
        self.assertNotIn("tcgen05", _FUSED_SIDECAR_CUDA_SRC)

    def test_odd_shape_scattered_pages_and_edge_f61_parity(self) -> None:
        rep = run_v90_odd_shape_and_edge_parity(
            device=torch.device("cpu"),
            odd_batch_sizes=(1, 2, 7, 31, 33),
            seed=20261290,
        )
        self.assertTrue(rep["odd_shape_parity_ok"])
        self.assertEqual(rep["max_sl2_int_residual"], 0)
        self.assertEqual(rep["max_rollback_sl2_int_residual"], 0)
        self.assertLess(rep["max_spin4_so4_dist"], 1e-6)
        self.assertLess(rep["max_rollback_spin4_so4_dist"], 1e-6)

    def test_vllm_block_table_bridge_fork_rollback_and_cold_recall(self) -> None:
        rep = run_v90_vllm_bridge_audit(device=torch.device("cpu"))
        self.assertTrue(rep["bridge_audit_ok"])
        self.assertTrue(rep["benign_cold_recall_accepted"])
        self.assertTrue(rep["tamper_order_swap_rejected"])
        self.assertTrue(rep["speculative_rollback_verified"])
        self.assertEqual(rep["radix_fork_sidecar_copies"], 0)

        sidecar = PagedHolonomySidecarV90(max_num_pages=16, max_seqs=4, max_blocks_per_seq=4)
        self.assertEqual(sidecar.active_backend, "pytorch_cpu")
        self.assertEqual(sidecar.raw_slab.nbytes, 16 * SIDECAR_BYTES_PER_PAGE)
        self.assertEqual(sidecar.spin4_slab.data_ptr(), sidecar.raw_slab.data_ptr() + SPIN4_OFFSET_BYTES)
        self.assertEqual(sidecar.sl2_slab.data_ptr(), sidecar.raw_slab.data_ptr() + SL2_OFFSET_BYTES)
        bridge = VLLMBlockTableSidecarBridgeV90(sidecar)
        with self.assertRaises(ValueError):
            bridge.slot_mapping_to_phys_pages(torch.tensor([-1], dtype=torch.int64))
        with self.assertRaises(ValueError):
            bridge.slot_mapping_to_phys_pages(torch.tensor([16 * PAGE_TOKENS_C], dtype=torch.int64))
        ok_bad_pid, reason = bridge.verify_recalled_page(999, ((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), (1, 0, 0, 1))
        self.assertFalse(ok_bad_pid)
        self.assertEqual(reason, "invalid_phys_page_id")
        # Inject corrupted SL_2 entry with det != 1 -> fail-closed
        sidecar.sl2_slab[0, 0] = P_MERSENNE_61 - 1
        ok_det, reason_det = bridge.verify_recalled_page(0, ((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), (1, 0, 0, 1))
        self.assertFalse(ok_det)
        self.assertEqual(reason_det, "sl2_det_violation")

    def test_eval_v90_paged_sidecar_cli_dry_run_and_json_hygiene(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v90_sidecar_test_") as td:
            out_dir = Path(td) / "sidecar_v90_smoke"
            rc = sidecar_v90_cli.main(
                [
                    "--device",
                    "cpu",
                    "--dry-run",
                    "--batch-sizes",
                    "8,32",
                    "--soak-steps",
                    "64",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            sum_p = out_dir / "summary.json"
            led_p = out_dir / "ledger.jsonl"
            self.assertTrue(sum_p.is_file())
            self.assertTrue(led_p.is_file())

            raw_sum = sum_p.read_text(encoding="utf-8")
            raw_led = led_p.read_text(encoding="utf-8")
            self.assertIsNone(_LOCAL_PATH_RE.search(raw_sum))
            self.assertIsNone(_LOCAL_PATH_RE.search(raw_led))

            summary = json.loads(raw_sum, parse_constant=_reject_nan)
            self.assertEqual(summary["active_backend"], "pytorch_cpu")
            self.assertEqual(summary["sidecar_bytes_per_page"], 64)
            self.assertEqual(summary["total_radix_fork_sidecar_copies"], 0)
            self.assertEqual(summary["total_soak_faults"], 0)
            self.assertTrue(summary["odd_shape_parity_audit"]["odd_shape_parity_ok"])
            self.assertTrue(summary["vllm_block_table_bridge_audit"]["bridge_audit_ok"])
            self.assertTrue(summary["all_invariants_ok"])

            led_sha = hashlib.sha256(led_p.read_bytes()).hexdigest().upper()
            self.assertEqual(summary["ledger_sha256"], led_sha)


if __name__ == "__main__":
    unittest.main()
