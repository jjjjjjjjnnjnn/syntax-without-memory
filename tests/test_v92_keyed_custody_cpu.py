#!/usr/bin/env python3
"""Offline CPU verification suite for V92 Keyed Engram Custody & Partial KV Rollback."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import eval_v92_keyed_custody_and_partial_rollback_gpu as v92_cli  # noqa: E402
from src.kv.keyed_engram_custody_v92 import (  # noqa: E402
    DEFAULT_ROLLBACK_KS,
    DynamicKVEngramTableV92,
    RealModelPartialRollbackAllocatorHarnessV92,
    _keyed_siphash_round,
    _public_unkeyed_round,
    feistel_invert_bits,
    feistel_permute_bits,
    run_pinning_chase_replay_benchmark_v92,
    scrub_local_paths,
)

_LOCAL_PATH_GUARD_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]" + r"Users[/\\][^\\/\s'\"]+|/home/[^/\s'\"]+|/Users/[^/\s'\"]+)",
    re.IGNORECASE,
)


def _reject_nan(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 JSON constant forbidden: {tok!r}")


class TestV92KeyedCustodyAndPartialRollbackCPU(unittest.TestCase):
    """Verify arXiv:2612.15100 keyed separation, k in {1,5,16,17,31} rollbacks, CoW, and CLI."""

    def test_feistel_siphash_bijection_and_path_scrubbing(self) -> None:
        key_pair = (0x0123456789ABCDEF, 0xFEDCBA9876543210)
        for width_bits in (16, 22, 26):
            for x in (0, 1, 7, 255, (1 << width_bits) - 1):
                y_pub = feistel_permute_bits(x, width_bits, _public_unkeyed_round, None)
                self.assertEqual(
                    feistel_invert_bits(y_pub, width_bits, _public_unkeyed_round, None),
                    x,
                )
                y_key = feistel_permute_bits(x, width_bits, _keyed_siphash_round, key_pair)
                self.assertEqual(
                    feistel_invert_bits(y_key, width_bits, _keyed_siphash_round, key_pair),
                    x,
                )

        dirty = f"IOError at {Path.home()}/secret/model.bin and /home/alice/tmp/x.txt"
        cleaned = scrub_local_paths(dirty)
        self.assertIsNone(_LOCAL_PATH_GUARD_RE.search(cleaned))
        self.assertNotIn(str(Path.home()), cleaned)

    def test_arxiv_2612_15100_pinning_chase_replay_probe_separation(self) -> None:
        bench = run_pinning_chase_replay_benchmark_v92(n_sizes=(512, 2048), seed=20261292)
        self.assertTrue(bench["keyed_constant_o1_verified"])
        self.assertTrue(bench["adversarial_separation_verified"])
        self.assertGreaterEqual(bench["min_worst_case_lookup_probe_ratio"], 3.0)
        self.assertEqual(bench["max_keyed_eviction_cascades"], 0)
        self.assertLessEqual(bench["max_keyed_lookup_probes"], 3)
        self.assertLess(bench["cross_seq_slot_collision_frac"], 0.15)

        for row in bench["results_by_n"]:
            self.assertGreater(row["unkeyed_deterministic"]["eviction_cascades"], 0)
            self.assertEqual(row["keyed_feistel_siphash"]["eviction_cascades"], 0)
            self.assertGreaterEqual(row["worst_case_lookup_probe_ratio"], 3.0)
            self.assertEqual(row["benign_control"]["keyed_eviction_cascades"], 0)

        # Verify dynamic put/get/delete semantics on string & int Engram keys
        tbl = DynamicKVEngramTableV92(capacity_n=128, mode="keyed_feistel_siphash", seq_id=7)
        for i in range(64):
            tbl.put(f"engram_block_{i}", i * 10)
        for i in range(0, 64, 2):
            deleted, _ = tbl.delete(f"engram_block_{i}")
            self.assertTrue(deleted)
        self.assertEqual(len(tbl), 32)
        for i in range(64):
            found, val, probes = tbl.lookup_with_probes(f"engram_block_{i}")
            if i % 2 == 0:
                self.assertFalse(found)
            else:
                self.assertTrue(found)
                self.assertEqual(val, i * 10)
            self.assertLessEqual(probes, 3)

    def test_partial_rollback_matrix_k_1_5_16_17_31_and_allocator_conservation(self) -> None:
        harness = RealModelPartialRollbackAllocatorHarnessV92(
            device=torch.device("cpu"),
            use_mock_model=True,
            max_num_pages=64,
            max_seqs=12,
            max_blocks_per_seq=8,
        )
        try:
            res = harness.run_partial_rollback_matrix(
                k_values=DEFAULT_ROLLBACK_KS,
                total_pre_tokens=48,
                shared_prefix_tokens=16,
                seed=20261292,
            )
        finally:
            harness.close()

        self.assertTrue(res["all_passed"])
        self.assertTrue(res["root_slab_untouched"])
        self.assertTrue(res["root_kv_untouched"])
        self.assertTrue(res["pool_fully_reclaimed"])

        by_k = {c["k"]: c for c in res["cases"]}
        self.assertEqual(set(by_k.keys()), {1, 5, 16, 17, 31})

        self.assertEqual(by_k[1]["boundary_kind"], "intra_page")
        self.assertEqual(by_k[5]["boundary_kind"], "intra_page")
        self.assertEqual(by_k[16]["boundary_kind"], "exact_c16_page_boundary")
        self.assertEqual(by_k[17]["boundary_kind"], "cross_page")
        self.assertEqual(by_k[31]["boundary_kind"], "cross_page")

        expected_freed = {1: 0, 5: 0, 16: 1, 17: 1, 31: 1}
        for k, case in by_k.items():
            self.assertTrue(case["passed"], f"Failed partial rollback k={k}")
            self.assertTrue(case["kv_bit_exact_restored"])
            self.assertTrue(case["lockstep_hash_matched"])
            self.assertTrue(case["allocator_conserved"])
            self.assertTrue(case["next_token_matched_after_rollback"])
            self.assertEqual(case["sl2_residual"], 0)
            self.assertEqual(case["l3_sl2_residual"], 0)
            self.assertLessEqual(case["spin4_distance"], 1e-6)
            self.assertEqual(case["actual_pages_freed"], expected_freed[k])

            before_s = case["before_snapshot"]
            after_s = case["after_snapshot"]
            self.assertEqual(
                before_s["unique_allocated_pages"] + before_s["free_pages_count"],
                before_s["allocator_pool_size"],
            )
            self.assertEqual(
                after_s["unique_allocated_pages"] + after_s["free_pages_count"],
                after_s["allocator_pool_size"],
            )
            self.assertEqual(after_s["sl2_det_violations"], 0)
            self.assertLessEqual(after_s["spin4_max_unit_norm_err"], 1e-6)
            self.assertEqual(len(after_s["slot_mapping"]), 48 - k)

    def test_cow_prefix_fork_isolation_across_shared_page_rollback(self) -> None:
        harness = RealModelPartialRollbackAllocatorHarnessV92(
            device=torch.device("cpu"),
            use_mock_model=True,
            max_num_pages=64,
            max_seqs=8,
            max_blocks_per_seq=8,
        )
        try:
            cow = harness.run_cow_prefix_fork_isolation_check(seed=20261292)
        finally:
            harness.close()

        self.assertTrue(cow["cow_isolation_ok"])
        self.assertEqual(cow["fork_sidecar_copies"], 0)
        self.assertGreaterEqual(cow["cow_copies_triggered"], 1)
        self.assertTrue(cow["root_slab_untouched"])
        self.assertTrue(cow["root_kv_untouched"])
        self.assertTrue(cow["child_b_prefix_untouched"])
        self.assertTrue(cow["child_a_kv_restored_31_bit_exact"])
        self.assertEqual(cow["child_a_sl2_residual"], 0)
        self.assertLessEqual(cow["child_a_spin4_distance"], 1e-6)
        self.assertTrue(cow["pool_fully_reclaimed"])

    def test_eval_v92_dry_run_cli_lf_sha_and_zero_user_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v92_custody_test_") as td:
            out_dir = Path(td) / "keyed_custody_rollback"
            rc = v92_cli.main(
                [
                    "--device",
                    "cpu",
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            sum_p = out_dir / "summary.json"
            led_p = out_dir / "ledger.jsonl"
            sha_p = out_dir / "ledger_sha256"
            self.assertTrue(sum_p.is_file())
            self.assertTrue(led_p.is_file())
            self.assertTrue(sha_p.is_file())

            raw_sum_bytes = sum_p.read_bytes()
            raw_led_bytes = led_p.read_bytes()
            raw_sha_bytes = sha_p.read_bytes()
            self.assertNotIn(b"\r\n", raw_sum_bytes)
            self.assertNotIn(b"\r\n", raw_led_bytes)
            self.assertNotIn(b"\r\n", raw_sha_bytes)

            raw_sum = raw_sum_bytes.decode("utf-8")
            raw_led = raw_led_bytes.decode("utf-8")
            self.assertIsNone(_LOCAL_PATH_GUARD_RE.search(raw_sum))
            self.assertIsNone(_LOCAL_PATH_GUARD_RE.search(raw_led))
            self.assertNotIn(str(Path.home()), raw_sum)
            self.assertNotIn(str(Path.home()), raw_led)

            summary = json.loads(raw_sum, parse_constant=_reject_nan)
            self.assertEqual(summary["schema"], "jufo.v92.keyed_custody_partial_rollback/1")
            self.assertEqual(summary["status"], "dry_run")
            self.assertEqual(summary["device"], "cpu")
            self.assertTrue(summary["all_invariants_ok"])
            self.assertLessEqual(summary["peak_vram_mb"], 6656.0)
            self.assertEqual(summary["ledger_path"], "ledger.jsonl")

            actual_led_sha = hashlib.sha256(raw_led_bytes).hexdigest()
            self.assertEqual(summary["ledger_sha256"], actual_led_sha)
            self.assertEqual(raw_sha_bytes.decode("utf-8").strip(), actual_led_sha)

            # Every JSONL line must parse cleanly under strict RFC-8259
            for line in raw_led.splitlines():
                if line.strip():
                    json.loads(line, parse_constant=_reject_nan)

    def test_hf_loader_error_scrubbing_and_bfloat16_kv_sha_determinism(self) -> None:
        from src.kv.keyed_engram_custody_v92 import (
            _DeterministicMockCausalLM,
            compute_kv_cache_sha256,
            crop_kv_cache_inplace,
            select_and_load_local_hf_model_v92,
        )

        bad_path = str(Path.home() / "nonexistent_v92_model_dir")
        with self.assertRaises(RuntimeError) as ctx:
            select_and_load_local_hf_model_v92(
                device=torch.device("cpu"),
                model_priority=(bad_path,),
            )
        err_msg = str(ctx.exception)
        self.assertIsNone(_LOCAL_PATH_GUARD_RE.search(err_msg))
        self.assertNotIn(str(Path.home()), err_msg)

        # Verify bfloat16 DynamicCache SHA-256 bit-exactness across crop rollback
        mock_bf16 = _DeterministicMockCausalLM(device=torch.device("cpu"), dtype=torch.bfloat16)
        inp_pref = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
        _, cache = mock_bf16.step(inp_pref, past_key_values=None)
        sha_4 = compute_kv_cache_sha256(cache, seq_len=4)
        _, cache = mock_bf16.step(torch.tensor([[50, 60, 70]], dtype=torch.long), past_key_values=cache)
        self.assertEqual(cache.get_seq_length(), 7)
        crop_kv_cache_inplace(cache, 4)
        self.assertEqual(cache.get_seq_length(), 4)
        self.assertEqual(compute_kv_cache_sha256(cache, seq_len=4), sha_4)


if __name__ == "__main__":
    unittest.main()
