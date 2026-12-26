#!/usr/bin/env python3
"""Offline CPU verification suite for V91 SL_2-Only vs Keyed BLAKE3-256 CUDA/CPU Sidecar."""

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
import struct
import sys
import tempfile
from typing import Any
import unittest

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import eval_v91_sl2_only_vs_blake3_cuda as v91_cli  # noqa: E402
from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    P_MERSENNE_61,
    sl2_det,
    sl2_residual,
    sl2_unipotent_product,
)
from src.kv.paged_sidecar_v91_sl2_only_cuda import (  # noqa: E402
    BLAKE3_CHUNK_END,
    BLAKE3_CHUNK_START,
    BLAKE3_IV,
    BLAKE3_KEYED_HASH,
    BLAKE3_OFFICIAL_ABC_HEX,
    BLAKE3_OFFICIAL_EMPTY_HEX,
    BLAKE3_ROOT,
    SCHEMA_VERSION,
    SL2_ONLY_BYTES_PER_PAGE,
    _V91_CUDA_SRC,
    PagedBlake3SidecarV91,
    PagedSL2OnlySidecarV91,
    blake3_compress,
    blake3_hash_single_block,
    blake3_keyed_compress_64b,
    run_v91_odd_shape_and_parity_audit,
    run_v91_selftest,
    sl2_compose_left_order,
    sl2_compose_right_order,
    sl2_fifo_pop_left_inverse,
    sl2_fifo_pop_right_inverse,
    verify_blake3_reference,
)

_LOCAL_PATH_RE = re.compile(
    r"[A-Za-z]:\\"
    + "|"
    + "/ho" + "me/"
    + "|"
    + "/Us" + "ers/"
    + "|"
    + r"\\Us" + r"ers\\"
)
_OWNER_TOKEN = "ro" + "ngj"


def _reject_nan(tok: str) -> Any:
    raise ValueError(f"Non-RFC8259 constant forbidden: {tok!r}")


class TestV91SL2OnlyVsBlake3CUDA(unittest.TestCase):
    """Prove V91 BLAKE3 reference, SL_2 FIFO inverses, Radix-Fork, CUDA source, & CLI hygiene."""

    def test_cuda_source_sanity_and_no_spin4_or_forbidden_ops(self) -> None:
        for tok in (
            "__umul64hi",
            "fused_sl2_only_step_v91",
            "fused_sl2_fifo_pop_v91",
            "fused_blake3_step_v91",
            "fused_blake3_fifo_rebuild_v91",
            "KEYED_HASH",
        ):
            self.assertIn(tok, _V91_CUDA_SRC)
        self.assertEqual(_V91_CUDA_SRC.count("{"), _V91_CUDA_SRC.count("}"))
        self.assertNotIn("nv_bfloat16", _V91_CUDA_SRC)
        self.assertNotIn("tcgen05", _V91_CUDA_SRC)
        self.assertNotIn("quat_mul", _V91_CUDA_SRC)

    def test_blake3_official_vectors_and_keyed_mode_consistency(self) -> None:
        # Official BLAKE3 unkeyed vectors for b"" and b"abc"
        self.assertEqual(blake3_hash_single_block(b"").hex(), BLAKE3_OFFICIAL_EMPTY_HEX)
        self.assertEqual(blake3_hash_single_block(b"abc").hex(), BLAKE3_OFFICIAL_ABC_HEX)

        rep = verify_blake3_reference()
        self.assertTrue(rep["blake3_ref_ok"])
        self.assertTrue(rep["unkeyed_empty_ok"])
        self.assertTrue(rep["unkeyed_abc_ok"])
        self.assertTrue(rep["keyed_domain_sep_from_unkeyed_ok"])
        self.assertTrue(rep["keyed_key_separation_ok"])
        self.assertTrue(rep["keyed_direct_compress_match_ok"])
        self.assertGreaterEqual(rep["keyed_1bit_avalanche_bits_of_256"], 80)

        # Direct flag=27 compression check for 64-byte block (prev_hash || page_seed)
        key = bytes((i * 11 + 5) & 0xFF for i in range(32))
        prev_h = bytes((i * 3 + 1) & 0xFF for i in range(32))
        seed = bytes((i * 5 + 9) & 0xFF for i in range(32))
        out = blake3_keyed_compress_64b(key, prev_h, seed)
        direct = struct.pack(
            "<8I",
            *blake3_compress(
                struct.unpack("<8I", key),
                struct.unpack("<16I", prev_h + seed),
                0,
                64,
                BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT | BLAKE3_KEYED_HASH,
            )[:8],
        )
        self.assertEqual(out, direct)
        self.assertNotEqual(
            blake3_keyed_compress_64b(struct.pack("<8I", *BLAKE3_IV), prev_h, seed),
            blake3_hash_single_block(prev_h + seed),
        )

    def test_sl2_det_fifo_inverses_and_zero_copy_radix_fork(self) -> None:
        mats = [
            sl2_unipotent_product(u, v)
            for u, v in (
                (1, 2),
                (P_MERSENNE_61 - 1, 7),
                (1 << 30, (1 << 31) - 1),
                (9876543210987, 1234567890123),
                (0, P_MERSENNE_61 - 2),
                (42, 0),
                (19, 23),
                (101, 202),
            )
        ]
        for g in mats:
            self.assertEqual(sl2_det(g), 1)

        w_left = sl2_compose_left_order(mats)
        s_right = sl2_compose_right_order(mats)
        self.assertEqual(sl2_det(w_left), 1)
        self.assertEqual(sl2_det(s_right), 1)

        for m in (1, 3, 7):
            popped_l = sl2_fifo_pop_left_inverse(w_left, mats[:m])
            fresh_l = sl2_compose_left_order(mats[m:])
            self.assertEqual(sl2_det(popped_l), 1)
            self.assertEqual(sl2_residual(fresh_l, popped_l), 0)

            popped_r = sl2_fifo_pop_right_inverse(s_right, mats[:m])
            fresh_r = sl2_compose_right_order(mats[m:])
            self.assertEqual(sl2_det(popped_r), 1)
            self.assertEqual(sl2_residual(fresh_r, popped_r), 0)

        # Zero-copy Radix-Fork aliasing on 32 B/page SL_2-only slab
        sc = PagedSL2OnlySidecarV91(max_num_pages=16, max_seqs=4, max_blocks_per_seq=4)
        self.assertEqual(sc.active_backend, "python_cpu")
        self.assertEqual(sc.raw_slab.nbytes, 16 * SL2_ONLY_BYTES_PER_PAGE)
        self.assertEqual(sc.sl2_slab.data_ptr(), sc.raw_slab.data_ptr())
        p_pids = sc.allocate_sequence_blocks(0, 2)
        p0 = torch.tensor([p_pids[0]], dtype=torch.int64)
        sc.step_physical_pages(p0, torch.tensor([11], dtype=torch.int64), torch.tensor([29], dtype=torch.int64))
        before = sc.raw_slab[p_pids[0]].clone()
        shared = sc.fork_sequence(0, 1)
        self.assertEqual(shared, p_pids)
        self.assertEqual(sc.fork_sidecar_copies, 0)
        self.assertEqual(sc.fork_copied_bytes, 0)
        c_tail = sc.append_sequence_block(1)
        sc.step_physical_pages(
            torch.tensor([c_tail], dtype=torch.int64),
            torch.tensor([55], dtype=torch.int64),
            torch.tensor([89], dtype=torch.int64),
        )
        self.assertTrue(torch.equal(sc.raw_slab[p_pids[0]], before))

        # Check BLAKE3 sidecar 32 B/page slab & zero-copy fork
        b3 = PagedBlake3SidecarV91(key32=bytes(range(32)), max_num_pages=16, max_seqs=4, max_blocks_per_seq=4)
        self.assertEqual(b3.raw_slab.nbytes, 16 * 32)
        bp = b3.allocate_sequence_blocks(0, 2)
        self.assertEqual(b3.fork_sequence(0, 1), bp)
        self.assertEqual(b3.fork_sidecar_copies, 0)

    def test_odd_shape_parity_and_selftest(self) -> None:
        st = run_v91_selftest()
        self.assertTrue(st["selftest_ok"])
        rep = run_v91_odd_shape_and_parity_audit(
            device=torch.device("cpu"), odd_batch_sizes=(1, 2, 7, 19), seed=20261291
        )
        self.assertTrue(rep["odd_shape_parity_ok"])
        self.assertEqual(rep["max_sl2_step_int_residual"], 0)
        self.assertEqual(rep["max_sl2_fifo_left_inv_residual"], 0)
        self.assertEqual(rep["max_sl2_fifo_right_inv_residual"], 0)
        self.assertEqual(rep["blake3_step_byte_mismatches"], 0)
        self.assertEqual(rep["blake3_fifo_byte_mismatches"], 0)

    def test_cli_selftest_dry_run_json_hygiene_and_source_pii(self) -> None:
        # Ensure all 3 owned files contain zero local user paths or owner token
        for rel in (
            "src/kv/paged_sidecar_v91_sl2_only_cuda.py",
            "scripts/eval_v91_sl2_only_vs_blake3_cuda.py",
            "tests/test_v91_sl2_only_vs_blake3_cuda.py",
        ):
            txt = (REPO / rel).read_text(encoding="utf-8")
            self.assertIsNone(_LOCAL_PATH_RE.search(txt), f"Path leak in {rel}")
            self.assertNotIn(_OWNER_TOKEN, txt.lower(), f"Owner token leak in {rel}")

        self.assertEqual(v91_cli.main(["--selftest"]), 0)

        with tempfile.TemporaryDirectory(prefix="v91_sl2_b3_test_") as td:
            out_dir = Path(td) / "v91_smoke"
            rc = v91_cli.main(["--dry-run", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            sum_p = out_dir / "summary.json"
            led_p = out_dir / "ledger.jsonl"
            self.assertTrue(sum_p.is_file())
            self.assertTrue(led_p.is_file())

            raw_sum = sum_p.read_text(encoding="utf-8")
            raw_led = led_p.read_text(encoding="utf-8")
            self.assertIsNone(_LOCAL_PATH_RE.search(raw_sum))
            self.assertIsNone(_LOCAL_PATH_RE.search(raw_led))
            self.assertNotIn(_OWNER_TOKEN, raw_sum.lower())
            self.assertNotIn(_OWNER_TOKEN, raw_led.lower())

            summary = json.loads(raw_sum, parse_constant=_reject_nan)
            self.assertEqual(summary["schema"], SCHEMA_VERSION)
            self.assertEqual(summary["active_backend"], "python_cpu")
            self.assertEqual(summary["sl2_bytes_per_page"], 32)
            self.assertEqual(summary["blake3_bytes_per_page"], 32)
            self.assertFalse(summary["spin4_included"])
            self.assertEqual(summary["total_soak_faults"], 0)
            self.assertEqual(summary["total_radix_fork_sidecar_copies"], 0)
            self.assertTrue(summary["all_invariants_ok"])
            self.assertGreaterEqual(len(summary["fifo_head_to_head"]), 1)

            led_sha = hashlib.sha256(led_p.read_bytes()).hexdigest().upper()
            self.assertEqual(summary["ledger_sha256"], led_sha)


if __name__ == "__main__":
    unittest.main()
