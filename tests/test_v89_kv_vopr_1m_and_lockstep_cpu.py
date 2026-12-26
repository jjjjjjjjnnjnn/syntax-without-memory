#!/usr/bin/env python3
"""Unit tests for V89 Track 4A (Rust 1M-seed SL_2 swarm DST) & Track 4B (Earley/DFA lockstep)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.eval_v89_earley_dfa_lockstep_cpu import run_earley_dfa_lockstep_bench
from scripts.eval_v89_kv_vopr_1m_swarm_cpu import (
    cross_verify_rust_vs_python,
    ensure_rust_binary,
    run_v89_kv_vopr_1m_swarm,
)
from src.kv.holonomy_custody_v87_sl2_spin4 import (
    KeyedSL2CustodyV87,
    P_MERSENNE_61,
    SL2_EYE,
    SPIN4_EYE,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
)
from src.kv.holonomy_custody_v89_lockstep import (
    AtomicEarleyKVLockstepV89,
    CanonicalCustodyFrame,
    L2_SYNTAX_FORCED,
    L3_SEMANTIC_PAYLOAD,
    SPIN4_LOCKSTEP_TOL,
    repair_page_backward,
)
from src.kv.statetier_v85_lie_bridge import CustodyEvent


def _assert_no_local_paths(test_case: unittest.TestCase, text: str) -> None:
    lowered = text.lower()
    for bad in ("c:" + "\\users\\", "c:" + "/users/", "/home/", "\\users\\"):
        test_case.assertNotIn(bad, lowered, f"Forbidden local path fragment {bad!r} found")


class TestV89KvVopr1MAndLockstepCPU(unittest.TestCase):
    def test_rust_binary_cross_verifies_v87_python_bit_for_bit(self) -> None:
        rust_bin, status = ensure_rust_binary()
        self.assertIsNotNone(rust_bin, f"Rust binary missing ({status})")
        assert rust_bin is not None
        self.assertTrue(rust_bin.exists(), f"Rust binary missing at path ({status})")

        cv = cross_verify_rust_vs_python(rust_bin, n_transitions=500, seed=20261215)
        self.assertEqual(cv["integer_mismatches"], 0)
        self.assertTrue(cv["bit_for_bit_parity_verified"])
        self.assertEqual(cv["n_random_transitions"], 500)
        self.assertGreaterEqual(cv["n_repair_benign_verified"], 200)
        self.assertGreaterEqual(cv["n_repair_corrupt_rejected"], 200)

    def test_rust_swarm_dst_dry_run_determinism_w1_w4_w8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "kv_vopr_dry"
            summary = run_v89_kv_vopr_1m_swarm(out_dir=out_dir, dry_run=True)
            self.assertTrue(summary["all_gates_passed"])
            self.assertEqual(summary["status"], "pass_zero_faults")
            self.assertEqual(summary["safety_faults"], 0)
            self.assertEqual(summary["silent_corruptions"], 0)
            self.assertEqual(summary["max_sl2_int_residual"], 0)
            self.assertEqual(summary["benign_false_rejects"], 0)
            self.assertEqual(summary["benign_frr"], 0.0)
            self.assertEqual(summary["corrupted_repair_rejection_rate"], 1.0)
            self.assertTrue(summary["determinism_w1_w4_w8"]["bit_identical_across_w1_w4_w8"])
            self.assertEqual(
                summary["cross_verification_rust_vs_v87_python"]["integer_mismatches"], 0
            )

            buggify = summary["buggify_triggers"]
            self.assertGreater(buggify["c_eq_1_pages"], 0)
            self.assertGreater(buggify["k_eq_t_full_rollbacks"], 0)
            self.assertGreater(buggify["mid_fork_key_rotations"], 0)
            self.assertGreater(buggify["nvme_torn_writes"], 0)
            self.assertEqual(buggify["nvme_torn_writes"], buggify["nvme_torn_writes_caught"])
            self.assertGreater(buggify["multi_bit_flips"], 0)
            self.assertEqual(buggify["multi_bit_flips"], buggify["multi_bit_flips_caught"])

            sum_text = (out_dir / "summary.json").read_text(encoding="utf-8")
            led_text = (out_dir / "ledger.jsonl").read_text(encoding="utf-8")
            _assert_no_local_paths(self, sum_text)
            _assert_no_local_paths(self, led_text)
            json.loads(sum_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    def test_repair_page_backward_exact_and_fail_closed(self) -> None:
        eng = KeyedSL2CustodyV87(session_key=b"v89_repair_unit_test_key")
        pages = []
        prefixes = [SL2_EYE]
        acc = SL2_EYE
        for p in range(6):
            evs = [
                CustodyEvent(
                    role="kv_tok",
                    norm_val=f"p{p}_t{t}",
                    turn_pos=0,
                    page_id=p,
                    tok_pos=p * 2 + t,
                )
                for t in range(2)
            ]
            h_p = eng.compose(evs)
            acc = sl2_mul(h_p, acc)
            pages.append(h_p)
            prefixes.append(acc)

        p_end = prefixes[-1]
        for j in (0, 2, 5):
            res = repair_page_backward(p_end, prefixes[j], pages[j + 1 :], cold_candidate=pages[j])
            self.assertTrue(res.verified)
            self.assertEqual(res.residual, 0)
            self.assertEqual(sl2_residual(pages[j], res.expected_page_h), 0)

            hdr = sl2_pack_bytes(pages[j])
            res_b = repair_page_backward(p_end, prefixes[j], pages[j + 1 :], cold_header_bytes=hdr)
            self.assertTrue(res_b.verified)
            self.assertEqual(res_b.residual, 0)

            bad_1 = bytearray(hdr)
            bad_1[3] ^= 0x04
            with self.assertRaises(ValueError):
                repair_page_backward(
                    p_end, prefixes[j], pages[j + 1 :], cold_header_bytes=bytes(bad_1)
                )

            torn = bytearray(hdr)
            torn[16:] = b"\x00" * 16
            with self.assertRaises(ValueError):
                repair_page_backward(
                    p_end, prefixes[j], pages[j + 1 :], cold_header_bytes=bytes(torn)
                )

            other_j = (j + 1) % len(pages)
            with self.assertRaises(ValueError):
                repair_page_backward(
                    p_end, prefixes[j], pages[j + 1 :], cold_candidate=pages[other_j]
                )

            oob = (P_MERSENNE_61, pages[j][1], pages[j][2], pages[j][3])
            with self.assertRaises(ValueError):
                repair_page_backward(p_end, prefixes[j], pages[j + 1 :], cold_candidate=oob)

    def test_earley_dfa_lockstep_atomic_rollback_and_adversarial_detection(self) -> None:
        lk = AtomicEarleyKVLockstepV89(
            session_key=struct.pack("<QQ", 20261215, 42), page_size_c=4
        )

        lk.fast_forward_syntax([(100, "{")], turn_pos=0)
        lk.push_token(200, '"amount"', provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=0)
        lk.fast_forward_syntax([(102, ":")], turn_pos=0)
        lk.push_token(300, "42500", provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=0)
        cp_before_close = lk.current_checkpoint
        self.assertFalse(cp_before_close.eos_boundary_flag)

        lk.fast_forward_syntax([(103, "}"), (104, "<EOS>")], turn_pos=0)
        self.assertTrue(lk.parser.eos_boundary_flag)
        self.assertTrue(lk.verify_observed_sequence(lk.frames).ok)

        # Roll back across EOS + '}' boundary (eliminates llguidance #450 off-by-one drift)
        restored_cp, sp4_err = lk.atomic_rollback(2)
        self.assertEqual(restored_cp.lockstep_hash, cp_before_close.lockstep_hash)
        self.assertFalse(lk.parser.eos_boundary_flag)
        self.assertEqual(lk.parser.checkpoint_id, cp_before_close.parser_checkpoint_id)
        self.assertLess(sp4_err, SPIN4_LOCKSTEP_TOL)
        self.assertTrue(lk.verify_observed_sequence(lk.frames).ok)

        # Adversarial 1: Silent L3 eviction masked by L2_SYNTAX_FORCED replacement
        frames = list(lk.frames)
        l3_idx = next(
            i for i, f in enumerate(frames) if f.provenance_tier == L3_SEMANTIC_PAYLOAD
        )
        masked = list(frames)
        orig = masked[l3_idx]
        masked[l3_idx] = CanonicalCustodyFrame(
            step_idx=orig.step_idx,
            token_id=101,
            token_text=",",
            provenance_tier=L2_SYNTAX_FORCED,
            grammar_parser_checkpoint_id=orig.grammar_parser_checkpoint_id,
            eos_boundary_flag=orig.eos_boundary_flag,
            page_id=orig.page_id,
            turn_pos=orig.turn_pos,
        )
        evict_chk = lk.verify_observed_sequence(masked)
        self.assertFalse(evict_chk.ok)
        self.assertGreater(evict_chk.l3_sl2_residual, 0)

        # Adversarial 2: Order swap
        swapped = list(frames)
        swapped[1], swapped[3] = swapped[3], swapped[1]
        self.assertFalse(lk.verify_observed_sequence(swapped).ok)

        # Adversarial 3: Injected llguidance #450 EOS drift
        eos_chk = lk.verify_observed_sequence(frames, observed_eos_boundary_flag=True)
        self.assertFalse(eos_chk.ok)
        self.assertFalse(eos_chk.eos_flag_matched)

        # Adversarial 4: Injected fast-forward parser checkpoint desync
        ff_chk = lk.verify_observed_sequence(
            frames, observed_parser_checkpoint_id="DEADBEEF00000000"
        )
        self.assertFalse(ff_chk.ok)
        self.assertFalse(ff_chk.parser_cp_matched)

        # Full rollback k=T returns to exact genesis identity
        genesis_cp, gen_err = lk.atomic_rollback(lk.step_count)
        self.assertEqual(genesis_cp.step_t, 0)
        self.assertEqual(lk.sl2_state, SL2_EYE)
        self.assertEqual(lk.l3_sl2_state, SL2_EYE)
        self.assertLess(gen_err, SPIN4_LOCKSTEP_TOL)

    def test_earley_dfa_lockstep_eval_worker_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = run_earley_dfa_lockstep_bench(
                traces=200, block_size=50, workers=1, out_dir=root / "w1"
            )
            s2 = run_earley_dfa_lockstep_bench(
                traces=200, block_size=50, workers=2, out_dir=root / "w2"
            )
            self.assertTrue(s1["all_gates_passed"])
            self.assertTrue(s2["all_gates_passed"])
            self.assertEqual(s1["grammar_kv_desyncs"], 0)
            self.assertEqual(s1["adversarial_catch_rate"], 1.0)
            self.assertEqual(s1["benign_frr"], 0.0)
            self.assertEqual(s1["ledger_sha256"], s2["ledger_sha256"])
            _assert_no_local_paths(self, (root / "w1" / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
