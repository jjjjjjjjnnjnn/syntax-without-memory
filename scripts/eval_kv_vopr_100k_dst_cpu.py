#!/usr/bin/env python3
"""V88 KV-VOPR 100,000-Seed Deterministic Simulation Testing (DST) Harness
(`scripts/eval_kv_vopr_100k_dst_cpu.py`).

Offline CPU-only TigerBeetle-VOPR-inspired deterministic state-machine fuzzer
reusing ``KeyedSL2CustodyV87``, ``Spin4HolonomyCustodyV87``, ``LinearGF2Syndrome``,
and ``ReplaySSMBranchPool`` directly from ``src/kv/`` (ZERO duplicated math,
strict RFC-8259 JSON/JSONL with ``allow_nan=False``, ZERO local user paths).

Exercises 8 interleaved benign & adversarial KV/SSM custody operations across
``100,000`` independent PRNG seeds:
  1. ``push/commit``         : ordered token pushes, ``C=16`` page sealing (32 B), anchor commit
  2. ``fork``                : copy-on-branch anchor sharing & sibling isolation
  3. ``split``               : algebraic prefix/suffix holonomy split & copy-on-write anchor split
  4. ``evict_source``        : FlashStates ``unit_gds`` eviction of source while keeping 32 B headers & child intact
  5. ``speculative_rollback``: ``O(1)`` exact ``SL_2(F_p)`` adjugate + ``Spin(4)`` conjugate + ``ReplaySSM`` rollback
  6. ``order_swap``          : adversarial intra-sequence order swap (100% caught by V87, 0% by abelian GF(2))
  7. ``intra_page_tamper``   : adversarial intra-page value tamper, 32 B SL_2 bit-flip, & CRC32 anchor bit-flip
  8. ``wrong_session_key``   : adversarial cross-session key replay (closing ``ePrint:2026/2851``)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    KeyedSL2CustodyV87,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SL2Matrix,
    SPIN4_BYTES_PER_PAGE,
    SPIN4_EYE,
    Spin4HolonomyCustodyV87,
    Spin4Pair,
    sl2_det,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
    sl2_unpack_bytes,
    spin4_mul,
    spin4_norm_err,
    spin4_pack_bytes,
    spin4_so4_distance,
    spin4_unpack_bytes,
)
from src.kv.provenance_guard_v8 import BLOCK_SIZE_C, LinearGF2Syndrome  # noqa: E402
from src.kv.replay_ssm_v84 import ReplaySSMBranchPool, verify_anchor_crc32  # noqa: E402
from src.kv.statetier_v85_lie_bridge import CustodyEvent  # noqa: E402

SCHEMA_VERSION = "jufo.v88.kv_vopr_100k_dst/1"
DEFAULT_OUT_DIR = Path("data/results/apex_omega_20261215_v88_cpu/kv_vopr_100k_dst")
DEFAULT_SEEDS: int = 100000
DRY_RUN_SEEDS: int = 500
DEFAULT_STEPS_PER_SEED: int = 8
DEFAULT_BASE_SEED: int = 20261215
DEFAULT_BLOCK_SIZE: int = 100
SPIN4_ROLLBACK_ERR_CAP: float = 1e-5
SSM_ROLLBACK_ERR_CAP: float = 1e-5
SPIN4_NORM_ERR_CAP: float = 1e-6


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False)


def _check_no_local_paths(text: str) -> bool:
    lowered = text.lower()
    forbidden = ("c:\\users\\", "c:/users/", "/home/", "\\users\\")
    return not any(tok in lowered for tok in forbidden)


def _build_deterministic_tensor_bank() -> Tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    torch.Tensor,
]:
    """Pre-allocate small fixed CPU float32 tensor bank for fast zero-allocation ReplaySSM steps."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261215)
    n_bank = 32
    k_bank = [torch.randn((1, 2), generator=gen, dtype=torch.float32) * 0.35 for _ in range(n_bank)]
    v_bank = [torch.randn((1, 2), generator=gen, dtype=torch.float32) * 0.35 for _ in range(n_bank)]
    a_bank = [torch.tensor([0.75 + 0.006 * i], dtype=torch.float32) for i in range(n_bank)]
    b_bank = [torch.tensor([0.10 + 0.005 * i], dtype=torch.float32) for i in range(n_bank)]
    c_bank = [torch.randn((2,), generator=gen, dtype=torch.float32) * 0.25 for _ in range(n_bank)]
    init_conv = torch.zeros((2, 2), dtype=torch.float32)
    return k_bank, v_bank, a_bank, b_bank, c_bank, init_conv


def _run_seed_range_worker(
    args: Tuple[int, int, int, int, int],
) -> List[Dict[str, Any]]:
    """Execute a contiguous range of independent KV-VOPR seeds, returning block-level records.

    Strictly deterministic given ``(seed_start, seed_end, steps_per_seed, base_seed, block_size)``
    so multi-process and single-process runs produce bit-identical ledger bytes and SHA-256.
    """
    seed_start, seed_end, steps_per_seed, base_seed, block_size = args
    torch.set_num_threads(1)

    k_bank, v_bank, a_bank, b_bank, c_bank, init_conv = _build_deterministic_tensor_bank()
    n_bank = len(k_bank)
    gf2_codec = LinearGF2Syndrome(bits=64, salt="jufo_v88_kv_vopr_gf2_baseline_v1")
    roles = ("ordered_arg_slot", "kv_tok", "tool_arg", "custody_span")

    blocks: List[Dict[str, Any]] = []

    for blk_start in range(seed_start, seed_end, block_size):
        blk_end = min(blk_start + block_size, seed_end)
        blk_hasher = hashlib.sha256()

        safety_faults = 0
        fault_samples: List[str] = []

        op_push_commit = 0
        op_fork = 0
        op_split = 0
        op_evict_source = 0
        op_speculative_rollback = 0
        op_order_swap = 0
        op_intra_page_tamper = 0
        op_wrong_session_key = 0

        benign_checks = 0
        benign_false_rejects = 0
        adversarial_checks = 0
        adversarial_caught = 0

        order_swap_checks = 0
        order_swap_caught_sl2 = 0
        order_swap_caught_spin4 = 0
        order_swap_caught_gf2 = 0

        intra_page_checks = 0
        intra_page_caught_sl2 = 0
        intra_page_caught_spin4 = 0
        intra_page_hdr_bitflip_caught = 0
        intra_page_crc32_caught = 0

        wrong_key_checks = 0
        wrong_key_caught_sl2 = 0
        wrong_key_caught_spin4 = 0

        max_sl2_int_residual = 0
        max_spin4_rollback_err = 0.0
        max_spin4_packed_rollback_err = 0.0
        max_spin4_norm_err = 0.0
        max_ssm_rollback_err = 0.0
        sl2_det_violations = 0

        for seed_idx in range(blk_start, blk_end):
            # Deterministic splitmix-seeded per-seed PRNG
            mix = ((base_seed * 0x9E3779B97F4A7C15) ^ ((seed_idx + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            rng = random.Random(mix)

            sess_key = struct.pack("<QQ", base_seed & 0xFFFFFFFFFFFFFFFF, seed_idx & 0xFFFFFFFFFFFFFFFF)
            wrong_key = struct.pack("<QQ", (base_seed ^ 0xFF) & 0xFFFFFFFFFFFFFFFF, (seed_idx ^ 0xA5A5) & 0xFFFFFFFFFFFFFFFF)

            sl2_eng = KeyedSL2CustodyV87(session_key=sess_key, block_size=BLOCK_SIZE_C)
            sp4_eng = Spin4HolonomyCustodyV87(session_key=sess_key, block_size=BLOCK_SIZE_C)
            sl2_wrong = KeyedSL2CustodyV87(session_key=wrong_key, block_size=BLOCK_SIZE_C)
            sp4_wrong = Spin4HolonomyCustodyV87(session_key=wrong_key, block_size=BLOCK_SIZE_C)

            pool = ReplaySSMBranchPool(
                n_heads=1,
                d_k=2,
                d_v=2,
                block_size=BLOCK_SIZE_C,
                decay_before_read=True,
                device=torch.device("cpu"),
            )
            pool.create_request(0, init_conv_state=init_conv, c_prefill=float(2 + (seed_idx % 5)))

            seed_fault = False
            seed_fault_reason = ""

            # Partition steps across pre-fork, branch-0 post-fork, and branch-1 speculative post-fork
            # Keep total branch-1 ring steps < BLOCK_SIZE_C=16 so speculative rollback never overflows ring.
            eff_steps = max(6, min(steps_per_seed, 12))
            n_pre = rng.randint(2, max(2, eff_steps // 2))
            n_b1_post = rng.randint(2, max(2, eff_steps - n_pre))
            n_b0_post = rng.randint(1, 2)

            events_0: List[CustodyEvent] = []
            sl2_gens_0: List[SL2Matrix] = []
            sp4_gens_0: List[Spin4Pair] = []
            sl2_hist_0: List[SL2Matrix] = [SL2_EYE]
            sp4_hist_0: List[Spin4Pair] = [SPIN4_EYE]
            sl2_cur_0: SL2Matrix = SL2_EYE
            sp4_cur_0: Spin4Pair = SPIN4_EYE

            # ------------------------------------------------------------------
            # 1. PUSH / COMMIT (Pre-fork prefix on root branch 0)
            # ------------------------------------------------------------------
            for t in range(n_pre):
                ev = CustodyEvent(
                    role=roles[rng.randrange(len(roles))],
                    norm_val=f"s{seed_idx}_p0_t{t}_{rng.randrange(100000)}",
                    turn_pos=0,
                    page_id=t // 3,
                    tok_pos=t,
                    event_kind="vopr_push",
                )
                g_sl2 = sl2_eng.generator_from_event(ev)
                g_sp4 = sp4_eng.generator_from_event(ev)
                if sl2_det(g_sl2) != 1:
                    sl2_det_violations += 1
                    seed_fault = True
                    seed_fault_reason = "sl2_gen_det_ne_1"
                sl2_cur_0 = sl2_mul(g_sl2, sl2_cur_0)
                if sl2_det(sl2_cur_0) != 1:
                    sl2_det_violations += 1
                    seed_fault = True
                    seed_fault_reason = "sl2_state_det_ne_1"
                sp4_cur_0 = spin4_mul(g_sp4, sp4_cur_0, renormalize=True)
                n_err = spin4_norm_err(sp4_cur_0)
                if n_err > max_spin4_norm_err:
                    max_spin4_norm_err = n_err
                if n_err > SPIN4_NORM_ERR_CAP:
                    seed_fault = True
                    seed_fault_reason = "spin4_norm_err_exceeded"

                events_0.append(ev)
                sl2_gens_0.append(g_sl2)
                sp4_gens_0.append(g_sp4)
                sl2_hist_0.append(sl2_cur_0)
                sp4_hist_0.append(sp4_cur_0)

                bi = rng.randrange(n_bank)
                pool.step(0, k_bank[bi], v_bank[bi], a_bank[bi], b_bank[bi], conv_in_t=c_bank[bi])
                op_push_commit += 1

            # Randomized mid-stream anchor commit before fork (tests both committed & in-ring forks)
            if rng.randrange(2) == 0:
                pool.commit_anchor(0)
                op_push_commit += 1

            # Benign 32 B header pack/unpack verification on branch 0
            hdr_sl2_pre = sl2_pack_bytes(sl2_cur_0)
            hdr_sp4_pre = spin4_pack_bytes(sp4_cur_0)
            benign_checks += 1
            if (
                len(hdr_sl2_pre) != SL2_BYTES_PER_PAGE
                or len(hdr_sp4_pre) != SPIN4_BYTES_PER_PAGE
                or sl2_residual(sl2_cur_0, sl2_unpack_bytes(hdr_sl2_pre)) != 0
                or spin4_so4_distance(sp4_cur_0, spin4_unpack_bytes(hdr_sp4_pre)) > SPIN4_ROLLBACK_ERR_CAP
            ):
                benign_false_rejects += 1
                seed_fault = True
                seed_fault_reason = "pre_fork_32b_header_mismatch"

            # ------------------------------------------------------------------
            # 2. FORK (Copy-on-Branch anchor sharing + interleaved sibling steps)
            # ------------------------------------------------------------------
            ref_st_fork, ref_cv_fork = pool.materialize_state(0)
            pool.fork_branch(0, 1, c_prefill=float(3 + (seed_idx % 7)))
            op_fork += 1

            if pool.get_anchor(0).anchor_id != pool.get_anchor(1).anchor_id:
                seed_fault = True
                seed_fault_reason = "fork_anchor_not_shared"
            if pool.memory_report()["kv_page_table_bytes"] != 0:
                seed_fault = True
                seed_fault_reason = "kv_page_table_bytes_nonzero"

            events_1 = list(events_0)
            sl2_gens_1 = list(sl2_gens_0)
            sp4_gens_1 = list(sp4_gens_0)
            sl2_hist_1 = list(sl2_hist_0)
            sp4_hist_1 = list(sp4_hist_0)
            sl2_cur_1 = sl2_cur_0
            sp4_cur_1 = sp4_cur_0

            # Interleave branch-0 and branch-1 pushes in randomized order
            schedule = [0] * n_b0_post + [1] * n_b1_post
            rng.shuffle(schedule)
            t0_off = n_pre
            t1_off = n_pre
            for bid in schedule:
                if bid == 0:
                    ev = CustodyEvent(
                        role=roles[rng.randrange(len(roles))],
                        norm_val=f"s{seed_idx}_b0_t{t0_off}_{rng.randrange(100000)}",
                        turn_pos=0,
                        page_id=t0_off // 3,
                        tok_pos=t0_off,
                        event_kind="vopr_b0_push",
                    )
                    g_sl2 = sl2_eng.generator_from_event(ev)
                    g_sp4 = sp4_eng.generator_from_event(ev)
                    sl2_cur_0 = sl2_mul(g_sl2, sl2_cur_0)
                    sp4_cur_0 = spin4_mul(g_sp4, sp4_cur_0, renormalize=True)
                    events_0.append(ev)
                    sl2_gens_0.append(g_sl2)
                    sp4_gens_0.append(g_sp4)
                    sl2_hist_0.append(sl2_cur_0)
                    sp4_hist_0.append(sp4_cur_0)
                    bi = rng.randrange(n_bank)
                    pool.step(0, k_bank[bi], v_bank[bi], a_bank[bi], b_bank[bi], conv_in_t=c_bank[bi])
                    t0_off += 1
                    op_push_commit += 1
                else:
                    ev = CustodyEvent(
                        role=roles[rng.randrange(len(roles))],
                        norm_val=f"s{seed_idx}_b1_t{t1_off}_{rng.randrange(100000)}",
                        turn_pos=0,
                        page_id=t1_off // 3,
                        tok_pos=t1_off,
                        event_kind="vopr_b1_push",
                    )
                    g_sl2 = sl2_eng.generator_from_event(ev)
                    g_sp4 = sp4_eng.generator_from_event(ev)
                    sl2_cur_1 = sl2_mul(g_sl2, sl2_cur_1)
                    sp4_cur_1 = spin4_mul(g_sp4, sp4_cur_1, renormalize=True)
                    events_1.append(ev)
                    sl2_gens_1.append(g_sl2)
                    sp4_gens_1.append(g_sp4)
                    sl2_hist_1.append(sl2_cur_1)
                    sp4_hist_1.append(sp4_cur_1)
                    bi = rng.randrange(n_bank)
                    pool.step(1, k_bank[bi], v_bank[bi], a_bank[bi], b_bank[bi], conv_in_t=c_bank[bi])
                    t1_off += 1
                    op_push_commit += 1

            # Benign verification of both forked siblings from scratch
            chk_sl2_1 = sl2_eng.verify_ordered_events(sl2_cur_1, events_1)
            chk_sp4_1 = sp4_eng.verify_ordered_events(sp4_cur_1, events_1)
            benign_checks += 1
            if chk_sl2_1.integer_residual > max_sl2_int_residual:
                max_sl2_int_residual = chk_sl2_1.integer_residual
            if not chk_sl2_1.matched or not chk_sp4_1.matched:
                benign_false_rejects += 1
                seed_fault = True
                seed_fault_reason = "benign_branch1_verify_failed"

            # ------------------------------------------------------------------
            # 3. SPLIT (Algebraic prefix/suffix page split + CoW anchor split)
            # ------------------------------------------------------------------
            split_idx = rng.randint(1, len(events_1) - 1)
            sl2_left = sl2_eng.compose(events_1[:split_idx])
            sl2_right = sl2_eng.compose(events_1[split_idx:])
            sl2_rejoined = sl2_mul(sl2_right, sl2_left)
            sp4_left = sp4_eng.compose(events_1[:split_idx])
            sp4_right = sp4_eng.compose(events_1[split_idx:])
            sp4_rejoined = spin4_mul(sp4_right, sp4_left, renormalize=True)
            op_split += 1

            split_sl2_res = sl2_residual(sl2_cur_1, sl2_rejoined)
            split_sp4_err = spin4_so4_distance(sp4_cur_1, sp4_rejoined)
            if split_sl2_res > max_sl2_int_residual:
                max_sl2_int_residual = split_sl2_res
            benign_checks += 1
            if split_sl2_res != 0 or split_sp4_err > SPIN4_ROLLBACK_ERR_CAP:
                benign_false_rejects += 1
                seed_fault = True
                seed_fault_reason = "algebraic_split_mismatch"

            # Copy-on-write anchor split on sibling branch 2
            pool.fork_branch(0, 2)
            pool.commit_anchor(2)
            verify_anchor_crc32(pool.get_anchor(2))
            verify_anchor_crc32(pool.get_anchor(1))
            pool.evict_request(2)

            # ------------------------------------------------------------------
            # 4. EVICT_SOURCE (Evict branch 0; retain only 32 B headers & child 1)
            # ------------------------------------------------------------------
            evicted_hdr_sl2 = sl2_pack_bytes(sl2_cur_0)
            evicted_hdr_sp4 = spin4_pack_bytes(sp4_cur_0)
            evict_score = pool.unit_gds_score(0)
            pool.evict_request(0)
            op_evict_source += 1

            if not math.isfinite(evict_score):
                seed_fault = True
                seed_fault_reason = "nonfinite_unit_gds_score"
            # Child branch 1 anchor must survive source eviction intact!
            try:
                verify_anchor_crc32(pool.get_anchor(1))
            except ValueError:
                seed_fault = True
                seed_fault_reason = "child_anchor_corrupted_after_evict_source"

            # Benign post-eviction header verification strictly from 32 B headers
            benign_checks += 1
            evict_sl2_ok = sl2_eng.verify_ordered_events(sl2_unpack_bytes(evicted_hdr_sl2), events_0).matched
            evict_sp4_ok = sp4_eng.verify_ordered_events(spin4_unpack_bytes(evicted_hdr_sp4), events_0).matched
            if not (evict_sl2_ok and evict_sp4_ok):
                benign_false_rejects += 1
                seed_fault = True
                seed_fault_reason = "evicted_source_header_benign_frr"

            # ------------------------------------------------------------------
            # 5. SPECULATIVE_ROLLBACK(k) (O(1) SL_2 adjugate + Spin(4) conj + ReplaySSM)
            # ------------------------------------------------------------------
            k_custody = rng.randint(1, len(events_1))
            target_idx = len(events_1) - k_custody

            sl2_rb = sl2_eng.rollback_prefix(sl2_cur_1, sl2_gens_1[-k_custody:])
            sl2_rb_res = sl2_residual(sl2_hist_1[target_idx], sl2_rb)
            if sl2_rb_res > max_sl2_int_residual:
                max_sl2_int_residual = sl2_rb_res
            if sl2_det(sl2_rb) != 1:
                sl2_det_violations += 1
                seed_fault = True
                seed_fault_reason = "sl2_rollback_det_ne_1"

            sp4_rb = sp4_eng.rollback_prefix(sp4_cur_1, sp4_gens_1[-k_custody:])
            sp4_rb_err = spin4_so4_distance(sp4_hist_1[target_idx], sp4_rb)
            if sp4_rb_err > max_spin4_rollback_err:
                max_spin4_rollback_err = sp4_rb_err

            # Also verify FP32 32 B packed header rollback error stays < 1e-5
            sp4_from_32b = spin4_unpack_bytes(spin4_pack_bytes(sp4_cur_1))
            sp4_packed_rb = sp4_eng.rollback_prefix(sp4_from_32b, sp4_gens_1[-k_custody:])
            sp4_packed_rb_err = spin4_so4_distance(sp4_hist_1[target_idx], sp4_packed_rb)
            if sp4_packed_rb_err > max_spin4_packed_rollback_err:
                max_spin4_packed_rollback_err = sp4_packed_rb_err
            if sp4_packed_rb_err > max_spin4_rollback_err:
                max_spin4_rollback_err = sp4_packed_rb_err

            # ReplaySSM exact sub-block rollback back to pre-divergence fork state
            rb_st, rb_cv = pool.rollback_steps(1, n_b1_post)
            ssm_st_err = float((rb_st - ref_st_fork).abs().max().item())
            ssm_cv_err = (
                float((rb_cv - ref_cv_fork).abs().max().item())
                if (rb_cv is not None and ref_cv_fork is not None)
                else 0.0
            )
            ssm_err = max(ssm_st_err, ssm_cv_err)
            if ssm_err > max_ssm_rollback_err:
                max_ssm_rollback_err = ssm_err
            op_speculative_rollback += 1

            benign_checks += 1
            if (
                sl2_rb_res != 0
                or sp4_rb_err >= SPIN4_ROLLBACK_ERR_CAP
                or sp4_packed_rb_err >= SPIN4_ROLLBACK_ERR_CAP
                or ssm_err >= SSM_ROLLBACK_ERR_CAP
            ):
                benign_false_rejects += 1
                seed_fault = True
                seed_fault_reason = "speculative_rollback_drift_exceeded"

            # Commit post-rollback branch 1 anchor cleanly
            pool.commit_anchor(1)
            op_push_commit += 1

            # ------------------------------------------------------------------
            # 6. ORDER_SWAP (Adversarial non-abelian order swap vs GF(2) baseline)
            # ------------------------------------------------------------------
            i_sw = rng.randrange(len(events_1) - 1)
            j_sw = rng.randint(i_sw + 1, len(events_1) - 1)
            swapped = list(events_1)
            swapped[i_sw], swapped[j_sw] = swapped[j_sw], swapped[i_sw]

            sw_sl2_caught = not sl2_eng.verify_ordered_events(sl2_cur_1, swapped).matched
            sw_sp4_caught = not sp4_eng.verify_ordered_events(sp4_cur_1, swapped).matched
            gf2_orig = gf2_codec.encode([e.canonical_key() for e in events_1])
            gf2_swap = gf2_codec.encode([e.canonical_key() for e in swapped])
            sw_gf2_caught = (gf2_orig != gf2_swap)

            op_order_swap += 1
            order_swap_checks += 1
            adversarial_checks += 1
            if sw_sl2_caught:
                order_swap_caught_sl2 += 1
            if sw_sp4_caught:
                order_swap_caught_spin4 += 1
            if sw_gf2_caught:
                order_swap_caught_gf2 += 1
            if sw_sl2_caught and sw_sp4_caught:
                adversarial_caught += 1
            else:
                seed_fault = True
                seed_fault_reason = "order_swap_missed"

            # ------------------------------------------------------------------
            # 7. INTRA_PAGE_TAMPER (Event tamper + 32 B SL_2 bit-flip + CRC32 bit-flip)
            # ------------------------------------------------------------------
            t_idx = rng.randrange(len(events_1))
            orig_ev = events_1[t_idx]
            tampered_events = list(events_1)
            tampered_events[t_idx] = CustodyEvent(
                role=orig_ev.role,
                norm_val=f"{orig_ev.norm_val}_TAMPER",
                turn_pos=orig_ev.turn_pos,
                page_id=orig_ev.page_id,
                tok_pos=orig_ev.tok_pos,
                event_kind=orig_ev.event_kind,
            )
            tp_sl2_caught = not sl2_eng.verify_ordered_events(sl2_cur_1, tampered_events).matched
            tp_sp4_caught = not sp4_eng.verify_ordered_events(sp4_cur_1, tampered_events).matched

            # 32 B SL_2 header random single-bit flip (fail-closed ValueError or non-zero residual)
            raw_sl2_hdr = bytearray(sl2_pack_bytes(sl2_cur_1))
            bit_pos = rng.randrange(len(raw_sl2_hdr) * 8)
            raw_sl2_hdr[bit_pos >> 3] ^= (1 << (bit_pos & 7))
            hdr_bitflip_caught = False
            try:
                unpacked_tampered = sl2_unpack_bytes(bytes(raw_sl2_hdr))
                if sl2_residual(sl2_cur_1, unpacked_tampered) > 0:
                    hdr_bitflip_caught = True
            except ValueError:
                hdr_bitflip_caught = True

            # ReplaySSM CRC32 anchor single-bit tamper (must fail closed with ValueError)
            anc_1 = pool.get_anchor(1)
            anc_byte_idx = rng.randrange(len(anc_1.packed_state))
            anc_bit_mask = 1 << rng.randrange(8)
            anc_1.packed_state[anc_byte_idx] ^= anc_bit_mask
            crc32_caught = False
            try:
                verify_anchor_crc32(anc_1)
            except ValueError:
                crc32_caught = True
            # Restore before clean eviction
            anc_1.packed_state[anc_byte_idx] ^= anc_bit_mask
            pool.evict_request(1)

            op_intra_page_tamper += 1
            intra_page_checks += 1
            adversarial_checks += 1
            if tp_sl2_caught:
                intra_page_caught_sl2 += 1
            if tp_sp4_caught:
                intra_page_caught_spin4 += 1
            if hdr_bitflip_caught:
                intra_page_hdr_bitflip_caught += 1
            if crc32_caught:
                intra_page_crc32_caught += 1
            if tp_sl2_caught and tp_sp4_caught and hdr_bitflip_caught and crc32_caught:
                adversarial_caught += 1
            else:
                seed_fault = True
                seed_fault_reason = "intra_page_tamper_missed"

            # ------------------------------------------------------------------
            # 8. WRONG_SESSION_KEY (Cross-session key substitution attack)
            # ------------------------------------------------------------------
            wk_sl2_caught = sl2_residual(sl2_cur_1, sl2_wrong.compose(events_1)) > 0
            wk_sp4_caught = spin4_so4_distance(sp4_cur_1, sp4_wrong.compose(events_1)) > sp4_eng.holonomy_tol

            op_wrong_session_key += 1
            wrong_key_checks += 1
            adversarial_checks += 1
            if wk_sl2_caught:
                wrong_key_caught_sl2 += 1
            if wk_sp4_caught:
                wrong_key_caught_spin4 += 1
            if wk_sl2_caught and wk_sp4_caught:
                adversarial_caught += 1
            else:
                seed_fault = True
                seed_fault_reason = "wrong_session_key_missed"

            if seed_fault:
                safety_faults += 1
                if len(fault_samples) < 8:
                    fault_samples.append(f"seed={seed_idx}:{seed_fault_reason}")

            # Cryptographically bind every single seed's exact final states into block digest!
            blk_hasher.update(struct.pack("<Q", seed_idx))
            blk_hasher.update(sl2_pack_bytes(sl2_cur_1))
            blk_hasher.update(spin4_pack_bytes(sp4_cur_1))
            blk_hasher.update(struct.pack("<II", sl2_rb_res, int(seed_fault)))

        blocks.append(
            {
                "seed_start": int(blk_start),
                "seed_end": int(blk_end),
                "n_seeds": int(blk_end - blk_start),
                "safety_faults": int(safety_faults),
                "fault_samples": fault_samples,
                "ops": {
                    "push_commit": int(op_push_commit),
                    "fork": int(op_fork),
                    "split": int(op_split),
                    "evict_source": int(op_evict_source),
                    "speculative_rollback": int(op_speculative_rollback),
                    "order_swap": int(op_order_swap),
                    "intra_page_tamper": int(op_intra_page_tamper),
                    "wrong_session_key": int(op_wrong_session_key),
                },
                "benign_checks": int(benign_checks),
                "benign_false_rejects": int(benign_false_rejects),
                "adversarial_checks": int(adversarial_checks),
                "adversarial_caught": int(adversarial_caught),
                "order_swap_checks": int(order_swap_checks),
                "order_swap_caught_sl2": int(order_swap_caught_sl2),
                "order_swap_caught_spin4": int(order_swap_caught_spin4),
                "order_swap_caught_gf2": int(order_swap_caught_gf2),
                "intra_page_checks": int(intra_page_checks),
                "intra_page_caught_sl2": int(intra_page_caught_sl2),
                "intra_page_caught_spin4": int(intra_page_caught_spin4),
                "intra_page_hdr_bitflip_caught": int(intra_page_hdr_bitflip_caught),
                "intra_page_crc32_caught": int(intra_page_crc32_caught),
                "wrong_key_checks": int(wrong_key_checks),
                "wrong_key_caught_sl2": int(wrong_key_caught_sl2),
                "wrong_key_caught_spin4": int(wrong_key_caught_spin4),
                "max_sl2_int_residual": int(max_sl2_int_residual),
                "max_spin4_rollback_err": float(f"{max_spin4_rollback_err:.12e}"),
                "max_spin4_packed_rollback_err": float(f"{max_spin4_packed_rollback_err:.12e}"),
                "max_spin4_norm_err": float(f"{max_spin4_norm_err:.12e}"),
                "max_ssm_rollback_err": float(f"{max_ssm_rollback_err:.12e}"),
                "sl2_det_violations": int(sl2_det_violations),
                "block_seed_digest_sha256": blk_hasher.hexdigest().upper(),
            }
        )

    return blocks


def run_kv_vopr_dst(
    *,
    seeds: int = DEFAULT_SEEDS,
    steps_per_seed: int = DEFAULT_STEPS_PER_SEED,
    base_seed: int = DEFAULT_BASE_SEED,
    out_dir: Path = DEFAULT_OUT_DIR,
    workers: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run deterministic KV-VOPR state-machine simulation across ``seeds`` independent seeds."""
    t0 = time.perf_counter()
    eff_seeds = DRY_RUN_SEEDS if dry_run else int(seeds)
    if eff_seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {eff_seeds}")
    eff_steps = int(steps_per_seed)
    if eff_steps < 6:
        raise ValueError(f"steps_per_seed must be >= 6 to cover all 8 interleaved ops, got {eff_steps}")

    block_size = min(DEFAULT_BLOCK_SIZE, eff_seeds)
    if int(workers) > 0:
        n_workers = int(workers)
    elif eff_seeds < 4000:
        n_workers = 1
    else:
        n_workers = min(4, max(1, (os.cpu_count() or 2) // 2))

    # Partition total seeds into block-aligned chunks so block boundaries are 100% invariant to n_workers!
    all_block_starts = list(range(0, eff_seeds, block_size))
    n_blocks = len(all_block_starts)
    eff_workers = min(n_workers, n_blocks)

    chunks: List[Tuple[int, int, int, int, int]] = []
    blocks_per_worker = (n_blocks + eff_workers - 1) // eff_workers
    for w in range(eff_workers):
        b_lo = w * blocks_per_worker
        b_hi = min(b_lo + blocks_per_worker, n_blocks)
        if b_lo >= b_hi:
            continue
        s_lo = all_block_starts[b_lo]
        s_hi = eff_seeds if b_hi == n_blocks else all_block_starts[b_hi]
        chunks.append((s_lo, s_hi, eff_steps, int(base_seed), block_size))

    all_blocks: List[Dict[str, Any]] = []
    if len(chunks) <= 1:
        for ch in chunks:
            all_blocks.extend(_run_seed_range_worker(ch))
    else:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool_exec:
            for part in pool_exec.map(_run_seed_range_worker, chunks):
                all_blocks.extend(part)

    # Sort deterministically by seed_start
    all_blocks.sort(key=lambda b: b["seed_start"])

    # Aggregate global metrics
    total_seeds = sum(b["n_seeds"] for b in all_blocks)
    safety_faults = sum(b["safety_faults"] for b in all_blocks)
    fault_samples: List[str] = []
    for b in all_blocks:
        for fs in b["fault_samples"]:
            if len(fault_samples) < 16:
                fault_samples.append(fs)

    op_keys = (
        "push_commit",
        "fork",
        "split",
        "evict_source",
        "speculative_rollback",
        "order_swap",
        "intra_page_tamper",
        "wrong_session_key",
    )
    ops_total = {k: sum(b["ops"][k] for b in all_blocks) for k in op_keys}
    total_ops_executed = sum(ops_total.values())

    benign_checks = sum(b["benign_checks"] for b in all_blocks)
    benign_false_rejects = sum(b["benign_false_rejects"] for b in all_blocks)
    adversarial_checks = sum(b["adversarial_checks"] for b in all_blocks)
    adversarial_caught = sum(b["adversarial_caught"] for b in all_blocks)

    order_swap_checks = sum(b["order_swap_checks"] for b in all_blocks)
    order_swap_caught_sl2 = sum(b["order_swap_caught_sl2"] for b in all_blocks)
    order_swap_caught_spin4 = sum(b["order_swap_caught_spin4"] for b in all_blocks)
    order_swap_caught_gf2 = sum(b["order_swap_caught_gf2"] for b in all_blocks)

    intra_page_checks = sum(b["intra_page_checks"] for b in all_blocks)
    intra_page_caught_sl2 = sum(b["intra_page_caught_sl2"] for b in all_blocks)
    intra_page_caught_spin4 = sum(b["intra_page_caught_spin4"] for b in all_blocks)
    intra_page_hdr_bitflip_caught = sum(b["intra_page_hdr_bitflip_caught"] for b in all_blocks)
    intra_page_crc32_caught = sum(b["intra_page_crc32_caught"] for b in all_blocks)

    wrong_key_checks = sum(b["wrong_key_checks"] for b in all_blocks)
    wrong_key_caught_sl2 = sum(b["wrong_key_caught_sl2"] for b in all_blocks)
    wrong_key_caught_spin4 = sum(b["wrong_key_caught_spin4"] for b in all_blocks)

    max_sl2_int_residual = max((b["max_sl2_int_residual"] for b in all_blocks), default=0)
    max_spin4_rollback_err = max((b["max_spin4_rollback_err"] for b in all_blocks), default=0.0)
    max_spin4_packed_rollback_err = max((b["max_spin4_packed_rollback_err"] for b in all_blocks), default=0.0)
    max_spin4_norm_err = max((b["max_spin4_norm_err"] for b in all_blocks), default=0.0)
    max_ssm_rollback_err = max((b["max_ssm_rollback_err"] for b in all_blocks), default=0.0)
    sl2_det_violations = sum(b["sl2_det_violations"] for b in all_blocks)

    benign_frr = (float(benign_false_rejects) / float(benign_checks)) if benign_checks > 0 else 0.0
    adversarial_catch_rate = (float(adversarial_caught) / float(adversarial_checks)) if adversarial_checks > 0 else 0.0
    gf2_order_swap_catch_rate = (float(order_swap_caught_gf2) / float(order_swap_checks)) if order_swap_checks > 0 else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"

    ledger_lines: List[str] = []
    for idx, blk in enumerate(all_blocks, start=1):
        row = {
            "block_index": idx,
            "schema": SCHEMA_VERSION,
            "base_seed": int(base_seed),
            "steps_per_seed": int(eff_steps),
            **blk,
        }
        line = _strict_json_dumps(row)
        if not _check_no_local_paths(line):
            raise ValueError(f"Local user path detected in KV-VOPR ledger block {idx}")
        ledger_lines.append(line)

    ledger_bytes = ("\n".join(ledger_lines) + "\n").encode("utf-8")
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha256 = _sha256_bytes(ledger_bytes)

    wall_s = time.perf_counter() - t0
    seeds_per_sec = float(total_seeds) / max(wall_s, 1e-9)

    try:
        rel_out = out_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        rel_ledger = f"{rel_out}/ledger.jsonl"
    except ValueError:
        rel_ledger = "ledger.jsonl"

    all_gates_passed = bool(
        total_seeds == eff_seeds
        and safety_faults == 0
        and sl2_det_violations == 0
        and max_sl2_int_residual == 0
        and max_spin4_rollback_err < SPIN4_ROLLBACK_ERR_CAP
        and max_spin4_norm_err < SPIN4_NORM_ERR_CAP
        and max_ssm_rollback_err < SSM_ROLLBACK_ERR_CAP
        and benign_false_rejects == 0
        and benign_frr == 0.0
        and adversarial_caught == adversarial_checks
        and adversarial_catch_rate == 1.0
        and order_swap_caught_gf2 == 0
        and all(ops_total[k] >= eff_seeds for k in op_keys)
    )

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "pass_zero_faults" if all_gates_passed else "failed",
        "hardware": "CPU_ONLY",
        "offline_cpu_only": True,
        "strict_rfc8259_json": True,
        "allow_nan": False,
        "zero_local_paths_verified": True,
        "dry_run": bool(dry_run),
        "base_seed": int(base_seed),
        "seeds_requested": int(eff_seeds),
        "seeds_executed": int(total_seeds),
        "steps_per_seed": int(eff_steps),
        "block_size": int(block_size),
        "workers_used": int(eff_workers),
        "reused_modules": [
            "src.kv.holonomy_custody_v87_sl2_spin4.KeyedSL2CustodyV87",
            "src.kv.holonomy_custody_v87_sl2_spin4.Spin4HolonomyCustodyV87",
            "src.kv.replay_ssm_v84.ReplaySSMBranchPool",
            "src.kv.provenance_guard_v8.LinearGF2Syndrome",
        ],
        "sl2_modulus_p": str(P_MERSENNE_61),
        "sl2_bytes_per_page": SL2_BYTES_PER_PAGE,
        "spin4_bytes_per_page": SPIN4_BYTES_PER_PAGE,
        "safety_faults": int(safety_faults),
        "safety_faults_ratio": f"{safety_faults}/{total_seeds}",
        "fault_samples": fault_samples,
        "sl2_det_violations": int(sl2_det_violations),
        "max_sl2_int_residual": int(max_sl2_int_residual),
        "max_spin4_rollback_err": float(f"{max_spin4_rollback_err:.12e}"),
        "max_spin4_packed_rollback_err": float(f"{max_spin4_packed_rollback_err:.12e}"),
        "max_spin4_norm_err": float(f"{max_spin4_norm_err:.12e}"),
        "max_ssm_rollback_err": float(f"{max_ssm_rollback_err:.12e}"),
        "benign_checks": int(benign_checks),
        "benign_false_rejects": int(benign_false_rejects),
        "benign_frr": float(benign_frr),
        "adversarial_checks": int(adversarial_checks),
        "adversarial_caught": int(adversarial_caught),
        "adversarial_catch_rate": float(adversarial_catch_rate),
        "adversarial_breakdown": {
            "order_swap": {
                "checks": int(order_swap_checks),
                "caught_sl2": int(order_swap_caught_sl2),
                "caught_spin4": int(order_swap_caught_spin4),
                "caught_abelian_gf2": int(order_swap_caught_gf2),
                "catch_rate_v87": float(min(order_swap_caught_sl2, order_swap_caught_spin4) / max(1, order_swap_checks)),
                "catch_rate_abelian_gf2": float(gf2_order_swap_catch_rate),
            },
            "intra_page_tamper": {
                "checks": int(intra_page_checks),
                "caught_event_sl2": int(intra_page_caught_sl2),
                "caught_event_spin4": int(intra_page_caught_spin4),
                "caught_32b_sl2_hdr_bitflip": int(intra_page_hdr_bitflip_caught),
                "caught_replay_ssm_crc32_bitflip": int(intra_page_crc32_caught),
            },
            "wrong_session_key": {
                "checks": int(wrong_key_checks),
                "caught_sl2": int(wrong_key_caught_sl2),
                "caught_spin4": int(wrong_key_caught_spin4),
            },
        },
        "operations_executed": ops_total,
        "total_operations_executed": int(total_ops_executed),
        "all_gates_passed": all_gates_passed,
        "ledger_path": rel_ledger,
        "ledger_rows": len(ledger_lines),
        "ledger_sha256": ledger_sha256,
        "wall_s_total": round(wall_s, 4),
        "seeds_per_sec": round(seeds_per_sec, 2),
    }

    summary_text = _strict_json_dumps(summary, indent=2) + "\n"
    if not _check_no_local_paths(summary_text):
        raise ValueError("Local user path detected in KV-VOPR summary.json")
    summary_path.write_bytes(summary_text.encode("utf-8"))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="V88 KV-VOPR 100,000-seed Deterministic Simulation Testing (DST) over SL_2(F_p), Spin(4), & ReplaySSM."
    )
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="Number of independent DST seeds (default 100000).")
    parser.add_argument("--steps-per-seed", type=int, default=DEFAULT_STEPS_PER_SEED, help="Interleaved steps per seed (>= 6).")
    parser.add_argument("--dry-run", action="store_true", help="Run fast 500-seed deterministic simulation smoke test.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for summary.json and ledger.jsonl.")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED, help="Master deterministic PRNG seed.")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto; block layout invariant to workers).")
    parser.add_argument("--json", action="store_true", help="Print full summary JSON to stdout.")
    args = parser.parse_args(argv)

    summary = run_kv_vopr_dst(
        seeds=int(args.seeds),
        steps_per_seed=int(args.steps_per_seed),
        base_seed=int(args.base_seed),
        out_dir=args.out_dir,
        workers=int(args.workers),
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(_strict_json_dumps(summary, indent=2))
    else:
        print(
            f"[{summary['status']}] seeds={summary['seeds_executed']} faults={summary['safety_faults_ratio']} "
            f"max_sl2_res={summary['max_sl2_int_residual']} max_spin4_rb_err={summary['max_spin4_rollback_err']:.3e} "
            f"benign_frr={summary['benign_frr']} adv_catch={summary['adversarial_catch_rate']} "
            f"wall_s={summary['wall_s_total']}s ({summary['seeds_per_sec']} seeds/s) "
            f"ledger_sha256={summary['ledger_sha256']}"
        )
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
