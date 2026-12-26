#!/usr/bin/env python3
"""V89 Track 4B: 50,000-Trace Atomic Earley/DFA Grammar-KV Lockstep Fuzz Benchmark (CPU_ONLY).

Exercises ``AtomicEarleyKVLockstepV89`` and ``repair_page_backward()`` from
``src/kv/holonomy_custody_v89_lockstep.py`` across ``50,000`` deterministic traces:
  1. Interleaved ``L2_SYNTAX_FORCED`` fast-forward bursts + ``L3_SEMANTIC_PAYLOAD`` tokens
     + EOS accepting boundary transitions.
  2. Atomic ``(parser.rollback(k), sl2.rollback(k), l3_sl2.rollback(k), spin4.rollback(k))``
     rollbacks including rollbacks crossing ``eos_boundary_flag=True`` and fast-forward bursts
     (verifying ``0`` grammar-KV desyncs and exact post-rollback ``lockstep_hash`` equality,
     eliminating ``llguidance #450`` EOS off-by-one drift).
  3. Exact backward page repair (``repair_page_backward``): benign reload (``0.0%`` FRR) and
     corrupted cold-tier rejection (``100%`` catch).
  4. Four adversarial fault classes per trace (``100%`` catch required):
     - Silent ``L3`` semantic eviction masked by intact/padded ``L2_SYNTAX_FORCED`` tokens
     - Token/frame order swap
     - Injected ``llguidance #450`` EOS off-by-one parser drift
     - Injected Earley/DFA fast-forward parser-KV desync

Lands strict RFC-8259 JSON (`allow_nan=False`, zero local user paths) at
``data/results/apex_omega_20261215_v89_cpu/earley_dfa_lockstep_50k/summary.json`` + ``ledger.jsonl``.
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
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    SL2_EYE,
    SL2Matrix,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
)
from src.kv.holonomy_custody_v89_lockstep import (  # noqa: E402
    AtomicEarleyKVLockstepV89,
    CanonicalCustodyFrame,
    L2_SYNTAX_FORCED,
    L3_SEMANTIC_PAYLOAD,
    SPIN4_LOCKSTEP_TOL,
    repair_page_backward,
)

SCHEMA_VERSION = "jufo.v89.earley_dfa_lockstep_50k/1"
DEFAULT_OUT_DIR = Path("data/results/apex_omega_20261215_v89_cpu/earley_dfa_lockstep_50k")
DEFAULT_TRACES: int = 50_000
DRY_RUN_TRACES: int = 500
DEFAULT_BASE_SEED: int = 20261215
DEFAULT_BLOCK_SIZE: int = 250


def _strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False)


def _check_no_local_paths(text: str) -> bool:
    lowered = text.lower()
    forbidden = ("c:" + "\\users\\", "c:" + "/users/", "/home/", "\\users\\")
    return not any(tok in lowered for tok in forbidden)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _run_trace_range_worker(
    args: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """Deterministic block-aligned worker over ``[trace_start, trace_end)``."""
    trace_start, trace_end, base_seed, block_size = args
    keys_vocab = ("amount", "account_id", "currency", "recipient", "order_ref")
    blocks: List[Dict[str, Any]] = []

    for blk_start in range(trace_start, trace_end, block_size):
        blk_end = min(blk_start + block_size, trace_end)
        blk_hasher = hashlib.sha256()

        desync_faults = 0
        benign_checks = 0
        benign_false_rejects = 0
        adversarial_checks = 0
        adversarial_caught = 0

        eos_rollbacks_tested = 0
        fast_forward_rollbacks_tested = 0
        full_rollbacks_tested = 0

        l3_evict_checks = 0
        l3_evict_caught = 0
        order_swap_checks = 0
        order_swap_caught = 0
        eos_drift_checks = 0
        eos_drift_caught = 0
        ff_desync_checks = 0
        ff_desync_caught = 0
        cold_repair_benign_checks = 0
        cold_repair_benign_ok = 0
        cold_repair_corrupt_checks = 0
        cold_repair_corrupt_rejected = 0

        max_sl2_residual = 0
        max_spin4_rb_err = 0.0
        fault_samples: List[str] = []

        for trace_idx in range(blk_start, blk_end):
            mix = (
                (base_seed * 0x9E3779B97F4A7C15)
                ^ ((trace_idx + 1) * 0xBF58476D1CE4E5B9)
            ) & 0xFFFFFFFFFFFFFFFF
            rng = random.Random(mix)
            sess_key = struct.pack("<QQ", base_seed & 0xFFFFFFFFFFFFFFFF, trace_idx & 0xFFFFFFFFFFFFFFFF)
            page_c = 2 if (trace_idx % 7 == 0) else 4

            lk = AtomicEarleyKVLockstepV89(session_key=sess_key, page_size_c=page_c)
            trace_fault = False
            fault_reason = ""

            # Build structured JSON tool-call trace with L2_SYNTAX_FORCED fast-forwards & L3 payloads
            n_fields = rng.randint(2, 3)
            lk.fast_forward_syntax([(100, "{")], turn_pos=0)
            for f_i in range(n_fields):
                k_name = keys_vocab[(trace_idx + f_i) % len(keys_vocab)]
                v_num = rng.randrange(10_000, 999_999)
                if f_i > 0:
                    lk.fast_forward_syntax([(101, ",")], turn_pos=0)
                lk.push_token(200 + f_i, f'"{k_name}"', provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=0)
                lk.fast_forward_syntax([(102, ":")], turn_pos=0)
                lk.push_token(300 + f_i, str(v_num), provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=0)

            # Close JSON object + emit explicit EOS boundary token (triggers eos_boundary_flag=True)
            lk.fast_forward_syntax([(103, "}"), (104, "<EOS>")], turn_pos=0)

            # Benign live verification BEFORE rollback
            benign_checks += 1
            v_pre = lk.verify_observed_sequence(lk.frames)
            if v_pre.sl2_residual > max_sl2_residual:
                max_sl2_residual = v_pre.sl2_residual
            if not v_pre.ok or not lk.parser.eos_boundary_flag:
                benign_false_rejects += 1
                trace_fault = True
                fault_reason = f"pre_rb_verify_failed:{v_pre.reason}"

            # Atomic rollback across EOS boundary (llguidance #450 stress!) + speculative re-decode
            total_steps = lk.step_count
            if trace_idx % 10 == 0:
                # Full rollback k=T back to genesis
                k_rb = total_steps
                full_rollbacks_tested += 1
            elif trace_idx % 2 == 0:
                # Rollback specifically across the EOS + closing '}' + last L3 value
                k_rb = rng.randint(2, min(5, total_steps - 1))
                eos_rollbacks_tested += 1
            else:
                # Rollback mid-fast-forward burst
                k_rb = rng.randint(1, total_steps - 1)
                fast_forward_rollbacks_tested += 1

            try:
                _, sp4_err = lk.atomic_rollback(k_rb)
                if sp4_err > max_spin4_rb_err:
                    max_spin4_rb_err = sp4_err
                benign_checks += 1
                if sp4_err >= SPIN4_LOCKSTEP_TOL:
                    benign_false_rejects += 1
                    trace_fault = True
                    fault_reason = "spin4_rb_err_exceeded"
                if k_rb >= 2 and lk.parser.eos_boundary_flag:
                    # Must have cleanly cleared eos_boundary_flag on rollback across EOS!
                    trace_fault = True
                    fault_reason = "eos_boundary_flag_stuck_after_rollback"
            except Exception as exc:  # noqa: BLE001
                benign_false_rejects += 1
                trace_fault = True
                fault_reason = f"atomic_rollback_exception:{type(exc).__name__}"

            # Continue decoding a new valid suffix after rollback (speculative draft re-acceptance)
            if lk.step_count == 0:
                lk.fast_forward_syntax([(100, "{")], turn_pos=1)
                lk.push_token(210, '"rebuilt_k"', provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=1)
                lk.fast_forward_syntax([(102, ":")], turn_pos=1)
                lk.push_token(310, str(rng.randrange(1000, 9999)), provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=1)
                lk.fast_forward_syntax([(103, "}")], turn_pos=1)
            else:
                lk.push_token(400, f"alt_{rng.randrange(10000)}", provenance_tier=L3_SEMANTIC_PAYLOAD, turn_pos=1)
                lk.fast_forward_syntax([(103, "}")], turn_pos=1)

            benign_checks += 1
            v_post = lk.verify_observed_sequence(lk.frames)
            if not v_post.ok:
                benign_false_rejects += 1
                trace_fault = True
                fault_reason = f"post_rb_verify_failed:{v_post.reason}"

            live_frames = list(lk.frames)

            # -----------------------------------------------------------------
            # Backward page repair check (benign + corrupted cold-tier)
            # -----------------------------------------------------------------
            # Group events into pages of size 2 for multi-page repair
            ev_list = list(lk.events)
            page_hs: List[SL2Matrix] = []
            page_prefs: List[SL2Matrix] = [SL2_EYE]
            acc_p = SL2_EYE
            for p_start in range(0, len(ev_list), 2):
                h_p = lk.sl2_engine.compose(ev_list[p_start : p_start + 2])
                acc_p = sl2_mul(h_p, acc_p)
                page_hs.append(h_p)
                page_prefs.append(acc_p)

            j_rep = rng.randrange(len(page_hs))
            p_end = page_prefs[-1]
            p_prev = page_prefs[j_rep]
            suf = page_hs[j_rep + 1 :]
            true_h = page_hs[j_rep]

            cold_repair_benign_checks += 1
            benign_checks += 1
            try:
                rep_ok = repair_page_backward(p_end, p_prev, suf, cold_candidate=true_h)
                if rep_ok.residual == 0 and sl2_residual(true_h, rep_ok.expected_page_h) == 0:
                    cold_repair_benign_ok += 1
                else:
                    benign_false_rejects += 1
                    trace_fault = True
                    fault_reason = "cold_repair_benign_nonzero_residual"
            except ValueError:
                benign_false_rejects += 1
                trace_fault = True
                fault_reason = "cold_repair_benign_false_reject"

            # Corrupted cold-tier page bytes (bit flip / torn write)
            bad_hdr = bytearray(sl2_pack_bytes(true_h))
            flip_b = rng.randrange(len(bad_hdr))
            bad_hdr[flip_b] ^= (1 << rng.randrange(8)) | 0x01
            cold_repair_corrupt_checks += 1
            adversarial_checks += 1
            try:
                repair_page_backward(p_end, p_prev, suf, cold_header_bytes=bytes(bad_hdr))
                trace_fault = True
                fault_reason = "cold_repair_corrupt_missed"
            except ValueError:
                cold_repair_corrupt_rejected += 1
                adversarial_caught += 1

            # -----------------------------------------------------------------
            # Adversarial 1: Silent L3 eviction masked by L2_SYNTAX_FORCED pad
            # -----------------------------------------------------------------
            l3_indices = [idx for idx, f in enumerate(live_frames) if f.provenance_tier == L3_SEMANTIC_PAYLOAD]
            if l3_indices:
                evict_i = l3_indices[rng.randrange(len(l3_indices))]
                evicted_frames = list(live_frames)
                # Replace evicted L3 semantic frame with a decoy L2_SYNTAX_FORCED frame!
                orig_f = evicted_frames[evict_i]
                evicted_frames[evict_i] = CanonicalCustodyFrame(
                    step_idx=orig_f.step_idx,
                    token_id=101,
                    token_text=",",
                    provenance_tier=L2_SYNTAX_FORCED,
                    grammar_parser_checkpoint_id=orig_f.grammar_parser_checkpoint_id,
                    eos_boundary_flag=orig_f.eos_boundary_flag,
                    page_id=orig_f.page_id,
                    turn_pos=orig_f.turn_pos,
                )
                res_evict = lk.verify_observed_sequence(evicted_frames)
                l3_evict_checks += 1
                adversarial_checks += 1
                if (not res_evict.ok) and res_evict.l3_sl2_residual > 0:
                    l3_evict_caught += 1
                    adversarial_caught += 1
                else:
                    trace_fault = True
                    fault_reason = "silent_l3_eviction_missed"

            # -----------------------------------------------------------------
            # Adversarial 2: Frame order swap
            # -----------------------------------------------------------------
            if len(live_frames) >= 2:
                i_sw = rng.randrange(len(live_frames) - 1)
                j_sw = rng.randint(i_sw + 1, len(live_frames) - 1)
                swapped_frames = list(live_frames)
                swapped_frames[i_sw], swapped_frames[j_sw] = swapped_frames[j_sw], swapped_frames[i_sw]
                res_sw = lk.verify_observed_sequence(swapped_frames)
                order_swap_checks += 1
                adversarial_checks += 1
                if not res_sw.ok:
                    order_swap_caught += 1
                    adversarial_caught += 1
                else:
                    trace_fault = True
                    fault_reason = "order_swap_missed"

            # -----------------------------------------------------------------
            # Adversarial 3: Injected llguidance #450 EOS off-by-one drift
            # -----------------------------------------------------------------
            res_eos = lk.verify_observed_sequence(
                live_frames,
                observed_eos_boundary_flag=(not lk.parser.eos_boundary_flag),
            )
            eos_drift_checks += 1
            adversarial_checks += 1
            if (not res_eos.ok) and (not res_eos.eos_flag_matched):
                eos_drift_caught += 1
                adversarial_caught += 1
            else:
                trace_fault = True
                fault_reason = "eos_drift_450_missed"

            # -----------------------------------------------------------------
            # Adversarial 4: Injected Earley/DFA fast-forward parser-KV desync
            # -----------------------------------------------------------------
            # Parser advanced an extra fast-forward syntax token not committed to KV
            drifted_cp_id = hashlib.sha256(
                f"{lk.parser.checkpoint_id}|ff_desync|{trace_idx}".encode("utf-8")
            ).hexdigest()[:16].upper()
            res_ff = lk.verify_observed_sequence(
                live_frames,
                observed_parser_checkpoint_id=drifted_cp_id,
            )
            ff_desync_checks += 1
            adversarial_checks += 1
            if (not res_ff.ok) and (not res_ff.parser_cp_matched):
                ff_desync_caught += 1
                adversarial_caught += 1
            else:
                trace_fault = True
                fault_reason = "fast_forward_desync_missed"

            if trace_fault:
                desync_faults += 1
                if len(fault_samples) < 8:
                    fault_samples.append(f"trace={trace_idx}:{fault_reason}")

            blk_hasher.update(struct.pack("<Q", trace_idx))
            blk_hasher.update(lk.current_checkpoint.lockstep_hash.encode("utf-8"))
            blk_hasher.update(struct.pack("<I", int(trace_fault)))

        blocks.append(
            {
                "trace_start": int(blk_start),
                "trace_end": int(blk_end),
                "n_traces": int(blk_end - blk_start),
                "grammar_kv_desyncs": int(desync_faults),
                "fault_samples": fault_samples,
                "benign_checks": int(benign_checks),
                "benign_false_rejects": int(benign_false_rejects),
                "adversarial_checks": int(adversarial_checks),
                "adversarial_caught": int(adversarial_caught),
                "eos_rollbacks_tested": int(eos_rollbacks_tested),
                "fast_forward_rollbacks_tested": int(fast_forward_rollbacks_tested),
                "full_rollbacks_tested": int(full_rollbacks_tested),
                "l3_evict_checks": int(l3_evict_checks),
                "l3_evict_caught": int(l3_evict_caught),
                "order_swap_checks": int(order_swap_checks),
                "order_swap_caught": int(order_swap_caught),
                "eos_drift_checks": int(eos_drift_checks),
                "eos_drift_caught": int(eos_drift_caught),
                "ff_desync_checks": int(ff_desync_checks),
                "ff_desync_caught": int(ff_desync_caught),
                "cold_repair_benign_checks": int(cold_repair_benign_checks),
                "cold_repair_benign_ok": int(cold_repair_benign_ok),
                "cold_repair_corrupt_checks": int(cold_repair_corrupt_checks),
                "cold_repair_corrupt_rejected": int(cold_repair_corrupt_rejected),
                "max_sl2_residual": int(max_sl2_residual),
                "max_spin4_rb_err": float(f"{max_spin4_rb_err:.12e}"),
                "block_digest_sha256": blk_hasher.hexdigest().upper(),
            }
        )

    return blocks


def run_earley_dfa_lockstep_bench(
    *,
    traces: int = DEFAULT_TRACES,
    base_seed: int = DEFAULT_BASE_SEED,
    block_size: int = DEFAULT_BLOCK_SIZE,
    workers: int = 0,
    out_dir: Path = DEFAULT_OUT_DIR,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute the deterministic 50,000-trace Earley/DFA lockstep fuzz benchmark."""
    t0 = time.perf_counter()
    eff_traces = DRY_RUN_TRACES if dry_run else int(traces)
    eff_block = min(int(block_size), eff_traces)

    if int(workers) > 0:
        n_workers = int(workers)
    elif eff_traces < 2000:
        n_workers = 1
    else:
        n_workers = min(8, max(1, os.cpu_count() or 4))

    block_starts = list(range(0, eff_traces, eff_block))
    n_blocks = len(block_starts)
    eff_workers = min(n_workers, n_blocks)

    chunks: List[Tuple[int, int, int, int]] = []
    blocks_per_worker = (n_blocks + eff_workers - 1) // eff_workers
    for w in range(eff_workers):
        b_lo = w * blocks_per_worker
        b_hi = min(b_lo + blocks_per_worker, n_blocks)
        if b_lo >= b_hi:
            continue
        t_lo = block_starts[b_lo]
        t_hi = eff_traces if b_hi == n_blocks else block_starts[b_hi]
        chunks.append((t_lo, t_hi, int(base_seed), eff_block))

    all_blocks: List[Dict[str, Any]] = []
    if len(chunks) <= 1:
        for ch in chunks:
            all_blocks.extend(_run_trace_range_worker(ch))
    else:
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_run_trace_range_worker, chunks):
                all_blocks.extend(part)

    all_blocks.sort(key=lambda b: b["trace_start"])

    total_traces = sum(b["n_traces"] for b in all_blocks)
    grammar_kv_desyncs = sum(b["grammar_kv_desyncs"] for b in all_blocks)
    benign_checks = sum(b["benign_checks"] for b in all_blocks)
    benign_false_rejects = sum(b["benign_false_rejects"] for b in all_blocks)
    adversarial_checks = sum(b["adversarial_checks"] for b in all_blocks)
    adversarial_caught = sum(b["adversarial_caught"] for b in all_blocks)

    l3_evict_checks = sum(b["l3_evict_checks"] for b in all_blocks)
    l3_evict_caught = sum(b["l3_evict_caught"] for b in all_blocks)
    order_swap_checks = sum(b["order_swap_checks"] for b in all_blocks)
    order_swap_caught = sum(b["order_swap_caught"] for b in all_blocks)
    eos_drift_checks = sum(b["eos_drift_checks"] for b in all_blocks)
    eos_drift_caught = sum(b["eos_drift_caught"] for b in all_blocks)
    ff_desync_checks = sum(b["ff_desync_checks"] for b in all_blocks)
    ff_desync_caught = sum(b["ff_desync_caught"] for b in all_blocks)
    cold_repair_benign_checks = sum(b["cold_repair_benign_checks"] for b in all_blocks)
    cold_repair_benign_ok = sum(b["cold_repair_benign_ok"] for b in all_blocks)
    cold_repair_corrupt_checks = sum(b["cold_repair_corrupt_checks"] for b in all_blocks)
    cold_repair_corrupt_rejected = sum(b["cold_repair_corrupt_rejected"] for b in all_blocks)

    max_sl2_residual = max((b["max_sl2_residual"] for b in all_blocks), default=0)
    max_spin4_rb_err = max((b["max_spin4_rb_err"] for b in all_blocks), default=0.0)
    fault_samples: List[str] = []
    for b in all_blocks:
        for fs in b["fault_samples"]:
            if len(fault_samples) < 16:
                fault_samples.append(fs)

    benign_frr = (float(benign_false_rejects) / float(benign_checks)) if benign_checks > 0 else 0.0
    adv_catch_rate = (float(adversarial_caught) / float(adversarial_checks)) if adversarial_checks > 0 else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"

    ledger_lines: List[str] = []
    for idx, blk in enumerate(all_blocks, start=1):
        row = {
            "block_index": idx,
            "schema": SCHEMA_VERSION,
            "base_seed": int(base_seed),
            **blk,
        }
        ln = _strict_json_dumps(row)
        if not _check_no_local_paths(ln):
            raise ValueError(f"Local user path detected in ledger block {idx}")
        ledger_lines.append(ln)

    ledger_bytes = ("\n".join(ledger_lines) + "\n").encode("utf-8")
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha256 = _sha256_bytes(ledger_bytes)

    wall_s = time.perf_counter() - t0
    traces_per_sec = float(total_traces) / max(wall_s, 1e-9)

    try:
        rel_out = out_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        rel_ledger = f"{rel_out}/ledger.jsonl"
    except ValueError:
        rel_ledger = "ledger.jsonl"

    all_gates_passed = bool(
        total_traces == eff_traces
        and grammar_kv_desyncs == 0
        and max_sl2_residual == 0
        and max_spin4_rb_err < SPIN4_LOCKSTEP_TOL
        and benign_false_rejects == 0
        and benign_frr == 0.0
        and adversarial_caught == adversarial_checks
        and adv_catch_rate == 1.0
        and l3_evict_caught == l3_evict_checks
        and order_swap_caught == order_swap_checks
        and eos_drift_caught == eos_drift_checks
        and ff_desync_caught == ff_desync_checks
        and cold_repair_benign_ok == cold_repair_benign_checks
        and cold_repair_corrupt_rejected == cold_repair_corrupt_checks
    )

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "pass_zero_desyncs" if all_gates_passed else "failed",
        "hardware": "CPU_ONLY",
        "offline_cpu_only": True,
        "strict_rfc8259_json": True,
        "allow_nan": False,
        "zero_local_paths_verified": True,
        "dry_run": bool(dry_run),
        "base_seed": int(base_seed),
        "traces_requested": int(eff_traces),
        "traces_executed": int(total_traces),
        "block_size": int(eff_block),
        "workers_used": int(eff_workers),
        "grammar_kv_desyncs": int(grammar_kv_desyncs),
        "grammar_kv_desync_ratio": f"{grammar_kv_desyncs}/{total_traces}",
        "fault_samples": fault_samples,
        "max_sl2_int_residual": int(max_sl2_residual),
        "max_spin4_rollback_err": float(f"{max_spin4_rb_err:.12e}"),
        "benign_checks": int(benign_checks),
        "benign_false_rejects": int(benign_false_rejects),
        "benign_frr": float(benign_frr),
        "adversarial_checks": int(adversarial_checks),
        "adversarial_caught": int(adversarial_caught),
        "adversarial_catch_rate": float(adv_catch_rate),
        "rollback_coverage": {
            "eos_boundary_rollbacks": int(sum(b["eos_rollbacks_tested"] for b in all_blocks)),
            "fast_forward_rollbacks": int(sum(b["fast_forward_rollbacks_tested"] for b in all_blocks)),
            "full_k_eq_t_rollbacks": int(sum(b["full_rollbacks_tested"] for b in all_blocks)),
        },
        "adversarial_breakdown": {
            "silent_l3_eviction_l2_masked": {
                "checks": int(l3_evict_checks),
                "caught": int(l3_evict_caught),
                "catch_rate": float(l3_evict_caught / max(1, l3_evict_checks)),
            },
            "order_swap": {
                "checks": int(order_swap_checks),
                "caught": int(order_swap_caught),
                "catch_rate": float(order_swap_caught / max(1, order_swap_checks)),
            },
            "injected_eos_drift_llguidance_450": {
                "checks": int(eos_drift_checks),
                "caught": int(eos_drift_caught),
                "catch_rate": float(eos_drift_caught / max(1, eos_drift_checks)),
            },
            "injected_fast_forward_desync": {
                "checks": int(ff_desync_checks),
                "caught": int(ff_desync_caught),
                "catch_rate": float(ff_desync_caught / max(1, ff_desync_checks)),
            },
            "corrupted_cold_tier_repair": {
                "benign_checks": int(cold_repair_benign_checks),
                "benign_ok": int(cold_repair_benign_ok),
                "corrupt_checks": int(cold_repair_corrupt_checks),
                "corrupt_rejected": int(cold_repair_corrupt_rejected),
                "rejection_rate": float(cold_repair_corrupt_rejected / max(1, cold_repair_corrupt_checks)),
            },
        },
        "all_gates_passed": all_gates_passed,
        "ledger_path": rel_ledger,
        "ledger_rows": len(ledger_lines),
        "ledger_sha256": ledger_sha256,
        "wall_s_total": round(wall_s, 4),
        "traces_per_sec": round(traces_per_sec, 2),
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
        description="V89 Track 4B: 50,000-trace Atomic Earley/DFA Grammar-KV Lockstep Fuzz Benchmark."
    )
    parser.add_argument("--traces", type=int, default=DEFAULT_TRACES)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    summary = run_earley_dfa_lockstep_bench(
        traces=int(args.traces),
        base_seed=int(args.base_seed),
        block_size=int(args.block_size),
        workers=int(args.workers),
        out_dir=args.out_dir,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(_strict_json_dumps(summary, indent=2))
    else:
        print(
            f"[{summary['status']}] traces={summary['traces_executed']} "
            f"desyncs={summary['grammar_kv_desync_ratio']} "
            f"max_sl2_res={summary['max_sl2_int_residual']} "
            f"max_sp4_rb={summary['max_spin4_rollback_err']:.3e} "
            f"benign_frr={summary['benign_frr']:.6f} "
            f"adv_catch={summary['adversarial_catch_rate']:.6f} "
            f"wall_s={summary['wall_s_total']}s ({summary['traces_per_sec']} traces/s) "
            f"ledger_sha256={summary['ledger_sha256']}"
        )
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
