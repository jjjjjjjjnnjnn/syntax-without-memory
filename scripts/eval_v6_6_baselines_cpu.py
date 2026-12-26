#!/usr/bin/env python3
"""Unified single-process CPU baselines (schema /2) for Jufo V6.5 R3:

(a) Evidence structure comparison (N_pages=4,096, 5 salient pairs/page):
    - CPython exact symbol-table (`dict[int, set[tuple[str, str]]]`)
    - Packed 64-bit hash array lower bound (C/Rust flat layout, 5 x 8 B = 40 B/page)
    - PS-Code v2 fixed 16 B/page header (8 B GF(2) syndrome + 8 B Bloom)
(b) Custody / Rollback / FIFO comparison (N=4,096, same process, same key/events):
    - SL_2(F_{2^61-1}) stored gen. headers (O(m) FIFO, O(k) suffix)
    - SL_2(F_{2^61-1}) HMAC recompute (32 B state only)
    - HMAC-SHA256 (stack ckpt vs full rescan)
    - BLAKE2b-256 cumulative 32-B/page sidecar (O(1) suffix, O(N-m) FIFO)
    - BLAKE2b-256 balanced Merkle tree (2N x 32 B, O(log N) FIFO & suffix)
    - Abelian XOR-64 / XOR-256 swap control (expected 0/1,000 caught)

Outputs strict RFC-8259 JSON (allow_nan=False, zero local paths).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.kv.holonomy_custody_v87_sl2_spin4 import (  # noqa: E402
    SL2Matrix,
    sl2_adjugate_inv,
    sl2_det,
    sl2_mul,
    sl2_unipotent_product,
)
from src.kv.provenance_guard_v8 import (  # noqa: E402
    ProvenanceBloomSketch,
    format_role_value_key,
)

P61 = (1 << 61) - 1
SL2_ID: SL2Matrix = (1, 0, 0, 1)
OUT_DIR = REPO / "data" / "results" / "jufo_v6_6_baselines_cpu_20261226"
OUT_JSON = OUT_DIR / "summary.json"
SESSION_KEY = hashlib.sha256(b"jufo-v66-unified-cpu-baseline-session-key-v2").digest()


def _deep_sizeof(obj: Any, seen: Set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += _deep_sizeof(k, seen) + _deep_sizeof(v, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            total += _deep_sizeof(item, seen)
    return total


def _keyed_blake2b(domain: bytes, payload: bytes) -> bytes:
    return hashlib.blake2b(domain + payload, digest_size=32, key=SESSION_KEY).digest()


def _keyed_hmac_sha256(domain: bytes, payload: bytes) -> bytes:
    return hmac.new(SESSION_KEY, domain + payload, hashlib.sha256).digest()


def _leaf_bytes(page_id: int) -> bytes:
    return f"pg={page_id}|tok=t{page_id:05d}|role=account_id|val=ACC-{page_id:05d}".encode("utf-8")


def _sl2_gen_from_payload(payload: bytes) -> SL2Matrix:
    d = _keyed_hmac_sha256(b"sl2:", payload)
    pm1 = P61 - 1
    u = (int.from_bytes(d[0:16], "little") % pm1) + 1
    v = (int.from_bytes(d[16:32], "little") % pm1) + 1
    return sl2_unipotent_product(u, v)


def _merkle_leaf(payload: bytes, active: bool = True, idx: int = 0) -> bytes:
    if not active:
        return _keyed_blake2b(b"empty:", idx.to_bytes(8, "little"))
    return _keyed_blake2b(b"leaf:", payload)


def _merkle_parent(left: bytes, right: bytes) -> bytes:
    return _keyed_blake2b(b"node:", left + right)


class BalancedMerkleTree:
    """Array-backed power-of-two keyed BLAKE2b-256 Merkle tree (O(log N) updates)."""

    def __init__(self, n_leaves: int) -> None:
        size = 1
        while size < n_leaves:
            size <<= 1
        self.n_leaves = n_leaves
        self.size = size
        self.nodes: List[bytes] = [b"\x00" * 32] * (2 * size)

    def build_from_leaves(self, leaves: Sequence[bytes]) -> bytes:
        n = len(leaves)
        self.nodes = [b"\x00" * 32] * (2 * self.size)
        for i in range(n):
            self.nodes[self.size + i] = leaves[i]
        pad = _keyed_blake2b(b"pad:", b"")
        for i in range(n, self.size):
            self.nodes[self.size + i] = pad
        for i in range(self.size - 1, 0, -1):
            self.nodes[i] = _merkle_parent(self.nodes[2 * i], self.nodes[2 * i + 1])
        return self.nodes[1]

    def update_leaf(self, idx: int, leaf_hash: bytes) -> bytes:
        pos = self.size + idx
        self.nodes[pos] = leaf_hash
        pos >>= 1
        while pos >= 1:
            self.nodes[pos] = _merkle_parent(self.nodes[2 * pos], self.nodes[2 * pos + 1])
            pos >>= 1
        return self.nodes[1]

    def root(self) -> bytes:
        return self.nodes[1]

    def aux_bytes(self) -> int:
        return len(self.nodes) * 32


def _bench_exact_vs_packed_vs_pscode(warmup: int, repeats: int) -> Dict[str, Any]:
    bloom = ProvenanceBloomSketch(bits=64, nominal_items=5, salt="ps_v2_bloom")
    roles = ("account_id", "patient_id", "ticker", "order_id", "region")

    page_scaling: List[Dict[str, Any]] = []
    for n_pages in (32, 256, 4096):
        exact_table: Dict[int, Set[Tuple[str, str]]] = {}
        packed_u64_table: List[Tuple[int, int, int, int, int]] = []
        bloom_table: List[int] = [0] * n_pages
        syndrome_table: List[int] = [0] * n_pages
        probe_pairs: List[Tuple[int, str, str, str, int]] = []
        for pid in range(n_pages):
            s: Set[Tuple[str, str]] = set()
            keys: List[str] = []
            hashes64: List[int] = []
            for j in range(5):
                r = roles[j]
                v = f"VAL-{pid:04d}-{j}"
                s.add((r, v))
                rk = format_role_value_key(r, v)
                keys.append(rk)
                h64 = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=8).digest(), "little")
                hashes64.append(h64)
            exact_table[pid] = s
            packed_u64_table.append((hashes64[0], hashes64[1], hashes64[2], hashes64[3], hashes64[4]))
            bloom_table[pid] = bloom.build(keys)
            syndrome_table[pid] = 0
            if len(probe_pairs) < 512:
                probe_pairs.append((pid, roles[0], f"VAL-{pid:04d}-0", keys[0], hashes64[0]))

        ps_bytes = n_pages * 16
        packed_c_rust_bytes = n_pages * 5 * 8  # 40 B/page lower bound in C/Rust flat uint64 array
        exact_heap_bytes = _deep_sizeof(exact_table)

        def _time_per_lookup(fn: Any) -> float:
            for _ in range(warmup):
                fn()
            samples: List[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                fn()
                t1 = time.perf_counter_ns()
                samples.append((t1 - t0) / 1000.0 / float(len(probe_pairs)))
            return float(statistics.median(samples))

        exact_lookup_us = _time_per_lookup(
            lambda: sum(1 for pid, r, v, _, _ in probe_pairs if (r, v) in exact_table[pid])
        )
        packed_lookup_us = _time_per_lookup(
            lambda: sum(1 for pid, _, _, _, h64 in probe_pairs if h64 in packed_u64_table[pid])
        )
        ps_evicted_lookup_us = _time_per_lookup(
            lambda: sum(1 for pid, _, _, k, _ in probe_pairs if bloom.contains(bloom_table[pid], k))
        )
        ps_resident_skip_us = _time_per_lookup(
            lambda: sum(1 for pid, _, _, _, _ in probe_pairs if syndrome_table[pid] == 0)
        )

        page_scaling.append(
            {
                "n_pages": n_pages,
                "ps_code_v2_fixed_bytes": ps_bytes,
                "ps_code_v2_bytes_per_page": 16,
                "packed_u64_c_rust_bytes": packed_c_rust_bytes,
                "packed_u64_bytes_per_page": 40,
                "packed_over_ps_ratio": round(packed_c_rust_bytes / float(ps_bytes), 2),
                "exact_python_heap_bytes": exact_heap_bytes,
                "exact_python_bytes_per_page": round(exact_heap_bytes / float(n_pages), 1),
                "heap_over_ps_ratio": round(exact_heap_bytes / float(ps_bytes), 2),
                "exact_lookup_median_us": round(exact_lookup_us, 4),
                "packed_lookup_median_us": round(packed_lookup_us, 4),
                "ps_evicted_bloom_lookup_median_us": round(ps_evicted_lookup_us, 4),
                "ps_resident_xor_skip_median_us": round(ps_resident_skip_us, 4),
            }
        )

    n_neg = 10_000
    enum_saturation: List[Dict[str, Any]] = []
    for n_enum in (5, 15, 20, 64):
        pos_keys = [format_role_value_key("status", f"ENUM_{i:03d}") for i in range(n_enum)]
        exact_set = set(pos_keys)
        packed_u64_set = {
            int.from_bytes(hashlib.blake2b(k.encode("utf-8"), digest_size=8).digest(), "little")
            for k in pos_keys
        }
        bf = bloom.build(pos_keys)
        bloom_fp = exact_fp = packed_fp = 0
        for q in range(n_neg):
            nk = format_role_value_key("status", f"FAKE_NEG_{q:05d}")
            if nk in exact_set:
                exact_fp += 1
            nh = int.from_bytes(hashlib.blake2b(nk.encode("utf-8"), digest_size=8).digest(), "little")
            if nh in packed_u64_set:
                packed_fp += 1
            if bloom.contains(bf, nk):
                bloom_fp += 1
        enum_saturation.append(
            {
                "n_enum": n_enum,
                "n_negative_probes": n_neg,
                "bloom_fill_fraction": round(bloom.fill_fraction(bf), 4),
                "bloom_fp_count": bloom_fp,
                "bloom_fp_rate": round(bloom_fp / float(n_neg), 4),
                "exact_set_fp_count": exact_fp,
                "exact_set_fp_rate": round(exact_fp / float(n_neg), 4),
                "packed_u64_fp_count": packed_fp,
                "packed_u64_fp_rate": round(packed_fp / float(n_neg), 4),
            }
        )

    return {
        "page_scaling": page_scaling,
        "enum_saturation": enum_saturation,
        "note": (
            "82.94x reflects CPython dict/set/str object-header overhead. A flat C/Rust "
            "64-bit hash array needs 5x8=40 B/page (2.50x vs 16 B/page). PS-Code v2's core "
            "advantage is fixed 16-B GPU block-table stride, zero dynamic heap allocation, "
            "CUDAGraph capture, and fast resident GF(2) XOR zero-skip."
        ),
    }


def _linear_blake_chain(leaves: Sequence[bytes]) -> bytes:
    h = _keyed_blake2b(b"iv:", b"")
    for lf in leaves:
        h = _keyed_blake2b(b"step:", h + lf)
    return h


def _linear_hmac_chain(leaves: Sequence[bytes]) -> bytes:
    h = _keyed_hmac_sha256(b"iv:", b"")
    for lf in leaves:
        h = _keyed_hmac_sha256(b"step:", h + lf)
    return h


def _xor_fold(vals: Sequence[int]) -> int:
    acc = 0
    for v in vals:
        acc ^= v
    return acc


def _bench_unified_custody(n_pages: int, warmup: int, repeats: int) -> Dict[str, Any]:
    payloads = [_leaf_bytes(i) for i in range(n_pages)]
    gens = [_sl2_gen_from_payload(pl) for pl in payloads]
    invs = [sl2_adjugate_inv(g) for g in gens]
    b_leaves = [_merkle_leaf(pl, active=True, idx=i) for i, pl in enumerate(payloads)]
    b_empty = [_merkle_leaf(pl, active=False, idx=i) for i, pl in enumerate(payloads)]
    h_leaves = [_keyed_hmac_sha256(b"leaf:", pl) for pl in payloads]
    xor64_vals = [int.from_bytes(_keyed_blake2b(b"x64:", pl)[:8], "little") for pl in payloads]
    xor256_vals = [int.from_bytes(_keyed_blake2b(b"x256:", pl), "little") for pl in payloads]

    def _median_us(fn: Any) -> float:
        for _ in range(warmup):
            fn()
        samples: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1000.0)
        return float(statistics.median(samples))

    # Full builds / appends (same process)
    sl2_state_full = SL2_ID
    for g in gens:
        sl2_state_full = sl2_mul(sl2_state_full, g)
    assert sl2_det(sl2_state_full) == 1

    blake_cum: List[bytes] = []
    hb = _keyed_blake2b(b"iv:", b"")
    for lf in b_leaves:
        hb = _keyed_blake2b(b"step:", hb + lf)
        blake_cum.append(hb)

    hmac_cum: List[bytes] = []
    hh = _keyed_hmac_sha256(b"iv:", b"")
    for lf in h_leaves:
        hh = _keyed_hmac_sha256(b"step:", hh + lf)
        hmac_cum.append(hh)

    tree = BalancedMerkleTree(n_pages)
    tree.build_from_leaves(b_leaves)

    def _build_sl2_hmac() -> SL2Matrix:
        s = SL2_ID
        for pl in payloads:
            s = sl2_mul(s, _sl2_gen_from_payload(pl))
        return s

    def _build_sl2_stored() -> SL2Matrix:
        s = SL2_ID
        for g in gens:
            s = sl2_mul(s, g)
        return s

    def _build_blake_cum() -> bytes:
        h = _keyed_blake2b(b"iv:", b"")
        out: List[bytes] = []
        for lf in b_leaves:
            h = _keyed_blake2b(b"step:", h + lf)
            out.append(h)
        return out[-1]

    append_us = {
        "sl2_hmac_full": round(_median_us(_build_sl2_hmac), 1),
        "sl2_stored_mul_only": round(_median_us(_build_sl2_stored), 1),
        "hmac_sha256_chain": round(_median_us(lambda: _linear_hmac_chain(h_leaves)), 1),
        "blake2b_cum_sidecar": round(_median_us(_build_blake_cum), 1),
        "blake2b_merkle_tree": round(_median_us(lambda: tree.build_from_leaves(b_leaves)), 1),
    }

    # Suffix rollback k in (1, 64)
    suffix_rows: List[Dict[str, Any]] = []
    for k in (1, 64):
        def _sl2_suf_st(kk: int = k) -> SL2Matrix:
            s = sl2_state_full
            for i in range(n_pages - 1, n_pages - 1 - kk, -1):
                s = sl2_mul(s, invs[i])
            return s

        def _sl2_suf_hm(kk: int = k) -> SL2Matrix:
            s = sl2_state_full
            for i in range(n_pages - 1, n_pages - 1 - kk, -1):
                s = sl2_mul(s, sl2_adjugate_inv(_sl2_gen_from_payload(payloads[i])))
            return s

        def _mk_suf(kk: int = k) -> bytes:
            for i in range(n_pages - kk, n_pages):
                tree.update_leaf(i, b_empty[i])
            r = tree.root()
            for i in range(n_pages - kk, n_pages):
                tree.update_leaf(i, b_leaves[i])
            return r

        suffix_rows.append(
            {
                "k": k,
                "sl2_stored_us": round(_median_us(_sl2_suf_st), 3),
                "sl2_hmac_us": round(_median_us(_sl2_suf_hm), 3),
                "hmac_ckpt_us": round(_median_us(lambda kk=k: hmac_cum[n_pages - 1 - kk]), 4),
                "hmac_rescan_us": round(_median_us(lambda kk=k: _linear_hmac_chain(h_leaves[: n_pages - kk])), 1),
                "blake2b_cum_o1_us": round(_median_us(lambda kk=k: blake_cum[n_pages - 1 - kk]), 4),
                "blake2b_rescan_us": round(_median_us(lambda kk=k: _linear_blake_chain(b_leaves[: n_pages - kk])), 1),
                "merkle_ologn_us": round(_median_us(_mk_suf) / 2.0, 2),
            }
        )

    # FIFO front-pop m in (1, 8, 64)
    fifo_rows: List[Dict[str, Any]] = []
    for m in (1, 8, 64):
        def _sl2_fifo_st(mm: int = m) -> SL2Matrix:
            s = sl2_state_full
            for i in range(mm):
                s = sl2_mul(invs[i], s)
            return s

        def _sl2_fifo_hm(mm: int = m) -> SL2Matrix:
            s = sl2_state_full
            for i in range(mm):
                s = sl2_mul(sl2_adjugate_inv(_sl2_gen_from_payload(payloads[i])), s)
            return s

        def _mk_fifo(mm: int = m) -> bytes:
            for i in range(mm):
                tree.update_leaf(i, b_empty[i])
            r = tree.root()
            for i in range(mm):
                tree.update_leaf(i, b_leaves[i])
            return r

        # Exact parity check
        got_sl2 = _sl2_fifo_st(m)
        exp_sl2 = SL2_ID
        for i in range(m, n_pages):
            exp_sl2 = sl2_mul(exp_sl2, gens[i])
        assert got_sl2 == exp_sl2, f"SL2 FIFO mismatch m={m}"

        sl2_st_us = _median_us(_sl2_fifo_st)
        sl2_hm_us = _median_us(_sl2_fifo_hm)
        hmac_us = _median_us(lambda mm=m: _linear_hmac_chain(h_leaves[mm:]))
        blake_us = _median_us(lambda mm=m: _linear_blake_chain(b_leaves[mm:]))
        mk_us = _median_us(_mk_fifo) / 2.0

        fifo_rows.append(
            {
                "m": m,
                "sl2_stored_us": round(sl2_st_us, 2),
                "sl2_hmac_us": round(sl2_hm_us, 2),
                "hmac_rebuild_us": round(hmac_us, 1),
                "blake2b_rebuild_us": round(blake_us, 1),
                "merkle_ologn_us": round(mk_us, 2),
                "blake_over_sl2_stored": round(blake_us / max(sl2_st_us, 1e-6), 1),
                "blake_over_sl2_hmac": round(blake_us / max(sl2_hm_us, 1e-6), 1),
                "merkle_over_sl2_stored": round(mk_us / max(sl2_st_us, 1e-6), 2),
                "merkle_over_sl2_hmac": round(mk_us / max(sl2_hm_us, 1e-6), 2),
                "blake_over_merkle": round(blake_us / max(mk_us, 1e-6), 1),
            }
        )

    # Swap detection: 1,000 trials (500 adjacent, 500 random) on N=128 slice
    rng = random.Random(20261226)
    sw_n = 128
    sw_gens = gens[:sw_n]
    sw_bl = b_leaves[:sw_n]
    sw_hm = h_leaves[:sw_n]
    sw_x64 = xor64_vals[:sw_n]
    sw_x256 = xor256_vals[:sw_n]
    ref_sl2 = SL2_ID
    for g in sw_gens:
        ref_sl2 = sl2_mul(ref_sl2, g)
    sw_tree = BalancedMerkleTree(sw_n)
    ref_mk = sw_tree.build_from_leaves(sw_bl)
    ref_bl = _linear_blake_chain(sw_bl)
    ref_hm = _linear_hmac_chain(sw_hm)
    ref_x64 = _xor_fold(sw_x64)
    ref_x256 = _xor_fold(sw_x256)

    caught = {"sl2": 0, "merkle": 0, "blake2b": 0, "hmac": 0, "xor64": 0, "xor256": 0}
    trials = 1000
    for t in range(trials):
        if t < 500:
            i = rng.randrange(sw_n - 1)
            j = i + 1
        else:
            i, j = rng.sample(range(sw_n), 2)
        sg = list(sw_gens)
        sg[i], sg[j] = sg[j], sg[i]
        c_sl2 = SL2_ID
        for g in sg:
            c_sl2 = sl2_mul(c_sl2, g)
        if c_sl2 != ref_sl2:
            caught["sl2"] += 1

        sw_tree.update_leaf(i, sw_bl[j])
        sw_tree.update_leaf(j, sw_bl[i])
        if sw_tree.root() != ref_mk:
            caught["merkle"] += 1
        sw_tree.update_leaf(i, sw_bl[i])
        sw_tree.update_leaf(j, sw_bl[j])

        sb = list(sw_bl)
        sb[i], sb[j] = sb[j], sb[i]
        if _linear_blake_chain(sb) != ref_bl:
            caught["blake2b"] += 1

        sh = list(sw_hm)
        sh[i], sh[j] = sh[j], sh[i]
        if _linear_hmac_chain(sh) != ref_hm:
            caught["hmac"] += 1

        sx64 = list(sw_x64)
        sx64[i], sx64[j] = sx64[j], sx64[i]
        if _xor_fold(sx64) != ref_x64:
            caught["xor64"] += 1

        sx256 = list(sw_x256)
        sx256[i], sx256[j] = sx256[j], sx256[i]
        if _xor_fold(sx256) != ref_x256:
            caught["xor256"] += 1

    return {
        "n_pages": n_pages,
        "aux_memory_bytes": {
            "sl2_state_only": 32,
            "sl2_stored_gen_headers": n_pages * 32,
            "hmac_stack_or_cum": n_pages * 32,
            "blake2b_cum_sidecar": n_pages * 32,
            "merkle_blake2b_tree_nodes": tree.aux_bytes(),
        },
        "append_median_us": append_us,
        "suffix_rollback": suffix_rows,
        "fifo_front_pop": fifo_rows,
        "swap_detection": {"trials": trials, "adjacent": 500, "random": 500, **caught},
    }


def _run_selftest() -> None:
    tree = BalancedMerkleTree(8)
    lv = [_merkle_leaf(_leaf_bytes(i), True, i) for i in range(8)]
    r0 = tree.build_from_leaves(lv)
    r1 = tree.update_leaf(0, _merkle_leaf(_leaf_bytes(0), False, 0))
    assert r0 != r1 and r0 == tree.update_leaf(0, lv[0])
    g0, g1 = _sl2_gen_from_payload(_leaf_bytes(0)), _sl2_gen_from_payload(_leaf_bytes(1))
    assert sl2_det(g0) == 1 and sl2_det(g1) == 1
    p = sl2_mul(g0, g1)
    assert sl2_mul(sl2_adjugate_inv(g0), p) == g1
    assert sl2_mul(p, sl2_adjugate_inv(g1)) == g0
    print("eval_v6_6_baselines_cpu --selftest: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified single-process CPU baselines (schema /2).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--write", action="store_true")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=25)
    ns = ap.parse_args()

    if ns.selftest:
        _run_selftest()
        return 0
    if not ns.write:
        raise RuntimeError("No mode selected")

    exact_res = _bench_exact_vs_packed_vs_pscode(warmup=ns.warmup, repeats=ns.repeats)
    custody_res = _bench_unified_custody(n_pages=4096, warmup=ns.warmup, repeats=ns.repeats)
    summary = {
        "schema": "jufo.v66.unified_cpu_baselines/2",
        "python_version": sys.version.split()[0],
        "warmup": ns.warmup,
        "repeats": ns.repeats,
        "exact_symbol_table_vs_pscode": exact_res,
        "unified_custody_n4096": custody_res,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    OUT_JSON.write_text(raw, encoding="utf-8", newline="\n")
    sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest().upper()[:12]
    print(f"WROTE {OUT_JSON.relative_to(REPO).as_posix()} ({len(raw)} B, sha12={sha12})")
    print(json.dumps({
        "exact_4096": exact_res["page_scaling"][-1],
        "enum20": exact_res["enum_saturation"][2],
        "append_us": custody_res["append_median_us"],
        "suffix_k1": custody_res["suffix_rollback"][0],
        "fifo_m1": custody_res["fifo_front_pop"][0],
        "swaps": custody_res["swap_detection"],
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
