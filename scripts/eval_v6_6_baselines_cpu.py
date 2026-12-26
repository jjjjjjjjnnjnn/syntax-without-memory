#!/usr/bin/env python3
"""Measured CPU baselines for Jufo V6.5 revision loop:

1. CPU Exact Symbol-Table (dict[int, set[tuple[str, str]]]) vs PS-Code v2 (16 B/page).
2. Balanced Keyed BLAKE2b-256 Merkle Tree (O(log N) FIFO update) vs
   SL_2(F_{2^61-1}) (O(m) left-inverse FIFO pop) vs Linear Keyed BLAKE2b (O(N-m)).

Outputs strict RFC-8259 JSON (allow_nan=False, zero local paths).
"""
from __future__ import annotations

import argparse
import hashlib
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
SESSION_KEY = hashlib.sha256(b"jufo-v66-cpu-baseline-session-key-v1").digest()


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


def _keyed_blake2b_hash(domain: bytes, payload: bytes) -> bytes:
    return hashlib.blake2b(domain + payload, digest_size=32, key=SESSION_KEY).digest()


def _leaf_bytes(page_id: int) -> bytes:
    return f"pg={page_id}|tok=t{page_id:05d}|role=account_id|val=ACC-{page_id:05d}".encode("utf-8")


def _sl2_gen_from_page(page_id: int) -> SL2Matrix:
    d = _keyed_blake2b_hash(b"sl2:", _leaf_bytes(page_id))
    pm1 = P61 - 1
    u = (int.from_bytes(d[0:16], "little") % pm1) + 1
    v = (int.from_bytes(d[16:32], "little") % pm1) + 1
    return sl2_unipotent_product(u, v)


def _merkle_leaf(page_id: int, active: bool = True) -> bytes:
    if not active:
        return _keyed_blake2b_hash(b"empty:", page_id.to_bytes(8, "little"))
    return _keyed_blake2b_hash(b"leaf:", _leaf_bytes(page_id))


def _merkle_parent(left: bytes, right: bytes) -> bytes:
    return _keyed_blake2b_hash(b"node:", left + right)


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
        pad = _keyed_blake2b_hash(b"pad:", b"")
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


def _bench_exact_vs_pscode(warmup: int, repeats: int) -> Dict[str, Any]:
    bloom = ProvenanceBloomSketch(bits=64, nominal_items=5, salt="ps_v2_bloom")
    roles = ("account_id", "patient_id", "ticker", "order_id", "region")

    page_scaling: List[Dict[str, Any]] = []
    for n_pages in (32, 256, 4096):
        exact_table: Dict[int, Set[Tuple[str, str]]] = {}
        bloom_table: List[int] = [0] * n_pages
        syndrome_table: List[int] = [0] * n_pages
        probe_pairs: List[Tuple[int, str, str, str]] = []
        for pid in range(n_pages):
            s: Set[Tuple[str, str]] = set()
            keys: List[str] = []
            for j in range(5):
                r = roles[j]
                v = f"VAL-{pid:04d}-{j}"
                s.add((r, v))
                keys.append(format_role_value_key(r, v))
            exact_table[pid] = s
            bloom_table[pid] = bloom.build(keys)
            # Resident GF(2) delta = 0
            syndrome_table[pid] = 0
            if len(probe_pairs) < 512:
                probe_pairs.append((pid, roles[0], f"VAL-{pid:04d}-0", keys[0]))

        ps_bytes = n_pages * 16  # 8 B GF(2) syndrome + 8 B Bloom header
        exact_heap_bytes = _deep_sizeof(exact_table)
        exact_bytes_per_page = exact_heap_bytes / float(n_pages)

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
            lambda: sum(1 for pid, r, v, _ in probe_pairs if (r, v) in exact_table[pid])
        )
        ps_evicted_lookup_us = _time_per_lookup(
            lambda: sum(1 for pid, _, _, k in probe_pairs if bloom.contains(bloom_table[pid], k))
        )
        ps_resident_skip_us = _time_per_lookup(
            lambda: sum(1 for pid, _, _, _ in probe_pairs if syndrome_table[pid] == 0)
        )

        page_scaling.append(
            {
                "n_pages": n_pages,
                "ps_code_v2_fixed_bytes": ps_bytes,
                "ps_code_v2_bytes_per_page": 16,
                "exact_python_heap_bytes": exact_heap_bytes,
                "exact_python_bytes_per_page": round(exact_bytes_per_page, 1),
                "heap_over_ps_ratio": round(exact_heap_bytes / float(ps_bytes), 2),
                "exact_lookup_median_us": round(exact_lookup_us, 4),
                "ps_evicted_bloom_lookup_median_us": round(ps_evicted_lookup_us, 4),
                "ps_resident_xor_skip_median_us": round(ps_resident_skip_us, 4),
            }
        )

    # Enum saturation comparison: 10,000 negative probes per enum size
    n_neg = 10_000
    enum_saturation: List[Dict[str, Any]] = []
    for n_enum in (5, 15, 20, 64):
        pos_keys = [format_role_value_key("status", f"ENUM_{i:03d}") for i in range(n_enum)]
        exact_set = set(pos_keys)
        bf = bloom.build(pos_keys)
        bloom_fp = 0
        exact_fp = 0
        for q in range(n_neg):
            neg_key = format_role_value_key("status", f"FAKE_NEG_{q:05d}")
            if neg_key in exact_set:
                exact_fp += 1
            if bloom.contains(bf, neg_key):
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
            }
        )

    return {
        "page_scaling": page_scaling,
        "enum_saturation": enum_saturation,
        "note": (
            "In-process CPU Python dict+set exact symbol table eliminates Bloom FP (0.00%) "
            "with ~KiB-to-MiB heap footprint, whereas PS-Code v2 keeps constant 16 B/page "
            "contiguous metadata suitable for fixed-stride GPU block tables, CUDAGraph capture, "
            "zero heap allocation, and O(1) resident GF(2) zero-skip."
        ),
    }


def _linear_blake_chain(leaves: Sequence[bytes]) -> bytes:
    h = _keyed_blake2b_hash(b"iv:", b"")
    for lf in leaves:
        h = _keyed_blake2b_hash(b"step:", h + lf)
    return h


def _bench_merkle_vs_sl2_vs_linear(n_pages: int, warmup: int, repeats: int) -> Dict[str, Any]:
    gens = [_sl2_gen_from_page(i) for i in range(n_pages)]
    invs = [sl2_adjugate_inv(g) for g in gens]
    leaves = [_merkle_leaf(i, active=True) for i in range(n_pages)]
    empty_leaves = [_merkle_leaf(i, active=False) for i in range(n_pages)]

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

    # Full build
    sl2_state_full = SL2_ID
    for g in gens:
        sl2_state_full = sl2_mul(sl2_state_full, g)
    assert sl2_det(sl2_state_full) == 1

    def _build_sl2_stored() -> SL2Matrix:
        s = SL2_ID
        for g in gens:
            s = sl2_mul(s, g)
        return s

    tree = BalancedMerkleTree(n_pages)
    tree.build_from_leaves(leaves)

    sl2_build_us = _median_us(_build_sl2_stored)
    merkle_build_us = _median_us(lambda: tree.build_from_leaves(leaves))
    linear_build_us = _median_us(lambda: _linear_blake_chain(leaves))

    # FIFO front-pop m in (1, 8, 64)
    fifo_rows: List[Dict[str, Any]] = []
    for m in (1, 8, 64):
        def _sl2_fifo_stored(mm: int = m) -> SL2Matrix:
            s = sl2_state_full
            for i in range(mm):
                s = sl2_mul(invs[i], s)
            return s

        def _sl2_fifo_hmac(mm: int = m) -> SL2Matrix:
            s = sl2_state_full
            for i in range(mm):
                inv_i = sl2_adjugate_inv(_sl2_gen_from_page(i))
                s = sl2_mul(inv_i, s)
            return s

        def _merkle_fifo(mm: int = m) -> bytes:
            for i in range(mm):
                tree.update_leaf(i, empty_leaves[i])
            r = tree.root()
            # Restore leaves for repeatable timing
            for i in range(mm):
                tree.update_leaf(i, leaves[i])
            return r

        # Verify parity of SL_2 FIFO against direct suffix product once
        got_sl2 = _sl2_fifo_stored(m)
        exp_sl2 = SL2_ID
        for i in range(m, n_pages):
            exp_sl2 = sl2_mul(exp_sl2, gens[i])
        assert got_sl2 == exp_sl2, f"SL_2 FIFO parity failed for m={m}"

        # Measure single forward FIFO update cleanly for Merkle (divide restore pair by 2)
        sl2_st_us = _median_us(_sl2_fifo_stored)
        sl2_hm_us = _median_us(_sl2_fifo_hmac)
        mk_pair_us = _median_us(_merkle_fifo)
        mk_us = mk_pair_us / 2.0
        lin_us = _median_us(lambda mm=m: _linear_blake_chain(leaves[mm:]))

        fifo_rows.append(
            {
                "m": m,
                "sl2_stored_inv_us": round(sl2_st_us, 3),
                "sl2_hmac_recompute_us": round(sl2_hm_us, 3),
                "merkle_blake2b_ologn_us": round(mk_us, 3),
                "linear_blake2b_rebuild_us": round(lin_us, 3),
                "merkle_over_sl2_stored_ratio": round(mk_us / max(sl2_st_us, 1e-6), 2),
                "merkle_over_sl2_hmac_ratio": round(mk_us / max(sl2_hm_us, 1e-6), 2),
                "linear_over_merkle_ratio": round(lin_us / max(mk_us, 1e-6), 2),
            }
        )

    # Suffix-rollback k in (1, 64)
    suffix_rows: List[Dict[str, Any]] = []
    for k in (1, 64):
        def _sl2_suf_stored(kk: int = k) -> SL2Matrix:
            s = sl2_state_full
            for i in range(n_pages - 1, n_pages - 1 - kk, -1):
                s = sl2_mul(s, invs[i])
            return s

        def _merkle_suf(kk: int = k) -> bytes:
            for i in range(n_pages - kk, n_pages):
                tree.update_leaf(i, empty_leaves[i])
            r = tree.root()
            for i in range(n_pages - kk, n_pages):
                tree.update_leaf(i, leaves[i])
            return r

        suffix_rows.append(
            {
                "k": k,
                "sl2_stored_inv_us": round(_median_us(_sl2_suf_stored), 3),
                "merkle_blake2b_ologn_us": round(_median_us(_merkle_suf) / 2.0, 3),
                "linear_blake2b_rebuild_us": round(_median_us(lambda kk=k: _linear_blake_chain(leaves[: n_pages - kk])), 3),
            }
        )

    # Swap detection: 1,000 trials (500 adjacent, 500 random) on N=128 slice for speed
    rng = random.Random(20261226)
    sw_n = 128
    sw_gens = gens[:sw_n]
    sw_leaves = leaves[:sw_n]
    ref_sl2 = SL2_ID
    for g in sw_gens:
        ref_sl2 = sl2_mul(ref_sl2, g)
    sw_tree = BalancedMerkleTree(sw_n)
    ref_mk = sw_tree.build_from_leaves(sw_leaves)
    ref_lin = _linear_blake_chain(sw_leaves)
    sl2_det_ok = mk_det_ok = lin_det_ok = 0
    trials = 1000
    for t in range(trials):
        if t < 500:
            i = rng.randrange(sw_n - 1)
            j = i + 1
        else:
            i, j = rng.sample(range(sw_n), 2)
        sg = list(sw_gens)
        sg[i], sg[j] = sg[j], sg[i]
        cand_sl2 = SL2_ID
        for g in sg:
            cand_sl2 = sl2_mul(cand_sl2, g)
        if cand_sl2 != ref_sl2:
            sl2_det_ok += 1

        sw_tree.update_leaf(i, sw_leaves[j])
        sw_tree.update_leaf(j, sw_leaves[i])
        if sw_tree.root() != ref_mk:
            mk_det_ok += 1
        sw_tree.update_leaf(i, sw_leaves[i])
        sw_tree.update_leaf(j, sw_leaves[j])

        sl = list(sw_leaves)
        sl[i], sl[j] = sl[j], sl[i]
        if _linear_blake_chain(sl) != ref_lin:
            lin_det_ok += 1

    return {
        "n_pages": n_pages,
        "aux_memory_bytes": {
            "sl2_state_only": 32,
            "sl2_with_stored_gen_headers": n_pages * 32,
            "merkle_blake2b_tree_nodes": tree.aux_bytes(),
            "linear_blake2b_state_only": 32,
        },
        "build_median_us": {
            "sl2_stored_mul_only": round(sl2_build_us, 2),
            "merkle_blake2b_tree": round(merkle_build_us, 2),
            "linear_blake2b_chain": round(linear_build_us, 2),
        },
        "fifo_front_pop": fifo_rows,
        "suffix_rollback": suffix_rows,
        "swap_detection": {
            "trials": trials,
            "adjacent": 500,
            "random": 500,
            "sl2_caught": sl2_det_ok,
            "merkle_blake2b_caught": mk_det_ok,
            "linear_blake2b_caught": lin_det_ok,
        },
    }


def _run_selftest() -> None:
    tree = BalancedMerkleTree(8)
    lv = [_merkle_leaf(i, True) for i in range(8)]
    r0 = tree.build_from_leaves(lv)
    r1 = tree.update_leaf(0, _merkle_leaf(0, False))
    assert r0 != r1
    r2 = tree.update_leaf(0, lv[0])
    assert r0 == r2

    g0, g1 = _sl2_gen_from_page(0), _sl2_gen_from_page(1)
    assert sl2_det(g0) == 1 and sl2_det(g1) == 1
    prod = sl2_mul(g0, g1)
    assert sl2_mul(sl2_adjugate_inv(g0), prod) == g1
    assert sl2_mul(prod, sl2_adjugate_inv(g1)) == g0
    print("eval_v6_6_baselines_cpu --selftest: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure Exact Symbol-Table & Balanced Merkle Tree CPU baselines.")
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

    exact_res = _bench_exact_vs_pscode(warmup=ns.warmup, repeats=ns.repeats)
    merkle_res = _bench_merkle_vs_sl2_vs_linear(n_pages=4096, warmup=ns.warmup, repeats=ns.repeats)
    summary = {
        "schema": "jufo.v66.cpu_exact_and_merkle_baselines/1",
        "python_version": sys.version.split()[0],
        "warmup": ns.warmup,
        "repeats": ns.repeats,
        "exact_symbol_table_vs_pscode": exact_res,
        "merkle_vs_sl2_vs_linear_blake2b": merkle_res,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    OUT_JSON.write_text(raw, encoding="utf-8", newline="\n")
    sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest().upper()[:12]
    print(f"WROTE {OUT_JSON.relative_to(REPO).as_posix()} ({len(raw)} B, sha12={sha12})")
    print(json.dumps({"exact_4096": exact_res["page_scaling"][-1], "enum20": exact_res["enum_saturation"][2], "fifo_m1": merkle_res["fifo_front_pop"][0], "swaps": merkle_res["swap_detection"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
