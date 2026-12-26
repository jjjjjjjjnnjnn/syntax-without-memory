#!/usr/bin/env python3
"""V92 Security & Allocator Custody: Keyed Engram Dictionaries (`arXiv:2612.15100`) & Partial KV Rollback.

Clean-room V92 module (ZERO edits to V85-V91 modules, `formal/lean4/*`, or Frozen Paths):

1. **Keyed vs Deterministic Dynamic KV/``Engram`` Table (``DynamicKVEngramTableV92``):**
   - Empirically validates Yingchareonthawornchai & Zuzic (`arXiv:2612.15100`, Theorems 1.1-1.3):
     deterministic linear-space dynamic dictionaries suffer worst-case probe amplification and
     eviction collision cascades under adaptive Pinning / Chase-Replay adversarial workloads,
     whereas per-sequence cryptographically keyed tables (4-round Feistel + SipHash-2-4 seeded
     by ``OmegaServingFabricV91._derive_seq_session_key``) preserve expected ``O(1)`` inserts,
     strictly ``<= 3`` worst-case lookup probes, and ``0`` eviction collision cascades.

2. **Real-Model Partial Mid-Stream Rollback & Live Allocator Custody Harness (``RealModelPartialRollbackAllocatorHarnessV92``):**
   - Integrates ``OmegaServingFabricV91`` (``C=16`` paged sidecar: ``32 B`` FP32 ``Spin(4)`` +
     ``32 B`` exact ``SL_2(F_{2^61-1})``) with real offline HuggingFace KV caches
     (``models/MiniCPM5-2B`` / ``models/Hermes-3-Llama-3.2-3B``, strictly ``local_files_only=True``,
     ``bfloat16``, ``output_hidden_states=False``, sliced logits ``[:, -1:, :]``, and immediate
     intermediate-tensor cleanup so ``peak_vram_mb <= 5,800 MiB << 6,656 MiB``) or deterministic
     mock transformer ``DynamicCache`` tensors on CPU / ``--dry-run``.
   - Captures full before/after physical allocator & page-table snapshots (``free_pages``,
     ``refcounts``, ``block_table``, ``slot_mapping``, ``resident_pages``, ``SL_2`` determinants,
     ``Spin(4)`` unit norms, and bit-exact KV payload SHA-256) across partial mid-stream
     rollbacks ``k in (1, 5, 16, 17, 31)`` plus copy-on-write RadixAttention prefix fork isolation.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
from pathlib import Path
import random
import re
import struct
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_SESSION_KEY,
    DEFAULT_VRAM_CAP_MB,
    normalize_session_key,
    sl2_det,
    sl2_residual,
    spin4_so4_distance,
)
from .holonomy_custody_v89_lockstep import (
    L2_SYNTAX_FORCED,
    L3_SEMANTIC_PAYLOAD,
    SPIN4_LOCKSTEP_TOL,
)
from .omega_serving_fabric_v91 import (
    PAGE_TOKENS_C,
    SIDECAR_BYTES_PER_PAGE,
    OmegaServingFabricV91,
    _derive_seq_session_key,
)

__all__ = [
    "SCHEMA_VERSION",
    "TABLE_MODES",
    "DEFAULT_ROLLBACK_KS",
    "DEFAULT_LOCAL_MODEL_PRIORITY_V92",
    "TARGET_VRAM_MIB_V92",
    "WDDM_VRAM_CAP_MIB",
    "WEIGHT_CAP_MIB_V92",
    "scrub_local_paths",
    "siphash_2_4_u64",
    "siphash_2_4_bytes",
    "feistel_permute_bits",
    "feistel_invert_bits",
    "DynamicKVEngramTableV92",
    "run_pinning_chase_replay_benchmark_v92",
    "compute_kv_cache_sha256",
    "clone_kv_cache",
    "crop_kv_cache_inplace",
    "kv_cache_seq_len",
    "capture_allocator_snapshot",
    "select_and_load_local_hf_model_v92",
    "RealModelPartialRollbackAllocatorHarnessV92",
]

SCHEMA_VERSION = "jufo.v92.keyed_engram_custody/1"
TABLE_MODES: Tuple[str, ...] = ("unkeyed_deterministic", "keyed_feistel_siphash")
DEFAULT_ROLLBACK_KS: Tuple[int, ...] = (1, 5, 16, 17, 31)
DEFAULT_LOCAL_MODEL_PRIORITY_V92: Tuple[str, ...] = (
    "models/MiniCPM5-2B",
    "models/Hermes-3-Llama-3.2-3B",
)
TARGET_VRAM_MIB_V92: float = 5800.0
WDDM_VRAM_CAP_MIB: float = 6656.0
WEIGHT_CAP_MIB_V92: float = 5400.0

_U64_MASK: int = 0xFFFFFFFFFFFFFFFF
_TOMBSTONE = object()
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_PATH_SCRUB_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]" + r"Users[/\\][^\\/\s'\"]+|/home/[^/\s'\"]+|/Users/[^/\s'\"]+)",
    re.IGNORECASE,
)


def scrub_local_paths(text: str) -> str:
    """Scrub any local filesystem home or repository root paths from telemetry/error strings."""
    out = str(text)
    repo_str = str(_REPO_ROOT)
    if repo_str:
        out = out.replace(repo_str, "<REPO_ROOT>")
        out = out.replace(repo_str.replace("\\", "/"), "<REPO_ROOT>")
    home_str = str(Path.home())
    if home_str:
        out = out.replace(home_str, "<LOCAL_USER_DIR>")
        out = out.replace(home_str.replace("\\", "/"), "<LOCAL_USER_DIR>")
    out = _LOCAL_PATH_SCRUB_RE.sub("<LOCAL_USER_DIR>", out)
    return out


# =============================================================================
# 1. SipHash-2-4 + 4-Round Balanced Feistel Keyed Bijection (arXiv:2612.15100)
# =============================================================================


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    cand = max(2, int(n))
    if cand % 2 == 0 and cand > 2:
        cand += 1
    while not _is_prime(cand):
        cand += 2 if cand > 2 else 1
    return cand


def _rotl64(x: int, bits: int) -> int:
    return ((x << bits) | (x >> (64 - bits))) & _U64_MASK


def _sipround(v0: int, v1: int, v2: int, v3: int) -> Tuple[int, int, int, int]:
    v0 = (v0 + v1) & _U64_MASK
    v1 = _rotl64(v1, 13) ^ v0
    v0 = _rotl64(v0, 32)
    v2 = (v2 + v3) & _U64_MASK
    v3 = _rotl64(v3, 16) ^ v2
    v0 = (v0 + v3) & _U64_MASK
    v3 = _rotl64(v3, 21) ^ v0
    v2 = (v2 + v1) & _U64_MASK
    v1 = _rotl64(v1, 17) ^ v2
    v2 = _rotl64(v2, 32)
    return v0, v1, v2, v3


def siphash_2_4_u64(k0: int, k1: int, msg_u64: int, domain: int = 0) -> int:
    """Pure-Python exact SipHash-2-4 over an 8-byte word plus 1-byte domain tag."""
    v0 = 0x736F6D6570736575 ^ (k0 & _U64_MASK)
    v1 = 0x646F72616E646F6D ^ (k1 & _U64_MASK)
    v2 = 0x6C7967656E657261 ^ (k0 & _U64_MASK)
    v3 = 0x7465646279746573 ^ (k1 & _U64_MASK)

    m0 = (msg_u64 & _U64_MASK) ^ ((domain & 0xFF) << 56)
    v3 ^= m0
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0 ^= m0

    b_end = 8 << 56
    v3 ^= b_end
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0 ^= b_end

    v2 ^= 0xFF
    for _ in range(4):
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    return (v0 ^ v1 ^ v2 ^ v3) & _U64_MASK


def siphash_2_4_bytes(key16: bytes, data: bytes) -> int:
    """Pure-Python exact SipHash-2-4 over arbitrary byte strings using a 16-byte key."""
    if len(key16) < 16:
        raise ValueError("SipHash-2-4 requires at least 16 key bytes")
    k0, k1 = struct.unpack("<QQ", key16[:16])
    v0 = 0x736F6D6570736575 ^ k0
    v1 = 0x646F72616E646F6D ^ k1
    v2 = 0x6C7967656E657261 ^ k0
    v3 = 0x7465646279746573 ^ k1

    n = len(data)
    full_end = (n // 8) * 8
    for off in range(0, full_end, 8):
        m = int.from_bytes(data[off : off + 8], "little")
        v3 ^= m
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
        v0 ^= m

    tail = data[full_end:]
    b = (n & 0xFF) << 56
    for idx, byte_val in enumerate(tail):
        b |= int(byte_val) << (8 * idx)
    v3 ^= b
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    v0 ^= b

    v2 ^= 0xFF
    for _ in range(4):
        v0, v1, v2, v3 = _sipround(v0, v1, v2, v3)
    return (v0 ^ v1 ^ v2 ^ v3) & _U64_MASK


def _public_unkeyed_round(val: int, round_idx: int, _key: Any = None) -> int:
    z = (val + 0x9E3779B97F4A7C15 + round_idx * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _keyed_siphash_round(val: int, round_idx: int, key_pair: Tuple[int, int]) -> int:
    return siphash_2_4_u64(key_pair[0], key_pair[1], val, domain=round_idx)


def feistel_permute_bits(
    x: int,
    width_bits: int,
    round_fn: Callable[[int, int, Any], int],
    key: Any = None,
    *,
    rounds: int = 4,
) -> int:
    """Balanced ``rounds``-round Feistel bijection over ``[0, 2^width_bits)``."""
    w = int(width_bits)
    if w < 4 or (w % 2) != 0:
        raise ValueError(f"width_bits must be even and >= 4, got {width_bits}")
    half = w // 2
    half_mask = (1 << half) - 1
    left = (int(x) >> half) & half_mask
    right = int(x) & half_mask
    for r in range(int(rounds)):
        left, right = right, left ^ (round_fn(right, r, key) & half_mask)
    return (left << half) | right


def feistel_invert_bits(
    y: int,
    width_bits: int,
    round_fn: Callable[[int, int, Any], int],
    key: Any = None,
    *,
    rounds: int = 4,
) -> int:
    """Exact inverse of ``feistel_permute_bits`` over ``[0, 2^width_bits)``."""
    w = int(width_bits)
    if w < 4 or (w % 2) != 0:
        raise ValueError(f"width_bits must be even and >= 4, got {width_bits}")
    half = w // 2
    half_mask = (1 << half) - 1
    left = (int(y) >> half) & half_mask
    right = int(y) & half_mask
    for r in range(int(rounds) - 1, -1, -1):
        right, left = left, right ^ (round_fn(left, r, key) & half_mask)
    return (left << half) | right


class DynamicKVEngramTableV92:
    """Linear-space 3-choice cuckoo + open-addressed overflow dynamic KV/``Engram`` dictionary.

    Supports two slot-derivation modes:
      - ``"unkeyed_deterministic"``: Public keyless 4-round Feistel permutation (zero secret
        randomness). Vulnerable to Yingchareonthawornchai & Zuzic (`arXiv:2612.15100`)
        adaptive Pinning / Chase-Replay adversarial workloads that pack colliding keys into
        a small pinned region, triggering cuckoo eviction cascades and linear/polynomial
        probe-chain blowup.
      - ``"keyed_feistel_siphash"``: 4-round Feistel + SipHash-2-4 bijection seeded by
        ``_derive_seq_session_key(master_key, seq_id)``. Conceals slot assignments from any
        adaptive adversary without the sequence session key, preserving ``0`` eviction
        cascades, ``O(1)`` expected insert probes, and ``<= 3`` worst-case lookup probes.
    """

    def __init__(
        self,
        *,
        capacity_n: int,
        mode: str = "keyed_feistel_siphash",
        master_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        seq_id: int = 0,
        space_multiplier: float = 2.0,
        cuckoo_window: int = 48,
        max_kicks: int = 96,
        universe_bits: Optional[int] = None,
    ) -> None:
        if mode not in TABLE_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {TABLE_MODES}")
        n = max(16, int(capacity_n))
        self.capacity_n = n
        self.mode = str(mode)
        self.seq_id = int(seq_id)
        self.cuckoo_window = max(8, int(cuckoo_window))
        self.max_kicks = max(8, int(max_kicks))

        if universe_bits is not None:
            w = int(universe_bits)
            if w % 2 != 0:
                w += 1
            self.width_bits = max(16, w)
        else:
            self.width_bits = max(16, 2 * int(math.ceil(math.log2(max(4, n)))))

        self.table_size_m = _next_prime(max(128, int(math.ceil(float(n) * float(space_multiplier)))))
        self._slots: List[Any] = [None] * self.table_size_m
        self._overflow_roots: List[int] = [0] * self.table_size_m
        self._count: int = 0

        if self.mode == "keyed_feistel_siphash":
            norm_master = normalize_session_key(master_key)
            self._session_key: Optional[bytes] = _derive_seq_session_key(norm_master, self.seq_id)
            self._key_pair: Optional[Tuple[int, int]] = struct.unpack("<QQ", self._session_key[:16])
            self.session_key_fingerprint = hashlib.sha256(self._session_key).hexdigest()[:16]
        else:
            self._session_key = None
            self._key_pair = None
            self.session_key_fingerprint = "unkeyed_public"

        # Telemetry
        self.eviction_cascades: int = 0
        self.total_kicks: int = 0
        self.overflow_entries_active: int = 0
        self.overflow_entries_peak: int = 0
        self.insert_probes: List[int] = []
        self.lookup_probes: List[int] = []
        self.delete_count: int = 0

    @property
    def load_factor(self) -> float:
        return float(self._count) / float(self.table_size_m)

    def __len__(self) -> int:
        return self._count

    def _canonical_key_u(self, key: Any) -> int:
        domain_mask = (1 << self.width_bits) - 1
        if isinstance(key, int) and not isinstance(key, bool) and 0 <= key <= domain_mask:
            return int(key)
        raw = repr(key).encode("utf-8")
        if self._session_key is not None:
            h = siphash_2_4_bytes(self._session_key, raw)
        else:
            h = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")
        return h & domain_mask

    def _permute_and_candidates(self, key: Any) -> Tuple[int, Tuple[int, int, int], int]:
        k_u = self._canonical_key_u(key)
        if self.mode == "keyed_feistel_siphash":
            y = feistel_permute_bits(k_u, self.width_bits, _keyed_siphash_round, self._key_pair)
        else:
            y = feistel_permute_bits(k_u, self.width_bits, _public_unkeyed_round, None)

        m = self.table_size_m
        w_win = min(self.cuckoo_window, max(4, (m - 4) // 3))
        s0 = y % m
        s1 = (s0 + 1 + ((y // m) % w_win)) % m
        s2 = (s0 + 1 + w_win + ((y // (m * w_win)) % w_win)) % m
        while s1 == s0:
            s1 = (s1 + 1) % m
        while s2 == s0 or s2 == s1:
            s2 = (s2 + 1) % m
        stride = 1 + (y % (m - 1))
        return y, (s0, s1, s2), stride

    def _slot_candidates_from_y(self, y: int) -> Tuple[int, int, int]:
        m = self.table_size_m
        w_win = min(self.cuckoo_window, max(4, (m - 4) // 3))
        s0 = y % m
        s1 = (s0 + 1 + ((y // m) % w_win)) % m
        s2 = (s0 + 1 + w_win + ((y // (m * w_win)) % w_win)) % m
        while s1 == s0:
            s1 = (s1 + 1) % m
        while s2 == s0 or s2 == s1:
            s2 = (s2 + 1) % m
        return s0, s1, s2

    @staticmethod
    def _is_entry(slot_obj: Any) -> bool:
        return slot_obj is not None and slot_obj is not _TOMBSTONE

    def lookup_with_probes(self, key: Any) -> Tuple[bool, Any, int]:
        """Lookup ``key`` returning ``(found, value, probe_count)``."""
        y, cands, stride = self._permute_and_candidates(key)
        probes = 0
        for s in cands:
            probes += 1
            entry = self._slots[s]
            if self._is_entry(entry) and entry[0] == key:
                self.lookup_probes.append(probes)
                return True, entry[1], probes

        s0 = cands[0]
        if self._overflow_roots[s0] > 0:
            m = self.table_size_m
            for step in range(1, m):
                probes += 1
                idx = (s0 + step * stride) % m
                entry = self._slots[idx]
                if entry is None:
                    break
                if entry is _TOMBSTONE:
                    continue
                if entry[0] == key:
                    self.lookup_probes.append(probes)
                    return True, entry[1], probes

        self.lookup_probes.append(probes)
        return False, None, probes

    def get(self, key: Any, default: Any = None) -> Any:
        found, val, _ = self.lookup_with_probes(key)
        return val if found else default

    def __contains__(self, key: Any) -> bool:
        found, _, _ = self.lookup_with_probes(key)
        return found

    def put(self, key: Any, value: Any) -> Dict[str, Any]:
        """Insert or update ``key -> value`` and return probe/eviction telemetry."""
        y, cands, stride = self._permute_and_candidates(key)
        s0 = cands[0]
        probes = 0
        first_free: Optional[int] = None

        # 1. Check 3 primary cuckoo candidate slots
        for s in cands:
            probes += 1
            entry = self._slots[s]
            if self._is_entry(entry):
                if entry[0] == key:
                    self._slots[s] = (key, value, y, entry[3], entry[4])
                    self.insert_probes.append(probes)
                    return {"probes": probes, "kicks": 0, "cascaded": False, "updated": True}
            elif first_free is None:
                first_free = s

        # 2. Check existing open-addressed overflow chain if root has overflow items
        m = self.table_size_m
        overflow_tombstone: Optional[int] = None
        if self._overflow_roots[s0] > 0:
            for step in range(1, m):
                probes += 1
                idx = (s0 + step * stride) % m
                entry = self._slots[idx]
                if entry is None:
                    break
                if entry is _TOMBSTONE:
                    if overflow_tombstone is None:
                        overflow_tombstone = idx
                    continue
                if entry[0] == key:
                    self._slots[idx] = (key, value, y, entry[3], entry[4])
                    self.insert_probes.append(probes)
                    return {"probes": probes, "kicks": 0, "cascaded": False, "updated": True}

        if self._count >= m - 1:
            raise RuntimeError("DynamicKVEngramTableV92 is full")

        # 3. Direct cuckoo slot placement if one of (s0, s1, s2) is free/tombstone
        if first_free is not None:
            self._slots[first_free] = (key, value, y, s0, False)
            self._count += 1
            self.insert_probes.append(probes)
            return {"probes": probes, "kicks": 0, "cascaded": False, "updated": False}

        # 4. Bounded cuckoo eviction loop (track overflow status cleanly when displacing)
        cur_item: Tuple[Any, Any, int, int, bool] = (key, value, y, s0, False)
        cur_slot = s0
        kicks_taken = 0
        placed = False

        for kick in range(self.max_kicks):
            evicted = self._slots[cur_slot]
            # Do not displace an overflow item anchored elsewhere into a cuckoo slot incorrectly;
            # slots[cur_slot] can hold a cuckoo item OR an overflow item. Preserve evicted's is_overflow!
            self._slots[cur_slot] = cur_item
            kicks_taken += 1
            self.total_kicks += 1

            ev_y = evicted[2]
            ev_cands = self._slot_candidates_from_y(ev_y)
            placed_ev = False
            for s in ev_cands:
                probes += 1
                if not self._is_entry(self._slots[s]):
                    if evicted[4]:
                        # Evicted item came from overflow and moved back into its primary cuckoo slot!
                        self._overflow_roots[evicted[3]] = max(0, self._overflow_roots[evicted[3]] - 1)
                        self.overflow_entries_active = max(0, self.overflow_entries_active - 1)
                    self._slots[s] = (evicted[0], evicted[1], ev_y, evicted[3], False)
                    placed_ev = True
                    break
            if placed_ev:
                placed = True
                self._count += 1
                break

            nxt = [s for s in ev_cands if s != cur_slot]
            cur_slot = nxt[kick % len(nxt)]
            cur_item = evicted

        if not placed:
            # 5. Eviction collision cascade: spill displaced item into open-addressed overflow chain
            self.eviction_cascades += 1
            disp_k, disp_v, disp_y, disp_root, disp_was_ov = cur_item
            if disp_was_ov:
                self._overflow_roots[disp_root] = max(0, self._overflow_roots[disp_root] - 1)
                self.overflow_entries_active = max(0, self.overflow_entries_active - 1)
            disp_stride = 1 + (disp_y % (m - 1))

            # If key itself matches disp_k and overflow_tombstone exists on its chain, reuse safely
            target_idx: Optional[int] = None
            for step in range(1, m):
                probes += 1
                idx = (disp_root + step * disp_stride) % m
                if not self._is_entry(self._slots[idx]):
                    target_idx = idx
                    break
            if target_idx is None:
                raise RuntimeError("Open-addressed overflow exhausted")

            self._slots[target_idx] = (disp_k, disp_v, disp_y, disp_root, True)
            self._overflow_roots[disp_root] += 1
            self.overflow_entries_active += 1
            self.overflow_entries_peak = max(self.overflow_entries_peak, self.overflow_entries_active)
            self._count += 1
            self.insert_probes.append(probes)
            return {
                "probes": probes,
                "kicks": kicks_taken,
                "cascaded": True,
                "updated": False,
            }

        self.insert_probes.append(probes)
        return {"probes": probes, "kicks": kicks_taken, "cascaded": False, "updated": False}

    insert = put

    def delete(self, key: Any) -> Tuple[bool, int]:
        """Delete ``key`` if present, preserving overflow chain invariants via tombstones."""
        _, cands, stride = self._permute_and_candidates(key)
        probes = 0
        for s in cands:
            probes += 1
            entry = self._slots[s]
            if self._is_entry(entry) and entry[0] == key:
                if entry[4]:
                    self._overflow_roots[entry[3]] = max(0, self._overflow_roots[entry[3]] - 1)
                    self.overflow_entries_active = max(0, self.overflow_entries_active - 1)
                    self._slots[s] = _TOMBSTONE
                else:
                    self._slots[s] = _TOMBSTONE if self.overflow_entries_active > 0 else None
                self._count -= 1
                self.delete_count += 1
                return True, probes

        s0 = cands[0]
        if self._overflow_roots[s0] > 0:
            m = self.table_size_m
            for step in range(1, m):
                probes += 1
                idx = (s0 + step * stride) % m
                entry = self._slots[idx]
                if entry is None:
                    break
                if entry is _TOMBSTONE:
                    continue
                if entry[0] == key:
                    if entry[4]:
                        self._overflow_roots[entry[3]] = max(0, self._overflow_roots[entry[3]] - 1)
                        self.overflow_entries_active = max(0, self.overflow_entries_active - 1)
                    self._slots[idx] = _TOMBSTONE
                    self._count -= 1
                    self.delete_count += 1
                    return True, probes

        return False, probes

    def stats(self) -> Dict[str, Any]:
        def _summ(vals: List[int]) -> Dict[str, Any]:
            if not vals:
                return {"count": 0, "mean": 0.0, "p99": 0.0, "max": 0}
            s = sorted(vals)
            p99_idx = min(len(s) - 1, int(math.floor(0.99 * (len(s) - 1))))
            return {
                "count": len(s),
                "mean": round(float(sum(s)) / float(len(s)), 4),
                "p99": float(s[p99_idx]),
                "max": int(s[-1]),
            }

        ins = _summ(self.insert_probes)
        lkp = _summ(self.lookup_probes)
        return {
            "mode": self.mode,
            "seq_id": self.seq_id,
            "session_key_fingerprint": self.session_key_fingerprint,
            "capacity_n": self.capacity_n,
            "table_size_m": self.table_size_m,
            "count": self._count,
            "load_factor": round(self.load_factor, 6),
            "eviction_cascades": int(self.eviction_cascades),
            "total_kicks": int(self.total_kicks),
            "overflow_entries_active": int(self.overflow_entries_active),
            "overflow_entries_peak": int(self.overflow_entries_peak),
            "delete_count": int(self.delete_count),
            "insert_probes": ins,
            "lookup_probes": lkp,
        }


def _build_pinning_chase_replay_keys(
    *,
    capacity_n: int,
    table_size_m: int,
    width_bits: int,
    seed: int,
    target_bucket: int = 7,
) -> Tuple[List[int], List[int]]:
    """Build deterministic universe-[0, N^2) baseline + adaptive Pinning keys (`arXiv:2612.15100`)."""
    rng = random.Random(int(seed))
    universe = max(capacity_n * capacity_n, 1 << 16)
    max_pin_in_domain = max(1, ((1 << width_bits) - target_bucket) // table_size_m)
    n_pin = min(capacity_n // 2, max_pin_in_domain)

    pin_keys: List[int] = []
    seen: set[int] = set()
    for j in range(max_pin_in_domain):
        if len(pin_keys) >= n_pin:
            break
        y_t = target_bucket + j * table_size_m
        k_inv = feistel_invert_bits(y_t, width_bits, _public_unkeyed_round, None)
        if k_inv < universe and k_inv not in seen:
            seen.add(k_inv)
            pin_keys.append(k_inv)

    base_keys: List[int] = []
    n_base = capacity_n - len(pin_keys)
    while len(base_keys) < n_base:
        cand = rng.randrange(0, universe)
        if cand not in seen:
            seen.add(cand)
            base_keys.append(cand)

    return base_keys, pin_keys


def run_pinning_chase_replay_benchmark_v92(
    *,
    n_sizes: Sequence[int] = (512, 2048, 8192),
    master_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
    seed: int = 20261292,
) -> Dict[str, Any]:
    """Run ``arXiv:2612.15100`` separation across benign uniform & Pinning/Chase-Replay workloads."""
    rows: List[Dict[str, Any]] = []
    min_worst_case_ratio = float("inf")
    max_keyed_cascades = 0
    max_keyed_lookup_probes = 0

    for n in n_sizes:
        n_int = int(n)
        rng = random.Random(int(seed) + n_int)
        universe = max(n_int * n_int, 1 << 16)

        # 1. Benign uniform control workload (same keys for both modes)
        benign_keys = rng.sample(range(universe), n_int)
        benign_stats: Dict[str, Dict[str, Any]] = {}
        for mode in TABLE_MODES:
            tbl = DynamicKVEngramTableV92(
                capacity_n=n_int,
                mode=mode,
                master_key=master_key,
                seq_id=0,
            )
            for idx, k in enumerate(benign_keys):
                tbl.put(k, idx)
            for idx, k in enumerate(benign_keys):
                found, val, _ = tbl.lookup_with_probes(k)
                if not found or val != idx:
                    raise AssertionError(f"Benign lookup mismatch in {mode} at N={n_int}")
            benign_stats[mode] = tbl.stats()

        # 2. Adaptive Pinning + Chase-Replay adversarial workload (identical keys sent to both modes)
        probe_m = benign_stats["unkeyed_deterministic"]["table_size_m"]
        probe_w = max(16, 2 * int(math.ceil(math.log2(max(4, n_int)))))
        base_keys, pin_keys = _build_pinning_chase_replay_keys(
            capacity_n=n_int,
            table_size_m=probe_m,
            width_bits=probe_w,
            seed=int(seed) + n_int * 17,
        )
        all_adv_keys = base_keys + pin_keys

        adv_stats: Dict[str, Dict[str, Any]] = {}
        for mode in TABLE_MODES:
            tbl = DynamicKVEngramTableV92(
                capacity_n=n_int,
                mode=mode,
                master_key=master_key,
                seq_id=1,
            )
            observed_slow: List[Tuple[int, int, int]] = []
            for idx, k in enumerate(all_adv_keys):
                res = tbl.put(k, idx)
                observed_slow.append((int(res["probes"]), idx, k))

            # Chase-Replay Lemma 4.3: select highest-probe keys + pinned subset, replay lookups & updates
            observed_slow.sort(key=lambda t: t[0], reverse=True)
            chase_pool = [(idx, k) for _, idx, k in observed_slow[: min(64, max(16, n_int // 8))]]
            for p_idx, pk in enumerate(pin_keys[: min(len(pin_keys), 64)]):
                chase_pool.append((len(base_keys) + p_idx, pk))

            n_replay = max(64, n_int // 2)
            for r_i in range(n_replay):
                orig_idx, target_k = chase_pool[r_i % len(chase_pool)]
                found, val, _ = tbl.lookup_with_probes(target_k)
                if not found or val != orig_idx:
                    raise AssertionError(f"Adversarial lookup mismatch in {mode} at N={n_int}")
                if (r_i % 5) == 0:
                    del_ok, _ = tbl.delete(target_k)
                    if not del_ok:
                        raise AssertionError(f"Adversarial delete failed in {mode} at N={n_int}")
                    tbl.put(target_k, orig_idx)

            # Final exact completeness verification across all keys
            for idx, k in enumerate(all_adv_keys):
                found, val, _ = tbl.lookup_with_probes(k)
                if not found or val != idx:
                    raise AssertionError(f"Post-replay completeness check failed in {mode} at N={n_int}")

            adv_stats[mode] = tbl.stats()

        det_s = adv_stats["unkeyed_deterministic"]
        key_s = adv_stats["keyed_feistel_siphash"]

        det_max_lkp = int(det_s["lookup_probes"]["max"])
        key_max_lkp = max(1, int(key_s["lookup_probes"]["max"]))
        det_max_ins = int(det_s["insert_probes"]["max"])
        key_max_ins = max(1, int(key_s["insert_probes"]["max"]))
        det_mean_lkp = float(det_s["lookup_probes"]["mean"])
        key_mean_lkp = max(1e-9, float(key_s["lookup_probes"]["mean"]))

        lkp_wc_ratio = round(float(det_max_lkp) / float(key_max_lkp), 4)
        ins_wc_ratio = round(float(det_max_ins) / float(key_max_ins), 4)
        overall_wc_ratio = max(lkp_wc_ratio, ins_wc_ratio)
        lkp_mean_ratio = round(det_mean_lkp / key_mean_lkp, 4)

        min_worst_case_ratio = min(min_worst_case_ratio, lkp_wc_ratio)
        max_keyed_cascades = max(max_keyed_cascades, int(key_s["eviction_cascades"]))
        max_keyed_lookup_probes = max(max_keyed_lookup_probes, int(key_s["lookup_probes"]["max"]))

        rows.append(
            {
                "N": n_int,
                "table_size_m": int(det_s["table_size_m"]),
                "universe_bits": int(probe_w),
                "n_pinned_keys": len(pin_keys),
                "benign_control": {
                    "unkeyed_eviction_cascades": int(benign_stats["unkeyed_deterministic"]["eviction_cascades"]),
                    "keyed_eviction_cascades": int(benign_stats["keyed_feistel_siphash"]["eviction_cascades"]),
                    "unkeyed_lookup_mean": float(benign_stats["unkeyed_deterministic"]["lookup_probes"]["mean"]),
                    "keyed_lookup_mean": float(benign_stats["keyed_feistel_siphash"]["lookup_probes"]["mean"]),
                },
                "unkeyed_deterministic": det_s,
                "keyed_feistel_siphash": key_s,
                "worst_case_lookup_probe_ratio": lkp_wc_ratio,
                "worst_case_insert_probe_ratio": ins_wc_ratio,
                "overall_worst_case_probe_ratio": overall_wc_ratio,
                "mean_lookup_probe_ratio": lkp_mean_ratio,
            }
        )

    # Cross-sequence isolation check: distinct seq_ids derive distinct keyed layouts via _derive_seq_session_key
    t_seq0 = DynamicKVEngramTableV92(capacity_n=512, mode="keyed_feistel_siphash", master_key=master_key, seq_id=0)
    t_seq1 = DynamicKVEngramTableV92(capacity_n=512, mode="keyed_feistel_siphash", master_key=master_key, seq_id=1)
    sample_ks = list(range(128))
    s0_slots = [t_seq0._permute_and_candidates(k)[1][0] for k in sample_ks]
    s1_slots = [t_seq1._permute_and_candidates(k)[1][0] for k in sample_ks]
    slot_collision_frac = round(
        sum(1 for a, b in zip(s0_slots, s1_slots) if a == b) / float(len(sample_ks)),
        6,
    )

    return {
        "arxiv_ref": "arXiv:2612.15100",
        "n_sizes": [int(n) for n in n_sizes],
        "results_by_n": rows,
        "min_worst_case_lookup_probe_ratio": round(float(min_worst_case_ratio), 4),
        "max_keyed_eviction_cascades": int(max_keyed_cascades),
        "max_keyed_lookup_probes": int(max_keyed_lookup_probes),
        "cross_seq_slot_collision_frac": slot_collision_frac,
        "keyed_constant_o1_verified": bool(max_keyed_cascades == 0 and max_keyed_lookup_probes <= 3),
        "adversarial_separation_verified": bool(min_worst_case_ratio >= 3.0),
    }


# =============================================================================
# 2. Real-Model & Mock Transformer DynamicCache / Allocator Rollback Harness
# =============================================================================


class _FallbackLayerCache:
    """Minimal fallback KV layer container matching transformers 5.x DynamicLayer API."""

    def __init__(self) -> None:
        self.keys = torch.empty(0)
        self.values = torch.empty(0)
        self.is_initialized = False

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.keys = key_states
            self.values = value_states
            self.is_initialized = True
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return int(self.keys.shape[-2]) if self.is_initialized and self.keys.numel() > 0 else 0

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        self.keys = self.keys[..., :max_length, :]
        self.values = self.values[..., :max_length, :]


class _FallbackDynamicCache:
    """Minimal fallback DynamicCache when transformers is unavailable."""

    def __init__(self, num_layers: int = 0) -> None:
        self.layers: List[_FallbackLayerCache] = [_FallbackLayerCache() for _ in range(int(num_layers))]

    def get_seq_length(self) -> int:
        return self.layers[0].get_seq_length() if self.layers else 0

    def crop(self, max_length: int) -> None:
        for layer in self.layers:
            layer.crop(max_length)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        while len(self.layers) <= layer_idx:
            self.layers.append(_FallbackLayerCache())
        return self.layers[layer_idx].update(key_states, value_states)


def _new_dynamic_cache(config: Any = None) -> Any:
    try:
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=config) if config is not None else DynamicCache()
    except Exception:  # noqa: BLE001
        n_layers = int(getattr(config, "num_hidden_layers", 4)) if config is not None else 4
        return _FallbackDynamicCache(num_layers=n_layers)


def _iter_cache_kv_pairs(past_key_values: Any) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    if past_key_values is None:
        return ()
    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        return [(ly.keys, ly.values) for ly in layers if getattr(ly, "is_initialized", True) and ly.keys.numel() > 0]
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        return list(zip(key_cache, value_cache))
    if isinstance(past_key_values, (list, tuple)):
        return [(kv[0], kv[1]) for kv in past_key_values]
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values).__name__}")


def kv_cache_seq_len(past_key_values: Any) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    pairs = list(_iter_cache_kv_pairs(past_key_values))
    return int(pairs[0][0].shape[-2]) if pairs else 0


def compute_kv_cache_sha256(past_key_values: Any, *, seq_len: Optional[int] = None) -> str:
    """Stream per-layer ``(K, V)`` tensor bytes on CPU into a deterministic SHA-256 hex digest."""
    h = hashlib.sha256()
    h.update(b"jufo_v92_kv_payload_v1|")
    pairs = list(_iter_cache_kv_pairs(past_key_values))
    h.update(struct.pack("<I", len(pairs)))
    for layer_idx, (k_t, v_t) in enumerate(pairs):
        k_sl = k_t if seq_len is None else k_t[..., : int(seq_len), :]
        v_sl = v_t if seq_len is None else v_t[..., : int(seq_len), :]
        k_cpu = k_sl.detach().to("cpu").contiguous()
        v_cpu = v_sl.detach().to("cpu").contiguous()
        k_raw = k_cpu.view(torch.uint8).reshape(-1).numpy().tobytes()
        v_raw = v_cpu.view(torch.uint8).reshape(-1).numpy().tobytes()
        h.update(struct.pack("<II", layer_idx, len(k_raw)))
        h.update(k_raw)
        h.update(struct.pack("<I", len(v_raw)))
        h.update(v_raw)
        del k_cpu, v_cpu, k_raw, v_raw
    return h.hexdigest().upper()


def clone_kv_cache(past_key_values: Any, *, max_len: Optional[int] = None, config: Any = None) -> Any:
    """Create an isolated copy of ``DynamicCache`` up to ``max_len`` tokens."""
    dst = _new_dynamic_cache(config=config)
    for layer_idx, (k_t, v_t) in enumerate(_iter_cache_kv_pairs(past_key_values)):
        k_sl = k_t if max_len is None else k_t[..., : int(max_len), :]
        v_sl = v_t if max_len is None else v_t[..., : int(max_len), :]
        dst.update(k_sl.detach().clone(), v_sl.detach().clone(), layer_idx)
    return dst


def crop_kv_cache_inplace(past_key_values: Any, target_len: int) -> None:
    """Crop ``DynamicCache`` cleanly to ``target_len`` and materialize contiguous slices."""
    t_len = max(0, int(target_len))
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(t_len)
    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        for ly in layers:
            if getattr(ly, "is_initialized", True) and ly.keys.numel() > 0:
                ly.keys = ly.keys[..., :t_len, :].contiguous()
                ly.values = ly.values[..., :t_len, :].contiguous()
        return
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for idx in range(len(key_cache)):
            key_cache[idx] = key_cache[idx][..., :t_len, :].contiguous()
            value_cache[idx] = value_cache[idx][..., :t_len, :].contiguous()


class _DeterministicMockCausalLM:
    """Lightweight deterministic mock CausalLM emitting real ``DynamicCache`` tensors on CPU."""

    def __init__(
        self,
        *,
        num_layers: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        vocab_size: int = 512,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.vocab_size = int(vocab_size)
        self.device = device
        self.dtype = dtype

        gen = torch.Generator(device="cpu").manual_seed(20261292)
        scale = 1.0 / math.sqrt(float(head_dim))
        self._k_proj = (torch.randn((num_layers, vocab_size, num_kv_heads, head_dim), generator=gen) * scale).to(
            device=device, dtype=dtype
        )
        self._v_proj = (torch.randn((num_layers, vocab_size, num_kv_heads, head_dim), generator=gen) * scale).to(
            device=device, dtype=dtype
        )
        self._head_proj = (torch.randn((num_kv_heads * head_dim, vocab_size), generator=gen) * scale).to(
            device=device, dtype=dtype
        )

    def step(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: Any = None,
    ) -> Tuple[torch.Tensor, Any]:
        cache = past_key_values if past_key_values is not None else _new_dynamic_cache()
        bsz, seq_t = input_ids.shape
        if bsz != 1:
            raise ValueError("Mock CausalLM expects batch_size == 1")
        pos_start = kv_cache_seq_len(cache)
        t_flat = (input_ids[0].to("cpu") % self.vocab_size).to(torch.long)
        pos_offsets = torch.arange(pos_start, pos_start + seq_t, dtype=torch.float32, device=self.device)
        pos_phase = torch.sin(pos_offsets * 0.13 + 0.07).view(1, 1, seq_t, 1).to(self.dtype)

        last_k = None
        for layer_idx in range(self.num_layers):
            k_new = self._k_proj[layer_idx, t_flat].permute(1, 0, 2).unsqueeze(0) + pos_phase * 0.05
            v_new = self._v_proj[layer_idx, t_flat].permute(1, 0, 2).unsqueeze(0) - pos_phase * 0.03
            k_all, _ = cache.update(k_new.contiguous(), v_new.contiguous(), layer_idx)
            last_k = k_all

        assert last_k is not None
        # Compute sliced next-token logits [:, -1:, :] directly from the last position state
        last_state = last_k[:, :, -1, :].reshape(1, 1, self.num_kv_heads * self.head_dim)
        next_logits = torch.matmul(last_state, self._head_proj).float()
        return next_logits, cache


def capture_allocator_snapshot(
    fabric: OmegaServingFabricV91,
    seq_id: int,
    past_key_values: Any,
    *,
    extra_seq_ids: Sequence[int] = (),
) -> Dict[str, Any]:
    """Capture complete physical allocator, page-table, algebraic, and KV SHA-256 snapshot."""
    sidecar = fabric.sidecar
    seq = fabric.get_sequence(seq_id)
    c = fabric.page_tokens

    free_pages_sorted = sorted(int(p) for p in sidecar.free_pages)
    free_set = set(free_pages_sorted)
    no_dup_free = len(free_pages_sorted) == len(sidecar.free_pages)

    refcounts: Dict[str, int] = {}
    allocated_pids: set[int] = set()
    for pid, rc in enumerate(sidecar.ref_counts):
        if int(rc) > 0:
            refcounts[str(pid)] = int(rc)
            allocated_pids.add(int(pid))

    disjoint_free = free_set.isdisjoint(allocated_pids)
    unique_allocated = len(allocated_pids)
    pool_size = int(sidecar.max_num_pages)
    conserved = bool(no_dup_free and disjoint_free and (unique_allocated + len(free_pages_sorted) == pool_size))

    tracked_sids = [int(seq_id)] + [int(s) for s in extra_seq_ids if int(s) != int(seq_id)]
    block_table: Dict[str, List[int]] = {}
    for sid in tracked_sids:
        nb = int(sidecar.seq_num_blocks[sid])
        if nb > 0:
            bt_row = sidecar.block_table[sid, :nb].detach().cpu().tolist()
            block_table[str(sid)] = [int(x) for x in bt_row]
        else:
            block_table[str(sid)] = []

    step_count = int(seq.lockstep.step_count)
    slot_mapping = [
        int(seq.phys_page_ids[t // c]) * c + (t % c) for t in range(step_count)
    ]
    resident_pages = [int(p) for p in seq.phys_page_ids]

    audit_pids = sorted(allocated_pids | set(resident_pages))
    sl2_determinants: Dict[str, int] = {}
    spin4_unit_norms: Dict[str, List[float]] = {}
    sl2_det_violations = 0
    spin4_max_unit_norm_err = 0.0

    if audit_pids:
        idx_t = torch.tensor(audit_pids, dtype=torch.int64, device=fabric.device)
        sl2_rows = sidecar.sl2_slab.index_select(0, idx_t).detach().cpu().tolist()
        s4_rows = sidecar.spin4_slab.index_select(0, idx_t).detach().cpu()
        norms = torch.linalg.vector_norm(s4_rows.float(), dim=-1).tolist()
        for pid, sl2_r, n_pair in zip(audit_pids, sl2_rows, norms):
            mat = (int(sl2_r[0]), int(sl2_r[1]), int(sl2_r[2]), int(sl2_r[3]))
            det_v = int(sl2_det(mat))
            sl2_determinants[str(pid)] = det_v
            if det_v != 1:
                sl2_det_violations += 1
            n_l, n_r = float(n_pair[0]), float(n_pair[1])
            spin4_unit_norms[str(pid)] = [round(n_l, 8), round(n_r, 8)]
            spin4_max_unit_norm_err = max(spin4_max_unit_norm_err, abs(n_l - 1.0), abs(n_r - 1.0))

    slab_inv = sidecar.check_slab_invariants(
        torch.tensor(audit_pids, dtype=torch.int64, device=fabric.device) if audit_pids else None
    )
    kv_len = kv_cache_seq_len(past_key_values)
    kv_sha = compute_kv_cache_sha256(past_key_values, seq_len=kv_len)

    return {
        "seq_id": int(seq_id),
        "step_count": step_count,
        "kv_seq_len": kv_len,
        "allocator_pool_size": pool_size,
        "free_pages_count": len(free_pages_sorted),
        "free_pages": free_pages_sorted,
        "unique_allocated_pages": unique_allocated,
        "allocator_conserved": conserved,
        "refcounts": refcounts,
        "total_refcount_sum": int(sum(refcounts.values())),
        "block_table": block_table,
        "slot_mapping": slot_mapping,
        "resident_pages": resident_pages,
        "resident_pages_count": len(resident_pages),
        "sl2_determinants": sl2_determinants,
        "sl2_det_violations": int(sl2_det_violations),
        "spin4_unit_norms": spin4_unit_norms,
        "spin4_max_unit_norm_err": round(float(spin4_max_unit_norm_err), 10),
        "slab_invariants_ok": bool(slab_inv["ok"]),
        "lockstep_hash": str(seq.lockstep.current_checkpoint.lockstep_hash),
        "parser_checkpoint_id": str(seq.lockstep.parser.checkpoint_id),
        "eos_boundary_flag": bool(seq.lockstep.parser.eos_boundary_flag),
        "kv_payload_sha256": kv_sha,
        "cow_copies": int(sidecar.cow_copies),
        "fork_sidecar_copies": int(sidecar.fork_sidecar_copies),
        "fork_copied_bytes": int(sidecar.fork_copied_bytes),
    }


def select_and_load_local_hf_model_v92(
    *,
    device: torch.device,
    model_priority: Sequence[str] = DEFAULT_LOCAL_MODEL_PRIORITY_V92,
    weight_cap_mb: float = WEIGHT_CAP_MIB_V92,
    vram_cap_mb: float = WDDM_VRAM_CAP_MIB,
    repo_root: Path = _REPO_ROOT,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load offline HF causal LM in ``bfloat16`` with pre-GPU weight guard & strict WDDM cap."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    attempts: List[Dict[str, Any]] = []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    eff_vram_cap = min(float(vram_cap_mb), WDDM_VRAM_CAP_MIB)

    for rel_path in model_priority:
        model_dir = Path(rel_path)
        if not model_dir.is_absolute():
            model_dir = repo_root / rel_path
        entry: Dict[str, Any] = {"model_path": str(rel_path), "status": "skipped"}
        mdl = out = test_ids = None
        try:
            if not model_dir.is_dir():
                entry["status"] = "missing_dir"
                attempts.append(entry)
                continue

            cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                config=cfg,
                local_files_only=True,
                dtype=dtype,
            )
            for param in mdl.parameters():
                param.requires_grad_(False)
            mdl.eval()

            param_count = int(sum(p.numel() for p in mdl.parameters()))
            est_weight_mb = round(
                float(sum(p.numel() * p.element_size() for p in mdl.parameters())) / (1024.0 ** 2),
                2,
            )
            if device.type == "cuda" and est_weight_mb > float(weight_cap_mb):
                del mdl
                mdl = None
                gc.collect()
                entry["status"] = "rejected_weight_cap"
                entry["est_weight_mb"] = est_weight_mb
                attempts.append(entry)
                continue

            mdl.to(device)

            # Minimal 2-token compatibility & KV-cache smoke check (sliced logits, zero hidden states)
            test_ids = tok("alpha = cedar", return_tensors="pt")["input_ids"][:, :4].to(device)
            with torch.inference_mode():
                out = mdl(
                    test_ids,
                    use_cache=True,
                    output_hidden_states=False,
                )
                _ = out.logits[:, -1:, :].detach().clone()
                _ = kv_cache_seq_len(out.past_key_values)
            del out, test_ids
            out = test_ids = None
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
                reserved_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
                peak_mb = max(alloc_mb, reserved_mb)
                if peak_mb > eff_vram_cap:
                    del mdl
                    mdl = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    entry["status"] = "rejected_vram_cap"
                    entry["peak_vram_mb"] = round(peak_mb, 2)
                    attempts.append(entry)
                    continue

            entry["status"] = "loaded"
            entry["model_class"] = type(mdl).__name__
            entry["param_count"] = param_count
            entry["est_weight_mb"] = est_weight_mb
            attempts.append(entry)
            return mdl, tok, {
                "selected_model": str(rel_path),
                "model_class": type(mdl).__name__,
                "dtype": str(dtype),
                "param_count": param_count,
                "est_weight_mb": est_weight_mb,
                "attempts": attempts,
            }
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "load_failed"
            entry["error_type"] = type(exc).__name__
            entry["error_msg"] = scrub_local_paths(str(exc))[:240]
            attempts.append(entry)
            del mdl, out, test_ids
            mdl = out = test_ids = None
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(scrub_local_paths(f"All local HF models failed to load cleanly: {attempts}"))


class RealModelPartialRollbackAllocatorHarnessV92:
    """Integrates ``OmegaServingFabricV91`` with real HF or mock ``DynamicCache`` rollbacks."""

    def __init__(
        self,
        *,
        device: torch.device = torch.device("cpu"),
        use_mock_model: Optional[bool] = None,
        model_priority: Sequence[str] = DEFAULT_LOCAL_MODEL_PRIORITY_V92,
        max_num_pages: int = 128,
        max_seqs: int = 16,
        max_blocks_per_seq: int = 16,
        page_tokens: int = PAGE_TOKENS_C,
        vram_cap_mb: float = WDDM_VRAM_CAP_MIB,
        target_vram_mb: float = TARGET_VRAM_MIB_V92,
        master_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        repo_root: Path = _REPO_ROOT,
    ) -> None:
        self.device = device
        self.use_mock_model = (device.type != "cuda") if use_mock_model is None else bool(use_mock_model)
        self.model_priority = tuple(model_priority)
        self.page_tokens = int(page_tokens)
        self.vram_cap_mb = min(float(vram_cap_mb), WDDM_VRAM_CAP_MIB)
        self.target_vram_mb = min(float(target_vram_mb), self.vram_cap_mb)
        self.repo_root = Path(repo_root)

        self.fabric = OmegaServingFabricV91(
            max_num_pages=int(max_num_pages),
            max_seqs=int(max_seqs),
            max_blocks_per_seq=int(max_blocks_per_seq),
            page_tokens=self.page_tokens,
            device=self.device,
            session_key=master_key,
            use_fused_cuda=(self.device.type == "cuda"),
        )

        self.model: Any = None
        self.tokenizer: Any = None
        self.model_meta: Dict[str, Any] = {}
        self.mock_model: Optional[_DeterministicMockCausalLM] = None

        if self.use_mock_model:
            self.mock_model = _DeterministicMockCausalLM(
                device=self.device,
                dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            )
            self.model_meta = {
                "selected_model": "mock_transformer_dynamic_cache",
                "model_class": "_DeterministicMockCausalLM",
                "dtype": str(self.mock_model.dtype),
                "param_count": 0,
                "est_weight_mb": 0.0,
                "attempts": [],
            }
        else:
            if self.device.type == "cuda" and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(self.device)
            self.model, self.tokenizer, self.model_meta = select_and_load_local_hf_model_v92(
                device=self.device,
                model_priority=self.model_priority,
                vram_cap_mb=self.vram_cap_mb,
                repo_root=self.repo_root,
            )

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        self.mock_model = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_prompt_token_stream(self, total_tokens: int, *, seed: int) -> List[Tuple[int, str, str, bool, int]]:
        """Build deterministic Earley-valid JSON/tool-call token IDs compatible with HF or mock."""
        n = int(total_tokens)
        if self.use_mock_model or self.tokenizer is None:
            stream: List[Tuple[int, str, str, bool, int]] = []
            for t in range(n):
                if t == 0:
                    stream.append((10, "{", L2_SYNTAX_FORCED, False, 0))
                elif t == 1:
                    stream.append((20, '"tool"', L3_SEMANTIC_PAYLOAD, False, 0))
                elif t == 2:
                    stream.append((11, ":", L2_SYNTAX_FORCED, False, 0))
                elif t == 3:
                    stream.append((21, '"kv_audit"', L3_SEMANTIC_PAYLOAD, False, 0))
                else:
                    rel = (t - 4) % 4
                    f_idx = (t - 4) // 4
                    if rel == 0:
                        stream.append((12, ",", L2_SYNTAX_FORCED, False, 0))
                    elif rel == 1:
                        stream.append((30 + (f_idx % 32), f'"k_{f_idx}"', L3_SEMANTIC_PAYLOAD, False, 0))
                    elif rel == 2:
                        stream.append((11, ":", L2_SYNTAX_FORCED, False, 0))
                    else:
                        val_id = 100 + ((seed + f_idx * 19) % 256)
                        stream.append((val_id, str(val_id), L3_SEMANTIC_PAYLOAD, False, 0))
            return stream

        # Real HF tokenizer single-token IDs mapped cleanly to JSON/tool-call custody stream
        def _tok_id(piece: str, fallback: int) -> int:
            ids = self.tokenizer.encode(piece, add_special_tokens=False)
            return int(ids[0]) if ids else int(fallback)

        tid_open = _tok_id("{", 1)
        tid_comma = _tok_id(",", 2)
        tid_colon = _tok_id(":", 3)
        tid_key = _tok_id(' "key"', 4)
        val_words = ["alpha", "beta", "gamma", "delta", "cedar", "amber", "cobalt", "quartz"]
        val_tids = [_tok_id(" " + w, 10 + i) for i, w in enumerate(val_words)]

        stream_hf: List[Tuple[int, str, str, bool, int]] = []
        for t in range(n):
            if t == 0:
                stream_hf.append((tid_open, "{", L2_SYNTAX_FORCED, False, 0))
            elif t == 1:
                stream_hf.append((tid_key, '"tool"', L3_SEMANTIC_PAYLOAD, False, 0))
            elif t == 2:
                stream_hf.append((tid_colon, ":", L2_SYNTAX_FORCED, False, 0))
            elif t == 3:
                stream_hf.append((val_tids[0], f'"{val_words[0]}"', L3_SEMANTIC_PAYLOAD, False, 0))
            else:
                rel = (t - 4) % 4
                f_idx = (t - 4) // 4
                if rel == 0:
                    stream_hf.append((tid_comma, ",", L2_SYNTAX_FORCED, False, 0))
                elif rel == 1:
                    stream_hf.append((tid_key, f'"k_{f_idx}"', L3_SEMANTIC_PAYLOAD, False, 0))
                elif rel == 2:
                    stream_hf.append((tid_colon, ":", L2_SYNTAX_FORCED, False, 0))
                else:
                    w_i = (seed + f_idx) % len(val_tids)
                    stream_hf.append((val_tids[w_i], f'"{val_words[w_i]}"', L3_SEMANTIC_PAYLOAD, False, 0))
        return stream_hf

    def _model_forward_step(
        self,
        token_ids: Sequence[int],
        past_key_values: Any = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Run one forward step returning ONLY sliced logits ``[:, -1:, :]`` & ``DynamicCache``."""
        inp = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        if self.use_mock_model:
            assert self.mock_model is not None
            with torch.inference_mode():
                logits_last, cache = self.mock_model.step(inp, past_key_values=past_key_values)
            del inp
            return logits_last, cache

        assert self.model is not None
        with torch.inference_mode():
            out = self.model(
                input_ids=inp,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=False,
            )
            logits_last = out.logits[:, -1:, :].detach().clone()
            cache = out.past_key_values
        del out, inp
        return logits_last, cache

    def _advance_tokens(
        self,
        seq_id: int,
        tokens: Sequence[Tuple[int, str, str, bool, int]],
        past_key_values: Any = None,
        *,
        batch_prefill: bool = False,
    ) -> Tuple[torch.Tensor, Any]:
        if not tokens:
            raise ValueError("tokens must be non-empty")
        for tid, ttxt, tier, is_eos, turn_pos in tokens:
            self.fabric.push_token(
                seq_id,
                tid,
                ttxt,
                provenance_tier=tier,
                is_eos=is_eos,
                turn_pos=turn_pos,
            )

        if batch_prefill:
            last_logits, cache = self._model_forward_step(
                [int(tok[0]) for tok in tokens],
                past_key_values=past_key_values,
            )
            return last_logits, cache

        cache = past_key_values
        last_logits = None
        for tok in tokens:
            if last_logits is not None:
                del last_logits
            last_logits, cache = self._model_forward_step([int(tok[0])], past_key_values=cache)
        assert last_logits is not None
        return last_logits, cache

    def run_partial_rollback_matrix(
        self,
        *,
        k_values: Sequence[int] = DEFAULT_ROLLBACK_KS,
        total_pre_tokens: int = 48,
        shared_prefix_tokens: int = 16,
        seed: int = 20261292,
    ) -> Dict[str, Any]:
        """Run partial mid-stream rollbacks across ``k in (1, 5, 16, 17, 31)`` with snapshots."""
        if int(shared_prefix_tokens) % self.page_tokens != 0:
            raise ValueError("shared_prefix_tokens must be a multiple of page_tokens")
        if int(total_pre_tokens) <= max(int(k) for k in k_values):
            raise ValueError("total_pre_tokens must exceed max(k_values)")

        token_stream = self._build_prompt_token_stream(int(total_pre_tokens), seed=int(seed))
        prefix_tokens = token_stream[: int(shared_prefix_tokens)]

        root_sid = 0
        self.fabric.init_sequence(root_sid)
        root_logits, root_cache = self._advance_tokens(
            root_sid, prefix_tokens, past_key_values=None, batch_prefill=True
        )
        del root_logits

        root_pids = list(self.fabric.get_sequence(root_sid).phys_page_ids)
        root_slab_before = self.fabric.sidecar.raw_slab.index_select(
            0, torch.tensor(root_pids, dtype=torch.int64, device=self.device)
        ).clone()
        root_kv_sha_before = compute_kv_cache_sha256(root_cache, seq_len=int(shared_prefix_tokens))

        cases: List[Dict[str, Any]] = []
        all_passed = True

        for idx, k in enumerate(k_values):
            k_int = int(k)
            target_t = int(total_pre_tokens) - k_int
            if target_t < int(shared_prefix_tokens):
                raise ValueError(
                    f"k={k_int} reduces below shared_prefix_tokens={shared_prefix_tokens}"
                )

            child_sid = idx + 1
            self.fabric.fork_sequence(root_sid, child_sid)
            child_cfg = getattr(self.model, "config", None)
            child_cache = clone_kv_cache(
                root_cache, max_len=int(shared_prefix_tokens), config=child_cfg
            )

            # Advance from shared_prefix_tokens -> target_t (pre-speculation checkpoint)
            mid_tokens = token_stream[int(shared_prefix_tokens) : target_t]
            if mid_tokens:
                mid_logits, child_cache = self._advance_tokens(
                    child_sid, mid_tokens, past_key_values=child_cache, batch_prefill=False
                )
                del mid_logits

            child_seq = self.fabric.get_sequence(child_sid)
            gold_lockstep_hash = str(child_seq.lockstep.current_checkpoint.lockstep_hash)
            gold_kv_sha = compute_kv_cache_sha256(child_cache, seq_len=target_t)

            # Advance k speculative tokens step-by-step (recording first spec step logits for continuation parity)
            spec_tokens = token_stream[target_t : int(total_pre_tokens)]
            gold_step0_logits, child_cache = self._advance_tokens(
                child_sid, spec_tokens[:1], past_key_values=child_cache, batch_prefill=False
            )
            gold_step0_next_tok = int(torch.argmax(gold_step0_logits[0, -1]).item())
            gold_step0_logits_cpu = gold_step0_logits.detach().cpu().float()
            del gold_step0_logits

            if len(spec_tokens) > 1:
                rem_logits, child_cache = self._advance_tokens(
                    child_sid, spec_tokens[1:], past_key_values=child_cache, batch_prefill=False
                )
                del rem_logits

            before_snap = capture_allocator_snapshot(
                self.fabric, child_sid, child_cache, extra_seq_ids=(root_sid,)
            )

            # Execute synchronized partial rollback of k tokens
            rb_res = self.fabric.rollback_sequence(child_sid, k_int)
            crop_kv_cache_inplace(child_cache, target_t)

            after_snap = capture_allocator_snapshot(
                self.fabric, child_sid, child_cache, extra_seq_ids=(root_sid,)
            )

            # Verify forward continuation parity from the rolled-back KV cache
            post_rb_logits, probe_cache = self._model_forward_step(
                [int(spec_tokens[0][0])], past_key_values=child_cache
            )
            post_rb_next_tok = int(torch.argmax(post_rb_logits[0, -1]).item())
            post_rb_logits_cpu = post_rb_logits.detach().cpu().float()
            logit_max_abs_diff = float((post_rb_logits_cpu - gold_step0_logits_cpu).abs().max().item())
            del post_rb_logits, post_rb_logits_cpu, gold_step0_logits_cpu
            crop_kv_cache_inplace(probe_cache, target_t)

            expected_pages_before = (int(total_pre_tokens) + self.page_tokens - 1) // self.page_tokens
            expected_pages_after = (target_t + self.page_tokens - 1) // self.page_tokens
            expected_pages_freed = expected_pages_before - expected_pages_after
            actual_pages_freed = int(after_snap["free_pages_count"]) - int(before_snap["free_pages_count"])

            if k_int < self.page_tokens and expected_pages_freed == 0:
                boundary_kind = "intra_page"
            elif k_int == self.page_tokens and (target_t % self.page_tokens == 0):
                boundary_kind = "exact_c16_page_boundary"
            else:
                boundary_kind = "cross_page"

            kv_bit_exact = bool(after_snap["kv_payload_sha256"] == gold_kv_sha)
            sl2_ok = bool(rb_res.sl2_residual == 0 and rb_res.l3_sl2_residual == 0)
            spin4_ok = bool(rb_res.spin4_distance <= 1e-6 and after_snap["spin4_max_unit_norm_err"] <= 1e-6)
            lockstep_ok = bool(after_snap["lockstep_hash"] == gold_lockstep_hash)
            alloc_ok = bool(
                before_snap["allocator_conserved"]
                and after_snap["allocator_conserved"]
                and actual_pages_freed == expected_pages_freed
                and len(after_snap["slot_mapping"]) == target_t
                and after_snap["sl2_det_violations"] == 0
                and after_snap["slab_invariants_ok"]
            )
            cont_ok = bool(post_rb_next_tok == gold_step0_next_tok)
            case_ok = bool(kv_bit_exact and sl2_ok and spin4_ok and lockstep_ok and alloc_ok and cont_ok)
            if not case_ok:
                all_passed = False

            cases.append(
                {
                    "k": k_int,
                    "boundary_kind": boundary_kind,
                    "pre_step_count": int(total_pre_tokens),
                    "target_step_count": target_t,
                    "gold_kv_sha256": gold_kv_sha,
                    "before_snapshot": before_snap,
                    "after_snapshot": after_snap,
                    "sl2_residual": int(rb_res.sl2_residual),
                    "l3_sl2_residual": int(rb_res.l3_sl2_residual),
                    "spin4_distance": round(float(rb_res.spin4_distance), 10),
                    "expected_pages_freed": expected_pages_freed,
                    "actual_pages_freed": actual_pages_freed,
                    "kv_bit_exact_restored": kv_bit_exact,
                    "lockstep_hash_matched": lockstep_ok,
                    "allocator_conserved": bool(before_snap["allocator_conserved"] and after_snap["allocator_conserved"]),
                    "next_token_matched_after_rollback": cont_ok,
                    "post_rollback_logit_max_abs_diff": round(logit_max_abs_diff, 8),
                    "passed": case_ok,
                }
            )

            self.fabric.free_sequence(child_sid)
            del child_cache, probe_cache
            gc.collect()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        root_slab_after = self.fabric.sidecar.raw_slab.index_select(
            0, torch.tensor(root_pids, dtype=torch.int64, device=self.device)
        )
        root_slab_untouched = bool(torch.equal(root_slab_before, root_slab_after))
        root_kv_sha_after = compute_kv_cache_sha256(root_cache, seq_len=int(shared_prefix_tokens))
        root_kv_untouched = bool(root_kv_sha_after == root_kv_sha_before)

        self.fabric.free_sequence(root_sid)
        del root_cache, root_slab_before, root_slab_after
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        pool_reclaimed = bool(
            len(self.fabric.sidecar.free_pages) == self.fabric.sidecar.max_num_pages
            and sum(self.fabric.sidecar.ref_counts) == 0
        )

        return {
            "total_pre_tokens": int(total_pre_tokens),
            "shared_prefix_tokens": int(shared_prefix_tokens),
            "k_values": [int(k) for k in k_values],
            "cases": cases,
            "root_slab_untouched": root_slab_untouched,
            "root_kv_untouched": root_kv_untouched,
            "pool_fully_reclaimed": pool_reclaimed,
            "all_passed": bool(all_passed and root_slab_untouched and root_kv_untouched and pool_reclaimed),
        }

    def run_cow_prefix_fork_isolation_check(self, *, seed: int = 20261292) -> Dict[str, Any]:
        """Verify CoW unshare isolation when a child rolls back across a shared prefix page."""
        prefix_tokens = 2 * self.page_tokens  # 32 tokens (2 shared C=16 pages)
        stream = self._build_prompt_token_stream(prefix_tokens + 16, seed=int(seed) + 99)

        root_sid = 0
        child_a_sid = 1
        child_b_sid = 2

        self.fabric.init_sequence(root_sid)
        root_logits, root_cache = self._advance_tokens(
            root_sid, stream[:prefix_tokens], past_key_values=None, batch_prefill=True
        )
        del root_logits

        root_pids = list(self.fabric.get_sequence(root_sid).phys_page_ids)
        root_slab_before = self.fabric.sidecar.raw_slab.index_select(
            0, torch.tensor(root_pids, dtype=torch.int64, device=self.device)
        ).clone()
        root_kv_32_sha = compute_kv_cache_sha256(root_cache, seq_len=32)
        root_kv_31_sha = compute_kv_cache_sha256(root_cache, seq_len=31)

        forks_before = int(self.fabric.sidecar.fork_sidecar_copies)
        cow_before = int(self.fabric.sidecar.cow_copies)
        self.fabric.fork_sequence(root_sid, child_a_sid)
        self.fabric.fork_sequence(root_sid, child_b_sid)
        fork_copies_delta = int(self.fabric.sidecar.fork_sidecar_copies) - forks_before

        cfg = getattr(self.model, "config", None)
        cache_a = clone_kv_cache(root_cache, max_len=prefix_tokens, config=cfg)
        cache_b = clone_kv_cache(root_cache, max_len=prefix_tokens, config=cfg)

        # Child A advances 16 tokens (32 -> 48), then rolls back k=17 (48 -> 31) across shared page 1!
        la, cache_a = self._advance_tokens(
            child_a_sid, stream[prefix_tokens : prefix_tokens + 16], past_key_values=cache_a, batch_prefill=False
        )
        del la
        # Child B advances 8 divergent tokens (32 -> 40)
        vocab_n = int(getattr(getattr(self.model, "config", None), "vocab_size", 512))
        div_tokens = [
            (((tok[0] + 1) % max(4, vocab_n)) if t % 2 == 1 else tok[0], tok[1], tok[2], tok[3], 1)
            for t, tok in enumerate(stream[prefix_tokens : prefix_tokens + 8])
        ]
        lb, cache_b = self._advance_tokens(
            child_b_sid, div_tokens, past_key_values=cache_b, batch_prefill=False
        )
        del lb

        before_a_snap = capture_allocator_snapshot(
            self.fabric, child_a_sid, cache_a, extra_seq_ids=(root_sid, child_b_sid)
        )

        rb_a = self.fabric.rollback_sequence(child_a_sid, 17)
        crop_kv_cache_inplace(cache_a, 31)

        after_a_snap = capture_allocator_snapshot(
            self.fabric, child_a_sid, cache_a, extra_seq_ids=(root_sid, child_b_sid)
        )
        cow_copies_delta = int(self.fabric.sidecar.cow_copies) - cow_before

        root_slab_after = self.fabric.sidecar.raw_slab.index_select(
            0, torch.tensor(root_pids, dtype=torch.int64, device=self.device)
        )
        root_slab_untouched = bool(torch.equal(root_slab_before, root_slab_after))
        root_kv_untouched = bool(compute_kv_cache_sha256(root_cache, seq_len=32) == root_kv_32_sha)
        child_b_prefix_untouched = bool(compute_kv_cache_sha256(cache_b, seq_len=32) == root_kv_32_sha)
        child_a_kv_restored_31 = bool(after_a_snap["kv_payload_sha256"] == root_kv_31_sha)

        root_par_sl2, root_par_s4 = self.fabric.verify_sequence_physical_parity(root_sid)
        child_b_par_sl2, child_b_par_s4 = self.fabric.verify_sequence_physical_parity(child_b_sid)

        self.fabric.free_sequence(child_a_sid)
        self.fabric.free_sequence(child_b_sid)
        self.fabric.free_sequence(root_sid)
        del root_cache, cache_a, cache_b, root_slab_before, root_slab_after
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        pool_reclaimed = bool(
            len(self.fabric.sidecar.free_pages) == self.fabric.sidecar.max_num_pages
            and sum(self.fabric.sidecar.ref_counts) == 0
        )

        ok = bool(
            fork_copies_delta == 0
            and cow_copies_delta >= 1
            and root_slab_untouched
            and root_kv_untouched
            and child_b_prefix_untouched
            and child_a_kv_restored_31
            and rb_a.sl2_residual == 0
            and rb_a.spin4_distance <= 1e-6
            and root_par_sl2 == 0
            and root_par_s4 < SPIN4_LOCKSTEP_TOL
            and child_b_par_sl2 == 0
            and child_b_par_s4 < SPIN4_LOCKSTEP_TOL
            and before_a_snap["allocator_conserved"]
            and after_a_snap["allocator_conserved"]
            and pool_reclaimed
        )

        return {
            "prefix_tokens": prefix_tokens,
            "child_a_rollback_k": 17,
            "child_a_target_len": 31,
            "fork_sidecar_copies": fork_copies_delta,
            "cow_copies_triggered": cow_copies_delta,
            "root_slab_untouched": root_slab_untouched,
            "root_kv_untouched": root_kv_untouched,
            "child_b_prefix_untouched": child_b_prefix_untouched,
            "child_a_kv_restored_31_bit_exact": child_a_kv_restored_31,
            "child_a_sl2_residual": int(rb_a.sl2_residual),
            "child_a_spin4_distance": round(float(rb_a.spin4_distance), 10),
            "before_snapshot": before_a_snap,
            "after_snapshot": after_a_snap,
            "pool_fully_reclaimed": pool_reclaimed,
            "cow_isolation_ok": ok,
        }

    def measure_vram_stats(self) -> Dict[str, Any]:
        if self.device.type == "cuda" and torch.cuda.is_available():
            alloc_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 2)
            reserved_mb = float(torch.cuda.max_memory_reserved(self.device)) / (1024.0 ** 2)
            peak_vram_mb = max(alloc_mb, reserved_mb)
            if peak_vram_mb > 6656.0 or peak_vram_mb > self.vram_cap_mb:
                raise RuntimeError(
                    f"Peak VRAM {peak_vram_mb:.2f} MiB exceeded WDDM cap {self.vram_cap_mb:.2f} MiB"
                )
            return {
                "peak_vram_allocated_mb": round(alloc_mb, 2),
                "peak_vram_reserved_mb": round(reserved_mb, 2),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "target_vram_mb": round(self.target_vram_mb, 2),
                "wddm_vram_cap_mb": round(self.vram_cap_mb, 2),
                "within_target_5800_mib": bool(peak_vram_mb <= self.target_vram_mb),
                "within_wddm_6656_mib": bool(peak_vram_mb <= WDDM_VRAM_CAP_MIB),
            }
        return {
            "peak_vram_allocated_mb": 0.0,
            "peak_vram_reserved_mb": 0.0,
            "peak_vram_mb": 0.0,
            "target_vram_mb": round(self.target_vram_mb, 2),
            "wddm_vram_cap_mb": round(self.vram_cap_mb, 2),
            "within_target_5800_mib": True,
            "within_wddm_6656_mib": True,
        }

    def run_full_suite(
        self,
        *,
        k_values: Sequence[int] = DEFAULT_ROLLBACK_KS,
        seed: int = 20261292,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        matrix_res = self.run_partial_rollback_matrix(k_values=k_values, seed=seed)
        cow_res = self.run_cow_prefix_fork_isolation_check(seed=seed)
        vram_res = self.measure_vram_stats()
        return {
            "schema": SCHEMA_VERSION,
            "kv_backend": "mock_transformer_dynamic_cache_cpu" if self.use_mock_model else "hf_live_bfloat16_dynamic_cache",
            "real_model_live_executed": not self.use_mock_model,
            "fabric_backend": self.fabric.active_backend,
            "page_tokens_c": self.page_tokens,
            "sidecar_bytes_per_page": SIDECAR_BYTES_PER_PAGE,
            "model_meta": self.model_meta,
            "partial_rollback_matrix": matrix_res,
            "cow_prefix_fork_isolation": cow_res,
            "vram_telemetry": vram_res,
            "all_passed": bool(matrix_res["all_passed"] and cow_res["cow_isolation_ok"] and vram_res["within_wddm_6656_mib"]),
            "wall_s": round(time.perf_counter() - t0, 4),
        }
