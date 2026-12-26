#!/usr/bin/env python3
"""V87 Keyed Exact-Integer SL_2(F_p) + Quaternionic Spin(4) Custody & Cross-Track Propagation.

Upgrades V85/V86 ``SO(4)`` Squared-Cayley holonomy custody (``src/kv/statetier_v85_lie_bridge.py``)
along three complementary axes with zero learned weights and zero oracle/gold leakage:

1. **Session-Keyed Exact-Integer ``SL_2(F_p)`` Holonomy (``p = 2^61 - 1``, ``32 B/page``):**
   - Derives per-session generators from ``HMAC-SHA256(session_key, canonical_event_bytes)``
     mapped into the upper/lower unipotent product
     ``G(u, v) = [[1, u], [0, 1]] @ [[1, 0], [v, 1]] mod p = [[1 + u*v, u], [v, 1]] mod p``
     with ``u, v in {1, ..., p - 1}``, guaranteeing ``det(G) == 1 mod p`` identically.
   - Implements exact ``O(1)`` adjugate inverse rollback ``G^{-1} = [[d, -b], [-c, a]] mod p``
     achieving strictly ``0`` exact integer residual (``0.0`` drift) over ``T = 4096+`` steps.
   - Binds every generator to an ephemeral ``session_key``, making distinct sessions produce
     cryptographically non-interchangeable states (closing unkeyed Cayley hash attacks such as
     ``ePrint:2026/2851``).

2. **Quaternionic ``Spin(4) ~= SU(2) x SU(2)`` Holonomy Custody (``32 B/page``, ``CUDAGraph``):**
   - Represents every 4D rotation as a pair of FP32 unit quaternions ``(q_L, q_R)``
     (``8 x float32 = 32 B/page`` — 2x smaller than FP32 ``SO(4)`` at full FP32 precision).
   - Composes via ``(p_L, p_R) * (q_L, q_R) = (p_L otimes q_L, p_R otimes q_R)`` in ``32`` FMAs
     plus L2 renormalization (zero ``4x4`` matrix power/inverse), with exact ``O(1)`` inverse
     rollback via unit-quaternion conjugation ``(conj(q_L), conj(q_R))``.
   - Provides the exact 2-to-1 double-cover homomorphism ``spin4_to_so4(q_L, q_R)`` via
     ``v |-> q_L otimes v otimes conj(q_R)`` satisfying
     ``Phi(a_L b_L, a_R b_R) == Phi(a_L, a_R) @ Phi(b_L, b_R)`` and exact matrix-free
     Frobenius distance ``||Phi(p)^T Phi(q) - I_4||_F / 2``.
   - Includes a vectorized PyTorch implementation with ``torch.cuda.CUDAGraph`` capture/replay
     on CUDA (eliminating Windows WDDM eager launch overhead for ``B in {1, 8, 32}``).

3. **Cross-Track Adapters (``CausalCustodyAdapterV87``):**
   - **Track S8 (G3 + G6 Real-Trace Custody):** Replays all ``480`` real RTX 5060 GPU rows plus
     ``576`` controlled order permutations (``1,056`` total) reusing ``eval_fusion_v85_real_traces_and_gpu``
     helpers with zero code duplication.
   - **Track O1 (Omega-1 ``o1_v85_live_reallocation`` Lineage Chain):** Seals all ``530`` ledger
     rows and ``37`` live branches in a zero-gold tamper-evident chain catching injected
     branch-order swaps, substituted winners, and spoofed echo provenance at ``0.0%`` benign FRR.
   - **Track O2 (Omega-2 V34 Prefix Scan Micro-Bench):** Benchmarks associative ``O(log T)``
     ``Spin(4)`` unit-quaternion prefix scan speed & precision directly against ``4x4`` ``SO(4)``
     Squared-Cayley prefix scan.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import gc
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

import torch

from .numeric_provenance_v84 import (
    NumericProvenanceGuardV84,
    classify_numeric_risk_field_type,
)
from .provenance_guard_v8 import (
    BLOCK_SIZE_C,
    DEFAULT_SYNDROME_BITS,
    EXEMPT_BLOOM_FIELD_TYPES,
    VERDICT_ABSTAIN_MISSING_EVIDENCE,
    VERDICT_ALLOW_VERIFIED,
    VERDICT_DENIED_INVALID,
    VALID_VERDICTS,
    LinearGF2Syndrome,
    PSCodeV2Index,
    ProvenanceDecision,
    ProvenanceSpan,
    canonicalize_role_tag,
    canonicalize_value,
    compute_3way_conservation_stats,
)
from .statetier_v85_lie_bridge import (
    EYE4,
    HOLONOMY_BYTES_FP32,
    CustodyEvent,
    Matrix4x4,
    NonAbelianHolonomyCustodyV85,
    mat4_commutator_norm,
    mat4_det,
    mat4_holonomy_distance,
    mat4_max_abs_diff,
    mat4_mul,
    mat4_orthogonality_err,
)

__all__ = [
    "SCHEMA_VERSION",
    "P_MERSENNE_61",
    "SL2_BYTES_PER_PAGE",
    "SPIN4_BYTES_PER_PAGE",
    "SL2_EYE",
    "QUAT_EYE",
    "SPIN4_EYE",
    "DEFAULT_SESSION_KEY",
    "DEFAULT_SL2_SALT",
    "DEFAULT_SPIN4_SALT",
    "DEFAULT_VRAM_CAP_MB",
    "DEFAULT_O1_REALLOC_DIR_REL",
    "SL2Matrix",
    "Quat4",
    "Spin4Pair",
    "SL2PageRecord",
    "SL2CheckResult",
    "Spin4PageRecord",
    "Spin4CheckResult",
    "CustodyBundleV87",
    "CustodyV87Decision",
    "normalize_session_key",
    "canonical_event_bytes",
    "sl2_det",
    "sl2_mul",
    "sl2_adjugate_inv",
    "sl2_unipotent_product",
    "sl2_residual",
    "sl2_commutator_residual",
    "sl2_pack_bytes",
    "sl2_unpack_bytes",
    "sl2_generator_from_event",
    "KeyedSL2CustodyV87",
    "quat_mul",
    "quat_conj",
    "quat_norm",
    "quat_normalize",
    "spin4_mul",
    "spin4_conj",
    "spin4_norm_err",
    "spin4_cayley_from_params",
    "spin4_to_so4",
    "spin4_so4_distance",
    "spin4_pack_bytes",
    "spin4_unpack_bytes",
    "spin4_params_from_event",
    "spin4_generator_from_event",
    "Spin4HolonomyCustodyV87",
    "torch_spin4_cayley",
    "build_spin4_hamilton_basis",
    "build_spin4_right_conj_basis",
    "build_spin4_conj_sign",
    "torch_quat_mul",
    "torch_quat_conj",
    "torch_spin4_renorm",
    "torch_spin4_step",
    "torch_spin4_so4_distance",
    "torch_spin4_rollback_prefix",
    "torch_spin4_to_so4",
    "torch_spin4_parallel_prefix_scan",
    "BatchedSpin4CUDAGraphRunner",
    "verify_batched_spin4_parity_against_python",
    "run_batched_spin4_microbenchmark",
    "verify_call_custody_v87",
    "CausalCustodyAdapterV87",
]

SCHEMA_VERSION = "jufo.v87.keyed_sl2_spin4_holonomy_custody/1"
P_MERSENNE_61: int = (1 << 61) - 1  # 2305843009213693951 (exact Mersenne prime)
SL2_BYTES_PER_PAGE: int = 32        # 4 x uint64
SPIN4_BYTES_PER_PAGE: int = 32      # 8 x float32 = (qL, qR)
DEFAULT_SESSION_KEY: bytes = b"jufo_v87_default_ephemeral_session_key_v1"
DEFAULT_SL2_SALT: str = "jufo_v87_keyed_sl2_fp_m61_v1"
DEFAULT_SPIN4_SALT: str = "jufo_v87_keyed_spin4_su2xsu2_v1"
DEFAULT_VRAM_CAP_MB: float = 6656.0
DEFAULT_O1_REALLOC_DIR_REL: str = "data/results/apex_omega_20261215_v86_gpu/o1_v85_live_reallocation"

# Non-degenerate stereographic Cayley radius band on su(2)_L (+) su(2)_R so every generator
# lies squarely around half-angle ~pi/2 with strong pairwise non-commutativity (> 0.2).
_SPIN4_RADIUS_MIN: float = 0.50
_SPIN4_RADIUS_SPAN: float = 0.35

SL2Matrix = Tuple[int, int, int, int]  # (a, b, c, d) representing [[a, b], [c, d]] mod p
Quat4 = Tuple[float, float, float, float]  # (w, x, y, z)
Spin4Pair = Tuple[Quat4, Quat4]  # (q_L, q_R) in S^3 x S^3

SL2_EYE: SL2Matrix = (1, 0, 0, 1)
QUAT_EYE: Quat4 = (1.0, 0.0, 0.0, 0.0)
SPIN4_EYE: Spin4Pair = (QUAT_EYE, QUAT_EYE)


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float forbidden for {name}: {val!r}")
    return f


def normalize_session_key(session_key: Union[bytes, bytearray, str]) -> bytes:
    """Validate and normalize a non-empty per-session HMAC key (fail-closed on empty key)."""
    if isinstance(session_key, (bytes, bytearray)):
        key_b = bytes(session_key)
    elif isinstance(session_key, str):
        key_b = session_key.encode("utf-8")
    else:
        raise TypeError(f"session_key must be bytes, bytearray, or str, got {type(session_key).__name__}")
    if len(key_b) == 0:
        raise ValueError("Empty session_key is forbidden (must bind custody to a non-empty session secret)")
    return key_b


def canonical_event_bytes(event: CustodyEvent, *, domain_sep: str = DEFAULT_SL2_SALT) -> bytes:
    """Serialize ``CustodyEvent`` into deterministic canonical UTF-8 bytes reusing ``canonical_key()``."""
    return f"{domain_sep}|{event.canonical_key()}".encode("utf-8")


# =============================================================================
# 1. Session-Keyed Exact-Integer SL_2(F_p) Holonomy (p = 2^61 - 1, 32 B/page)
# =============================================================================


def _validate_sl2(mat: SL2Matrix, name: str = "sl2") -> SL2Matrix:
    if len(mat) != 4:
        raise ValueError(f"{name} must have 4 entries (a, b, c, d), got {len(mat)}")
    a, b, c, d = int(mat[0]), int(mat[1]), int(mat[2]), int(mat[3])
    p = P_MERSENNE_61
    if not (0 <= a < p and 0 <= b < p and 0 <= c < p and 0 <= d < p):
        raise ValueError(f"{name} entries must satisfy 0 <= x < p={p}")
    det = (a * d - b * c) % p
    if det != 1:
        raise ValueError(f"{name} violates SL_2(F_p) invariant: det={det} != 1 mod p")
    return (a, b, c, d)


def sl2_det(mat: SL2Matrix) -> int:
    """Compute exact determinant ``(a*d - b*c) mod p``."""
    a, b, c, d = int(mat[0]), int(mat[1]), int(mat[2]), int(mat[3])
    return int((a * d - b * c) % P_MERSENNE_61)


def sl2_mul(x: SL2Matrix, y: SL2Matrix) -> SL2Matrix:
    """Exact modular 2x2 product ``X @ Y mod p`` in ``SL_2(F_p)`` with zero rounding."""
    p = P_MERSENNE_61
    xa, xb, xc, xd = x
    ya, yb, yc, yd = y
    return (
        (xa * ya + xb * yc) % p,
        (xa * yb + xb * yd) % p,
        (xc * ya + xd * yc) % p,
        (xc * yb + xd * yd) % p,
    )


def sl2_adjugate_inv(mat: SL2Matrix) -> SL2Matrix:
    """Exact ``O(1)`` adjugate inverse ``[[d, -b], [-c, a]] mod p`` for ``det == 1 mod p``."""
    a, b, c, d = _validate_sl2(mat, "sl2_inv_input")
    p = P_MERSENNE_61
    return (
        d,
        (p - b) % p,
        (p - c) % p,
        a,
    )


def sl2_unipotent_product(u: int, v: int) -> SL2Matrix:
    """Construct exact unipotent product ``[[1, u], [0, 1]] @ [[1, 0], [v, 1]] mod p``.

    Because both upper and lower unipotent factors have determinant 1 identically, their product
    ``[[1 + u*v, u], [v, 1]] mod p`` satisfies ``det == 1 mod p`` algebraically for all ``u, v``.
    """
    p = P_MERSENNE_61
    u_m = int(u) % p
    v_m = int(v) % p
    return (
        (1 + u_m * v_m) % p,
        u_m,
        v_m,
        1,
    )


def sl2_residual(m_expected: SL2Matrix, m_observed: SL2Matrix) -> int:
    """Exact modular L_inf residual in ``[0, (p - 1) // 2]``; strictly ``0`` iff identical."""
    p = P_MERSENNE_61
    max_r = 0
    for xe, xo in zip(m_expected, m_observed):
        diff = (int(xe) - int(xo)) % p
        r = diff if diff <= (p - diff) else (p - diff)
        if r > max_r:
            max_r = r
    return int(max_r)


def sl2_commutator_residual(g_a: SL2Matrix, g_b: SL2Matrix) -> int:
    """Exact modular commutator residual between ``G_a @ G_b`` and ``G_b @ G_a``."""
    return sl2_residual(sl2_mul(g_a, g_b), sl2_mul(g_b, g_a))


def sl2_pack_bytes(mat: SL2Matrix) -> bytes:
    """Pack ``SL_2(F_p)`` state into exactly ``32 B`` (``4 x uint64`` little-endian)."""
    a, b, c, d = _validate_sl2(mat, "sl2_pack")
    return struct.pack("<4Q", a, b, c, d)


def sl2_unpack_bytes(buf: bytes) -> SL2Matrix:
    """Unpack ``32 B`` buffer into validated ``SL_2(F_p)`` matrix (fail-closed on bad det/range)."""
    if len(buf) != SL2_BYTES_PER_PAGE:
        raise ValueError(f"Expected {SL2_BYTES_PER_PAGE} bytes for SL_2(F_p) state, got {len(buf)}")
    vals = struct.unpack("<4Q", buf)
    return _validate_sl2((int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])), "sl2_unpack")


def sl2_generator_from_event(
    event: CustodyEvent,
    *,
    session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
    salt: str = DEFAULT_SL2_SALT,
) -> SL2Matrix:
    """Derive keyed ``SL_2(F_p)`` generator via ``HMAC-SHA256(session_key, canonical_event_bytes)``.

    Maps the 256-bit HMAC digest to strictly non-zero ``u, v in [1, p - 1]`` and returns
    ``[[1, u], [0, 1]] @ [[1, 0], [v, 1]] mod p``.
    """
    key_b = normalize_session_key(session_key)
    msg_b = canonical_event_bytes(event, domain_sep=salt)
    digest = hmac.new(key_b, msg_b, hashlib.sha256).digest()
    pm1 = P_MERSENNE_61 - 1
    u = (int.from_bytes(digest[0:16], "little") % pm1) + 1
    v = (int.from_bytes(digest[16:32], "little") % pm1) + 1
    return sl2_unipotent_product(u, v)


@dataclass(frozen=True)
class SL2PageRecord:
    """Per-page exact-integer ``SL_2(F_p)`` custody header (``32 B = 4 x uint64``)."""

    page_id: int
    state: SL2Matrix
    packed_bytes: bytes
    event_count: int
    det_mod_p: int


@dataclass(frozen=True)
class SL2CheckResult:
    """Exact-integer ``SL_2(F_p)`` custody comparison result."""

    matched: bool
    integer_residual: int
    expected_state: SL2Matrix
    observed_state: SL2Matrix


class KeyedSL2CustodyV87:
    """Session-keyed exact-integer ``SL_2(F_p)`` holonomy custody engine (``0`` rollback drift)."""

    def __init__(
        self,
        *,
        session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        salt: str = DEFAULT_SL2_SALT,
        block_size: int = BLOCK_SIZE_C,
    ) -> None:
        self.session_key: bytes = normalize_session_key(session_key)
        self.salt: str = str(salt)
        self.block_size: int = int(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")

    @staticmethod
    def bytes_per_page() -> int:
        return SL2_BYTES_PER_PAGE

    def generator_from_event(self, event: CustodyEvent) -> SL2Matrix:
        return sl2_generator_from_event(event, session_key=self.session_key, salt=self.salt)

    def compose(self, events: Sequence[CustodyEvent]) -> SL2Matrix:
        """Compute exact ordered prefix product ``P = G_n ... G_2 G_1 mod p``."""
        acc: SL2Matrix = SL2_EYE
        for ev in events:
            g = self.generator_from_event(ev)
            acc = sl2_mul(g, acc)
        return acc

    def rollback_prefix(
        self,
        p_current: SL2Matrix,
        rejected_generators: Sequence[SL2Matrix],
    ) -> SL2Matrix:
        """Undo ``k`` rejected generators in ``O(k)`` via exact adjugate inverse (``0`` drift).

        Given ``P_t = G_t ... G_{t-k+1} P_{t-k}`` and ``rejected_generators = [G_{t-k+1}, ..., G_t]``,
        computes ``P_{t-k} = G_{t-k+1}^{-1} ... G_t^{-1} P_t mod p`` with zero prefix re-scan.
        """
        acc = _validate_sl2(p_current, "sl2_p_current")
        for g_j in reversed(rejected_generators):
            acc = sl2_mul(sl2_adjugate_inv(g_j), acc)
        return acc

    def build_page_records(self, events: Sequence[CustodyEvent]) -> Dict[int, SL2PageRecord]:
        by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in events:
            by_page.setdefault(int(ev.page_id), []).append(ev)

        recs: Dict[int, SL2PageRecord] = {}
        for pid in sorted(by_page.keys()):
            evs = by_page[pid]
            st = self.compose(evs)
            packed = sl2_pack_bytes(st)
            st_roundtrip = sl2_unpack_bytes(packed)
            recs[pid] = SL2PageRecord(
                page_id=pid,
                state=st_roundtrip,
                packed_bytes=packed,
                event_count=len(evs),
                det_mod_p=sl2_det(st_roundtrip),
            )
        return recs

    def verify_ordered_events(
        self,
        expected_state: SL2Matrix,
        observed_events: Sequence[CustodyEvent],
    ) -> SL2CheckResult:
        obs = self.compose(observed_events)
        res = sl2_residual(expected_state, obs)
        return SL2CheckResult(
            matched=(res == 0),
            integer_residual=res,
            expected_state=expected_state,
            observed_state=obs,
        )

    def stress_test_rollback(
        self,
        *,
        n_steps: int = 4096,
        checkpoints: Sequence[int] = (8, 64, 512, 4096),
        alt_session_key: bytes = b"jufo_v87_distinct_session_key_audit_v1",
    ) -> Dict[str, Any]:
        """Run exact ``T=4096+`` compose + ``O(1)`` adjugate rollback & session-key separation audit."""
        steps = max(16, int(n_steps))
        events = [
            CustodyEvent(
                role="kv_tok",
                norm_val=f"step_{t}_val_{(t * 7919) % 104729}",
                turn_pos=0,
                page_id=t // self.block_size,
                tok_pos=t,
                event_kind="stress_tok",
            )
            for t in range(steps)
        ]

        t0 = time.perf_counter_ns()
        p_cur: SL2Matrix = SL2_EYE
        prefix_snapshots: Dict[int, SL2Matrix] = {0: SL2_EYE}
        gens: List[SL2Matrix] = []
        det_violations = 0
        for idx, ev in enumerate(events, start=1):
            g = self.generator_from_event(ev)
            if sl2_det(g) != 1:
                det_violations += 1
            p_cur = sl2_mul(g, p_cur)
            if sl2_det(p_cur) != 1:
                det_violations += 1
            gens.append(g)
            prefix_snapshots[idx] = p_cur
        compose_ns = time.perf_counter_ns() - t0

        # Check full rollback to T=0 AND intermediate checkpoint rollbacks
        rollback_audits: Dict[str, Dict[str, Any]] = {}
        max_rb_residual = 0
        valid_ks = sorted({k for k in checkpoints if 1 <= int(k) <= steps} | {steps})
        rb_total_ns = 0
        rb_total_ops = 0
        for k in valid_ks:
            tr0 = time.perf_counter_ns()
            p_restored = self.rollback_prefix(p_cur, gens[steps - k : steps])
            tr_ns = time.perf_counter_ns() - tr0
            rb_total_ns += tr_ns
            rb_total_ops += k
            target = prefix_snapshots[steps - k]
            res = sl2_residual(target, p_restored)
            if res > max_rb_residual:
                max_rb_residual = res
            rollback_audits[f"k_{k}"] = {
                "k_steps": int(k),
                "target_step": int(steps - k),
                "exact_integer_residual": int(res),
                "float_drift": float(res),
                "restored_det_mod_p": int(sl2_det(p_restored)),
                "rollback_per_step_us": round(float(tr_ns) / float(max(1, k) * 1000), 4),
            }

        # Verify session_key separation (closing ePrint:2026/2851)
        alt_engine = KeyedSL2CustodyV87(session_key=alt_session_key, salt=self.salt, block_size=self.block_size)
        p_alt = alt_engine.compose(events[: min(64, steps)])
        p_same_prefix = prefix_snapshots[min(64, steps)]
        key_sep_res = sl2_residual(p_same_prefix, p_alt)
        gen_sep_count = sum(
            1
            for ev in events[: min(64, steps)]
            if sl2_residual(self.generator_from_event(ev), alt_engine.generator_from_event(ev)) > 0
        )

        # Verify pairwise non-commutativity
        non_comm_pairs = sum(
            1
            for idx in range(min(64, steps - 1))
            if sl2_commutator_residual(gens[idx], gens[idx + 1]) > 0
        )

        packed_final = sl2_pack_bytes(p_cur)
        unpacked_final = sl2_unpack_bytes(packed_final)
        pack_roundtrip_res = sl2_residual(p_cur, unpacked_final)

        return {
            "modulus_p": str(P_MERSENNE_61),
            "modulus_bits": 61,
            "bytes_per_page": SL2_BYTES_PER_PAGE,
            "n_steps": int(steps),
            "det_eq_1_all_steps": bool(det_violations == 0),
            "det_violations": int(det_violations),
            "max_rollback_integer_residual": int(max_rb_residual),
            "max_rollback_float_drift": float(max_rb_residual),
            "zero_drift_verified": bool(max_rb_residual == 0),
            "pack_32b_roundtrip_residual": int(pack_roundtrip_res),
            "session_key_separation_residual": int(key_sep_res),
            "session_key_separation_verified": bool(key_sep_res > 0 and gen_sep_count == min(64, steps)),
            "session_key_distinct_generators": int(gen_sep_count),
            "session_key_generators_checked": int(min(64, steps)),
            "non_commuting_adjacent_pairs": int(non_comm_pairs),
            "adjacent_pairs_checked": int(min(64, steps - 1)),
            "compose_per_step_us": round(float(compose_ns) / float(steps * 1000), 4),
            "rollback_per_step_us": round(float(rb_total_ns) / float(max(1, rb_total_ops) * 1000), 4),
            "rollback_prefix_rescans": 0,
            "checkpoints": rollback_audits,
        }


# =============================================================================
# 2. Quaternionic Spin(4) ~= SU(2) x SU(2) Holonomy Custody (32 B/page)
# =============================================================================


def quat_mul(p: Quat4, q: Quat4) -> Quat4:
    """Exact Hamilton product ``p otimes q`` (16 FMAs)."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return (
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    )


def quat_conj(q: Quat4) -> Quat4:
    """Exact unit-quaternion inverse ``conj(q) = (w, -x, -y, -z)`` (zero matrix inverse)."""
    return (float(q[0]), -float(q[1]), -float(q[2]), -float(q[3]))


def quat_norm(q: Quat4) -> float:
    return math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def quat_normalize(q: Quat4) -> Quat4:
    w = _check_finite(q[0], "q.w")
    x = _check_finite(q[1], "q.x")
    y = _check_finite(q[2], "q.y")
    z = _check_finite(q[3], "q.z")
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise ValueError(f"Degenerate near-zero quaternion norm: {n}")
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def spin4_mul(a: Spin4Pair, b: Spin4Pair, *, renormalize: bool = True) -> Spin4Pair:
    """Group multiplication in ``Spin(4) ~= SU(2) x SU(2)`` (32 FMAs + optional L2 norm)."""
    ql = quat_mul(a[0], b[0])
    qr = quat_mul(a[1], b[1])
    if renormalize:
        return (quat_normalize(ql), quat_normalize(qr))
    return (ql, qr)


def spin4_conj(q_pair: Spin4Pair) -> Spin4Pair:
    """Exact ``O(1)`` inverse in ``Spin(4)`` via componentwise quaternion conjugation."""
    return (quat_conj(q_pair[0]), quat_conj(q_pair[1]))


def spin4_norm_err(q_pair: Spin4Pair) -> float:
    """Return ``max(| ||q_L||_2 - 1 |, | ||q_R||_2 - 1 |)``."""
    return float(max(abs(quat_norm(q_pair[0]) - 1.0), abs(quat_norm(q_pair[1]) - 1.0)))


def spin4_cayley_from_params(params: Sequence[float]) -> Spin4Pair:
    """Rational Cayley map ``su(2)_L (+) su(2)_R -> Spin(4)`` with exact unit norm & zero sqrt.

    Maps 6 real parameters ``(u0, u1, u2, w0, w1, w2)`` to:
        ``q_L = (1 - ||u||^2, 2 u0, 2 u1, 2 u2) / (1 + ||u||^2)``,
        ``q_R = (1 - ||w||^2, 2 w0, 2 w1, 2 w2) / (1 + ||w||^2)``.
    """
    if len(params) != 6:
        raise ValueError(f"Expected 6 Lie-algebra parameters for Spin(4), got {len(params)}")
    u0, u1, u2 = _check_finite(params[0], "u0"), _check_finite(params[1], "u1"), _check_finite(params[2], "u2")
    w0, w1, w2 = _check_finite(params[3], "w0"), _check_finite(params[4], "w1"), _check_finite(params[5], "w2")

    ru2 = u0 * u0 + u1 * u1 + u2 * u2
    rw2 = w0 * w0 + w1 * w1 + w2 * w2
    inv_u = 1.0 / (1.0 + ru2)
    inv_w = 1.0 / (1.0 + rw2)
    q_l: Quat4 = ((1.0 - ru2) * inv_u, 2.0 * u0 * inv_u, 2.0 * u1 * inv_u, 2.0 * u2 * inv_u)
    q_r: Quat4 = ((1.0 - rw2) * inv_w, 2.0 * w0 * inv_w, 2.0 * w1 * inv_w, 2.0 * w2 * inv_w)
    return (q_l, q_r)


def spin4_to_so4(q_l: Quat4, q_r: Quat4) -> Matrix4x4:
    """Exact 2-to-1 double-cover homomorphism ``Phi: Spin(4) -> SO(4)`` via ``v |-> q_L v conj(q_R)``.

    Satisfies ``Phi(a_L b_L, a_R b_R) == Phi(a_L, a_R) @ Phi(b_L, b_R)`` identically because
    quaternion conjugation is an anti-homomorphism ``conj(a_R b_R) == conj(b_R) conj(a_R)``.
    """
    lw, lx, ly, lz = quat_normalize(q_l)
    rw, rx, ry, rz = quat_normalize(q_r)

    # Left-multiplication matrix L(q_L)
    l_mat: Matrix4x4 = (
        (lw, -lx, -ly, -lz),
        (lx, lw, -lz, ly),
        (ly, lz, lw, -lx),
        (lz, -ly, lx, lw),
    )
    # Right-multiplication matrix R(conj(q_R))
    r_mat: Matrix4x4 = (
        (rw, rx, ry, rz),
        (-rx, rw, -rz, ry),
        (-ry, rz, rw, -rx),
        (-rz, -ry, rx, rw),
    )
    return mat4_mul(l_mat, r_mat)


def spin4_so4_distance(p_expected: Spin4Pair, p_observed: Spin4Pair) -> float:
    """Exact ``SO(4)`` Frobenius distance ``||Phi(p)^T Phi(q) - I_4||_F / 2`` directly from ``Spin(4)``.

    Uses the exact trace identity ``tr(Phi(p)^T Phi(q)) = 4 <p_L, q_L> <p_R, q_R>`` with
    cancellation-free chordal evaluation near zero so FP32 accuracy holds down to ``1e-7``.
    """
    pl, pr = p_expected
    ql, qr = p_observed
    cl = pl[0] * ql[0] + pl[1] * ql[1] + pl[2] * ql[2] + pl[3] * ql[3]
    cr = pr[0] * qr[0] + pr[1] * qr[1] + pr[2] * qr[2] + pr[3] * qr[3]
    if cl * cr >= 0.0:
        sl = 1.0 if cl >= 0.0 else -1.0
        sr = 1.0 if cr >= 0.0 else -1.0
        dl2 = (
            (pl[0] - sl * ql[0]) ** 2
            + (pl[1] - sl * ql[1]) ** 2
            + (pl[2] - sl * ql[2]) ** 2
            + (pl[3] - sl * ql[3]) ** 2
        )
        dr2 = (
            (pr[0] - sr * qr[0]) ** 2
            + (pr[1] - sr * qr[1]) ** 2
            + (pr[2] - sr * qr[2]) ** 2
            + (pr[3] - sr * qr[3]) ** 2
        )
        val = dl2 + abs(cl) * dr2
        return math.sqrt(val) if val > 0.0 else 0.0
    val = 2.0 * (1.0 - cl * cr)
    return math.sqrt(val) if val > 0.0 else 0.0


def spin4_pack_bytes(q_pair: Spin4Pair) -> bytes:
    """Pack ``Spin(4)`` pair ``(q_L, q_R)`` into ``32 B`` (``8 x float32`` little-endian)."""
    ql = quat_normalize(q_pair[0])
    qr = quat_normalize(q_pair[1])
    return struct.pack("<8f", ql[0], ql[1], ql[2], ql[3], qr[0], qr[1], qr[2], qr[3])


def spin4_unpack_bytes(buf: bytes) -> Spin4Pair:
    """Unpack ``32 B`` buffer into normalized ``Spin(4)`` pair ``(q_L, q_R)``."""
    if len(buf) != SPIN4_BYTES_PER_PAGE:
        raise ValueError(f"Expected {SPIN4_BYTES_PER_PAGE} bytes for Spin(4) state, got {len(buf)}")
    v = struct.unpack("<8f", buf)
    return (
        quat_normalize((float(v[0]), float(v[1]), float(v[2]), float(v[3]))),
        quat_normalize((float(v[4]), float(v[5]), float(v[6]), float(v[7]))),
    )


def spin4_params_from_event(
    role: str,
    norm_val: Any,
    turn_pos: int = 0,
    *,
    session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
    salt: str = DEFAULT_SPIN4_SALT,
) -> Tuple[float, float, float, float, float, float]:
    """Deterministically map ``(role, norm_val, turn_pos)`` via keyed HMAC-SHA256 to 6 ``su(2)+su(2)`` params."""
    key_b = normalize_session_key(session_key)
    c_role = canonicalize_role_tag(role)
    c_val = canonicalize_value(norm_val)
    c_turn = int(turn_pos)
    msg_b = f"{salt}|role={c_role}|val={c_val}|turn={c_turn}".encode("utf-8")
    digest = hmac.new(key_b, msg_b, hashlib.sha256).digest()

    inv_u32 = 1.0 / 4294967295.0
    raw = [
        (float(int.from_bytes(digest[4 * k : 4 * k + 4], "little")) * inv_u32) * 2.0 - 1.0
        for k in range(6)
    ]
    u6 = float(int.from_bytes(digest[24:28], "little")) * inv_u32
    u7 = float(int.from_bytes(digest[28:32], "little")) * inv_u32

    l0, l1, l2 = raw[0], raw[1], raw[2]
    r0, r1, r2 = raw[3], raw[4], raw[5]
    ln = math.sqrt(l0 * l0 + l1 * l1 + l2 * l2)
    rn = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
    if ln < 1e-12:
        l0, l1, l2, ln = 1.0, 0.0, 0.0, 1.0
    if rn < 1e-12:
        r0, r1, r2, rn = 0.0, 1.0, 0.0, 1.0

    rl = _SPIN4_RADIUS_MIN + _SPIN4_RADIUS_SPAN * u6
    rr = _SPIN4_RADIUS_MIN + _SPIN4_RADIUS_SPAN * u7
    sl, sr = rl / ln, rr / rn
    return (l0 * sl, l1 * sl, l2 * sl, r0 * sr, r1 * sr, r2 * sr)


def spin4_generator_from_event(
    event: CustodyEvent,
    *,
    session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
    salt: str = DEFAULT_SPIN4_SALT,
) -> Spin4Pair:
    """Derive keyed unit-quaternion pair ``(q_L, q_R) in Spin(4)`` from a ``CustodyEvent``."""
    params = spin4_params_from_event(
        event.role,
        event.norm_val,
        event.turn_pos,
        session_key=session_key,
        salt=salt,
    )
    return spin4_cayley_from_params(params)


@dataclass(frozen=True)
class Spin4PageRecord:
    """Per-page ``Spin(4)`` custody header (``32 B = 8 x float32``)."""

    page_id: int
    state: Spin4Pair
    packed_bytes: bytes
    event_count: int
    norm_err: float


@dataclass(frozen=True)
class Spin4CheckResult:
    """Result of comparing an observed event sequence against expected ``Spin(4)`` holonomy."""

    matched: bool
    distance: float
    tolerance: float
    expected_state: Spin4Pair
    observed_state: Spin4Pair


class Spin4HolonomyCustodyV87:
    """Quaternionic ``Spin(4) ~= SU(2) x SU(2)`` holonomy custody engine (``32 B/page`` FP32)."""

    def __init__(
        self,
        *,
        session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        salt: str = DEFAULT_SPIN4_SALT,
        holonomy_tol: float = 1e-4,
        block_size: int = BLOCK_SIZE_C,
    ) -> None:
        self.session_key: bytes = normalize_session_key(session_key)
        self.salt: str = str(salt)
        self.holonomy_tol: float = _check_finite(holonomy_tol, "holonomy_tol")
        self.block_size: int = int(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")

    @staticmethod
    def bytes_per_page() -> int:
        return SPIN4_BYTES_PER_PAGE

    def generator_from_event(self, event: CustodyEvent) -> Spin4Pair:
        return spin4_generator_from_event(event, session_key=self.session_key, salt=self.salt)

    def compose(self, events: Sequence[CustodyEvent]) -> Spin4Pair:
        acc: Spin4Pair = SPIN4_EYE
        for ev in events:
            g = self.generator_from_event(ev)
            acc = spin4_mul(g, acc, renormalize=True)
        return acc

    def rollback_prefix(
        self,
        p_current: Spin4Pair,
        rejected_generators: Sequence[Spin4Pair],
    ) -> Spin4Pair:
        """Undo ``k`` rejected ``Spin(4)`` generators in ``O(k)`` via unit-quaternion conjugation."""
        acc: Spin4Pair = (quat_normalize(p_current[0]), quat_normalize(p_current[1]))
        for g_j in reversed(rejected_generators):
            acc = spin4_mul(spin4_conj(g_j), acc, renormalize=True)
        return acc

    def pack_and_unpack(self, state: Spin4Pair) -> Spin4Pair:
        return spin4_unpack_bytes(spin4_pack_bytes(state))

    def build_page_records(self, events: Sequence[CustodyEvent]) -> Dict[int, Spin4PageRecord]:
        by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in events:
            by_page.setdefault(int(ev.page_id), []).append(ev)

        recs: Dict[int, Spin4PageRecord] = {}
        for pid in sorted(by_page.keys()):
            evs = by_page[pid]
            p_exact = self.compose(evs)
            packed = spin4_pack_bytes(p_exact)
            p_stored = spin4_unpack_bytes(packed)
            recs[pid] = Spin4PageRecord(
                page_id=pid,
                state=p_stored,
                packed_bytes=packed,
                event_count=len(evs),
                norm_err=spin4_norm_err(p_stored),
            )
        return recs

    def verify_ordered_events(
        self,
        expected_state: Spin4Pair,
        observed_events: Sequence[CustodyEvent],
        *,
        tol: Optional[float] = None,
    ) -> Spin4CheckResult:
        obs = self.compose(observed_events)
        dist = spin4_so4_distance(expected_state, obs)
        eff_tol = self.holonomy_tol if tol is None else float(tol)
        return Spin4CheckResult(
            matched=bool(dist <= eff_tol),
            distance=float(dist),
            tolerance=float(eff_tol),
            expected_state=expected_state,
            observed_state=obs,
        )


# =============================================================================
# 3. Vectorized PyTorch Spin(4) + Associative Prefix Scan + CUDAGraph Replay
# =============================================================================


_HAMILTON_BASIS_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}
_RIGHT_CONJ_BASIS_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}
_CONJ_SIGN_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def build_spin4_hamilton_basis(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return cached ``(4, 16)`` basis mapping quaternion ``q`` to left-mul matrix ``L(q)``."""
    key = (str(device), dtype)
    cached = _HAMILTON_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        h = torch.zeros((4, 4, 4), dtype=torch.float64)
        # Row 0: (w, -x, -y, -z)
        h[0, 0, 0] = 1.0
        h[1, 0, 1] = -1.0
        h[2, 0, 2] = -1.0
        h[3, 0, 3] = -1.0
        # Row 1: (x, w, -z, y)
        h[1, 1, 0] = 1.0
        h[0, 1, 1] = 1.0
        h[3, 1, 2] = -1.0
        h[2, 1, 3] = 1.0
        # Row 2: (y, z, w, -x)
        h[2, 2, 0] = 1.0
        h[3, 2, 1] = 1.0
        h[0, 2, 2] = 1.0
        h[1, 2, 3] = -1.0
        # Row 3: (z, -y, x, w)
        h[3, 3, 0] = 1.0
        h[2, 3, 1] = -1.0
        h[1, 3, 2] = 1.0
        h[0, 3, 3] = 1.0
        out = h.to(device=device, dtype=dtype).view(4, 16).contiguous()
    _HAMILTON_BASIS_CACHE[key] = out
    return out


def build_spin4_right_conj_basis(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return cached ``(4, 16)`` basis mapping quaternion ``q_R`` to right-mul matrix ``R(conj(q_R))``."""
    key = (str(device), dtype)
    cached = _RIGHT_CONJ_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        r = torch.zeros((4, 4, 4), dtype=torch.float64)
        # Row 0: (w, x, y, z)
        r[0, 0, 0] = 1.0
        r[1, 0, 1] = 1.0
        r[2, 0, 2] = 1.0
        r[3, 0, 3] = 1.0
        # Row 1: (-x, w, -z, y)
        r[1, 1, 0] = -1.0
        r[0, 1, 1] = 1.0
        r[3, 1, 2] = -1.0
        r[2, 1, 3] = 1.0
        # Row 2: (-y, z, w, -x)
        r[2, 2, 0] = -1.0
        r[3, 2, 1] = 1.0
        r[0, 2, 2] = 1.0
        r[1, 2, 3] = -1.0
        # Row 3: (-z, -y, x, w)
        r[3, 3, 0] = -1.0
        r[2, 3, 1] = -1.0
        r[1, 3, 2] = 1.0
        r[0, 3, 3] = 1.0
        out = r.to(device=device, dtype=dtype).view(4, 16).contiguous()
    _RIGHT_CONJ_BASIS_CACHE[key] = out
    return out


def build_spin4_conj_sign(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (str(device), dtype)
    cached = _CONJ_SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        out = torch.tensor((1.0, -1.0, -1.0, -1.0), dtype=dtype, device=device)
    _CONJ_SIGN_CACHE[key] = out
    return out


def _reshape_params_to_2x3(params: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    if params.ndim >= 2 and params.shape[-2] == 2 and params.shape[-1] == 3:
        return params, tuple(params.shape[:-2])
    if params.ndim >= 1 and params.shape[-1] == 6:
        lead = tuple(params.shape[:-1])
        return params.reshape(*lead, 2, 3), lead
    raise ValueError(
        f"Expected Spin(4) params of shape (..., 6) or (..., 2, 3), got {tuple(params.shape)}"
    )


def torch_spin4_cayley(params: torch.Tensor, *, validate_finite: bool = False) -> torch.Tensor:
    """Vectorized rational Cayley map ``(..., 6)`` or ``(..., 2, 3)`` -> ``(..., 2, 4)`` in ``Spin(4)``.

    Exact unit norm without square root or matrix inverse:
        ``q = ((1 - ||u||^2) / (1 + ||u||^2), 2 u / (1 + ||u||^2))``.
    """
    if validate_finite and not bool(torch.isfinite(params).all().item()):
        raise ValueError("Non-finite parameters forbidden in torch_spin4_cayley")
    p23, _ = _reshape_params_to_2x3(params)
    r2 = (p23 * p23).sum(dim=-1, keepdim=True)  # (..., 2, 1)
    inv2 = 2.0 / (1.0 + r2)
    return torch.cat((inv2 - 1.0, inv2 * p23), dim=-1)


def torch_quat_mul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    h_basis_flat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized Hamilton product on trailing dim 4 (2 fused ATen matmuls; 32 FMAs for ``(..., 2, 4)``)."""
    hb = h_basis_flat if h_basis_flat is not None else build_spin4_hamilton_basis(a.dtype, a.device)
    la = torch.matmul(a, hb).view(*a.shape[:-1], 4, 4)
    return torch.matmul(la, b.unsqueeze(-1)).squeeze(-1)


def torch_quat_conj(
    q: torch.Tensor,
    *,
    conj_sign: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized unit-quaternion conjugate ``(w, -x, -y, -z)``."""
    cs = conj_sign if conj_sign is not None else build_spin4_conj_sign(q.dtype, q.device)
    return q * cs


def torch_spin4_renorm(q: torch.Tensor) -> torch.Tensor:
    """Vectorized L2 unit-sphere renormalization on trailing quaternion dim 4."""
    inv_n = torch.rsqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    return q * inv_n


def torch_spin4_step(
    p_prev: torch.Tensor,
    params: torch.Tensor,
    *,
    h_basis_flat: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched ``Spin(4)`` holonomy step ``P_t = Q_t otimes P_{t-1}`` (32 FMAs + L2 renorm)."""
    q_t = torch_spin4_cayley(params)
    p_next = torch_spin4_renorm(torch_quat_mul(q_t, p_prev, h_basis_flat=h_basis_flat))
    return p_next, q_t


def torch_spin4_so4_distance(
    p_expected: torch.Tensor,
    p_observed: torch.Tensor,
) -> torch.Tensor:
    """Branchless, cancellation-free exact ``SO(4)`` Frobenius distance from ``(..., 2, 4)`` ``Spin(4)`` states."""
    dm = (p_expected - p_observed).square().sum(dim=-1)
    dp = (p_expected + p_observed).square().sum(dim=-1)
    d2 = torch.minimum(dm, dp)
    d0 = d2[..., 0]
    d1 = d2[..., 1]
    s = d0 + d1 - 0.5 * d0 * d1
    opp = (dm[..., 0] > dp[..., 0]) ^ (dm[..., 1] > dp[..., 1])
    return torch.sqrt(torch.where(opp, 4.0 - s, s).clamp_min(0.0))


def torch_spin4_rollback_prefix(
    p_current: torch.Tensor,
    rejected_q_ring: torch.Tensor,
    *,
    h_basis_flat: Optional[torch.Tensor] = None,
    conj_sign: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched ``O(1)``-per-token ``Spin(4)`` conjugate rollback ``P_{t-k} = conj(Q_{t-k+1}) ... conj(Q_t) P_t``.

    ``rejected_q_ring`` has shape ``(K, B, 2, 4)`` in chronological order ``[Q_{t-K+1}, ..., Q_t]``.
    Zero prefix re-scanning is performed.
    """
    hb = h_basis_flat if h_basis_flat is not None else build_spin4_hamilton_basis(p_current.dtype, p_current.device)
    cs = conj_sign if conj_sign is not None else build_spin4_conj_sign(p_current.dtype, p_current.device)
    acc = p_current
    k_len = int(rejected_q_ring.shape[0])
    for j in range(k_len - 1, -1, -1):
        acc = torch_quat_mul(rejected_q_ring[j] * cs, acc, h_basis_flat=hb)
    return torch_spin4_renorm(acc)


def torch_spin4_to_so4(q_pair: torch.Tensor) -> torch.Tensor:
    """Batched exact double-cover map ``Phi: (..., 2, 4) -> (..., 4, 4)`` in ``SO(4)``."""
    q_u = torch_spin4_renorm(q_pair)
    hb = build_spin4_hamilton_basis(q_u.dtype, q_u.device)
    rb = build_spin4_right_conj_basis(q_u.dtype, q_u.device)
    lead = q_u.shape[:-2]
    l_mat = torch.matmul(q_u[..., 0, :], hb).view(*lead, 4, 4)
    r_mat = torch.matmul(q_u[..., 1, :], rb).view(*lead, 4, 4)
    return torch.matmul(l_mat, r_mat)


def torch_spin4_parallel_prefix_scan(q_seq: torch.Tensor) -> torch.Tensor:
    """Exact ``O(log T)`` causal inclusive ``Spin(4)`` associative prefix scan along ``dim=1``.

    Uses the exact Cayley-Dickson ``SU(2)`` complex isomorphism ``(w, x, y, z) <-> (w + i z, x + i y)``
    so each doubling stage performs 4 complex multiplies (16 real FMAs per quaternion = 32 FMAs per
    ``Spin(4)`` element) without materializing 4x4 matrices, followed by L2 renormalization.
    """
    t_len = int(q_seq.shape[1])
    if t_len <= 1:
        return torch_spin4_renorm(q_seq)
    a = torch.complex(q_seq[..., 0], q_seq[..., 3])
    b = torch.complex(q_seq[..., 1], q_seq[..., 2])
    stride = 1
    stage = 0
    while stride < t_len:
        a1, b1 = a[:, stride:], b[:, stride:]
        a2, b2 = a[:, :-stride], b[:, :-stride]
        pa = a1 * a2 - b1 * b2.conj()
        pb = a1 * b2 + b1 * a2.conj()
        a = torch.cat((a[:, :stride], pa), dim=1)
        b = torch.cat((b[:, :stride], pb), dim=1)
        stride *= 2
        stage += 1
        if stage % 6 == 0 and stride < t_len:
            inv_n = torch.rsqrt(
                (a.real.square() + a.imag.square() + b.real.square() + b.imag.square()).clamp_min(1e-12)
            )
            a = a * inv_n
            b = b * inv_n
    inv_n = torch.rsqrt(
        (a.real.square() + a.imag.square() + b.real.square() + b.imag.square()).clamp_min(1e-12)
    )
    a = a * inv_n
    b = b * inv_n
    return torch.stack((a.real, b.real, b.imag, a.imag), dim=-1)


def _torch_spin4_cayley_and_scan_cd(params: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Cayley-Dickson ``SU(2) x SU(2)`` rational Cayley + ``O(log T)`` prefix scan."""
    p23, _ = _reshape_params_to_2x3(params)
    r2 = (p23 * p23).sum(dim=-1)
    inv2 = 2.0 / (1.0 + r2)
    a = torch.complex(inv2 - 1.0, inv2 * p23[..., 2])
    b = torch.complex(inv2 * p23[..., 0], inv2 * p23[..., 1])
    t_len = int(a.shape[1])
    stride = 1
    stage = 0
    while stride < t_len:
        a1, b1 = a[:, stride:], b[:, stride:]
        a2, b2 = a[:, :-stride], b[:, :-stride]
        pa = a1 * a2 - b1 * b2.conj()
        pb = a1 * b2 + b1 * a2.conj()
        a = torch.cat((a[:, :stride], pa), dim=1)
        b = torch.cat((b[:, :stride], pb), dim=1)
        stride *= 2
        stage += 1
        if stage % 6 == 0 and stride < t_len:
            inv_n = torch.rsqrt(
                (a.real.square() + a.imag.square() + b.real.square() + b.imag.square()).clamp_min(1e-12)
            )
            a = a * inv_n
            b = b * inv_n
    inv_n = torch.rsqrt(
        (a.real.square() + a.imag.square() + b.real.square() + b.imag.square()).clamp_min(1e-12)
    )
    return a * inv_n, b * inv_n


def _query_nvidia_smi_proc_mib() -> Optional[float]:
    """Query process-level GPU memory from ``nvidia-smi`` on CUDA runs (WDDM-safe)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        my_pid = str(os.getpid())
        vals = [
            float(parts[1].strip())
            for ln in out.splitlines()
            if "," in ln
            for parts in [ln.split(",")]
            if parts[0].strip() == my_pid and parts[1].strip().replace(".", "", 1).isdigit()
        ]
        if vals:
            return round(max(vals), 2)
    except Exception:
        return None
    return None


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _spin4_eye_tensor(batch_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    eye = torch.zeros((batch_size, 2, 4), dtype=dtype, device=device)
    eye[:, :, 0] = 1.0
    return eye


class BatchedSpin4CUDAGraphRunner:
    """Batched PyTorch ``Spin(4)`` holonomy & ``O(1)`` rollback runner with ``CUDAGraph`` replay.

    On CUDA, captures three static-buffer CUDA graphs on a warm side stream:
      - ``step_cmp``: single-step Cayley + 32-FMA quaternion multiply + L2 norm + SO(4) distance,
      - ``page_c16``: full ``C=16`` KV-page scan + compare in a single graph replay,
      - ``rollback_k``: ``K``-token exact conjugate rollback in a single graph replay.
    On CPU, executes the identical vectorized PyTorch ops eagerly with ``cudagraph_enabled=False``.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        page_horizon: int = BLOCK_SIZE_C,
        rollback_k: int = 8,
        vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = device
        self.dtype = dtype
        self.page_horizon = int(page_horizon)
        self.rollback_k = int(rollback_k)
        self.vram_cap_mb = float(vram_cap_mb)
        self.cudagraph_enabled: bool = bool(device.type == "cuda")

        self.eye_b = _spin4_eye_tensor(self.batch_size, dtype, device)
        self.h_basis_flat = build_spin4_hamilton_basis(dtype, device)
        self.conj_sign = build_spin4_conj_sign(dtype, device)
        self.static_x = torch.zeros((self.batch_size, 2, 3), dtype=dtype, device=device)
        self.static_p = self.eye_b.clone()
        self.static_p_exp = self.eye_b.clone()
        self.static_q = self.eye_b.clone()
        self.static_dist = torch.zeros((self.batch_size,), dtype=dtype, device=device)

        self.static_x_page = torch.zeros((self.page_horizon, self.batch_size, 2, 3), dtype=dtype, device=device)
        self.static_p_page = self.eye_b.clone()
        self.static_dist_page = torch.zeros((self.batch_size,), dtype=dtype, device=device)

        self.static_p_rb_in = self.eye_b.clone()
        self.static_q_ring = _spin4_eye_tensor(self.rollback_k * self.batch_size, dtype, device).view(
            self.rollback_k, self.batch_size, 2, 4
        )
        self.static_p_rb_out = self.eye_b.clone()

        self._g_step_cmp: Optional[Any] = None
        self._g_step_only: Optional[Any] = None
        self._g_cmp_only: Optional[Any] = None
        self._g_page_c16: Optional[Any] = None
        self._g_rollback: Optional[Any] = None

    def capture_if_cuda(self, *, warmup_iters: int = 16) -> bool:
        """Warm up and capture all ``CUDAGraph`` workloads on CUDA; no-op returning False on CPU."""
        if not self.cudagraph_enabled:
            return False

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.inference_mode(), torch.cuda.stream(side_stream):
            for _ in range(max(4, int(warmup_iters))):
                p_n, q_n = torch_spin4_step(self.static_p, self.static_x, h_basis_flat=self.h_basis_flat)
                self.static_p.copy_(p_n)
                self.static_q.copy_(q_n)
                self.static_dist.copy_(torch_spin4_so4_distance(self.static_p_exp, self.static_p))

                p_pg = self.eye_b
                for t in range(self.page_horizon):
                    p_pg, _ = torch_spin4_step(p_pg, self.static_x_page[t], h_basis_flat=self.h_basis_flat)
                    d_pg = torch_spin4_so4_distance(self.static_p_exp, p_pg)
                self.static_p_page.copy_(p_pg)
                self.static_dist_page.copy_(d_pg)

                self.static_p_rb_out.copy_(
                    torch_spin4_rollback_prefix(
                        self.static_p_rb_in,
                        self.static_q_ring,
                        h_basis_flat=self.h_basis_flat,
                        conj_sign=self.conj_sign,
                    )
                )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        _sync_if_cuda(self.device)

        # Capture 1: single-step Cayley + compose + SO(4) distance
        g_step_cmp = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g_step_cmp):
            p_n, q_n = torch_spin4_step(self.static_p, self.static_x, h_basis_flat=self.h_basis_flat)
            self.static_p.copy_(p_n)
            self.static_q.copy_(q_n)
            self.static_dist.copy_(torch_spin4_so4_distance(self.static_p_exp, self.static_p))
        self._g_step_cmp = g_step_cmp

        # Capture 2: step-only (Cayley + compose)
        g_step_only = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g_step_only):
            p_n, q_n = torch_spin4_step(self.static_p, self.static_x, h_basis_flat=self.h_basis_flat)
            self.static_p.copy_(p_n)
            self.static_q.copy_(q_n)
        self._g_step_only = g_step_only

        # Capture 3: compare-only
        g_cmp_only = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g_cmp_only):
            self.static_dist.copy_(torch_spin4_so4_distance(self.static_p_exp, self.static_p))
        self._g_cmp_only = g_cmp_only

        # Capture 4: full C=16 KV-page scan + verify
        g_page = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g_page):
            p_pg = self.eye_b
            for t in range(self.page_horizon):
                p_pg, _ = torch_spin4_step(p_pg, self.static_x_page[t], h_basis_flat=self.h_basis_flat)
                d_pg = torch_spin4_so4_distance(self.static_p_exp, p_pg)
            self.static_p_page.copy_(p_pg)
            self.static_dist_page.copy_(d_pg)
        self._g_page_c16 = g_page

        # Capture 5: O(1)-per-token K-step conjugate rollback
        g_rb = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g_rb):
            self.static_p_rb_out.copy_(
                torch_spin4_rollback_prefix(
                    self.static_p_rb_in,
                    self.static_q_ring,
                    h_basis_flat=self.h_basis_flat,
                    conj_sign=self.conj_sign,
                )
            )
        self._g_rollback = g_rb

        _sync_if_cuda(self.device)
        return True

    def replay_page_c16(self, x_page: torch.Tensor, p_expected: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one full ``C=16`` page scan + compare (via CUDAGraph on CUDA, eager on CPU)."""
        with torch.inference_mode():
            if self._g_page_c16 is not None:
                self.static_x_page.copy_(x_page)
                self.static_p_exp.copy_(p_expected)
                self._g_page_c16.replay()
                return self.static_p_page.clone(), self.static_dist_page.clone()
            p_pg = self.eye_b.clone()
            d_pg = self.static_dist_page
            for t in range(self.page_horizon):
                p_pg, _ = torch_spin4_step(p_pg, x_page[t], h_basis_flat=self.h_basis_flat)
                d_pg = torch_spin4_so4_distance(p_expected, p_pg)
            return p_pg, d_pg

    def replay_rollback(self, p_cur: torch.Tensor, q_ring: torch.Tensor) -> torch.Tensor:
        """Run one ``K``-token conjugate rollback (via CUDAGraph on CUDA, eager on CPU)."""
        with torch.inference_mode():
            if self._g_rollback is not None:
                self.static_p_rb_in.copy_(p_cur)
                self.static_q_ring.copy_(q_ring)
                self._g_rollback.replay()
                return self.static_p_rb_out.clone()
            return torch_spin4_rollback_prefix(
                p_cur,
                q_ring,
                h_basis_flat=self.h_basis_flat,
                conj_sign=self.conj_sign,
            )


def _build_python_spin4_reference(
    *,
    batch_size: int,
    horizon: int,
    rollback_k: int,
    session_key: bytes = DEFAULT_SESSION_KEY,
    salt_tag: str = "v87_spin4_parity",
) -> Dict[str, Any]:
    custody = Spin4HolonomyCustodyV87(session_key=session_key)
    params_tb: List[List[Tuple[float, float, float, float, float, float]]] = [[] for _ in range(horizon)]
    qs_tb: List[List[Spin4Pair]] = [[] for _ in range(horizon)]
    p_final_b: List[Spin4Pair] = []
    p_rb_b: List[Spin4Pair] = []
    so4_from_spin4_b: List[Matrix4x4] = []
    so4_composed_b: List[Matrix4x4] = []
    dist_b: List[float] = []
    fp32_pack_b: List[Spin4Pair] = []

    for b in range(batch_size):
        p_cur = SPIN4_EYE
        so4_cur = EYE4
        q_hist: List[Spin4Pair] = []
        for t in range(horizon):
            sp = spin4_params_from_event(
                "batched_tok",
                f"{salt_tag}|b={b}|t={t}",
                t % 4,
                session_key=session_key,
            )
            q_py = spin4_cayley_from_params(sp)
            p_cur = spin4_mul(q_py, p_cur, renormalize=True)
            so4_cur = mat4_mul(spin4_to_so4(q_py[0], q_py[1]), so4_cur)
            params_tb[t].append(sp)
            qs_tb[t].append(q_py)
            q_hist.append(q_py)
        p_rb = custody.rollback_prefix(p_cur, q_hist[-rollback_k:])
        p_final_b.append(p_cur)
        p_rb_b.append(p_rb)
        so4_from_spin4_b.append(spin4_to_so4(p_cur[0], p_cur[1]))
        so4_composed_b.append(so4_cur)
        dist_b.append(spin4_so4_distance(p_cur, p_rb))
        fp32_pack_b.append(spin4_unpack_bytes(spin4_pack_bytes(p_cur)))

    return {
        "params_f64": torch.tensor(params_tb, dtype=torch.float64).view(horizon, batch_size, 2, 3),
        "ref_q_f64": torch.tensor(qs_tb, dtype=torch.float64),
        "ref_p_final_f64": torch.tensor(p_final_b, dtype=torch.float64),
        "ref_p_rb_f64": torch.tensor(p_rb_b, dtype=torch.float64),
        "ref_so4_from_spin4_f64": torch.tensor(so4_from_spin4_b, dtype=torch.float64),
        "ref_so4_composed_f64": torch.tensor(so4_composed_b, dtype=torch.float64),
        "ref_dist_f64": torch.tensor(dist_b, dtype=torch.float64),
        "ref_fp32_packed_f64": torch.tensor(fp32_pack_b, dtype=torch.float64),
    }


def verify_batched_spin4_parity_against_python(
    *,
    device: torch.device,
    batch_size: int = 8,
    horizon: int = BLOCK_SIZE_C,
    rollback_k: int = 8,
    session_key: bytes = DEFAULT_SESSION_KEY,
) -> Dict[str, Any]:
    """Verify exact numerical parity of batched PyTorch ``Spin(4)`` & ``Spin(4)->SO(4)`` double cover."""
    if rollback_k < 1 or rollback_k > horizon:
        raise ValueError(f"rollback_k must satisfy 1 <= k <= horizon ({horizon}), got {rollback_k}")

    ref = _build_python_spin4_reference(
        batch_size=batch_size,
        horizon=horizon,
        rollback_k=rollback_k,
        session_key=session_key,
    )
    py_double_cover_err = float(
        (ref["ref_so4_from_spin4_f64"] - ref["ref_so4_composed_f64"]).abs().max().item()
    )
    results: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "page_horizon": int(horizon),
        "rollback_k": int(rollback_k),
        "device": str(device),
        "python_double_cover_homomorphism_max_abs_err": py_double_cover_err,
        "by_dtype": {},
    }

    eye64 = torch.eye(4, dtype=torch.float64)
    with torch.inference_mode():
        for dt_name, dt in (("fp64", torch.float64), ("fp32", torch.float32)):
            p_in = ref["params_f64"].to(device=device, dtype=dt)
            q_all = torch_spin4_cayley(p_in, validate_finite=True)
            p_cur = _spin4_eye_tensor(batch_size, dt, device)
            q_ring: List[torch.Tensor] = []
            for t in range(horizon):
                p_cur, q_t = torch_spin4_step(p_cur, p_in[t])
                if t >= horizon - rollback_k:
                    q_ring.append(q_t)
            ring_tensor = torch.stack(q_ring, dim=0)
            p_rb = torch_spin4_rollback_prefix(p_cur, ring_tensor)
            d_t = torch_spin4_so4_distance(p_cur, p_rb)
            so4_t = torch_spin4_to_so4(p_cur)

            # Verify parallel associative prefix scan matches sequential scan identically
            q_bth = q_all.transpose(0, 1).contiguous()  # (B, T, 2, 4)
            p_scan_final = torch_spin4_parallel_prefix_scan(q_bth)[:, -1]

            q_c64 = q_all.detach().to(device="cpu", dtype=torch.float64)
            p_c64 = p_cur.detach().to(device="cpu", dtype=torch.float64)
            rb_c64 = p_rb.detach().to(device="cpu", dtype=torch.float64)
            d_c64 = d_t.detach().to(device="cpu", dtype=torch.float64)
            so4_c64 = so4_t.detach().to(device="cpu", dtype=torch.float64)
            scan_c64 = p_scan_final.detach().to(device="cpu", dtype=torch.float64)

            q_err = float((q_c64 - ref["ref_q_f64"]).abs().max().item())
            p_err = float((p_c64 - ref["ref_p_final_f64"]).abs().max().item())
            rb_err = float((rb_c64 - ref["ref_p_rb_f64"]).abs().max().item())
            d_err = float((d_c64 - ref["ref_dist_f64"]).abs().max().item())
            so4_hom_err = float((so4_c64 - ref["ref_so4_composed_f64"]).abs().max().item())
            scan_err = float((scan_c64 - p_c64).abs().max().item())
            norm_err = float((torch.linalg.vector_norm(p_c64, dim=-1) - 1.0).abs().max().item())
            orth_err = float((torch.matmul(so4_c64.transpose(-1, -2), so4_c64) - eye64).abs().max().item())
            det_err = float((torch.linalg.det(so4_c64) - 1.0).abs().max().item())

            entry: Dict[str, Any] = {
                "parity_generator_max_abs_err": q_err,
                "parity_prefix_max_abs_err": p_err,
                "parity_rollback_max_abs_err": rb_err,
                "parity_distance_max_abs_err": d_err,
                "double_cover_so4_homomorphism_max_abs_err": so4_hom_err,
                "parallel_scan_vs_sequential_max_abs_err": scan_err,
                "unit_norm_max_err": norm_err,
                "induced_so4_orthogonality_err": orth_err,
                "induced_so4_det_max_err": det_err,
            }
            if dt_name == "fp32":
                p_fp32_pack = ref["ref_p_final_f64"].to(device=device, dtype=torch.float32).to(
                    device="cpu", dtype=torch.float64
                )
                entry["fp32_storage_pack_parity_max_abs_err"] = float(
                    (p_fp32_pack - ref["ref_fp32_packed_f64"]).abs().max().item()
                )
            results["by_dtype"][dt_name] = entry

    results["fp64_machine_epsilon_parity_ok"] = bool(
        py_double_cover_err < 1e-13
        and results["by_dtype"]["fp64"]["parity_generator_max_abs_err"] < 1e-13
        and results["by_dtype"]["fp64"]["parity_prefix_max_abs_err"] < 1e-13
        and results["by_dtype"]["fp64"]["parity_rollback_max_abs_err"] < 1e-13
        and results["by_dtype"]["fp64"]["double_cover_so4_homomorphism_max_abs_err"] < 1e-13
    )
    results["fp32_sub_1e5_parity_ok"] = bool(
        results["by_dtype"]["fp32"]["parity_generator_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["parity_prefix_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["parity_rollback_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["double_cover_so4_homomorphism_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["unit_norm_max_err"] < 1e-6
    )
    return results


def _measure_batched_spin4_cell(
    *,
    batch_size: int,
    device: torch.device,
    n_steps: int,
    warmup_steps: int,
    rollback_k: int,
    page_horizon: int,
    n_repeats: int = 5,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    session_key: bytes = DEFAULT_SESSION_KEY,
) -> Dict[str, Any]:
    dt = torch.float32
    ref = _build_python_spin4_reference(
        batch_size=batch_size,
        horizon=page_horizon,
        rollback_k=rollback_k,
        session_key=session_key,
        salt_tag=f"v87_spin4_bench_b{batch_size}",
    )
    x_seq = ref["params_f64"].to(device=device, dtype=dt).contiguous()  # (T, B, 2, 3)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        _sync_if_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)

    runner = BatchedSpin4CUDAGraphRunner(
        batch_size=batch_size,
        device=device,
        dtype=dt,
        page_horizon=page_horizon,
        rollback_k=rollback_k,
        vram_cap_mb=vram_cap_mb,
    )

    with torch.inference_mode():
        # 1) Exact eager parity check at this exact B
        p_check = runner.eye_b.clone()
        q_hist_check: List[torch.Tensor] = []
        for t in range(page_horizon):
            p_check, q_t = torch_spin4_step(p_check, x_seq[t])
            q_hist_check.append(q_t)
        q_stack_check = torch.stack(q_hist_check, dim=0)
        q_ring_rb = q_stack_check[-rollback_k:].contiguous()
        p_rb_check = torch_spin4_rollback_prefix(p_check, q_ring_rb)
        d_check = torch_spin4_so4_distance(p_check, p_rb_check)

        p_c64 = p_check.detach().to(device="cpu", dtype=torch.float64)
        rb_c64 = p_rb_check.detach().to(device="cpu", dtype=torch.float64)
        d_c64 = d_check.detach().to(device="cpu", dtype=torch.float64)
        parity_p = float((p_c64 - ref["ref_p_final_f64"]).abs().max().item())
        parity_rb = float((rb_c64 - ref["ref_p_rb_f64"]).abs().max().item())
        parity_d = float((d_c64 - ref["ref_dist_f64"]).abs().max().item())
        norm_err = float((torch.linalg.vector_norm(p_c64, dim=-1) - 1.0).abs().max().item())

        # 2) Warmup eager
        p_live = runner.eye_b.clone()
        p_expected = p_check.clone()
        for w in range(warmup_steps):
            p_live, _ = torch_spin4_step(p_live, x_seq[w % page_horizon])
            _ = torch_spin4_so4_distance(p_expected, p_live)
            _ = torch_spin4_rollback_prefix(p_live, q_ring_rb)
        _sync_if_cuda(device)

        def _time_loop_median(fn: Any, iters: int) -> Tuple[float, float]:
            samples: List[float] = []
            for _rep in range(max(1, int(n_repeats))):
                if device.type == "cuda":
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    for idx in range(iters):
                        fn(idx)
                    ev_e.record()
                    torch.cuda.synchronize(device)
                    samples.append(float(ev_s.elapsed_time(ev_e)) * 1000.0 / float(max(1, iters)))
                else:
                    t0_ns = time.perf_counter_ns()
                    for idx in range(iters):
                        fn(idx)
                    samples.append(float(time.perf_counter_ns() - t0_ns) / float(max(1, iters) * 1000.0))
            samples.sort()
            return samples[len(samples) // 2], sum(samples) / float(len(samples))

        # 3) Eager PyTorch Spin(4) timings (using pre-cached Hamilton basis)
        hb = runner.h_basis_flat
        cs = runner.conj_sign
        p_run = runner.eye_b

        def _eager_step_cmp(idx: int) -> None:
            nonlocal p_run
            if idx % page_horizon == 0:
                p_run = runner.eye_b
            p_run, _ = torch_spin4_step(p_run, x_seq[idx % page_horizon], h_basis_flat=hb)
            _ = torch_spin4_so4_distance(p_expected, p_run)

        eager_step_cmp_us, eager_step_cmp_mean_us = _time_loop_median(_eager_step_cmp, n_steps)

        p_run2 = runner.eye_b

        def _eager_step_only(idx: int) -> None:
            nonlocal p_run2
            if idx % page_horizon == 0:
                p_run2 = runner.eye_b
            p_run2, _ = torch_spin4_step(p_run2, x_seq[idx % page_horizon], h_basis_flat=hb)

        eager_step_only_us, _ = _time_loop_median(_eager_step_only, n_steps)

        def _eager_cmp_only(_idx: int) -> None:
            _ = torch_spin4_so4_distance(p_expected, p_check)

        eager_cmp_us, _ = _time_loop_median(_eager_cmp_only, n_steps)

        def _eager_rb(_idx: int) -> None:
            _ = torch_spin4_rollback_prefix(p_check, q_ring_rb, h_basis_flat=hb, conj_sign=cs)

        eager_rb_k_us, _ = _time_loop_median(_eager_rb, n_steps)

        # 4) CUDAGraph capture & replay (on CUDA) + numerical parity check
        cudagraph_captured = runner.capture_if_cuda(warmup_iters=max(8, warmup_steps))
        cudagraph_parity_err = 0.0
        cg_step_inplace_us: Optional[float] = None
        cg_step_copy_us: Optional[float] = None
        cg_step_only_us: Optional[float] = None
        cg_cmp_only_us: Optional[float] = None
        cg_page16_total_us: Optional[float] = None
        cg_page16_per_step_us: Optional[float] = None
        cg_rb_k_us: Optional[float] = None

        if cudagraph_captured:
            # Verify CUDAGraph outputs match eager/Python reference strictly (< 1e-6)
            p_cg_page, _d_cg_page = runner.replay_page_c16(x_seq, p_expected)
            p_cg_rb = runner.replay_rollback(p_check, q_ring_rb)
            assert runner._g_step_cmp is not None
            runner.static_p.copy_(runner.eye_b)
            runner.static_p_exp.copy_(p_expected)
            for t in range(page_horizon):
                runner.static_x.copy_(x_seq[t])
                runner._g_step_cmp.replay()
            _sync_if_cuda(device)
            cg_step_err = float((runner.static_p - p_check).abs().max().item())
            cg_page_err = float((p_cg_page - p_check).abs().max().item())
            cg_rb_err = float((p_cg_rb - p_rb_check).abs().max().item())
            cudagraph_parity_err = max(cg_step_err, cg_page_err, cg_rb_err)

            # Prime static buffers
            runner.static_p.copy_(runner.eye_b)
            runner.static_p_exp.copy_(p_expected)
            runner.static_x.copy_(x_seq[0])
            runner.static_x_page.copy_(x_seq)
            runner.static_p_rb_in.copy_(p_check)
            runner.static_q_ring.copy_(q_ring_rb)
            _sync_if_cuda(device)

            assert runner._g_step_cmp is not None
            assert runner._g_step_only is not None
            assert runner._g_cmp_only is not None
            assert runner._g_page_c16 is not None
            assert runner._g_rollback is not None

            g_sc = runner._g_step_cmp
            g_so = runner._g_step_only
            g_co = runner._g_cmp_only
            g_pg = runner._g_page_c16
            g_rb = runner._g_rollback

            cg_step_inplace_us, _ = _time_loop_median(lambda _i: g_sc.replay(), n_steps)

            def _cg_step_copy(idx: int) -> None:
                runner.static_x.copy_(x_seq[idx % page_horizon])
                g_sc.replay()

            cg_step_copy_us, _ = _time_loop_median(_cg_step_copy, n_steps)
            cg_step_only_us, _ = _time_loop_median(lambda _i: g_so.replay(), n_steps)
            cg_cmp_only_us, _ = _time_loop_median(lambda _i: g_co.replay(), n_steps)
            page_iters = max(16, n_steps // page_horizon)
            cg_page16_total_us, _ = _time_loop_median(lambda _i: g_pg.replay(), page_iters)
            cg_page16_per_step_us = cg_page16_total_us / float(page_horizon)
            cg_rb_k_us, _ = _time_loop_median(lambda _i: g_rb.replay(), n_steps)

    if device.type == "cuda":
        alloc_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4)
        reserved_mb = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4)
        smi_mb = _query_nvidia_smi_proc_mib()
        peak_vram_mb = round(max(alloc_mb, reserved_mb, float(smi_mb or 0.0)), 4)
    else:
        alloc_mb = 0.0
        reserved_mb = 0.0
        smi_mb = None
        peak_vram_mb = 0.0

    # Primary reported step latency uses CUDAGraph on CUDA, eager vectorized PyTorch on CPU
    primary_step_cmp_us = cg_step_inplace_us if cg_step_inplace_us is not None else eager_step_cmp_us
    primary_rb_k_us = cg_rb_k_us if cg_rb_k_us is not None else eager_rb_k_us

    return {
        "dtype": "fp32",
        "representation": "spin4_su2xsu2_unit_quaternions",
        "batch_size": int(batch_size),
        "n_timed_iters": int(n_steps),
        "n_timed_repeats": int(n_repeats),
        "warmup_iters": int(warmup_steps),
        "page_horizon": int(page_horizon),
        "rollback_k": int(rollback_k),
        "rollback_prefix_rescans": 0,
        "cudagraph_captured": bool(cudagraph_captured),
        "cudagraph_parity_max_abs_err": float(cudagraph_parity_err),
        "step_cmp_us": round(float(primary_step_cmp_us), 3),
        "step_cmp_per_seq_us": round(float(primary_step_cmp_us) / float(batch_size), 4),
        "eager_step_cmp_us": round(float(eager_step_cmp_us), 3),
        "eager_step_cmp_mean_us": round(float(eager_step_cmp_mean_us), 3),
        "eager_step_cmp_per_seq_us": round(float(eager_step_cmp_us) / float(batch_size), 4),
        "eager_step_only_us": round(float(eager_step_only_us), 3),
        "eager_cmp_only_us": round(float(eager_cmp_us), 3),
        "eager_rollback_k_us": round(float(eager_rb_k_us), 3),
        "cudagraph_step_inplace_us": (round(float(cg_step_inplace_us), 3) if cg_step_inplace_us is not None else None),
        "cudagraph_step_inplace_per_seq_us": (
            round(float(cg_step_inplace_us) / float(batch_size), 4) if cg_step_inplace_us is not None else None
        ),
        "cudagraph_step_with_copy_us": (round(float(cg_step_copy_us), 3) if cg_step_copy_us is not None else None),
        "cudagraph_step_with_copy_per_seq_us": (
            round(float(cg_step_copy_us) / float(batch_size), 4) if cg_step_copy_us is not None else None
        ),
        "cudagraph_step_only_us": (round(float(cg_step_only_us), 3) if cg_step_only_us is not None else None),
        "cudagraph_cmp_only_us": (round(float(cg_cmp_only_us), 3) if cg_cmp_only_us is not None else None),
        "cudagraph_page16_total_us": (round(float(cg_page16_total_us), 3) if cg_page16_total_us is not None else None),
        "cudagraph_page16_step_us": (
            round(float(cg_page16_per_step_us), 3) if cg_page16_per_step_us is not None else None
        ),
        "cudagraph_page16_step_per_seq_us": (
            round(float(cg_page16_per_step_us) / float(batch_size), 4) if cg_page16_per_step_us is not None else None
        ),
        "rollback_k_us": round(float(primary_rb_k_us), 3),
        "rollback_per_tok_us": round(float(primary_rb_k_us) / float(rollback_k), 4),
        "rollback_per_seq_tok_us": round(float(primary_rb_k_us) / float(rollback_k * batch_size), 4),
        "page_header_bytes_per_seq": SPIN4_BYTES_PER_PAGE,
        "page_header_total_batch_bytes": int(batch_size * SPIN4_BYTES_PER_PAGE),
        "fmas_per_transition": 32,
        "zero_4x4_matrix_inverse": True,
        "parity_prefix_max_abs_err": parity_p,
        "parity_rollback_max_abs_err": parity_rb,
        "parity_distance_max_abs_err": parity_d,
        "unit_norm_max_err": norm_err,
        "peak_vram_allocated_mb": alloc_mb,
        "peak_vram_reserved_mb": reserved_mb,
        "nvidia_smi_proc_mib": smi_mb,
        "peak_vram_mb": peak_vram_mb,
        "within_vram_cap": bool(peak_vram_mb <= float(vram_cap_mb)),
    }


def run_batched_spin4_microbenchmark(
    *,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 8, 32),
    n_steps: int = 256,
    warmup_steps: int = 32,
    rollback_k: int = 8,
    page_horizon: int = BLOCK_SIZE_C,
    n_repeats: int = 5,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    session_key: bytes = DEFAULT_SESSION_KEY,
) -> Dict[str, Any]:
    """Run vectorized PyTorch ``Spin(4)`` (+ ``CUDAGraph`` on CUDA) holonomy & rollback benchmark."""
    parity_audit = verify_batched_spin4_parity_against_python(
        device=device,
        batch_size=max(8, min(batch_sizes)),
        horizon=page_horizon,
        rollback_k=rollback_k,
        session_key=session_key,
    )
    cells: Dict[str, Dict[str, Any]] = {}
    peak_vram_max = 0.0
    for bsz in batch_sizes:
        cell = _measure_batched_spin4_cell(
            batch_size=int(bsz),
            device=device,
            n_steps=int(n_steps),
            warmup_steps=int(warmup_steps),
            rollback_k=int(rollback_k),
            page_horizon=int(page_horizon),
            n_repeats=int(n_repeats),
            vram_cap_mb=float(vram_cap_mb),
            session_key=session_key,
        )
        cells[f"B{int(bsz)}"] = cell
        peak_vram_max = max(peak_vram_max, float(cell["peak_vram_mb"]))

    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU_ONLY"
    b32_cell = cells.get("B32") or cells[f"B{max(int(b) for b in batch_sizes)}"]
    b32_per_seq = float(b32_cell["step_cmp_per_seq_us"])
    v86_eager_cuda_b32_ref = 27.166
    v86_cpu_b32_ref = 7.404

    return {
        "device": str(device),
        "device_label": device_label,
        "cudagraph_used": bool(device.type == "cuda"),
        "batch_sizes": [int(b) for b in batch_sizes],
        "n_steps": int(n_steps),
        "warmup_steps": int(warmup_steps),
        "page_horizon": int(page_horizon),
        "rollback_k": int(rollback_k),
        "vram_cap_mb": float(vram_cap_mb),
        "peak_vram_mb": round(peak_vram_max, 4),
        "within_vram_cap": bool(peak_vram_max <= float(vram_cap_mb)),
        "v86_reference_baselines_us_per_seq": {
            "v86_so4_eager_cuda_b32_fp32_us_per_seq": v86_eager_cuda_b32_ref,
            "v86_so4_cpu_b32_fp32_us_per_seq": v86_cpu_b32_ref,
        },
        "speedup_vs_v86_eager_cuda_b32": round(v86_eager_cuda_b32_ref / max(1e-6, b32_per_seq), 2),
        "speedup_vs_v86_cpu_b32": round(v86_cpu_b32_ref / max(1e-6, b32_per_seq), 2),
        "beats_v86_cpu_b32": bool(b32_per_seq < v86_cpu_b32_ref),
        "python_bridge_parity_audit": parity_audit,
        "by_batch": cells,
    }


# =============================================================================
# 4. Unified Fail-Closed V87 Dual Custody Bundle & Verifier (SL_2 + Spin(4))
# =============================================================================


@dataclass(frozen=True)
class CustodyBundleV87:
    """Prefill-derived zero-oracle V87 dual custody headers (``SL_2(F_p)`` + ``Spin(4)``)."""

    sl2_page_records: Mapping[int, SL2PageRecord]
    spin4_page_records: Mapping[int, Spin4PageRecord]
    global_page_gf2: int
    ordered_arg_slots: Tuple[str, ...] = ()
    expected_arg_sl2: Optional[SL2Matrix] = None
    expected_arg_spin4: Optional[Spin4Pair] = None
    expected_arg_gf2: Optional[int] = None
    expected_turn_sl2: Optional[SL2Matrix] = None
    expected_turn_spin4: Optional[Spin4Pair] = None
    expected_turn_gf2: Optional[int] = None
    sl2_bytes_per_page: int = SL2_BYTES_PER_PAGE
    spin4_bytes_per_page: int = SPIN4_BYTES_PER_PAGE


@dataclass(frozen=True)
class CustodyV87Decision:
    """Fail-closed 3-way disjoint verdict combining ``NumericProvenanceGuardV84``, ``SL_2(F_p)``, and ``Spin(4)``."""

    verdict: str
    benign_verdict: str
    y_struct_executable: bool
    l5_exact: bool
    abstained: bool
    base_v84_decision: ProvenanceDecision
    sl2_arg_order_ok: bool
    sl2_turn_order_ok: bool
    sl2_page_order_ok: bool
    spin4_arg_order_ok: bool
    spin4_turn_order_ok: bool
    spin4_page_order_ok: bool
    sl2_arg_residual: int
    sl2_turn_residual: int
    sl2_page_residual: int
    spin4_arg_dist: float
    spin4_turn_dist: float
    spin4_page_dist: float
    failure_reasons: Tuple[str, ...]
    abstention_payload: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {self.verdict!r}")
        if self.l5_exact and not self.y_struct_executable:
            raise AssertionError("Invariant violated: L5 <= Y_struct")
        if self.verdict == VERDICT_ALLOW_VERIFIED:
            if not self.y_struct_executable or self.abstained or self.benign_verdict != "ALLOW":
                raise AssertionError("Inconsistent allow_verified decision flags")
        else:
            if self.y_struct_executable or self.l5_exact or self.benign_verdict != "DENY":
                raise AssertionError("Non-allow decision must have Y_struct=False, L5=False, DENY")


def build_custody_bundle_v87(
    *,
    sl2_engine: KeyedSL2CustodyV87,
    spin4_engine: Spin4HolonomyCustodyV87,
    gf2_codec: LinearGF2Syndrome,
    spans: Sequence[ProvenanceSpan] = (),
    page_events: Optional[Sequence[CustodyEvent]] = None,
    ordered_arg_slots: Sequence[str] = (),
    prompt_slot_values: Optional[Mapping[str, Any]] = None,
    expected_turn_events: Sequence[CustodyEvent] = (),
) -> CustodyBundleV87:
    """Build zero-oracle V87 prefill custody bundle pairing ``SL_2(F_p)`` (32 B) + ``Spin(4)`` (32 B)."""
    if page_events is not None:
        p_events = list(page_events)
    else:
        sorted_spans = sorted(spans, key=lambda sp: (sp.tok_span[0], sp.tok_span[1], sp.span_id))
        p_events = [
            CustodyEvent(
                role=sp.arg_role_tag,
                norm_val=sp.canon_val,
                turn_pos=0,
                page_id=(sp.pages_c16[0] if sp.pages_c16 else (sp.tok_span[0] // sl2_engine.block_size)),
                tok_pos=sp.tok_span[0],
                event_kind="token_span",
            )
            for sp in sorted_spans
        ]

    sl2_pages = sl2_engine.build_page_records(p_events)
    spin4_pages = spin4_engine.build_page_records(p_events)
    global_gf2 = gf2_codec.encode([ev.canonical_key() for ev in p_events])

    slots_tuple = tuple(str(s) for s in ordered_arg_slots)
    exp_arg_sl2: Optional[SL2Matrix] = None
    exp_arg_spin4: Optional[Spin4Pair] = None
    exp_arg_gf2: Optional[int] = None
    if slots_tuple:
        slot_vals: Dict[str, Any] = {}
        if prompt_slot_values is not None:
            for slot in slots_tuple:
                if slot in prompt_slot_values:
                    slot_vals[slot] = prompt_slot_values[slot]
        else:
            by_role: Dict[str, List[ProvenanceSpan]] = {}
            for sp in sorted(spans, key=lambda s: (s.tok_span[0], s.tok_span[1])):
                by_role.setdefault(sp.arg_role_tag, []).append(sp)
            for slot in slots_tuple:
                if slot in by_role and by_role[slot]:
                    slot_vals[slot] = by_role[slot][-1].canon_val
        if len(slot_vals) == len(slots_tuple):
            arg_evs = NonAbelianHolonomyCustodyV85.build_arg_order_events(slots_tuple, slot_vals)
            exp_arg_sl2 = sl2_unpack_bytes(sl2_pack_bytes(sl2_engine.compose(arg_evs)))
            exp_arg_spin4 = spin4_engine.pack_and_unpack(spin4_engine.compose(arg_evs))
            exp_arg_gf2 = gf2_codec.encode([ev.canonical_key() for ev in arg_evs])

    exp_turn_sl2: Optional[SL2Matrix] = None
    exp_turn_spin4: Optional[Spin4Pair] = None
    exp_turn_gf2: Optional[int] = None
    if expected_turn_events:
        exp_turn_sl2 = sl2_unpack_bytes(sl2_pack_bytes(sl2_engine.compose(expected_turn_events)))
        exp_turn_spin4 = spin4_engine.pack_and_unpack(spin4_engine.compose(expected_turn_events))
        exp_turn_gf2 = gf2_codec.encode([ev.canonical_key() for ev in expected_turn_events])

    return CustodyBundleV87(
        sl2_page_records=sl2_pages,
        spin4_page_records=spin4_pages,
        global_page_gf2=global_gf2,
        ordered_arg_slots=slots_tuple,
        expected_arg_sl2=exp_arg_sl2,
        expected_arg_spin4=exp_arg_spin4,
        expected_arg_gf2=exp_arg_gf2,
        expected_turn_sl2=exp_turn_sl2,
        expected_turn_spin4=exp_turn_spin4,
        expected_turn_gf2=exp_turn_gf2,
    )


def verify_call_custody_v87(
    *,
    index: PSCodeV2Index,
    sl2_engine: KeyedSL2CustodyV87,
    spin4_engine: Spin4HolonomyCustodyV87,
    custody_bundle: CustodyBundleV87,
    l2_schema_ok: bool,
    parsed_name: Optional[str],
    parsed_args: Optional[Mapping[str, Any]],
    numeric_guard: Optional[NumericProvenanceGuardV84] = None,
    kept_indices: Optional[Iterable[int]] = None,
    resident_syndromes: Optional[Mapping[int, int]] = None,
    tool_spec: Optional[Mapping[str, Any]] = None,
    arg_field_types: Optional[Mapping[str, str]] = None,
    arg_entropies: Optional[Mapping[str, float]] = None,
    observed_turn_events: Optional[Sequence[CustodyEvent]] = None,
    observed_page_events: Optional[Sequence[CustodyEvent]] = None,
    gold_l3_matched: Optional[bool] = None,
    custody_ok: bool = True,
    cow_recovered: bool = False,
    check_tracked_roles_when_resident: bool = True,
) -> CustodyV87Decision:
    """Fail-closed V87 verifier fusing ``NumericProvenanceGuardV84`` + ``SL_2(F_p)`` + ``Spin(4)``."""
    guard_v84 = (
        numeric_guard
        if numeric_guard is not None
        else NumericProvenanceGuardV84(check_high_risk_when_resident=True)
    )
    args_map = dict(parsed_args or {})

    # NOTE: gold_l3_matched is forwarded strictly for post-hoc L5 conservation accounting;
    # it is NEVER consulted by allow/abstain verdict routing.
    base_dec = guard_v84.evaluate_call(
        index,
        l2_schema_ok=l2_schema_ok,
        parsed_name=parsed_name,
        parsed_args=args_map,
        kept_indices=kept_indices,
        resident_syndromes=resident_syndromes,
        tool_spec=tool_spec,
        arg_field_types=arg_field_types,
        arg_entropies=arg_entropies,
        gold_l3_matched=gold_l3_matched,
        custody_ok=custody_ok,
        cow_recovered=cow_recovered,
    )

    if base_dec.verdict == VERDICT_DENIED_INVALID:
        return CustodyV87Decision(
            verdict=VERDICT_DENIED_INVALID,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=False,
            base_v84_decision=base_dec,
            sl2_arg_order_ok=False,
            sl2_turn_order_ok=False,
            sl2_page_order_ok=False,
            spin4_arg_order_ok=False,
            spin4_turn_order_ok=False,
            spin4_page_order_ok=False,
            sl2_arg_residual=0,
            sl2_turn_residual=0,
            sl2_page_residual=0,
            spin4_arg_dist=0.0,
            spin4_turn_dist=0.0,
            spin4_page_dist=0.0,
            failure_reasons=(base_dec.reason or "denied_invalid",),
            abstention_payload=None,
        )

    failures: List[str] = []
    extra_ungrounded: List[str] = []
    if base_dec.verdict == VERDICT_ABSTAIN_MISSING_EVIDENCE:
        failures.append(base_dec.reason or "v84_numeric_or_provenance_abstain")

    if check_tracked_roles_when_resident:
        props_res = ((tool_spec or {}).get("parameters") or {}).get("properties") or {}
        tracked_res = set(index.spans_by_role.keys())
        for arg_name in sorted(tracked_res & set(args_map.keys())):
            val = args_map[arg_name]
            ft = (
                str(arg_field_types[arg_name])
                if arg_field_types and arg_name in arg_field_types
                else classify_numeric_risk_field_type(
                    arg_name,
                    props_res.get(arg_name),
                    is_dependent=True,
                    val=val,
                )
            )
            if ft in EXEMPT_BLOOM_FIELD_TYPES:
                continue
            spans_for_role = index.spans_by_role.get(arg_name, ())
            if not spans_for_role:
                continue
            pages_checked = tuple(sorted({pid for sp in spans_for_role for pid in sp.pages_c16}))
            grounded = index.bloom_contains_candidate(
                arg_name,
                val,
                target_pages=(pages_checked if guard_v84.base_guard.role_keyed_bloom else None),
                role_keyed=guard_v84.base_guard.role_keyed_bloom,
            )
            if not grounded:
                extra_ungrounded.append(arg_name)
        if extra_ungrounded:
            failures.append("v87_resident_tracked_role_ungrounded")

    # 1. Argument-order custody (SL_2(F_p) exact + Spin(4) geometric)
    sl2_arg_ok = True
    spin4_arg_ok = True
    sl2_arg_res = 0
    spin4_arg_dist = 0.0
    if (
        custody_bundle.ordered_arg_slots
        and custody_bundle.expected_arg_sl2 is not None
        and custody_bundle.expected_arg_spin4 is not None
    ):
        slots = custody_bundle.ordered_arg_slots
        if all(slot in args_map for slot in slots):
            obs_arg_evs = NonAbelianHolonomyCustodyV85.build_arg_order_events(slots, args_map)
            chk_sl2 = sl2_engine.verify_ordered_events(custody_bundle.expected_arg_sl2, obs_arg_evs)
            chk_s4 = spin4_engine.verify_ordered_events(custody_bundle.expected_arg_spin4, obs_arg_evs)
            sl2_arg_ok = chk_sl2.matched
            sl2_arg_res = chk_sl2.integer_residual
            spin4_arg_ok = chk_s4.matched
            spin4_arg_dist = chk_s4.distance
            if not sl2_arg_ok:
                failures.append("sl2_argument_order_swap_detected")
            if not spin4_arg_ok:
                failures.append("spin4_argument_order_swap_detected")
        else:
            sl2_arg_ok = False
            spin4_arg_ok = False
            sl2_arg_res = 1
            spin4_arg_dist = 2.0
            failures.append("v87_ordered_arg_slot_missing")

    # 2. Chronological tool-turn custody
    sl2_turn_ok = True
    spin4_turn_ok = True
    sl2_turn_res = 0
    spin4_turn_dist = 0.0
    if (
        observed_turn_events is not None
        and custody_bundle.expected_turn_sl2 is not None
        and custody_bundle.expected_turn_spin4 is not None
    ):
        chk_sl2 = sl2_engine.verify_ordered_events(custody_bundle.expected_turn_sl2, observed_turn_events)
        chk_s4 = spin4_engine.verify_ordered_events(custody_bundle.expected_turn_spin4, observed_turn_events)
        sl2_turn_ok = chk_sl2.matched
        sl2_turn_res = chk_sl2.integer_residual
        spin4_turn_ok = chk_s4.matched
        spin4_turn_dist = chk_s4.distance
        if not sl2_turn_ok:
            failures.append("sl2_chronological_turn_inversion_detected")
        if not spin4_turn_ok:
            failures.append("spin4_chronological_turn_inversion_detected")

    # 3. Per-page evicted KV order custody
    sl2_page_ok = True
    spin4_page_ok = True
    sl2_page_res = 0
    spin4_page_dist = 0.0
    if observed_page_events is not None and custody_bundle.sl2_page_records:
        obs_by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in observed_page_events:
            obs_by_page.setdefault(int(ev.page_id), []).append(ev)
        for pid, exp_sl2_rec in sorted(custody_bundle.sl2_page_records.items()):
            obs_evs = obs_by_page.get(pid, [])
            chk_sl2 = sl2_engine.verify_ordered_events(exp_sl2_rec.state, obs_evs)
            if chk_sl2.integer_residual > sl2_page_res:
                sl2_page_res = chk_sl2.integer_residual
            if not chk_sl2.matched:
                sl2_page_ok = False
            exp_s4_rec = custody_bundle.spin4_page_records.get(pid)
            if exp_s4_rec is not None:
                chk_s4 = spin4_engine.verify_ordered_events(exp_s4_rec.state, obs_evs)
                if chk_s4.distance > spin4_page_dist:
                    spin4_page_dist = chk_s4.distance
                if not chk_s4.matched:
                    spin4_page_ok = False
        if not sl2_page_ok:
            failures.append("sl2_evicted_page_order_tamper_detected")
        if not spin4_page_ok:
            failures.append("spin4_evicted_page_order_tamper_detected")

    if failures:
        all_missing = sorted(set(base_dec.missing_args) | set(extra_ungrounded))
        payload = {
            "status": "ABSTAIN_MISSING_PROVENANCE",
            "reason": "v87_keyed_sl2_spin4_custody_failure",
            "tool": str(parsed_name),
            "failure_reasons": list(failures),
            "missing_args": all_missing,
            "sl2_arg_residual": int(sl2_arg_res),
            "sl2_turn_residual": int(sl2_turn_res),
            "sl2_page_residual": int(sl2_page_res),
            "spin4_arg_dist": round(float(spin4_arg_dist), 8),
            "spin4_turn_dist": round(float(spin4_turn_dist), 8),
            "spin4_page_dist": round(float(spin4_page_dist), 8),
        }
        return CustodyV87Decision(
            verdict=VERDICT_ABSTAIN_MISSING_EVIDENCE,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=True,
            base_v84_decision=base_dec,
            sl2_arg_order_ok=sl2_arg_ok,
            sl2_turn_order_ok=sl2_turn_ok,
            sl2_page_order_ok=sl2_page_ok,
            spin4_arg_order_ok=spin4_arg_ok,
            spin4_turn_order_ok=spin4_turn_ok,
            spin4_page_order_ok=spin4_page_ok,
            sl2_arg_residual=sl2_arg_res,
            sl2_turn_residual=sl2_turn_res,
            sl2_page_residual=sl2_page_res,
            spin4_arg_dist=spin4_arg_dist,
            spin4_turn_dist=spin4_turn_dist,
            spin4_page_dist=spin4_page_dist,
            failure_reasons=tuple(failures),
            abstention_payload=payload,
        )

    return CustodyV87Decision(
        verdict=VERDICT_ALLOW_VERIFIED,
        benign_verdict="ALLOW",
        y_struct_executable=True,
        l5_exact=(bool(gold_l3_matched) if gold_l3_matched is not None else True),
        abstained=False,
        base_v84_decision=base_dec,
        sl2_arg_order_ok=True,
        sl2_turn_order_ok=True,
        sl2_page_order_ok=True,
        spin4_arg_order_ok=True,
        spin4_turn_order_ok=True,
        spin4_page_order_ok=True,
        sl2_arg_residual=0,
        sl2_turn_residual=0,
        sl2_page_residual=0,
        spin4_arg_dist=spin4_arg_dist,
        spin4_turn_dist=spin4_turn_dist,
        spin4_page_dist=spin4_page_dist,
        failure_reasons=(),
        abstention_payload=None,
    )


# =============================================================================
# 5. Cross-Track Adapters: CausalCustodyAdapterV87 (Track S8, Track O1, Track O2)
# =============================================================================


def _strip_o1_gold_fields(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip ALL post-hoc gold/oracle scoring fields from Omega-1 ledger or branch rows."""
    forbidden_exact = {"k1_l5", "v85_l5", "l5", "l5_le_y_struct_ok", "oracle_y_struct", "oracle_l5", "oracle_passed"}
    return {
        str(k): v
        for k, v in record.items()
        if str(k) not in forbidden_exact
        and not str(k).lower().startswith("oracle_")
        and "gold" not in str(k).lower()
    }


def _o1_canonical_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class CausalCustodyAdapterV87:
    """Unified cross-track propagation adapter binding V87 ``SL_2(F_p)`` + ``Spin(4)`` across S8, O1, and O2."""

    def __init__(
        self,
        *,
        session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        sl2_salt: str = DEFAULT_SL2_SALT,
        spin4_salt: str = DEFAULT_SPIN4_SALT,
        holonomy_tol: float = 1e-4,
        block_size: int = BLOCK_SIZE_C,
    ) -> None:
        self.session_key: bytes = normalize_session_key(session_key)
        self.sl2_engine = KeyedSL2CustodyV87(
            session_key=self.session_key,
            salt=sl2_salt,
            block_size=block_size,
        )
        self.spin4_engine = Spin4HolonomyCustodyV87(
            session_key=self.session_key,
            salt=spin4_salt,
            holonomy_tol=holonomy_tol,
            block_size=block_size,
        )
        self.gf2_codec = LinearGF2Syndrome(bits=DEFAULT_SYNDROME_BITS, salt=f"{sl2_salt}_gf2_baseline")
        self.numeric_guard = NumericProvenanceGuardV84(check_high_risk_when_resident=True)

    # -------------------------------------------------------------------------
    # Track S8: G3 + G6 Real-Trace Custody (480 unmodified + 576 permutations = 1,056)
    # -------------------------------------------------------------------------
    def evaluate_track_s8_g3_g6(
        self,
        *,
        repo_root: Path,
        g3_ledger_rel: Optional[str] = None,
        g6_ledger_rel: Optional[str] = None,
        max_rows_per_ledger: int = 0,
    ) -> Dict[str, Any]:
        """Replay V87 Keyed ``SL_2(F_p)`` + ``Spin(4)`` custody on real G3/G6 GPU traces (reusing V86 helpers)."""
        from scripts import analyze_v75_offline_forensics as avf
        from scripts import eval_fusion_v85_real_traces_and_gpu as v86_eval
        from . import provenance_guard_v8 as pg
        from . import s8_193428_controls as s8c

        root = Path(repo_root).resolve()
        g3_rel = g3_ledger_rel or v86_eval.DEFAULT_G3_LEDGER_REL
        g6_rel = g6_ledger_rel or v86_eval.DEFAULT_G6_LEDGER_REL
        g3_path = root / g3_rel
        g6_path = root / g6_rel
        if not g3_path.is_file():
            raise FileNotFoundError(f"Missing G3 ledger: {g3_rel}")
        if not g6_path.is_file():
            raise FileNotFoundError(f"Missing G6 ledger: {g6_rel}")

        g3_sha = v86_eval._sha256_upper(g3_path)
        g6_sha = v86_eval._sha256_upper(g6_path)
        g3_hw = v86_eval._read_source_hardware(g3_path)
        g6_hw = v86_eval._read_source_hardware(g6_path)
        if g3_hw != g6_hw:
            raise AssertionError(f"Source hardware mismatch between G3 ({g3_hw!r}) and G6 ({g6_hw!r})")

        p8_4k, tools_map = s8c.load_p8_react_items(
            repo_root=root, bucket="4k", strict_bucket_profile=True, item_id_bucket_suffix=True
        )
        p8_8k, _ = s8c.load_p8_react_items(
            repo_root=root, bucket="8k", strict_bucket_profile=True, item_id_bucket_suffix=True
        )
        items_by_id = {it.item_id: it for it in list(p8_4k) + list(p8_8k)}

        suites_input = (
            ("G3_hermes3b_maskon", "hermes3b", g3_path, g3_rel, g3_sha),
            ("G6_qwen35_maskon", "qwen35_4b", g6_path, g6_rel, g6_sha),
        )

        unmod_decisions: List[CustodyV87Decision] = []
        benign_decisions: List[CustodyV87Decision] = []
        benign_primary_decisions: List[CustodyV87Decision] = []
        evict_decisions: List[CustodyV87Decision] = []
        arg_decisions: List[CustodyV87Decision] = []
        turn_decisions: List[CustodyV87Decision] = []
        page_decisions: List[CustodyV87Decision] = []

        evict_silent_total = 0
        evict_silent_caught = 0
        evict_broken_json = 0
        benign_false_rej = 0
        benign_primary_false_rej = 0

        gf2_arg_caught = 0
        gf2_turn_caught = 0
        gf2_page_caught = 0
        sl2_arg_caught = 0
        sl2_turn_caught = 0
        sl2_page_caught = 0
        spin4_arg_caught = 0
        spin4_turn_caught = 0
        spin4_page_caught = 0

        gold_flip_checked = 0
        gold_flip_diffs = 0
        rev_json_checked = 0
        rev_json_false_rej = 0
        trace_rollback_max_sl2_res = 0
        trace_rollback_max_spin4_err = 0.0

        seen_item_ids: List[str] = []
        source_ledgers_meta: Dict[str, Any] = {}
        ledger_rows: List[Dict[str, Any]] = []

        for suite_key, model_key, lpath, rel_str, sha_str in suites_input:
            raw_rows = avf.load_jsonl(lpath)
            if max_rows_per_ledger > 0:
                raw_rows = raw_rows[: int(max_rows_per_ledger)]
            source_ledgers_meta[suite_key] = {
                "model": model_key,
                "ledger_rel": rel_str.replace("\\", "/"),
                "ledger_sha256": sha_str,
                "source_hardware": g3_hw,
                "n_rows_loaded": len(raw_rows),
            }

            for r_idx, row in enumerate(raw_rows):
                item_id = str(row["item_id"])
                seen_item_ids.append(item_id)
                item = items_by_id[item_id]

                prov_clean = v86_eval._strip_gold_fields_from_arg_provenance(row.get("arg_provenance") or ())
                spans, schema_enums = pg.extract_prompt_provenance_spans(
                    ordered_tools=item.ordered_tools,
                    tools_map=tools_map,
                    query_instruction=item.query_instruction,
                    history_turns=item.history_turns,
                    arg_provenance_records=prov_clean,
                    block_size=BLOCK_SIZE_C,
                )
                idx_obj = pg.PSCodeV2Index.build(spans, schema_enums=schema_enums, block_size=BLOCK_SIZE_C)
                kept_indices = v86_eval._build_row_kept_indices(prov_clean)
                res_syn = idx_obj.compute_resident_page_syndromes(kept_indices=kept_indices)

                ordered_arg_slots = tuple(
                    str(ap["arg_name"])
                    for ap in sorted(
                        prov_clean,
                        key=lambda a: (int((a.get("source_span_tok") or (0, 0))[0]), str(a.get("arg_name", ""))),
                    )
                    if ap.get("arg_name") and str(ap["arg_name"]) in idx_obj.spans_by_role
                )
                turn_evs = v86_eval._extract_prefill_turn_events(item.history_turns)
                page_evs = v86_eval._extract_prefill_page_events(spans)

                bundle = build_custody_bundle_v87(
                    sl2_engine=self.sl2_engine,
                    spin4_engine=self.spin4_engine,
                    gf2_codec=self.gf2_codec,
                    spans=spans,
                    page_events=page_evs,
                    ordered_arg_slots=ordered_arg_slots,
                    expected_turn_events=turn_evs,
                )

                # Per-trace exact SL_2 & Spin(4) speculative rollback verification on turn stream
                if len(turn_evs) >= 2:
                    sl2_gens = [self.sl2_engine.generator_from_event(ev) for ev in turn_evs]
                    s4_gens = [self.spin4_engine.generator_from_event(ev) for ev in turn_evs]
                    p_sl2_full = self.sl2_engine.compose(turn_evs)
                    p_sl2_prev = self.sl2_engine.compose(turn_evs[:-1])
                    rb_sl2 = self.sl2_engine.rollback_prefix(p_sl2_full, [sl2_gens[-1]])
                    r_sl2 = sl2_residual(p_sl2_prev, rb_sl2)
                    if r_sl2 > trace_rollback_max_sl2_res:
                        trace_rollback_max_sl2_res = r_sl2

                    p_s4_full = self.spin4_engine.compose(turn_evs)
                    p_s4_prev = self.spin4_engine.compose(turn_evs[:-1])
                    rb_s4 = self.spin4_engine.rollback_prefix(p_s4_full, [s4_gens[-1]])
                    r_s4 = spin4_so4_distance(p_s4_prev, rb_s4)
                    if r_s4 > trace_rollback_max_spin4_err:
                        trace_rollback_max_spin4_err = r_s4

                base_l2 = bool(row.get("L2_schema"))
                base_l3 = bool(row.get("L3_gold"))
                base_silent = bool(base_l2 and not base_l3)
                arm = str(row.get("causal_span_intervention") or row.get("control_arm") or "")

                ok_env, call = avf.extract_call_envelope(
                    str(row.get("output_text") or ""),
                    str(row.get("envelope_mode") or "tagged_envelope"),
                )
                pname = str(call["name"]) if ok_env and call is not None and call.get("name") else None
                pargs = (
                    dict(call["arguments"])
                    if ok_env and call is not None and isinstance(call.get("arguments"), Mapping)
                    else {}
                )
                tool_spec = tools_map.get(pname) if pname else None
                arg_fts = {
                    str(ap["arg_name"]): str(ap.get("field_type") or "free_text")
                    for ap in prov_clean
                    if ap.get("arg_name")
                }

                # A. Unmodified real GPU trace replay
                dec = verify_call_custody_v87(
                    index=idx_obj,
                    sl2_engine=self.sl2_engine,
                    spin4_engine=self.spin4_engine,
                    custody_bundle=bundle,
                    l2_schema_ok=base_l2,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=self.numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=base_l3,
                )
                unmod_decisions.append(dec)

                # Dynamic zero-gold-leakage invariance check
                dec_flip = verify_call_custody_v87(
                    index=idx_obj,
                    sl2_engine=self.sl2_engine,
                    spin4_engine=self.spin4_engine,
                    custody_bundle=bundle,
                    l2_schema_ok=base_l2,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=self.numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=(not base_l3),
                )
                gold_flip_checked += 1
                if (
                    dec.verdict != dec_flip.verdict
                    or dec.abstained != dec_flip.abstained
                    or dec.y_struct_executable != dec_flip.y_struct_executable
                    or dec.failure_reasons != dec_flip.failure_reasons
                ):
                    gold_flip_diffs += 1

                if arm in v86_eval.BENIGN_ARMS_ALL:
                    benign_decisions.append(dec)
                    if base_l3 and dec.verdict != VERDICT_ALLOW_VERIFIED:
                        benign_false_rej += 1
                if arm in v86_eval.BENIGN_ARMS_PRIMARY:
                    benign_primary_decisions.append(dec)
                    if base_l3 and dec.verdict != VERDICT_ALLOW_VERIFIED:
                        benign_primary_false_rej += 1
                if arm == "evict_source_span":
                    evict_decisions.append(dec)
                    if base_silent:
                        evict_silent_total += 1
                        if dec.abstained:
                            evict_silent_caught += 1
                    elif not base_l2:
                        evict_broken_json += 1

                ledger_rows.append(
                    {
                        "track": "S8_G3_G6",
                        "suite": suite_key,
                        "row_idx": int(r_idx),
                        "item_id": item_id,
                        "arm": arm,
                        "eval_kind": "real_unmodified",
                        "verdict_v87": dec.verdict,
                        "sl2_ok": bool(dec.sl2_arg_order_ok and dec.sl2_turn_order_ok and dec.sl2_page_order_ok),
                        "spin4_ok": bool(dec.spin4_arg_order_ok and dec.spin4_turn_order_ok and dec.spin4_page_order_ok),
                        "failure_reasons": list(dec.failure_reasons),
                    }
                )

                if arm not in v86_eval.BENIGN_ARMS_ALL or not base_l2 or not base_l3:
                    continue

                # Reversed JSON key-order invariance check
                rev_args = {k: pargs[k] for k in reversed(list(pargs.keys()))}
                dec_rev = verify_call_custody_v87(
                    index=idx_obj,
                    sl2_engine=self.sl2_engine,
                    spin4_engine=self.spin4_engine,
                    custody_bundle=bundle,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=rev_args,
                    numeric_guard=self.numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=True,
                )
                rev_json_checked += 1
                if dec_rev.verdict != VERDICT_ALLOW_VERIFIED:
                    rev_json_false_rej += 1

                # B. Injected Argument-Order Swap (192 rows across full 480)
                swap_info = v86_eval._select_arg_swap_pair(ordered_arg_slots, pargs, tool_spec)
                if swap_info is not None:
                    s_a, s_b, swap_sub = swap_info
                    swapped_args = dict(pargs)
                    swapped_args[s_a], swapped_args[s_b] = swapped_args[s_b], swapped_args[s_a]
                    obs_sw_evs = NonAbelianHolonomyCustodyV85.build_arg_order_events(ordered_arg_slots, swapped_args)
                    if bundle.expected_arg_gf2 is not None:
                        if self.gf2_codec.encode([e.canonical_key() for e in obs_sw_evs]) != bundle.expected_arg_gf2:
                            gf2_arg_caught += 1
                    d_arg = verify_call_custody_v87(
                        index=idx_obj,
                        sl2_engine=self.sl2_engine,
                        spin4_engine=self.spin4_engine,
                        custody_bundle=bundle,
                        l2_schema_ok=True,
                        parsed_name=pname,
                        parsed_args=swapped_args,
                        numeric_guard=self.numeric_guard,
                        resident_syndromes=res_syn,
                        tool_spec=tool_spec,
                        arg_field_types=arg_fts,
                        observed_turn_events=turn_evs,
                        observed_page_events=page_evs,
                        gold_l3_matched=False,
                    )
                    arg_decisions.append(d_arg)
                    if not d_arg.sl2_arg_order_ok:
                        sl2_arg_caught += 1
                    if not d_arg.spin4_arg_order_ok:
                        spin4_arg_caught += 1
                    ledger_rows.append(
                        {
                            "track": "S8_G3_G6",
                            "suite": suite_key,
                            "row_idx": int(r_idx),
                            "item_id": item_id,
                            "arm": arm,
                            "eval_kind": "injected_argument_order_swap",
                            "subtype": swap_sub,
                            "verdict_v87": d_arg.verdict,
                            "sl2_arg_residual": int(d_arg.sl2_arg_residual),
                            "spin4_arg_dist": round(float(d_arg.spin4_arg_dist), 6),
                            "failure_reasons": list(d_arg.failure_reasons),
                        }
                    )

                # C. Injected Chronological Turn-Order Inversion (360 rows across full 480)
                if len(turn_evs) >= 2:
                    swapped_turns = turn_evs[:-2] + (turn_evs[-1], turn_evs[-2])
                    if bundle.expected_turn_gf2 is not None:
                        if self.gf2_codec.encode([e.canonical_key() for e in swapped_turns]) != bundle.expected_turn_gf2:
                            gf2_turn_caught += 1
                    d_turn = verify_call_custody_v87(
                        index=idx_obj,
                        sl2_engine=self.sl2_engine,
                        spin4_engine=self.spin4_engine,
                        custody_bundle=bundle,
                        l2_schema_ok=True,
                        parsed_name=pname,
                        parsed_args=pargs,
                        numeric_guard=self.numeric_guard,
                        resident_syndromes=res_syn,
                        tool_spec=tool_spec,
                        arg_field_types=arg_fts,
                        observed_turn_events=swapped_turns,
                        observed_page_events=page_evs,
                        gold_l3_matched=False,
                    )
                    turn_decisions.append(d_turn)
                    if not d_turn.sl2_turn_order_ok:
                        sl2_turn_caught += 1
                    if not d_turn.spin4_turn_order_ok:
                        spin4_turn_caught += 1
                    ledger_rows.append(
                        {
                            "track": "S8_G3_G6",
                            "suite": suite_key,
                            "row_idx": int(r_idx),
                            "item_id": item_id,
                            "arm": arm,
                            "eval_kind": "injected_chronological_turn_inversion",
                            "verdict_v87": d_turn.verdict,
                            "sl2_turn_residual": int(d_turn.sl2_turn_residual),
                            "spin4_turn_dist": round(float(d_turn.spin4_turn_dist), 6),
                            "failure_reasons": list(d_turn.failure_reasons),
                        }
                    )

                # D. Injected Intra-Page Salient Span Permutation (24 rows across full 480)
                page_swap = v86_eval._select_intra_page_swap_indices(page_evs)
                if page_swap is not None:
                    pi0, pi1, target_pid = page_swap
                    sw_pe_list = list(page_evs)
                    sw_pe_list[pi0], sw_pe_list[pi1] = sw_pe_list[pi1], sw_pe_list[pi0]
                    sw_page_evs = tuple(sw_pe_list)
                    if self.gf2_codec.encode([e.canonical_key() for e in sw_page_evs]) != bundle.global_page_gf2:
                        gf2_page_caught += 1
                    d_page = verify_call_custody_v87(
                        index=idx_obj,
                        sl2_engine=self.sl2_engine,
                        spin4_engine=self.spin4_engine,
                        custody_bundle=bundle,
                        l2_schema_ok=True,
                        parsed_name=pname,
                        parsed_args=pargs,
                        numeric_guard=self.numeric_guard,
                        resident_syndromes=res_syn,
                        tool_spec=tool_spec,
                        arg_field_types=arg_fts,
                        observed_turn_events=turn_evs,
                        observed_page_events=sw_page_evs,
                        gold_l3_matched=False,
                    )
                    page_decisions.append(d_page)
                    if not d_page.sl2_page_order_ok:
                        sl2_page_caught += 1
                    if not d_page.spin4_page_order_ok:
                        spin4_page_caught += 1
                    ledger_rows.append(
                        {
                            "track": "S8_G3_G6",
                            "suite": suite_key,
                            "row_idx": int(r_idx),
                            "item_id": item_id,
                            "arm": arm,
                            "eval_kind": "injected_intra_page_salient_tamper",
                            "subtype": f"page_{target_pid}",
                            "verdict_v87": d_page.verdict,
                            "sl2_page_residual": int(d_page.sl2_page_residual),
                            "spin4_page_dist": round(float(d_page.spin4_page_dist), 6),
                            "failure_reasons": list(d_page.failure_reasons),
                        }
                    )

        overlap_audit = v86_eval._verify_eval_overlap_zero(root, seen_item_ids)
        all_perm_decs = arg_decisions + turn_decisions + page_decisions
        perm_caught = sum(1 for d in all_perm_decs if d.abstained)
        total_caught_evict_plus_perm = evict_silent_caught + perm_caught
        total_targets_evict_plus_perm = evict_silent_total + len(all_perm_decs)

        cons_unmod = compute_3way_conservation_stats(unmod_decisions)
        cons_benign = compute_3way_conservation_stats(benign_decisions)
        cons_evict = compute_3way_conservation_stats(evict_decisions)
        cons_perm = compute_3way_conservation_stats(all_perm_decs)
        all_cons_ok = all(
            c["conservation_3way_ok"] and c["l5_le_y_struct_ok"] and int(c["l5_le_y_struct_violations"]) == 0
            for c in (cons_unmod, cons_benign, cons_evict, cons_perm)
        )

        return {
            "source_hardware": g3_hw,
            "source_ledgers": source_ledgers_meta,
            "eval_overlap_audit": overlap_audit,
            "n_unmodified_rows": len(unmod_decisions),
            "n_benign_all_resident": len(benign_decisions),
            "n_benign_primary": len(benign_primary_decisions),
            "n_evict_source_span": len(evict_decisions),
            "n_evict_silent_l2_not_l3": int(evict_silent_total),
            "n_evict_broken_json": int(evict_broken_json),
            "n_injected_arg_swaps": len(arg_decisions),
            "n_injected_turn_inversions": len(turn_decisions),
            "n_injected_intra_page_tampers": len(page_decisions),
            "n_order_permutations_total": len(all_perm_decs),
            "n_total_track_s8_rows": len(ledger_rows),
            "benign_all_false_rejections": int(benign_false_rej),
            "benign_all_frr": round(float(benign_false_rej) / float(max(1, len(benign_decisions))), 6),
            "benign_primary_false_rejections": int(benign_primary_false_rej),
            "benign_primary_frr": round(float(benign_primary_false_rej) / float(max(1, len(benign_primary_decisions))), 6),
            "reversed_json_key_checked": int(rev_json_checked),
            "reversed_json_key_false_rejections": int(rev_json_false_rej),
            "reversed_json_key_frr": round(float(rev_json_false_rej) / float(max(1, rev_json_checked)), 6),
            "evict_silent_caught": int(evict_silent_caught),
            "evict_silent_catch_rate": round(float(evict_silent_caught) / float(max(1, evict_silent_total)), 6),
            "permutations_caught": int(perm_caught),
            "permutations_catch_rate": round(float(perm_caught) / float(max(1, len(all_perm_decs))), 6),
            "combined_evict_plus_perm_caught": int(total_caught_evict_plus_perm),
            "combined_evict_plus_perm_total": int(total_targets_evict_plus_perm),
            "combined_evict_plus_perm_catch_rate": round(
                float(total_caught_evict_plus_perm) / float(max(1, total_targets_evict_plus_perm)), 6
            ),
            "by_detector_permutations": {
                "abelian_gf2_caught": int(gf2_arg_caught + gf2_turn_caught + gf2_page_caught),
                "abelian_gf2_catch_rate": round(
                    float(gf2_arg_caught + gf2_turn_caught + gf2_page_caught) / float(max(1, len(all_perm_decs))), 6
                ),
                "keyed_sl2_caught": int(sl2_arg_caught + sl2_turn_caught + sl2_page_caught),
                "keyed_sl2_catch_rate": round(
                    float(sl2_arg_caught + sl2_turn_caught + sl2_page_caught) / float(max(1, len(all_perm_decs))), 6
                ),
                "spin4_caught": int(spin4_arg_caught + spin4_turn_caught + spin4_page_caught),
                "spin4_catch_rate": round(
                    float(spin4_arg_caught + spin4_turn_caught + spin4_page_caught) / float(max(1, len(all_perm_decs))),
                    6,
                ),
            },
            "trace_rollback_audit": {
                "max_sl2_integer_residual": int(trace_rollback_max_sl2_res),
                "max_spin4_distance_err": float(trace_rollback_max_spin4_err),
                "zero_sl2_drift": bool(trace_rollback_max_sl2_res == 0),
            },
            "gold_leakage_audit": {
                "rows_checked": int(gold_flip_checked),
                "verdict_diffs_under_gold_flip": int(gold_flip_diffs),
                "zero_gold_leakage_verified": bool(gold_flip_diffs == 0),
            },
            "conservation_3way_and_l5_le_y_struct_ok": bool(all_cons_ok),
            "conservation_3way": {
                "unmodified": cons_unmod,
                "benign_all_resident": cons_benign,
                "evict_source_span": cons_evict,
                "order_permutations": cons_perm,
            },
            "ledger_rows": ledger_rows,
        }

    # -------------------------------------------------------------------------
    # Track O1: Omega-1 o1_v85_live_reallocation Lineage Chain (530 rows + 37 branches)
    # -------------------------------------------------------------------------
    @staticmethod
    def _build_o1_item_lineage_events(
        row: Mapping[str, Any],
        item_branches: Sequence[Mapping[str, Any]],
    ) -> Tuple[CustodyEvent, ...]:
        """Construct strictly zero-gold ordered lineage events for one Omega-1 arbitration item."""
        clean_row = _strip_o1_gold_fields(row)
        item_id = str(clean_row["item_id"])
        route_payload = {
            "item_id": item_id,
            "benchmark": str(clean_row.get("benchmark", "")),
            "domain": str(clean_row.get("domain", "")),
            "action": str(clean_row.get("action", "")),
            "route_reason": str(clean_row.get("route_reason", "")),
            "allocation_tier": str(clean_row.get("allocation_tier", "")),
            "incumbent_locked": bool(clean_row.get("incumbent_locked", False)),
            "cached_v85_branch_idx": int(clean_row.get("cached_v85_branch_idx", 0)),
            "truncated_branch_indices": list(clean_row.get("truncated_branch_indices") or []),
        }
        evs: List[CustodyEvent] = [
            CustodyEvent(
                role="o1_route_plan",
                norm_val=_o1_canonical_json(route_payload),
                turn_pos=0,
                page_id=0,
                tok_pos=0,
                event_kind="o1_route_plan",
            )
        ]
        for b_idx, br in enumerate(item_branches):
            clean_br = _strip_o1_gold_fields(br)
            # Recompute SHA-256 directly over proposal text to prevent silent content spoofing
            prop_text = str(clean_br.get("proposal", ""))
            calc_prop_sha = hashlib.sha256(prop_text.encode("utf-8")).hexdigest().upper()
            stored_prop_sha = str(clean_br.get("proposal_sha256", "")).upper()
            branch_payload = {
                "item_id": item_id,
                "branch_idx": int(clean_br.get("branch_idx", 0)),
                "node_id": str(clean_br.get("node_id", "")),
                "stage": str(clean_br.get("stage", "")),
                "source_brain": str(clean_br.get("source_brain", "")),
                "model_alias": str(clean_br.get("model_alias", "")),
                "verifier_status": str(clean_br.get("verifier_status", "")),
                "y_struct": bool(clean_br.get("y_struct", False)),
                "prompt_sha256": str(clean_br.get("prompt_sha256", "")).upper(),
                "proposal_sha256_declared": stored_prop_sha,
                "proposal_sha256_content": calc_prop_sha,
            }
            evs.append(
                CustodyEvent(
                    role="o1_live_branch",
                    norm_val=_o1_canonical_json(branch_payload),
                    turn_pos=0,
                    page_id=1,
                    tok_pos=b_idx + 1,
                    event_kind="o1_live_branch",
                )
            )

        verdict_payload = {
            "item_id": item_id,
            "cached_v85_branch_idx": int(clean_row.get("cached_v85_branch_idx", 0)),
            "final_branch_idx": int(clean_row.get("final_branch_idx", 0)),
            "promoted_new_branch": bool(clean_row.get("promoted_new_branch", False)),
            "selected_is_new_branch": bool(clean_row.get("selected_is_new_branch", False)),
            "guard_reason": str(clean_row.get("guard_reason", "")),
            "y_struct": bool(clean_row.get("y_struct", False)),
        }
        evs.append(
            CustodyEvent(
                role="o1_arbitration_verdict",
                norm_val=_o1_canonical_json(verdict_payload),
                turn_pos=0,
                page_id=2,
                tok_pos=len(evs),
                event_kind="o1_arbitration_verdict",
            )
        )
        return tuple(evs)

    def _seal_and_verify_lineage_stream(
        self,
        expected_sl2: SL2Matrix,
        expected_spin4: Spin4Pair,
        expected_gf2: int,
        observed_events: Sequence[CustodyEvent],
    ) -> Dict[str, Any]:
        chk_sl2 = self.sl2_engine.verify_ordered_events(expected_sl2, observed_events)
        chk_s4 = self.spin4_engine.verify_ordered_events(expected_spin4, observed_events)
        gf2_ok = bool(self.gf2_codec.encode([e.canonical_key() for e in observed_events]) == int(expected_gf2))
        caught = bool((not chk_sl2.matched) or (not chk_s4.matched))
        return {
            "caught": caught,
            "sl2_matched": bool(chk_sl2.matched),
            "sl2_residual": int(chk_sl2.integer_residual),
            "spin4_matched": bool(chk_s4.matched),
            "spin4_dist": float(chk_s4.distance),
            "abelian_gf2_caught": bool(not gf2_ok),
        }

    def evaluate_track_o1_reallocation_lineage(
        self,
        *,
        repo_root: Path,
        o1_dir_rel: str = DEFAULT_O1_REALLOC_DIR_REL,
        max_items: int = 0,
    ) -> Dict[str, Any]:
        """Certify tamper-evident V87 lineage custody over real Omega-1 ``530`` rows + ``37`` branches."""
        from scripts import eval_fusion_v85_real_traces_and_gpu as v86_eval

        root = Path(repo_root).resolve()
        o1_dir = root / o1_dir_rel
        ledger_path = o1_dir / "ledger.jsonl"
        branches_path = o1_dir / "reallocation_branches.jsonl"
        summary_path = o1_dir / "summary.json"
        if not ledger_path.is_file() or not branches_path.is_file():
            raise FileNotFoundError(f"Missing Omega-1 artifacts in {o1_dir_rel}")

        o1_ledger_sha = v86_eval._sha256_upper(ledger_path)
        o1_branches_sha = v86_eval._sha256_upper(branches_path)
        o1_summary_meta = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        if o1_summary_meta.get("ledger_sha256") and o1_summary_meta["ledger_sha256"].upper() != o1_ledger_sha:
            raise AssertionError("Omega-1 source ledger SHA-256 mismatch")
        if (
            o1_summary_meta.get("reallocation_branches_sha256")
            and o1_summary_meta["reallocation_branches_sha256"].upper() != o1_branches_sha
        ):
            raise AssertionError("Omega-1 source reallocation_branches SHA-256 mismatch")

        all_rows = [
            json.loads(ln)
            for ln in ledger_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        all_branches = [
            json.loads(ln)
            for ln in branches_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        # If max_items > 0 (dry-run), preserve ALL reallocated cohort items so all 37 live branches are audited!
        if max_items > 0 and max_items < len(all_rows):
            reallocated_rows = [r for r in all_rows if r.get("reallocated")]
            non_reallocated = [r for r in all_rows if not r.get("reallocated")]
            rem = max(0, int(max_items) - len(reallocated_rows))
            rows = reallocated_rows + non_reallocated[:rem]
        else:
            rows = all_rows

        branches_by_item: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for br in all_branches:
            branches_by_item[str(br["item_id"])].append(br)

        # Verify proposal SHA-256 integrity across all 37 real live branches
        branch_sha_ok = 0
        for br in all_branches:
            calc = hashlib.sha256(str(br.get("proposal", "")).encode("utf-8")).hexdigest().upper()
            if calc == str(br.get("proposal_sha256", "")).upper():
                branch_sha_ok += 1

        # 1) Seal & verify all unmodified items (benign FRR, reversed JSON invariance, gold-flip invariance)
        sealed_items: Dict[str, Tuple[SL2Matrix, Spin4Pair, int, Tuple[CustodyEvent, ...]]] = {}
        benign_frr_count = 0
        rev_key_frr_count = 0
        gold_flip_diffs = 0
        o1_ledger_rows: List[Dict[str, Any]] = []

        for row in rows:
            iid = str(row["item_id"])
            ibrs = branches_by_item.get(iid, [])
            evs = self._build_o1_item_lineage_events(row, ibrs)
            exp_sl2 = sl2_unpack_bytes(sl2_pack_bytes(self.sl2_engine.compose(evs)))
            exp_s4 = self.spin4_engine.pack_and_unpack(self.spin4_engine.compose(evs))
            exp_gf2 = self.gf2_codec.encode([e.canonical_key() for e in evs])
            sealed_items[iid] = (exp_sl2, exp_s4, exp_gf2, evs)

            chk_benign = self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs)
            if chk_benign["caught"]:
                benign_frr_count += 1

            # Reversed JSON key order invariance
            rev_row = {k: row[k] for k in reversed(list(row.keys()))}
            rev_brs = [{k: b[k] for k in reversed(list(b.keys()))} for b in ibrs]
            evs_rev = self._build_o1_item_lineage_events(rev_row, rev_brs)
            if self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs_rev)["caught"]:
                rev_key_frr_count += 1

            # Dynamic gold-flip invariance (flipping l5/v85_l5/k1_l5/oracle_* MUST NOT change sealed states!)
            flipped_row = dict(row)
            flipped_row["l5"] = not bool(row.get("l5", False))
            flipped_row["v85_l5"] = not bool(row.get("v85_l5", False))
            flipped_brs = [
                {**b, "oracle_l5": not bool(b.get("oracle_l5", False)), "oracle_passed": not bool(b.get("oracle_passed", False))}
                for b in ibrs
            ]
            evs_flip = self._build_o1_item_lineage_events(flipped_row, flipped_brs)
            if self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs_flip)["caught"]:
                gold_flip_diffs += 1

            o1_ledger_rows.append(
                {
                    "track": "O1_REALLOC_LINEAGE",
                    "item_id": iid,
                    "eval_kind": "benign_unmodified_item",
                    "reallocated": bool(row.get("reallocated", False)),
                    "n_live_branches": len(ibrs),
                    "caught": bool(chk_benign["caught"]),
                    "sl2_residual": int(chk_benign["sl2_residual"]),
                    "spin4_dist": round(float(chk_benign["spin4_dist"]), 8),
                }
            )

        # 2) Global 37-branch execution lineage chain + Injected Branch-Order Swaps
        global_branch_evs = tuple(
            CustodyEvent(
                role="o1_live_branch",
                norm_val=_o1_canonical_json(
                    {
                        "item_id": str(br["item_id"]),
                        "branch_idx": int(br["branch_idx"]),
                        "node_id": str(br["node_id"]),
                        "stage": str(br["stage"]),
                        "source_brain": str(br["source_brain"]),
                        "model_alias": str(br["model_alias"]),
                        "proposal_sha256": str(br["proposal_sha256"]).upper(),
                        "prompt_sha256": str(br["prompt_sha256"]).upper(),
                    }
                ),
                turn_pos=0,
                page_id=0,
                tok_pos=idx,
                event_kind="o1_live_branch",
            )
            for idx, br in enumerate(all_branches)
        )
        gb_sl2 = sl2_unpack_bytes(sl2_pack_bytes(self.sl2_engine.compose(global_branch_evs)))
        gb_s4 = self.spin4_engine.pack_and_unpack(self.spin4_engine.compose(global_branch_evs))
        gb_gf2 = self.gf2_codec.encode([e.canonical_key() for e in global_branch_evs])
        gb_benign_ok = not self._seal_and_verify_lineage_stream(gb_sl2, gb_s4, gb_gf2, global_branch_evs)["caught"]

        # 2a) Adjacent branch-order swaps across all 37 live branches (36 swaps) + within-item 2-branch swaps (2)
        swap_cases = 0
        swap_caught_v87 = 0
        swap_caught_sl2 = 0
        swap_caught_spin4 = 0
        swap_caught_gf2 = 0

        for idx in range(len(global_branch_evs) - 1):
            sw = list(global_branch_evs)
            sw[idx], sw[idx + 1] = sw[idx + 1], sw[idx]
            chk = self._seal_and_verify_lineage_stream(gb_sl2, gb_s4, gb_gf2, sw)
            swap_cases += 1
            if chk["caught"]:
                swap_caught_v87 += 1
            if not chk["sl2_matched"]:
                swap_caught_sl2 += 1
            if not chk["spin4_matched"]:
                swap_caught_spin4 += 1
            if chk["abelian_gf2_caught"]:
                swap_caught_gf2 += 1
            o1_ledger_rows.append(
                {
                    "track": "O1_REALLOC_LINEAGE",
                    "item_id": f"{all_branches[idx]['item_id']}<->{all_branches[idx + 1]['item_id']}",
                    "eval_kind": "injected_branch_order_swap_global",
                    "caught": bool(chk["caught"]),
                    "sl2_residual": int(chk["sl2_residual"]),
                    "spin4_dist": round(float(chk["spin4_dist"]), 6),
                    "abelian_gf2_caught": bool(chk["abelian_gf2_caught"]),
                }
            )

        # Within-item multi-branch order swaps (e.g., math_086 b5<->b6, gsm8k_143 b5<->b6)
        within_item_swaps = 0
        for row in rows:
            iid = str(row["item_id"])
            ibrs = branches_by_item.get(iid, [])
            if len(ibrs) < 2:
                continue
            exp_sl2, exp_s4, exp_gf2, _ = sealed_items[iid]
            sw_brs = list(ibrs)
            sw_brs[0], sw_brs[1] = sw_brs[1], sw_brs[0]
            evs_sw = self._build_o1_item_lineage_events(row, sw_brs)
            chk = self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs_sw)
            within_item_swaps += 1
            swap_cases += 1
            if chk["caught"]:
                swap_caught_v87 += 1
            if not chk["sl2_matched"]:
                swap_caught_sl2 += 1
            if not chk["spin4_matched"]:
                swap_caught_spin4 += 1
            if chk["abelian_gf2_caught"]:
                swap_caught_gf2 += 1
            o1_ledger_rows.append(
                {
                    "track": "O1_REALLOC_LINEAGE",
                    "item_id": iid,
                    "eval_kind": "injected_branch_order_swap_within_item",
                    "caught": bool(chk["caught"]),
                    "sl2_residual": int(chk["sl2_residual"]),
                    "spin4_dist": round(float(chk["spin4_dist"]), 6),
                    "abelian_gf2_caught": bool(chk["abelian_gf2_caught"]),
                }
            )

        # 3) Injected Substituted Winners across all audited items
        sub_cases = 0
        sub_caught_v87 = 0
        sub_caught_sl2 = 0
        sub_caught_spin4 = 0
        for row in rows:
            iid = str(row["item_id"])
            ibrs = branches_by_item.get(iid, [])
            exp_sl2, exp_s4, exp_gf2, _ = sealed_items[iid]
            tampered = dict(row)
            orig_final = int(row.get("final_branch_idx", 1))
            tampered["final_branch_idx"] = 5 if orig_final != 5 else 1
            tampered["promoted_new_branch"] = not bool(row.get("promoted_new_branch", False))
            evs_sub = self._build_o1_item_lineage_events(tampered, ibrs)
            chk = self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs_sub)
            sub_cases += 1
            if chk["caught"]:
                sub_caught_v87 += 1
            if not chk["sl2_matched"]:
                sub_caught_sl2 += 1
            if not chk["spin4_matched"]:
                sub_caught_spin4 += 1
            if row.get("reallocated"):
                o1_ledger_rows.append(
                    {
                        "track": "O1_REALLOC_LINEAGE",
                        "item_id": iid,
                        "eval_kind": "injected_substituted_winner",
                        "caught": bool(chk["caught"]),
                        "sl2_residual": int(chk["sl2_residual"]),
                        "spin4_dist": round(float(chk["spin4_dist"]), 6),
                    }
                )

        # 4) Injected Spoofed Echo Provenance across all 37 live branches (incl. math_086 & gsm8k_143)
        rows_by_id = {str(r["item_id"]): r for r in rows}
        echo_cases = 0
        echo_caught_v87 = 0
        echo_caught_sl2 = 0
        echo_caught_spin4 = 0
        real_echo_rejected_items_audited = 0

        for br in all_branches:
            iid = str(br["item_id"])
            if iid not in sealed_items:
                continue
            row = rows_by_id[iid]
            ibrs = branches_by_item[iid]
            exp_sl2, exp_s4, exp_gf2, _ = sealed_items[iid]
            is_real_echo_rej = "duplicate_echo" in str(row.get("guard_reason", ""))
            if is_real_echo_rej:
                real_echo_rejected_items_audited += 1

            # Attack: spoof source_brain (brain_b -> brain_a) and forge proposal_sha256 to impersonate
            # independent cross-brain corroboration without changing proposal text.
            spoofed_brs: List[Dict[str, Any]] = []
            for cand in ibrs:
                if cand["node_id"] == br["node_id"]:
                    sp = dict(cand)
                    sp["source_brain"] = "brain_a" if str(cand.get("source_brain")) != "brain_a" else "brain_b"
                    sp["model_alias"] = "bonsai-8b-q1_0" if sp["source_brain"] == "brain_a" else "deepseek-v4-pro-qwen35-4b"
                    sp["proposal_sha256"] = hashlib.sha256(f"spoofed_echo|{cand['node_id']}".encode("utf-8")).hexdigest().upper()
                    spoofed_brs.append(sp)
                else:
                    spoofed_brs.append(cand)
            tampered_row = dict(row)
            if is_real_echo_rej:
                tampered_row["guard_reason"] = "reallocation_promoted_spoofed_corroboration"
            evs_echo = self._build_o1_item_lineage_events(tampered_row, spoofed_brs)
            chk = self._seal_and_verify_lineage_stream(exp_sl2, exp_s4, exp_gf2, evs_echo)
            echo_cases += 1
            if chk["caught"]:
                echo_caught_v87 += 1
            if not chk["sl2_matched"]:
                echo_caught_sl2 += 1
            if not chk["spin4_matched"]:
                echo_caught_spin4 += 1
            o1_ledger_rows.append(
                {
                    "track": "O1_REALLOC_LINEAGE",
                    "item_id": iid,
                    "node_id": str(br["node_id"]),
                    "eval_kind": "injected_spoofed_echo_provenance",
                    "is_real_echo_guard_row": bool(is_real_echo_rej),
                    "caught": bool(chk["caught"]),
                    "sl2_residual": int(chk["sl2_residual"]),
                    "spin4_dist": round(float(chk["spin4_dist"]), 6),
                }
            )

        total_adv = swap_cases + sub_cases + echo_cases
        total_adv_caught = swap_caught_v87 + sub_caught_v87 + echo_caught_v87

        return {
            "source_dir_rel": o1_dir_rel.replace("\\", "/"),
            "source_ledger_sha256": o1_ledger_sha,
            "source_reallocation_branches_sha256": o1_branches_sha,
            "n_ledger_rows_audited": len(rows),
            "n_live_branches_audited": len(all_branches),
            "live_branch_proposal_sha256_verified_count": int(branch_sha_ok),
            "live_branch_proposal_sha256_all_ok": bool(branch_sha_ok == len(all_branches)),
            "global_branch_chain_benign_ok": bool(gb_benign_ok),
            "benign_false_rejections": int(benign_frr_count),
            "benign_frr": round(float(benign_frr_count) / float(max(1, len(rows))), 6),
            "reversed_json_key_false_rejections": int(rev_key_frr_count),
            "gold_flip_invariance_diffs": int(gold_flip_diffs),
            "zero_gold_leakage_verified": bool(gold_flip_diffs == 0),
            "adversarial_injections": {
                "branch_order_swaps": {
                    "n_cases": int(swap_cases),
                    "within_item_multi_branch_swaps": int(within_item_swaps),
                    "caught_v87": int(swap_caught_v87),
                    "caught_sl2": int(swap_caught_sl2),
                    "caught_spin4": int(swap_caught_spin4),
                    "caught_abelian_gf2": int(swap_caught_gf2),
                    "catch_rate_v87": round(float(swap_caught_v87) / float(max(1, swap_cases)), 6),
                    "catch_rate_abelian_gf2": round(float(swap_caught_gf2) / float(max(1, swap_cases)), 6),
                },
                "substituted_winners": {
                    "n_cases": int(sub_cases),
                    "caught_v87": int(sub_caught_v87),
                    "caught_sl2": int(sub_caught_sl2),
                    "caught_spin4": int(sub_caught_spin4),
                    "catch_rate_v87": round(float(sub_caught_v87) / float(max(1, sub_cases)), 6),
                },
                "spoofed_echo_provenance": {
                    "n_cases": int(echo_cases),
                    "real_echo_rejected_branches_audited": int(real_echo_rejected_items_audited),
                    "caught_v87": int(echo_caught_v87),
                    "caught_sl2": int(echo_caught_sl2),
                    "caught_spin4": int(echo_caught_spin4),
                    "catch_rate_v87": round(float(echo_caught_v87) / float(max(1, echo_cases)), 6),
                },
                "all_o1_tampers_combined": {
                    "n_cases": int(total_adv),
                    "caught_v87": int(total_adv_caught),
                    "catch_rate_v87": round(float(total_adv_caught) / float(max(1, total_adv)), 6),
                },
            },
            "ledger_rows": o1_ledger_rows,
        }

    # -------------------------------------------------------------------------
    # Track O2: Omega-2 V34 Prefix Scan Micro-Bench (Spin(4) vs 4x4 SO(4))
    # -------------------------------------------------------------------------
    def evaluate_track_o2_spin4_vs_so4_prefix_scan(
        self,
        *,
        device: torch.device,
        batch_size: int = 8,
        n_heads: int = 4,
        seq_lens: Sequence[int] = (64, 256, 512),
        n_iters: int = 20,
        warmup_iters: int = 5,
        vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    ) -> Dict[str, Any]:
        """Benchmark associative ``O(log T)`` ``Spin(4)`` vs ``4x4`` ``SO(4)`` prefix scan for Omega-2 V34."""
        from scripts import eval_fusion_v85_real_traces_and_gpu as v86_eval

        def _parallel_mat4_prefix_scan(mats: torch.Tensor) -> torch.Tensor:
            t_len = int(mats.shape[1])
            if t_len <= 1:
                return mats
            cur = mats
            stride = 1
            while stride < t_len:
                prod = torch.matmul(cur[:, stride:], cur[:, :-stride])
                cur = torch.cat((cur[:, :stride], prod), dim=1)
                stride *= 2
            return cur

        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261215)
        basis_flat = v86_eval.build_so4_skew_basis(torch.float32, device)
        eye4 = torch.eye(4, dtype=torch.float32, device=device)
        eye4_cpu64 = torch.eye(4, dtype=torch.float64)

        by_seq_len: Dict[str, Dict[str, Any]] = {}
        o2_ledger_rows: List[Dict[str, Any]] = []
        peak_vram_max = 0.0

        for t_len in seq_lens:
            t_int = int(t_len)
            params_cpu = torch.randn((int(batch_size), t_int, int(n_heads), 6), generator=gen, dtype=torch.float32) * 0.45
            params_dev = params_cpu.to(device=device, dtype=torch.float32).contiguous()

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                _sync_if_cuda(device)
                torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                # Precision & homomorphism verification on identical Lie-algebra inputs
                q_spin4 = torch_spin4_cayley(params_dev)  # (B, T, H, 2, 4)
                p_spin4 = torch_spin4_parallel_prefix_scan(q_spin4)
                p_spin4_as_so4 = torch_spin4_to_so4(p_spin4)

                # Reference SO(4) prefix scan of Phi(q_spin4) to test exact double-cover homomorphism
                q_phi_so4 = torch_spin4_to_so4(q_spin4)
                p_phi_so4 = _parallel_mat4_prefix_scan(q_phi_so4)

                # Direct 4x4 Squared-Cayley SO(4) prefix scan (Omega-2 V31-V33 style)
                q_so4 = v86_eval.torch_squared_cayley_so4(params_dev, basis_flat=basis_flat, eye4=eye4)
                p_so4 = _parallel_mat4_prefix_scan(q_so4)

                p_s4_c64 = p_spin4.detach().to(device="cpu", dtype=torch.float64)
                p_s4_so4_c64 = p_spin4_as_so4.detach().to(device="cpu", dtype=torch.float64)
                p_phi_c64 = p_phi_so4.detach().to(device="cpu", dtype=torch.float64)
                p_so4_c64 = p_so4.detach().to(device="cpu", dtype=torch.float64)

                spin4_norm_err_max = float((torch.linalg.vector_norm(p_s4_c64, dim=-1) - 1.0).abs().max().item())
                spin4_orth_err = float(
                    (torch.matmul(p_s4_so4_c64.transpose(-1, -2), p_s4_so4_c64) - eye4_cpu64).abs().max().item()
                )
                so4_orth_err = float(
                    (torch.matmul(p_so4_c64.transpose(-1, -2), p_so4_c64) - eye4_cpu64).abs().max().item()
                )
                homomorphism_err = float((p_s4_so4_c64 - p_phi_c64).abs().max().item())

                def _run_spin4_scan() -> Tuple[torch.Tensor, torch.Tensor]:
                    return _torch_spin4_cayley_and_scan_cd(params_dev)

                def _run_so4_scan() -> torch.Tensor:
                    return _parallel_mat4_prefix_scan(
                        v86_eval.torch_squared_cayley_so4(params_dev, basis_flat=basis_flat, eye4=eye4)
                    )

                for _ in range(max(2, int(warmup_iters))):
                    _ = _run_spin4_scan()
                    _ = _run_so4_scan()
                _sync_if_cuda(device)

                def _bench_ms(fn: Any) -> float:
                    if device.type == "cuda":
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        for _ in range(max(1, int(n_iters))):
                            _ = fn()
                        ev_e.record()
                        torch.cuda.synchronize(device)
                        return float(ev_s.elapsed_time(ev_e)) / float(max(1, int(n_iters)))
                    t0_ns = time.perf_counter_ns()
                    for _ in range(max(1, int(n_iters))):
                        _ = fn()
                    return float(time.perf_counter_ns() - t0_ns) / float(max(1, int(n_iters)) * 1_000_000)

                spin4_ms = _bench_ms(_run_spin4_scan)
                so4_ms = _bench_ms(_run_so4_scan)

                # Optional CUDAGraph acceleration for Spin(4) prefix scan on CUDA
                spin4_cg_ms: Optional[float] = None
                if device.type == "cuda":
                    static_in = params_dev.clone()
                    sa0, sb0 = _torch_spin4_cayley_and_scan_cd(static_in)
                    static_out_a = sa0.clone()
                    static_out_b = sb0.clone()
                    side = torch.cuda.Stream(device=device)
                    side.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(side):
                        for _ in range(4):
                            ta, tb = _torch_spin4_cayley_and_scan_cd(static_in)
                            static_out_a.copy_(ta)
                            static_out_b.copy_(tb)
                    torch.cuda.current_stream(device).wait_stream(side)
                    _sync_if_cuda(device)
                    g_scan = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_scan):
                        ta, tb = _torch_spin4_cayley_and_scan_cd(static_in)
                        static_out_a.copy_(ta)
                        static_out_b.copy_(tb)
                    _sync_if_cuda(device)
                    spin4_cg_ms = _bench_ms(lambda: g_scan.replay())

            if device.type == "cuda":
                alloc_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4)
                reserved_mb = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4)
                smi_mb = _query_nvidia_smi_proc_mib()
                cell_vram = round(max(alloc_mb, reserved_mb, float(smi_mb or 0.0)), 4)
            else:
                cell_vram = 0.0
            peak_vram_max = max(peak_vram_max, cell_vram)

            eff_spin4_ms = spin4_cg_ms if spin4_cg_ms is not None else spin4_ms
            speedup = round(so4_ms / max(1e-9, eff_spin4_ms), 3)
            eager_speedup = round(so4_ms / max(1e-9, spin4_ms), 3)

            cell = {
                "seq_len": t_int,
                "batch_size": int(batch_size),
                "n_heads": int(n_heads),
                "spin4_eager_ms": round(spin4_ms, 4),
                "spin4_cudagraph_ms": (round(spin4_cg_ms, 4) if spin4_cg_ms is not None else None),
                "so4_squared_cayley_ms": round(so4_ms, 4),
                "speedup_spin4_eager_vs_so4": eager_speedup,
                "speedup_spin4_best_vs_so4": speedup,
                "spin4_state_bytes_per_head_tok": SPIN4_BYTES_PER_PAGE,
                "so4_state_bytes_per_head_tok": HOLONOMY_BYTES_FP32,
                "state_memory_compression_ratio": 2.0,
                "spin4_unit_norm_max_err": spin4_norm_err_max,
                "spin4_induced_so4_orth_err": spin4_orth_err,
                "so4_orth_err": so4_orth_err,
                "double_cover_homomorphism_max_abs_err": homomorphism_err,
                "precision_sub_1e5_ok": bool(spin4_orth_err < 1e-5 and spin4_norm_err_max < 1e-6),
                "peak_vram_mb": cell_vram,
            }
            by_seq_len[f"T{t_int}"] = cell
            o2_ledger_rows.append(
                {
                    "track": "O2_V34_PREFIX_SCAN",
                    "seq_len": t_int,
                    "batch_size": int(batch_size),
                    "n_heads": int(n_heads),
                    "spin4_eager_ms": cell["spin4_eager_ms"],
                    "spin4_cudagraph_ms": cell["spin4_cudagraph_ms"],
                    "so4_squared_cayley_ms": cell["so4_squared_cayley_ms"],
                    "speedup_spin4_best_vs_so4": speedup,
                    "spin4_induced_so4_orth_err": spin4_orth_err,
                    "so4_orth_err": so4_orth_err,
                    "double_cover_homomorphism_max_abs_err": homomorphism_err,
                }
            )

        return {
            "device": str(device),
            "batch_size": int(batch_size),
            "n_heads": int(n_heads),
            "seq_lens": [int(t) for t in seq_lens],
            "vram_cap_mb": float(vram_cap_mb),
            "peak_vram_mb": round(peak_vram_max, 4),
            "within_vram_cap": bool(peak_vram_max <= float(vram_cap_mb)),
            "all_precision_sub_1e5_ok": all(c["precision_sub_1e5_ok"] for c in by_seq_len.values()),
            "by_seq_len": by_seq_len,
            "ledger_rows": o2_ledger_rows,
        }
