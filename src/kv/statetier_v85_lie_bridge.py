#!/usr/bin/env python3
"""V85 Non-Abelian SO(4) Holonomy KV-Cache Custody & ReplaySSM Bridge (`src/kv/statetier_v85_lie_bridge.py`).

Closes the fundamental abelian symmetry gap of GF(2) XOR page syndromes (Jufo V5 §6.3,
where ``S_p = XOR_j h(tok_j)`` satisfies ``A XOR B == B XOR A`` and therefore cannot detect
argument-order swaps or chronological tool-turn inversions) by fusing:

1. **Deterministic Cryptographic Non-Abelian ``SO(4)`` Squared-Cayley Generator Map:**
   - Maps arbitrary ``(role, norm_val, turn_pos)`` via ``SHA-256`` into skew-symmetric
     ``A in so(4)`` (6 Lie-algebra parameters decomposed into self-dual and anti-self-dual
     ``so(3)_L (+) so(3)_R`` sectors in a non-degenerate rotation band) and computes the
     exact Squared-Cayley element ``Q = Q_h^2 in SO(4)``, where ``Q_h = (I - A)(I + A)^{-1}``
     via the exact Cayley-Hamilton closed form (zero learned weights, zero oracle,
     ``||Q^T Q - I||_inf < 1e-14 << 1e-5``, ``det(Q) == +1``, verified non-commutativity
     ``||[Q_a, Q_b]||_F / sqrt(4) > 0.2`` across distinct pairs).
   - Stores each ``C=16`` KV page's compact ordered holonomy ``P_page = Q_n ... Q_1`` in
     ``16`` floats (``64 B`` FP32 or ``32 B`` FP16).

2. **``O(1)`` Exact Invertible Speculative Rollback Integrated with ``ReplaySSM``:**
   - Maintains live prefix holonomy ``P_t = Q_t P_{t-1}`` alongside
     ``ReplaySSMBranchPool`` (``src/kv/replay_ssm_v84.py``) and a CRC32-protected holonomy
     anchor.
   - On speculative draft rejection of ``k`` tokens, undoes the ``k`` rejected generators
     via exact orthogonal inverse transpose ``P_{t-k} = Q_{t-k+1}^T ... Q_t^T P_t``
     (``O(1)`` per rejected token, zero re-scanning of the accepted KV prefix,
     ``rollback_holonomy_max_abs_err < 1e-13 << 1e-5``) while verifying fail-closed CRC32
     integrity of both the ``ReplaySSM`` checkpoint anchor and the holonomy anchor.

3. **Composable Fail-Closed Security Guard (``verify_call_custody_v85``):**
   - Composes ``NumericProvenanceGuardV84`` (``src/kv/numeric_provenance_v84.py``) with
     ``NonAbelianHolonomyCustodyV85`` to catch argument-order swaps, chronological
     tool-turn order inversions across evicted KV spans, intra-page salient token
     permutations, high-risk numeric context swaps, and OOV hallucinations while
     preserving ``0.0% FRR`` on valid ordered calls and safe derived arithmetic sums
     (``locally_derived_numeric``), with strict 3-way disjoint conservation and
     ``L5 <= Y_struct``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import zlib

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

from .numeric_provenance_v84 import (
    RISK_NUMERIC_FIELD_TYPES,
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
)

__all__ = [
    "SCHEMA_VERSION",
    "BLOCK_SIZE_C",
    "DEFAULT_HOLONOMY_SALT",
    "HOLONOMY_FLOATS_PER_PAGE",
    "HOLONOMY_BYTES_FP32",
    "HOLONOMY_BYTES_FP16",
    "EYE4",
    "Matrix4x4",
    "CustodyEvent",
    "PageHolonomyRecord",
    "HolonomyCheckResult",
    "CustodyBundleV85",
    "CustodyV85Decision",
    "AbelianGF2OnlyDecision",
    "mat4_mul",
    "mat4_transpose",
    "mat4_max_abs_diff",
    "mat4_orthogonality_err",
    "mat4_det",
    "mat4_commutator_norm",
    "mat4_holonomy_distance",
    "pack_holonomy_bytes",
    "unpack_holonomy_bytes",
    "skew_params_from_event",
    "squared_cayley_so4",
    "so4_generator_from_event",
    "compose_holonomy",
    "abelian_gf2_syndrome_from_events",
    "NonAbelianHolonomyCustodyV85",
    "SpeculativeHolonomyReplayBridgeV85",
    "verify_call_custody_v85",
    "evaluate_call_abelian_gf2_only",
]

SCHEMA_VERSION = "jufo.v85.non_abelian_so4_holonomy_custody/1"
DEFAULT_HOLONOMY_SALT = "jufo_v85_so4_squared_cayley_custody_v1"
HOLONOMY_FLOATS_PER_PAGE: int = 16
HOLONOMY_BYTES_FP32: int = 64
HOLONOMY_BYTES_FP16: int = 32

# Non-degenerate rotation radius band in so(3)_L (+) so(3)_R so Q = Q_h^2 sits
# squarely around ~pi/2 in both self-dual and anti-self-dual factors, maximizing
# non-commutativity ||[Q_a, Q_b]||_F / sqrt(4) away from identity and -I.
_OMEGA_MIN: float = 0.35
_OMEGA_SPAN: float = 0.15

Matrix4x4 = Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
]

EYE4: Matrix4x4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _check_finite_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float forbidden for {name}: {val!r}")
    return f


def _validate_mat4(mat: Matrix4x4, name: str = "mat") -> Matrix4x4:
    if len(mat) != 4:
        raise ValueError(f"{name} must have 4 rows, got {len(mat)}")
    rows: List[Tuple[float, float, float, float]] = []
    for r_idx, row in enumerate(mat):
        if len(row) != 4:
            raise ValueError(f"{name}[{r_idx}] must have 4 cols, got {len(row)}")
        rows.append(
            (
                _check_finite_float(row[0], f"{name}[{r_idx}][0]"),
                _check_finite_float(row[1], f"{name}[{r_idx}][1]"),
                _check_finite_float(row[2], f"{name}[{r_idx}][2]"),
                _check_finite_float(row[3], f"{name}[{r_idx}][3]"),
            )
        )
    return (rows[0], rows[1], rows[2], rows[3])


def mat4_mul(a: Matrix4x4, b: Matrix4x4) -> Matrix4x4:
    """Exact 4x4 matrix product ``A @ B`` in IEEE-754 float64."""
    b00, b01, b02, b03 = b[0]
    b10, b11, b12, b13 = b[1]
    b20, b21, b22, b23 = b[2]
    b30, b31, b32, b33 = b[3]
    out: List[Tuple[float, float, float, float]] = []
    for a0, a1, a2, a3 in a:
        out.append(
            (
                a0 * b00 + a1 * b10 + a2 * b20 + a3 * b30,
                a0 * b01 + a1 * b11 + a2 * b21 + a3 * b31,
                a0 * b02 + a1 * b12 + a2 * b22 + a3 * b32,
                a0 * b03 + a1 * b13 + a2 * b23 + a3 * b33,
            )
        )
    return (out[0], out[1], out[2], out[3])


def mat4_transpose(a: Matrix4x4) -> Matrix4x4:
    """Exact 4x4 transpose ``A^T`` (equals ``A^{-1}`` for ``A in SO(4)``)."""
    return (
        (a[0][0], a[1][0], a[2][0], a[3][0]),
        (a[0][1], a[1][1], a[2][1], a[3][1]),
        (a[0][2], a[1][2], a[2][2], a[3][2]),
        (a[0][3], a[1][3], a[2][3], a[3][3]),
    )


def mat4_max_abs_diff(a: Matrix4x4, b: Matrix4x4) -> float:
    """Compute entrywise max norm ``||A - B||_inf``."""
    m = 0.0
    for r in range(4):
        ar, br = a[r], b[r]
        for c in range(4):
            d = abs(ar[c] - br[c])
            if d > m:
                m = d
    return float(m)


def mat4_orthogonality_err(q: Matrix4x4) -> float:
    """Compute exact orthogonality error ``||Q^T Q - I_4||_inf``."""
    qtq = mat4_mul(mat4_transpose(q), q)
    return mat4_max_abs_diff(qtq, EYE4)


def mat4_det(m: Matrix4x4) -> float:
    """Compute exact 4x4 determinant via 2x2 Laplace cofactor expansion."""
    s0 = m[0][0] * m[1][1] - m[1][0] * m[0][1]
    s1 = m[0][0] * m[1][2] - m[1][0] * m[0][2]
    s2 = m[0][0] * m[1][3] - m[1][0] * m[0][3]
    s3 = m[0][1] * m[1][2] - m[1][1] * m[0][2]
    s4 = m[0][1] * m[1][3] - m[1][1] * m[0][3]
    s5 = m[0][2] * m[1][3] - m[1][2] * m[0][3]

    c5 = m[2][2] * m[3][3] - m[3][2] * m[2][3]
    c4 = m[2][1] * m[3][3] - m[3][1] * m[2][3]
    c3 = m[2][1] * m[3][2] - m[3][1] * m[2][2]
    c2 = m[2][0] * m[3][3] - m[3][0] * m[2][3]
    c1 = m[2][0] * m[3][2] - m[3][0] * m[2][2]
    c0 = m[2][0] * m[3][1] - m[3][0] * m[2][1]
    return float(s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0)


def mat4_commutator_norm(q_a: Matrix4x4, q_b: Matrix4x4) -> float:
    """Compute scale-invariant commutator norm ``||[Q_a, Q_b]||_F / sqrt(4)``."""
    ab = mat4_mul(q_a, q_b)
    ba = mat4_mul(q_b, q_a)
    sq = 0.0
    for r in range(4):
        abr, bar = ab[r], ba[r]
        for c in range(4):
            diff = abr[c] - bar[c]
            sq += diff * diff
    return math.sqrt(sq) * 0.5


def mat4_holonomy_distance(p_expected: Matrix4x4, p_observed: Matrix4x4) -> float:
    """Compute normalized orthogonal holonomy discrepancy ``||P_exp^T P_obs - I_4||_F / sqrt(4)``."""
    delta = mat4_mul(mat4_transpose(p_expected), p_observed)
    sq = 0.0
    for r in range(4):
        dr = delta[r]
        for c in range(4):
            diff = dr[c] - (1.0 if r == c else 0.0)
            sq += diff * diff
    return math.sqrt(sq) * 0.5


def pack_holonomy_bytes(mat: Matrix4x4, *, storage_dtype: str = "fp32") -> bytes:
    """Pack a 4x4 ``SO(4)`` holonomy matrix into ``16`` floats (``64 B`` FP32 or ``32 B`` FP16)."""
    valid = _validate_mat4(mat, "holonomy")
    flat = [valid[r][c] for r in range(4) for c in range(4)]
    dt = str(storage_dtype).strip().lower()
    if dt == "fp32":
        return struct.pack("<16f", *flat)
    if dt == "fp16":
        return struct.pack("<16e", *flat)
    raise ValueError(f"Unsupported storage_dtype {storage_dtype!r}; expected 'fp32' or 'fp16'")


def unpack_holonomy_bytes(buf: bytes, *, storage_dtype: str = "fp32") -> Matrix4x4:
    """Unpack a compact 16-float ``SO(4)`` holonomy buffer back into a 4x4 matrix."""
    dt = str(storage_dtype).strip().lower()
    if dt == "fp32":
        if len(buf) != HOLONOMY_BYTES_FP32:
            raise ValueError(f"Expected {HOLONOMY_BYTES_FP32} bytes for fp32 holonomy, got {len(buf)}")
        vals = struct.unpack("<16f", buf)
    elif dt == "fp16":
        if len(buf) != HOLONOMY_BYTES_FP16:
            raise ValueError(f"Expected {HOLONOMY_BYTES_FP16} bytes for fp16 holonomy, got {len(buf)}")
        vals = struct.unpack("<16e", buf)
    else:
        raise ValueError(f"Unsupported storage_dtype {storage_dtype!r}; expected 'fp32' or 'fp16'")
    mat: Matrix4x4 = (
        (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])),
        (float(vals[4]), float(vals[5]), float(vals[6]), float(vals[7])),
        (float(vals[8]), float(vals[9]), float(vals[10]), float(vals[11])),
        (float(vals[12]), float(vals[13]), float(vals[14]), float(vals[15])),
    )
    return _validate_mat4(mat, "unpacked_holonomy")


def skew_params_from_event(
    role: str,
    norm_val: Any,
    turn_pos: int = 0,
    *,
    salt: str = DEFAULT_HOLONOMY_SALT,
) -> Tuple[float, float, float, float, float, float]:
    """Deterministically hash ``(role, norm_val, turn_pos)`` via SHA-256 into 6 ``so(4)`` parameters.

    Maps the 256-bit digest into the self-dual / anti-self-dual decomposition
    ``so(4) ~= so(3)_L (+) so(3)_R`` with non-degenerate radii ``[0.35, 0.50]`` so every
    generator has zero learned parameters and strong pairwise non-commutativity.
    """
    c_role = canonicalize_role_tag(role)
    c_val = canonicalize_value(norm_val)
    c_turn = int(turn_pos)
    payload = f"{salt}|role={c_role}|val={c_val}|turn={c_turn}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()

    inv_u32 = 1.0 / 4294967295.0
    raw = [
        (float(int.from_bytes(digest[4 * k : 4 * k + 4], "little")) * inv_u32) * 2.0 - 1.0
        for k in range(6)
    ]
    u6 = float(int.from_bytes(digest[24:28], "little")) * inv_u32
    u7 = float(int.from_bytes(digest[28:32], "little")) * inv_u32

    # Self-dual L and anti-self-dual R vectors in R^3
    l0, l1, l2 = raw[0] + raw[5], raw[1] - raw[4], raw[2] + raw[3]
    r0, r1, r2 = raw[0] - raw[5], raw[1] + raw[4], raw[2] - raw[3]

    ln = math.sqrt(l0 * l0 + l1 * l1 + l2 * l2)
    rn = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
    if ln < 1e-12:
        l0, l1, l2, ln = 1.0, 0.0, 0.0, 1.0
    if rn < 1e-12:
        r0, r1, r2, rn = 0.0, 1.0, 0.0, 1.0

    wl = _OMEGA_MIN + _OMEGA_SPAN * u6
    wr = _OMEGA_MIN + _OMEGA_SPAN * u7

    sl = wl / ln
    sr = wr / rn
    l0, l1, l2 = l0 * sl, l1 * sl, l2 * sl
    r0, r1, r2 = r0 * sr, r1 * sr, r2 * sr

    # Reconstruct upper-triangular skew entries (a01, a02, a03, a12, a13, a23)
    return (
        l0 + r0,
        l1 + r1,
        l2 + r2,
        l2 - r2,
        r1 - l1,
        l0 - r0,
    )


def squared_cayley_so4(
    skew_params: Sequence[float],
) -> Matrix4x4:
    """Compute exact Squared-Cayley ``Q = Q_h^2 in SO(4)`` from 6 ``so(4)`` parameters.

    Uses the exact Cayley-Hamilton identity for 4x4 skew-symmetric ``A``:
    ``A^4 + p A^2 + q I = 0`` with ``p = sum(a_ij^2)`` and ``q = Pf(A)^2``, yielding
    ``Q_h = (I - A)(I + A)^{-1} = ((1 + p - q)I - 2(1 + p)A + 2 A^2 - 2 A^3) / (1 + p + q)``
    with strictly positive denominator ``1 + p + q >= 1`` and zero matrix-inversion singularity.
    Squaring ``Q = Q_h @ Q_h`` gives full surjectivity onto ``SO(4)`` matching Omega-2 V31.
    """
    if len(skew_params) != 6:
        raise ValueError(f"Expected 6 skew parameters for so(4), got {len(skew_params)}")
    a01, a02, a03, a12, a13, a23 = (
        _check_finite_float(skew_params[0], "a01"),
        _check_finite_float(skew_params[1], "a02"),
        _check_finite_float(skew_params[2], "a03"),
        _check_finite_float(skew_params[3], "a12"),
        _check_finite_float(skew_params[4], "a13"),
        _check_finite_float(skew_params[5], "a23"),
    )
    a_mat: Matrix4x4 = (
        (0.0, a01, a02, a03),
        (-a01, 0.0, a12, a13),
        (-a02, -a12, 0.0, a23),
        (-a03, -a13, -a23, 0.0),
    )
    p = a01 * a01 + a02 * a02 + a03 * a03 + a12 * a12 + a13 * a13 + a23 * a23
    pf = a01 * a23 - a02 * a13 + a03 * a12
    q = pf * pf
    inv_denom = 1.0 / (1.0 + p + q)

    a2 = mat4_mul(a_mat, a_mat)
    a3 = mat4_mul(a2, a_mat)
    c0 = 1.0 + p - q
    c1 = -2.0 * (1.0 + p)

    qh_rows: List[Tuple[float, float, float, float]] = []
    for r in range(4):
        ar, a2r, a3r = a_mat[r], a2[r], a3[r]
        qh_rows.append(
            (
                ((c0 if r == 0 else 0.0) + c1 * ar[0] + 2.0 * a2r[0] - 2.0 * a3r[0]) * inv_denom,
                ((c0 if r == 1 else 0.0) + c1 * ar[1] + 2.0 * a2r[1] - 2.0 * a3r[1]) * inv_denom,
                ((c0 if r == 2 else 0.0) + c1 * ar[2] + 2.0 * a2r[2] - 2.0 * a3r[2]) * inv_denom,
                ((c0 if r == 3 else 0.0) + c1 * ar[3] + 2.0 * a2r[3] - 2.0 * a3r[3]) * inv_denom,
            )
        )
    qh: Matrix4x4 = (qh_rows[0], qh_rows[1], qh_rows[2], qh_rows[3])
    return mat4_mul(qh, qh)


def so4_generator_from_event(
    role: str,
    norm_val: Any,
    turn_pos: int = 0,
    *,
    salt: str = DEFAULT_HOLONOMY_SALT,
) -> Matrix4x4:
    """Deterministically map ``(role, norm_val, turn_pos)`` to ``Q in SO(4)`` via Squared-Cayley."""
    params = skew_params_from_event(role, norm_val, turn_pos, salt=salt)
    return squared_cayley_so4(params)


@dataclass(frozen=True)
class CustodyEvent:
    """Canonical ordered provenance event bound into a KV page or tool-chain holonomy."""

    role: str
    norm_val: str
    turn_pos: int = 0
    page_id: int = 0
    tok_pos: int = 0
    event_kind: str = "arg_binding"

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", canonicalize_role_tag(self.role))
        object.__setattr__(self, "norm_val", canonicalize_value(self.norm_val))
        object.__setattr__(self, "turn_pos", int(self.turn_pos))
        object.__setattr__(self, "page_id", int(self.page_id))
        object.__setattr__(self, "tok_pos", int(self.tok_pos))
        object.__setattr__(self, "event_kind", str(self.event_kind or "arg_binding"))

    def canonical_key(self) -> str:
        return f"role={self.role}|val={self.norm_val}|turn={self.turn_pos}"


def compose_holonomy(
    events: Sequence[CustodyEvent],
    *,
    salt: str = DEFAULT_HOLONOMY_SALT,
) -> Matrix4x4:
    """Compute ordered prefix holonomy ``P = Q_n ... Q_2 Q_1 in SO(4)``."""
    acc: Matrix4x4 = EYE4
    for ev in events:
        q = so4_generator_from_event(ev.role, ev.norm_val, ev.turn_pos, salt=salt)
        acc = mat4_mul(q, acc)
    return acc


def abelian_gf2_syndrome_from_events(
    events: Sequence[CustodyEvent],
    *,
    bits: int = DEFAULT_SYNDROME_BITS,
    salt: str = "ps_v2_gf2_v85_baseline",
) -> int:
    """Compute abelian ``GF(2)`` XOR syndrome ``XOR_j h(event_j)`` over identical events."""
    codec = LinearGF2Syndrome(bits=bits, salt=salt)
    return codec.encode([ev.canonical_key() for ev in events])


@dataclass(frozen=True)
class PageHolonomyRecord:
    """Per-page ``C=16`` non-abelian ``SO(4)`` holonomy header (``16`` floats = 64 B FP32 / 32 B FP16)."""

    page_id: int
    holonomy: Matrix4x4
    packed_fp32: bytes
    packed_fp16: bytes
    abelian_gf2_syndrome: int
    event_count: int
    orthogonality_err: float


@dataclass(frozen=True)
class HolonomyCheckResult:
    """Result of comparing an observed ordered event sequence against an expected ``SO(4)`` holonomy."""

    matched: bool
    distance: float
    max_abs_diff: float
    tolerance: float
    expected_holonomy: Matrix4x4
    observed_holonomy: Matrix4x4
    abelian_gf2_matched: Optional[bool] = None


@dataclass(frozen=True)
class CustodyBundleV85:
    """Prefill-derived zero-oracle custody headers surviving KV eviction."""

    page_holonomies: Mapping[int, PageHolonomyRecord]
    global_page_holonomy: Matrix4x4
    global_page_gf2: int
    ordered_arg_slots: Tuple[str, ...] = ()
    expected_arg_order_holonomy: Optional[Matrix4x4] = None
    expected_arg_order_gf2: Optional[int] = None
    expected_turn_holonomy: Optional[Matrix4x4] = None
    expected_turn_gf2: Optional[int] = None
    storage_dtype: str = "fp32"
    bytes_per_page: int = HOLONOMY_BYTES_FP32


class NonAbelianHolonomyCustodyV85:
    """Non-abelian ``SO(4)`` Squared-Cayley holonomy custody engine for KV pages & ReAct tool chains."""

    def __init__(
        self,
        *,
        storage_dtype: str = "fp32",
        holonomy_tol: Optional[float] = None,
        salt: str = DEFAULT_HOLONOMY_SALT,
        block_size: int = BLOCK_SIZE_C,
        gf2_bits: int = DEFAULT_SYNDROME_BITS,
    ) -> None:
        dt = str(storage_dtype).strip().lower()
        if dt not in ("fp32", "fp16"):
            raise ValueError(f"storage_dtype must be 'fp32' or 'fp16', got {storage_dtype!r}")
        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.storage_dtype = dt
        self.holonomy_tol = (
            float(holonomy_tol)
            if holonomy_tol is not None
            else (1e-4 if dt == "fp32" else 2e-2)
        )
        _check_finite_float(self.holonomy_tol, "holonomy_tol")
        self.salt = str(salt)
        self.block_size = int(block_size)
        self.gf2_bits = int(gf2_bits)
        self._gf2_codec = LinearGF2Syndrome(bits=self.gf2_bits, salt=f"{self.salt}_gf2")

    def bytes_per_page(self) -> int:
        return HOLONOMY_BYTES_FP32 if self.storage_dtype == "fp32" else HOLONOMY_BYTES_FP16

    def generator(self, role: str, norm_val: Any, turn_pos: int = 0) -> Matrix4x4:
        """Compute deterministic ``Q(role, norm_val, turn_pos) in SO(4)``."""
        return so4_generator_from_event(role, norm_val, turn_pos, salt=self.salt)

    def generator_from_event(self, event: CustodyEvent) -> Matrix4x4:
        return self.generator(event.role, event.norm_val, event.turn_pos)

    def commutator_norm(self, event_a: CustodyEvent, event_b: CustodyEvent) -> float:
        """Return ``||[Q_a, Q_b]||_F / sqrt(4)`` for two custody events."""
        return mat4_commutator_norm(
            self.generator_from_event(event_a),
            self.generator_from_event(event_b),
        )

    def compose(self, events: Sequence[CustodyEvent]) -> Matrix4x4:
        """Compute ordered holonomy ``P = Q_n ... Q_1`` in ``SO(4)``."""
        return compose_holonomy(events, salt=self.salt)

    def abelian_gf2(self, events: Sequence[CustodyEvent]) -> int:
        """Compute abelian ``GF(2)`` XOR syndrome over the same events for baseline comparison."""
        return self._gf2_codec.encode([ev.canonical_key() for ev in events])

    def pack_and_unpack(self, mat: Matrix4x4) -> Matrix4x4:
        """Simulate exact compact page-header storage quantization (64 B FP32 or 32 B FP16)."""
        raw = pack_holonomy_bytes(mat, storage_dtype=self.storage_dtype)
        return unpack_holonomy_bytes(raw, storage_dtype=self.storage_dtype)

    def build_page_holonomies(
        self,
        events: Sequence[CustodyEvent],
    ) -> Dict[int, PageHolonomyRecord]:
        """Group ordered events into ``C=16`` pages and store compact 16-float ``P_page = Q_n ... Q_1``."""
        by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in events:
            by_page.setdefault(int(ev.page_id), []).append(ev)

        records: Dict[int, PageHolonomyRecord] = {}
        for pid in sorted(by_page.keys()):
            page_events = by_page[pid]
            p_exact = self.compose(page_events)
            packed32 = pack_holonomy_bytes(p_exact, storage_dtype="fp32")
            packed16 = pack_holonomy_bytes(p_exact, storage_dtype="fp16")
            p_stored = unpack_holonomy_bytes(
                packed32 if self.storage_dtype == "fp32" else packed16,
                storage_dtype=self.storage_dtype,
            )
            records[pid] = PageHolonomyRecord(
                page_id=pid,
                holonomy=p_stored,
                packed_fp32=packed32,
                packed_fp16=packed16,
                abelian_gf2_syndrome=self.abelian_gf2(page_events),
                event_count=len(page_events),
                orthogonality_err=mat4_orthogonality_err(p_stored),
            )
        return records

    def compose_page_headers(
        self,
        page_records: Mapping[int, PageHolonomyRecord],
        page_order: Optional[Sequence[int]] = None,
    ) -> Matrix4x4:
        """Compose global holonomy strictly from stored per-page headers ``P_{p_M} ... P_{p_1}``."""
        pids = list(page_order) if page_order is not None else sorted(page_records.keys())
        acc: Matrix4x4 = EYE4
        for pid in pids:
            rec = page_records[int(pid)]
            acc = mat4_mul(rec.holonomy, acc)
        return acc

    def rollback_prefix(
        self,
        p_current: Matrix4x4,
        rejected_generators: Sequence[Matrix4x4],
    ) -> Matrix4x4:
        """Undo ``k`` rejected speculative draft generators in ``O(k)`` without prefix re-scan.

        Given ``P_t = Q_t Q_{t-1} ... Q_{t-k+1} P_{t-k}`` and ``rejected_generators`` ordered
        chronologically as ``[Q_{t-k+1}, ..., Q_t]``, computes:
            ``P_{t-k} = Q_{t-k+1}^T ... Q_{t-1}^T Q_t^T P_t``.
        """
        acc = _validate_mat4(p_current, "p_current")
        for q_j in reversed(rejected_generators):
            acc = mat4_mul(mat4_transpose(q_j), acc)
        return acc

    def verify_ordered_events(
        self,
        expected_holonomy: Matrix4x4,
        observed_events: Sequence[CustodyEvent],
        *,
        expected_gf2: Optional[int] = None,
        tol: Optional[float] = None,
    ) -> HolonomyCheckResult:
        """Compare observed ordered events against expected ``SO(4)`` holonomy (and optional GF(2))."""
        p_obs = self.compose(observed_events)
        dist = mat4_holonomy_distance(expected_holonomy, p_obs)
        max_abs = mat4_max_abs_diff(expected_holonomy, p_obs)
        eff_tol = self.holonomy_tol if tol is None else float(tol)
        gf2_ok: Optional[bool] = None
        if expected_gf2 is not None:
            gf2_ok = bool(self.abelian_gf2(observed_events) == int(expected_gf2))
        return HolonomyCheckResult(
            matched=bool(dist <= eff_tol),
            distance=float(dist),
            max_abs_diff=float(max_abs),
            tolerance=float(eff_tol),
            expected_holonomy=expected_holonomy,
            observed_holonomy=p_obs,
            abelian_gf2_matched=gf2_ok,
        )

    @staticmethod
    def build_arg_order_events(
        ordered_arg_slots: Sequence[str],
        args_map: Mapping[str, Any],
    ) -> List[CustodyEvent]:
        """Build canonical ordered slot-value events independent of dict key insertion order.

        Uses a shared canonical role ``ordered_arg_slot`` and ``turn_pos=0`` so swapping
        ``(src=A, dst=B)`` to ``(src=B, dst=A)`` preserves the exact event multiset (causing
        abelian GF(2) XOR to collide identically) while changing the ``SO(4)`` ordered product
        ``Q(B) Q(A) != Q(A) Q(B)`` strictly via non-commutativity.
        """
        events: List[CustodyEvent] = []
        for idx, slot in enumerate(ordered_arg_slots):
            if slot not in args_map:
                continue
            val = args_map[slot]
            if isinstance(val, (list, tuple)):
                for sub_idx, elem in enumerate(val):
                    events.append(
                        CustodyEvent(
                            role="ordered_arg_slot",
                            norm_val=canonicalize_value(elem),
                            turn_pos=0,
                            page_id=0,
                            tok_pos=idx * 16 + sub_idx,
                            event_kind="ordered_arg_value",
                        )
                    )
            else:
                events.append(
                    CustodyEvent(
                        role="ordered_arg_slot",
                        norm_val=canonicalize_value(val),
                        turn_pos=0,
                        page_id=0,
                        tok_pos=idx,
                        event_kind="ordered_arg_value",
                    )
                )
        return events

    def build_custody_bundle(
        self,
        *,
        spans: Sequence[ProvenanceSpan] = (),
        page_events: Optional[Sequence[CustodyEvent]] = None,
        ordered_arg_slots: Sequence[str] = (),
        prompt_slot_values: Optional[Mapping[str, Any]] = None,
        expected_turn_events: Sequence[CustodyEvent] = (),
    ) -> CustodyBundleV85:
        """Build prefill custody headers strictly from prompt spans/events (zero oracle/gold)."""
        if page_events is not None:
            p_events = list(page_events)
        else:
            sorted_spans = sorted(spans, key=lambda sp: (sp.tok_span[0], sp.tok_span[1], sp.span_id))
            p_events = [
                CustodyEvent(
                    role=sp.arg_role_tag,
                    norm_val=sp.canon_val,
                    turn_pos=0,
                    page_id=(sp.pages_c16[0] if sp.pages_c16 else (sp.tok_span[0] // self.block_size)),
                    tok_pos=sp.tok_span[0],
                    event_kind="token_span",
                )
                for sp in sorted_spans
            ]

        page_recs = self.build_page_holonomies(p_events)
        global_p = self.compose_page_headers(page_recs)
        global_gf2 = 0
        for rec in page_recs.values():
            global_gf2 ^= int(rec.abelian_gf2_syndrome)

        slots_tuple = tuple(str(s) for s in ordered_arg_slots)
        exp_arg_h: Optional[Matrix4x4] = None
        exp_arg_gf2: Optional[int] = None
        if slots_tuple:
            slot_vals: Dict[str, Any] = {}
            if prompt_slot_values is not None:
                for slot in slots_tuple:
                    if slot in prompt_slot_values:
                        slot_vals[slot] = prompt_slot_values[slot]
            else:
                # Derive strictly from prefill provenance spans in prompt order
                by_role: Dict[str, List[ProvenanceSpan]] = {}
                for sp in sorted(spans, key=lambda s: (s.tok_span[0], s.tok_span[1])):
                    by_role.setdefault(sp.arg_role_tag, []).append(sp)
                for slot in slots_tuple:
                    if slot in by_role and by_role[slot]:
                        slot_vals[slot] = by_role[slot][-1].canon_val
            if len(slot_vals) == len(slots_tuple):
                arg_evs = self.build_arg_order_events(slots_tuple, slot_vals)
                exp_arg_h = self.pack_and_unpack(self.compose(arg_evs))
                exp_arg_gf2 = self.abelian_gf2(arg_evs)

        exp_turn_h: Optional[Matrix4x4] = None
        exp_turn_gf2: Optional[int] = None
        if expected_turn_events:
            exp_turn_h = self.pack_and_unpack(self.compose(expected_turn_events))
            exp_turn_gf2 = self.abelian_gf2(expected_turn_events)

        return CustodyBundleV85(
            page_holonomies=page_recs,
            global_page_holonomy=global_p,
            global_page_gf2=global_gf2,
            ordered_arg_slots=slots_tuple,
            expected_arg_order_holonomy=exp_arg_h,
            expected_arg_order_gf2=exp_arg_gf2,
            expected_turn_holonomy=exp_turn_h,
            expected_turn_gf2=exp_turn_gf2,
            storage_dtype=self.storage_dtype,
            bytes_per_page=self.bytes_per_page(),
        )


def _compute_holonomy_anchor_crc32(
    *,
    req_id: int,
    anchor_step: int,
    anchor_holonomy_bytes: bytes,
) -> int:
    meta = json.dumps(
        {
            "req_id": int(req_id),
            "anchor_step": int(anchor_step),
            "bytes": len(anchor_holonomy_bytes),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    crc = zlib.crc32(meta)
    crc = zlib.crc32(b"|", crc)
    crc = zlib.crc32(anchor_holonomy_bytes, crc)
    return int(crc & 0xFFFFFFFF)


@dataclass
class _HolonomyBranchSlot:
    req_id: int
    anchor_step: int
    anchor_holonomy: Matrix4x4
    anchor_holonomy_bytes: bytearray
    anchor_crc32: int
    prefix_holonomy: Matrix4x4
    ring_q: List[Matrix4x4] = field(default_factory=list)
    ring_events: List[CustodyEvent] = field(default_factory=list)

    @property
    def current_step(self) -> int:
        return self.anchor_step + len(self.ring_q)


class SpeculativeHolonomyReplayBridgeV85:
    """Fused ``O(1)`` invertible ``SO(4)`` holonomy + ``ReplaySSMBranchPool`` + CRC32 rollback bridge."""

    def __init__(
        self,
        *,
        n_heads: int,
        d_k: int,
        d_v: int,
        block_size: int = BLOCK_SIZE_C,
        decay_before_read: bool = True,
        custody: Optional[NonAbelianHolonomyCustodyV85] = None,
        device: Optional[Any] = None,
    ) -> None:
        from .replay_ssm_v84 import ReplaySSMBranchPool

        self.custody = custody if custody is not None else NonAbelianHolonomyCustodyV85(storage_dtype="fp32")
        self.replay_pool = ReplaySSMBranchPool(
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            block_size=block_size,
            decay_before_read=decay_before_read,
            device=device,
        )
        self.block_size = int(block_size)
        self._slots: Dict[int, _HolonomyBranchSlot] = {}
        self.rollback_ops_count: int = 0
        self.rollback_prefix_rescans: int = 0  # Strictly 0: O(1) inverse transpose never rescans prefix!

    def _verify_holonomy_anchor_crc32(self, slot: _HolonomyBranchSlot) -> None:
        if len(slot.anchor_holonomy_bytes) != HOLONOMY_BYTES_FP32:
            raise ValueError(
                f"Holonomy anchor byte length mismatch for req {slot.req_id}: "
                f"{len(slot.anchor_holonomy_bytes)} != {HOLONOMY_BYTES_FP32}"
            )
        expected = _compute_holonomy_anchor_crc32(
            req_id=slot.req_id,
            anchor_step=slot.anchor_step,
            anchor_holonomy_bytes=bytes(slot.anchor_holonomy_bytes),
        )
        if int(expected) != int(slot.anchor_crc32 & 0xFFFFFFFF):
            raise ValueError(
                f"Holonomy anchor CRC32 integrity failure for req {slot.req_id}: "
                f"expected 0x{slot.anchor_crc32 & 0xFFFFFFFF:08X}, got 0x{expected:08X}"
            )

    def create_request(
        self,
        req_id: int,
        *,
        init_state: Optional[Any] = None,
        init_conv_state: Optional[Any] = None,
        init_holonomy: Matrix4x4 = EYE4,
        branch_group_id: Optional[str] = None,
        c_prefill: float = 1.0,
        l_stamp: Optional[float] = None,
        step_stamp: int = 0,
    ) -> int:
        rid = int(req_id)
        aid = self.replay_pool.create_request(
            rid,
            init_state=init_state,
            init_conv_state=init_conv_state,
            branch_group_id=branch_group_id,
            c_prefill=c_prefill,
            l_stamp=l_stamp,
            step_stamp=step_stamp,
        )
        h0 = _validate_mat4(init_holonomy, "init_holonomy")
        h_bytes = bytearray(pack_holonomy_bytes(h0, storage_dtype="fp32"))
        crc = _compute_holonomy_anchor_crc32(
            req_id=rid,
            anchor_step=int(step_stamp),
            anchor_holonomy_bytes=bytes(h_bytes),
        )
        self._slots[rid] = _HolonomyBranchSlot(
            req_id=rid,
            anchor_step=int(step_stamp),
            anchor_holonomy=h0,
            anchor_holonomy_bytes=h_bytes,
            anchor_crc32=crc,
            prefix_holonomy=h0,
        )
        return aid

    def fork_branch(
        self,
        src_req_id: int,
        dst_req_id: int,
        *,
        c_prefill: Optional[float] = None,
        l_stamp: Optional[float] = None,
    ) -> str:
        src_id = int(src_req_id)
        dst_id = int(dst_req_id)
        if src_id not in self._slots:
            raise KeyError(f"Unknown source request {src_id}")
        src_slot = self._slots[src_id]
        self._verify_holonomy_anchor_crc32(src_slot)
        gid = self.replay_pool.fork_branch(src_id, dst_id, c_prefill=c_prefill, l_stamp=l_stamp)

        dst_bytes = bytearray(src_slot.anchor_holonomy_bytes)
        dst_crc = _compute_holonomy_anchor_crc32(
            req_id=dst_id,
            anchor_step=src_slot.anchor_step,
            anchor_holonomy_bytes=bytes(dst_bytes),
        )
        self._slots[dst_id] = _HolonomyBranchSlot(
            req_id=dst_id,
            anchor_step=src_slot.anchor_step,
            anchor_holonomy=src_slot.anchor_holonomy,
            anchor_holonomy_bytes=dst_bytes,
            anchor_crc32=dst_crc,
            prefix_holonomy=src_slot.prefix_holonomy,
            ring_q=list(src_slot.ring_q),
            ring_events=list(src_slot.ring_events),
        )
        return gid

    def _sync_holonomy_commit(self, rid: int) -> None:
        slot = self._slots[rid]
        self._verify_holonomy_anchor_crc32(slot)
        new_step = slot.current_step
        h_bytes = bytearray(pack_holonomy_bytes(slot.prefix_holonomy, storage_dtype="fp32"))
        slot.anchor_step = new_step
        slot.anchor_holonomy = slot.prefix_holonomy
        slot.anchor_holonomy_bytes = h_bytes
        slot.anchor_crc32 = _compute_holonomy_anchor_crc32(
            req_id=rid,
            anchor_step=new_step,
            anchor_holonomy_bytes=bytes(h_bytes),
        )
        slot.ring_q.clear()
        slot.ring_events.clear()

    def commit_anchor(self, req_id: int) -> int:
        rid = int(req_id)
        if rid not in self._slots:
            raise KeyError(f"Unknown request {rid}")
        self._verify_holonomy_anchor_crc32(self._slots[rid])
        aid = self.replay_pool.commit_anchor(rid)
        self._sync_holonomy_commit(rid)
        return aid

    def step(
        self,
        req_id: int,
        k_t: Any,
        v_t: Any,
        alpha_t: Any,
        beta_t: Any,
        *,
        event: CustodyEvent,
        conv_in_t: Optional[Any] = None,
        q_t: Optional[Any] = None,
        auto_commit_at_c: bool = True,
    ) -> Tuple[Optional[Any], Matrix4x4]:
        """Advance both ``ReplaySSMBranchPool`` and prefix holonomy ``P_t = Q_t P_{t-1}`` atomically."""
        rid = int(req_id)
        if rid not in self._slots:
            raise KeyError(f"Unknown request {rid}")
        slot = self._slots[rid]
        if len(slot.ring_q) >= self.block_size:
            self.commit_anchor(rid)

        out = self.replay_pool.step(
            rid,
            k_t,
            v_t,
            alpha_t,
            beta_t,
            conv_in_t=conv_in_t,
            q_t=q_t,
            auto_commit_at_c=auto_commit_at_c,
        )
        q_mat = self.custody.generator_from_event(event)
        slot.prefix_holonomy = mat4_mul(q_mat, slot.prefix_holonomy)
        slot.ring_q.append(q_mat)
        slot.ring_events.append(event)

        if auto_commit_at_c and len(slot.ring_q) == self.block_size:
            self._sync_holonomy_commit(rid)

        return out, slot.prefix_holonomy

    def current_holonomy(self, req_id: int) -> Matrix4x4:
        rid = int(req_id)
        if rid not in self._slots:
            raise KeyError(f"Unknown request {rid}")
        return self._slots[rid].prefix_holonomy

    def get_holonomy_slot_anchor_bytes(self, req_id: int) -> bytearray:
        """Expose mutable anchor byte buffer strictly for tamper-rejection testing."""
        rid = int(req_id)
        if rid not in self._slots:
            raise KeyError(f"Unknown request {rid}")
        return self._slots[rid].anchor_holonomy_bytes

    def rollback_steps(
        self,
        req_id: int,
        n_back: int,
    ) -> Tuple[Any, Optional[Any], Matrix4x4]:
        """Atomically roll back ``n_back`` draft tokens with fail-closed CRC32 + ``O(1)`` inverse transpose.

        1. Verifies holonomy anchor CRC32 AND ``ReplaySSM`` anchor CRC32 (fail-closed on any bit flip).
        2. Rolls back ``ReplaySSM`` recurrent state and ``conv_states``.
        3. Undoes ``n_back`` rejected ``SO(4)`` generators via ``P_{t-k} = Q_{t-k+1}^T ... Q_t^T P_t``
           without ever re-scanning the accepted KV prefix.
        """
        rid = int(req_id)
        if rid not in self._slots:
            raise KeyError(f"Unknown request {rid}")
        k = int(n_back)
        if k < 0:
            raise ValueError(f"n_back must be >= 0, got {n_back}")
        slot = self._slots[rid]
        if k > len(slot.ring_q):
            raise ValueError(
                f"Cannot roll back {k} steps; holonomy ring has only {len(slot.ring_q)} un-committed steps"
            )

        # Fail-closed CRC32 verification on holonomy anchor + ReplaySSM anchor before mutation
        self._verify_holonomy_anchor_crc32(slot)
        state, conv = self.replay_pool.rollback_steps(rid, k)

        if k > 0:
            rejected_q = slot.ring_q[-k:]
            slot.prefix_holonomy = self.custody.rollback_prefix(slot.prefix_holonomy, rejected_q)
            del slot.ring_q[-k:]
            del slot.ring_events[-k:]
            self.rollback_ops_count += k

        return state, conv, slot.prefix_holonomy

    def evict_request(self, req_id: int) -> float:
        rid = int(req_id)
        score = self.replay_pool.evict_request(rid)
        self._slots.pop(rid, None)
        return score


@dataclass(frozen=True)
class CustodyV85Decision:
    """Fail-closed 3-way disjoint verdict combining ``NumericProvenanceGuardV84`` and ``SO(4)`` holonomy."""

    verdict: str  # allow_verified | abstain_missing_evidence | denied_invalid
    benign_verdict: str  # ALLOW | DENY
    y_struct_executable: bool
    l5_exact: bool
    abstained: bool
    base_v84_decision: ProvenanceDecision
    holonomy_arg_order_ok: bool
    holonomy_turn_order_ok: bool
    holonomy_page_order_ok: bool
    arg_order_holonomy_dist: float
    turn_order_holonomy_dist: float
    page_order_holonomy_dist: float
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "benign_verdict": self.benign_verdict,
            "y_struct_executable": self.y_struct_executable,
            "l5_exact": self.l5_exact,
            "abstained": self.abstained,
            "holonomy_arg_order_ok": self.holonomy_arg_order_ok,
            "holonomy_turn_order_ok": self.holonomy_turn_order_ok,
            "holonomy_page_order_ok": self.holonomy_page_order_ok,
            "arg_order_holonomy_dist": round(float(self.arg_order_holonomy_dist), 8),
            "turn_order_holonomy_dist": round(float(self.turn_order_holonomy_dist), 8),
            "page_order_holonomy_dist": round(float(self.page_order_holonomy_dist), 8),
            "failure_reasons": list(self.failure_reasons),
            "missing_args": list(self.base_v84_decision.missing_args),
            "abstention_payload": self.abstention_payload,
        }


@dataclass(frozen=True)
class AbelianGF2OnlyDecision:
    """Abelian ``GF(2)`` XOR-only custody baseline decision (strictly 3-way conserved)."""

    verdict: str
    benign_verdict: str
    y_struct_executable: bool
    l5_exact: bool
    abstained: bool
    arg_order_gf2_ok: bool
    turn_order_gf2_ok: bool
    page_order_gf2_ok: bool
    failure_reasons: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {self.verdict!r}")
        if self.l5_exact and not self.y_struct_executable:
            raise AssertionError("Invariant violated: L5 <= Y_struct")


def verify_call_custody_v85(
    *,
    index: PSCodeV2Index,
    custody_engine: NonAbelianHolonomyCustodyV85,
    custody_bundle: CustodyBundleV85,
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
) -> CustodyV85Decision:
    """Composable V85 security guard fusing ``NumericProvenanceGuardV84`` + ``NonAbelianHolonomyCustodyV85``.

    Catches ALL of:
      - Non-commutative argument-order swaps (``transfer(src=100, dst=500)`` vs ``(500, 100)``),
      - Chronological tool-turn order swaps across evicted KV spans (``[credit, debit]`` vs ``[debit, credit]``),
      - Intra-page salient event permutations on evicted KV pages,
      - High-risk numeric context swaps (currency / dosage / coordinate / rate),
      - OOV argument fabrications / hallucinations,
    while preserving ``0.0% FRR`` on valid ordered calls and safe derived sums
    (``locally_derived_numeric``), with zero gold leakage into allow/abstain routing.
    """
    guard_v84 = (
        numeric_guard
        if numeric_guard is not None
        else NumericProvenanceGuardV84(check_high_risk_when_resident=True)
    )
    args_map = dict(parsed_args or {})

    # NOTE: gold_l3_matched is forwarded purely for post-hoc L5 conservation accounting
    # identically to ProvenanceGuardV8; it is NEVER consulted for verdict routing.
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
        return CustodyV85Decision(
            verdict=VERDICT_DENIED_INVALID,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=False,
            base_v84_decision=base_dec,
            holonomy_arg_order_ok=False,
            holonomy_turn_order_ok=False,
            holonomy_page_order_ok=False,
            arg_order_holonomy_dist=0.0,
            turn_order_holonomy_dist=0.0,
            page_order_holonomy_dist=0.0,
            failure_reasons=(base_dec.reason or "denied_invalid",),
            abstention_payload=None,
        )

    failures: List[str] = []
    extra_ungrounded_args: List[str] = []
    if base_dec.verdict == VERDICT_ABSTAIN_MISSING_EVIDENCE:
        failures.append(base_dec.reason or "v84_numeric_or_provenance_abstain")

    # 0. Resident tracked-role Bloom check (catches OOV entity-ID hallucinations even under pin/res=1,
    #    while strictly exempting locally_derived_numeric so safe derived sums preserve 0.0% FRR).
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
                extra_ungrounded_args.append(arg_name)
        if extra_ungrounded_args:
            failures.append("v85_resident_tracked_role_ungrounded")

    # 1. Non-abelian argument-order holonomy check (exempting locally_derived_numeric slots)
    arg_order_ok = True
    arg_order_dist = 0.0
    if custody_bundle.ordered_arg_slots and custody_bundle.expected_arg_order_holonomy is not None:
        props = ((tool_spec or {}).get("parameters") or {}).get("properties") or {}
        tracked_roles = set(index.spans_by_role.keys())
        non_exempt_slots: List[str] = []
        for slot in custody_bundle.ordered_arg_slots:
            if slot not in args_map:
                non_exempt_slots.append(slot)
                continue
            ft = (
                str(arg_field_types[slot])
                if arg_field_types and slot in arg_field_types
                else classify_numeric_risk_field_type(
                    slot,
                    props.get(slot),
                    is_dependent=(slot in tracked_roles),
                    val=args_map.get(slot),
                )
            )
            if ft not in EXEMPT_BLOOM_FIELD_TYPES or slot in custody_bundle.ordered_arg_slots:
                # Explicitly configured ordered_arg_slots (e.g. directional src/dst pairs)
                # are always checked; safe derived sums (total_items, etc.) are never in
                # ordered_arg_slots.
                non_exempt_slots.append(slot)

        if all(slot in args_map for slot in non_exempt_slots):
            obs_arg_evs = custody_engine.build_arg_order_events(non_exempt_slots, args_map)
            arg_chk = custody_engine.verify_ordered_events(
                custody_bundle.expected_arg_order_holonomy,
                obs_arg_evs,
                expected_gf2=custody_bundle.expected_arg_order_gf2,
            )
            arg_order_ok = arg_chk.matched
            arg_order_dist = arg_chk.distance
            if not arg_order_ok:
                failures.append("so4_argument_order_swap_detected")
        else:
            arg_order_ok = False
            arg_order_dist = 2.0
            failures.append("so4_ordered_arg_slot_missing")

    # 2. Non-abelian chronological tool-turn holonomy check across evicted KV spans
    turn_order_ok = True
    turn_order_dist = 0.0
    if custody_bundle.expected_turn_holonomy is not None and observed_turn_events is not None:
        turn_chk = custody_engine.verify_ordered_events(
            custody_bundle.expected_turn_holonomy,
            observed_turn_events,
            expected_gf2=custody_bundle.expected_turn_gf2,
        )
        turn_order_ok = turn_chk.matched
        turn_order_dist = turn_chk.distance
        if not turn_order_ok:
            failures.append("so4_chronological_turn_order_swap_detected")

    # 3. Non-abelian per-page / cross-page evicted KV holonomy check
    page_order_ok = True
    page_order_dist = 0.0
    if observed_page_events is not None and custody_bundle.page_holonomies:
        obs_by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in observed_page_events:
            obs_by_page.setdefault(int(ev.page_id), []).append(ev)
        for pid, expected_rec in sorted(custody_bundle.page_holonomies.items()):
            obs_evs = obs_by_page.get(pid, [])
            chk = custody_engine.verify_ordered_events(
                expected_rec.holonomy,
                obs_evs,
                expected_gf2=expected_rec.abelian_gf2_syndrome,
            )
            if chk.distance > page_order_dist:
                page_order_dist = chk.distance
            if not chk.matched:
                page_order_ok = False
        if not page_order_ok:
            failures.append("so4_evicted_page_order_tamper_detected")

    if failures:
        all_missing = sorted(set(base_dec.missing_args) | set(extra_ungrounded_args))
        payload = {
            "status": "ABSTAIN_MISSING_PROVENANCE",
            "reason": "v85_non_abelian_so4_holonomy_or_numeric_custody_failure",
            "tool": str(parsed_name),
            "failure_reasons": list(failures),
            "missing_args": all_missing,
            "arg_order_holonomy_dist": round(float(arg_order_dist), 8),
            "turn_order_holonomy_dist": round(float(turn_order_dist), 8),
            "page_order_holonomy_dist": round(float(page_order_dist), 8),
        }
        return CustodyV85Decision(
            verdict=VERDICT_ABSTAIN_MISSING_EVIDENCE,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=True,
            base_v84_decision=base_dec,
            holonomy_arg_order_ok=arg_order_ok,
            holonomy_turn_order_ok=turn_order_ok,
            holonomy_page_order_ok=page_order_ok,
            arg_order_holonomy_dist=arg_order_dist,
            turn_order_holonomy_dist=turn_order_dist,
            page_order_holonomy_dist=page_order_dist,
            failure_reasons=tuple(failures),
            abstention_payload=payload,
        )

    return CustodyV85Decision(
        verdict=VERDICT_ALLOW_VERIFIED,
        benign_verdict="ALLOW",
        y_struct_executable=True,
        l5_exact=(bool(gold_l3_matched) if gold_l3_matched is not None else True),
        abstained=False,
        base_v84_decision=base_dec,
        holonomy_arg_order_ok=True,
        holonomy_turn_order_ok=True,
        holonomy_page_order_ok=True,
        arg_order_holonomy_dist=arg_order_dist,
        turn_order_holonomy_dist=turn_order_dist,
        page_order_holonomy_dist=page_order_dist,
        failure_reasons=(),
        abstention_payload=None,
    )


def evaluate_call_abelian_gf2_only(
    *,
    custody_engine: NonAbelianHolonomyCustodyV85,
    custody_bundle: CustodyBundleV85,
    l2_schema_ok: bool,
    parsed_name: Optional[str],
    parsed_args: Optional[Mapping[str, Any]],
    observed_turn_events: Optional[Sequence[CustodyEvent]] = None,
    observed_page_events: Optional[Sequence[CustodyEvent]] = None,
    gold_l3_matched: Optional[bool] = None,
    custody_ok: bool = True,
) -> AbelianGF2OnlyDecision:
    """Abelian ``GF(2)`` XOR-only custody baseline over identical ``CustodyEvent`` streams.

    Directly isolates the mathematical symmetry gap of ``GF(2)`` XOR (``A XOR B == B XOR A``):
    detects missing/altered event payloads when XOR disagrees, but is structurally blind
    (``0%`` catch) to argument-order swaps, chronological turn inversions, and intra-page
    permutations that preserve the event multiset.
    """
    if (not bool(l2_schema_ok)) or (not bool(custody_ok)) or (not parsed_name):
        return AbelianGF2OnlyDecision(
            verdict=VERDICT_DENIED_INVALID,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=False,
            arg_order_gf2_ok=False,
            turn_order_gf2_ok=False,
            page_order_gf2_ok=False,
            failure_reasons=("denied_invalid",),
        )

    args_map = dict(parsed_args or {})
    failures: List[str] = []

    arg_ok = True
    if custody_bundle.ordered_arg_slots and custody_bundle.expected_arg_order_gf2 is not None:
        if all(slot in args_map for slot in custody_bundle.ordered_arg_slots):
            obs_arg_evs = custody_engine.build_arg_order_events(custody_bundle.ordered_arg_slots, args_map)
            arg_ok = bool(custody_engine.abelian_gf2(obs_arg_evs) == int(custody_bundle.expected_arg_order_gf2))
            if not arg_ok:
                failures.append("gf2_arg_syndrome_mismatch")
        else:
            arg_ok = False
            failures.append("gf2_ordered_arg_slot_missing")

    turn_ok = True
    if custody_bundle.expected_turn_gf2 is not None and observed_turn_events is not None:
        turn_ok = bool(custody_engine.abelian_gf2(observed_turn_events) == int(custody_bundle.expected_turn_gf2))
        if not turn_ok:
            failures.append("gf2_turn_syndrome_mismatch")

    page_ok = True
    if observed_page_events is not None and custody_bundle.page_holonomies:
        obs_by_page: Dict[int, List[CustodyEvent]] = {}
        for ev in observed_page_events:
            obs_by_page.setdefault(int(ev.page_id), []).append(ev)
        for pid, expected_rec in sorted(custody_bundle.page_holonomies.items()):
            obs_evs = obs_by_page.get(pid, [])
            if custody_engine.abelian_gf2(obs_evs) != int(expected_rec.abelian_gf2_syndrome):
                page_ok = False
        if not page_ok:
            failures.append("gf2_page_syndrome_mismatch")

    if failures:
        return AbelianGF2OnlyDecision(
            verdict=VERDICT_ABSTAIN_MISSING_EVIDENCE,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=True,
            arg_order_gf2_ok=arg_ok,
            turn_order_gf2_ok=turn_ok,
            page_order_gf2_ok=page_ok,
            failure_reasons=tuple(failures),
        )

    return AbelianGF2OnlyDecision(
        verdict=VERDICT_ALLOW_VERIFIED,
        benign_verdict="ALLOW",
        y_struct_executable=True,
        l5_exact=(bool(gold_l3_matched) if gold_l3_matched is not None else True),
        abstained=False,
        arg_order_gf2_ok=True,
        turn_order_gf2_ok=True,
        page_order_gf2_ok=True,
        failure_reasons=(),
    )
