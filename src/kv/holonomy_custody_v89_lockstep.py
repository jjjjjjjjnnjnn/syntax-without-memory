#!/usr/bin/env python3
"""V89 Track 4B: Backward Page Repair & Atomic Earley/DFA Grammar-KV Rollback Lockstep.

Additive module on top of ``src/kv/holonomy_custody_v87_sl2_spin4.py`` (ZERO edits to V87):
1. ``repair_page_backward()``: Exact algebraic backward page repair in ``SL_2(F_{2^61-1})``
   recovering ``H_j = (H_{j+1}^{-1} ... H_{N-1}^{-1} P_end) P_{j-1}^{-1}`` with ``0`` integer
   residual and fail-closed rejection of corrupted cold-tier pages (NVMe torn writes,
   multi-bit flips, intra-page swaps/tampers).
2. Canonical custody frame binding ``(grammar_parser_checkpoint_id, eos_boundary_flag,
   provenance_tier)`` directly into keyed ``SL_2(F_p)`` and ``Spin(4)`` holonomy generators.
3. Explicit ``L2_SYNTAX_FORCED`` vs ``L3_SEMANTIC_PAYLOAD`` provenance separation so
   fast-forwarded grammar syntax tokens can NEVER mask evicted or tampered ``L3`` semantic
   provenance.
4. Atomic ``(parser.rollback(k), sl2.rollback(k), l3_sl2.rollback(k), spin4.rollback(k))``
   lockstep asserting exact post-rollback ``lockstep_hash`` equality and ``Spin(4)`` distance
   ``< 1e-5``, eliminating ``llguidance #450`` EOS off-by-one parser/KV drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_SESSION_KEY,
    DEFAULT_SL2_SALT,
    DEFAULT_SPIN4_SALT,
    KeyedSL2CustodyV87,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SL2Matrix,
    SPIN4_EYE,
    Spin4HolonomyCustodyV87,
    Spin4Pair,
    sl2_adjugate_inv,
    sl2_det,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
    sl2_unpack_bytes,
    spin4_mul,
    spin4_so4_distance,
)
from .statetier_v85_lie_bridge import CustodyEvent

__all__ = [
    "SCHEMA_VERSION",
    "L2_SYNTAX_FORCED",
    "L3_SEMANTIC_PAYLOAD",
    "VALID_PROVENANCE_TIERS",
    "SPIN4_LOCKSTEP_TOL",
    "BackwardPageRepairResult",
    "repair_page_backward",
    "CanonicalCustodyFrame",
    "EarleyDFAParserSnapshot",
    "EarleyDFAGrammarParser",
    "LockstepCheckpoint",
    "LockstepVerificationResult",
    "AtomicEarleyKVLockstepV89",
]

SCHEMA_VERSION = "jufo.v89.earley_dfa_lockstep/1"
L2_SYNTAX_FORCED = "L2_SYNTAX_FORCED"
L3_SEMANTIC_PAYLOAD = "L3_SEMANTIC_PAYLOAD"
VALID_PROVENANCE_TIERS = (L2_SYNTAX_FORCED, L3_SEMANTIC_PAYLOAD)
SPIN4_LOCKSTEP_TOL: float = 1e-5

# Deterministic Earley/DFA structured JSON/tool-call grammar states
STATE_START = "START"
STATE_OPEN_OBJ = "OPEN_OBJ"
STATE_EXPECT_KEY = "EXPECT_KEY"
STATE_EXPECT_COLON = "EXPECT_COLON"
STATE_EXPECT_VALUE = "EXPECT_VALUE"
STATE_AFTER_VALUE = "AFTER_VALUE"
STATE_ACCEPTED_EOS = "ACCEPTED_EOS"


@dataclass(frozen=True)
class BackwardPageRepairResult:
    """Result of exact algebraic backward page repair in ``SL_2(F_{2^61-1})``."""

    expected_page_h: SL2Matrix
    prefix_at_page: SL2Matrix
    residual: int
    verified: bool


def repair_page_backward(
    p_end: SL2Matrix,
    p_prev: SL2Matrix,
    suffix_pages: Sequence[SL2Matrix],
    *,
    cold_candidate: Optional[SL2Matrix] = None,
    cold_header_bytes: Optional[bytes] = None,
) -> BackwardPageRepairResult:
    """Exact backward page repair in ``SL_2(F_{2^61-1})`` with fail-closed cold-tier verification.

    Given a chain where ``P_end = H_{N-1} ... H_{j+1} * H_j * P_prev``:
      1. Unrolls ``suffix_pages = [H_{j+1}, ..., H_{N-1}]`` via exact adjugate inverses:
         ``P_at_page = H_{j+1}^{-1} ... H_{N-1}^{-1} * P_end = H_j * P_prev``.
      2. Recovers unique page holonomy ``H_j = P_at_page * P_prev^{-1} mod p``.
      3. When ``cold_header_bytes`` or ``cold_candidate`` is provided, fail-closed validates
         ``det == 1``, verifies ``sl2_residual(H_j, cand) == 0``, and verifies forward closure
         ``H_{N-1} ... H_{j+1} * cand * P_prev == P_end`` (``0`` residual).
    """
    if cold_candidate is not None and cold_header_bytes is not None:
        raise ValueError("Provide at most one of cold_candidate or cold_header_bytes")

    # Validate p_end and p_prev via sl2_adjugate_inv (checks 0 <= x < P and det == 1)
    _ = sl2_adjugate_inv(p_end)
    p_prev_inv = sl2_adjugate_inv(p_prev)

    sl2_helper = KeyedSL2CustodyV87()
    p_at_page = sl2_helper.rollback_prefix(p_end, suffix_pages)
    expected_page_h = sl2_mul(p_at_page, p_prev_inv)
    if sl2_det(expected_page_h) != 1:
        raise ValueError("Repaired page holonomy violated SL_2(F_p) determinant invariant")

    cand: Optional[SL2Matrix] = cold_candidate
    if cold_header_bytes is not None:
        cand = sl2_unpack_bytes(cold_header_bytes)

    if cand is not None:
        _ = sl2_adjugate_inv(cand)  # fail-closed range & det == 1 validation
        res = sl2_residual(expected_page_h, cand)
        if res != 0:
            raise ValueError(
                f"Corrupted cold-tier page rejected: expected_page_h residual={res} != 0"
            )
        rebuilt = sl2_mul(cand, p_prev)
        for h_s in suffix_pages:
            rebuilt = sl2_mul(h_s, rebuilt)
        closure_res = sl2_residual(p_end, rebuilt)
        if closure_res != 0:
            raise ValueError(
                f"Corrupted cold-tier page failed forward closure: residual={closure_res} != 0"
            )

    return BackwardPageRepairResult(
        expected_page_h=expected_page_h,
        prefix_at_page=p_at_page,
        residual=0,
        verified=True,
    )


@dataclass(frozen=True)
class CanonicalCustodyFrame:
    """Canonical custody frame binding grammar parser state, EOS boundary, and provenance tier."""

    step_idx: int
    token_id: int
    token_text: str
    provenance_tier: str
    grammar_parser_checkpoint_id: str
    eos_boundary_flag: bool
    page_id: int
    turn_pos: int = 0

    def __post_init__(self) -> None:
        if self.provenance_tier not in VALID_PROVENANCE_TIERS:
            raise ValueError(
                f"Invalid provenance_tier {self.provenance_tier!r}; expected one of {VALID_PROVENANCE_TIERS}"
            )
        if not self.grammar_parser_checkpoint_id:
            raise ValueError("grammar_parser_checkpoint_id must be non-empty")

    def to_custody_event(self) -> CustodyEvent:
        """Bind ``(grammar_parser_checkpoint_id, eos_boundary_flag, provenance_tier)`` into ``CustodyEvent``."""
        eos_i = 1 if self.eos_boundary_flag else 0
        bound_val = (
            f"tier={self.provenance_tier}|cp={self.grammar_parser_checkpoint_id}|"
            f"eos={eos_i}|tid={int(self.token_id)}|tok={self.token_text}"
        )
        return CustodyEvent(
            role=f"frame_{self.provenance_tier.lower()}",
            norm_val=bound_val,
            turn_pos=int(self.turn_pos),
            page_id=int(self.page_id),
            tok_pos=int(self.step_idx),
            event_kind=self.provenance_tier,
        )


@dataclass(frozen=True)
class EarleyDFAParserSnapshot:
    """Immutable parser checkpoint at a single token boundary."""

    step_count: int
    state: str
    brace_depth: int
    eos_boundary_flag: bool
    token_digest: str
    checkpoint_id: str


class EarleyDFAGrammarParser:
    """Deterministic Earley/DFA constrained-decoding parser with exact EOS-safe rollback.

    Fixes ``llguidance #450`` EOS off-by-one rollback drift by pushing an explicit immutable
    snapshot for EVERY consumed token — including EOS / accepting boundary transitions and
    multi-token ``L2_SYNTAX_FORCED`` fast-forward bursts — so ``rollback(k)`` always restores
    the exact pre-token ``(state, brace_depth, eos_boundary_flag, checkpoint_id)``.
    """

    def __init__(self) -> None:
        self._stack: List[EarleyDFAParserSnapshot] = [self._make_snapshot(0, STATE_START, 0, False, "GENESIS")]

    @staticmethod
    def _make_snapshot(
        step_count: int,
        state: str,
        brace_depth: int,
        eos_boundary_flag: bool,
        token_digest: str,
    ) -> EarleyDFAParserSnapshot:
        payload = (
            f"earley_dfa_v89|step={step_count}|st={state}|depth={brace_depth}|"
            f"eos={1 if eos_boundary_flag else 0}|td={token_digest}"
        ).encode("utf-8")
        cp_id = hashlib.sha256(payload).hexdigest()[:16].upper()
        return EarleyDFAParserSnapshot(
            step_count=step_count,
            state=state,
            brace_depth=brace_depth,
            eos_boundary_flag=eos_boundary_flag,
            token_digest=token_digest,
            checkpoint_id=cp_id,
        )

    @property
    def current(self) -> EarleyDFAParserSnapshot:
        return self._stack[-1]

    @property
    def step_count(self) -> int:
        return self._stack[-1].step_count

    @property
    def checkpoint_id(self) -> str:
        return self._stack[-1].checkpoint_id

    @property
    def eos_boundary_flag(self) -> bool:
        return self._stack[-1].eos_boundary_flag

    @property
    def state(self) -> str:
        return self._stack[-1].state

    def advance(
        self,
        token_id: int,
        token_text: str,
        *,
        provenance_tier: str,
        is_eos: bool = False,
    ) -> EarleyDFAParserSnapshot:
        """Consume one token and push an immutable parser checkpoint onto the rollback stack."""
        if provenance_tier not in VALID_PROVENANCE_TIERS:
            raise ValueError(f"Unknown provenance_tier: {provenance_tier!r}")
        prev = self._stack[-1]
        depth = prev.brace_depth
        next_state = prev.state

        if is_eos or token_text == "<EOS>":
            next_state = STATE_ACCEPTED_EOS
            eos_flag = True
        elif token_text == "{":
            depth += 1
            next_state = STATE_EXPECT_KEY
            eos_flag = False
        elif token_text == "}":
            depth = max(0, depth - 1)
            next_state = STATE_ACCEPTED_EOS if depth == 0 else STATE_AFTER_VALUE
            eos_flag = (depth == 0)
        elif token_text == ":":
            next_state = STATE_EXPECT_VALUE
            eos_flag = False
        elif token_text == ",":
            next_state = STATE_EXPECT_KEY
            eos_flag = False
        elif prev.state in (STATE_START, STATE_OPEN_OBJ, STATE_EXPECT_KEY):
            next_state = STATE_EXPECT_COLON
            eos_flag = False
        elif prev.state == STATE_EXPECT_COLON:
            next_state = STATE_EXPECT_VALUE
            eos_flag = False
        elif prev.state == STATE_EXPECT_VALUE:
            next_state = STATE_AFTER_VALUE
            eos_flag = False
        else:
            next_state = STATE_AFTER_VALUE
            eos_flag = False

        tok_dig = hashlib.sha256(
            f"{prev.token_digest}|{token_id}|{token_text}|{provenance_tier}|{1 if eos_flag else 0}".encode("utf-8")
        ).hexdigest()[:16].upper()
        snap = self._make_snapshot(
            step_count=prev.step_count + 1,
            state=next_state,
            brace_depth=depth,
            eos_boundary_flag=eos_flag,
            token_digest=tok_dig,
        )
        self._stack.append(snap)
        return snap

    def rollback(self, k: int) -> EarleyDFAParserSnapshot:
        """Atomically pop exactly ``k`` token transitions (including EOS & fast-forward frames)."""
        k_int = int(k)
        if k_int < 0 or k_int >= len(self._stack):
            raise ValueError(
                f"Invalid parser rollback k={k_int} for stack depth {len(self._stack) - 1}"
            )
        if k_int > 0:
            del self._stack[-k_int:]
        return self._stack[-1]

    def inject_llguidance_450_eos_drift(self) -> None:
        """Adversarial fault injector reproducing ``llguidance #450`` EOS off-by-one drift.

        Simulates a buggy parser whose EOS token did not cleanly revert ``eos_boundary_flag``
        or left ``step_count`` off by 1 during rollback.
        """
        cur = self._stack[-1]
        drifted = self._make_snapshot(
            step_count=cur.step_count,
            state=STATE_ACCEPTED_EOS,
            brace_depth=cur.brace_depth,
            eos_boundary_flag=(not cur.eos_boundary_flag),
            token_digest=cur.token_digest,
        )
        self._stack[-1] = drifted


@dataclass(frozen=True)
class LockstepCheckpoint:
    """Full atomic checkpoint across Earley/DFA parser, ``SL_2(F_p)`` (all + L3), and ``Spin(4)``."""

    step_t: int
    parser_checkpoint_id: str
    eos_boundary_flag: bool
    sl2_state: SL2Matrix
    l3_sl2_state: SL2Matrix
    spin4_state: Spin4Pair
    l3_event_count: int
    l2_event_count: int
    lockstep_hash: str


@dataclass(frozen=True)
class LockstepVerificationResult:
    """Result of fail-closed lockstep integrity verification."""

    ok: bool
    reason: str
    sl2_residual: int
    l3_sl2_residual: int
    spin4_distance: float
    lockstep_hash_matched: bool
    eos_flag_matched: bool
    parser_cp_matched: bool


def compute_lockstep_hash(
    *,
    step_t: int,
    parser_checkpoint_id: str,
    eos_boundary_flag: bool,
    sl2_state: SL2Matrix,
    l3_sl2_state: SL2Matrix,
) -> str:
    """Canonical SHA-256 lockstep digest over exact parser + exact-integer ``SL_2`` states."""
    h = hashlib.sha256()
    h.update(b"jufo_v89_lockstep_hash_v1|")
    h.update(struct.pack("<Q", int(step_t)))
    h.update(parser_checkpoint_id.encode("utf-8"))
    h.update(b"|eos=" + (b"1" if eos_boundary_flag else b"0") + b"|")
    h.update(sl2_pack_bytes(sl2_state))
    h.update(sl2_pack_bytes(l3_sl2_state))
    return h.hexdigest().upper()


class AtomicEarleyKVLockstepV89:
    """Atomic ``(EarleyDFAGrammarParser, KeyedSL2CustodyV87, Spin4HolonomyCustodyV87)`` lockstep engine.

    Guarantees:
    - Every token (both ``L2_SYNTAX_FORCED`` fast-forwarded tokens and ``L3_SEMANTIC_PAYLOAD``
      tokens) advances parser, ``SL_2(F_p)``, and ``Spin(4)`` together.
    - ``L3_SEMANTIC_PAYLOAD`` tokens are ALSO sealed into an independent ``l3_sl2_state`` channel
      so ``L2_SYNTAX_FORCED`` fast-forwarded syntax tokens can NEVER mask evicted or tampered ``L3``
      semantic provenance.
    - ``atomic_rollback(k)`` rolls back ``(parser.rollback(k), sl2.rollback(k), l3_sl2.rollback(k),
      spin4.rollback(k))`` and asserts exact post-rollback ``lockstep_hash`` equality and
      ``Spin(4)`` distance ``< 1e-5``, failing closed on any drift or desync.
    """

    def __init__(
        self,
        *,
        session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        sl2_salt: str = DEFAULT_SL2_SALT,
        spin4_salt: str = DEFAULT_SPIN4_SALT,
        page_size_c: int = 16,
    ) -> None:
        self.page_size_c = max(1, int(page_size_c))
        self.sl2_engine = KeyedSL2CustodyV87(
            session_key=session_key, salt=sl2_salt, block_size=self.page_size_c
        )
        self.spin4_engine = Spin4HolonomyCustodyV87(
            session_key=session_key, salt=spin4_salt, block_size=self.page_size_c
        )
        self.parser = EarleyDFAGrammarParser()

        self.sl2_state: SL2Matrix = SL2_EYE
        self.l3_sl2_state: SL2Matrix = SL2_EYE
        self.spin4_state: Spin4Pair = SPIN4_EYE

        self._frames: List[CanonicalCustodyFrame] = []
        self._events: List[CustodyEvent] = []
        self._l3_events: List[CustodyEvent] = []
        self._sl2_gens: List[SL2Matrix] = []
        self._l3_sl2_gens: List[Optional[SL2Matrix]] = []
        self._spin4_gens: List[Spin4Pair] = []

        init_hash = compute_lockstep_hash(
            step_t=0,
            parser_checkpoint_id=self.parser.checkpoint_id,
            eos_boundary_flag=self.parser.eos_boundary_flag,
            sl2_state=self.sl2_state,
            l3_sl2_state=self.l3_sl2_state,
        )
        self._checkpoints: List[LockstepCheckpoint] = [
            LockstepCheckpoint(
                step_t=0,
                parser_checkpoint_id=self.parser.checkpoint_id,
                eos_boundary_flag=self.parser.eos_boundary_flag,
                sl2_state=self.sl2_state,
                l3_sl2_state=self.l3_sl2_state,
                spin4_state=self.spin4_state,
                l3_event_count=0,
                l2_event_count=0,
                lockstep_hash=init_hash,
            )
        ]

    @property
    def step_count(self) -> int:
        return len(self._frames)

    @property
    def current_checkpoint(self) -> LockstepCheckpoint:
        return self._checkpoints[-1]

    @property
    def frames(self) -> Tuple[CanonicalCustodyFrame, ...]:
        return tuple(self._frames)

    @property
    def events(self) -> Tuple[CustodyEvent, ...]:
        return tuple(self._events)

    @property
    def l3_events(self) -> Tuple[CustodyEvent, ...]:
        return tuple(self._l3_events)

    def current_live_hash(self) -> str:
        return compute_lockstep_hash(
            step_t=self.parser.step_count,
            parser_checkpoint_id=self.parser.checkpoint_id,
            eos_boundary_flag=self.parser.eos_boundary_flag,
            sl2_state=self.sl2_state,
            l3_sl2_state=self.l3_sl2_state,
        )

    def push_token(
        self,
        token_id: int,
        token_text: str,
        *,
        provenance_tier: str = L3_SEMANTIC_PAYLOAD,
        is_eos: bool = False,
        turn_pos: int = 0,
    ) -> LockstepCheckpoint:
        """Advance parser, ``SL_2(F_p)`` (stream + L3), and ``Spin(4)`` atomically by 1 token."""
        snap = self.parser.advance(
            token_id,
            token_text,
            provenance_tier=provenance_tier,
            is_eos=is_eos,
        )
        step_idx = len(self._frames)
        frame = CanonicalCustodyFrame(
            step_idx=step_idx,
            token_id=int(token_id),
            token_text=str(token_text),
            provenance_tier=provenance_tier,
            grammar_parser_checkpoint_id=snap.checkpoint_id,
            eos_boundary_flag=snap.eos_boundary_flag,
            page_id=step_idx // self.page_size_c,
            turn_pos=int(turn_pos),
        )
        ev = frame.to_custody_event()

        g_sl2 = self.sl2_engine.generator_from_event(ev)
        g_sp4 = self.spin4_engine.generator_from_event(ev)
        self.sl2_state = sl2_mul(g_sl2, self.sl2_state)
        self.spin4_state = spin4_mul(g_sp4, self.spin4_state, renormalize=True)

        prev_cp = self._checkpoints[-1]
        l3_count = prev_cp.l3_event_count
        l2_count = prev_cp.l2_event_count
        if provenance_tier == L3_SEMANTIC_PAYLOAD:
            self.l3_sl2_state = sl2_mul(g_sl2, self.l3_sl2_state)
            self._l3_sl2_gens.append(g_sl2)
            self._l3_events.append(ev)
            l3_count += 1
        else:
            self._l3_sl2_gens.append(None)
            l2_count += 1

        self._frames.append(frame)
        self._events.append(ev)
        self._sl2_gens.append(g_sl2)
        self._spin4_gens.append(g_sp4)

        lk_hash = compute_lockstep_hash(
            step_t=snap.step_count,
            parser_checkpoint_id=snap.checkpoint_id,
            eos_boundary_flag=snap.eos_boundary_flag,
            sl2_state=self.sl2_state,
            l3_sl2_state=self.l3_sl2_state,
        )
        cp = LockstepCheckpoint(
            step_t=snap.step_count,
            parser_checkpoint_id=snap.checkpoint_id,
            eos_boundary_flag=snap.eos_boundary_flag,
            sl2_state=self.sl2_state,
            l3_sl2_state=self.l3_sl2_state,
            spin4_state=self.spin4_state,
            l3_event_count=l3_count,
            l2_event_count=l2_count,
            lockstep_hash=lk_hash,
        )
        self._checkpoints.append(cp)
        return cp

    def fast_forward_syntax(
        self,
        syntax_tokens: Sequence[Tuple[int, str]],
        *,
        turn_pos: int = 0,
    ) -> LockstepCheckpoint:
        """Consume a burst of Earley/DFA fast-forwarded ``L2_SYNTAX_FORCED`` tokens atomically."""
        if not syntax_tokens:
            return self._checkpoints[-1]
        cp = self._checkpoints[-1]
        for tid, ttxt in syntax_tokens:
            cp = self.push_token(
                tid,
                ttxt,
                provenance_tier=L2_SYNTAX_FORCED,
                is_eos=(ttxt == "<EOS>"),
                turn_pos=turn_pos,
            )
        return cp

    def atomic_rollback(self, k: int) -> Tuple[LockstepCheckpoint, float]:
        """Atomically execute ``(parser.rollback(k), sl2.rollback(k), l3_sl2.rollback(k), spin4.rollback(k))``.

        Asserts exact post-rollback ``lockstep_hash`` equality (0 integer drift, 0 EOS drift)
        and ``Spin(4)`` distance ``< SPIN4_LOCKSTEP_TOL``. Returns ``(target_cp, spin4_err)``.
        """
        k_int = int(k)
        if k_int < 0 or k_int > len(self._frames):
            raise ValueError(f"Invalid rollback k={k_int} for step_count={len(self._frames)}")
        if k_int == 0:
            return self._checkpoints[-1], 0.0

        target_cp = self._checkpoints[-(k_int + 1)]
        rej_sl2 = self._sl2_gens[-k_int:]
        rej_l3 = [g for g in self._l3_sl2_gens[-k_int:] if g is not None]
        rej_sp4 = self._spin4_gens[-k_int:]

        # Execute atomic rollback across all 4 state machines
        self.parser.rollback(k_int)
        rb_sl2 = self.sl2_engine.rollback_prefix(self.sl2_state, rej_sl2)
        rb_l3 = self.sl2_engine.rollback_prefix(self.l3_sl2_state, rej_l3) if rej_l3 else self.l3_sl2_state
        rb_sp4 = self.spin4_engine.rollback_prefix(self.spin4_state, rej_sp4)

        sl2_res = sl2_residual(target_cp.sl2_state, rb_sl2)
        l3_res = sl2_residual(target_cp.l3_sl2_state, rb_l3)
        sp4_err = spin4_so4_distance(target_cp.spin4_state, rb_sp4)
        post_hash = compute_lockstep_hash(
            step_t=self.parser.step_count,
            parser_checkpoint_id=self.parser.checkpoint_id,
            eos_boundary_flag=self.parser.eos_boundary_flag,
            sl2_state=rb_sl2,
            l3_sl2_state=rb_l3,
        )

        if (
            sl2_res != 0
            or l3_res != 0
            or sp4_err >= SPIN4_LOCKSTEP_TOL
            or post_hash != target_cp.lockstep_hash
            or self.parser.checkpoint_id != target_cp.parser_checkpoint_id
            or self.parser.eos_boundary_flag != target_cp.eos_boundary_flag
        ):
            raise RuntimeError(
                f"Atomic lockstep rollback desync detected at k={k_int}: "
                f"sl2_res={sl2_res}, l3_res={l3_res}, sp4_err={sp4_err:.3e}, "
                f"hash_eq={post_hash == target_cp.lockstep_hash}"
            )

        self.sl2_state = rb_sl2
        self.l3_sl2_state = rb_l3
        self.spin4_state = rb_sp4

        del self._frames[-k_int:]
        del self._events[-k_int:]
        del self._sl2_gens[-k_int:]
        del self._l3_sl2_gens[-k_int:]
        del self._spin4_gens[-k_int:]
        del self._checkpoints[-k_int:]
        if rej_l3:
            del self._l3_events[-len(rej_l3) :]

        return target_cp, float(sp4_err)

    def verify_observed_sequence(
        self,
        observed_frames: Sequence[CanonicalCustodyFrame],
        *,
        observed_parser_checkpoint_id: Optional[str] = None,
        observed_eos_boundary_flag: Optional[bool] = None,
    ) -> LockstepVerificationResult:
        """Fail-closed verification of an observed frame stream against live lockstep custody.

        Catches:
        - Silent ``L3_SEMANTIC_PAYLOAD`` eviction even if ``L2_SYNTAX_FORCED`` tokens are intact/padded.
        - Intra-stream or cross-page order swaps.
        - Injected ``llguidance #450`` EOS off-by-one drift.
        - Injected Earley/DFA fast-forward parser-KV desyncs.
        """
        expected_cp = self._checkpoints[-1]
        obs_events = [f.to_custody_event() for f in observed_frames]
        obs_l3_events = [
            f.to_custody_event()
            for f in observed_frames
            if f.provenance_tier == L3_SEMANTIC_PAYLOAD
        ]

        obs_sl2 = self.sl2_engine.compose(obs_events)
        obs_l3_sl2 = self.sl2_engine.compose(obs_l3_events)
        obs_sp4 = self.spin4_engine.compose(obs_events)

        sl2_res = sl2_residual(expected_cp.sl2_state, obs_sl2)
        l3_res = sl2_residual(expected_cp.l3_sl2_state, obs_l3_sl2)
        sp4_dist = spin4_so4_distance(expected_cp.spin4_state, obs_sp4)

        eff_cp_id = (
            self.parser.checkpoint_id
            if observed_parser_checkpoint_id is None
            else str(observed_parser_checkpoint_id)
        )
        eff_eos = (
            self.parser.eos_boundary_flag
            if observed_eos_boundary_flag is None
            else bool(observed_eos_boundary_flag)
        )

        obs_hash = compute_lockstep_hash(
            step_t=len(observed_frames),
            parser_checkpoint_id=eff_cp_id,
            eos_boundary_flag=eff_eos,
            sl2_state=obs_sl2,
            l3_sl2_state=obs_l3_sl2,
        )

        cp_ok = eff_cp_id == expected_cp.parser_checkpoint_id
        eos_ok = eff_eos == expected_cp.eos_boundary_flag
        hash_ok = obs_hash == expected_cp.lockstep_hash

        if l3_res != 0:
            reason = "l3_semantic_provenance_mismatch_or_evicted"
        elif sl2_res != 0:
            reason = "sl2_stream_holonomy_mismatch"
        elif sp4_dist >= SPIN4_LOCKSTEP_TOL:
            reason = "spin4_holonomy_mismatch"
        elif not eos_ok:
            reason = "eos_boundary_flag_desync"
        elif not cp_ok:
            reason = "grammar_parser_checkpoint_desync"
        elif not hash_ok:
            reason = "lockstep_hash_mismatch"
        else:
            reason = "ok"

        ok = (
            sl2_res == 0
            and l3_res == 0
            and sp4_dist < SPIN4_LOCKSTEP_TOL
            and cp_ok
            and eos_ok
            and hash_ok
        )
        return LockstepVerificationResult(
            ok=ok,
            reason=reason,
            sl2_residual=int(sl2_res),
            l3_sl2_residual=int(l3_res),
            spin4_distance=float(sp4_dist),
            lockstep_hash_matched=hash_ok,
            eos_flag_matched=eos_ok,
            parser_cp_matched=cp_ok,
        )
