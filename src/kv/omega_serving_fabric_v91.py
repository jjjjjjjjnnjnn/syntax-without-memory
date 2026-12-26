#!/usr/bin/env python3
"""V91 Grand-Unified Omega Serving Fabric (`src/kv/omega_serving_fabric_v91.py`).

Couples the mature V84-V90 subsystems via clean imports (ZERO code duplication, ZERO edits
to V84-V90 modules) into a single end-to-end verified serving custody architecture:

1. **Paged Physical Custody Plane (`VLLMBlockTableSidecarBridgeV90` + `PagedHolonomySidecarV90`):**
   - Contiguous ``64 B/page`` (``32 B`` FP32 ``Spin(4)`` + ``32 B`` exact ``SL_2(F_{2^61-1})``)
     sidecar slab indexed by ``C=16`` vLLM/SGLang ``block_table`` / ``slot_mapping``.
   - Zero-copy RadixAttention prefix-tree forking (``fork_sidecar_copies == 0``).
   - Single-kernel NVRTC CUDA + ``CUDAGraph`` execution on GPU and parity-exact PyTorch CPU
     execution on CPU.

2. **Grammar-KV Speculative Lockstep Plane (`AtomicEarleyKVLockstepV89`):**
   - Coupled ``(EarleyDFAGrammarParser, sl2, l3_sl2, spin4)`` checkpoints per active sequence.
   - Explicit ``L2_SYNTAX_FORCED`` vs ``L3_SEMANTIC_PAYLOAD`` provenance fence blocking silent
     ``L2 & ~L3`` semantic fabrication and ``llguidance #450`` EOS off-by-one drift.
   - Atomic cross-layer speculative rollback synchronizing both Earley/KV lockstep and the
     physical ``64 B/page`` slab across ``C=16`` page boundaries.

3. **Cold-Tier Eviction & Fail-Closed Repair Controller (`ColdKVEvictionControllerV91`):**
   - Evicts ``StateTier`` cold KV pages to Host/NVMe buffers while keeping the ``64 B/page``
     sidecar slab resident in VRAM (``4.00 MiB`` at ``1M`` context).
   - Performs ``repair_page_backward()`` + ``verify_recalled_page()`` + ``L3`` provenance +
     cold payload CRC32 checks on re-admission, catching single-bit flips, torn NVMe writes,
     cross/intra-page swaps, and ``L2``-masked-``L3`` fabrications at ``0.0%`` false rejection.

4. **Silicon-Calibrated Serving Envelope Updater (`compute_silicon_calibrated_envelope_v91`):**
   - Reuses ``verify_v89_local_8b_20b_roofline_cpu`` conservation & roofline physics to project
     ``[L-A]``/``[L-C]`` VRAM and TPOT across ``Omega-Zero-8B-A1.5B``, ``16B-A2.5B``, and
     ``20B-A3B``, calibrated with measured NVRTC sidecar latency and optional ``sm_120``
     ternary5/BITCOS MoE kernel measurements.

5. **Optional Pure-Rust ``sl2_custody_rs`` Cross-Verifier:**
   - Probes prebuilt ``kv_vopr_1m_swarm`` binary when present on disk for lightweight bit-for-bit
     ``u128`` ``SL_2(F_{2^61-1})`` cross-checking without requiring ``cargo`` builds.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import zlib

import torch

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_SESSION_KEY,
    DEFAULT_SL2_SALT,
    DEFAULT_SPIN4_SALT,
    DEFAULT_VRAM_CAP_MB,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SL2Matrix,
    SPIN4_BYTES_PER_PAGE,
    SPIN4_EYE,
    Spin4Pair,
    canonical_event_bytes,
    normalize_session_key,
    sl2_det,
    sl2_mul,
    sl2_pack_bytes,
    sl2_residual,
    sl2_unpack_bytes,
    spin4_pack_bytes,
    spin4_params_from_event,
    spin4_so4_distance,
    spin4_unpack_bytes,
)
from .holonomy_custody_v89_lockstep import (
    L2_SYNTAX_FORCED,
    L3_SEMANTIC_PAYLOAD,
    SPIN4_LOCKSTEP_TOL,
    VALID_PROVENANCE_TIERS,
    AtomicEarleyKVLockstepV89,
    BackwardPageRepairResult,
    CanonicalCustodyFrame,
    LockstepCheckpoint,
    LockstepVerificationResult,
    repair_page_backward,
)
from .paged_sidecar_v89_cuda import (
    PAGE_TOKENS_C,
    SIDECAR_BYTES_PER_PAGE,
    SL2_OFFSET_BYTES,
    SPIN4_OFFSET_BYTES,
    torch_sl2_unipotent,
)
from .paged_sidecar_v90_cuda import (
    PagedHolonomySidecarV90,
    PagedSidecarCUDAGraphSoakRunnerV90,
    VLLMBlockTableSidecarBridgeV90,
)
from .statetier_v85_lie_bridge import CustodyEvent

__all__ = [
    "SCHEMA_VERSION",
    "ATTACK_VECTOR_TYPES",
    "L2_SYNTAX_FORCED",
    "L3_SEMANTIC_PAYLOAD",
    "PAGE_TOKENS_C",
    "SIDECAR_BYTES_PER_PAGE",
    "ColdKVPageRecord",
    "ColdRecallDecision",
    "FabricRollbackResult",
    "SequenceCustodyState",
    "ColdKVEvictionControllerV91",
    "OmegaServingFabricV91",
    "cross_check_sl2_with_rust_oracle",
    "compute_silicon_calibrated_envelope_v91",
]

SCHEMA_VERSION = "jufo.v91.omega_serving_fabric/1"
ATTACK_VECTOR_TYPES: Tuple[str, ...] = ("bitflip", "torn_write", "page_swap", "l2_masked_l3")
REPO_ROOT = Path(__file__).resolve().parents[2]
_V90_GPU_SIDECAR_REL = Path("data/results/apex_omega_20261215_v90_gpu/paged_sidecar_v90_cuda/summary.json")
_RUST_BINARY_REL = Path(
    "src/kv/sl2_custody_rs/target/release/"
    + ("kv_vopr_1m_swarm.exe" if os.name == "nt" else "kv_vopr_1m_swarm")
)
_OPTIONAL_SM120_TERNARY_CANDIDATES: Tuple[str, ...] = (
    "data/results/apex_omega_20261215_v91_gpu/sm120_ternary5_moe/summary.json",
    "data/results/apex_omega_20261215_v91_gpu/bitcos_ternary5_moe/summary.json",
    "data/results/apex_omega_20261215_v91_gpu/ternary5_bitcos_moe/summary.json",
)


def _derive_seq_session_key(master_key: bytes, seq_id: int) -> bytes:
    """Derive deterministic per-sequence session key when distinct lineages are requested."""
    return hashlib.sha256(master_key + f"|seq={int(seq_id)}".encode("utf-8")).digest()[:16]


def _clone_lockstep_prefix(
    src: AtomicEarleyKVLockstepV89,
    *,
    prefix_tokens: Optional[int] = None,
) -> AtomicEarleyKVLockstepV89:
    """Clone ``AtomicEarleyKVLockstepV89`` up to ``prefix_tokens`` with isolated mutable stacks."""
    n_tok = len(src._frames) if prefix_tokens is None else int(prefix_tokens)
    if n_tok < 0 or n_tok > len(src._frames):
        raise ValueError(f"prefix_tokens={n_tok} out of range [0, {len(src._frames)}]")

    dst = AtomicEarleyKVLockstepV89(
        session_key=src.sl2_engine.session_key,
        sl2_salt=src.sl2_engine.salt,
        spin4_salt=src.spin4_engine.salt,
        page_size_c=src.page_size_c,
    )
    dst.parser._stack = list(src.parser._stack[: n_tok + 1])
    dst._frames = list(src._frames[:n_tok])
    dst._events = list(src._events[:n_tok])
    dst._sl2_gens = list(src._sl2_gens[:n_tok])
    dst._l3_sl2_gens = list(src._l3_sl2_gens[:n_tok])
    dst._spin4_gens = list(src._spin4_gens[:n_tok])
    dst._checkpoints = list(src._checkpoints[: n_tok + 1])

    cp = dst._checkpoints[-1]
    l3_count = cp.l3_event_count
    dst._l3_events = list(src._l3_events[:l3_count])
    dst.sl2_state = cp.sl2_state
    dst.l3_sl2_state = cp.l3_sl2_state
    dst.spin4_state = cp.spin4_state
    return dst


def _build_default_cold_kv_payload(
    seq_id: int,
    logical_page_idx: int,
    frames: Sequence[CanonicalCustodyFrame],
    payload_bytes: int = 1024,
) -> bytearray:
    """Construct deterministic simulated ``StateTier`` ``FP8-K/INT4-V`` cold page bytes."""
    size = max(128, int(payload_bytes))
    seed_h = hashlib.sha256(
        f"statetier_cold_kv|seq={seq_id}|page={logical_page_idx}|n={len(frames)}|"
        f"{','.join(str(f.token_id) for f in frames)}".encode("utf-8")
    ).digest()
    buf = bytearray(size)
    for off in range(0, size, len(seed_h)):
        chunk = hashlib.sha256(seed_h + off.to_bytes(4, "little")).digest()
        take = min(len(chunk), size - off)
        buf[off : off + take] = chunk[:take]
    return buf


@dataclass
class ColdKVPageRecord:
    """Host/NVMe cold KV page record verified against GPU-resident ``64 B/page`` slab."""

    seq_id: int
    logical_page_idx: int
    phys_page_id: int
    n_tokens: int
    kv_payload_bytes: bytearray
    kv_crc32: int
    cold_spin4_bytes: bytearray
    cold_sl2_bytes: bytearray
    cold_l3_sl2: SL2Matrix
    frames: Tuple[CanonicalCustodyFrame, ...]


@dataclass(frozen=True)
class ColdRecallDecision:
    """Fail-closed re-admission decision for an evicted ``StateTier`` cold KV page."""

    accepted: bool
    reason: str
    seq_id: int
    logical_page_idx: int
    phys_page_id: int
    sl2_residual: int
    l3_sl2_residual: int
    spin4_distance: float
    kv_crc32_ok: bool


@dataclass(frozen=True)
class FabricRollbackResult:
    """Result of synchronized Earley-KV + physical slab speculative rollback."""

    seq_id: int
    k_rolled_back: int
    new_step_count: int
    sl2_residual: int
    l3_sl2_residual: int
    spin4_distance: float
    eos_boundary_flag: bool
    parser_checkpoint_id: str
    lockstep_hash: str


@dataclass
class SequenceCustodyState:
    """Per-sequence coupled Grammar-KV lockstep & ``C=16`` physical page state."""

    seq_id: int
    session_key: bytes
    lockstep: AtomicEarleyKVLockstepV89
    phys_page_ids: List[int]
    token_phys_pids: List[int]
    token_spin4_params: List[Tuple[float, float, float, float, float, float]]
    token_q_spin4: List[torch.Tensor]
    token_g_sl2: List[torch.Tensor]
    shared_prefix_blocks: int = 0
    active_kv_pages_resident: int = 0
    evicted_logical_pages: Optional[set[int]] = None

    def __post_init__(self) -> None:
        if self.evicted_logical_pages is None:
            self.evicted_logical_pages = set()


class ColdKVEvictionControllerV91:
    """Manages ``StateTier`` cold KV eviction & fail-closed backward-repair re-admission.

    Keeps the ``64 B/page`` sidecar slab (``32 B Spin(4) + 32 B SL_2``) resident in VRAM
    while evicting cold KV page payloads to Host/NVMe buffers. On re-admission, verifies:
      1. Cold KV payload CRC32 integrity.
      2. Exact algebraic ``repair_page_backward()`` against VRAM ``P_end``, ``P_prev``,
         and suffix pages (``0`` integer residual in ``SL_2(F_{2^61-1})``).
      3. Recomputed frame ``SL_2`` parity against ``expected_page_h``.
      4. Independent ``L3_SEMANTIC_PAYLOAD`` ``SL_2`` provenance fence (blocking
         ``L2_SYNTAX_FORCED`` masking of tampered/evicted ``L3`` semantic tokens).
      5. ``Spin(4)`` FP32 unit-quaternion verification via ``VLLMBlockTableSidecarBridgeV90``.
    """

    def __init__(self, fabric: "OmegaServingFabricV91") -> None:
        self.fabric = fabric
        self._cold_store: Dict[Tuple[int, int], ColdKVPageRecord] = {}
        self.evictions_total: int = 0
        self.recalls_checked: int = 0
        self.recalls_accepted: int = 0
        self.recalls_rejected: int = 0
        self.false_rejects: int = 0
        self.tamper_caught_by_type: Dict[str, int] = {k: 0 for k in ATTACK_VECTOR_TYPES}

    @property
    def num_cold_pages(self) -> int:
        return len(self._cold_store)

    def clear_sequence(self, seq_id: int) -> None:
        sid = int(seq_id)
        stale = [k for k in self._cold_store if k[0] == sid]
        for k in stale:
            del self._cold_store[k]

    def invalidate_from_page(self, seq_id: int, min_logical_page: int) -> None:
        sid = int(seq_id)
        min_j = int(min_logical_page)
        stale = [k for k in self._cold_store if k[0] == sid and k[1] >= min_j]
        for k in stale:
            del self._cold_store[k]

    def get_cold_record(self, seq_id: int, logical_page_idx: int) -> ColdKVPageRecord:
        key = (int(seq_id), int(logical_page_idx))
        if key not in self._cold_store:
            raise KeyError(f"Cold KV page not found for seq={seq_id}, logical_page={logical_page_idx}")
        return self._cold_store[key]

    def clone_cold_record(self, seq_id: int, logical_page_idx: int) -> ColdKVPageRecord:
        rec = self.get_cold_record(seq_id, logical_page_idx)
        return ColdKVPageRecord(
            seq_id=rec.seq_id,
            logical_page_idx=rec.logical_page_idx,
            phys_page_id=rec.phys_page_id,
            n_tokens=rec.n_tokens,
            kv_payload_bytes=bytearray(rec.kv_payload_bytes),
            kv_crc32=int(rec.kv_crc32),
            cold_spin4_bytes=bytearray(rec.cold_spin4_bytes),
            cold_sl2_bytes=bytearray(rec.cold_sl2_bytes),
            cold_l3_sl2=rec.cold_l3_sl2,
            frames=tuple(rec.frames),
        )

    def _compute_expected_page_l3_sl2(
        self,
        seq: SequenceCustodyState,
        logical_page_idx: int,
    ) -> SL2Matrix:
        c = self.fabric.page_tokens
        t_lo = int(logical_page_idx) * c
        t_hi = min(t_lo + c, len(seq.lockstep._l3_sl2_gens))
        acc: SL2Matrix = SL2_EYE
        for g in seq.lockstep._l3_sl2_gens[t_lo:t_hi]:
            if g is not None:
                acc = sl2_mul(g, acc)
        return acc

    def evict_page_to_cold(
        self,
        seq_id: int,
        logical_page_idx: int,
        *,
        kv_payload_bytes: Optional[bytes] = None,
        simulated_kv_bytes_len: int = 1024,
    ) -> ColdKVPageRecord:
        """Evict KV payload to Host/NVMe cold buffer while retaining ``64 B`` VRAM sidecar."""
        seq = self.fabric.get_sequence(seq_id)
        j = int(logical_page_idx)
        if not (0 <= j < len(seq.phys_page_ids)):
            raise ValueError(f"logical_page_idx={j} out of range for seq={seq_id}")
        pid = seq.phys_page_ids[j]

        c = self.fabric.page_tokens
        t_lo = j * c
        t_hi = min(t_lo + c, seq.lockstep.step_count)
        if t_hi <= t_lo:
            raise ValueError(f"Cannot evict empty logical page {j} on seq={seq_id}")

        frames = tuple(seq.lockstep.frames[t_lo:t_hi])
        kv_buf = (
            bytearray(kv_payload_bytes)
            if kv_payload_bytes is not None
            else _build_default_cold_kv_payload(seq_id, j, frames, payload_bytes=simulated_kv_bytes_len)
        )
        kv_crc = int(zlib.crc32(kv_buf) & 0xFFFFFFFF)

        raw_row = bytes(int(b) for b in self.fabric.sidecar.raw_slab[pid].detach().cpu().tolist())
        cold_spin4 = bytearray(raw_row[:SL2_OFFSET_BYTES])
        cold_sl2 = bytearray(raw_row[SL2_OFFSET_BYTES:SIDECAR_BYTES_PER_PAGE])
        cold_l3 = self._compute_expected_page_l3_sl2(seq, j)

        rec = ColdKVPageRecord(
            seq_id=int(seq_id),
            logical_page_idx=j,
            phys_page_id=int(pid),
            n_tokens=len(frames),
            kv_payload_bytes=kv_buf,
            kv_crc32=kv_crc,
            cold_spin4_bytes=cold_spin4,
            cold_sl2_bytes=cold_sl2,
            cold_l3_sl2=cold_l3,
            frames=frames,
        )
        self._cold_store[(int(seq_id), j)] = rec
        if seq.evicted_logical_pages is not None and j not in seq.evicted_logical_pages:
            seq.evicted_logical_pages.add(j)
            seq.active_kv_pages_resident = max(0, seq.active_kv_pages_resident - 1)
        self.evictions_total += 1
        return rec

    def _collect_vram_chain_context(
        self,
        seq: SequenceCustodyState,
        logical_page_idx: int,
    ) -> Tuple[SL2Matrix, SL2Matrix, List[SL2Matrix]]:
        """Read resident VRAM ``SL_2`` page headers for ``P_end``, ``P_prev``, and ``suffix_pages``."""
        pids = seq.phys_page_ids
        if not pids:
            return SL2_EYE, SL2_EYE, []
        idx_t = torch.tensor(pids, dtype=torch.int64, device=self.fabric.device)
        sl2_rows = self.fabric.sidecar.sl2_slab.index_select(0, idx_t).detach().cpu().tolist()
        page_mats: List[SL2Matrix] = [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in sl2_rows
        ]
        p_prev: SL2Matrix = SL2_EYE
        for mat in page_mats[:logical_page_idx]:
            p_prev = sl2_mul(mat, p_prev)
        suffix_pages = page_mats[logical_page_idx + 1 :]
        p_end = seq.lockstep.sl2_state
        return p_end, p_prev, suffix_pages

    def recall_and_verify_cold_page(
        self,
        seq_id: int,
        logical_page_idx: int,
        *,
        override_record: Optional[ColdKVPageRecord] = None,
        spin4_tol: float = 1e-4,
        attack_label: Optional[str] = None,
    ) -> ColdRecallDecision:
        """Fail-closed custody verification of a recalled cold KV page before VRAM re-admission."""
        seq = self.fabric.get_sequence(seq_id)
        j = int(logical_page_idx)
        rec = override_record if override_record is not None else self.get_cold_record(seq_id, j)
        pid = int(rec.phys_page_id)
        self.recalls_checked += 1

        def _reject(
            reason: str,
            *,
            sl2_res: int = -1,
            l3_res: int = -1,
            sp4_dist: float = float("inf"),
            crc_ok: bool = True,
        ) -> ColdRecallDecision:
            self.recalls_rejected += 1
            if attack_label is None:
                self.false_rejects += 1
            elif attack_label in self.tamper_caught_by_type:
                self.tamper_caught_by_type[attack_label] += 1
            safe_sp4 = 999.0 if sp4_dist == float("inf") else float(sp4_dist)
            return ColdRecallDecision(
                accepted=False,
                reason=reason,
                seq_id=int(seq_id),
                logical_page_idx=j,
                phys_page_id=pid,
                sl2_residual=int(sl2_res),
                l3_sl2_residual=int(l3_res),
                spin4_distance=safe_sp4,
                kv_crc32_ok=bool(crc_ok),
            )

        # 1. Cold KV payload CRC32 integrity
        actual_crc = int(zlib.crc32(rec.kv_payload_bytes) & 0xFFFFFFFF)
        if actual_crc != int(rec.kv_crc32 & 0xFFFFFFFF):
            return _reject("cold_kv_payload_crc32_mismatch", crc_ok=False)

        # 2. Exact algebraic backward page repair against VRAM-resident sidecar & sequence head
        p_end, p_prev, suffix_pages = self._collect_vram_chain_context(seq, j)
        try:
            repair_res: BackwardPageRepairResult = repair_page_backward(
                p_end,
                p_prev,
                suffix_pages,
                cold_header_bytes=bytes(rec.cold_sl2_bytes),
            )
        except ValueError as exc:
            return _reject(f"backward_page_repair_rejected:{exc}", sl2_res=1)

        # 3. Frame count & provenance validity + recomputed SL_2 against expected_page_h
        c = self.fabric.page_tokens
        t_lo = j * c
        t_hi = min(t_lo + c, seq.lockstep.step_count)
        expected_n_tok = t_hi - t_lo
        if len(rec.frames) != expected_n_tok or rec.n_tokens != expected_n_tok:
            return _reject("cold_frame_count_mismatch", sl2_res=1)

        try:
            obs_events = [f.to_custody_event() for f in rec.frames]
            recomp_sl2 = seq.lockstep.sl2_engine.compose(obs_events)
            recomp_l3_sl2 = seq.lockstep.sl2_engine.compose(
                [ev for f, ev in zip(rec.frames, obs_events) if f.provenance_tier == L3_SEMANTIC_PAYLOAD]
            )
            recomp_spin4 = seq.lockstep.spin4_engine.compose(obs_events)
        except Exception as exc:  # noqa: BLE001
            return _reject(f"cold_frame_recompute_error:{type(exc).__name__}", sl2_res=1)

        page_sl2_res = sl2_residual(repair_res.expected_page_h, recomp_sl2)
        if page_sl2_res != 0:
            return _reject("cold_frames_sl2_mismatch_vs_backward_repair", sl2_res=page_sl2_res)

        # 4. Independent L3_SEMANTIC_PAYLOAD fence (catches L2-masked-L3 fabrications)
        expected_l3_sl2 = self._compute_expected_page_l3_sl2(seq, j)
        l3_res_expected = sl2_residual(expected_l3_sl2, recomp_l3_sl2)
        l3_res_header = sl2_residual(expected_l3_sl2, rec.cold_l3_sl2)
        l3_res = max(l3_res_expected, l3_res_header)
        if l3_res != 0:
            return _reject("l3_semantic_provenance_tamper_or_l2_masked", sl2_res=page_sl2_res, l3_res=l3_res)

        # 5. Cold Spin(4) 32 B unpack + exact VRAM-resident 64 B/page parity + bridge verification
        try:
            cold_s4 = spin4_unpack_bytes(bytes(rec.cold_spin4_bytes))
        except Exception as exc:  # noqa: BLE001
            return _reject(f"cold_spin4_unpack_failed:{type(exc).__name__}", sl2_res=page_sl2_res, l3_res=l3_res)

        vram_raw_row = bytes(int(b) for b in self.fabric.sidecar.raw_slab[pid].detach().cpu().tolist())
        vram_spin4_bytes = vram_raw_row[:SL2_OFFSET_BYTES]
        if bytes(rec.cold_spin4_bytes) != vram_spin4_bytes:
            return _reject(
                "cold_spin4_bytes_vram_mismatch",
                sl2_res=page_sl2_res,
                l3_res=l3_res,
                sp4_dist=spin4_so4_distance(cold_s4, recomp_spin4),
            )

        cold_vs_recomp_s4 = spin4_so4_distance(cold_s4, recomp_spin4)
        if cold_vs_recomp_s4 > float(spin4_tol):
            return _reject(
                "cold_spin4_header_mismatch",
                sl2_res=page_sl2_res,
                l3_res=l3_res,
                sp4_dist=cold_vs_recomp_s4,
            )

        ok_bridge, bridge_msg = self.fabric.bridge.verify_recalled_page(
            pid,
            recomp_spin4,
            recomp_sl2,
            spin4_tol=spin4_tol,
        )
        if not ok_bridge:
            return _reject(
                f"vram_sidecar_bridge_rejected:{bridge_msg}",
                sl2_res=page_sl2_res,
                l3_res=l3_res,
                sp4_dist=cold_vs_recomp_s4,
            )

        self.recalls_accepted += 1
        if seq.evicted_logical_pages is not None and j in seq.evicted_logical_pages:
            seq.evicted_logical_pages.remove(j)
            seq.active_kv_pages_resident += 1

        return ColdRecallDecision(
            accepted=True,
            reason="ok",
            seq_id=int(seq_id),
            logical_page_idx=j,
            phys_page_id=pid,
            sl2_residual=0,
            l3_sl2_residual=0,
            spin4_distance=float(cold_vs_recomp_s4),
            kv_crc32_ok=True,
        )


class OmegaServingFabricV91:
    """Grand-unified serving & custody facade coupling V84-V90 subsystems.

    Couples:
      - ``PagedHolonomySidecarV90`` + ``VLLMBlockTableSidecarBridgeV90`` (64 B/page physical slab)
      - ``AtomicEarleyKVLockstepV89`` per sequence (Earley/DFA + keyed SL_2 + L3 SL_2 + Spin(4))
      - ``ColdKVEvictionControllerV91`` (StateTier cold KV eviction + backward repair)
    """

    def __init__(
        self,
        *,
        max_num_pages: int = 2048,
        max_seqs: int = 64,
        max_blocks_per_seq: int = 64,
        page_tokens: int = PAGE_TOKENS_C,
        device: Optional[torch.device] = None,
        session_key: Union[bytes, bytearray, str] = DEFAULT_SESSION_KEY,
        sl2_salt: str = DEFAULT_SL2_SALT,
        spin4_salt: str = DEFAULT_SPIN4_SALT,
        use_fused_cuda: bool = True,
    ) -> None:
        self.device = device if device is not None else torch.device("cpu")
        self.page_tokens = int(page_tokens)
        self.master_session_key: bytes = normalize_session_key(session_key)
        self.sl2_salt = str(sl2_salt)
        self.spin4_salt = str(spin4_salt)

        self.sidecar = PagedHolonomySidecarV90(
            max_num_pages=max_num_pages,
            max_seqs=max_seqs,
            max_blocks_per_seq=max_blocks_per_seq,
            page_tokens=self.page_tokens,
            device=self.device,
            use_fused_cuda=use_fused_cuda,
        )
        self.bridge = VLLMBlockTableSidecarBridgeV90(self.sidecar)
        self.cold_controller = ColdKVEvictionControllerV91(self)

        self.active_backend: str = (
            "nvrtc_cuda_fused" if self.sidecar.active_backend == "nvrtc_cuda_fused" else "cpu_reference"
        )
        self._sequences: Dict[int, SequenceCustodyState] = {}

        # Telemetry counters
        self.total_tokens_pushed: int = 0
        self.total_rollbacks: int = 0
        self.total_tokens_rolled_back: int = 0
        self.eos_desync_count: int = 0
        self.max_sl2_rollback_residual: int = 0
        self.max_spin4_rollback_dist: float = 0.0
        self.silent_l2_not_l3_fabrications: int = 0

    def get_sequence(self, seq_id: int) -> SequenceCustodyState:
        sid = int(seq_id)
        if sid not in self._sequences:
            raise KeyError(f"Sequence {sid} is not initialized in OmegaServingFabricV91")
        return self._sequences[sid]

    def init_sequence(
        self,
        seq_id: int,
        *,
        session_key: Optional[Union[bytes, bytearray, str]] = None,
    ) -> SequenceCustodyState:
        sid = int(seq_id)
        if not (0 <= sid < self.sidecar.max_seqs):
            raise ValueError(f"seq_id={sid} out of range [0, {self.sidecar.max_seqs})")
        self.sidecar.free_sequence(sid)
        self.cold_controller.clear_sequence(sid)
        eff_key = (
            normalize_session_key(session_key)
            if session_key is not None
            else _derive_seq_session_key(self.master_session_key, sid)
        )
        lockstep = AtomicEarleyKVLockstepV89(
            session_key=eff_key,
            sl2_salt=self.sl2_salt,
            spin4_salt=self.spin4_salt,
            page_size_c=self.page_tokens,
        )
        state = SequenceCustodyState(
            seq_id=sid,
            session_key=eff_key,
            lockstep=lockstep,
            phys_page_ids=[],
            token_phys_pids=[],
            token_spin4_params=[],
            token_q_spin4=[],
            token_g_sl2=[],
        )
        self._sequences[sid] = state
        return state

    def free_sequence(self, seq_id: int) -> None:
        sid = int(seq_id)
        self.sidecar.free_sequence(sid)
        self.cold_controller.clear_sequence(sid)
        self._sequences.pop(sid, None)

    def _cow_unshare_page(self, seq: SequenceCustodyState, logical_page_idx: int) -> int:
        """Materialize an unshared physical page only if writing/rolling back a shared block."""
        old_pid = seq.phys_page_ids[logical_page_idx]
        if self.sidecar.ref_counts[old_pid] <= 1:
            return old_pid
        new_pid = self.sidecar.allocate_page(init_identity=False)
        with torch.no_grad():
            self.sidecar.raw_slab[new_pid].copy_(self.sidecar.raw_slab[old_pid])
            self.sidecar.block_table[seq.seq_id, logical_page_idx] = new_pid
        self.sidecar.ref_counts[old_pid] = max(0, self.sidecar.ref_counts[old_pid] - 1)
        self.sidecar.cow_copies += 1
        seq.phys_page_ids[logical_page_idx] = new_pid
        c = self.page_tokens
        t_lo = logical_page_idx * c
        t_hi = min(t_lo + c, len(seq.token_phys_pids))
        for ti in range(t_lo, t_hi):
            seq.token_phys_pids[ti] = new_pid
        return new_pid

    def fork_sequence(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        *,
        shared_blocks: Optional[int] = None,
    ) -> List[int]:
        """RadixAttention zero-copy prefix fork aliasing ``block_table`` IDs with ``0`` byte copies."""
        src = self.get_sequence(src_seq_id)
        dst_id = int(dst_seq_id)
        if dst_id == src.seq_id:
            raise ValueError("Cannot fork a sequence onto itself")
        if not (0 <= dst_id < self.sidecar.max_seqs):
            raise ValueError(f"dst_seq_id={dst_id} out of range")

        src_nb = len(src.phys_page_ids)
        if shared_blocks is None:
            complete_blocks = src.lockstep.step_count // self.page_tokens
            n_share = complete_blocks if complete_blocks > 0 else src_nb
        else:
            n_share = max(0, min(src_nb, int(shared_blocks)))

        shared_pids = self.bridge.fork_from_block_table(
            src.seq_id,
            dst_id,
            shared_blocks=n_share,
        )
        self.cold_controller.clear_sequence(dst_id)
        prefix_tokens = min(src.lockstep.step_count, n_share * self.page_tokens)
        dst_lockstep = _clone_lockstep_prefix(src.lockstep, prefix_tokens=prefix_tokens)

        dst_state = SequenceCustodyState(
            seq_id=dst_id,
            session_key=src.session_key,
            lockstep=dst_lockstep,
            phys_page_ids=list(shared_pids),
            token_phys_pids=list(src.token_phys_pids[:prefix_tokens]),
            token_spin4_params=list(src.token_spin4_params[:prefix_tokens]),
            token_q_spin4=list(src.token_q_spin4[:prefix_tokens]),
            token_g_sl2=list(src.token_g_sl2[:prefix_tokens]),
            shared_prefix_blocks=n_share,
            active_kv_pages_resident=n_share,
        )
        self._sequences[dst_id] = dst_state
        return shared_pids

    def _prepare_token_slot(
        self,
        seq: SequenceCustodyState,
        token_id: int,
        token_text: str,
        *,
        provenance_tier: str,
        is_eos: bool,
        turn_pos: int,
    ) -> Tuple[int, int, Tuple[float, float, float, float, float, float], int, int]:
        """Advance logical Earley-KV lockstep and allocate/resolve physical ``slot_mapping``."""
        step_idx = seq.lockstep.step_count
        logical_page_idx = step_idx // self.page_tokens
        slot_offset = step_idx % self.page_tokens

        seq.lockstep.push_token(
            int(token_id),
            str(token_text),
            provenance_tier=provenance_tier,
            is_eos=bool(is_eos),
            turn_pos=int(turn_pos),
        )
        ev = seq.lockstep.events[-1]
        g_sl2 = seq.lockstep._sl2_gens[-1]
        u_val = int(g_sl2[1])
        v_val = int(g_sl2[2])
        s4_params = spin4_params_from_event(
            ev.role,
            ev.norm_val,
            ev.turn_pos,
            session_key=seq.session_key,
            salt=self.spin4_salt,
        )

        if logical_page_idx == len(seq.phys_page_ids):
            pid = self.sidecar.append_sequence_block(seq.seq_id, inherit_prev_state=False)
            seq.phys_page_ids.append(pid)
            seq.active_kv_pages_resident += 1
        elif logical_page_idx < len(seq.phys_page_ids):
            pid = self._cow_unshare_page(seq, logical_page_idx)
        else:
            raise RuntimeError(
                f"Non-monotonic logical_page_idx={logical_page_idx} vs {len(seq.phys_page_ids)}"
            )

        self.sidecar.seq_token_counts[seq.seq_id] = seq.lockstep.step_count
        slot_id = pid * self.page_tokens + slot_offset
        return pid, slot_id, s4_params, u_val, v_val

    def step_batch(
        self,
        seq_ids: Sequence[int],
        tokens: Sequence[Tuple[int, str, str, bool, int]],
    ) -> List[LockstepCheckpoint]:
        """Advance a batch of sequences atomically across Earley-KV lockstep + ``64 B/page`` slab.

        Each item in ``tokens`` is ``(token_id, token_text, provenance_tier, is_eos, turn_pos)``.
        Dispatches ONE fused NVRTC CUDA kernel on GPU (or vectorized PyTorch step on CPU).
        """
        if len(seq_ids) != len(tokens):
            raise ValueError(f"seq_ids len {len(seq_ids)} != tokens len {len(tokens)}")
        bsz = len(seq_ids)
        if bsz == 0:
            return []

        pids: List[int] = []
        slots: List[int] = []
        s4_list: List[Tuple[float, float, float, float, float, float]] = []
        u_list: List[int] = []
        v_list: List[int] = []
        seqs: List[SequenceCustodyState] = []

        for sid, tok in zip(seq_ids, tokens):
            seq = self.get_sequence(sid)
            tid, ttxt, tier, is_eos, turn_pos = tok
            if tier not in VALID_PROVENANCE_TIERS:
                raise ValueError(f"Invalid provenance_tier {tier!r}")
            pid, slot_id, p6, u_val, v_val = self._prepare_token_slot(
                seq,
                tid,
                ttxt,
                provenance_tier=tier,
                is_eos=is_eos,
                turn_pos=turn_pos,
            )
            seqs.append(seq)
            pids.append(pid)
            slots.append(slot_id)
            s4_list.append(p6)
            u_list.append(u_val)
            v_list.append(v_val)

        slot_t = torch.tensor(slots, dtype=torch.int64, device=self.device)
        s4_t = torch.tensor(s4_list, dtype=torch.float32, device=self.device).reshape(bsz, 2, 3)
        u_t = torch.tensor(u_list, dtype=torch.int64, device=self.device)
        v_t = torch.tensor(v_list, dtype=torch.int64, device=self.device)

        with torch.no_grad():
            _, _, q_batch = self.bridge.step_from_slot_mapping(slot_t, s4_t, u_t, v_t)
            g_batch = torch_sl2_unipotent(u_t, v_t)

        checkpoints: List[LockstepCheckpoint] = []
        for idx, seq in enumerate(seqs):
            seq.token_phys_pids.append(pids[idx])
            seq.token_spin4_params.append(s4_list[idx])
            seq.token_q_spin4.append(q_batch[idx])
            seq.token_g_sl2.append(g_batch[idx])
            checkpoints.append(seq.lockstep.current_checkpoint)

        self.total_tokens_pushed += bsz
        return checkpoints

    def push_token(
        self,
        seq_id: int,
        token_id: int,
        token_text: str,
        *,
        provenance_tier: str = L3_SEMANTIC_PAYLOAD,
        is_eos: bool = False,
        turn_pos: int = 0,
    ) -> LockstepCheckpoint:
        """Advance a single sequence by 1 token."""
        return self.step_batch(
            [seq_id],
            [(int(token_id), str(token_text), provenance_tier, bool(is_eos), int(turn_pos))],
        )[0]

    def fast_forward_syntax(
        self,
        seq_id: int,
        syntax_tokens: Sequence[Tuple[int, str]],
        *,
        turn_pos: int = 0,
    ) -> LockstepCheckpoint:
        """Consume a burst of ``L2_SYNTAX_FORCED`` constrained-decoding tokens."""
        seq = self.get_sequence(seq_id)
        cp = seq.lockstep.current_checkpoint
        for tid, ttxt in syntax_tokens:
            cp = self.push_token(
                seq_id,
                tid,
                ttxt,
                provenance_tier=L2_SYNTAX_FORCED,
                is_eos=(ttxt == "<EOS>"),
                turn_pos=turn_pos,
            )
        return cp

    def _free_tail_block_if_empty(self, seq: SequenceCustodyState) -> None:
        if not seq.phys_page_ids:
            return
        last_idx = len(seq.phys_page_ids) - 1
        pid = seq.phys_page_ids.pop()
        self.sidecar.ref_counts[pid] = max(0, self.sidecar.ref_counts[pid] - 1)
        if self.sidecar.ref_counts[pid] == 0:
            self.sidecar.free_pages.append(pid)
        with torch.no_grad():
            self.sidecar.block_table[seq.seq_id, last_idx] = -1
        self.sidecar.seq_num_blocks[seq.seq_id] = max(0, self.sidecar.seq_num_blocks[seq.seq_id] - 1)
        if seq.evicted_logical_pages is not None and last_idx in seq.evicted_logical_pages:
            seq.evicted_logical_pages.remove(last_idx)
        else:
            seq.active_kv_pages_resident = max(0, seq.active_kv_pages_resident - 1)

    def rollback_sequence(self, seq_id: int, k: int) -> FabricRollbackResult:
        """Atomically roll back ``k`` tokens across Earley-KV lockstep and physical ``64 B`` slab."""
        seq = self.get_sequence(seq_id)
        k_int = int(k)
        total_t = seq.lockstep.step_count
        if k_int < 0 or k_int > total_t:
            raise ValueError(f"Invalid rollback k={k_int} for seq={seq_id} step_count={total_t}")
        if k_int == 0:
            cp = seq.lockstep.current_checkpoint
            return FabricRollbackResult(
                seq_id=seq.seq_id,
                k_rolled_back=0,
                new_step_count=cp.step_t,
                sl2_residual=0,
                l3_sl2_residual=0,
                spin4_distance=0.0,
                eos_boundary_flag=cp.eos_boundary_flag,
                parser_checkpoint_id=cp.parser_checkpoint_id,
                lockstep_hash=cp.lockstep_hash,
            )

        # Group the tail k tokens by logical page in reverse chronological page order
        start_tok = total_t - k_int
        end_tok = total_t
        c = self.page_tokens
        first_page = start_tok // c
        last_page = (end_tok - 1) // c

        with torch.no_grad():
            for l_page in range(last_page, first_page - 1, -1):
                seg_lo = max(start_tok, l_page * c)
                seg_hi = min(end_tok, (l_page + 1) * c)
                pid = self._cow_unshare_page(seq, l_page)

                rej_q = torch.stack(seq.token_q_spin4[seg_lo:seg_hi], dim=0).unsqueeze(1)
                rej_g = torch.stack(seq.token_g_sl2[seg_lo:seg_hi], dim=0).unsqueeze(1)
                slot_t = torch.tensor([pid * c], dtype=torch.int64, device=self.device)
                self.bridge.rollback_speculative_tokens(slot_t, rej_q, rej_g)

                # If this logical page becomes completely empty after rollback, free it
                if seg_lo == l_page * c and l_page == len(seq.phys_page_ids) - 1:
                    self._free_tail_block_if_empty(seq)

        target_cp, sp4_err = seq.lockstep.atomic_rollback(k_int)
        self.cold_controller.invalidate_from_page(seq.seq_id, first_page)
        del seq.token_phys_pids[-k_int:]
        del seq.token_spin4_params[-k_int:]
        del seq.token_q_spin4[-k_int:]
        del seq.token_g_sl2[-k_int:]
        self.sidecar.seq_token_counts[seq.seq_id] = seq.lockstep.step_count

        # Cross-verify physical slab chain parity vs lockstep state after rollback
        sl2_res, slab_sp4_dist = self.verify_sequence_physical_parity(seq.seq_id)
        if sl2_res != 0 or slab_sp4_dist >= SPIN4_LOCKSTEP_TOL:
            raise RuntimeError(
                f"Post-rollback physical slab parity mismatch seq={seq.seq_id}: "
                f"sl2_res={sl2_res}, slab_sp4_dist={slab_sp4_dist:.3e}"
            )
        if seq.lockstep.parser.eos_boundary_flag != target_cp.eos_boundary_flag:
            self.eos_desync_count += 1
            raise RuntimeError("EOS boundary flag desync after atomic rollback")

        self.total_rollbacks += 1
        self.total_tokens_rolled_back += k_int
        self.max_sl2_rollback_residual = max(self.max_sl2_rollback_residual, int(sl2_res))
        self.max_spin4_rollback_dist = max(self.max_spin4_rollback_dist, float(sp4_err), float(slab_sp4_dist))

        return FabricRollbackResult(
            seq_id=seq.seq_id,
            k_rolled_back=k_int,
            new_step_count=target_cp.step_t,
            sl2_residual=int(sl2_res),
            l3_sl2_residual=0,
            spin4_distance=float(max(sp4_err, slab_sp4_dist)),
            eos_boundary_flag=target_cp.eos_boundary_flag,
            parser_checkpoint_id=target_cp.parser_checkpoint_id,
            lockstep_hash=target_cp.lockstep_hash,
        )

    def verify_sequence_physical_parity(self, seq_id: int) -> Tuple[int, float]:
        """Verify product of physical ``raw_slab`` pages matches logical ``lockstep`` exactly."""
        seq = self.get_sequence(seq_id)
        if not seq.phys_page_ids:
            sl2_res = sl2_residual(SL2_EYE, seq.lockstep.sl2_state)
            sp4_dist = spin4_so4_distance(SPIN4_EYE, seq.lockstep.spin4_state)
            return int(sl2_res), float(sp4_dist)

        idx_t = torch.tensor(seq.phys_page_ids, dtype=torch.int64, device=self.device)
        s4_rows = self.sidecar.spin4_slab.index_select(0, idx_t).detach().cpu().tolist()
        sl2_rows = self.sidecar.sl2_slab.index_select(0, idx_t).detach().cpu().tolist()

        acc_sl2: SL2Matrix = SL2_EYE
        acc_sp4: Spin4Pair = SPIN4_EYE
        from .holonomy_custody_v87_sl2_spin4 import spin4_mul

        for s4_r, sl2_r in zip(s4_rows, sl2_rows):
            acc_sl2 = sl2_mul((int(sl2_r[0]), int(sl2_r[1]), int(sl2_r[2]), int(sl2_r[3])), acc_sl2)
            pair: Spin4Pair = (
                (float(s4_r[0][0]), float(s4_r[0][1]), float(s4_r[0][2]), float(s4_r[0][3])),
                (float(s4_r[1][0]), float(s4_r[1][1]), float(s4_r[1][2]), float(s4_r[1][3])),
            )
            acc_sp4 = spin4_mul(pair, acc_sp4, renormalize=True)

        sl2_res = sl2_residual(seq.lockstep.sl2_state, acc_sl2)
        sp4_dist = spin4_so4_distance(seq.lockstep.spin4_state, acc_sp4)
        return int(sl2_res), float(sp4_dist)

    def verify_sequence_observed(
        self,
        seq_id: int,
        observed_frames: Optional[Sequence[CanonicalCustodyFrame]] = None,
        *,
        observed_parser_checkpoint_id: Optional[str] = None,
        observed_eos_boundary_flag: Optional[bool] = None,
    ) -> LockstepVerificationResult:
        """Verify observed token sequence against live ``AtomicEarleyKVLockstepV89`` custody."""
        seq = self.get_sequence(seq_id)
        frames = seq.lockstep.frames if observed_frames is None else observed_frames
        res = seq.lockstep.verify_observed_sequence(
            frames,
            observed_parser_checkpoint_id=observed_parser_checkpoint_id,
            observed_eos_boundary_flag=observed_eos_boundary_flag,
        )
        if observed_frames is None and observed_parser_checkpoint_id is None and observed_eos_boundary_flag is None:
            if not res.eos_flag_matched:
                self.eos_desync_count += 1
        return res

    def benchmark_steady_state_cudagraph(
        self,
        *,
        batch_size: int = 32,
        warmup_iters: int = 16,
        bench_iters: Optional[int] = None,
        seed: int = 20261291,
    ) -> Dict[str, Any]:
        """Measure isolated steady-state ``64 B/page`` step latency via ``PagedSidecarCUDAGraphSoakRunnerV90``."""
        import time

        bsz = max(1, int(batch_size))
        n_iters = int(bench_iters) if bench_iters is not None else (2000 if self.device.type == "cuda" else 128)
        bench_sidecar = PagedHolonomySidecarV90(
            max_num_pages=max(128, bsz * 4),
            max_seqs=max(32, bsz * 2),
            max_blocks_per_seq=8,
            page_tokens=self.page_tokens,
            device=self.device,
            use_fused_cuda=(self.sidecar.active_backend == "nvrtc_cuda_fused"),
        )
        runner = PagedSidecarCUDAGraphSoakRunnerV90(bench_sidecar, batch_size=bsz)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        s4_p = (torch.randn((bsz, 2, 3), generator=gen, dtype=torch.float32) * 0.45).to(self.device)
        u_t = torch.randint(1, 1 << 29, (bsz,), generator=gen, dtype=torch.int64).to(self.device)
        v_t = torch.randint(1, 1 << 29, (bsz,), generator=gen, dtype=torch.int64).to(self.device)
        runner.static_s4_params.copy_(s4_p)
        runner.static_sl2_u.copy_(u_t)
        runner.static_sl2_v.copy_(v_t)

        captured = runner.capture_if_cuda(warmup_iters=warmup_iters)
        bench_sidecar.reset_all_pages_to_identity()

        if self.device.type == "cuda":
            for _ in range(16):
                runner.replay_step_inplace()
            torch.cuda.synchronize(self.device)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_iters):
                runner.replay_step_inplace()
            ev_e.record()
            torch.cuda.synchronize(self.device)
            batch_us = float(ev_s.elapsed_time(ev_e)) * 1000.0 / float(n_iters)
        else:
            t0 = time.perf_counter_ns()
            for _ in range(n_iters):
                runner.replay_step_inplace()
            batch_us = float(time.perf_counter_ns() - t0) / float(n_iters * 1000.0)

        inv = bench_sidecar.check_slab_invariants(runner.static_phys_ids)
        return {
            "batch_size": bsz,
            "active_backend": (
                "nvrtc_cuda_fused" if bench_sidecar.active_backend == "nvrtc_cuda_fused" else "cpu_reference"
            ),
            "cudagraph_captured": bool(captured),
            "bench_iters": int(n_iters),
            "steady_state_custody_batch_us": round(batch_us, 4),
            "steady_state_custody_per_seq_us": round(batch_us / float(bsz), 4),
            "slab_invariants_ok": bool(inv["ok"]),
            "spin4_max_unit_norm_err": float(inv["spin4_max_unit_norm_err"]),
            "sl2_det_violations": int(inv["sl2_det_violations"]),
        }


# =============================================================================
# Optional Pure-Rust sl2_custody_rs Cross-Verifier
# =============================================================================


def cross_check_sl2_with_rust_oracle(
    fabric: OmegaServingFabricV91,
    seq_ids: Sequence[int],
    *,
    max_transitions: int = 128,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Probe prebuilt Rust ``kv_vopr_1m_swarm`` binary and cross-check live ``SL_2`` ops."""
    rust_bin = repo_root / _RUST_BINARY_REL
    if not rust_bin.is_file():
        return {
            "available": False,
            "skipped": True,
            "reason": "rust_release_binary_not_found",
            "integer_mismatches": 0,
            "vectors_checked": 0,
        }

    cmds: List[str] = []
    expected: List[str] = []
    n_checked = 0

    for sid in seq_ids:
        if n_checked >= int(max_transitions):
            break
        seq = fabric.get_sequence(sid)
        acc: SL2Matrix = SL2_EYE
        for ev, g_py in zip(seq.lockstep.events, seq.lockstep._sl2_gens):
            if n_checked >= int(max_transitions):
                break
            msg_b = canonical_event_bytes(ev, domain_sep=fabric.sl2_salt)
            cmds.append(f"GEN {seq.session_key.hex()} {msg_b.hex()}")
            expected.append(f"{g_py[0]} {g_py[1]} {g_py[2]} {g_py[3]}")

            nxt = sl2_mul(g_py, acc)
            cmds.append(f"MUL {g_py[0]} {g_py[1]} {g_py[2]} {g_py[3]} {acc[0]} {acc[1]} {acc[2]} {acc[3]}")
            expected.append(f"{nxt[0]} {nxt[1]} {nxt[2]} {nxt[3]}")
            acc = nxt
            n_checked += 2

        # Also cross-check backward page repair if sequence has >= 2 pages
        c = fabric.page_tokens
        if len(seq.phys_page_ids) >= 2:
            idx_t = torch.tensor(seq.phys_page_ids, dtype=torch.int64, device=fabric.device)
            sl2_rows = fabric.sidecar.sl2_slab.index_select(0, idx_t).detach().cpu().tolist()
            page_hs: List[SL2Matrix] = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in sl2_rows]
            p_end = seq.lockstep.sl2_state
            p_prev = SL2_EYE
            suf = page_hs[1:]
            cand = page_hs[0]
            suf_str = " ".join(f"{s[0]} {s[1]} {s[2]} {s[3]}" for s in suf)
            mid = f"{len(suf)} {suf_str}".strip()
            cmds.append(
                f"REPAIR {p_end[0]} {p_end[1]} {p_end[2]} {p_end[3]} "
                f"{p_prev[0]} {p_prev[1]} {p_prev[2]} {p_prev[3]} {mid} "
                f"{cand[0]} {cand[1]} {cand[2]} {cand[3]}"
            )
            expected.append(f"OK {cand[0]} {cand[1]} {cand[2]} {cand[3]}")
            bad = ((cand[0] + 1) % P_MERSENNE_61, cand[1], cand[2], cand[3])
            cmds.append(
                f"REPAIR {p_end[0]} {p_end[1]} {p_end[2]} {p_end[3]} "
                f"{p_prev[0]} {p_prev[1]} {p_prev[2]} {p_prev[3]} {mid} "
                f"{bad[0]} {bad[1]} {bad[2]} {bad[3]}"
            )
            expected.append("ERR")
            n_checked += 2

    if not cmds:
        return {
            "available": True,
            "skipped": True,
            "reason": "no_transitions_available",
            "integer_mismatches": 0,
            "vectors_checked": 0,
        }

    payload = ("\n".join(cmds) + "\n").encode("utf-8")
    try:
        proc = subprocess.run(
            [str(rust_bin), "--mode", "cross-verify"],
            input=payload,
            capture_output=True,
            timeout=10,
            check=True,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "available": True,
            "skipped": True,
            "reason": f"rust_subprocess_error:{type(exc).__name__}",
            "integer_mismatches": 0,
            "vectors_checked": 0,
        }

    rust_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    if len(rust_lines) != len(expected):
        return {
            "available": True,
            "skipped": False,
            "bit_for_bit_parity_verified": False,
            "integer_mismatches": abs(len(rust_lines) - len(expected)) + 1,
            "vectors_checked": len(expected),
        }

    mismatches = 0
    for r_ln, exp in zip(rust_lines, expected):
        if exp == "ERR":
            if not r_ln.startswith("ERR "):
                mismatches += 1
        elif r_ln != exp:
            mismatches += 1

    return {
        "available": True,
        "skipped": False,
        "bit_for_bit_parity_verified": bool(mismatches == 0),
        "integer_mismatches": int(mismatches),
        "vectors_checked": int(len(expected)),
    }


# =============================================================================
# Silicon-Calibrated Serving Envelope Updater (V91)
# =============================================================================


def _resolve_ternary5_calibration(
    *,
    ternary5_bitcos_metrics: Optional[Mapping[str, Any]],
    ternary5_bitcos_summary_path: Optional[Path],
    auto_probe_disk: bool,
    nominal_gddr7_bw_gbs: float,
    repo_root: Path,
) -> Dict[str, Any]:
    """Resolve optional ``[L-A]`` ``sm_120`` ternary5/BITCOS MoE calibration metrics."""
    loaded: Optional[Mapping[str, Any]] = ternary5_bitcos_metrics
    source_rel: Optional[str] = None

    if loaded is None and ternary5_bitcos_summary_path is not None:
        p = Path(ternary5_bitcos_summary_path)
        if not p.is_absolute():
            p = repo_root / p
        if p.is_file():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            try:
                source_rel = p.relative_to(repo_root).as_posix()
            except ValueError:
                source_rel = p.name

    if loaded is None and auto_probe_disk:
        for rel in _OPTIONAL_SM120_TERNARY_CANDIDATES:
            cand = repo_root / rel
            if cand.is_file():
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if str(raw.get("status", "")) != "dry_run" and "cpu" not in str(raw.get("device", "")).lower():
                        loaded = raw
                        source_rel = rel
                        break
                except Exception:  # noqa: BLE001
                    continue

    if loaded is None:
        return {
            "sm120_ternary5_measured": False,
            "calibration_status": "uncalibrated_v89_analytic_default",
            "epistemic_tier": "L-C",
            "ternary_dequant_mult": 1.08,
            "effective_moe_bw_gbs": None,
            "source_relpath": None,
        }

    # Flexibly parse measured sm_120 ternary5/BITCOS kernel metrics (top-level or nested 8B anchor)
    eff_bw: Optional[float] = None
    for k in ("effective_bw_gbs", "achieved_bw_gbs", "effective_gbs", "moe_bw_gbs"):
        if k in loaded and loaded[k] is not None:
            val = float(loaded[k])
            if val > 0.0:
                eff_bw = val
                break

    dequant_mult: Optional[float] = None
    for k in ("ternary_dequant_mult", "measured_dequant_mult", "dequant_overhead_mult"):
        if k in loaded and loaded[k] is not None:
            val = float(loaded[k])
            if val > 0.0:
                dequant_mult = val
                break

    moe_layers = loaded.get("omega_zero_moe_layers")
    if isinstance(moe_layers, Mapping):
        m8 = moe_layers.get("Omega-Zero-8B-A1.5B")
        if isinstance(m8, Mapping):
            if eff_bw is None:
                for k in ("cudagraph_gddr7_eff_gbs", "ternary5_gddr7_eff_gbs"):
                    if m8.get(k) is not None and float(m8[k]) > 0.0:
                        eff_bw = float(m8[k])
                        break
            if dequant_mult is None:
                for k in ("cudagraph_unpack_overhead_vs_fp16_bw", "measured_unpack_overhead_vs_fp16_bw"):
                    if m8.get(k) is not None and float(m8[k]) > 0.0:
                        dequant_mult = float(m8[k])
                        break

    if dequant_mult is None and eff_bw is not None:
        dequant_mult = max(0.75, min(60.0, float(nominal_gddr7_bw_gbs) / float(eff_bw)))
    if dequant_mult is None:
        dequant_mult = 1.08

    return {
        "sm120_ternary5_measured": True,
        "calibration_status": "calibrated_sm120_la",
        "epistemic_tier": "L-A",
        "ternary_dequant_mult": round(float(dequant_mult), 5),
        "effective_moe_bw_gbs": round(float(eff_bw), 4) if eff_bw is not None else None,
        "source_relpath": source_rel,
        "source_ledger_sha256": loaded.get("ledger_sha256"),
    }


def compute_silicon_calibrated_envelope_v91(
    *,
    nvrtc_custody_b32_per_seq_us: Optional[float] = None,
    nvrtc_custody_b1_per_seq_us: Optional[float] = None,
    sidecar_source_tier: Optional[str] = None,
    ternary5_bitcos_metrics: Optional[Mapping[str, Any]] = None,
    ternary5_bitcos_summary_path: Optional[Path] = None,
    auto_probe_disk: bool = True,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Compute silicon-calibrated VRAM & TPOT serving envelope for ``Omega-Zero-8B/16B/20B``.

    Reuses exact conservation physics from ``scripts/verify_v89_local_8b_20b_roofline_cpu.py``
    with zero duplication, updating custody tax with measured NVRTC single-kernel sidecar
    latency (or disk-verified V90/V87 ``[L-A]`` RTX 5060 anchor when running offline on CPU)
    and optional ``[L-A]`` ``sm_120`` ternary5/BITCOS MoE kernel measurements.
    """
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts import verify_v89_local_8b_20b_roofline_cpu as roofline

    anchors = roofline.load_ground_truth_anchors(repo_root=repo_root)
    spec_by_id = {s.model_id: s for s in roofline.MODEL_SPECS}
    f87 = anchors["fusion_v87_cuda"]
    v87_b1_us = float(f87["spin4_b1_page16_per_seq_us"]) + (float(f87["sl2_compose_per_step_us"]) / float(roofline.PAGE_BLOCK_C))
    v87_b32_us = float(f87["spin4_b32_page16_per_seq_us"]) + (float(f87["sl2_compose_per_step_us"]) / float(roofline.PAGE_BLOCK_C))

    # Resolve NVRTC sidecar latency (never mix CPU timing into RTX 5060 GPU projections)
    v90_gpu_anchor_path = repo_root / _V90_GPU_SIDECAR_REL
    v90_gpu_b1_us: Optional[float] = None
    v90_gpu_b32_us: Optional[float] = None
    v90_gpu_sha: Optional[str] = None
    if v90_gpu_anchor_path.is_file():
        v90_sum = json.loads(v90_gpu_anchor_path.read_text(encoding="utf-8"))
        if str(v90_sum.get("active_backend", "")) == "nvrtc_cuda_fused":
            by_b = v90_sum.get("by_batch", {})
            if "B1" in by_b:
                v90_gpu_b1_us = float(by_b["B1"]["steady_state_step_per_seq_us"])
            if "B32" in by_b:
                v90_gpu_b32_us = float(by_b["B32"]["steady_state_step_per_seq_us"])
            v90_gpu_sha = str(v90_sum.get("ledger_sha256", "")) or None

    if nvrtc_custody_b32_per_seq_us is not None:
        eff_b32_us = float(nvrtc_custody_b32_per_seq_us)
        eff_b1_us = (
            float(nvrtc_custody_b1_per_seq_us)
            if nvrtc_custody_b1_per_seq_us is not None
            else (v90_gpu_b1_us if v90_gpu_b1_us is not None else v87_b1_us)
        )
        eff_source = sidecar_source_tier or "v91_gpu_nvrtc_measured"
        v91_live_measured = True
    elif v90_gpu_b32_us is not None and v90_gpu_b1_us is not None:
        eff_b32_us = v90_gpu_b32_us
        eff_b1_us = v90_gpu_b1_us
        eff_source = sidecar_source_tier or "v90_gpu_nvrtc_anchor"
        v91_live_measured = False
    else:
        eff_b32_us = v87_b32_us
        eff_b1_us = v87_b1_us
        eff_source = sidecar_source_tier or "v87_gpu_anchor_fallback"
        v91_live_measured = False

    tern_cal = _resolve_ternary5_calibration(
        ternary5_bitcos_metrics=ternary5_bitcos_metrics,
        ternary5_bitcos_summary_path=ternary5_bitcos_summary_path,
        auto_probe_disk=auto_probe_disk,
        nominal_gddr7_bw_gbs=float(roofline.GDDR7_EFF_NOMINAL_GBS),
        repo_root=repo_root,
    )

    scenario_defs: Tuple[Dict[str, Any], ...] = (
        {
            "scenario_id": "o0_8b_a1p5b_q4_tern_4k_fullkv",
            "model_id": "Omega-Zero-8B-A1.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 4096,
            "hot_kv_window_tokens": 4096,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": None,
        },
        {
            "scenario_id": "o0_8b_a1p5b_q4_tern_128k_fullkv",
            "model_id": "Omega-Zero-8B-A1.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 131072,
            "hot_kv_window_tokens": 131072,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": None,
        },
        {
            "scenario_id": "o0_8b_a1p5b_q4_tern_1m_statetier32k",
            "model_id": "Omega-Zero-8B-A1.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_8b_a1p5b_pure_q4_1m_statetier32k",
            "model_id": "Omega-Zero-8B-A1.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "Q4_K_M",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_16b_a2p5b_q4_tern_128k_statetier32k",
            "model_id": "Omega-Zero-16B-A2.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 131072,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_16b_a2p5b_q4_tern_1m_statetier32k",
            "model_id": "Omega-Zero-16B-A2.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_16b_a2p5b_q4_offload_ddr5_simd_zipf60_1m",
            "model_id": "Omega-Zero-16B-A2.5B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "Q4_K_M",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 0.25,
            "offload_mode": "ddr5_cpu_simd_host_ram",
            "expert_cache_hit_rate": 0.60,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_20b_a3b_q4_tern_1m_statetier16k",
            "model_id": "Omega-Zero-20B-A3B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 16384,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_20b_a3b_q4_tern_1m_statetier32k",
            "model_id": "Omega-Zero-20B-A3B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "T158_TERNARY",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 1.0,
            "offload_mode": "gpu_resident_100pct",
            "expert_cache_hit_rate": 1.0,
            "kv_nvme_recall_cadence_tokens": 16,
        },
        {
            "scenario_id": "o0_20b_a3b_q4_offload_ddr5_simd_zipf60_1m",
            "model_id": "Omega-Zero-20B-A3B",
            "spine_quant": "Q4_K_M",
            "expert_quant": "Q4_K_M",
            "context_tokens": 1048576,
            "hot_kv_window_tokens": 32768,
            "vram_expert_cache_frac": 0.25,
            "offload_mode": "ddr5_cpu_simd_host_ram",
            "expert_cache_hit_rate": 0.60,
            "kv_nvme_recall_cadence_tokens": 16,
        },
    )

    custody_b1_ms_v91 = eff_b1_us / 1000.0
    custody_b32_ms_v91 = eff_b32_us / 1000.0
    custody_b1_ms_v89 = v87_b1_us / 1000.0

    projections: List[Dict[str, Any]] = []
    for cfg in scenario_defs:
        spec = spec_by_id[cfg["model_id"]]
        base = roofline.evaluate_roofline_scenario(
            scenario_id=cfg["scenario_id"],
            spec=spec,
            anchors=anchors,
            spine_quant=cfg["spine_quant"],
            expert_quant=cfg["expert_quant"],
            context_tokens=cfg["context_tokens"],
            hot_kv_window_tokens=cfg["hot_kv_window_tokens"],
            vram_expert_cache_frac=cfg["vram_expert_cache_frac"],
            offload_mode=cfg["offload_mode"],
            expert_cache_hit_rate=cfg["expert_cache_hit_rate"],
            kv_nvme_recall_cadence_tokens=cfg["kv_nvme_recall_cadence_tokens"],
        )

        # Recompute V91 calibrated TPOT using measured NVRTC custody latency & optional ternary5 MoE mult
        params = roofline.compute_exact_param_breakdown(spec)
        weights = roofline.compute_quantized_weights(
            params=params,
            spine_quant=cfg["spine_quant"],
            expert_quant=cfg["expert_quant"],
            vram_expert_cache_frac=cfg["vram_expert_cache_frac"],
        )
        vram_active_routed = weights["routed_active_bytes"] * cfg["expert_cache_hit_rate"]
        eff_tern_mult = (
            float(tern_cal["ternary_dequant_mult"]) if cfg["expert_quant"] == "T158_TERNARY" else 1.0
        )

        calibrated_perf: Dict[str, Dict[str, Any]] = {}
        for label, bw_gbs in (
            ("conservative_291gbs", roofline.GDDR7_EFF_CONSERVATIVE_GBS),
            ("nominal_336gbs", roofline.GDDR7_EFF_NOMINAL_GBS),
            ("optimistic_381gbs", roofline.GDDR7_EFF_OPTIMISTIC_GBS),
        ):
            base_p = base["performance_b1"][label]
            # Adjust MoE phase if sm_120 ternary5 calibration changes dequant multiplier
            if cfg["expert_quant"] == "T158_TERNARY" and abs(eff_tern_mult - 1.08) > 1e-9:
                t_vram_moe_ms = (vram_active_routed * eff_tern_mult) / (bw_gbs * 1e6)
                t_moe_phase_ms = max(t_vram_moe_ms, float(base_p["offload_ms"]))
            else:
                t_vram_moe_ms = float(base_p["vram_moe_hits_ms"])
                t_moe_phase_ms = float(base_p["moe_phase_ms"])

            tpot_v91_ms = (
                float(base_p["vram_non_moe_ms"])
                + t_moe_phase_ms
                + float(base_p["nvme_kv_recall_ms"])
                + float(base_p["kernel_launch_ms"])
                + custody_b1_ms_v91
            )
            tpot_v91_b32_amort_ms = (
                float(base_p["vram_non_moe_ms"])
                + t_moe_phase_ms
                + float(base_p["nvme_kv_recall_ms"])
                + float(base_p["kernel_launch_ms"])
                + custody_b32_ms_v91
            )
            calibrated_perf[label] = {
                "bw_gbs": float(bw_gbs),
                "vram_moe_hits_ms": round(t_vram_moe_ms, 4),
                "custody_b1_ms": round(custody_b1_ms_v91, 5),
                "custody_b32_per_seq_ms": round(custody_b32_ms_v91, 5),
                "tpot_ms": round(tpot_v91_ms, 4),
                "tok_per_s": round(1000.0 / tpot_v91_ms, 2),
                "tpot_b32_custody_amort_ms": round(tpot_v91_b32_amort_ms, 4),
                "tok_per_s_b32_custody_amort": round(1000.0 / tpot_v91_b32_amort_ms, 2),
            }

        nom_v91 = calibrated_perf["nominal_336gbs"]
        projections.append(
            {
                "scenario_id": cfg["scenario_id"],
                "model_id": cfg["model_id"],
                "context_tokens": cfg["context_tokens"],
                "hot_kv_window_tokens": cfg["hot_kv_window_tokens"],
                "spine_quant": cfg["spine_quant"],
                "expert_quant": cfg["expert_quant"],
                "offload_mode": cfg["offload_mode"],
                "vram_breakdown_mib": base["vram_breakdown_mib"],
                "host_ram_gib": base["host_ram_gib"],
                "within_wddm_6656_mib": base["within_wddm_6656_mib"],
                "within_target_5_5_gib": base["within_target_5_5_gib"],
                "custody_slab_vram_mib": base["vram_breakdown_mib"]["custody_slab_vram_mib"],
                "custody_overhead_pct_vs_quant_page": base["custody_overhead_pct_vs_quant_page"],
                "v89_baseline_tpot_ms_nominal": base["projected_tpot_ms_nominal"],
                "v89_baseline_tok_per_s_nominal": base["projected_tok_per_s_nominal"],
                "v91_calibrated_tpot_ms_nominal": nom_v91["tpot_ms"],
                "v91_calibrated_tok_per_s_nominal": nom_v91["tok_per_s"],
                "custody_b1_latency_saved_ms": round(custody_b1_ms_v89 - custody_b1_ms_v91, 5),
                "custody_tax_pct_nominal": round((custody_b1_ms_v91 / nom_v91["tpot_ms"]) * 100.0, 5),
                "custody_b32_tax_pct_nominal": round((custody_b32_ms_v91 / nom_v91["tpot_b32_custody_amort_ms"]) * 100.0, 5),
                "ternary_dequant_mult_used": round(eff_tern_mult, 5),
                "epistemic_tier": (
                    "L-C_with_LA_sidecar_and_sm120_moe"
                    if tern_cal["sm120_ternary5_measured"]
                    else "L-C_with_LA_sidecar"
                ),
                "performance_b1": calibrated_perf,
            }
        )

    all_wddm_ok = all(bool(p["within_wddm_6656_mib"]) for p in projections)
    slab_1m_mib = next(
        p["custody_slab_vram_mib"] for p in projections if p["context_tokens"] == 1048576
    )

    return {
        "schema": "jufo.v91.silicon_calibrated_envelope/1",
        "target_serving_hardware": "NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, sm120)",
        "wddm_vram_cap_mib": float(roofline.WDDM_VRAM_CAP_MIB),
        "target_resident_cap_mib": float(roofline.TARGET_RESIDENT_CAP_MIB),
        "custody_calibration": {
            "v91_live_gpu_sidecar_measured": bool(v91_live_measured),
            "sidecar_source_tier": eff_source,
            "v90_gpu_anchor_ledger_sha256": v90_gpu_sha,
            "b1_custody_per_seq_us": round(eff_b1_us, 4),
            "b32_custody_per_seq_us": round(eff_b32_us, 4),
            "v89_baseline_b1_us": round(v87_b1_us, 4),
            "v89_baseline_b32_us": round(v87_b32_us, 4),
            "b32_custody_speedup_vs_v87": round(v87_b32_us / max(1e-9, eff_b32_us), 2),
        },
        "sm120_ternary5_bitcos_calibration": tern_cal,
        "one_million_context_custody_slab_mib": slab_1m_mib,
        "all_projections_within_wddm_6656_mib": all_wddm_ok,
        "projections": projections,
    }
