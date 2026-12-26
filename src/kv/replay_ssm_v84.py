#!/usr/bin/env python3
"""V84 ReplaySSM Branch Pool (`src/kv/replay_ssm_v84.py`).

Implements a clean-room speculative branching & sub-block rollback manager
inspired by ``vLLM #74253`` and ``FlashStates`` for Gated DeltaNet (GDN) / SSM
recurrent caches:

1. **Out-of-KV-Page-Table Input Ring Buffer (``< C=16`` steps):**
   - Stores per-request ``(k, v, alpha, beta, conv_in)`` history strictly outside
     the paged KV cache (``kv_page_table_bytes == 0``) for up to ``C=16`` steps.
   - Enables exact FP32 ``<16``-step rollback (``max_abs_err <= 1e-6`` vs dense
     unrolled GDN replay from the checkpoint anchor) across ``C=16`` block
     boundaries.

2. **Atomic ``conv_states`` & Copy-on-Branch Anchor Sharing:**
   - Exposes ``conv_states: list[Optional[torch.Tensor]]`` updated atomically per
     branch/request so sibling trajectories never alias-corrupt shared state.
   - Shares packed checkpoint anchors by ``branch_group_id`` across branched
     trajectories (achieving ``>= 40%`` memory savings across 4 branches vs full
     dense state cloning).

3. **CRC32 Integrity Verification (Fail-Closed):**
   - Attaches a ``zlib.crc32`` integrity tag over packed anchor state +
     canonical metadata. Any single-bit corruption in payload or metadata raises
     ``ValueError`` unconditionally (fail-closed) upon verification/rollback.

4. **FlashStates ``unit_gds`` Eviction Scoring:**
   - Computes ``H(u) = L_stamp + C_prefill / max(1, ExclusiveBlocksFreed)``
     with strict monotonicity in recency, prefill cost, and exclusive blocks
     freed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import zlib

import torch

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

from .gdn_state_codec import validate_live_recurrent_dtype
from .zero_copy_statetier_v8 import BLOCK_SIZE_C, dense_gdn_step

__all__ = [
    "BLOCK_SIZE_C",
    "AnchorRecord",
    "compute_unit_gds_score",
    "verify_anchor_crc32",
    "ReplaySSMBranchPool",
]


def compute_unit_gds_score(
    l_stamp: float,
    c_prefill: float,
    exclusive_blocks_freed: int,
) -> float:
    """Compute FlashStates ``unit_gds`` score ``H(u) = L_stamp + C_prefill / max(1, ExclusiveBlocksFreed)``."""
    denom = max(1, int(exclusive_blocks_freed))
    return float(l_stamp) + float(c_prefill) / float(denom)


def _canonical_anchor_metadata(
    *,
    anchor_id: int,
    branch_group_id: str,
    step_stamp: int,
    n_heads: int,
    d_k: int,
    d_v: int,
    state_shape: Tuple[int, ...],
    conv_shape: Optional[Tuple[int, ...]],
    decay_before_read: bool,
) -> bytes:
    obj = {
        "anchor_id": int(anchor_id),
        "branch_group_id": str(branch_group_id),
        "step_stamp": int(step_stamp),
        "n_heads": int(n_heads),
        "d_k": int(d_k),
        "d_v": int(d_v),
        "state_shape": [int(v) for v in state_shape],
        "conv_shape": [int(v) for v in conv_shape] if conv_shape is not None else None,
        "decay_before_read": bool(decay_before_read),
        "dtype": "float32",
    }
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _compute_crc32(metadata_bytes: bytes, packed_state: bytearray, packed_conv: bytearray) -> int:
    crc = zlib.crc32(metadata_bytes)
    crc = zlib.crc32(b"|", crc)
    crc = zlib.crc32(packed_state, crc)
    crc = zlib.crc32(b"|", crc)
    crc = zlib.crc32(packed_conv, crc)
    return int(crc & 0xFFFFFFFF)


@dataclass
class AnchorRecord:
    """Packed copy-on-branch checkpoint anchor protected by ``zlib.crc32``."""

    anchor_id: int
    branch_group_id: str
    step_stamp: int
    c_prefill: float
    n_heads: int
    d_k: int
    d_v: int
    state_shape: Tuple[int, ...]
    conv_shape: Optional[Tuple[int, ...]]
    decay_before_read: bool
    packed_state: bytearray
    packed_conv: bytearray
    metadata_bytes: bytes
    crc32_tag: int
    ref_count: int = 1
    exclusive_blocks: int = 1

    def packed_bytes(self) -> int:
        return int(len(self.packed_state) + len(self.packed_conv))


def verify_anchor_crc32(anchor: AnchorRecord) -> None:
    """Verify ``zlib.crc32`` integrity tag over packed anchor payload + metadata; fail closed."""
    expected_state_bytes = 4
    for dim in anchor.state_shape:
        expected_state_bytes *= int(dim)
    if len(anchor.packed_state) != expected_state_bytes:
        raise ValueError(
            f"Anchor {anchor.anchor_id} packed_state byte length {len(anchor.packed_state)} != {expected_state_bytes}"
        )
    if anchor.conv_shape is not None:
        expected_conv_bytes = 4
        for dim in anchor.conv_shape:
            expected_conv_bytes *= int(dim)
        if len(anchor.packed_conv) != expected_conv_bytes:
            raise ValueError(
                f"Anchor {anchor.anchor_id} packed_conv byte length {len(anchor.packed_conv)} != {expected_conv_bytes}"
            )
    elif len(anchor.packed_conv) != 0:
        raise ValueError(f"Anchor {anchor.anchor_id} unexpected non-empty packed_conv")

    expected_meta = _canonical_anchor_metadata(
        anchor_id=anchor.anchor_id,
        branch_group_id=anchor.branch_group_id,
        step_stamp=anchor.step_stamp,
        n_heads=anchor.n_heads,
        d_k=anchor.d_k,
        d_v=anchor.d_v,
        state_shape=anchor.state_shape,
        conv_shape=anchor.conv_shape,
        decay_before_read=anchor.decay_before_read,
    )
    if anchor.metadata_bytes != expected_meta:
        raise ValueError(f"Anchor {anchor.anchor_id} metadata tamper detected (fail-closed)")

    actual_crc = _compute_crc32(anchor.metadata_bytes, anchor.packed_state, anchor.packed_conv)
    if int(actual_crc) != int(anchor.crc32_tag & 0xFFFFFFFF):
        raise ValueError(
            f"CRC32 integrity check failed for anchor {anchor.anchor_id}: "
            f"expected 0x{anchor.crc32_tag & 0xFFFFFFFF:08X}, got 0x{actual_crc:08X}"
        )


def _unpack_anchor(anchor: AnchorRecord, *, device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    verify_anchor_crc32(anchor)
    state = torch.frombuffer(bytearray(anchor.packed_state), dtype=torch.float32).reshape(anchor.state_shape).clone().to(device=device)
    if anchor.conv_shape is not None:
        conv = torch.frombuffer(bytearray(anchor.packed_conv), dtype=torch.float32).reshape(anchor.conv_shape).clone().to(device=device)
    else:
        conv = None
    return state, conv


def _pack_anchor(
    *,
    anchor_id: int,
    branch_group_id: str,
    step_stamp: int,
    c_prefill: float,
    state: torch.Tensor,
    conv_state: Optional[torch.Tensor],
    n_heads: int,
    d_k: int,
    d_v: int,
    decay_before_read: bool,
    exclusive_blocks: int = 1,
) -> AnchorRecord:
    validate_live_recurrent_dtype(state.dtype, context="live_step")
    st_cpu = state.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(int(x) for x in st_cpu.shape) != (n_heads, d_k, d_v):
        raise ValueError(
            f"Expected anchor state shape ({n_heads}, {d_k}, {d_v}), got {tuple(int(x) for x in st_cpu.shape)}"
        )
    packed_state = bytearray(st_cpu.numpy().tobytes())

    conv_shape: Optional[Tuple[int, ...]] = None
    if conv_state is not None:
        validate_live_recurrent_dtype(conv_state.dtype, context="live_step")
        cv_cpu = conv_state.detach().to(device="cpu", dtype=torch.float32).contiguous()
        conv_shape = tuple(int(x) for x in cv_cpu.shape)
        packed_conv = bytearray(cv_cpu.numpy().tobytes())
    else:
        packed_conv = bytearray()

    state_shape = tuple(int(x) for x in st_cpu.shape)
    meta_bytes = _canonical_anchor_metadata(
        anchor_id=anchor_id,
        branch_group_id=branch_group_id,
        step_stamp=step_stamp,
        n_heads=n_heads,
        d_k=d_k,
        d_v=d_v,
        state_shape=state_shape,
        conv_shape=conv_shape,
        decay_before_read=decay_before_read,
    )
    crc = _compute_crc32(meta_bytes, packed_state, packed_conv)
    return AnchorRecord(
        anchor_id=int(anchor_id),
        branch_group_id=str(branch_group_id),
        step_stamp=int(step_stamp),
        c_prefill=float(c_prefill),
        n_heads=int(n_heads),
        d_k=int(d_k),
        d_v=int(d_v),
        state_shape=state_shape,
        conv_shape=conv_shape,
        decay_before_read=bool(decay_before_read),
        packed_state=packed_state,
        packed_conv=packed_conv,
        metadata_bytes=meta_bytes,
        crc32_tag=crc,
        ref_count=1,
        exclusive_blocks=int(exclusive_blocks),
    )


def _advance_conv_state(
    conv_state: Optional[torch.Tensor],
    conv_in_t: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Return a newly allocated shifted conv state without mutating the source tensor."""
    if conv_state is None:
        return None
    if conv_in_t is None:
        return conv_state.clone()
    validate_live_recurrent_dtype(conv_in_t.dtype, context="live_step")
    if conv_state.ndim != 2:
        raise ValueError(f"conv_state must be 2D [conv_dim, d_conv], got {tuple(conv_state.shape)}")
    conv_dim, d_conv = int(conv_state.shape[0]), int(conv_state.shape[1])
    cin = conv_in_t.detach().to(device=conv_state.device, dtype=torch.float32).reshape(conv_dim, 1)
    if d_conv <= 1:
        return cin.clone()
    return torch.cat((conv_state[:, 1:], cin), dim=-1).contiguous()


@dataclass
class _RequestSlot:
    req_id: int
    branch_group_id: str
    anchor_id: int
    anchor_step: int
    l_stamp: float
    c_prefill: float
    ring_k: List[torch.Tensor] = field(default_factory=list)
    ring_v: List[torch.Tensor] = field(default_factory=list)
    ring_alpha: List[torch.Tensor] = field(default_factory=list)
    ring_beta: List[torch.Tensor] = field(default_factory=list)
    ring_conv_in: List[Optional[torch.Tensor]] = field(default_factory=list)

    @property
    def ring_len(self) -> int:
        return len(self.ring_k)

    @property
    def current_step(self) -> int:
        return self.anchor_step + len(self.ring_k)

    def ring_bytes(self) -> int:
        tot = 0
        for arr in (self.ring_k, self.ring_v, self.ring_alpha, self.ring_beta):
            for t in arr:
                tot += int(t.numel() * t.element_size())
        for t in self.ring_conv_in:
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot


class ReplaySSMBranchPool:
    """Copy-on-branch ReplaySSM manager with `< C=16` ring buffers and CRC32 anchors."""

    def __init__(
        self,
        *,
        n_heads: int,
        d_k: int,
        d_v: int,
        block_size: int = BLOCK_SIZE_C,
        decay_before_read: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        if int(n_heads) < 1 or int(d_k) < 1 or int(d_v) < 1:
            raise ValueError("n_heads, d_k, d_v must be >= 1")
        if int(block_size) != BLOCK_SIZE_C:
            raise ValueError(f"ReplaySSMBranchPool requires C={BLOCK_SIZE_C}, got {block_size}")
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.block_size = int(block_size)
        self.decay_before_read = bool(decay_before_read)
        self.device = device if device is not None else torch.device("cpu")

        self.conv_states: List[Optional[torch.Tensor]] = []
        self._anchors: Dict[int, AnchorRecord] = {}
        self._requests: Dict[int, _RequestSlot] = {}
        self._next_anchor_id: int = 1
        self._next_group_id: int = 1
        self._clock: int = 0

    def _ensure_conv_slot(self, req_id: int) -> None:
        while len(self.conv_states) <= int(req_id):
            self.conv_states.append(None)

    def _release_anchor_ref(self, anchor_id: int) -> None:
        anc = self._anchors.get(int(anchor_id))
        if anc is None:
            return
        anc.ref_count -= 1
        if anc.ref_count <= 0:
            del self._anchors[int(anchor_id)]

    def create_request(
        self,
        req_id: int,
        *,
        init_state: Optional[torch.Tensor] = None,
        init_conv_state: Optional[torch.Tensor] = None,
        branch_group_id: Optional[str] = None,
        c_prefill: float = 1.0,
        l_stamp: Optional[float] = None,
        step_stamp: int = 0,
    ) -> int:
        """Create a new request with a CRC32-protected checkpoint anchor."""
        rid = int(req_id)
        if rid < 0:
            raise ValueError(f"req_id must be >= 0, got {req_id}")
        if rid in self._requests:
            raise ValueError(f"Request {rid} already exists")

        self._ensure_conv_slot(rid)
        if init_state is None:
            st = torch.zeros((self.n_heads, self.d_k, self.d_v), dtype=torch.float32, device=self.device)
        else:
            st = init_state.detach().to(device=self.device, dtype=torch.float32)

        cv: Optional[torch.Tensor] = None
        if init_conv_state is not None:
            cv = init_conv_state.detach().to(device=self.device, dtype=torch.float32).clone()

        if branch_group_id is None:
            gid = f"bg_{self._next_group_id}"
            self._next_group_id += 1
        else:
            gid = str(branch_group_id)

        aid = self._next_anchor_id
        self._next_anchor_id += 1
        self._clock += 1
        stamp_val = float(self._clock if l_stamp is None else l_stamp)

        anc = _pack_anchor(
            anchor_id=aid,
            branch_group_id=gid,
            step_stamp=int(step_stamp),
            c_prefill=float(c_prefill),
            state=st,
            conv_state=cv,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            decay_before_read=self.decay_before_read,
        )
        self._anchors[aid] = anc
        self._requests[rid] = _RequestSlot(
            req_id=rid,
            branch_group_id=gid,
            anchor_id=aid,
            anchor_step=int(step_stamp),
            l_stamp=stamp_val,
            c_prefill=float(c_prefill),
        )
        self.conv_states[rid] = cv.clone() if cv is not None else None
        return aid

    def fork_branch(
        self,
        src_req_id: int,
        dst_req_id: int,
        *,
        c_prefill: Optional[float] = None,
        l_stamp: Optional[float] = None,
    ) -> str:
        """Fork ``dst_req_id`` from ``src_req_id`` via copy-on-branch anchor sharing."""
        src_id = int(src_req_id)
        dst_id = int(dst_req_id)
        if src_id not in self._requests:
            raise KeyError(f"Unknown source request {src_id}")
        if dst_id < 0:
            raise ValueError(f"dst_req_id must be >= 0, got {dst_id}")
        if dst_id in self._requests:
            raise ValueError(f"Destination request {dst_id} already exists")

        src = self._requests[src_id]
        anc = self._anchors[src.anchor_id]
        verify_anchor_crc32(anc)
        anc.ref_count += 1

        self._ensure_conv_slot(dst_id)
        self._clock += 1
        stamp_val = float(self._clock if l_stamp is None else l_stamp)
        src_cv = self.conv_states[src_id]
        self.conv_states[dst_id] = src_cv.clone() if src_cv is not None else None

        self._requests[dst_id] = _RequestSlot(
            req_id=dst_id,
            branch_group_id=src.branch_group_id,
            anchor_id=src.anchor_id,
            anchor_step=src.anchor_step,
            l_stamp=stamp_val,
            c_prefill=float(src.c_prefill if c_prefill is None else c_prefill),
            ring_k=[t.clone() for t in src.ring_k],
            ring_v=[t.clone() for t in src.ring_v],
            ring_alpha=[t.clone() for t in src.ring_alpha],
            ring_beta=[t.clone() for t in src.ring_beta],
            ring_conv_in=[t.clone() if t is not None else None for t in src.ring_conv_in],
        )
        return src.branch_group_id

    def get_anchor(self, req_id: int) -> AnchorRecord:
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        return self._anchors[self._requests[rid].anchor_id]

    def _replay_from_anchor(
        self,
        req: _RequestSlot,
        n_steps: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        anc = self._anchors[req.anchor_id]
        state, conv = _unpack_anchor(anc, device=self.device)
        s4 = state.unsqueeze(0)
        for idx in range(n_steps):
            s4, _ = dense_gdn_step(
                s4,
                req.ring_k[idx].unsqueeze(0),
                req.ring_v[idx].unsqueeze(0),
                req.ring_alpha[idx].unsqueeze(0),
                req.ring_beta[idx].unsqueeze(0),
                q_t=None,
                decay_before_read=self.decay_before_read,
            )
            conv = _advance_conv_state(conv, req.ring_conv_in[idx])
        return s4.squeeze(0), conv

    def commit_anchor(self, req_id: int) -> int:
        """Promote ``req_id``'s ring buffer into a fresh CRC32-verified anchor (copy-on-write)."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        req = self._requests[rid]
        new_state, new_conv = self._replay_from_anchor(req, req.ring_len)
        new_step = req.current_step

        old_aid = req.anchor_id
        new_aid = self._next_anchor_id
        self._next_anchor_id += 1

        new_anc = _pack_anchor(
            anchor_id=new_aid,
            branch_group_id=req.branch_group_id,
            step_stamp=new_step,
            c_prefill=req.c_prefill,
            state=new_state,
            conv_state=new_conv,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            decay_before_read=self.decay_before_read,
        )
        self._anchors[new_aid] = new_anc
        self._release_anchor_ref(old_aid)

        req.anchor_id = new_aid
        req.anchor_step = new_step
        req.ring_k.clear()
        req.ring_v.clear()
        req.ring_alpha.clear()
        req.ring_beta.clear()
        req.ring_conv_in.clear()
        self.conv_states[rid] = new_conv.clone() if new_conv is not None else None
        return new_aid

    def step(
        self,
        req_id: int,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        alpha_t: Union[float, torch.Tensor],
        beta_t: Union[float, torch.Tensor],
        *,
        conv_in_t: Optional[torch.Tensor] = None,
        q_t: Optional[torch.Tensor] = None,
        auto_commit_at_c: bool = True,
    ) -> Optional[torch.Tensor]:
        """Record one input step into ``req_id``'s ring buffer and atomically advance ``conv_states``."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        validate_live_recurrent_dtype(k_t.dtype, context="live_step")
        validate_live_recurrent_dtype(v_t.dtype, context="live_step")
        if q_t is not None:
            validate_live_recurrent_dtype(q_t.dtype, context="live_step")

        req = self._requests[rid]
        if req.ring_len >= self.block_size:
            self.commit_anchor(rid)

        k_h = k_t.detach().to(device=self.device, dtype=torch.float32).reshape(self.n_heads, self.d_k).clone()
        v_h = v_t.detach().to(device=self.device, dtype=torch.float32).reshape(self.n_heads, self.d_v).clone()

        if isinstance(alpha_t, torch.Tensor):
            a_h = alpha_t.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            if int(a_h.numel()) == 1:
                a_h = a_h.expand(self.n_heads).clone()
            elif int(a_h.numel()) != self.n_heads:
                raise ValueError(f"alpha_t incompatible with n_heads={self.n_heads}")
        else:
            a_h = torch.full((self.n_heads,), float(alpha_t), dtype=torch.float32, device=self.device)

        if isinstance(beta_t, torch.Tensor):
            b_h = beta_t.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            if int(b_h.numel()) == 1:
                b_h = b_h.expand(self.n_heads).clone()
            elif int(b_h.numel()) != self.n_heads:
                raise ValueError(f"beta_t incompatible with n_heads={self.n_heads}")
        else:
            b_h = torch.full((self.n_heads,), float(beta_t), dtype=torch.float32, device=self.device)

        cin = conv_in_t.detach().to(device=self.device, dtype=torch.float32).reshape(-1).clone() if conv_in_t is not None else None

        req.ring_k.append(k_h)
        req.ring_v.append(v_h)
        req.ring_alpha.append(a_h)
        req.ring_beta.append(b_h)
        req.ring_conv_in.append(cin)

        self.conv_states[rid] = _advance_conv_state(self.conv_states[rid], cin)
        self._clock += 1
        req.l_stamp = float(self._clock)

        out: Optional[torch.Tensor] = None
        if q_t is not None:
            st_cur, _ = self._replay_from_anchor(req, req.ring_len)
            q_h = q_t.detach().to(device=self.device, dtype=torch.float32).reshape(1, self.n_heads, self.d_k)
            out = torch.einsum("bhkv,bhk->bhv", st_cur.unsqueeze(0), q_h).squeeze(0)

        if auto_commit_at_c and req.ring_len == self.block_size:
            self.commit_anchor(rid)

        return out

    def materialize_state(self, req_id: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Verify CRC32 anchor and replay ``< C=16`` ring steps to materialize current state."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        req = self._requests[rid]
        return self._replay_from_anchor(req, req.ring_len)

    def rollback(self, req_id: int, target_step: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Roll back ``req_id`` within its ``< C=16`` window after fail-closed CRC32 verification."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        req = self._requests[rid]
        tgt = int(target_step)
        if tgt < req.anchor_step or tgt > req.current_step:
            raise ValueError(
                f"Rollback target_step={tgt} outside replay window [{req.anchor_step}, {req.current_step}]"
            )
        keep = tgt - req.anchor_step
        state, conv = self._replay_from_anchor(req, keep)

        del req.ring_k[keep:]
        del req.ring_v[keep:]
        del req.ring_alpha[keep:]
        del req.ring_beta[keep:]
        del req.ring_conv_in[keep:]
        self.conv_states[rid] = conv.clone() if conv is not None else None
        self._clock += 1
        req.l_stamp = float(self._clock)
        return state, conv

    def rollback_steps(self, req_id: int, n_back: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Roll back ``n_back`` steps from ``req_id``'s current step."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        req = self._requests[rid]
        if int(n_back) < 0:
            raise ValueError(f"n_back must be >= 0, got {n_back}")
        return self.rollback(rid, req.current_step - int(n_back))

    def unit_gds_score(self, req_id: int) -> float:
        """Compute FlashStates ``unit_gds`` score ``H(u)`` for ``req_id``."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        req = self._requests[rid]
        anc = self._anchors[req.anchor_id]
        excl_anchor = anc.exclusive_blocks if anc.ref_count <= 1 else 0
        excl_ring = 1 if req.ring_len > 0 else 0
        excl_total = excl_anchor + excl_ring
        return compute_unit_gds_score(req.l_stamp, req.c_prefill, excl_total)

    def select_eviction_victim(self) -> int:
        """Select active ``req_id`` with minimum FlashStates ``unit_gds`` score ``H(u)``."""
        if not self._requests:
            raise ValueError("Cannot select eviction victim from empty ReplaySSMBranchPool")
        return min(self._requests.keys(), key=lambda rid: (self.unit_gds_score(rid), rid))

    def evict_request(self, req_id: int) -> float:
        """Evict ``req_id``, decrementing shared anchor refcount and freeing exclusive storage."""
        rid = int(req_id)
        if rid not in self._requests:
            raise KeyError(f"Unknown request {rid}")
        score = self.unit_gds_score(rid)
        req = self._requests.pop(rid)
        self._release_anchor_ref(req.anchor_id)
        if rid < len(self.conv_states):
            self.conv_states[rid] = None
        return score

    def memory_report(self) -> Dict[str, Any]:
        """Report exact resident byte footprint vs full dense state cloning across active branches."""
        shared_anchor_bytes = sum(anc.packed_bytes() for anc in self._anchors.values())
        ring_buffer_bytes = sum(req.ring_bytes() for req in self._requests.values())
        conv_state_bytes = sum(
            int(cv.numel() * cv.element_size())
            for rid, cv in enumerate(self.conv_states)
            if cv is not None and rid in self._requests
        )
        replay_total = shared_anchor_bytes + ring_buffer_bytes + conv_state_bytes

        n_req = len(self._requests)
        per_dense_state = int(self.n_heads) * int(self.d_k) * int(self.d_v) * 4
        dense_cloning_bytes = n_req * per_dense_state + conv_state_bytes
        savings_bytes = max(0, dense_cloning_bytes - replay_total)
        savings_pct = (100.0 * float(savings_bytes) / float(dense_cloning_bytes)) if dense_cloning_bytes > 0 else 0.0

        return {
            "n_requests": int(n_req),
            "n_unique_anchors": int(len(self._anchors)),
            "kv_page_table_bytes": 0,
            "shared_anchor_bytes": int(shared_anchor_bytes),
            "ring_buffer_bytes": int(ring_buffer_bytes),
            "conv_state_bytes": int(conv_state_bytes),
            "replay_ssm_total_bytes": int(replay_total),
            "dense_cloning_baseline_bytes": int(dense_cloning_bytes),
            "memory_savings_bytes": int(savings_bytes),
            "memory_savings_pct": round(savings_pct, 4),
        }
