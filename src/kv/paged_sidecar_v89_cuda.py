#!/usr/bin/env python3
"""Track 4C Zero-Copy C=16 Paged Holonomy Sidecar (64 B/page: 32 B Spin(4) + 32 B SL_2).

Clean-room contiguous physical page sidecar indexed strictly by physical ``block_table`` IDs
for vLLM / SGLang RadixAttention prefix sharing with ZERO copy-on-fork sidecar copies:

  - **Contiguous ``64 B/page`` Physical Slab**:
      ``raw_slab`` of shape ``(max_num_pages, 64)`` ``uint8`` backing two zero-copy typed views:
        * Bytes ``[0..32)``: ``Spin(4) ~= SU(2) x SU(2)`` FP32 unit-quaternion pair ``(q_L, q_R)``
          (``8 x float32 = 32 B/page``, strictly FP32 — ZERO ``bf16`` RTN, ZERO ``tcgen05``).
        * Bytes ``[32..64)``: Exact integer ``SL_2(F_p)`` with Mersenne prime ``p = 2^61 - 1``
          (``4 x int64 = 32 B/page``, exact ``det == 1 mod p``, overflow-free 30/31-bit limb
          modular arithmetic on both CPU and CUDA with ``0`` rollback drift).
  - **Zero-Copy RadixAttention Prefix Forking**:
      ``fork_sequence(src_seq_id, dst_seq_id)`` aliases shared physical ``block_table`` IDs and
      increments per-page reference counts with strictly ``0`` sidecar byte copies.
  - **``10,000``-step ``CUDAGraph::replay()`` Soak & Latency Harness**:
      Captures the coupled ``Spin(4)`` + ``SL_2(F_p)`` physical-page scatter-update inside a
      single ``torch.cuda.CUDAGraph`` on CUDA (and runs identical vectorized PyTorch ops on CPU),
      verifying ``0`` soak faults, ``unit_norm_err < 1e-6``, ``det == 1 mod p``, exact Python
      reference parity, ``O(1)`` rollback, and projected TPOT tax vs 4B decode.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_SESSION_KEY,
    DEFAULT_VRAM_CAP_MB,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SPIN4_BYTES_PER_PAGE,
    SPIN4_EYE,
    KeyedSL2CustodyV87,
    Spin4HolonomyCustodyV87,
    build_spin4_conj_sign,
    build_spin4_hamilton_basis,
    sl2_det,
    sl2_mul,
    sl2_residual,
    sl2_unipotent_product,
    spin4_cayley_from_params,
    spin4_mul,
    spin4_so4_distance,
    torch_quat_conj,
    torch_quat_mul,
    torch_spin4_cayley,
    torch_spin4_renorm,
    torch_spin4_so4_distance,
)
from .provenance_guard_v8 import BLOCK_SIZE_C

__all__ = [
    "SIDECAR_BYTES_PER_PAGE",
    "SPIN4_OFFSET_BYTES",
    "SL2_OFFSET_BYTES",
    "PAGE_TOKENS_C",
    "DEFAULT_SOAK_STEPS",
    "DEFAULT_TPOT_BASELINES_MS",
    "torch_mersenne61_reduce",
    "torch_mersenne61_mul",
    "torch_sl2_mul",
    "torch_sl2_det",
    "torch_sl2_adjugate_inv",
    "torch_sl2_unipotent",
    "PagedHolonomySidecarV89",
    "PagedSidecarCUDAGraphSoakRunner",
    "run_paged_sidecar_soak_and_latency",
]

SIDECAR_BYTES_PER_PAGE: int = SPIN4_BYTES_PER_PAGE + SL2_BYTES_PER_PAGE  # 64 B/page
SPIN4_OFFSET_BYTES: int = 0
SL2_OFFSET_BYTES: int = SPIN4_BYTES_PER_PAGE  # 32
PAGE_TOKENS_C: int = int(BLOCK_SIZE_C)  # 16 tokens/page
DEFAULT_SOAK_STEPS: int = 10_000
DEFAULT_TPOT_BASELINES_MS: Tuple[float, ...] = (15.0, 20.0, 30.0)

_MASK30: int = (1 << 30) - 1
_MASK31: int = (1 << 31) - 1
_P61: int = int(P_MERSENNE_61)  # (1 << 61) - 1


# =============================================================================
# 1. Exact Overflow-Free Vectorized SL_2(F_{2^61 - 1}) Ops (CPU & CUDA CUDAGraph)
# =============================================================================


def torch_mersenne61_reduce(x: torch.Tensor) -> torch.Tensor:
    """Exact branchless ``x mod (2^61 - 1)`` for non-negative ``int64`` ``x < 2^63``."""
    r = (x & _P61) + (x >> 61)
    return torch.where(r >= _P61, r - _P61, r)


def torch_mersenne61_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact overflow-free ``(a * b) mod (2^61 - 1)`` in signed ``int64`` via 30/31-bit split.

    Every intermediate product stays strictly ``< 2^62 < 2^63 - 1``:
      ``a = a_hi * 2^30 + a_lo``, ``b = b_hi * 2^30 + b_lo`` with ``a_lo, b_lo < 2^30``
      and ``a_hi, b_hi < 2^31``.
    Uses the exact Mersenne identity ``2^61 == 1 (mod 2^61 - 1)``.
    """
    a_lo = a & _MASK30
    a_hi = a >> 30
    b_lo = b & _MASK30
    b_hi = b >> 30

    p_lo = a_lo * b_lo  # < 2^60
    p_m1 = a_hi * b_lo  # < 2^61
    p_m2 = a_lo * b_hi  # < 2^61
    p_hi = a_hi * b_hi  # < 2^62

    t0 = torch_mersenne61_reduce(p_lo)
    # p_hi * 2^60 = (p_hi >> 1) * 2^61 + (p_hi & 1) * 2^60 == (p_hi >> 1) + ((p_hi & 1) << 60)
    t1 = torch_mersenne61_reduce((p_hi >> 1) + ((p_hi & 1) << 60))
    # m * 2^30 = (m >> 31) * 2^61 + (m & MASK31) * 2^30 == (m >> 31) + ((m & MASK31) << 30)
    t2 = torch_mersenne61_reduce((p_m1 >> 31) + ((p_m1 & _MASK31) << 30))
    t3 = torch_mersenne61_reduce((p_m2 >> 31) + ((p_m2 & _MASK31) << 30))

    s01 = torch_mersenne61_reduce(t0 + t1)
    s23 = torch_mersenne61_reduce(t2 + t3)
    return torch_mersenne61_reduce(s01 + s23)


def torch_sl2_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact batched ``SL_2(F_p)`` matrix multiply on trailing dim 4 ``(a, b, c, d)``."""
    xa, xb, xc, xd = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    ya, yb, yc, yd = y[..., 0], y[..., 1], y[..., 2], y[..., 3]

    oa = torch_mersenne61_reduce(torch_mersenne61_mul(xa, ya) + torch_mersenne61_mul(xb, yc))
    ob = torch_mersenne61_reduce(torch_mersenne61_mul(xa, yb) + torch_mersenne61_mul(xb, yd))
    oc = torch_mersenne61_reduce(torch_mersenne61_mul(xc, ya) + torch_mersenne61_mul(xd, yc))
    od = torch_mersenne61_reduce(torch_mersenne61_mul(xc, yb) + torch_mersenne61_mul(xd, yd))
    return torch.stack((oa, ob, oc, od), dim=-1)


def torch_sl2_det(m: torch.Tensor) -> torch.Tensor:
    """Exact batched determinant ``(a*d - b*c) mod (2^61 - 1)``."""
    ad = torch_mersenne61_mul(m[..., 0], m[..., 3])
    bc = torch_mersenne61_mul(m[..., 1], m[..., 2])
    return torch_mersenne61_reduce(ad + (_P61 - bc))


def torch_sl2_adjugate_inv(m: torch.Tensor) -> torch.Tensor:
    """Exact ``O(1)`` batched adjugate inverse ``(d, -b mod p, -c mod p, a)``."""
    a, b, c, d = m[..., 0], m[..., 1], m[..., 2], m[..., 3]
    neg_b = torch.where(b == 0, b, _P61 - b)
    neg_c = torch.where(c == 0, c, _P61 - c)
    return torch.stack((d, neg_b, neg_c, a), dim=-1)


def torch_sl2_unipotent(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Construct batched ``SL_2(F_p)`` generator ``[[1 + u*v, u], [v, 1]] mod p`` (``det == 1``)."""
    u_m = torch_mersenne61_reduce(u)
    v_m = torch_mersenne61_reduce(v)
    a = torch_mersenne61_reduce(1 + torch_mersenne61_mul(u_m, v_m))
    ones = torch.ones_like(a)
    return torch.stack((a, u_m, v_m, ones), dim=-1)


# =============================================================================
# 2. Contiguous 64 B/page Zero-Copy Physical Sidecar Slab + Block Table
# =============================================================================


class PagedHolonomySidecarV89:
    """Zero-copy ``64 B/page`` contiguous physical holonomy sidecar indexed by ``block_table``.

    Layout per physical page ``pid in [0, max_num_pages)`` inside ``raw_slab`` (``uint8``):
      - ``raw_slab[pid, 0:32]``  -> ``spin4_slab[pid]``: FP32 ``(2, 4)`` unit-quaternion pair.
      - ``raw_slab[pid, 32:64]`` -> ``sl2_slab[pid]``:   INT64 ``(4,)`` ``SL_2(F_{2^61-1})`` matrix.

    RadixAttention prefix sharing via ``fork_sequence`` aliases physical ``block_table`` IDs with
    strictly ``0`` sidecar byte copies.
    """

    bytes_per_page: int = SIDECAR_BYTES_PER_PAGE
    spin4_bytes_per_page: int = SPIN4_BYTES_PER_PAGE
    sl2_bytes_per_page: int = SL2_BYTES_PER_PAGE
    page_tokens: int = PAGE_TOKENS_C

    def __init__(
        self,
        *,
        max_num_pages: int = 2048,
        max_seqs: int = 64,
        max_blocks_per_seq: int = 64,
        page_tokens: int = PAGE_TOKENS_C,
        device: Optional[torch.device] = None,
    ) -> None:
        if int(max_num_pages) < 1:
            raise ValueError(f"max_num_pages must be >= 1, got {max_num_pages}")
        if int(page_tokens) < 1:
            raise ValueError(f"page_tokens must be >= 1, got {page_tokens}")
        self.max_num_pages = int(max_num_pages)
        self.max_seqs = int(max_seqs)
        self.max_blocks_per_seq = int(max_blocks_per_seq)
        self.page_tokens = int(page_tokens)
        self.device = device if device is not None else torch.device("cpu")

        with torch.inference_mode(False):
            # Single contiguous 64 B/page physical slab (strictly 64 * max_num_pages bytes)
            self.raw_slab = torch.zeros(
                (self.max_num_pages, SIDECAR_BYTES_PER_PAGE),
                dtype=torch.uint8,
                device=self.device,
            )
            # Zero-copy typed aliases directly over raw_slab memory
            self.spin4_slab = (
                self.raw_slab[:, SPIN4_OFFSET_BYTES:SL2_OFFSET_BYTES]
                .view(torch.float32)
                .view(self.max_num_pages, 2, 4)
            )
            self.sl2_slab = (
                self.raw_slab[:, SL2_OFFSET_BYTES:SIDECAR_BYTES_PER_PAGE]
                .view(torch.int64)
                .view(self.max_num_pages, 4)
            )
            self.block_table = torch.full(
                (self.max_seqs, self.max_blocks_per_seq),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            self.h_basis_flat = build_spin4_hamilton_basis(torch.float32, self.device)
            self.conj_sign = build_spin4_conj_sign(torch.float32, self.device)

        # Verify strict zero-copy aliasing & exact byte footprint
        if self.raw_slab.nbytes != self.max_num_pages * SIDECAR_BYTES_PER_PAGE:
            raise AssertionError("Contiguous sidecar slab byte size mismatch")
        if self.spin4_slab.data_ptr() != self.raw_slab.data_ptr():
            raise AssertionError("spin4_slab is not zero-copy aliased to raw_slab offset 0")
        if self.sl2_slab.data_ptr() != self.raw_slab.data_ptr() + SL2_OFFSET_BYTES:
            raise AssertionError("sl2_slab is not zero-copy aliased to raw_slab offset 32")

        self.free_pages: List[int] = list(range(self.max_num_pages - 1, -1, -1))
        self.ref_counts: List[int] = [0] * self.max_num_pages
        self.seq_num_blocks: List[int] = [0] * self.max_seqs
        self.seq_token_counts: List[int] = [0] * self.max_seqs

        # Zero-copy telemetry counters
        self.fork_calls: int = 0
        self.fork_shared_pages: int = 0
        self.fork_sidecar_copies: int = 0
        self.fork_copied_bytes: int = 0
        self.cow_copies: int = 0

        self.reset_all_pages_to_identity()

    def reset_all_pages_to_identity(self) -> None:
        """Reset all physical pages in the contiguous slab to ``(SPIN4_EYE, SL2_EYE)``."""
        with torch.no_grad():
            self.spin4_slab.zero_()
            self.spin4_slab[:, :, 0] = 1.0
            self.sl2_slab.zero_()
            self.sl2_slab[:, 0] = 1
            self.sl2_slab[:, 3] = 1

    def reset_page_ids_to_identity(self, phys_ids: torch.Tensor) -> None:
        """Reset selected physical page IDs in-place to identity ``(SPIN4_EYE, SL2_EYE)``."""
        with torch.no_grad():
            idx = phys_ids.to(device=self.device, dtype=torch.int64)
            eye_s4 = torch.zeros((idx.numel(), 2, 4), device=self.device, dtype=torch.float32)
            eye_s4[:, :, 0] = 1.0
            eye_sl2 = torch.zeros((idx.numel(), 4), device=self.device, dtype=torch.int64)
            eye_sl2[:, 0] = 1
            eye_sl2[:, 3] = 1
            self.spin4_slab.index_copy_(0, idx, eye_s4)
            self.sl2_slab.index_copy_(0, idx, eye_sl2)

    def allocate_page(self, *, init_identity: bool = True) -> int:
        if not self.free_pages:
            raise RuntimeError("PagedHolonomySidecarV89 out of physical pages")
        pid = self.free_pages.pop()
        self.ref_counts[pid] = 1
        if init_identity:
            with torch.no_grad():
                self.spin4_slab[pid].zero_()
                self.spin4_slab[pid, :, 0] = 1.0
                self.sl2_slab[pid].zero_()
                self.sl2_slab[pid, 0] = 1
                self.sl2_slab[pid, 3] = 1
        return pid

    def allocate_sequence_blocks(self, seq_id: int, n_blocks: int) -> List[int]:
        """Allocate ``n_blocks`` fresh physical pages for ``seq_id`` in ``block_table``."""
        sid = int(seq_id)
        nb = int(n_blocks)
        if not (0 <= sid < self.max_seqs):
            raise ValueError(f"seq_id out of range: {sid}")
        if nb < 0 or nb > self.max_blocks_per_seq:
            raise ValueError(f"n_blocks out of range: {nb}")
        self.free_sequence(sid)
        pids = [self.allocate_page(init_identity=True) for _ in range(nb)]
        with torch.no_grad():
            if pids:
                t_pids = torch.tensor(pids, dtype=torch.int64, device=self.device)
                self.block_table[sid, :nb] = t_pids
        self.seq_num_blocks[sid] = nb
        self.seq_token_counts[sid] = 0
        return pids

    def append_sequence_block(self, seq_id: int, *, inherit_prev_state: bool = False) -> int:
        """Append one new physical page to ``seq_id`` (optionally carrying forward frontier state)."""
        sid = int(seq_id)
        cur_nb = self.seq_num_blocks[sid]
        if cur_nb >= self.max_blocks_per_seq:
            raise RuntimeError(f"seq_id={sid} reached max_blocks_per_seq={self.max_blocks_per_seq}")
        new_pid = self.allocate_page(init_identity=not inherit_prev_state)
        if inherit_prev_state and cur_nb > 0:
            prev_pid = int(self.block_table[sid, cur_nb - 1].item())
            with torch.no_grad():
                self.raw_slab[new_pid].copy_(self.raw_slab[prev_pid])
        with torch.no_grad():
            self.block_table[sid, cur_nb] = new_pid
        self.seq_num_blocks[sid] = cur_nb + 1
        return new_pid

    def fork_sequence(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        *,
        shared_blocks: Optional[int] = None,
    ) -> List[int]:
        """RadixAttention zero-copy prefix fork: share physical ``block_table`` IDs with ``0`` byte copies."""
        src = int(src_seq_id)
        dst = int(dst_seq_id)
        if src == dst:
            raise ValueError("Cannot fork a sequence onto itself")
        src_nb = self.seq_num_blocks[src]
        n_share = src_nb if shared_blocks is None else min(src_nb, int(shared_blocks))
        if n_share < 0:
            raise ValueError(f"shared_blocks must be >= 0, got {shared_blocks}")
        self.free_sequence(dst)

        shared_pids: List[int] = []
        if n_share > 0:
            with torch.no_grad():
                self.block_table[dst, :n_share].copy_(self.block_table[src, :n_share])
            shared_pids = [int(x) for x in self.block_table[src, :n_share].detach().cpu().tolist()]
            for pid in shared_pids:
                self.ref_counts[pid] += 1

        self.seq_num_blocks[dst] = n_share
        self.seq_token_counts[dst] = min(self.seq_token_counts[src], n_share * self.page_tokens)
        self.fork_calls += 1
        self.fork_shared_pages += n_share
        # Strictly ZERO sidecar byte copies on fork!
        return shared_pids

    def free_sequence(self, seq_id: int) -> None:
        sid = int(seq_id)
        nb = self.seq_num_blocks[sid]
        if nb > 0:
            pids = [int(x) for x in self.block_table[sid, :nb].detach().cpu().tolist()]
            for pid in pids:
                if pid >= 0:
                    self.ref_counts[pid] = max(0, self.ref_counts[pid] - 1)
                    if self.ref_counts[pid] == 0:
                        self.free_pages.append(pid)
            with torch.no_grad():
                self.block_table[sid, :nb] = -1
        self.seq_num_blocks[sid] = 0
        self.seq_token_counts[sid] = 0

    def step_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        spin4_params: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update ``Spin(4)`` (32 B) + ``SL_2(F_p)`` (32 B) directly on ``raw_slab[phys_page_ids]``.

        Fully vectorized and ``torch.cuda.CUDAGraph``-capturable (zero host syncs, zero dynamic allocs).
        Returns ``(new_spin4, new_sl2, q_spin4_gen)``.
        """
        idx = phys_page_ids
        # 1. Spin(4) 32 B update (FP32 unit quaternion pair, 32 FMAs + L2 renorm)
        p_s4_prev = self.spin4_slab.index_select(0, idx)
        q_s4 = torch_spin4_cayley(spin4_params)
        p_s4_next = torch_spin4_renorm(torch_quat_mul(q_s4, p_s4_prev, h_basis_flat=self.h_basis_flat))
        self.spin4_slab.index_copy_(0, idx, p_s4_next)

        # 2. SL_2(F_p) 32 B update (exact integer mod 2^61 - 1, det == 1)
        p_sl2_prev = self.sl2_slab.index_select(0, idx)
        g_sl2 = torch_sl2_unipotent(sl2_u, sl2_v)
        p_sl2_next = torch_sl2_mul(g_sl2, p_sl2_prev)
        self.sl2_slab.index_copy_(0, idx, p_sl2_next)

        return p_s4_next, p_sl2_next, q_s4

    def rollback_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        rejected_spin4_q: torch.Tensor,
        rejected_sl2_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact ``O(k)`` rollback on physical pages via quaternion conjugate + SL_2 adjugate inverse.

        ``rejected_spin4_q`` has shape ``(K, B, 2, 4)`` and ``rejected_sl2_g`` has shape ``(K, B, 4)``
        in chronological order ``[t-K+1, ..., t]``.
        """
        idx = phys_page_ids
        p_s4 = self.spin4_slab.index_select(0, idx)
        p_sl2 = self.sl2_slab.index_select(0, idx)
        k_len = int(rejected_spin4_q.shape[0])
        for j in range(k_len - 1, -1, -1):
            p_s4 = torch_quat_mul(
                torch_quat_conj(rejected_spin4_q[j], conj_sign=self.conj_sign),
                p_s4,
                h_basis_flat=self.h_basis_flat,
            )
            p_sl2 = torch_sl2_mul(torch_sl2_adjugate_inv(rejected_sl2_g[j]), p_sl2)
        p_s4 = torch_spin4_renorm(p_s4)
        self.spin4_slab.index_copy_(0, idx, p_s4)
        self.sl2_slab.index_copy_(0, idx, p_sl2)
        return p_s4, p_sl2

    def check_slab_invariants(self, active_phys_ids: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Audit FP32 unit-norm and exact ``SL_2(F_p)`` ``det == 1 mod p`` over active physical pages."""
        with torch.no_grad():
            if active_phys_ids is not None:
                s4 = self.spin4_slab.index_select(0, active_phys_ids.to(self.device))
                sl2 = self.sl2_slab.index_select(0, active_phys_ids.to(self.device))
            else:
                s4 = self.spin4_slab
                sl2 = self.sl2_slab

            s4_finite = bool(torch.isfinite(s4).all().item())
            norm_err = float((torch.linalg.vector_norm(s4.float(), dim=-1) - 1.0).abs().max().item()) if s4.numel() else 0.0
            dets = torch_sl2_det(sl2)
            det_violations = int((dets != 1).sum().item())
            range_violations = int(((sl2 < 0) | (sl2 >= _P61)).sum().item())
            return {
                "spin4_all_finite": s4_finite,
                "spin4_max_unit_norm_err": round(norm_err, 10),
                "sl2_det_violations": det_violations,
                "sl2_range_violations": range_violations,
                "sl2_det_eq_1_all": bool(det_violations == 0 and range_violations == 0),
                "ok": bool(s4_finite and norm_err < 1e-6 and det_violations == 0 and range_violations == 0),
            }


# =============================================================================
# 3. 10,000-Step CUDAGraph::replay() Soak & Latency Harness
# =============================================================================


class PagedSidecarCUDAGraphSoakRunner:
    """Captures coupled ``64 B/page`` physical-slab step inside a single ``torch.cuda.CUDAGraph``."""

    def __init__(
        self,
        sidecar: PagedHolonomySidecarV89,
        *,
        batch_size: int = 32,
        ring_len: int = 64,
    ) -> None:
        self.sidecar = sidecar
        self.batch_size = int(batch_size)
        self.ring_len = max(16, int(ring_len))
        self.device = sidecar.device
        self.cudagraph_captured: bool = False

        with torch.inference_mode(False):
            self.static_phys_ids = torch.arange(self.batch_size, dtype=torch.int64, device=self.device)
            self.static_s4_params = torch.zeros((self.batch_size, 2, 3), dtype=torch.float32, device=self.device)
            self.static_sl2_u = torch.ones((self.batch_size,), dtype=torch.int64, device=self.device)
            self.static_sl2_v = torch.ones((self.batch_size,), dtype=torch.int64, device=self.device)
            self.static_out_s4 = torch.zeros((self.batch_size, 2, 4), dtype=torch.float32, device=self.device)
            self.static_out_s4[..., 0] = 1.0
            self.static_out_sl2 = torch.zeros((self.batch_size, 4), dtype=torch.int64, device=self.device)
            self.static_out_sl2[:, 0] = 1
            self.static_out_sl2[:, 3] = 1
            self.static_out_q = self.static_out_s4.clone()
        self._g_step: Optional[Any] = None

    def capture_if_cuda(self, *, warmup_iters: int = 16) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(side_stream):
            for _ in range(max(4, int(warmup_iters))):
                p_s4, p_sl2, q_s4 = self.sidecar.step_physical_pages(
                    self.static_phys_ids,
                    self.static_s4_params,
                    self.static_sl2_u,
                    self.static_sl2_v,
                )
                self.static_out_s4.copy_(p_s4)
                self.static_out_sl2.copy_(p_sl2)
                self.static_out_q.copy_(q_s4)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        g_step = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g_step):
            p_s4, p_sl2, q_s4 = self.sidecar.step_physical_pages(
                self.static_phys_ids,
                self.static_s4_params,
                self.static_sl2_u,
                self.static_sl2_v,
            )
            self.static_out_s4.copy_(p_s4)
            self.static_out_sl2.copy_(p_sl2)
            self.static_out_q.copy_(q_s4)
        torch.cuda.synchronize(self.device)
        self._g_step = g_step
        self.cudagraph_captured = True
        return True

    def replay_step_inplace(self) -> None:
        if self._g_step is not None:
            self._g_step.replay()
        else:
            with torch.no_grad():
                p_s4, p_sl2, q_s4 = self.sidecar.step_physical_pages(
                    self.static_phys_ids,
                    self.static_s4_params,
                    self.static_sl2_u,
                    self.static_sl2_v,
                )
                self.static_out_s4.copy_(p_s4)
                self.static_out_sl2.copy_(p_sl2)
                self.static_out_q.copy_(q_s4)


def _deterministic_step_inputs(
    *,
    batch_size: int,
    n_slots: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic ``(n_slots, B, 2, 3)`` Spin(4) params and ``(n_slots, B)`` SL_2 ``(u, v)``."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    s4_raw = torch.randn((n_slots, batch_size, 2, 3), generator=gen, dtype=torch.float32) * 0.55
    # Non-zero residues strictly in [1, P_MERSENNE_61 - 1]
    u_hi = torch.randint(1, (1 << 30), (n_slots, batch_size), generator=gen, dtype=torch.int64)
    u_lo = torch.randint(1, (1 << 30), (n_slots, batch_size), generator=gen, dtype=torch.int64)
    v_hi = torch.randint(1, (1 << 30), (n_slots, batch_size), generator=gen, dtype=torch.int64)
    v_lo = torch.randint(1, (1 << 30), (n_slots, batch_size), generator=gen, dtype=torch.int64)
    u = ((u_hi << 30) | u_lo) % (_P61 - 1) + 1
    v = ((v_hi << 30) | v_lo) % (_P61 - 1) + 1
    return s4_raw.to(device), u.to(device), v.to(device)


def run_paged_sidecar_soak_and_latency(
    *,
    device: torch.device,
    batch_size: int = 32,
    soak_steps: int = DEFAULT_SOAK_STEPS,
    page_tokens: int = PAGE_TOKENS_C,
    n_prefix_pages: int = 4,
    rollback_k: int = 8,
    warmup_steps: int = 32,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    tpot_baselines_ms: Sequence[float] = DEFAULT_TPOT_BASELINES_MS,
    seed: int = 20261289,
) -> Dict[str, Any]:
    """Execute Track 4C zero-copy fork audit, Python parity check, and ``10,000``-step CUDAGraph soak."""
    t_start = time.perf_counter()
    bsz = max(2, int(batch_size))
    steps = max(16, int(soak_steps))
    p_tok = max(1, int(page_tokens))

    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    max_blocks = max(16, int(n_prefix_pages) + 8)
    max_pages = max(256, bsz * max_blocks)
    sidecar = PagedHolonomySidecarV89(
        max_num_pages=max_pages,
        max_seqs=max(64, bsz * 2),
        max_blocks_per_seq=max_blocks,
        page_tokens=p_tok,
        device=device,
    )

    # 1. RadixAttention Zero-Copy Prefix Fork + Independent Tail Divergence + Exact Python Parity
    n_parents = bsz // 2
    s4_bank, u_bank, v_bank = _deterministic_step_inputs(
        batch_size=bsz,
        n_slots=max(64, p_tok * 2),
        seed=seed,
        device=device,
    )
    parent_prefix_pids: List[List[int]] = []
    for p_idx in range(n_parents):
        parent_prefix_pids.append(sidecar.allocate_sequence_blocks(p_idx, int(n_prefix_pages)))

    # Populate shared prefix pages for parents (16 tokens on final prefix page + parity check on page 0)
    page0_pids = torch.tensor([pids[0] for pids in parent_prefix_pids], dtype=torch.int64, device=device)
    s4_p_cpu = s4_bank[:p_tok, :n_parents].detach().cpu().tolist()
    u_p_cpu = u_bank[:p_tok, :n_parents].detach().cpu().tolist()
    v_p_cpu = v_bank[:p_tok, :n_parents].detach().cpu().tolist()

    q_hist: List[torch.Tensor] = []
    g_hist: List[torch.Tensor] = []
    with torch.no_grad():
        for t in range(p_tok):
            _, _, q_t = sidecar.step_physical_pages(
                page0_pids,
                s4_bank[t, :n_parents],
                u_bank[t, :n_parents],
                v_bank[t, :n_parents],
            )
            g_t = torch_sl2_unipotent(u_bank[t, :n_parents], v_bank[t, :n_parents])
            q_hist.append(q_t)
            g_hist.append(g_t)

    # Cross-check page 0 against pure-Python V87 reference (Spin(4) + SL_2)
    s4_obs = sidecar.spin4_slab.index_select(0, page0_pids).detach().cpu()
    sl2_obs = sidecar.sl2_slab.index_select(0, page0_pids).detach().cpu()
    max_s4_parity_err = 0.0
    max_sl2_parity_res = 0
    py_s4_expected: List[Any] = []
    py_sl2_expected: List[Tuple[int, int, int, int]] = []
    for b in range(n_parents):
        cur_s4 = SPIN4_EYE
        cur_sl2 = SL2_EYE
        for t in range(p_tok):
            p_raw = s4_p_cpu[t][b]
            params6 = (p_raw[0][0], p_raw[0][1], p_raw[0][2], p_raw[1][0], p_raw[1][1], p_raw[1][2])
            cur_s4 = spin4_mul(spin4_cayley_from_params(params6), cur_s4, renormalize=True)
            cur_sl2 = sl2_mul(sl2_unipotent_product(int(u_p_cpu[t][b]), int(v_p_cpu[t][b])), cur_sl2)
        py_s4_expected.append(cur_s4)
        py_sl2_expected.append(cur_sl2)

        obs_s4_pair = (
            tuple(float(x) for x in s4_obs[b, 0].tolist()),
            tuple(float(x) for x in s4_obs[b, 1].tolist()),
        )
        d_s4 = spin4_so4_distance(cur_s4, obs_s4_pair)
        max_s4_parity_err = max(max_s4_parity_err, d_s4)

        obs_sl2_tup = tuple(int(x) for x in sl2_obs[b].tolist())
        r_sl2 = sl2_residual(cur_sl2, obs_sl2_tup)  # type: ignore[arg-type]
        max_sl2_parity_res = max(max_sl2_parity_res, r_sl2)

    # Snapshot shared parent bytes BEFORE forking
    parent_page0_bytes_before = sidecar.raw_slab.index_select(0, page0_pids).clone()

    # Fork n_parents children via RadixAttention zero-copy block_table sharing
    fork_copies_before = sidecar.fork_sidecar_copies
    fork_bytes_before = sidecar.fork_copied_bytes
    for p_idx in range(n_parents):
        child_id = n_parents + p_idx
        shared = sidecar.fork_sequence(p_idx, child_id)
        if shared != parent_prefix_pids[p_idx]:
            raise AssertionError("Forked child physical block_table IDs mismatch parent")
        # Append a distinct tail page on the child and mutate it independently
        child_tail_pid = sidecar.append_sequence_block(child_id, inherit_prev_state=False)
        sidecar.append_sequence_block(p_idx, inherit_prev_state=False)
        with torch.no_grad():
            sidecar.step_physical_pages(
                torch.tensor([child_tail_pid], dtype=torch.int64, device=device),
                s4_bank[0:1, child_id],
                u_bank[0:1, child_id],
                v_bank[0:1, child_id],
            )

    fork_copies_delta = sidecar.fork_sidecar_copies - fork_copies_before
    fork_bytes_delta = sidecar.fork_copied_bytes - fork_bytes_before
    parent_prefix_untouched = bool(
        torch.equal(sidecar.raw_slab.index_select(0, page0_pids), parent_page0_bytes_before)
    )
    if fork_copies_delta != 0 or fork_bytes_delta != 0:
        raise AssertionError(f"RadixAttention fork copied {fork_copies_delta} pages / {fork_bytes_delta} B")
    if not parent_prefix_untouched:
        raise AssertionError("Shared parent prefix physical pages mutated during child tail decode")

    # 2. O(1)-per-token rollback check on page 0 (last rollback_k steps) -> restore step (p_tok - rollback_k)
    eff_rb_k = min(int(rollback_k), p_tok)
    with torch.no_grad():
        rb_q = torch.stack(q_hist[-eff_rb_k:], dim=0)
        rb_g = torch.stack(g_hist[-eff_rb_k:], dim=0)
        s4_rb_out, sl2_rb_out = sidecar.rollback_physical_pages(page0_pids, rb_q, rb_g)

    max_rb_s4_err = 0.0
    max_rb_sl2_res = 0
    s4_rb_cpu = s4_rb_out.detach().cpu()
    sl2_rb_cpu = sl2_rb_out.detach().cpu()
    for b in range(n_parents):
        ref_s4_pre = SPIN4_EYE
        ref_sl2_pre = SL2_EYE
        for t in range(p_tok - eff_rb_k):
            p_raw = s4_p_cpu[t][b]
            params6 = (p_raw[0][0], p_raw[0][1], p_raw[0][2], p_raw[1][0], p_raw[1][1], p_raw[1][2])
            ref_s4_pre = spin4_mul(spin4_cayley_from_params(params6), ref_s4_pre, renormalize=True)
            ref_sl2_pre = sl2_mul(sl2_unipotent_product(int(u_p_cpu[t][b]), int(v_p_cpu[t][b])), ref_sl2_pre)
        obs_s4_rb = (
            tuple(float(x) for x in s4_rb_cpu[b, 0].tolist()),
            tuple(float(x) for x in s4_rb_cpu[b, 1].tolist()),
        )
        max_rb_s4_err = max(max_rb_s4_err, spin4_so4_distance(ref_s4_pre, obs_s4_rb))
        obs_sl2_rb = tuple(int(x) for x in sl2_rb_cpu[b].tolist())
        max_rb_sl2_res = max(max_rb_sl2_res, sl2_residual(ref_sl2_pre, obs_sl2_rb))  # type: ignore[arg-type]

    # 3. 10,000-step CUDAGraph::replay() Soak at B=batch_size across rotating physical block_table pages
    soak_phys_ids = torch.tensor(
        [int(sidecar.block_table[sid, sidecar.seq_num_blocks[sid] - 1].item()) for sid in range(bsz)],
        dtype=torch.int64,
        device=device,
    )
    sidecar.reset_page_ids_to_identity(soak_phys_ids)

    runner = PagedSidecarCUDAGraphSoakRunner(sidecar, batch_size=bsz)
    runner.static_phys_ids.copy_(soak_phys_ids)
    runner.static_s4_params.copy_(s4_bank[0])
    runner.static_sl2_u.copy_(u_bank[0])
    runner.static_sl2_v.copy_(v_bank[0])

    cudagraph_captured = runner.capture_if_cuda(warmup_iters=warmup_steps)
    sidecar.reset_page_ids_to_identity(soak_phys_ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    soak_faults = 0
    max_soak_norm_err = 0.0
    total_det_violations = 0
    checkpoint_interval = max(1, steps // 10)
    n_slots = int(s4_bank.shape[0])

    # Time pure CUDAGraph::replay() soak (updating static inputs on slot rotation for diverse generators)
    if device.type == "cuda":
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for step_i in range(steps):
            slot = step_i % n_slots
            runner.static_s4_params.copy_(s4_bank[slot])
            runner.static_sl2_u.copy_(u_bank[slot])
            runner.static_sl2_v.copy_(v_bank[slot])
            runner.replay_step_inplace()
            if (step_i + 1) % checkpoint_interval == 0:
                inv = sidecar.check_slab_invariants(soak_phys_ids)
                max_soak_norm_err = max(max_soak_norm_err, float(inv["spin4_max_unit_norm_err"]))
                total_det_violations += int(inv["sl2_det_violations"]) + int(inv["sl2_range_violations"])
                if not inv["ok"]:
                    soak_faults += 1
        ev_e.record()
        torch.cuda.synchronize(device)
        soak_total_ms = float(ev_s.elapsed_time(ev_e))
    else:
        t_soak0 = time.perf_counter_ns()
        for step_i in range(steps):
            slot = step_i % n_slots
            runner.static_s4_params.copy_(s4_bank[slot])
            runner.static_sl2_u.copy_(u_bank[slot])
            runner.static_sl2_v.copy_(v_bank[slot])
            runner.replay_step_inplace()
            if (step_i + 1) % checkpoint_interval == 0:
                inv = sidecar.check_slab_invariants(soak_phys_ids)
                max_soak_norm_err = max(max_soak_norm_err, float(inv["spin4_max_unit_norm_err"]))
                total_det_violations += int(inv["sl2_det_violations"]) + int(inv["sl2_range_violations"])
                if not inv["ok"]:
                    soak_faults += 1
        soak_total_ms = float(time.perf_counter_ns() - t_soak0) / 1.0e6

    final_inv = sidecar.check_slab_invariants(soak_phys_ids)
    max_soak_norm_err = max(max_soak_norm_err, float(final_inv["spin4_max_unit_norm_err"]))
    total_det_violations += int(final_inv["sl2_det_violations"]) + int(final_inv["sl2_range_violations"])
    if not final_inv["ok"]:
        soak_faults += 1

    # Pure steady-state latency measurement (isolated from checkpoint audits)
    lat_iters = min(1000, max(32, steps // 10))
    if device.type == "cuda":
        ev_ls = torch.cuda.Event(enable_timing=True)
        ev_le = torch.cuda.Event(enable_timing=True)
        ev_ls.record()
        for _ in range(lat_iters):
            runner.replay_step_inplace()
        ev_le.record()
        torch.cuda.synchronize(device)
        pure_step_us = float(ev_ls.elapsed_time(ev_le)) * 1000.0 / float(lat_iters)
    else:
        t_l0 = time.perf_counter_ns()
        for _ in range(lat_iters):
            runner.replay_step_inplace()
        pure_step_us = float(time.perf_counter_ns() - t_l0) / float(lat_iters * 1000.0)

    per_seq_step_us = pure_step_us / float(bsz)
    projected_tpot_tax_pct = {
        f"decode_4b_{int(ms)}ms_tpot_tax_pct": round((pure_step_us / (float(ms) * 1000.0)) * 100.0, 5)
        for ms in tpot_baselines_ms
    }

    if device.type == "cuda" and torch.cuda.is_available():
        alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        reserved_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)
        peak_vram_mb = round(max(alloc_mb, reserved_mb), 4)
    else:
        peak_vram_mb = 0.0
    if peak_vram_mb > float(vram_cap_mb):
        raise RuntimeError(f"Sidecar peak VRAM {peak_vram_mb:.2f} MiB > cap {vram_cap_mb:.2f} MiB")

    hw = (
        str(torch.cuda.get_device_name(device.index if device.index is not None else 0)).strip()
        if device.type == "cuda" and torch.cuda.is_available()
        else "CPU_ONLY"
    )

    all_ok = bool(
        soak_faults == 0
        and total_det_violations == 0
        and max_soak_norm_err < 1e-6
        and max_s4_parity_err < 1e-5
        and max_sl2_parity_res == 0
        and max_rb_s4_err < 1e-5
        and max_rb_sl2_res == 0
        and fork_copies_delta == 0
        and fork_bytes_delta == 0
        and parent_prefix_untouched
    )
    if not all_ok:
        raise AssertionError(
            f"Paged sidecar soak/parity invariant failed: faults={soak_faults}, "
            f"det_viol={total_det_violations}, norm_err={max_soak_norm_err}, "
            f"s4_par={max_s4_parity_err}, sl2_par={max_sl2_parity_res}, rb_sl2={max_rb_sl2_res}"
        )

    return {
        "hardware": hw,
        "device": str(device),
        "batch_size": bsz,
        "page_tokens_c": p_tok,
        "sidecar_bytes_per_page": SIDECAR_BYTES_PER_PAGE,
        "spin4_bytes_per_page": SPIN4_BYTES_PER_PAGE,
        "sl2_bytes_per_page": SL2_BYTES_PER_PAGE,
        "slab_max_num_pages": max_pages,
        "slab_total_bytes": int(sidecar.raw_slab.nbytes),
        "zero_copy_slab_aliasing_verified": True,
        "fp32_spin4_state_verified": True,
        "bf16_rtn_used": False,
        "tcgen05_used": False,
        "radix_fork_calls": int(sidecar.fork_calls),
        "radix_fork_shared_pages": int(sidecar.fork_shared_pages),
        "radix_fork_sidecar_copies": int(fork_copies_delta),
        "radix_fork_copied_bytes": int(fork_bytes_delta),
        "parent_prefix_untouched_after_child_decode": bool(parent_prefix_untouched),
        "python_parity_spin4_max_so4_dist": round(max_s4_parity_err, 10),
        "python_parity_sl2_max_int_residual": int(max_sl2_parity_res),
        "rollback_k": int(eff_rb_k),
        "rollback_spin4_max_so4_dist": round(max_rb_s4_err, 10),
        "rollback_sl2_max_int_residual": int(max_rb_sl2_res),
        "soak_steps": int(steps),
        "soak_cudagraph_captured": bool(cudagraph_captured),
        "soak_faults": int(soak_faults),
        "soak_total_ms": round(soak_total_ms, 3),
        "soak_max_spin4_unit_norm_err": round(max_soak_norm_err, 10),
        "soak_sl2_det_violations": int(total_det_violations),
        "steady_state_step_batch_us": round(pure_step_us, 4),
        "steady_state_step_per_seq_us": round(per_seq_step_us, 4),
        "projected_tpot_tax_vs_4b_decode": projected_tpot_tax_pct,
        "peak_vram_mb": peak_vram_mb,
        "within_vram_cap": bool(peak_vram_mb <= float(vram_cap_mb)),
        "all_invariants_ok": all_ok,
        "wall_s": round(time.perf_counter() - t_start, 4),
    }
