#!/usr/bin/env python3
"""V91 Single-Kernel NVRTC CUDA ``32 B/page`` SL_2-Only vs Keyed BLAKE3-256 Sidecar Engine.

Implements two head-to-head ``32 B/page`` contiguous physical-page custody sidecars compiled
via PyTorch's bundled ``nvrtc`` + CUDA Driver API (``nvcuda.dll`` on Windows 64-bit,
``libcuda.so.1`` on Linux 64-bit — zero external compilers required):

1. **``SL_2(F_{2^61-1})``-Only Sidecar (``32 B/page``, NO ``Spin(4)``):**
   - Exact ``4 x uint64`` per page with hardware ``__umul64hi`` reduction mod ``P = 2^61 - 1``.
   - ``fused_sl2_only_step_v91``: updates page ``pid`` with ``G(u,v) * P_prev mod P61``.
   - ``fused_sl2_fifo_pop_v91``: exact ``O(m)`` algebraic FIFO front-pop independent of window
     length ``N`` (supports ``left_order=1`` left-inverse ``G_{m-1}^{-1}...G_0^{-1} * W`` for
     chronological ``W = G_0...G_{N-1}``, and ``left_order=0`` right-inverse
     ``S * G_0^{-1}...G_{m-1}^{-1}`` for ``S = G_{N-1}...G_0``).
   - Zero-copy Radix-Fork aliasing (``0`` copied sidecar bytes).

2. **Standard Keyed ``BLAKE3-256`` Baseline (``32 B/page``) on the SAME GPU:**
   - Exact standard ``BLAKE3`` compression (standard IV, ``KEYED_HASH=16``, ``CHUNK_START=1``,
     ``CHUNK_END=2``, ``ROOT=8``, 7 rounds, exact ``MSG_PERMUTATION``) for a single 64-byte
     block ``prev_hash_32B || page_seed_32B`` (``t = 0``, ``block_len = 64``).
   - Includes a pure-Python reference verified against the official unkeyed ``BLAKE3`` empty
     and ``"abc"`` vectors plus explicit keyed-mode domain-separation and consistency checks.
   - ``fused_blake3_step_v91``: cumulative keyed hash chain ``H_i = BLAKE3_keyed(H_{i-1} || p_i)``
     (``O(1)`` suffix rollback only by restoring a saved 32-B checkpoint per step).
   - ``fused_blake3_fifo_rebuild_v91``: GPU ``O(N - m)`` sequential FIFO front-pop rebuild over
     the remaining ``N - m`` pages (a flat ``32 B/page`` cryptographic hash chain cannot invert
     or drop the front ``m`` blocks without re-hashing the remaining ``N - m`` pages).

Both engines expose an exact CPU fallback using pure-Python / PyTorch ops so offline tests
and ``--dry-run`` run deterministically with ``CUDA_VISIBLE_DEVICES="-1"``.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
from pathlib import Path
import statistics
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_VRAM_CAP_MB,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SL2Matrix,
    sl2_adjugate_inv,
    sl2_det,
    sl2_mul,
    sl2_residual,
    sl2_unipotent_product,
)
from .paged_sidecar_v89_cuda import (
    PAGE_TOKENS_C,
    torch_sl2_adjugate_inv,
    torch_sl2_det,
    torch_sl2_mul,
    torch_sl2_unipotent,
)

__all__ = [
    "SCHEMA_VERSION",
    "SL2_ONLY_BYTES_PER_PAGE",
    "BLAKE3_BYTES_PER_PAGE",
    "PAGE_TOKENS_C",
    "DEFAULT_SOAK_STEPS",
    "DEFAULT_TPOT_BASELINES_MS",
    "BLAKE3_IV",
    "BLAKE3_MSG_PERMUTATION",
    "BLAKE3_CHUNK_START",
    "BLAKE3_CHUNK_END",
    "BLAKE3_PARENT",
    "BLAKE3_ROOT",
    "BLAKE3_KEYED_HASH",
    "BLAKE3_OFFICIAL_EMPTY_HEX",
    "BLAKE3_OFFICIAL_ABC_HEX",
    "_V91_CUDA_SRC",
    "blake3_compress",
    "blake3_hash_single_block",
    "blake3_keyed_compress_64b",
    "blake3_keyed_chain",
    "verify_blake3_reference",
    "sl2_compose_left_order",
    "sl2_compose_right_order",
    "sl2_fifo_pop_left_inverse",
    "sl2_fifo_pop_right_inverse",
    "V91SL2Blake3CUDAKernel",
    "get_v91_cuda_kernel",
    "PagedSL2OnlySidecarV91",
    "PagedBlake3SidecarV91",
    "CUDAGraphSingleNodeRunnerV91",
    "compute_median_iqr",
    "deterministic_v91_inputs",
    "run_v91_odd_shape_and_parity_audit",
    "run_v91_sl2_soak_benchmark",
    "run_v91_blake3_step_benchmark",
    "run_v91_fifo_head_to_head",
    "run_v91_selftest",
]

SCHEMA_VERSION = "jufo.v91.sl2_only_vs_blake3_cuda/1"
SL2_ONLY_BYTES_PER_PAGE: int = int(SL2_BYTES_PER_PAGE)  # 32 B/page = 4 x uint64
BLAKE3_BYTES_PER_PAGE: int = 32  # 32 B/page = 8 x uint32
DEFAULT_SOAK_STEPS: int = 10_000
DEFAULT_TPOT_BASELINES_MS: Tuple[float, ...] = (15.0, 20.0, 30.0)

_U32_MASK: int = 0xFFFFFFFF

# Official BLAKE3 constants (matches BLAKE3 specification section 2.1 - 2.3)
BLAKE3_IV: Tuple[int, ...] = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
BLAKE3_MSG_PERMUTATION: Tuple[int, ...] = (
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
)
BLAKE3_CHUNK_START: int = 1 << 0
BLAKE3_CHUNK_END: int = 1 << 1
BLAKE3_PARENT: int = 1 << 2
BLAKE3_ROOT: int = 1 << 3
BLAKE3_KEYED_HASH: int = 1 << 4

BLAKE3_OFFICIAL_EMPTY_HEX: str = (
    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
)
BLAKE3_OFFICIAL_ABC_HEX: str = (
    "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
)


# =============================================================================
# 1. Pure-Python Standard BLAKE3 Reference (Single-Block + Keyed 64 B)
# =============================================================================


def _rotr32(x: int, n: int) -> int:
    x &= _U32_MASK
    return ((x >> n) | (x << (32 - n))) & _U32_MASK


def _b3_g(state: List[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _U32_MASK
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _U32_MASK
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _b3_round(state: List[int], m: Sequence[int]) -> None:
    # Columns
    _b3_g(state, 0, 4, 8, 12, m[0], m[1])
    _b3_g(state, 1, 5, 9, 13, m[2], m[3])
    _b3_g(state, 2, 6, 10, 14, m[4], m[5])
    _b3_g(state, 3, 7, 11, 15, m[6], m[7])
    # Diagonals
    _b3_g(state, 0, 5, 10, 15, m[8], m[9])
    _b3_g(state, 1, 6, 11, 12, m[10], m[11])
    _b3_g(state, 2, 7, 8, 13, m[12], m[13])
    _b3_g(state, 3, 4, 9, 14, m[14], m[15])


def blake3_compress(
    chaining_value: Sequence[int],
    block_words: Sequence[int],
    counter: int,
    block_len: int,
    flags: int,
) -> Tuple[int, ...]:
    """Exact standard BLAKE3 compression function returning 16 uint32 output words."""
    if len(chaining_value) != 8:
        raise ValueError(f"Expected 8 chaining_value words, got {len(chaining_value)}")
    if len(block_words) != 16:
        raise ValueError(f"Expected 16 block_words, got {len(block_words)}")
    state = [
        int(chaining_value[0]) & _U32_MASK,
        int(chaining_value[1]) & _U32_MASK,
        int(chaining_value[2]) & _U32_MASK,
        int(chaining_value[3]) & _U32_MASK,
        int(chaining_value[4]) & _U32_MASK,
        int(chaining_value[5]) & _U32_MASK,
        int(chaining_value[6]) & _U32_MASK,
        int(chaining_value[7]) & _U32_MASK,
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        int(counter) & _U32_MASK,
        (int(counter) >> 32) & _U32_MASK,
        int(block_len) & _U32_MASK,
        int(flags) & _U32_MASK,
    ]
    m = [int(w) & _U32_MASK for w in block_words]
    for r in range(7):
        _b3_round(state, m)
        if r < 6:
            m = [m[p] for p in BLAKE3_MSG_PERMUTATION]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= int(chaining_value[i]) & _U32_MASK
    return tuple(state)


def blake3_hash_single_block(data: bytes, *, key32: Optional[bytes] = None) -> bytes:
    """Standard BLAKE3-256 hash for a single block (``0 <= len(data) <= 64``)."""
    if len(data) > 64:
        raise ValueError(f"Single-block BLAKE3 accepts <= 64 bytes, got {len(data)}")
    if key32 is None:
        cv = BLAKE3_IV
        flags = BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT
    else:
        if len(key32) != 32:
            raise ValueError(f"BLAKE3 key must be 32 bytes, got {len(key32)}")
        cv = struct.unpack("<8I", key32)
        flags = BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT | BLAKE3_KEYED_HASH
    padded = data + b"\x00" * (64 - len(data))
    block_words = struct.unpack("<16I", padded)
    out = blake3_compress(cv, block_words, 0, len(data), flags)
    return struct.pack("<8I", *out[:8])


def blake3_keyed_compress_64b(key32: bytes, prev_hash32: bytes, page_seed32: bytes) -> bytes:
    """Keyed single-block BLAKE3-256 step on ``prev_hash32 || page_seed32`` (``t=0, len=64``)."""
    if len(key32) != 32 or len(prev_hash32) != 32 or len(page_seed32) != 32:
        raise ValueError("BLAKE3 keyed 64-B step requires three 32-byte inputs")
    return blake3_hash_single_block(prev_hash32 + page_seed32, key32=key32)


def blake3_keyed_chain(
    key32: bytes,
    page_seeds: Sequence[bytes],
    *,
    init_hash32: bytes = b"\x00" * 32,
) -> bytes:
    """Sequential keyed BLAKE3-256 sidecar chain ``H_i = BLAKE3_keyed(H_{i-1} || seed_i)``."""
    h = bytes(init_hash32)
    if len(h) != 32:
        raise ValueError(f"init_hash32 must be 32 bytes, got {len(h)}")
    for seed in page_seeds:
        h = blake3_keyed_compress_64b(key32, h, seed)
    return h


def verify_blake3_reference() -> Dict[str, Any]:
    """Verify pure-Python BLAKE3 against official empty/abc vectors + keyed-mode invariants.

    Explicitly records the exact standard test vectors verified and any optional external
    ``blake3`` package cross-check without fabricating hardcoded keyed vectors.
    """
    empty_hex = blake3_hash_single_block(b"").hex()
    abc_hex = blake3_hash_single_block(b"abc").hex()
    official_empty_ok = empty_hex == BLAKE3_OFFICIAL_EMPTY_HEX
    official_abc_ok = abc_hex == BLAKE3_OFFICIAL_ABC_HEX

    iv_bytes = struct.pack("<8I", *BLAKE3_IV)
    msg64 = bytes(range(64))
    unkeyed_64 = blake3_hash_single_block(msg64)
    keyed_iv_64 = blake3_keyed_compress_64b(iv_bytes, msg64[:32], msg64[32:])
    key_a = bytes((i * 7 + 3) & 0xFF for i in range(32))
    key_b = bytes((i * 7 + 4) & 0xFF for i in range(32))
    ka_out = blake3_keyed_compress_64b(key_a, msg64[:32], msg64[32:])
    kb_out = blake3_keyed_compress_64b(key_b, msg64[:32], msg64[32:])
    flipped_seed = bytearray(msg64[32:])
    flipped_seed[0] ^= 1
    ka_flip = blake3_keyed_compress_64b(key_a, msg64[:32], bytes(flipped_seed))

    # Direct compression check: keyed_iv_64 must match compress(IV, msg64, 0, 64, 27)
    direct_out = struct.pack(
        "<8I",
        *blake3_compress(
            BLAKE3_IV,
            struct.unpack("<16I", msg64),
            0,
            64,
            BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT | BLAKE3_KEYED_HASH,
        )[:8],
    )
    domain_sep_ok = keyed_iv_64 != unkeyed_64
    key_sep_ok = ka_out != kb_out
    avalanche_bits = sum((x ^ y).bit_count() for x, y in zip(ka_out, ka_flip))
    direct_match_ok = keyed_iv_64 == direct_out

    optional_pkg_checked = False
    optional_pkg_match = None
    try:
        import blake3 as _ext_blake3  # type: ignore[import-not-found]

        optional_pkg_checked = True
        ext_hex = _ext_blake3.blake3(msg64, key=key_a).hexdigest()
        optional_pkg_match = ext_hex == ka_out.hex()
    except Exception:
        pass

    ok = bool(
        official_empty_ok
        and official_abc_ok
        and domain_sep_ok
        and key_sep_ok
        and direct_match_ok
        and avalanche_bits >= 80
        and (optional_pkg_match is not False)
    )
    if not ok:
        raise AssertionError(
            f"BLAKE3 self-check failed: empty={official_empty_ok}, abc={official_abc_ok}, "
            f"domain_sep={domain_sep_ok}, key_sep={key_sep_ok}, direct={direct_match_ok}, "
            f"avalanche_bits={avalanche_bits}, ext_match={optional_pkg_match}"
        )
    return {
        "official_vectors_checked": ["unkeyed_empty", "unkeyed_abc"],
        "unkeyed_empty_hex": empty_hex,
        "unkeyed_empty_ok": official_empty_ok,
        "unkeyed_abc_hex": abc_hex,
        "unkeyed_abc_ok": official_abc_ok,
        "keyed_flag_value": BLAKE3_KEYED_HASH,
        "single_block_keyed_flags": (
            BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT | BLAKE3_KEYED_HASH
        ),
        "keyed_domain_sep_from_unkeyed_ok": domain_sep_ok,
        "keyed_key_separation_ok": key_sep_ok,
        "keyed_direct_compress_match_ok": direct_match_ok,
        "keyed_1bit_avalanche_bits_of_256": int(avalanche_bits),
        "external_blake3_pkg_checked": optional_pkg_checked,
        "external_blake3_pkg_keyed_match": optional_pkg_match,
        "blake3_ref_ok": ok,
    }


# =============================================================================
# 2. Pure-Python SL_2(F_{2^61-1}) Window Composition & FIFO Pop Helpers
# =============================================================================


def sl2_compose_left_order(mats: Sequence[SL2Matrix]) -> SL2Matrix:
    """Chronological left-to-right product ``W = G_0 * G_1 * ... * G_{N-1} mod p``."""
    acc: SL2Matrix = SL2_EYE
    for m in mats:
        acc = sl2_mul(acc, m)
    return acc


def sl2_compose_right_order(mats: Sequence[SL2Matrix]) -> SL2Matrix:
    """Left-applied product ``S = G_{N-1} * ... * G_1 * G_0 mod p`` (matches ``G * P_prev``)."""
    acc: SL2Matrix = SL2_EYE
    for m in mats:
        acc = sl2_mul(m, acc)
    return acc


def sl2_fifo_pop_left_inverse(
    window_state: SL2Matrix,
    evicted: Sequence[SL2Matrix],
) -> SL2Matrix:
    """Exact ``O(m)`` left-inverse front-pop on ``W = G_0 * ... * G_{N-1}``.

    Computes ``G_{m-1}^{-1} * ... * G_0^{-1} * W == G_m * ... * G_{N-1} mod p``.
    """
    acc = window_state
    for g in evicted:
        acc = sl2_mul(sl2_adjugate_inv(g), acc)
    return acc


def sl2_fifo_pop_right_inverse(
    window_state: SL2Matrix,
    evicted: Sequence[SL2Matrix],
) -> SL2Matrix:
    """Exact ``O(m)`` right-inverse front-pop on ``S = G_{N-1} * ... * G_0``.

    Computes ``S * G_0^{-1} * ... * G_{m-1}^{-1} == G_{N-1} * ... * G_m mod p``.
    """
    acc = window_state
    for g in evicted:
        acc = sl2_mul(acc, sl2_adjugate_inv(g))
    return acc


# =============================================================================
# 3. Single-Kernel NVRTC CUDA Source (SL_2-Only + Standard Keyed BLAKE3-256)
# =============================================================================

_V91_CUDA_SRC = r"""
#define P61 2305843009213693951ULL

__device__ __forceinline__ unsigned long long m61_reduce_u64(unsigned long long x) {
    unsigned long long r = (x & P61) + (x >> 61);
    if (r >= P61) r -= P61;
    return r;
}

__device__ __forceinline__ unsigned long long m61_reduce_i64(long long v) {
    if (v >= 0) {
        return m61_reduce_u64((unsigned long long)v);
    }
    unsigned long long mag = (unsigned long long)(-(v + 1)) + 1ULL;
    unsigned long long r = m61_reduce_u64(mag);
    return (r == 0ULL) ? 0ULL : (P61 - r);
}

__device__ __forceinline__ unsigned long long m61_add(
    unsigned long long a,
    unsigned long long b
) {
    unsigned long long s = a + b;
    if (s >= P61) s -= P61;
    return s;
}

__device__ __forceinline__ unsigned long long m61_neg(unsigned long long a) {
    return (a == 0ULL) ? 0ULL : (P61 - a);
}

__device__ __forceinline__ unsigned long long m61_mul(
    unsigned long long a,
    unsigned long long b
) {
    // Exact 128-bit product mod (2^61 - 1) via hardware __umul64hi.
    unsigned long long lo = a * b;
    unsigned long long hi = __umul64hi(a, b);
    unsigned long long s = (lo & P61) + ((hi << 3) | (lo >> 61));
    if (s >= P61) s -= P61;
    if (s >= P61) s -= P61;
    return s;
}

extern "C" __global__ void fused_sl2_only_step_v91(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const long long* __restrict__ sl2_u,
    const long long* __restrict__ sl2_v,
    long long* __restrict__ out_sl2,
    int batch_size,
    int max_num_pages,
    int write_aux_outputs
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned long long* sl2_ptr = (unsigned long long*)(raw_slab + ((size_t)pid * 32ULL));

    // Exact unipotent generator G(u, v) = [[1 + u*v, u], [v, 1]] mod P61
    unsigned long long um = m61_reduce_i64(sl2_u[i]);
    unsigned long long vm = m61_reduce_i64(sl2_v[i]);
    unsigned long long ga = m61_add(1ULL, m61_mul(um, vm));

    unsigned long long pa = m61_reduce_u64(sl2_ptr[0]);
    unsigned long long pb = m61_reduce_u64(sl2_ptr[1]);
    unsigned long long pc = m61_reduce_u64(sl2_ptr[2]);
    unsigned long long pd = m61_reduce_u64(sl2_ptr[3]);

    // G(u, v) * P_prev mod P61
    unsigned long long na = m61_add(m61_mul(ga, pa), m61_mul(um, pc));
    unsigned long long nb = m61_add(m61_mul(ga, pb), m61_mul(um, pd));
    unsigned long long nc = m61_add(m61_mul(vm, pa), pc);
    unsigned long long nd = m61_add(m61_mul(vm, pb), pd);

    sl2_ptr[0] = na;
    sl2_ptr[1] = nb;
    sl2_ptr[2] = nc;
    sl2_ptr[3] = nd;

    if (write_aux_outputs && out_sl2 != nullptr) {
        unsigned long long* osl2 = (unsigned long long*)(out_sl2 + ((size_t)i * 4ULL));
        osl2[0] = na;
        osl2[1] = nb;
        osl2[2] = nc;
        osl2[3] = nd;
    }
}

extern "C" __global__ void fused_sl2_fifo_pop_v91(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const long long* __restrict__ evicted_sl2,
    long long* __restrict__ out_sl2,
    int pop_m,
    int batch_size,
    int max_num_pages,
    int left_order,
    int write_inplace
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned long long* sl2_ptr = (unsigned long long*)(raw_slab + ((size_t)pid * 32ULL));
    unsigned long long pa = m61_reduce_u64(sl2_ptr[0]);
    unsigned long long pb = m61_reduce_u64(sl2_ptr[1]);
    unsigned long long pc = m61_reduce_u64(sl2_ptr[2]);
    unsigned long long pd = m61_reduce_u64(sl2_ptr[3]);

    // O(m) algebraic FIFO front-pop independent of total window length N:
    //   left_order=1: W = G_0 * ... * G_{N-1}  -> G_{m-1}^{-1} ... G_0^{-1} * W
    //   left_order=0: S = G_{N-1} * ... * G_0  -> S * G_0^{-1} ... G_{m-1}^{-1}
    for (int j = 0; j < pop_m; ++j) {
        size_t off = (((size_t)j * (size_t)batch_size) + (size_t)i) * 4ULL;
        const long long* gj = evicted_sl2 + off;
        unsigned long long ia = m61_reduce_i64(gj[3]);
        unsigned long long ib = m61_neg(m61_reduce_i64(gj[1]));
        unsigned long long ic = m61_neg(m61_reduce_i64(gj[2]));
        unsigned long long id = m61_reduce_i64(gj[0]);

        unsigned long long na, nb, nc, nd;
        if (left_order != 0) {
            na = m61_add(m61_mul(ia, pa), m61_mul(ib, pc));
            nb = m61_add(m61_mul(ia, pb), m61_mul(ib, pd));
            nc = m61_add(m61_mul(ic, pa), m61_mul(id, pc));
            nd = m61_add(m61_mul(ic, pb), m61_mul(id, pd));
        } else {
            na = m61_add(m61_mul(pa, ia), m61_mul(pb, ic));
            nb = m61_add(m61_mul(pa, ib), m61_mul(pb, id));
            nc = m61_add(m61_mul(pc, ia), m61_mul(pd, ic));
            nd = m61_add(m61_mul(pc, ib), m61_mul(pd, id));
        }
        pa = na;
        pb = nb;
        pc = nc;
        pd = nd;
    }

    if (write_inplace != 0) {
        sl2_ptr[0] = pa;
        sl2_ptr[1] = pb;
        sl2_ptr[2] = pc;
        sl2_ptr[3] = pd;
    }
    if (out_sl2 != nullptr) {
        unsigned long long* osl2 = (unsigned long long*)(out_sl2 + ((size_t)i * 4ULL));
        osl2[0] = pa;
        osl2[1] = pb;
        osl2[2] = pc;
        osl2[3] = pd;
    }
}

// Standard BLAKE3-256 constants & domain-separation flags
#define B3_IV0 0x6A09E667U
#define B3_IV1 0xBB67AE85U
#define B3_IV2 0x3C6EF372U
#define B3_IV3 0xA54FF53AU

#define CHUNK_START 1U
#define CHUNK_END   2U
#define ROOT        8U
#define KEYED_HASH  16U

__device__ __forceinline__ unsigned int b3_rotr32(unsigned int x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

__device__ __forceinline__ void b3_g(
    unsigned int* s, int a, int b, int c, int d,
    unsigned int mx, unsigned int my
) {
    s[a] = s[a] + s[b] + mx;
    s[d] = b3_rotr32(s[d] ^ s[a], 16U);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr32(s[b] ^ s[c], 12U);
    s[a] = s[a] + s[b] + my;
    s[d] = b3_rotr32(s[d] ^ s[a], 8U);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr32(s[b] ^ s[c], 7U);
}

__device__ __forceinline__ void b3_round(unsigned int* s, const unsigned int* m) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
}

__device__ __forceinline__ void b3_permute(unsigned int* m) {
    // Exact BLAKE3 MSG_PERMUTATION: {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8}
    unsigned int t[16];
    t[0]  = m[2];  t[1]  = m[6];  t[2]  = m[3];  t[3]  = m[10];
    t[4]  = m[7];  t[5]  = m[0];  t[6]  = m[4];  t[7]  = m[13];
    t[8]  = m[1];  t[9]  = m[11]; t[10] = m[12]; t[11] = m[5];
    t[12] = m[9];  t[13] = m[14]; t[14] = m[15]; t[15] = m[8];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        m[k] = t[k];
    }
}

__device__ __forceinline__ void b3_compress_keyed_64b(
    const unsigned int key[8],
    const unsigned int prev_h[8],
    const unsigned int page_seed[8],
    unsigned int out_h[8]
) {
    unsigned int s[16];
    unsigned int m[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        s[k] = key[k];
        m[k] = prev_h[k];
        m[k + 8] = page_seed[k];
    }
    s[8]  = B3_IV0;
    s[9]  = B3_IV1;
    s[10] = B3_IV2;
    s[11] = B3_IV3;
    s[12] = 0U;   // counter low (t = 0)
    s[13] = 0U;   // counter high
    s[14] = 64U;  // block_len = 64 bytes
    s[15] = CHUNK_START | CHUNK_END | ROOT | KEYED_HASH;

    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        b3_round(s, m);
        if (r < 6) {
            b3_permute(m);
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out_h[k] = s[k] ^ s[k + 8];
    }
}

extern "C" __global__ void fused_blake3_step_v91(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const unsigned int* __restrict__ key_words,
    const unsigned int* __restrict__ page_seeds,
    unsigned int* __restrict__ out_hashes,
    int batch_size,
    int max_num_pages,
    int write_aux_outputs
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned int* h_ptr = (unsigned int*)(raw_slab + ((size_t)pid * 32ULL));
    const unsigned int* seed_ptr = page_seeds + ((size_t)i * 8ULL);

    unsigned int key[8];
    unsigned int prev_h[8];
    unsigned int seed[8];
    unsigned int next_h[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        key[k] = key_words[k];
        prev_h[k] = h_ptr[k];
        seed[k] = seed_ptr[k];
    }

    b3_compress_keyed_64b(key, prev_h, seed, next_h);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        h_ptr[k] = next_h[k];
    }
    if (write_aux_outputs && out_hashes != nullptr) {
        unsigned int* oh = out_hashes + ((size_t)i * 8ULL);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            oh[k] = next_h[k];
        }
    }
}

extern "C" __global__ void fused_blake3_fifo_rebuild_v91(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const unsigned int* __restrict__ key_words,
    const unsigned int* __restrict__ init_hashes,
    const unsigned int* __restrict__ rem_seeds,
    unsigned int* __restrict__ out_hashes,
    int rem_len,
    int batch_size,
    int max_num_pages,
    int write_inplace
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned int key[8];
    unsigned int h[8];
    unsigned int next_h[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        key[k] = key_words[k];
        h[k] = (init_hashes != nullptr) ? init_hashes[((size_t)i * 8ULL) + k] : 0U;
    }

    // O(N - m) sequential FIFO front-pop rebuild over remaining N - m pages
    for (int j = 0; j < rem_len; ++j) {
        size_t off = (((size_t)j * (size_t)batch_size) + (size_t)i) * 8ULL;
        const unsigned int* s_ptr = rem_seeds + off;
        unsigned int seed[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            seed[k] = s_ptr[k];
        }
        b3_compress_keyed_64b(key, h, seed, next_h);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            h[k] = next_h[k];
        }
    }

    if (write_inplace != 0) {
        unsigned int* h_ptr = (unsigned int*)(raw_slab + ((size_t)pid * 32ULL));
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            h_ptr[k] = h[k];
        }
    }
    if (out_hashes != nullptr) {
        unsigned int* oh = out_hashes + ((size_t)i * 8ULL);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            oh[k] = h[k];
        }
    }
}
"""

_KERNEL_CACHE: Dict[Tuple[int, int, int], "V91SL2Blake3CUDAKernel"] = {}


def _load_nvrtc_linux(torch_lib: Path) -> ctypes.CDLL:
    candidates: List[Path] = []
    if torch_lib.is_dir():
        for p in sorted(torch_lib.glob("libnvrtc.so*")):
            low = p.name.lower()
            if ".alt." in low or "builtins" in low:
                continue
            candidates.append(p)
    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            return ctypes.CDLL(str(cand))
        except OSError as exc:
            last_err = exc
    for fallback in ("libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"):
        try:
            return ctypes.CDLL(fallback)
        except OSError as exc:
            last_err = exc
    raise FileNotFoundError(f"Could not load libnvrtc.so on Linux: {last_err}")


def _find_nvrtc_and_cuda_driver() -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    """Locate PyTorch bundled NVRTC + CUDA Driver API on Windows 64-bit or Linux 64-bit."""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if os.name == "nt":
        if hasattr(os, "add_dll_directory") and torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
        nvrtc_candidates = sorted(torch_lib.glob("nvrtc64_*.dll"))
        nvrtc_candidates = [
            p for p in nvrtc_candidates if ".alt." not in p.name.lower()
        ]
        if not nvrtc_candidates:
            raise FileNotFoundError("PyTorch bundled nvrtc64_*.dll not found")
        nvrtc_lib = ctypes.CDLL(str(nvrtc_candidates[0]))
        cuda_lib = ctypes.CDLL("nvcuda.dll")
    else:
        nvrtc_lib = _load_nvrtc_linux(torch_lib)
        cuda_lib = ctypes.CDLL("libcuda.so.1")

    # Configure exact 64-bit ctypes signatures (Windows LLP64 & Linux LP64 safe)
    nvrtc_lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc_lib.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc_lib.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc_lib.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetProgramLogSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    nvrtc_lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc_lib.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetPTXSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    nvrtc_lib.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc_lib.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc_lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc_lib.nvrtcDestroyProgram.restype = ctypes.c_int

    cuda_lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cuda_lib.cuModuleLoadData.restype = ctypes.c_int
    cuda_lib.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    cuda_lib.cuModuleGetFunction.restype = ctypes.c_int
    cuda_lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    cuda_lib.cuLaunchKernel.restype = ctypes.c_int
    return nvrtc_lib, cuda_lib


class V91SL2Blake3CUDAKernel:
    """Single-kernel NVRTC CUDA dispatcher for ``SL_2``-only & keyed ``BLAKE3-256`` ``32 B/page``."""

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("V91SL2Blake3CUDAKernel requires an active CUDA device")
        self.device = device
        dev_idx = (
            int(device.index) if device.index is not None else torch.cuda.current_device()
        )
        # Bind PyTorch primary CUDA context BEFORE cuModuleLoadData
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=device)
            major, minor = torch.cuda.get_device_capability(dev_idx)

        self.dev_idx = dev_idx
        self.sm_major = int(major)
        self.sm_minor = int(minor)
        self.nvrtc, self.cuda = _find_nvrtc_and_cuda_driver()

        prog = ctypes.c_void_p()
        src_bytes = _V91_CUDA_SRC.encode("utf-8")
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), src_bytes, b"sl2_only_vs_blake3_v91.cu", 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")

        arch_opt = f"--gpu-architecture=compute_{self.sm_major}{self.sm_minor}".encode("utf-8")
        opts = (ctypes.c_char_p * 1)(arch_opt)
        compile_rc = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if compile_rc != 0:
            log_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, int(log_sz.value)))
            self.nvrtc.nvrtcGetProgramLog(prog, buf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(
                f"nvrtcCompileProgram failed (rc={compile_rc}): "
                f"{buf.value.decode('utf-8', errors='replace')}"
            )

        ptx_sz = ctypes.c_size_t()
        rc_sz = self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        if rc_sz != 0:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"nvrtcGetPTXSize failed with rc={rc_sz}")
        self._ptx = ctypes.create_string_buffer(int(ptx_sz.value))
        rc_ptx = self.nvrtc.nvrtcGetPTX(prog, self._ptx)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if rc_ptx != 0:
            raise RuntimeError(f"nvrtcGetPTX failed with rc={rc_ptx}")

        self._module = ctypes.c_void_p()
        self._fn_sl2_step = ctypes.c_void_p()
        self._fn_sl2_fifo_pop = ctypes.c_void_p()
        self._fn_b3_step = ctypes.c_void_p()
        self._fn_b3_fifo_rebuild = ctypes.c_void_p()
        with torch.cuda.device(self.dev_idx):
            rc_mod = self.cuda.cuModuleLoadData(ctypes.byref(self._module), self._ptx)
            if rc_mod != 0:
                raise RuntimeError(f"cuModuleLoadData failed with rc={rc_mod}")
            rc1 = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_sl2_step), self._module, b"fused_sl2_only_step_v91"
            )
            rc2 = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_sl2_fifo_pop), self._module, b"fused_sl2_fifo_pop_v91"
            )
            rc3 = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_b3_step), self._module, b"fused_blake3_step_v91"
            )
            rc4 = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_b3_fifo_rebuild),
                self._module,
                b"fused_blake3_fifo_rebuild_v91",
            )
            if rc1 != 0 or rc2 != 0 or rc3 != 0 or rc4 != 0:
                raise RuntimeError(
                    f"cuModuleGetFunction failed: sl2_step={rc1}, sl2_pop={rc2}, "
                    f"b3_step={rc3}, b3_rebuild={rc4}"
                )

    @staticmethod
    def _assert_aligned(ptr: int, align: int, name: str) -> None:
        if (ptr % align) != 0:
            raise ValueError(f"{name} pointer {ptr} is not {align}-byte aligned")

    def _launch(
        self,
        fn: ctypes.c_void_p,
        batch_size: int,
        block_dim: int,
        args: Any,
        name: str,
    ) -> None:
        grid_x = (int(batch_size) + int(block_dim) - 1) // int(block_dim)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.cuda.cuLaunchKernel(
            fn,
            int(grid_x),
            1,
            1,
            int(block_dim),
            1,
            1,
            0,
            stream_ptr,
            args,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with rc={rc}")

    def launch_sl2_step(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
        max_num_pages: int,
        out_sl2: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = False,
        block_dim: int = 32,
    ) -> None:
        bsz = int(phys_page_ids.numel())
        if bsz <= 0:
            return
        self._assert_aligned(raw_slab.data_ptr(), 8, "raw_slab")
        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_u = ctypes.c_uint64(sl2_u.data_ptr())
        p_v = ctypes.c_uint64(sl2_v.data_ptr())
        p_out = ctypes.c_uint64(out_sl2.data_ptr() if out_sl2 is not None else 0)
        c_bsz = ctypes.c_int32(bsz)
        c_maxp = ctypes.c_int32(int(max_num_pages))
        c_aux = ctypes.c_int32(1 if write_aux_outputs else 0)

        args = (ctypes.c_void_p * 8)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_u), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_aux), ctypes.c_void_p),
        )
        self._launch(self._fn_sl2_step, bsz, block_dim, args, "fused_sl2_only_step_v91")

    def launch_sl2_fifo_pop(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        evicted_sl2: torch.Tensor,
        max_num_pages: int,
        out_sl2: Optional[torch.Tensor] = None,
        left_order: bool = True,
        write_inplace: bool = False,
        block_dim: int = 32,
    ) -> None:
        bsz = int(phys_page_ids.numel())
        pop_m = int(evicted_sl2.shape[0])
        if bsz <= 0:
            return
        self._assert_aligned(raw_slab.data_ptr(), 8, "raw_slab")
        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_ev = ctypes.c_uint64(evicted_sl2.data_ptr())
        p_out = ctypes.c_uint64(out_sl2.data_ptr() if out_sl2 is not None else 0)
        c_m = ctypes.c_int32(pop_m)
        c_bsz = ctypes.c_int32(bsz)
        c_maxp = ctypes.c_int32(int(max_num_pages))
        c_left = ctypes.c_int32(1 if left_order else 0)
        c_inp = ctypes.c_int32(1 if write_inplace else 0)

        args = (ctypes.c_void_p * 9)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_ev), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_left), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_inp), ctypes.c_void_p),
        )
        self._launch(self._fn_sl2_fifo_pop, bsz, block_dim, args, "fused_sl2_fifo_pop_v91")

    def launch_blake3_step(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        key_bytes_t: torch.Tensor,
        page_seeds: torch.Tensor,
        max_num_pages: int,
        out_hashes: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = False,
        block_dim: int = 32,
    ) -> None:
        bsz = int(phys_page_ids.numel())
        if bsz <= 0:
            return
        self._assert_aligned(raw_slab.data_ptr(), 4, "b3_raw_slab")
        self._assert_aligned(key_bytes_t.data_ptr(), 4, "b3_key")
        self._assert_aligned(page_seeds.data_ptr(), 4, "b3_page_seeds")
        if out_hashes is not None:
            self._assert_aligned(out_hashes.data_ptr(), 4, "b3_out_hashes")

        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_key = ctypes.c_uint64(key_bytes_t.data_ptr())
        p_seeds = ctypes.c_uint64(page_seeds.data_ptr())
        p_out = ctypes.c_uint64(out_hashes.data_ptr() if out_hashes is not None else 0)
        c_bsz = ctypes.c_int32(bsz)
        c_maxp = ctypes.c_int32(int(max_num_pages))
        c_aux = ctypes.c_int32(1 if write_aux_outputs else 0)

        args = (ctypes.c_void_p * 8)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_key), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_seeds), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_aux), ctypes.c_void_p),
        )
        self._launch(self._fn_b3_step, bsz, block_dim, args, "fused_blake3_step_v91")

    def launch_blake3_fifo_rebuild(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        key_bytes_t: torch.Tensor,
        rem_seeds: torch.Tensor,
        max_num_pages: int,
        init_hashes: Optional[torch.Tensor] = None,
        out_hashes: Optional[torch.Tensor] = None,
        write_inplace: bool = False,
        block_dim: int = 32,
    ) -> None:
        bsz = int(phys_page_ids.numel())
        rem_len = int(rem_seeds.shape[0])
        if bsz <= 0:
            return
        self._assert_aligned(raw_slab.data_ptr(), 4, "b3_raw_slab")
        self._assert_aligned(key_bytes_t.data_ptr(), 4, "b3_key")
        self._assert_aligned(rem_seeds.data_ptr(), 4, "b3_rem_seeds")
        if init_hashes is not None:
            self._assert_aligned(init_hashes.data_ptr(), 4, "b3_init_hashes")
        if out_hashes is not None:
            self._assert_aligned(out_hashes.data_ptr(), 4, "b3_out_hashes")

        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_key = ctypes.c_uint64(key_bytes_t.data_ptr())
        p_init = ctypes.c_uint64(init_hashes.data_ptr() if init_hashes is not None else 0)
        p_rem = ctypes.c_uint64(rem_seeds.data_ptr())
        p_out = ctypes.c_uint64(out_hashes.data_ptr() if out_hashes is not None else 0)
        c_rem = ctypes.c_int32(rem_len)
        c_bsz = ctypes.c_int32(bsz)
        c_maxp = ctypes.c_int32(int(max_num_pages))
        c_inp = ctypes.c_int32(1 if write_inplace else 0)

        args = (ctypes.c_void_p * 10)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_key), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_init), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_rem), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rem), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_inp), ctypes.c_void_p),
        )
        self._launch(
            self._fn_b3_fifo_rebuild, bsz, block_dim, args, "fused_blake3_fifo_rebuild_v91"
        )


def get_v91_cuda_kernel(device: torch.device) -> Optional[V91SL2Blake3CUDAKernel]:
    """Return cached NVRTC V91 kernel bundle for CUDA device, or ``None`` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    dev_idx = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    major, minor = torch.cuda.get_device_capability(dev_idx)
    key = (dev_idx, int(major), int(minor))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    kern = V91SL2Blake3CUDAKernel(device)
    _KERNEL_CACHE[key] = kern
    return kern


# =============================================================================
# 4. Contiguous 32 B/page Sidecar Slabs (SL_2-Only & Keyed BLAKE3-256)
# =============================================================================


class _Base32BPagedSidecarV91:
    """Shared zero-copy ``32 B/page`` physical slab & Radix-Fork ``block_table`` manager."""

    bytes_per_page: int = 32

    def __init__(
        self,
        *,
        max_num_pages: int = 2048,
        max_seqs: int = 64,
        max_blocks_per_seq: int = 64,
        page_tokens: int = PAGE_TOKENS_C,
        device: Optional[torch.device] = None,
        use_fused_cuda: bool = True,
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

        self.raw_slab = torch.zeros(
            (self.max_num_pages, 32), dtype=torch.uint8, device=self.device
        )
        self.block_table = torch.full(
            (self.max_seqs, self.max_blocks_per_seq), -1, dtype=torch.int64, device=self.device
        )
        self.seq_num_blocks: List[int] = [0] * self.max_seqs
        self.page_refcount: List[int] = [0] * self.max_num_pages
        self._free_pages: List[int] = list(range(self.max_num_pages - 1, -1, -1))
        self.fork_calls: int = 0
        self.fork_shared_pages: int = 0
        self.fork_sidecar_copies: int = 0
        self.fork_copied_bytes: int = 0

        self._cuda_kernel: Optional[V91SL2Blake3CUDAKernel] = (
            get_v91_cuda_kernel(self.device)
            if (use_fused_cuda and self.device.type == "cuda")
            else None
        )
        self.active_backend: str = (
            "nvrtc_cuda_fused" if self._cuda_kernel is not None else "python_cpu"
        )

    def _alloc_page(self) -> int:
        if not self._free_pages:
            raise RuntimeError("No free physical sidecar pages remaining")
        pid = self._free_pages.pop()
        self.page_refcount[pid] = 1
        return pid

    def reset_page_ids_to_zero(self, phys_page_ids: torch.Tensor) -> None:
        if phys_page_ids.numel() == 0:
            return
        self.raw_slab.index_fill_(0, phys_page_ids.to(self.device, dtype=torch.int64), 0)

    def allocate_sequence_blocks(self, seq_id: int, num_blocks: int) -> List[int]:
        sid = int(seq_id)
        nb = int(num_blocks)
        if not (0 <= sid < self.max_seqs):
            raise IndexError(f"seq_id out of range: {sid}")
        if nb < 0 or self.seq_num_blocks[sid] + nb > self.max_blocks_per_seq:
            raise ValueError(f"Invalid num_blocks={nb} for seq_id={sid}")
        pids: List[int] = []
        for _ in range(nb):
            pid = self._alloc_page()
            blk_idx = self.seq_num_blocks[sid]
            self.block_table[sid, blk_idx] = pid
            self.seq_num_blocks[sid] = blk_idx + 1
            pids.append(pid)
        return pids

    def append_sequence_block(self, seq_id: int) -> int:
        return self.allocate_sequence_blocks(seq_id, 1)[0]

    def fork_sequence(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        *,
        shared_blocks: Optional[int] = None,
    ) -> List[int]:
        """Zero-copy Radix-Fork aliasing shared ``block_table`` IDs (``0`` copied sidecar bytes)."""
        src = int(src_seq_id)
        dst = int(dst_seq_id)
        if not (0 <= src < self.max_seqs and 0 <= dst < self.max_seqs):
            raise IndexError("seq_id out of range")
        n_src = self.seq_num_blocks[src]
        k = n_src if shared_blocks is None else int(shared_blocks)
        if not (0 <= k <= n_src):
            raise ValueError(f"shared_blocks={k} out of range [0, {n_src}]")
        if self.seq_num_blocks[dst] != 0:
            raise ValueError(f"dst_seq_id={dst} already has allocated blocks")
        shared_pids = self.block_table[src, :k].detach().cpu().tolist()
        for idx, pid in enumerate(shared_pids):
            self.block_table[dst, idx] = int(pid)
            self.page_refcount[int(pid)] += 1
        self.seq_num_blocks[dst] = k
        self.fork_calls += 1
        self.fork_shared_pages += k
        # Strictly zero sidecar byte copies!
        return [int(x) for x in shared_pids]


class PagedSL2OnlySidecarV91(_Base32BPagedSidecarV91):
    """V91 ``32 B/page`` ``SL_2(F_{2^61-1})``-only physical slab (NO ``Spin(4)``)."""

    def __init__(
        self,
        *,
        max_num_pages: int = 2048,
        max_seqs: int = 64,
        max_blocks_per_seq: int = 64,
        page_tokens: int = PAGE_TOKENS_C,
        device: Optional[torch.device] = None,
        use_fused_cuda: bool = True,
    ) -> None:
        super().__init__(
            max_num_pages=max_num_pages,
            max_seqs=max_seqs,
            max_blocks_per_seq=max_blocks_per_seq,
            page_tokens=page_tokens,
            device=device,
            use_fused_cuda=use_fused_cuda,
        )
        # Zero-copy typed view: 4 x int64 = 32 B/page (MSB is always 0 since entries < 2^61)
        self.sl2_slab = self.raw_slab.view(torch.int64).view(self.max_num_pages, 4)
        self.reset_all_to_identity()

    def _eye_row(self) -> torch.Tensor:
        return torch.tensor(SL2_EYE, dtype=torch.int64, device=self.device)

    def reset_all_to_identity(self) -> None:
        self.sl2_slab.copy_(self._eye_row().unsqueeze(0).expand(self.max_num_pages, 4))

    def reset_page_ids_to_identity(self, phys_page_ids: torch.Tensor) -> None:
        if phys_page_ids.numel() == 0:
            return
        pids = phys_page_ids.to(self.device, dtype=torch.int64)
        eye = self._eye_row().unsqueeze(0).expand(int(pids.numel()), 4)
        self.sl2_slab.index_copy_(0, pids, eye)

    def allocate_sequence_blocks(self, seq_id: int, num_blocks: int) -> List[int]:
        pids = super().allocate_sequence_blocks(seq_id, num_blocks)
        if pids:
            self.reset_page_ids_to_identity(
                torch.tensor(pids, dtype=torch.int64, device=self.device)
            )
        return pids

    def check_slab_invariants(self, phys_page_ids: torch.Tensor) -> Dict[str, Any]:
        pids = phys_page_ids.to(self.device, dtype=torch.int64)
        mats = self.sl2_slab.index_select(0, pids)
        range_viol = int(((mats < 0) | (mats >= P_MERSENNE_61)).sum().item())
        dets = torch_sl2_det(mats)
        det_viol = int((dets != 1).sum().item())
        return {
            "n_pages_checked": int(pids.numel()),
            "sl2_range_violations": range_viol,
            "sl2_det_violations": det_viol,
            "ok": bool(range_viol == 0 and det_viol == 0),
        }

    def step_physical_pages_inplace(
        self,
        phys_page_ids: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
        *,
        out_sl2: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = False,
    ) -> None:
        if self._cuda_kernel is not None:
            self._cuda_kernel.launch_sl2_step(
                raw_slab=self.raw_slab,
                phys_page_ids=phys_page_ids.contiguous(),
                sl2_u=sl2_u.contiguous(),
                sl2_v=sl2_v.contiguous(),
                max_num_pages=self.max_num_pages,
                out_sl2=out_sl2,
                write_aux_outputs=write_aux_outputs,
            )
            return

        pids = phys_page_ids.to(self.device, dtype=torch.int64)
        u_m = torch.remainder(sl2_u.to(self.device, dtype=torch.int64), P_MERSENNE_61)
        v_m = torch.remainder(sl2_v.to(self.device, dtype=torch.int64), P_MERSENNE_61)
        g = torch_sl2_unipotent(u_m, v_m)
        prev = self.sl2_slab.index_select(0, pids)
        nxt = torch_sl2_mul(g, prev)
        self.sl2_slab.index_copy_(0, pids, nxt)
        if write_aux_outputs and out_sl2 is not None:
            out_sl2.copy_(nxt)

    def step_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(phys_page_ids.numel())
        pids_c = phys_page_ids.to(self.device, dtype=torch.int64).contiguous()
        u_c = sl2_u.to(self.device, dtype=torch.int64).reshape(bsz).contiguous()
        v_c = sl2_v.to(self.device, dtype=torch.int64).reshape(bsz).contiguous()
        out = torch.empty((bsz, 4), dtype=torch.int64, device=self.device)
        self.step_physical_pages_inplace(
            pids_c, u_c, v_c, out_sl2=out, write_aux_outputs=True
        )
        return out

    def fifo_pop_physical_pages_inplace(
        self,
        phys_page_ids: torch.Tensor,
        evicted_sl2: torch.Tensor,
        *,
        out_sl2: Optional[torch.Tensor] = None,
        left_order: bool = True,
        write_inplace: bool = False,
    ) -> None:
        if self._cuda_kernel is not None:
            self._cuda_kernel.launch_sl2_fifo_pop(
                raw_slab=self.raw_slab,
                phys_page_ids=phys_page_ids.contiguous(),
                evicted_sl2=evicted_sl2.contiguous(),
                max_num_pages=self.max_num_pages,
                out_sl2=out_sl2,
                left_order=left_order,
                write_inplace=write_inplace,
            )
            return

        pids = phys_page_ids.to(self.device, dtype=torch.int64)
        cur = self.sl2_slab.index_select(0, pids)
        pop_m = int(evicted_sl2.shape[0])
        for j in range(pop_m):
            g_inv = torch_sl2_adjugate_inv(evicted_sl2[j].to(self.device, dtype=torch.int64))
            cur = torch_sl2_mul(g_inv, cur) if left_order else torch_sl2_mul(cur, g_inv)
        if write_inplace:
            self.sl2_slab.index_copy_(0, pids, cur)
        if out_sl2 is not None:
            out_sl2.copy_(cur)

    def fifo_pop_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        evicted_sl2: torch.Tensor,
        *,
        left_order: bool = True,
        write_inplace: bool = True,
    ) -> torch.Tensor:
        bsz = int(phys_page_ids.numel())
        pop_m = int(evicted_sl2.shape[0])
        pids_c = phys_page_ids.to(self.device, dtype=torch.int64).contiguous()
        ev_c = (
            evicted_sl2.to(self.device, dtype=torch.int64)
            .reshape(pop_m, bsz, 4)
            .contiguous()
        )
        out = torch.empty((bsz, 4), dtype=torch.int64, device=self.device)
        self.fifo_pop_physical_pages_inplace(
            pids_c, ev_c, out_sl2=out, left_order=left_order, write_inplace=write_inplace
        )
        return out


class PagedBlake3SidecarV91(_Base32BPagedSidecarV91):
    """V91 standard keyed ``BLAKE3-256`` ``32 B/page`` GPU/CPU baseline sidecar."""

    def __init__(
        self,
        *,
        key32: bytes,
        max_num_pages: int = 2048,
        max_seqs: int = 64,
        max_blocks_per_seq: int = 64,
        page_tokens: int = PAGE_TOKENS_C,
        device: Optional[torch.device] = None,
        use_fused_cuda: bool = True,
    ) -> None:
        if len(key32) != 32:
            raise ValueError(f"BLAKE3 key32 must be 32 bytes, got {len(key32)}")
        super().__init__(
            max_num_pages=max_num_pages,
            max_seqs=max_seqs,
            max_blocks_per_seq=max_blocks_per_seq,
            page_tokens=page_tokens,
            device=device,
            use_fused_cuda=use_fused_cuda,
        )
        self.key_bytes = bytes(key32)
        self.key_tensor = torch.tensor(
            list(self.key_bytes), dtype=torch.uint8, device=self.device
        ).contiguous()

    def step_physical_pages_inplace(
        self,
        phys_page_ids: torch.Tensor,
        page_seeds: torch.Tensor,
        *,
        out_hashes: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = False,
    ) -> None:
        if self._cuda_kernel is not None:
            self._cuda_kernel.launch_blake3_step(
                raw_slab=self.raw_slab,
                phys_page_ids=phys_page_ids.contiguous(),
                key_bytes_t=self.key_tensor,
                page_seeds=page_seeds.contiguous(),
                max_num_pages=self.max_num_pages,
                out_hashes=out_hashes,
                write_aux_outputs=write_aux_outputs,
            )
            return

        pids = phys_page_ids.detach().cpu().tolist()
        seeds_cpu = page_seeds.detach().cpu().numpy()
        slab_cpu = self.raw_slab.detach().cpu()
        outs: List[List[int]] = []
        for idx, pid in enumerate(pids):
            p = int(pid)
            prev_b = bytes(slab_cpu[p].tolist())
            seed_b = seeds_cpu[idx].tobytes()
            nxt_b = blake3_keyed_compress_64b(self.key_bytes, prev_b, seed_b)
            outs.append(list(nxt_b))
        out_t = torch.tensor(outs, dtype=torch.uint8, device=self.device)
        pids_t = phys_page_ids.to(self.device, dtype=torch.int64)
        self.raw_slab.index_copy_(0, pids_t, out_t)
        if write_aux_outputs and out_hashes is not None:
            out_hashes.copy_(out_t)

    def step_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        page_seeds: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(phys_page_ids.numel())
        pids_c = phys_page_ids.to(self.device, dtype=torch.int64).contiguous()
        seeds_c = (
            page_seeds.to(self.device, dtype=torch.uint8).reshape(bsz, 32).contiguous()
        )
        out = torch.empty((bsz, 32), dtype=torch.uint8, device=self.device)
        self.step_physical_pages_inplace(
            pids_c, seeds_c, out_hashes=out, write_aux_outputs=True
        )
        return out

    def fifo_rebuild_physical_pages_inplace(
        self,
        phys_page_ids: torch.Tensor,
        rem_seeds: torch.Tensor,
        *,
        init_hashes: Optional[torch.Tensor] = None,
        out_hashes: Optional[torch.Tensor] = None,
        write_inplace: bool = False,
    ) -> None:
        if self._cuda_kernel is not None:
            self._cuda_kernel.launch_blake3_fifo_rebuild(
                raw_slab=self.raw_slab,
                phys_page_ids=phys_page_ids.contiguous(),
                key_bytes_t=self.key_tensor,
                rem_seeds=rem_seeds.contiguous(),
                max_num_pages=self.max_num_pages,
                init_hashes=init_hashes.contiguous() if init_hashes is not None else None,
                out_hashes=out_hashes,
                write_inplace=write_inplace,
            )
            return

        pids = phys_page_ids.detach().cpu().tolist()
        rem_len = int(rem_seeds.shape[0])
        rem_cpu = rem_seeds.detach().cpu().numpy()
        init_cpu = init_hashes.detach().cpu().numpy() if init_hashes is not None else None
        outs: List[List[int]] = []
        for i in range(len(pids)):
            h = bytes(init_cpu[i].tobytes()) if init_cpu is not None else (b"\x00" * 32)
            for j in range(rem_len):
                h = blake3_keyed_compress_64b(self.key_bytes, h, rem_cpu[j, i].tobytes())
            outs.append(list(h))
        out_t = torch.tensor(outs, dtype=torch.uint8, device=self.device)
        if write_inplace:
            self.raw_slab.index_copy_(0, phys_page_ids.to(self.device, dtype=torch.int64), out_t)
        if out_hashes is not None:
            out_hashes.copy_(out_t)

    def fifo_rebuild_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        rem_seeds: torch.Tensor,
        *,
        init_hashes: Optional[torch.Tensor] = None,
        write_inplace: bool = True,
    ) -> torch.Tensor:
        bsz = int(phys_page_ids.numel())
        rem_len = int(rem_seeds.shape[0])
        pids_c = phys_page_ids.to(self.device, dtype=torch.int64).contiguous()
        rem_c = (
            rem_seeds.to(self.device, dtype=torch.uint8)
            .reshape(rem_len, bsz, 32)
            .contiguous()
        )
        init_c = (
            init_hashes.to(self.device, dtype=torch.uint8).reshape(bsz, 32).contiguous()
            if init_hashes is not None
            else None
        )
        out = torch.empty((bsz, 32), dtype=torch.uint8, device=self.device)
        self.fifo_rebuild_physical_pages_inplace(
            pids_c, rem_c, init_hashes=init_c, out_hashes=out, write_inplace=write_inplace
        )
        return out


# =============================================================================
# 5. Single-Node CUDAGraph Runner & Median/IQR Timing Utility
# =============================================================================


class CUDAGraphSingleNodeRunnerV91:
    """Captures one single-kernel sidecar op into ``torch.cuda.CUDAGraph`` (CPU fallback safe)."""

    def __init__(self, device: torch.device, op_fn: Callable[[], None]) -> None:
        self.device = device
        self._op_fn = op_fn
        self._graph: Optional[Any] = None
        self.cudagraph_captured: bool = False

    def capture_if_cuda(self, *, warmup_iters: int = 16) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(side_stream):
            for _ in range(max(4, int(warmup_iters))):
                self._op_fn()
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            self._op_fn()
        torch.cuda.synchronize(self.device)
        self._graph = g
        self.cudagraph_captured = True
        return True

    def replay(self) -> None:
        if self._graph is not None:
            self._graph.replay()
        else:
            with torch.no_grad():
                self._op_fn()


def compute_median_iqr(samples: Sequence[float]) -> Dict[str, float]:
    """Return exact median, p25, p75, IQR, min, and max for a non-empty sample sequence."""
    if not samples:
        raise ValueError("Cannot compute median/IQR on empty sample list")
    xs = sorted(float(v) for v in samples)
    n = len(xs)
    med = float(statistics.median(xs))
    if n == 1:
        p25 = xs[0]
        p75 = xs[0]
    else:
        mid = n // 2
        lower = xs[:mid]
        upper = xs[mid:] if (n % 2 == 0) else xs[mid + 1 :]
        p25 = float(statistics.median(lower))
        p75 = float(statistics.median(upper))
    return {
        "n": int(n),
        "median_us": round(med, 4),
        "p25_us": round(p25, 4),
        "p75_us": round(p75, 4),
        "iqr_us": round(p75 - p25, 4),
        "min_us": round(xs[0], 4),
        "max_us": round(xs[-1], 4),
    }


def _measure_runner_us(
    runner: CUDAGraphSingleNodeRunnerV91,
    *,
    iters_per_repeat: int,
    repeats: int,
    warmup_replays: int = 8,
) -> Tuple[Dict[str, float], List[float]]:
    iters = max(1, int(iters_per_repeat))
    reps = max(1, int(repeats))
    for _ in range(max(1, int(warmup_replays))):
        runner.replay()
    samples: List[float] = []
    if runner.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(runner.device)
        for _ in range(reps):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(iters):
                runner.replay()
            ev_e.record()
            torch.cuda.synchronize(runner.device)
            samples.append(float(ev_s.elapsed_time(ev_e)) * 1000.0 / float(iters))
    else:
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                runner.replay()
            dt_ns = time.perf_counter_ns() - t0
            samples.append(float(dt_ns) / float(iters * 1000.0))
    return compute_median_iqr(samples), samples


# =============================================================================
# 6. Deterministic Inputs, Parity Audits, Soak, & Head-to-Head Benchmarks
# =============================================================================


def deterministic_v91_inputs(
    *,
    batch_size: int,
    n_slots: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bytes]:
    """Generate deterministic ``SL_2`` ``(u, v)`` pairs, 32-B page seeds, and 32-B key."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    # Full 61-bit range in [1, P_MERSENNE_61 - 1]
    u_cpu = torch.randint(
        1, P_MERSENNE_61 - 1, (int(n_slots), int(batch_size)), generator=g, dtype=torch.int64
    )
    v_cpu = torch.randint(
        1, P_MERSENNE_61 - 1, (int(n_slots), int(batch_size)), generator=g, dtype=torch.int64
    )
    seeds_cpu = torch.randint(
        0, 256, (int(n_slots), int(batch_size), 32), generator=g, dtype=torch.int64
    ).to(torch.uint8)
    key_bytes = bytes(
        torch.randint(0, 256, (32,), generator=g, dtype=torch.int64).tolist()
    )
    return (
        u_cpu.to(device).contiguous(),
        v_cpu.to(device).contiguous(),
        seeds_cpu.to(device).contiguous(),
        key_bytes,
    )


def _gpu_hw_name(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = int(device.index) if device.index is not None else 0
        return str(torch.cuda.get_device_name(idx)).strip()
    return "CPU_ONLY"


def run_v91_odd_shape_and_parity_audit(
    *,
    device: torch.device,
    odd_batch_sizes: Sequence[int] = (1, 2, 7, 31, 33, 65),
    seed: int = 20261291,
) -> Dict[str, Any]:
    """Verify exact Python parity for SL_2-only & BLAKE3 on odd batches, scattered IDs, & edge F61."""
    b3_ref = verify_blake3_reference()
    p = P_MERSENNE_61
    edge_u = [0, 1, 2, (1 << 30) - 1, 1 << 30, p - 2, p - 1, -1, -7919]
    edge_v = [p - 1, p - 2, (1 << 60) + 17, (1 << 31) - 1, 987654321098765432, 1, 0, -2, p - 1]

    max_sl2_res = 0
    max_fifo_left_res = 0
    max_fifo_right_res = 0
    b3_step_mismatches = 0
    b3_fifo_mismatches = 0
    total_vectors = 0

    for bsz in odd_batch_sizes:
        b = int(bsz)
        max_pages = max(256, b * 4 + 17)
        u_bank, v_bank, seed_bank, key32 = deterministic_v91_inputs(
            batch_size=b, n_slots=5, seed=int(seed) + b, device=torch.device("cpu")
        )
        u0 = torch.tensor([edge_u[i % len(edge_u)] for i in range(b)], dtype=torch.int64)
        v0 = torch.tensor([edge_v[i % len(edge_v)] for i in range(b)], dtype=torch.int64)
        us = [u0, u_bank[1], u_bank[2], u_bank[3], u_bank[4]]
        vs = [v0, v_bank[1], v_bank[2], v_bank[3], v_bank[4]]

        perm = torch.randperm(max_pages, generator=torch.Generator("cpu").manual_seed(seed + b))[:b]
        pids = perm.to(device=device, dtype=torch.int64)

        sl2_sc = PagedSL2OnlySidecarV91(max_num_pages=max_pages, max_seqs=max(8, b), device=device)
        b3_sc = PagedBlake3SidecarV91(
            key32=key32, max_num_pages=max_pages, max_seqs=max(8, b), device=device
        )

        # 1. Step parity (5 steps)
        with torch.no_grad():
            for t in range(5):
                sl2_sc.step_physical_pages(pids, us[t].to(device), vs[t].to(device))
                b3_sc.step_physical_pages(pids, seed_bank[t].to(device))

        obs_sl2 = sl2_sc.sl2_slab.index_select(0, pids).detach().cpu().tolist()
        obs_b3 = b3_sc.raw_slab.index_select(0, pids).detach().cpu().numpy()
        seeds_np = seed_bank.numpy()

        all_mats_per_seq: List[List[SL2Matrix]] = []
        for i in range(b):
            mats_i: List[SL2Matrix] = []
            h_ref = b"\x00" * 32
            for t in range(5):
                g_mat = sl2_unipotent_product(int(us[t][i].item()), int(vs[t][i].item()))
                mats_i.append(g_mat)
                h_ref = blake3_keyed_compress_64b(key32, h_ref, seeds_np[t, i].tobytes())
            all_mats_per_seq.append(mats_i)
            exp_s = sl2_compose_right_order(mats_i)
            max_sl2_res = max(max_sl2_res, sl2_residual(exp_s, tuple(int(x) for x in obs_sl2[i])))  # type: ignore[arg-type]
            if obs_b3[i].tobytes() != h_ref:
                b3_step_mismatches += 1

        # 2. FIFO pop right-inverse parity on the exact step state S = G_4 ... G_0 (pop m=2)
        ev_t = torch.tensor(
            [[all_mats_per_seq[i][j] for i in range(b)] for j in range(2)],
            dtype=torch.int64,
            device=device,
        )
        with torch.no_grad():
            pop_r = sl2_sc.fifo_pop_physical_pages(pids, ev_t, left_order=False, write_inplace=False)
        pop_r_cpu = pop_r.detach().cpu().tolist()
        for i in range(b):
            exp_rem = sl2_compose_right_order(all_mats_per_seq[i][2:])
            max_fifo_right_res = max(
                max_fifo_right_res, sl2_residual(exp_rem, tuple(int(x) for x in pop_r_cpu[i]))  # type: ignore[arg-type]
            )

        # 3. FIFO pop left-inverse parity on chronological window W = G_0 * ... * G_4 (pop m=2)
        w_init = torch.tensor(
            [sl2_compose_left_order(all_mats_per_seq[i]) for i in range(b)],
            dtype=torch.int64,
            device=device,
        )
        sl2_sc.sl2_slab.index_copy_(0, pids, w_init)
        with torch.no_grad():
            pop_l = sl2_sc.fifo_pop_physical_pages(pids, ev_t, left_order=True, write_inplace=True)
        pop_l_cpu = pop_l.detach().cpu().tolist()
        for i in range(b):
            exp_rem_l = sl2_compose_left_order(all_mats_per_seq[i][2:])
            max_fifo_left_res = max(
                max_fifo_left_res, sl2_residual(exp_rem_l, tuple(int(x) for x in pop_l_cpu[i]))  # type: ignore[arg-type]
            )

        # 4. BLAKE3 FIFO rebuild parity over remaining pages [2..4]
        with torch.no_grad():
            b3_reb = b3_sc.fifo_rebuild_physical_pages(
                pids, seed_bank[2:].to(device), write_inplace=True
            )
        b3_reb_np = b3_reb.detach().cpu().numpy()
        for i in range(b):
            exp_b3_rem = blake3_keyed_chain(key32, [seeds_np[t, i].tobytes() for t in range(2, 5)])
            if b3_reb_np[i].tobytes() != exp_b3_rem:
                b3_fifo_mismatches += 1

        total_vectors += b

    ok = bool(
        b3_ref["blake3_ref_ok"]
        and max_sl2_res == 0
        and max_fifo_left_res == 0
        and max_fifo_right_res == 0
        and b3_step_mismatches == 0
        and b3_fifo_mismatches == 0
    )
    if not ok:
        raise AssertionError(
            f"V91 odd-shape parity failed: sl2={max_sl2_res}, fifo_l={max_fifo_left_res}, "
            f"fifo_r={max_fifo_right_res}, b3_step={b3_step_mismatches}, b3_fifo={b3_fifo_mismatches}"
        )
    return {
        "blake3_reference_check": b3_ref,
        "odd_batch_sizes": [int(x) for x in odd_batch_sizes],
        "total_vectors_checked": int(total_vectors),
        "max_sl2_step_int_residual": int(max_sl2_res),
        "max_sl2_fifo_left_inv_residual": int(max_fifo_left_res),
        "max_sl2_fifo_right_inv_residual": int(max_fifo_right_res),
        "blake3_step_byte_mismatches": int(b3_step_mismatches),
        "blake3_fifo_byte_mismatches": int(b3_fifo_mismatches),
        "odd_shape_parity_ok": ok,
    }


def run_v91_sl2_soak_benchmark(
    *,
    device: torch.device,
    batch_size: int = 32,
    soak_steps: int = DEFAULT_SOAK_STEPS,
    warmup_steps: int = 32,
    lat_iters: int = 1000,
    lat_repeats: int = 15,
    vram_cap_mb: float = DEFAULT_VRAM_CAP_MB,
    tpot_baselines_ms: Sequence[float] = DEFAULT_TPOT_BASELINES_MS,
    seed: int = 20261291,
) -> Dict[str, Any]:
    """Run ``32 B/page`` ``SL_2``-only zero-copy Radix-Fork audit & ``CUDAGraph`` soak."""
    t_start = time.perf_counter()
    bsz = max(1, int(batch_size))
    steps = max(1, int(soak_steps))

    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    n_prefix_pages = 4
    max_pages = max(256, max(2, bsz) * (n_prefix_pages + 8))
    sidecar = PagedSL2OnlySidecarV91(
        max_num_pages=max_pages,
        max_seqs=max(64, bsz * 2),
        max_blocks_per_seq=max(16, n_prefix_pages + 8),
        device=device,
    )
    n_slots = min(64, max(16, steps))
    u_bank, v_bank, _, _ = deterministic_v91_inputs(
        batch_size=max(2, bsz), n_slots=n_slots, seed=seed, device=device
    )

    # Zero-copy Radix-Fork check
    n_parents = max(1, bsz // 2)
    parent_pids: List[List[int]] = [
        sidecar.allocate_sequence_blocks(p_idx, n_prefix_pages) for p_idx in range(n_parents)
    ]
    page0 = torch.tensor([p[0] for p in parent_pids], dtype=torch.int64, device=device)
    with torch.no_grad():
        for t in range(PAGE_TOKENS_C):
            sidecar.step_physical_pages(
                page0, u_bank[t % n_slots, :n_parents], v_bank[t % n_slots, :n_parents]
            )
    before_bytes = sidecar.raw_slab.index_select(0, page0).clone()
    for p_idx in range(n_parents):
        child_id = n_parents + p_idx
        shared = sidecar.fork_sequence(p_idx, child_id)
        if shared != parent_pids[p_idx]:
            raise AssertionError("Forked child physical block_table IDs mismatch parent")
        c_tail = sidecar.append_sequence_block(child_id)
        sidecar.append_sequence_block(p_idx)
        with torch.no_grad():
            sidecar.step_physical_pages(
                torch.tensor([c_tail], dtype=torch.int64, device=device),
                u_bank[0:1, child_id],
                v_bank[0:1, child_id],
            )
    parent_untouched = bool(
        torch.equal(sidecar.raw_slab.index_select(0, page0), before_bytes)
    )

    # Exact Python parity check on 16 steps from identity
    soak_pids = torch.tensor(
        [int(sidecar.block_table[sid, sidecar.seq_num_blocks[sid] - 1].item()) for sid in range(bsz)],
        dtype=torch.int64,
        device=device,
    )
    sidecar.reset_page_ids_to_identity(soak_pids)
    par_steps = min(16, steps)
    u_cpu = u_bank[:par_steps, :bsz].detach().cpu().tolist()
    v_cpu = v_bank[:par_steps, :bsz].detach().cpu().tolist()
    with torch.no_grad():
        for t in range(par_steps):
            sidecar.step_physical_pages_inplace(
                soak_pids, u_bank[t, :bsz], v_bank[t, :bsz], write_aux_outputs=False
            )
    obs_par = sidecar.sl2_slab.index_select(0, soak_pids).detach().cpu().tolist()
    max_par_res = 0
    for i in range(bsz):
        mats = [sl2_unipotent_product(int(u_cpu[t][i]), int(v_cpu[t][i])) for t in range(par_steps)]
        exp = sl2_compose_right_order(mats)
        max_par_res = max(max_par_res, sl2_residual(exp, tuple(int(x) for x in obs_par[i])))  # type: ignore[arg-type]

    # Single-node CUDAGraph soak
    static_u = u_bank[0, :bsz].clone()
    static_v = v_bank[0, :bsz].clone()
    runner = CUDAGraphSingleNodeRunnerV91(
        device,
        lambda: sidecar.step_physical_pages_inplace(
            soak_pids, static_u, static_v, write_aux_outputs=False
        ),
    )
    captured = runner.capture_if_cuda(warmup_iters=warmup_steps)
    sidecar.reset_page_ids_to_identity(soak_pids)

    soak_faults = 0
    det_violations = 0
    ckpt = max(1, steps // 10)
    t_soak0 = time.perf_counter_ns()
    if device.type == "cuda" and torch.cuda.is_available():
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for step_i in range(steps):
            slot = step_i % n_slots
            static_u.copy_(u_bank[slot, :bsz])
            static_v.copy_(v_bank[slot, :bsz])
            runner.replay()
            if (step_i + 1) % ckpt == 0:
                inv = sidecar.check_slab_invariants(soak_pids)
                det_violations += int(inv["sl2_det_violations"]) + int(inv["sl2_range_violations"])
                if not inv["ok"]:
                    soak_faults += 1
        ev_e.record()
        torch.cuda.synchronize(device)
        soak_total_ms = float(ev_s.elapsed_time(ev_e))
    else:
        for step_i in range(steps):
            slot = step_i % n_slots
            static_u.copy_(u_bank[slot, :bsz])
            static_v.copy_(v_bank[slot, :bsz])
            runner.replay()
            if (step_i + 1) % ckpt == 0:
                inv = sidecar.check_slab_invariants(soak_pids)
                det_violations += int(inv["sl2_det_violations"]) + int(inv["sl2_range_violations"])
                if not inv["ok"]:
                    soak_faults += 1
        soak_total_ms = float(time.perf_counter_ns() - t_soak0) / 1.0e6

    final_inv = sidecar.check_slab_invariants(soak_pids)
    det_violations += int(final_inv["sl2_det_violations"]) + int(final_inv["sl2_range_violations"])
    if not final_inv["ok"]:
        soak_faults += 1

    eff_iters = max(1, int(lat_iters))
    lat_stats, _ = _measure_runner_us(
        runner, iters_per_repeat=eff_iters, repeats=lat_repeats
    )
    med_batch_us = float(lat_stats["median_us"])
    med_per_seq_us = med_batch_us / float(bsz)
    tpot_tax = {
        f"decode_4b_{int(ms)}ms_tpot_tax_pct": round((med_batch_us / (float(ms) * 1000.0)) * 100.0, 5)
        for ms in tpot_baselines_ms
    }

    peak_vram_mb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        res_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)
        peak_vram_mb = round(max(alloc_mb, res_mb), 4)
    if peak_vram_mb > float(vram_cap_mb):
        raise RuntimeError(f"SL2-only peak VRAM {peak_vram_mb:.2f} MiB > cap {vram_cap_mb:.2f} MiB")

    ok = bool(
        soak_faults == 0
        and det_violations == 0
        and max_par_res == 0
        and sidecar.fork_sidecar_copies == 0
        and sidecar.fork_copied_bytes == 0
        and parent_untouched
    )
    if not ok:
        raise AssertionError(
            f"SL2-only soak failed: faults={soak_faults}, det_viol={det_violations}, "
            f"par_res={max_par_res}, fork_copies={sidecar.fork_sidecar_copies}"
        )

    return {
        "hardware": _gpu_hw_name(device),
        "device": str(device),
        "active_backend": sidecar.active_backend,
        "batch_size": bsz,
        "sidecar_bytes_per_page": SL2_ONLY_BYTES_PER_PAGE,
        "spin4_included": False,
        "slab_max_num_pages": max_pages,
        "slab_total_bytes": int(sidecar.raw_slab.nbytes),
        "radix_fork_calls": int(sidecar.fork_calls),
        "radix_fork_shared_pages": int(sidecar.fork_shared_pages),
        "radix_fork_sidecar_copies": int(sidecar.fork_sidecar_copies),
        "radix_fork_copied_bytes": int(sidecar.fork_copied_bytes),
        "parent_prefix_untouched_after_child_decode": parent_untouched,
        "python_parity_steps_checked": par_steps,
        "python_parity_sl2_max_int_residual": int(max_par_res),
        "soak_steps": steps,
        "soak_cudagraph_captured": captured,
        "soak_faults": soak_faults,
        "soak_total_ms": round(soak_total_ms, 3),
        "soak_sl2_det_violations": det_violations,
        "steady_state_step_batch_us": lat_stats,
        "steady_state_step_per_seq_median_us": round(med_per_seq_us, 4),
        "steady_state_step_per_seq_iqr_us": round(float(lat_stats["iqr_us"]) / float(bsz), 4),
        "projected_tpot_tax_vs_4b_decode": tpot_tax,
        "peak_vram_mb": peak_vram_mb,
        "within_vram_cap": bool(peak_vram_mb <= float(vram_cap_mb)),
        "all_invariants_ok": ok,
        "wall_s": round(time.perf_counter() - t_start, 4),
    }


def run_v91_blake3_step_benchmark(
    *,
    device: torch.device,
    batch_size: int = 32,
    parity_steps: int = 16,
    warmup_steps: int = 32,
    lat_iters: int = 1000,
    lat_repeats: int = 15,
    seed: int = 20261291,
) -> Dict[str, Any]:
    """Benchmark keyed ``BLAKE3-256`` ``32 B/page`` step with exact Python bit-for-bit parity."""
    t_start = time.perf_counter()
    bsz = max(1, int(batch_size))
    p_steps = max(1, int(parity_steps))
    max_pages = max(256, bsz * 4)

    _, _, seed_bank, key32 = deterministic_v91_inputs(
        batch_size=bsz, n_slots=max(16, p_steps), seed=seed + 101, device=device
    )
    sc = PagedBlake3SidecarV91(
        key32=key32, max_num_pages=max_pages, max_seqs=max(64, bsz * 2), device=device
    )
    pids = torch.arange(bsz, dtype=torch.int64, device=device)

    # Bit-for-bit parity vs pure-Python BLAKE3 reference
    seeds_np = seed_bank[:p_steps].detach().cpu().numpy()
    with torch.no_grad():
        for t in range(p_steps):
            sc.step_physical_pages_inplace(pids, seed_bank[t], write_aux_outputs=False)
    obs_np = sc.raw_slab.index_select(0, pids).detach().cpu().numpy()
    mismatches = 0
    for i in range(bsz):
        exp = blake3_keyed_chain(key32, [seeds_np[t, i].tobytes() for t in range(p_steps)])
        if obs_np[i].tobytes() != exp:
            mismatches += 1
    if mismatches != 0:
        raise AssertionError(f"BLAKE3 step parity failed: {mismatches}/{bsz} mismatches")

    # Single-node CUDAGraph steady-state timing
    static_seed = seed_bank[0].clone()
    runner = CUDAGraphSingleNodeRunnerV91(
        device,
        lambda: sc.step_physical_pages_inplace(pids, static_seed, write_aux_outputs=False),
    )
    captured = runner.capture_if_cuda(warmup_iters=warmup_steps)
    lat_stats, _ = _measure_runner_us(
        runner, iters_per_repeat=max(1, int(lat_iters)), repeats=lat_repeats
    )
    med_batch_us = float(lat_stats["median_us"])

    return {
        "hardware": _gpu_hw_name(device),
        "device": str(device),
        "active_backend": sc.active_backend,
        "batch_size": bsz,
        "sidecar_bytes_per_page": BLAKE3_BYTES_PER_PAGE,
        "hash_mode": "BLAKE3-256 keyed single 64B block (prev_hash || page_seed), t=0, flags=27",
        "suffix_rollback_note": "O(1) copy only via saved 32B/step hash checkpoint (non-invertible)",
        "parity_steps_checked": p_steps,
        "parity_byte_mismatches": mismatches,
        "step_cudagraph_captured": captured,
        "steady_state_step_batch_us": lat_stats,
        "steady_state_step_per_seq_median_us": round(med_batch_us / float(bsz), 4),
        "steady_state_step_per_seq_iqr_us": round(float(lat_stats["iqr_us"]) / float(bsz), 4),
        "all_invariants_ok": True,
        "wall_s": round(time.perf_counter() - t_start, 4),
    }


def _build_sl2_window_inputs_on_device(
    *,
    window_n: int,
    max_m: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[SL2Matrix], List[List[SL2Matrix]]]:
    """Generate SL_2 window state ``W_0 = G_0*...*G_{N-1}`` and evicted ``G_0..G_{max_m-1}``.

    Computes ``W_0`` on CPU in exact Python ints once per ``(window_n, batch_size)`` for fast,
    zero-drift ground truth, then transfers ``W_0`` and ``evicted`` tensors to ``device``.
    """
    u_cpu, v_cpu, _, _ = deterministic_v91_inputs(
        batch_size=batch_size, n_slots=window_n, seed=seed, device=torch.device("cpu")
    )
    u_list = u_cpu.tolist()
    v_list = v_cpu.tolist()
    ev_mats_by_m: List[List[List[int]]] = [[] for _ in range(max_m)]
    w0_rows: List[SL2Matrix] = []
    ev_seqs: List[List[SL2Matrix]] = []

    for i in range(batch_size):
        acc: SL2Matrix = SL2_EYE
        ev_i: List[SL2Matrix] = []
        for t in range(window_n):
            g_t = sl2_unipotent_product(int(u_list[t][i]), int(v_list[t][i]))
            acc = sl2_mul(acc, g_t)
            if t < max_m:
                ev_i.append(g_t)
                ev_mats_by_m[t].append(list(g_t))
        w0_rows.append(acc)
        ev_seqs.append(ev_i)

    w0_t = torch.tensor(w0_rows, dtype=torch.int64, device=device).contiguous()
    ev_t = torch.tensor(ev_mats_by_m, dtype=torch.int64, device=device).contiguous()
    return w0_t, ev_t, w0_rows, ev_seqs


def run_v91_fifo_head_to_head(
    *,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 8, 32),
    window_sizes: Sequence[int] = (256, 1024, 4096),
    fifo_m: Sequence[int] = (1, 8, 64),
    warmup_steps: int = 16,
    lat_repeats: int = 15,
    dry_run: bool = False,
    seed: int = 20261291,
) -> List[Dict[str, Any]]:
    """Head-to-head FIFO front-pop benchmark: ``SL_2`` ``O(m)`` vs ``BLAKE3-256`` ``O(N - m)``."""
    results: List[Dict[str, Any]] = []
    max_m_req = max(int(m) for m in fifo_m)
    is_cuda = device.type == "cuda" and torch.cuda.is_available()

    for bsz in batch_sizes:
        b = int(bsz)
        pids = torch.arange(b, dtype=torch.int64, device=device)
        max_pages = max(256, b * 2)
        sl2_sc = PagedSL2OnlySidecarV91(max_num_pages=max_pages, max_seqs=max(64, b), device=device)
        key_seed = deterministic_v91_inputs(
            batch_size=1, n_slots=1, seed=seed + 777 + b, device=torch.device("cpu")
        )[3]
        b3_sc = PagedBlake3SidecarV91(
            key32=key_seed, max_num_pages=max_pages, max_seqs=max(64, b), device=device
        )

        for n_win in window_sizes:
            n = int(n_win)
            valid_ms = [int(m) for m in fifo_m if int(m) < n]
            if not valid_ms:
                continue
            eff_max_m = max(valid_ms)
            w0_t, ev_all_t, w0_rows, ev_seqs = _build_sl2_window_inputs_on_device(
                window_n=n, max_m=eff_max_m, batch_size=b, seed=seed + n * 17 + b, device=device
            )
            sl2_sc.sl2_slab.index_copy_(0, pids, w0_t)

            # Generate full N page seeds for BLAKE3
            _, _, b3_seeds_cpu, _ = deterministic_v91_inputs(
                batch_size=b, n_slots=n, seed=seed + n * 31 + b, device=torch.device("cpu")
            )
            b3_seeds_dev = b3_seeds_cpu.to(device).contiguous()
            b3_seeds_np = b3_seeds_cpu.numpy()

            out_sl2 = torch.empty((b, 4), dtype=torch.int64, device=device)
            out_b3 = torch.empty((b, 32), dtype=torch.uint8, device=device)

            for m in valid_ms:
                rem_len = n - m
                ev_m = ev_all_t[:m].contiguous()
                rem_seeds_m = b3_seeds_dev[m:].contiguous()

                # 1. Exact correctness check (SL_2 O(m) left-inverse vs fresh window; BLAKE3 vs Python)
                with torch.no_grad():
                    sl2_sc.fifo_pop_physical_pages_inplace(
                        pids, ev_m, out_sl2=out_sl2, left_order=True, write_inplace=False
                    )
                    b3_sc.fifo_rebuild_physical_pages_inplace(
                        pids, rem_seeds_m, out_hashes=out_b3, write_inplace=False
                    )
                obs_sl2_pop = out_sl2.detach().cpu().tolist()
                obs_b3_reb = out_b3.detach().cpu().numpy()

                # Re-verify SL_2 exact algebraic identity: G_0..G_{m-1} * popped == W_0 (and fresh check on seq 0)
                max_sl2_res = 0
                for i in range(b):
                    popped_i = tuple(int(x) for x in obs_sl2_pop[i])
                    if sl2_det(popped_i) != 1:  # type: ignore[arg-type]
                        max_sl2_res = max(max_sl2_res, 1)
                    reconstructed = sl2_mul(sl2_compose_left_order(ev_seqs[i][:m]), popped_i)  # type: ignore[arg-type]
                    max_sl2_res = max(max_sl2_res, sl2_residual(w0_rows[i], reconstructed))
                # Also independently cross-check seq 0 against fresh Python recompute of W[m..N)
                check_b3_n = b if (is_cuda and n <= 1024) else min(b, 2)
                b3_mismatches = 0
                for i in range(check_b3_n):
                    exp_b3 = blake3_keyed_chain(
                        key_seed, [b3_seeds_np[t, i].tobytes() for t in range(m, n)]
                    )
                    if obs_b3_reb[i].tobytes() != exp_b3:
                        b3_mismatches += 1
                if max_sl2_res != 0 or b3_mismatches != 0:
                    raise AssertionError(
                        f"FIFO parity failed (B={b}, N={n}, m={m}): "
                        f"sl2_res={max_sl2_res}, b3_mismatches={b3_mismatches}"
                    )

                # 2. Single-node CUDAGraph median + IQR timing
                sl2_runner = CUDAGraphSingleNodeRunnerV91(
                    device,
                    lambda _ev=ev_m: sl2_sc.fifo_pop_physical_pages_inplace(
                        pids, _ev, out_sl2=out_sl2, left_order=True, write_inplace=False
                    ),
                )
                b3_runner = CUDAGraphSingleNodeRunnerV91(
                    device,
                    lambda _rs=rem_seeds_m: b3_sc.fifo_rebuild_physical_pages_inplace(
                        pids, _rs, out_hashes=out_b3, write_inplace=False
                    ),
                )
                sl2_cap = sl2_runner.capture_if_cuda(warmup_iters=warmup_steps)
                b3_cap = b3_runner.capture_if_cuda(warmup_iters=max(4, warmup_steps // 2))

                if is_cuda:
                    sl2_iters = 200 if m <= 8 else 100
                    b3_iters = 50 if rem_len <= 512 else (20 if rem_len <= 2048 else 10)
                    warm = 8
                else:
                    sl2_iters = 2 if dry_run else 5
                    b3_iters = 1
                    warm = 1

                sl2_stats, _ = _measure_runner_us(
                    sl2_runner, iters_per_repeat=sl2_iters, repeats=lat_repeats, warmup_replays=warm
                )
                b3_stats, _ = _measure_runner_us(
                    b3_runner, iters_per_repeat=b3_iters, repeats=lat_repeats, warmup_replays=warm
                )
                sl2_med = max(float(sl2_stats["median_us"]), 1e-6)
                b3_med = float(b3_stats["median_us"])
                speedup = b3_med / sl2_med

                results.append(
                    {
                        "batch_size": b,
                        "window_n": n,
                        "fifo_m": m,
                        "remaining_pages": rem_len,
                        "active_backend": sl2_sc.active_backend,
                        "sl2_complexity": "O(m)",
                        "blake3_complexity": "O(N-m)",
                        "sl2_cudagraph_captured": sl2_cap,
                        "blake3_cudagraph_captured": b3_cap,
                        "sl2_parity_max_int_residual": max_sl2_res,
                        "blake3_parity_seqs_checked": check_b3_n,
                        "blake3_parity_byte_mismatches": b3_mismatches,
                        "sl2_fifo_pop_us": sl2_stats,
                        "blake3_fifo_rebuild_us": b3_stats,
                        "speedup_blake3_over_sl2_median": round(speedup, 3),
                        "sl2_per_seq_median_us": round(float(sl2_stats["median_us"]) / float(b), 4),
                        "blake3_per_seq_median_us": round(
                            float(b3_stats["median_us"]) / float(b), 4
                        ),
                    }
                )
    return results


def run_v91_selftest() -> Dict[str, Any]:
    """Fast pure-CPU correctness selftest covering BLAKE3, SL_2, FIFO pop, and CUDA source."""
    b3_rep = verify_blake3_reference()
    odd_rep = run_v91_odd_shape_and_parity_audit(
        device=torch.device("cpu"), odd_batch_sizes=(1, 7, 17), seed=20261291
    )
    # Check CUDA source structural sanity
    required_tokens = (
        "__umul64hi",
        "fused_sl2_only_step_v91",
        "fused_sl2_fifo_pop_v91",
        "fused_blake3_step_v91",
        "fused_blake3_fifo_rebuild_v91",
        "KEYED_HASH",
    )
    missing = [t for t in required_tokens if t not in _V91_CUDA_SRC]
    brace_bal = _V91_CUDA_SRC.count("{") - _V91_CUDA_SRC.count("}")
    if missing or brace_bal != 0:
        raise AssertionError(f"CUDA source sanity failed: missing={missing}, brace_bal={brace_bal}")
    return {
        "schema": SCHEMA_VERSION,
        "selftest_ok": True,
        "cuda_src_required_tokens_ok": True,
        "cuda_src_brace_balance": brace_bal,
        "blake3_ref_ok": b3_rep["blake3_ref_ok"],
        "odd_shape_parity_ok": odd_rep["odd_shape_parity_ok"],
        "max_sl2_step_int_residual": odd_rep["max_sl2_step_int_residual"],
        "max_sl2_fifo_left_inv_residual": odd_rep["max_sl2_fifo_left_inv_residual"],
        "max_sl2_fifo_right_inv_residual": odd_rep["max_sl2_fifo_right_inv_residual"],
        "blake3_step_byte_mismatches": odd_rep["blake3_step_byte_mismatches"],
        "blake3_fifo_byte_mismatches": odd_rep["blake3_fifo_byte_mismatches"],
    }
