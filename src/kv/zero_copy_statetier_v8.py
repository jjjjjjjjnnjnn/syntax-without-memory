#!/usr/bin/env python3
"""Breakthrough #2 CPU Reference: Zero-Copy Split-K + Live Factored StateTier (`src/kv/zero_copy_statetier_v8.py`).

Implements two strictly offline, CPU-verifiable reference engines for Breakthrough #2:

1. **Part A — Zero-Copy Register-Dequant Split-K Attention (`ZeroCopySplitKConfig`):**
   - Supports ``head_dim in (128, 256)`` (``Hermes-3-3B`` ``8 KV heads x D=128`` and
     ``Qwen3.5-4B`` ``4 KV heads x D=256``), ``C=16`` physical block alignment
     (``block_size=16``), and symmetric group-wise INT4 packing (``uint8`` nibbles +
     per-group scale) with **zero persistent unpacked 16-bit prefix shadow slab**
     (``persistent_shadow_slab_bytes == 0``).
   - ``hd1_hd2_fast_rotate(x, seeds, inverse=False)``: procedural ``O(D log D)``
     post-RoPE structured ``H D_1 H D_2`` orthogonal Walsh-Hadamard + Feistel
     Rademacher diagonal-sign transform requiring only ``8 B`` per KV head
     (``256 B`` total across ``Qwen3.5-4B``'s ``8 x 4 = 32`` full-attention KV heads
     vs ``8.00 MiB`` dense FP32 matrices).
   - ``zero_copy_splitk_packed_attention``: rotates incoming ``query`` once via
     ``hd1_hd2_fast_rotate`` (``post_rope_rotation_score_eq``), iterates across
     ``C=16``-aligned Split-K chunks with transient tile dequantization and online
     log-sum-exp FlashDecoding merge in the rotated V domain, and applies
     ``hd1_hd2_fast_rotate(..., inverse=True)`` **once** to the final
     ``[B, H_q, Q, D]`` output (``value_rotation_unfold_eq``).

2. **Part B — Live Factored GDN ``StateTier`` (``LiveFactoredStateTier``):**
   - Calls ``validate_live_recurrent_dtype(dtype, context="live_step")`` from
     ``src/kv/gdn_state_codec.py`` so ``torch.bfloat16`` (and unapproved ``float16``)
     live accumulators/steps are unconditionally rejected with ``ValueError``
     (``sglang#51531``), requiring ``torch.float32`` active stepping.
   - Represents recurrent state ``S_t in R^{d_k x d_v}`` in low-rank factored form
     ``U_t diag(Sigma_t) V_t^T`` (``r_base=8``, ``r_boost=16``), buffering rank-1
     Gated DeltaNet updates ``S_{t+1} = alpha_t S_t + beta_t k_t (v_t - S_t^T k_t)^T``
     across each ``C=16`` window without materializing ``d_k x d_v``.
   - Re-truncates **only** at ``C=16`` block boundaries via thin QR + small
     ``(r+C) x (r+C)`` SVD, enforced by the **Weyl Tail-Ratio Guard**: when
     discarded tail energy ratio ``tau = ||Sigma_tail||_F^2 / ||Sigma_all||_F^2 > 0.05``,
     rank boosts ``r: 8 -> 16`` with hysteresis decay back to ``r=8`` when sustained
     base tail energy satisfies ``tau_base < 0.01`` for consecutive blocks.
   - Reports exact MAC accounting comparing dense ``d_k * d_v`` step MACs vs
     factored ``C=16`` amortized MACs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

from .gdn_state_codec import validate_live_recurrent_dtype

__all__ = [
    "BLOCK_SIZE_C",
    "SUPPORTED_HEAD_DIMS",
    "ZeroCopySplitKConfig",
    "ZeroCopyPackedKV",
    "derive_layer_head_seeds",
    "fwht_last_dim",
    "hd1_hd2_fast_rotate",
    "pack_zero_copy_kv",
    "dequantize_zero_copy_kv_fp64",
    "zero_copy_splitk_packed_attention",
    "fp64_full_dequant_oracle_attention",
    "verify_zero_copy_splitk_equivalence",
    "LiveFactoredStateTier",
    "dense_gdn_step",
    "run_dense_gdn_sequence",
    "run_frozen_static_statetier_sequence",
]

BLOCK_SIZE_C: int = 16
SUPPORTED_HEAD_DIMS: Tuple[int, ...] = (128, 256)
_SEED_D1_SALT: int = 0x1B873593
_SEED_D2_SALT: int = 0xE6546B64
_SEED_V_XOR: int = 0x517CC1B727220A95


# =============================================================================
# Part A — Procedural HD_1 HD_2 Rotation & Zero-Copy Split-K Attention
# =============================================================================


@dataclass(frozen=True)
class ZeroCopySplitKConfig:
    """Configuration for C=16 aligned INT4 zero-copy Split-K attention."""

    head_dim: int = 256
    block_size: int = BLOCK_SIZE_C
    group_size: int = 64
    split_k_blocks: int = 4
    scale_dtype: str = "float32"

    def __post_init__(self) -> None:
        if int(self.head_dim) not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"ZeroCopySplitKConfig supports head_dim in {SUPPORTED_HEAD_DIMS}, got {self.head_dim}"
            )
        if int(self.block_size) <= 0 or (int(self.block_size) % BLOCK_SIZE_C) != 0:
            raise ValueError(
                f"block_size must be a positive multiple of C={BLOCK_SIZE_C}, got {self.block_size}"
            )
        if (
            int(self.group_size) <= 0
            or (int(self.group_size) % 2) != 0
            or (int(self.head_dim) % int(self.group_size)) != 0
        ):
            raise ValueError(
                f"group_size={self.group_size} must be positive, even, and divide head_dim={self.head_dim}"
            )
        if int(self.split_k_blocks) < 1:
            raise ValueError(f"split_k_blocks must be >= 1, got {self.split_k_blocks}")
        if str(self.scale_dtype) not in ("float16", "float32"):
            raise ValueError(f"scale_dtype must be 'float16' or 'float32', got {self.scale_dtype!r}")

    @property
    def persistent_shadow_slab_bytes(self) -> int:
        return 0

    @property
    def n_groups(self) -> int:
        return int(self.head_dim) // int(self.group_size)

    @property
    def chunk_tokens(self) -> int:
        return int(self.split_k_blocks) * int(self.block_size)

    @property
    def resolved_scale_dtype(self) -> torch.dtype:
        return torch.float16 if str(self.scale_dtype) == "float16" else torch.float32

    def dense_rotation_matrix_bytes(self, n_layers: int, n_kv_heads: int) -> int:
        return int(n_layers) * int(n_kv_heads) * int(self.head_dim) * int(self.head_dim) * 4

    def seed_metadata_bytes(self, n_layers: int, n_kv_heads: int) -> int:
        return int(n_layers) * int(n_kv_heads) * 8

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["persistent_shadow_slab_bytes"] = 0
        d["chunk_tokens"] = self.chunk_tokens
        return d


def derive_layer_head_seeds(
    n_layers: int,
    n_kv_heads: int,
    *,
    master_seed: int = 20261213,
) -> torch.Tensor:
    """Derive deterministic 64-bit per-(layer, kv_head) seeds (`8 B/head`).

    For ``Qwen3.5-4B`` (8 full-attention layers x 4 KV heads), total seed storage is
    ``32 x 8 B = 256 B`` (vs ``8.00 MiB`` dense FP32 rotation matrices).
    """
    nl = int(n_layers)
    nh = int(n_kv_heads)
    if nl < 1 or nh < 1:
        raise ValueError(f"n_layers and n_kv_heads must be >= 1, got ({n_layers}, {n_kv_heads})")
    base = int(master_seed) & 0xFFFFFFFFFFFFFFFF
    rows: List[List[int]] = []
    for li in range(nl):
        row: List[int] = []
        for hi in range(nh):
            z = (base + ((li + 1) * 0x9E3779B97F4A7C15) + ((hi + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
            # Keep bit 63 clear so values represent exact non-negative 63-bit/64-bit int64 slots without signed surprise
            row.append(int(z & 0x7FFFFFFFFFFFFFFF))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def _feistel_rademacher_signs(
    seeds_1d: torch.Tensor,
    dim: int,
    *,
    salt: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Materialize Rademacher diagonal signs in `{-1, +1}^D` from 64-bit seeds without RNG state."""
    s = seeds_1d.to(device=device, dtype=torch.int64).reshape(-1, 1)
    idx = torch.arange(int(dim), device=device, dtype=torch.int64).unsqueeze(0)
    s_lo = s & 0xFFFFFFFF
    s_hi = (s >> 32) & 0xFFFFFFFF
    x = (s_lo ^ idx ^ int(salt & 0xFFFFFFFF)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ (x >> 13) ^ s_hi) & 0xFFFFFFFF
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    bits = x & 1
    return (bits * 2 - 1).to(dtype=dtype)


def _resolve_head_seeds(
    x: torch.Tensor,
    seeds: Union[int, torch.Tensor, Sequence[int]],
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Resolve `seeds` into 1D `int64` tensor and broadcast view shape matching `x`."""
    ndim = x.ndim
    if ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    d = int(x.shape[-1])
    dev = x.device

    if isinstance(seeds, int):
        s_t = torch.tensor([int(seeds)], dtype=torch.int64, device=dev)
        return s_t, (1,) * (ndim - 1) + (d,)

    if isinstance(seeds, torch.Tensor):
        s_raw = seeds.to(device=dev, dtype=torch.int64)
    else:
        s_raw = torch.tensor([int(v) for v in seeds], dtype=torch.int64, device=dev)

    if s_raw.ndim == 0 or (s_raw.ndim == 1 and int(s_raw.numel()) == 1):
        return s_raw.reshape(1), (1,) * (ndim - 1) + (d,)

    if s_raw.ndim == 1:
        n_s = int(s_raw.numel())
        if ndim == 3:
            h = int(x.shape[0])
            if h == n_s:
                return s_raw, (h, 1, d)
            if h % n_s == 0:
                return s_raw.repeat_interleave(h // n_s), (h, 1, d)
        elif ndim == 4:
            h = int(x.shape[1])
            if h == n_s:
                return s_raw, (1, h, 1, d)
            if h % n_s == 0:
                return s_raw.repeat_interleave(h // n_s), (1, h, 1, d)
        raise ValueError(
            f"1D seeds length {n_s} incompatible with tensor shape {tuple(int(v) for v in x.shape)}"
        )

    if s_raw.ndim == 2 and ndim == 4:
        bsz, h = int(x.shape[0]), int(x.shape[1])
        sb, sh = int(s_raw.shape[0]), int(s_raw.shape[1])
        if sb == bsz and (sh == h or h % sh == 0):
            s_exp = s_raw if sh == h else s_raw.repeat_interleave(h // sh, dim=1)
            return s_exp.reshape(-1), (bsz, h, 1, d)

    raise ValueError(
        f"Unsupported seeds shape {tuple(int(v) for v in s_raw.shape)} for x shape {tuple(int(v) for v in x.shape)}"
    )


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (``O(D log D)``).

    Preserves ``float64`` precision when ``x.dtype == torch.float64`` (for FP64 oracle
    validation) and ``float32`` when ``x.dtype == torch.float32``.
    """
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_last_dim requires positive power-of-2 last dim, got {d}")
    if d == 1:
        return x.clone()

    orig_dtype = x.dtype
    work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
    work = x.to(dtype=work_dtype).reshape(-1, d)
    n_rows = int(work.shape[0])
    h = 1
    while h < d:
        work = work.view(n_rows, d // (2 * h), 2, h)
        a = work[:, :, 0, :]
        b = work[:, :, 1, :]
        work = torch.cat((a + b, a - b), dim=-1).reshape(n_rows, d)
        h *= 2
    out = work * (1.0 / math.sqrt(float(d)))
    out = out.reshape(x.shape)
    return out if out.dtype == orig_dtype else out.to(dtype=orig_dtype)


def hd1_hd2_fast_rotate(
    x: torch.Tensor,
    seeds: Union[int, torch.Tensor, Sequence[int]],
    inverse: bool = False,
) -> torch.Tensor:
    """Apply exact orthogonal ``H D_1 H D_2`` Walsh-Hadamard + Rademacher rotation (``O(D log D)``).

    Forward (``inverse=False``): ``y = H_D (D_1 * H_D (D_2 * x))``.
    Inverse (``inverse=True``):  ``x = D_2 * H_D (D_1 * H_D (y))``.

    Since ``H_D`` and ``D_i`` are symmetric and involutory (``H_D^2 = D_i^2 = I``),
    the inverse matches the transpose ``R^T``, preserving inner products
    (``post_rope_rotation_score_eq``) and linearity of weighted value sums
    (``value_rotation_unfold_eq``).
    """
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"hd1_hd2_fast_rotate requires power-of-2 last dim, got {d}")

    orig_dtype = x.dtype
    work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
    x_w = x.to(dtype=work_dtype)

    seeds_flat, view_shape = _resolve_head_seeds(x_w, seeds)
    d1 = _feistel_rademacher_signs(seeds_flat, d, salt=_SEED_D1_SALT, dtype=work_dtype, device=x_w.device).view(view_shape)
    d2 = _feistel_rademacher_signs(seeds_flat, d, salt=_SEED_D2_SALT, dtype=work_dtype, device=x_w.device).view(view_shape)

    if not inverse:
        y = fwht_last_dim(x_w * d2)
        y = fwht_last_dim(y * d1)
    else:
        y = fwht_last_dim(x_w) * d1
        y = fwht_last_dim(y) * d2

    return y if y.dtype == orig_dtype else y.to(dtype=orig_dtype)


@dataclass
class ZeroCopyPackedKV:
    """C=16 block-aligned INT4 packed K/V cache with ZERO persistent 16-bit shadow slab."""

    config: ZeroCopySplitKConfig
    batch_size: int
    n_kv_heads: int
    seq_len: int
    n_blocks: int
    k_packed: torch.Tensor  # [B, H_kv, n_blocks, C, D // 2] uint8
    k_scale: torch.Tensor   # [B, H_kv, n_blocks, C, n_groups] scale_dtype
    v_packed: torch.Tensor  # [B, H_kv, n_blocks, C, D // 2] uint8
    v_scale: torch.Tensor   # [B, H_kv, n_blocks, C, n_groups] scale_dtype
    k_seeds: torch.Tensor   # [H_kv] int64
    v_seeds: torch.Tensor   # [H_kv] int64

    @property
    def persistent_shadow_slab_bytes(self) -> int:
        """Always 0: never materializes or caches a persistent unpacked 16-bit prefix slab."""
        return 0

    def dense_shadow_bytes(self, bits: int = 16) -> int:
        """Byte footprint of a persistent 16-bit unpacked K+V shadow cache of length `seq_len`."""
        bytes_per_elem = int(bits) // 8
        return 2 * int(self.batch_size) * int(self.n_kv_heads) * int(self.seq_len) * int(self.config.head_dim) * bytes_per_elem

    def packed_payload_bytes(self) -> int:
        return int(
            self.k_packed.numel() * self.k_packed.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_packed.numel() * self.v_packed.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )

    def seed_bytes(self) -> int:
        return int(self.k_seeds.numel() * self.k_seeds.element_size())

    def total_bytes(self) -> int:
        return self.packed_payload_bytes() + self.seed_bytes()

    def compression_ratio_vs_fp16(self) -> float:
        return float(self.dense_shadow_bytes(16)) / float(max(1, self.total_bytes()))


def _quantize_symmetric_int4_blocks(
    x_rot: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    scale_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Pad sequence axis to `C=block_size` blocks and pack symmetric signed INT4 [-7, +7]."""
    bsz, h_kv, seq_len, d = [int(v) for v in x_rot.shape]
    c = int(block_size)
    n_blocks = max(1, (seq_len + c - 1) // c) if seq_len > 0 else 0
    s_pad = n_blocks * c
    dev = x_rot.device
    if s_pad > seq_len:
        pad = torch.zeros((bsz, h_kv, s_pad - seq_len, d), dtype=x_rot.dtype, device=dev)
        x_pad = torch.cat((x_rot, pad), dim=-2)
    else:
        x_pad = x_rot

    n_groups = d // int(group_size)
    xf = x_pad.float().reshape(bsz, h_kv, n_blocks, c, n_groups, int(group_size))
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(dtype=scale_dtype)
    sc_f = scale.float().clamp_min(1e-12)
    q_signed = torch.round(xf / sc_f).clamp(-7.0, 7.0).to(torch.int64)
    u4 = (q_signed + 8).to(torch.uint8).reshape(bsz, h_kv, n_blocks, c, d // 2, 2)
    packed = ((u4[..., 0] & 0x0F) | ((u4[..., 1] & 0x0F) << 4)).contiguous()
    scale_out = scale.squeeze(-1).contiguous()
    return packed, scale_out, seq_len, n_blocks


def _dequantize_int4_chunk(
    packed_chunk: torch.Tensor,
    scale_chunk: torch.Tensor,
    *,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Transiently unpack a C-aligned INT4 chunk `[B, H_kv, n_c, C, D//2]` -> `[B, H_kv, n_c*C, D]`."""
    bsz, h_kv, n_c, c, half_d = [int(v) for v in packed_chunk.shape]
    d = half_d * 2
    n_groups = d // int(group_size)
    p_u8 = packed_chunk.to(torch.uint8)
    lo = (p_u8 & 0x0F).to(out_dtype) - 8.0
    hi = ((p_u8 >> 4) & 0x0F).to(out_dtype) - 8.0
    unpacked = torch.stack((lo, hi), dim=-1).reshape(bsz, h_kv, n_c * c, n_groups, int(group_size))
    sc = scale_chunk.to(dtype=out_dtype).reshape(bsz, h_kv, n_c * c, n_groups, 1)
    return (unpacked * sc).reshape(bsz, h_kv, n_c * c, d)


def _derive_v_seeds(k_seeds: torch.Tensor) -> torch.Tensor:
    return (k_seeds ^ _SEED_V_XOR) & 0x7FFFFFFFFFFFFFFF


def pack_zero_copy_kv(
    k_post_rope: torch.Tensor,
    v: torch.Tensor,
    config: ZeroCopySplitKConfig,
    *,
    k_seeds: Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
    v_seeds: Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
    master_seed: int = 20261213,
) -> ZeroCopyPackedKV:
    """Rotate post-RoPE K and V via ``hd1_hd2_fast_rotate`` and pack into C=16 INT4 blocks.

    Retains strictly zero persistent unpacked 16-bit prefix shadow slab
    (``persistent_shadow_slab_bytes == 0``).
    """
    if k_post_rope.ndim != 4 or v.ndim != 4:
        raise ValueError("k_post_rope and v must be 4D tensors [B, H_kv, S, D]")
    if k_post_rope.shape != v.shape:
        raise ValueError(f"k_post_rope shape {tuple(k_post_rope.shape)} != v shape {tuple(v.shape)}")
    bsz, h_kv, seq_len, d = [int(x) for x in k_post_rope.shape]
    if d != int(config.head_dim):
        raise ValueError(f"tensor head_dim={d} != config.head_dim={config.head_dim}")

    dev = k_post_rope.device
    if k_seeds is None:
        ks_t = derive_layer_head_seeds(1, h_kv, master_seed=master_seed).squeeze(0).to(device=dev)
    elif isinstance(k_seeds, int):
        ks_t = torch.full((h_kv,), int(k_seeds) & 0x7FFFFFFFFFFFFFFF, dtype=torch.int64, device=dev)
    elif isinstance(k_seeds, torch.Tensor):
        ks_t = k_seeds.to(device=dev, dtype=torch.int64).reshape(-1)
    else:
        ks_t = torch.tensor([int(x) for x in k_seeds], dtype=torch.int64, device=dev)
    if int(ks_t.numel()) != h_kv:
        raise ValueError(f"k_seeds length {int(ks_t.numel())} != n_kv_heads={h_kv}")

    if v_seeds is None:
        vs_t = _derive_v_seeds(ks_t)
    elif isinstance(v_seeds, int):
        vs_t = torch.full((h_kv,), int(v_seeds) & 0x7FFFFFFFFFFFFFFF, dtype=torch.int64, device=dev)
    elif isinstance(v_seeds, torch.Tensor):
        vs_t = v_seeds.to(device=dev, dtype=torch.int64).reshape(-1)
    else:
        vs_t = torch.tensor([int(x) for x in v_seeds], dtype=torch.int64, device=dev)
    if int(vs_t.numel()) != h_kv:
        raise ValueError(f"v_seeds length {int(vs_t.numel())} != n_kv_heads={h_kv}")

    k_rot = hd1_hd2_fast_rotate(k_post_rope.float(), ks_t, inverse=False)
    v_rot = hd1_hd2_fast_rotate(v.float(), vs_t, inverse=False)

    sc_dt = config.resolved_scale_dtype
    k_packed, k_scale, s_len, n_blocks = _quantize_symmetric_int4_blocks(
        k_rot, block_size=config.block_size, group_size=config.group_size, scale_dtype=sc_dt
    )
    v_packed, v_scale, _, _ = _quantize_symmetric_int4_blocks(
        v_rot, block_size=config.block_size, group_size=config.group_size, scale_dtype=sc_dt
    )
    return ZeroCopyPackedKV(
        config=config,
        batch_size=bsz,
        n_kv_heads=h_kv,
        seq_len=s_len,
        n_blocks=n_blocks,
        k_packed=k_packed,
        k_scale=k_scale,
        v_packed=v_packed,
        v_scale=v_scale,
        k_seeds=ks_t,
        v_seeds=vs_t,
    )


def dequantize_zero_copy_kv_fp64(pkt: ZeroCopyPackedKV) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP64 oracle dequantization + inverse ``hd1_hd2_fast_rotate`` back to unrotated KV."""
    if pkt.seq_len == 0:
        d = int(pkt.config.head_dim)
        empty = torch.empty((pkt.batch_size, pkt.n_kv_heads, 0, d), dtype=torch.float64, device=pkt.k_packed.device)
        return empty, empty.clone()
    k_rot_64 = _dequantize_int4_chunk(
        pkt.k_packed, pkt.k_scale, group_size=pkt.config.group_size, out_dtype=torch.float64
    )[:, :, : pkt.seq_len, :]
    v_rot_64 = _dequantize_int4_chunk(
        pkt.v_packed, pkt.v_scale, group_size=pkt.config.group_size, out_dtype=torch.float64
    )[:, :, : pkt.seq_len, :]
    k_unrot = hd1_hd2_fast_rotate(k_rot_64, pkt.k_seeds, inverse=True)
    v_unrot = hd1_hd2_fast_rotate(v_rot_64, pkt.v_seeds, inverse=True)
    return k_unrot, v_unrot


def _chunk_mask_slice(
    attention_mask: Optional[torch.Tensor],
    *,
    bsz: int,
    h_q: int,
    h_kv: int,
    q_len: int,
    t_start: int,
    t_end: int,
    seq_len_pre: int,
    tail_len: int,
    causal: bool,
    device: torch.device,
    is_tail: bool = False,
) -> Optional[torch.Tensor]:
    """Build `[B, H_kv, (H_q//H_kv)*Q, chunk_len]` additive mask (`-inf` where disallowed)."""
    c_len = t_end - t_start
    n_rep = h_q // h_kv
    rows = n_rep * q_len
    valid_end = (seq_len_pre + tail_len) if is_tail else seq_len_pre
    valid_tok = max(0, min(c_len, valid_end - t_start))
    mask_add: Optional[torch.Tensor] = None

    if valid_tok < c_len:
        pad_ok = torch.arange(c_len, device=device) < valid_tok
        m_pad = torch.where(pad_ok, 0.0, -math.inf).view(1, 1, 1, c_len).expand(bsz, h_kv, rows, c_len)
        mask_add = m_pad

    if attention_mask is not None:
        m = attention_mask.to(device=device)
        m_len = int(m.shape[-1])
        expected_tot = seq_len_pre + tail_len
        if m_len != expected_tot:
            raise ValueError(f"attention_mask last dim {m_len} != total seq_len {expected_tot}")
        m_sl = m[..., t_start : t_start + valid_tok]
        if valid_tok < c_len:
            if m_sl.dtype == torch.bool:
                pad_f = torch.zeros((*m_sl.shape[:-1], c_len - valid_tok), dtype=torch.bool, device=device)
                m_sl = torch.cat((m_sl, pad_f), dim=-1)
            else:
                pad_f = torch.full((*m_sl.shape[:-1], c_len - valid_tok), -math.inf, dtype=torch.float32, device=device)
                m_sl = torch.cat((m_sl, pad_f), dim=-1)
        m_4d = m_sl
        while m_4d.ndim < 4:
            m_4d = m_4d.unsqueeze(0)
        if m_4d.shape[0] == 1 and bsz > 1:
            m_4d = m_4d.expand(bsz, *m_4d.shape[1:])
        if m_4d.shape[1] == 1 and h_q > 1:
            m_4d = m_4d.expand(bsz, h_q, *m_4d.shape[2:])
        elif m_4d.shape[1] == h_kv and n_rep > 1:
            m_4d = m_4d.repeat_interleave(n_rep, dim=1)
        if m_4d.shape[2] == 1 and q_len > 1:
            m_4d = m_4d.expand(bsz, h_q, q_len, c_len)
        m_grp = m_4d.reshape(bsz, h_kv, rows, c_len)
        m_val = torch.where(m_grp, 0.0, -math.inf) if m_grp.dtype == torch.bool else m_grp.float()
        mask_add = m_val if mask_add is None else (mask_add + m_val)
    elif causal and q_len > 1 and tail_len == 0:
        q_pos = torch.arange(q_len, device=device, dtype=torch.long).unsqueeze(-1) + (seq_len_pre - q_len)
        k_pos = torch.arange(t_start, t_end, device=device, dtype=torch.long).unsqueeze(0)
        ok = (k_pos <= q_pos).view(1, 1, 1, q_len, c_len).expand(bsz, h_kv, n_rep, q_len, c_len)
        m_c = torch.where(ok.reshape(bsz, h_kv, rows, c_len), 0.0, -math.inf)
        mask_add = m_c if mask_add is None else (mask_add + m_c)

    return mask_add


def zero_copy_splitk_packed_attention(
    query: torch.Tensor,
    pkt: ZeroCopyPackedKV,
    *,
    k_tail: Optional[torch.Tensor] = None,
    v_tail: Optional[torch.Tensor] = None,
    scaling: Optional[float] = None,
    attention_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """Zero-copy Split-K online-LSE attention returning ``[B, H_q, Q, D]``.

    1. Rotates ``query`` once via ``hd1_hd2_fast_rotate(query, pkt.k_seeds)``
       (``post_rope_rotation_score_eq``) — never inverse-rotates prefix keys.
    2. Splits the packed prefix across ``C=16``-aligned Split-K chunks, transiently
       register-dequantizing each INT4 chunk without creating a persistent 16-bit
       shadow buffer, and runs Split-K online log-sum-exp FlashDecoding merge in the
       rotated V domain.
    3. Applies inverse ``hd1_hd2_fast_rotate(..., pkt.v_seeds, inverse=True)``
       **once** to the merged rotated-domain prefix output ``[B, H_q, Q, D]``
       (``value_rotation_unfold_eq``).
    """
    if query.ndim != 4:
        raise ValueError(f"query must be 4D [B, H_q, Q, D], got {tuple(query.shape)}")
    bsz, h_q, q_len, d = [int(v) for v in query.shape]
    h_kv = int(pkt.n_kv_heads)
    if bsz != pkt.batch_size or d != int(pkt.config.head_dim) or h_q % h_kv != 0:
        raise ValueError(
            f"query shape {tuple(query.shape)} incompatible with packet B={pkt.batch_size}, H_kv={h_kv}, D={pkt.config.head_dim}"
        )

    tail_len = 0
    if k_tail is not None or v_tail is not None:
        if k_tail is None or v_tail is None:
            raise ValueError("k_tail and v_tail must both be provided or both None")
        if k_tail.ndim != 4 or v_tail.ndim != 4 or k_tail.shape != v_tail.shape:
            raise ValueError("k_tail and v_tail must match as 4D [B, H_kv, S_tail, D]")
        if int(k_tail.shape[0]) != bsz or int(k_tail.shape[1]) != h_kv or int(k_tail.shape[3]) != d:
            raise ValueError("k_tail shape incompatible with query/packet")
        tail_len = int(k_tail.shape[-2])

    if pkt.seq_len == 0 and tail_len == 0:
        raise ValueError("Cannot compute attention over empty prefix and empty tail")

    dev = query.device
    sc = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(d)))
    n_rep = h_q // h_kv
    rows = n_rep * q_len
    c_blk = int(pkt.config.block_size)
    sp_blocks = int(pkt.config.split_k_blocks)

    q_f = query.float()
    q_rot_grp = hd1_hd2_fast_rotate(q_f, pkt.k_seeds, inverse=False).reshape(bsz, h_kv, rows, d)

    m_g = torch.full((bsz, h_kv, rows, 1), -math.inf, dtype=torch.float32, device=dev)
    l_g = torch.zeros((bsz, h_kv, rows, 1), dtype=torch.float32, device=dev)
    acc_g = torch.zeros((bsz, h_kv, rows, d), dtype=torch.float32, device=dev)

    n_split_chunks = 0
    peak_transient_tile_bytes = 0
    for b_start in range(0, pkt.n_blocks, sp_blocks):
        b_end = min(pkt.n_blocks, b_start + sp_blocks)
        n_c = b_end - b_start
        t_start = b_start * c_blk
        t_end = b_end * c_blk
        if t_start >= pkt.seq_len:
            break
        n_split_chunks += 1

        # Transiently register-dequantize K chunk; discarded after chunk scores
        k_chunk = _dequantize_int4_chunk(
            pkt.k_packed[:, :, b_start:b_end],
            pkt.k_scale[:, :, b_start:b_end],
            group_size=pkt.config.group_size,
            out_dtype=torch.float32,
        )
        tile_k_bytes = int(k_chunk.numel() * k_chunk.element_size())
        scores_c = torch.matmul(q_rot_grp, k_chunk.transpose(-1, -2)) * sc
        del k_chunk

        mask_c = _chunk_mask_slice(
            attention_mask,
            bsz=bsz,
            h_q=h_q,
            h_kv=h_kv,
            q_len=q_len,
            t_start=t_start,
            t_end=t_end,
            seq_len_pre=pkt.seq_len,
            tail_len=tail_len,
            causal=causal,
            device=dev,
        )
        if mask_c is not None:
            scores_c = scores_c + mask_c

        m_c = scores_c.max(dim=-1, keepdim=True).values
        valid_c = torch.isfinite(m_c)
        safe_m_c = torch.where(valid_c, m_c, torch.zeros_like(m_c))
        w_c = torch.where(valid_c, torch.exp(scores_c - safe_m_c), torch.zeros_like(scores_c))
        l_c = w_c.sum(dim=-1, keepdim=True)

        # Transiently register-dequantize V chunk in rotated domain; discarded immediately
        v_chunk = _dequantize_int4_chunk(
            pkt.v_packed[:, :, b_start:b_end],
            pkt.v_scale[:, :, b_start:b_end],
            group_size=pkt.config.group_size,
            out_dtype=torch.float32,
        )
        tile_v_bytes = int(v_chunk.numel() * v_chunk.element_size())
        peak_transient_tile_bytes = max(peak_transient_tile_bytes, tile_k_bytes + tile_v_bytes)
        acc_c = torch.matmul(w_c, v_chunk)
        del v_chunk, scores_c, w_c

        # Online FlashDecoding Split-K merge in rotated V domain
        m_new = torch.maximum(m_g, m_c)
        both_invalid = ~torch.isfinite(m_new)
        safe_m_new = torch.where(both_invalid, torch.zeros_like(m_new), m_new)
        scale_g = torch.where(torch.isfinite(m_g), torch.exp(m_g - safe_m_new), torch.zeros_like(m_g))
        scale_c = torch.where(valid_c, torch.exp(m_c - safe_m_new), torch.zeros_like(m_c))

        l_g = scale_g * l_g + scale_c * l_c
        acc_g = scale_g * acc_g + scale_c * acc_c
        m_g = m_new

    if pkt.seq_len > 0:
        has_pre = torch.isfinite(m_g) & (l_g > 0.0)
        out_pre_rot = torch.where(has_pre, acc_g / l_g.clamp_min(1e-30), torch.zeros_like(acc_g))
        # Apply inverse HD_1 HD_2 ONCE on [B, H_q, Q, D]
        out_pre = hd1_hd2_fast_rotate(out_pre_rot.reshape(bsz, h_q, q_len, d), pkt.v_seeds, inverse=True)
    else:
        out_pre = torch.zeros((bsz, h_q, q_len, d), dtype=torch.float32, device=dev)

    if tail_len > 0:
        assert k_tail is not None and v_tail is not None
        q_grp = q_f.reshape(bsz, h_kv, rows, d)
        sc_tail = torch.matmul(q_grp, k_tail.to(device=dev, dtype=torch.float32).transpose(-1, -2)) * sc
        if attention_mask is not None:
            m_tail = _chunk_mask_slice(
                attention_mask,
                bsz=bsz,
                h_q=h_q,
                h_kv=h_kv,
                q_len=q_len,
                t_start=pkt.seq_len,
                t_end=pkt.seq_len + tail_len,
                seq_len_pre=pkt.seq_len,
                tail_len=tail_len,
                causal=causal,
                device=dev,
                is_tail=True,
            )
            if m_tail is not None:
                sc_tail = sc_tail + m_tail
        elif causal and q_len > 1:
            q_pos = torch.arange(q_len, device=dev).unsqueeze(-1) + (tail_len - q_len)
            k_pos = torch.arange(tail_len, device=dev).unsqueeze(0)
            ok = (k_pos <= q_pos).view(1, 1, 1, q_len, tail_len).expand(bsz, h_kv, n_rep, q_len, tail_len)
            sc_tail = sc_tail + torch.where(ok.reshape(bsz, h_kv, rows, tail_len), 0.0, -math.inf)

        m_t = sc_tail.max(dim=-1, keepdim=True).values
        valid_t = torch.isfinite(m_t)
        safe_m_t = torch.where(valid_t, m_t, torch.zeros_like(m_t))
        w_t = torch.where(valid_t, torch.exp(sc_tail - safe_m_t), torch.zeros_like(sc_tail))
        l_t = w_t.sum(dim=-1, keepdim=True)
        out_t_raw = torch.matmul(w_t, v_tail.to(device=dev, dtype=torch.float32))
        has_t = valid_t & (l_t > 0.0)
        out_t = torch.where(has_t, out_t_raw / l_t.clamp_min(1e-30), torch.zeros_like(out_t_raw))

        m_new = torch.maximum(m_g, m_t)
        both_invalid = ~torch.isfinite(m_new)
        safe_m_new = torch.where(both_invalid, torch.zeros_like(m_new), m_new)
        wg = torch.where(torch.isfinite(m_g), torch.exp(m_g - safe_m_new) * l_g, torch.zeros_like(l_g))
        wt = torch.where(valid_t, torch.exp(m_t - safe_m_new) * l_t, torch.zeros_like(l_t))
        denom = (wg + wt).clamp_min(1e-30)
        out = (
            (wg / denom).reshape(bsz, h_q, q_len, 1) * out_pre
            + (wt / denom).reshape(bsz, h_q, q_len, 1) * out_t.reshape(bsz, h_q, q_len, d)
        )
    else:
        out = out_pre

    out_cast = out if out.dtype == query.dtype else out.to(dtype=query.dtype)
    if not return_stats:
        return out_cast

    stats = {
        "n_split_k_chunks": n_split_chunks,
        "chunk_tokens": pkt.config.chunk_tokens,
        "block_size": pkt.config.block_size,
        "persistent_shadow_slab_bytes": pkt.persistent_shadow_slab_bytes,
        "dense_shadow_bytes": pkt.dense_shadow_bytes(16),
        "packed_payload_bytes": pkt.packed_payload_bytes(),
        "seed_bytes": pkt.seed_bytes(),
        "peak_transient_tile_bytes": peak_transient_tile_bytes,
        "compression_ratio_vs_fp16": round(pkt.compression_ratio_vs_fp16(), 4),
    }
    return out_cast, stats


def fp64_full_dequant_oracle_attention(
    query: torch.Tensor,
    pkt: ZeroCopyPackedKV,
    *,
    k_tail: Optional[torch.Tensor] = None,
    v_tail: Optional[torch.Tensor] = None,
    scaling: Optional[float] = None,
    attention_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
) -> torch.Tensor:
    """FP64 oracle: fully dequantize packed KV, un-rotate in FP64, and compute exact attention."""
    d = int(query.shape[-1])
    sc = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(d)))
    k_pre, v_pre = dequantize_zero_copy_kv_fp64(pkt)
    tail_len = int(k_tail.shape[-2]) if k_tail is not None else 0
    if tail_len > 0:
        assert k_tail is not None and v_tail is not None
        k_all = torch.cat((k_pre, k_tail.double()), dim=-2)
        v_all = torch.cat((v_pre, v_tail.double()), dim=-2)
    else:
        k_all = k_pre
        v_all = v_pre

    bsz, h_q, q_len, _ = [int(v) for v in query.shape]
    h_kv = int(k_all.shape[1])
    n_rep = h_q // h_kv
    if n_rep > 1:
        k_all = k_all.repeat_interleave(n_rep, dim=1)
        v_all = v_all.repeat_interleave(n_rep, dim=1)

    q_64 = query.double()
    scores = torch.matmul(q_64, k_all.transpose(-1, -2)) * sc
    tot_len = int(k_all.shape[-2])
    if attention_mask is not None:
        m = attention_mask.to(device=scores.device)
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m, -math.inf)
        else:
            scores = scores + m.double()
    elif causal and q_len > 1:
        n_pre = pkt.seq_len
        if tail_len > 0:
            q_pos = torch.arange(q_len, device=scores.device).unsqueeze(-1) + (tail_len - q_len)
            k_pos = torch.arange(tail_len, device=scores.device).unsqueeze(0)
            ok = torch.ones((q_len, tot_len), dtype=torch.bool, device=scores.device)
            ok[:, n_pre:] = k_pos <= q_pos
        else:
            q_pos = torch.arange(q_len, device=scores.device).unsqueeze(-1) + (n_pre - q_len)
            k_pos = torch.arange(n_pre, device=scores.device).unsqueeze(0)
            ok = k_pos <= q_pos
        scores = scores.masked_fill(~ok.view(1, 1, q_len, tot_len), -math.inf)

    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    return torch.matmul(probs, v_all)


def verify_zero_copy_splitk_equivalence(
    *,
    head_dim: int = 256,
    n_kv_heads: int = 4,
    n_q_heads: int = 16,
    n_layers: int = 8,
    seq_len: int = 512,
    q_len: int = 4,
    batch_size: int = 1,
    split_k_blocks: int = 4,
    group_size: int = 64,
    causal: bool = True,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """Run deterministic equivalence & memory accounting checks for Part A."""
    cfg = ZeroCopySplitKConfig(
        head_dim=head_dim,
        block_size=BLOCK_SIZE_C,
        group_size=group_size,
        split_k_blocks=split_k_blocks,
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q = torch.randn((batch_size, n_q_heads, q_len, head_dim), generator=gen, dtype=torch.float32)
    k = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32)
    v = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32)

    # Inject structured heavy-tailed channel outliers (channel 0 & 7) to test rotation smoothing
    k[..., 0] += 8.0
    v[..., 7] -= 6.5

    layer_seeds = derive_layer_head_seeds(n_layers, n_kv_heads, master_seed=seed)
    k_seeds = layer_seeds[0]
    v_seeds = _derive_v_seeds(k_seeds)

    # 1. Orthogonality roundtrip check (FP32 and FP64)
    k_rot_32 = hd1_hd2_fast_rotate(k, k_seeds, inverse=False)
    k_rec_32 = hd1_hd2_fast_rotate(k_rot_32, k_seeds, inverse=True)
    roundtrip_err_fp32 = float((k - k_rec_32).abs().max().item())

    k_64 = k.double()
    k_rot_64 = hd1_hd2_fast_rotate(k_64, k_seeds, inverse=False)
    k_rec_64 = hd1_hd2_fast_rotate(k_rot_64, k_seeds, inverse=True)
    roundtrip_err_fp64 = float((k_64 - k_rec_64).abs().max().item())

    # 2. post_rope_rotation_score_eq (scaled attention logits `(q @ k^T) / sqrt(D)` + unscaled check)
    attn_scale = 1.0 / math.sqrt(float(head_dim))
    q_rot_32 = hd1_hd2_fast_rotate(q, k_seeds, inverse=False)
    k_rep = k.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    k_rot_rep = k_rot_32.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    dot_orig = torch.matmul(q, k_rep.transpose(-1, -2))
    dot_rot = torch.matmul(q_rot_32, k_rot_rep.transpose(-1, -2))
    sc_orig = dot_orig * attn_scale
    sc_rot = dot_rot * attn_scale
    score_eq_err_unscaled_fp32 = float((dot_orig - dot_rot).abs().max().item())
    score_eq_err_fp32 = float((sc_orig - sc_rot).abs().max().item())

    q_rot_64 = hd1_hd2_fast_rotate(q.double(), k_seeds, inverse=False)
    k_rep_64 = k_64.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    k_rot_rep_64 = k_rot_64.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    score_eq_err_fp64 = float(
        (
            (torch.matmul(q.double(), k_rep_64.transpose(-1, -2))
             - torch.matmul(q_rot_64, k_rot_rep_64.transpose(-1, -2)))
            * attn_scale
        )
        .abs()
        .max()
        .item()
    )

    # 3. value_rotation_unfold_eq
    w_probs = torch.softmax(sc_orig, dim=-1)
    v_rep = v.repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    v_rot_rep = hd1_hd2_fast_rotate(v, v_seeds, inverse=False).repeat_interleave(n_q_heads // n_kv_heads, dim=1)
    out_direct = torch.matmul(w_probs, v_rep)
    out_unfolded = hd1_hd2_fast_rotate(torch.matmul(w_probs, v_rot_rep), v_seeds, inverse=True)
    value_unfold_eq_err_fp32 = float((out_direct - out_unfolded).abs().max().item())

    # 4. Pack & run zero_copy_splitk_packed_attention vs FP64 full-dequant oracle
    pkt = pack_zero_copy_kv(k, v, cfg, k_seeds=k_seeds, v_seeds=v_seeds, master_seed=seed)
    out_splitk, stats = zero_copy_splitk_packed_attention(
        q, pkt, causal=causal, return_stats=True
    )
    out_oracle = fp64_full_dequant_oracle_attention(q, pkt, causal=causal)

    oracle_max_abs_err = float((out_splitk.double() - out_oracle).abs().max().item())
    oracle_cos_sim = float(
        torch.nn.functional.cosine_similarity(out_splitk.double().reshape(-1), out_oracle.reshape(-1), dim=0).item()
    )

    # Secondary check: unquantized FP64 attention vs quantized Split-K output
    sc_unq = torch.matmul(q.double(), k_rep_64.transpose(-1, -2)) * (1.0 / math.sqrt(float(head_dim)))
    if causal and q_len > 1:
        q_pos = torch.arange(q_len).unsqueeze(-1) + (seq_len - q_len)
        k_pos = torch.arange(seq_len).unsqueeze(0)
        sc_unq = sc_unq.masked_fill(~(k_pos <= q_pos).view(1, 1, q_len, seq_len), -math.inf)
    out_unquant = torch.matmul(torch.softmax(sc_unq, dim=-1), v_rep.double())
    quant_vs_unquant_cos_sim = float(
        torch.nn.functional.cosine_similarity(out_splitk.double().reshape(-1), out_unquant.reshape(-1), dim=0).item()
    )

    dense_rot_bytes = cfg.dense_rotation_matrix_bytes(n_layers, n_kv_heads)
    total_seed_bytes = cfg.seed_metadata_bytes(n_layers, n_kv_heads)
    dense_ops = int(head_dim) * int(head_dim)
    fast_rot_ops = 2 * int(head_dim) * int(round(math.log2(head_dim)))

    return {
        "head_dim": head_dim,
        "n_kv_heads": n_kv_heads,
        "n_q_heads": n_q_heads,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "q_len": q_len,
        "block_size": cfg.block_size,
        "split_k_blocks": cfg.split_k_blocks,
        "hd1_hd2_roundtrip_err_fp32": roundtrip_err_fp32,
        "hd1_hd2_roundtrip_err_fp64": roundtrip_err_fp64,
        "post_rope_rotation_score_eq_err_fp32": score_eq_err_fp32,
        "post_rope_rotation_score_eq_unscaled_fp32": score_eq_err_unscaled_fp32,
        "post_rope_rotation_score_eq_err_fp64": score_eq_err_fp64,
        "value_rotation_unfold_eq_err_fp32": value_unfold_eq_err_fp32,
        "oracle_max_abs_err": oracle_max_abs_err,
        "oracle_cos_sim": oracle_cos_sim,
        "quant_vs_unquant_cos_sim": quant_vs_unquant_cos_sim,
        "persistent_shadow_slab_bytes": int(pkt.persistent_shadow_slab_bytes),
        "dense_shadow_bytes": int(pkt.dense_shadow_bytes(16)),
        "packed_payload_bytes": int(pkt.packed_payload_bytes()),
        "seed_bytes_per_layer": int(pkt.seed_bytes()),
        "total_model_seed_bytes": int(total_seed_bytes),
        "dense_rotation_matrix_bytes": int(dense_rot_bytes),
        "seed_storage_compression_ratio": float(dense_rot_bytes) / float(max(1, total_seed_bytes)),
        "rot_op_reduction_ratio": float(dense_ops) / float(max(1, fast_rot_ops)),
        "peak_transient_tile_bytes": int(stats["peak_transient_tile_bytes"]),
        "n_split_k_chunks": int(stats["n_split_k_chunks"]),
    }


# =============================================================================
# Part B — Live Factored GDN StateTier (C=16 Adaptive Re-Truncation + Weyl)
# =============================================================================


def dense_gdn_step(
    state: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    alpha_t: Union[float, torch.Tensor],
    beta_t: Union[float, torch.Tensor],
    q_t: Optional[torch.Tensor] = None,
    *,
    decay_before_read: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact dense FP32 GDN step: ``S_{t+1} = alpha_t S_t + beta_t k_t (v_t - S_t^T k_t)^T`` (or decay-before-read)."""
    validate_live_recurrent_dtype(state.dtype, context="live_step")
    validate_live_recurrent_dtype(k_t.dtype, context="live_step")
    validate_live_recurrent_dtype(v_t.dtype, context="live_step")
    if q_t is not None:
        validate_live_recurrent_dtype(q_t.dtype, context="live_step")

    # Shapes: state [B, H, d_k, d_v], k_t [B, H, d_k], v_t [B, H, d_v]
    a = alpha_t.to(device=state.device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1) if isinstance(alpha_t, torch.Tensor) else float(alpha_t)
    b = beta_t.to(device=state.device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1) if isinstance(beta_t, torch.Tensor) else float(beta_t)
    if decay_before_read:
        state_dec = a * state
        pred = torch.einsum("bhkv,bhk->bhv", state_dec, k_t)
        delta = v_t - pred
        s_next = state_dec + b * torch.einsum("bhk,bhv->bhkv", k_t, delta)
    else:
        pred = torch.einsum("bhkv,bhk->bhv", state, k_t)
        delta = v_t - pred
        s_next = a * state + b * torch.einsum("bhk,bhv->bhkv", k_t, delta)
    o_t = torch.einsum("bhkv,bhk->bhv", s_next, q_t) if q_t is not None else None
    return s_next, o_t


def _coerce_head_scalar(
    val: Union[float, torch.Tensor],
    *,
    batch_size: int,
    n_heads: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float32)
        if t.ndim == 0:
            return t.expand(batch_size, n_heads).clone()
        if t.ndim == 1 and int(t.numel()) == n_heads:
            return t.unsqueeze(0).expand(batch_size, n_heads).clone()
        if t.shape == (batch_size, n_heads):
            return t
        if t.shape == (batch_size, n_heads, 1) or t.shape == (batch_size, n_heads, 1, 1):
            return t.reshape(batch_size, n_heads)
        raise ValueError(f"Scalar gate tensor shape {tuple(t.shape)} incompatible with ({batch_size}, {n_heads})")
    return torch.full((batch_size, n_heads), float(val), dtype=torch.float32, device=device)


def _normalize_vec_bh(
    x: torch.Tensor,
    *,
    batch_size: int,
    n_heads: int,
    dim: int,
    name: str,
) -> torch.Tensor:
    if x.ndim == 1 and batch_size == 1 and n_heads == 1 and int(x.shape[0]) == dim:
        return x.reshape(1, 1, dim)
    if x.ndim == 2 and batch_size == 1 and tuple(int(v) for v in x.shape) == (n_heads, dim):
        return x.unsqueeze(0)
    if x.ndim == 3 and tuple(int(v) for v in x.shape) == (batch_size, n_heads, dim):
        return x
    raise ValueError(f"{name} shape {tuple(int(v) for v in x.shape)} incompatible with ({batch_size}, {n_heads}, {dim})")


def _quantize_residual_svd_modes(
    u_res: torch.Tensor,
    v_res: torch.Tensor,
    s_res: torch.Tensor,
    *,
    residual_comp_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ZenMargin dual-limb INT8 quantization for ``r_c`` residual SVD modes.

    Separates singular magnitudes ``sigma_res [N, r_c]`` (FP32) from unit-norm
    directional limbs ``U_res [N, d_k, r_c]`` and ``V_res [N, d_v, r_c]``, each
    quantized per-(head, mode) to signed INT8 ``[-127, +127]`` with FP16 scales.
    """
    n_batch, dk, r_avail = [int(x) for x in u_res.shape]
    dv = int(v_res.shape[1])
    rc = int(residual_comp_rank)
    dev = u_res.device

    u_q_out = torch.zeros((n_batch, dk, rc), dtype=torch.int8, device=dev)
    v_q_out = torch.zeros((n_batch, dv, rc), dtype=torch.int8, device=dev)
    u_sc_out = torch.zeros((n_batch, rc), dtype=torch.float16, device=dev)
    v_sc_out = torch.zeros((n_batch, rc), dtype=torch.float16, device=dev)
    s_out = torch.zeros((n_batch, rc), dtype=torch.float32, device=dev)

    r_use = min(rc, r_avail)
    if n_batch <= 0 or r_use <= 0:
        return u_q_out, v_q_out, u_sc_out, v_sc_out, s_out

    u_sl = u_res[:, :, :r_use].float()
    v_sl = v_res[:, :, :r_use].float()
    s_sl = s_res[:, :r_use].float()
    valid = s_sl > 1e-24

    u_amax = u_sl.abs().amax(dim=-2).clamp_min(1e-8)
    u_sc = torch.where(valid, u_amax / 127.0, torch.zeros_like(u_amax)).to(torch.float16)
    u_sc_f = u_sc.float().clamp_min(1e-12).unsqueeze(-2)
    u_q = torch.where(
        valid.unsqueeze(-2),
        torch.round(u_sl / u_sc_f).clamp(-127.0, 127.0),
        torch.zeros_like(u_sl),
    ).to(torch.int8)

    v_amax = v_sl.abs().amax(dim=-2).clamp_min(1e-8)
    v_sc = torch.where(valid, v_amax / 127.0, torch.zeros_like(v_amax)).to(torch.float16)
    v_sc_f = v_sc.float().clamp_min(1e-12).unsqueeze(-2)
    v_q = torch.where(
        valid.unsqueeze(-2),
        torch.round(v_sl / v_sc_f).clamp(-127.0, 127.0),
        torch.zeros_like(v_sl),
    ).to(torch.int8)

    u_q_out[:, :, :r_use] = u_q
    v_q_out[:, :, :r_use] = v_q
    u_sc_out[:, :r_use] = u_sc
    v_sc_out[:, :r_use] = v_sc
    s_out[:, :r_use] = torch.where(valid, s_sl, torch.zeros_like(s_sl))
    return u_q_out, v_q_out, u_sc_out, v_sc_out, s_out


class LiveFactoredStateTier:
    """Live low-rank factored GDN StateTier with C=16 QR+SVD re-truncation and Weyl tail guard."""

    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        *,
        r_base: int = 8,
        r_boost: int = 16,
        block_size: int = BLOCK_SIZE_C,
        tau_boost_threshold: float = 0.05,
        tau_decay_threshold: float = 0.01,
        hysteresis_blocks: int = 3,
        adaptive: bool = True,
        residual_comp_rank: int = 0,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        validate_live_recurrent_dtype(dtype, context="live_step")
        if int(batch_size) < 1 or int(n_heads) < 1 or int(d_k) < 1 or int(d_v) < 1:
            raise ValueError("Dimensions batch_size, n_heads, d_k, d_v must be >= 1")
        if int(block_size) != BLOCK_SIZE_C:
            raise ValueError(f"LiveFactoredStateTier requires C={BLOCK_SIZE_C} block alignment, got {block_size}")
        rb = int(r_base)
        rbo = int(r_boost)
        rc = int(residual_comp_rank)
        min_dim = min(int(d_k), int(d_v))
        if rb < 1 or rb > min_dim:
            raise ValueError(f"r_base={rb} must lie in [1, {min_dim}]")
        if rbo < rb or rbo > min_dim:
            raise ValueError(f"r_boost={rbo} must lie in [{rb}, {min_dim}]")
        if rc < 0:
            raise ValueError(f"residual_comp_rank must be >= 0, got {residual_comp_rank}")
        if not (0.0 <= float(tau_decay_threshold) <= float(tau_boost_threshold) < 1.0):
            raise ValueError("Require 0 <= tau_decay_threshold <= tau_boost_threshold < 1")
        if int(hysteresis_blocks) < 1:
            raise ValueError(f"hysteresis_blocks must be >= 1, got {hysteresis_blocks}")

        self.batch_size = int(batch_size)
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.r_base = rb
        self.r_boost = rbo if adaptive else rb
        self.r_max = self.r_boost
        self.block_size = int(block_size)
        self.tau_boost_threshold = float(tau_boost_threshold)
        self.tau_decay_threshold = float(tau_decay_threshold)
        self.hysteresis_blocks = int(hysteresis_blocks)
        self.adaptive = bool(adaptive)
        self.residual_comp_rank = rc
        self.dtype = dtype
        self.device = device if device is not None else torch.device("cpu")

        self.reset()

    def reset(self) -> None:
        b, h, dk, dv, rm = self.batch_size, self.n_heads, self.d_k, self.d_v, self.r_max
        dev = self.device
        # Initialize orthonormal base factors with zero singular values (S_0 = 0)
        self.u_base = torch.zeros((b, h, dk, rm), dtype=torch.float32, device=dev)
        self.v_base = torch.zeros((b, h, dv, rm), dtype=torch.float32, device=dev)
        eye_k = torch.eye(dk, rm, dtype=torch.float32, device=dev)
        eye_v = torch.eye(dv, rm, dtype=torch.float32, device=dev)
        self.u_base[:, :] = eye_k
        self.v_base[:, :] = eye_v
        self.sigma_base = torch.zeros((b, h, rm), dtype=torch.float32, device=dev)

        self.active_rank = torch.full((b, h), self.r_base, dtype=torch.int64, device=dev)
        self._cached_active_rank_sum: int = int(b * h * self.r_base)
        self.base_decay = torch.ones((b, h), dtype=torch.float32, device=dev)

        self.buf_k = torch.zeros((b, h, self.block_size, dk), dtype=torch.float32, device=dev)
        self.buf_v = torch.zeros((b, h, self.block_size, dv), dtype=torch.float32, device=dev)
        self.buf_scale = torch.zeros((b, h, self.block_size), dtype=torch.float32, device=dev)
        self.buf_len = 0

        if self.residual_comp_rank > 0:
            rc = self.residual_comp_rank
            self.u_res_q: Optional[torch.Tensor] = torch.zeros((b, h, dk, rc), dtype=torch.int8, device=dev)
            self.v_res_q: Optional[torch.Tensor] = torch.zeros((b, h, dv, rc), dtype=torch.int8, device=dev)
            self.u_res_scale: Optional[torch.Tensor] = torch.zeros((b, h, rc), dtype=torch.float16, device=dev)
            self.v_res_scale: Optional[torch.Tensor] = torch.zeros((b, h, rc), dtype=torch.float16, device=dev)
            self.sigma_res: Optional[torch.Tensor] = torch.zeros((b, h, rc), dtype=torch.float32, device=dev)
        else:
            self.u_res_q = None
            self.v_res_q = None
            self.u_res_scale = None
            self.v_res_scale = None
            self.sigma_res = None

        self.total_steps = 0
        self.total_readouts = 0
        self.boundary_count = 0
        self.boost_events = 0
        self.decay_events = 0
        self.low_tau_streak = torch.zeros((b, h), dtype=torch.int64, device=dev)
        self.tau_history: List[float] = []
        self.max_tau_observed = 0.0
        self.peak_active_rank = self.r_base
        self.blocks_at_r_base = 0
        self.blocks_at_r_boost = 0

        # Exact MAC counters
        self.factored_step_macs = 0
        self.factored_readout_macs = 0
        self.factored_boundary_macs = 0
        self.dense_step_macs = 0
        self.dense_readout_macs = 0

    def _set_residual_from_svd(
        self,
        idx_mask_or_none: Optional[torch.Tensor],
        u_res: torch.Tensor,
        v_res: torch.Tensor,
        s_res: torch.Tensor,
    ) -> None:
        """Quantize and write residual SVD modes in-place into preallocated buffers."""
        if self.residual_comp_rank <= 0:
            return
        assert self.u_res_q is not None
        assert self.v_res_q is not None
        assert self.u_res_scale is not None
        assert self.v_res_scale is not None
        assert self.sigma_res is not None
        b, h, dk, dv, rc = self.batch_size, self.n_heads, self.d_k, self.d_v, self.residual_comp_rank
        bh = b * h
        uq, vq, us, vs, sr = _quantize_residual_svd_modes(
            u_res, v_res, s_res, residual_comp_rank=rc
        )
        if idx_mask_or_none is None:
            self.u_res_q.copy_(uq.reshape(b, h, dk, rc))
            self.v_res_q.copy_(vq.reshape(b, h, dv, rc))
            self.u_res_scale.copy_(us.reshape(b, h, rc))
            self.v_res_scale.copy_(vs.reshape(b, h, rc))
            self.sigma_res.copy_(sr.reshape(b, h, rc))
        else:
            self.u_res_q.reshape(bh, dk, rc)[idx_mask_or_none] = uq
            self.v_res_q.reshape(bh, dv, rc)[idx_mask_or_none] = vq
            self.u_res_scale.reshape(bh, rc)[idx_mask_or_none] = us
            self.v_res_scale.reshape(bh, rc)[idx_mask_or_none] = vs
            self.sigma_res.reshape(bh, rc)[idx_mask_or_none] = sr

    @classmethod
    def from_dense(
        cls,
        state: torch.Tensor,
        *,
        r_base: int = 8,
        r_boost: int = 16,
        block_size: int = BLOCK_SIZE_C,
        tau_boost_threshold: float = 0.05,
        tau_decay_threshold: float = 0.01,
        hysteresis_blocks: int = 3,
        adaptive: bool = True,
        residual_comp_rank: int = 0,
    ) -> "LiveFactoredStateTier":
        """Construct an isolated ``LiveFactoredStateTier`` from a dense FP32 `[B, H, d_k, d_v]` state."""
        validate_live_recurrent_dtype(state.dtype, context="live_step")
        if state.ndim == 2:
            st = state.unsqueeze(0).unsqueeze(0)
        elif state.ndim == 3:
            st = state.unsqueeze(0)
        elif state.ndim == 4:
            st = state
        else:
            raise ValueError(f"Expected 2D/3D/4D state tensor, got {tuple(state.shape)}")

        b, h, dk, dv = [int(v) for v in st.shape]
        tier = cls(
            b,
            h,
            dk,
            dv,
            r_base=r_base,
            r_boost=r_boost,
            block_size=block_size,
            tau_boost_threshold=tau_boost_threshold,
            tau_decay_threshold=tau_decay_threshold,
            hysteresis_blocks=hysteresis_blocks,
            adaptive=adaptive,
            residual_comp_rank=residual_comp_rank,
            dtype=state.dtype,
            device=state.device,
        )
        bh = b * h
        flat = st.detach().clone().float().reshape(bh, dk, dv)
        u_m, s_v, vh_m = torch.linalg.svd(flat, full_matrices=False)
        s_len = int(s_v.shape[-1])
        rb = tier.r_base
        rbo = tier.r_boost
        rb_eff = min(rb, s_len)
        rbo_eff = min(rbo, s_len)

        u_init = torch.zeros((bh, dk, tier.r_max), dtype=torch.float32, device=st.device)
        v_init = torch.zeros((bh, dv, tier.r_max), dtype=torch.float32, device=st.device)
        sig_init = torch.zeros((bh, tier.r_max), dtype=torch.float32, device=st.device)
        ranks = torch.full((bh,), rb_eff, dtype=torch.int64, device=st.device)

        if not tier.adaptive:
            r_keep = rb_eff
            u_init[:, :, :r_keep] = u_m[:, :, :r_keep]
            v_init[:, :, :r_keep] = vh_m[:, :r_keep, :].transpose(-1, -2)
            sig_init[:, :r_keep] = s_v[:, :r_keep]
            tier.peak_active_rank = max(tier.peak_active_rank, r_keep)
            if tier.residual_comp_rank > 0:
                rc_end = min(s_len, r_keep + tier.residual_comp_rank)
                tier._set_residual_from_svd(
                    None,
                    u_m[:, :, r_keep:rc_end],
                    vh_m[:, r_keep:rc_end, :].transpose(-1, -2),
                    s_v[:, r_keep:rc_end],
                )
        else:
            e_all = s_v.pow(2)
            tot_e = e_all.sum(dim=-1)
            if rb_eff < s_len:
                tail_e = e_all[:, rb_eff:].sum(dim=-1)
                tau_vec = torch.where(tot_e > 1e-24, tail_e / tot_e.clamp_min(1e-24), torch.zeros_like(tot_e))
            else:
                tau_vec = torch.zeros_like(tot_e)
            boost_mask = (tau_vec > tier.tau_boost_threshold) & (rbo_eff > rb_eff)
            ranks = torch.where(boost_mask, torch.full_like(ranks, rbo_eff), torch.full_like(ranks, rb_eff))
            n_boost = int(boost_mask.sum().item())
            tier.boost_events += n_boost
            if bh > 0:
                tier.peak_active_rank = max(tier.peak_active_rank, int(ranks.max().item()))

            r_max_keep = rbo_eff if n_boost > 0 else rb_eff
            keep_col = torch.arange(r_max_keep, device=st.device, dtype=torch.int64).unsqueeze(0) < ranks.unsqueeze(1)
            u_init[:, :, :r_max_keep] = u_m[:, :, :r_max_keep] * keep_col.unsqueeze(1).to(dtype=torch.float32)
            v_init[:, :, :r_max_keep] = (
                vh_m[:, :r_max_keep, :].transpose(-1, -2) * keep_col.unsqueeze(1).to(dtype=torch.float32)
            )
            sig_init[:, :r_max_keep] = s_v[:, :r_max_keep] * keep_col.to(dtype=torch.float32)

            if tier.residual_comp_rank > 0:
                for r_val_t in torch.unique(ranks):
                    r_val = int(r_val_t.item())
                    idx_g = torch.nonzero(ranks == r_val, as_tuple=False).squeeze(-1)
                    rc_end = min(s_len, r_val + tier.residual_comp_rank)
                    tier._set_residual_from_svd(
                        idx_g,
                        u_m[idx_g, :, r_val:rc_end],
                        vh_m[idx_g, r_val:rc_end, :].transpose(-1, -2),
                        s_v[idx_g, r_val:rc_end],
                    )

        tier.u_base.copy_(u_init.reshape(b, h, dk, tier.r_max))
        tier.v_base.copy_(v_init.reshape(b, h, dv, tier.r_max))
        tier.sigma_base.copy_(sig_init.reshape(b, h, tier.r_max))
        tier.active_rank.copy_(ranks.reshape(b, h))
        tier._cached_active_rank_sum = int(ranks.sum().item())
        return tier

    def _matvec_transpose(self, vec_k: torch.Tensor) -> torch.Tensor:
        """Compute ``S_t^T @ vec_k`` in ``O((r + r_c + m)(d_k + d_v))`` MACs without forming ``d_k x d_v``."""
        u_proj = torch.einsum("bhkr,bhk->bhr", self.u_base, vec_k)
        scaled_u = self.sigma_base * u_proj
        y_base = self.base_decay.unsqueeze(-1) * torch.einsum("bhvr,bhr->bhv", self.v_base, scaled_u)
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            u_res_proj = torch.einsum("bhkr,bhk->bhr", self.u_res_q.float(), vec_k)
            eff_res_scale = (
                self.base_decay.unsqueeze(-1)
                * self.sigma_res
                * self.u_res_scale.float()
                * self.v_res_scale.float()
            )
            y_res = torch.einsum("bhvr,bhr->bhv", self.v_res_q.float(), u_res_proj * eff_res_scale)
            y_base = y_base + y_res
        if self.buf_len == 0:
            return y_base
        m = self.buf_len
        k_dots = torch.einsum("bhmk,bhk->bhm", self.buf_k[:, :, :m, :], vec_k)
        weights = self.buf_scale[:, :, :m] * k_dots
        y_buf = torch.einsum("bhmv,bhm->bhv", self.buf_v[:, :, :m, :], weights)
        return y_base + y_buf

    def readout(self, q_t: torch.Tensor) -> torch.Tensor:
        """Read out ``o_t = S_t^T q_t`` directly from the factored + buffered state."""
        validate_live_recurrent_dtype(q_t.dtype, context="live_step")
        q_bh = _normalize_vec_bh(q_t, batch_size=self.batch_size, n_heads=self.n_heads, dim=self.d_k, name="q_t")
        out = self._matvec_transpose(q_bh)

        m = self.buf_len
        bh = self.batch_size * self.n_heads
        r_sum = ((bh * self.r_base) if (not self.adaptive) else int(self._cached_active_rank_sum)) + (
            bh * self.residual_comp_rank
        )
        # MACs: (r_bh + m)*(d_k + d_v) + r_bh + m + d_v per head
        self.factored_readout_macs += (r_sum + bh * m) * (self.d_k + self.d_v) + r_sum + bh * (m + self.d_v)
        self.dense_readout_macs += bh * self.d_k * self.d_v
        self.total_readouts += 1
        return out

    def commit_boundary(self) -> None:
        """Commit buffered ``C=16`` updates via QR+SVD re-truncation (strictly separated from hot ``step``)."""
        if self.buf_len <= 0:
            return
        if not self.adaptive:
            self._retruncate_boundary_batched()
        else:
            self._retruncate_boundary_adaptive_batched()

    def step(
        self,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        alpha_t: Union[float, torch.Tensor],
        beta_t: Union[float, torch.Tensor],
        *,
        q_t: Optional[torch.Tensor] = None,
        decay_before_read: bool = False,
        auto_commit: bool = True,
    ) -> Optional[torch.Tensor]:
        """Buffer one rank-1 Gated DeltaNet update; re-truncate ONLY at ``C=16`` boundaries."""
        validate_live_recurrent_dtype(k_t.dtype, context="live_step")
        validate_live_recurrent_dtype(v_t.dtype, context="live_step")
        if q_t is not None:
            validate_live_recurrent_dtype(q_t.dtype, context="live_step")

        k_bh = _normalize_vec_bh(k_t, batch_size=self.batch_size, n_heads=self.n_heads, dim=self.d_k, name="k_t")
        v_bh = _normalize_vec_bh(v_t, batch_size=self.batch_size, n_heads=self.n_heads, dim=self.d_v, name="v_t")
        a_bh = _coerce_head_scalar(alpha_t, batch_size=self.batch_size, n_heads=self.n_heads, device=self.device)
        b_bh = _coerce_head_scalar(beta_t, batch_size=self.batch_size, n_heads=self.n_heads, device=self.device)

        m_before = self.buf_len
        if decay_before_read:
            # Qwen3.5 GDN order: decay S first, then read kv_mem = (alpha_t * S)^T k_t
            self.base_decay.mul_(a_bh)
            if m_before > 0:
                self.buf_scale[:, :, :m_before].mul_(a_bh.unsqueeze(-1))
            pred = self._matvec_transpose(k_bh)
            delta = v_bh - pred
        else:
            pred = self._matvec_transpose(k_bh)
            delta = v_bh - pred
            # Exact buffered decay update using scalars only (zero vector scaling & zero division by A_m)
            self.base_decay.mul_(a_bh)
            if m_before > 0:
                self.buf_scale[:, :, :m_before].mul_(a_bh.unsqueeze(-1))

        self.buf_k[:, :, m_before, :].copy_(k_bh)
        self.buf_v[:, :, m_before, :].copy_(delta)
        self.buf_scale[:, :, m_before].copy_(b_bh)
        self.buf_len = m_before + 1

        # MAC accounting for key prediction + scalar decay update (no GPU->CPU sync)
        bh = self.batch_size * self.n_heads
        r_sum = ((bh * self.r_base) if (not self.adaptive) else int(self._cached_active_rank_sum)) + (
            bh * self.residual_comp_rank
        )
        self.factored_step_macs += (r_sum + bh * m_before) * (self.d_k + self.d_v) + r_sum + bh * (2 * m_before + self.d_v + 1)
        # Dense equivalent: S^T k (d_k*d_v) + alpha*S (d_k*d_v) + outer k*delta^T (d_k*d_v)
        self.dense_step_macs += bh * 3 * self.d_k * self.d_v
        self.total_steps += 1

        out: Optional[torch.Tensor] = None
        if q_t is not None:
            out = self.readout(q_t)

        if auto_commit and self.buf_len == self.block_size:
            self.commit_boundary()

        return out

    def _retruncate_boundary(self) -> None:
        """Re-truncate buffered C=16 updates via thin QR + small `(r+C) x (r+C)` SVD + Weyl guard."""
        c = self.buf_len if self.buf_len > 0 else self.block_size
        b, h, dk, dv = self.batch_size, self.n_heads, self.d_k, self.d_v
        rc = self.residual_comp_rank
        self.boundary_count += 1

        max_tau_step = 0.0
        for bi in range(b):
            for hi in range(h):
                r_cur = int(self.active_rank[bi, hi].item())
                if r_cur <= self.r_base:
                    self.blocks_at_r_base += 1
                else:
                    self.blocks_at_r_boost += 1

                if rc > 0:
                    assert self.u_res_q is not None and self.v_res_q is not None
                    assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
                    u_rf = self.u_res_q[bi, hi].float() * self.u_res_scale[bi, hi].float().unsqueeze(0)
                    v_rf = self.v_res_q[bi, hi].float() * self.v_res_scale[bi, hi].float().unsqueeze(0)
                    w_rf = self.base_decay[bi, hi] * self.sigma_res[bi, hi]
                    x_k = torch.cat(
                        (self.u_base[bi, hi, :, :r_cur], u_rf, self.buf_k[bi, hi, :c, :].transpose(0, 1)),
                        dim=1,
                    )
                    x_v = torch.cat(
                        (self.v_base[bi, hi, :, :r_cur], v_rf, self.buf_v[bi, hi, :c, :].transpose(0, 1)),
                        dim=1,
                    )
                    w_diag = torch.cat(
                        (self.base_decay[bi, hi] * self.sigma_base[bi, hi, :r_cur], w_rf, self.buf_scale[bi, hi, :c]),
                        dim=0,
                    )
                    p_dim = r_cur + rc + c
                else:
                    x_k = torch.cat(
                        (self.u_base[bi, hi, :, :r_cur], self.buf_k[bi, hi, :c, :].transpose(0, 1)),
                        dim=1,
                    )  # [d_k, r_cur + C]
                    x_v = torch.cat(
                        (self.v_base[bi, hi, :, :r_cur], self.buf_v[bi, hi, :c, :].transpose(0, 1)),
                        dim=1,
                    )  # [d_v, r_cur + C]
                    w_diag = torch.cat(
                        (self.base_decay[bi, hi] * self.sigma_base[bi, hi, :r_cur], self.buf_scale[bi, hi, :c]),
                        dim=0,
                    )  # [r_cur + C]
                    p_dim = r_cur + c

                q_k, r_k = torch.linalg.qr(x_k, mode="reduced")
                q_v, r_v = torch.linalg.qr(x_v, mode="reduced")
                m_core = torch.matmul(r_k * w_diag.unsqueeze(0), r_v.transpose(0, 1))

                u_c, s_all, vh_c = torch.linalg.svd(m_core, full_matrices=False)
                e_all = s_all.pow(2)
                tot_e = float(e_all.sum().item())
                s_len = int(s_all.numel())
                rb_eff = min(self.r_base, s_len)
                rbo_eff = min(self.r_boost, s_len)

                tau_base = 0.0 if tot_e <= 1e-24 else float(e_all[rb_eff:].sum().item()) / tot_e
                tau_active = 0.0 if tot_e <= 1e-24 else float(e_all[min(r_cur, s_len):].sum().item()) / tot_e
                max_tau_step = max(max_tau_step, tau_active)

                r_next = r_cur
                if self.adaptive:
                    if r_cur == self.r_base:
                        if tau_base > self.tau_boost_threshold and rbo_eff > self.r_base:
                            r_next = rbo_eff
                            self.boost_events += 1
                            self.low_tau_streak[bi, hi] = 0
                    else:
                        if tau_base > self.tau_boost_threshold:
                            self.low_tau_streak[bi, hi] = 0
                        elif tau_base < self.tau_decay_threshold:
                            streak = int(self.low_tau_streak[bi, hi].item()) + 1
                            self.low_tau_streak[bi, hi] = streak
                            if streak >= self.hysteresis_blocks:
                                r_next = rb_eff
                                self.decay_events += 1
                                self.low_tau_streak[bi, hi] = 0
                        else:
                            self.low_tau_streak[bi, hi] = 0

                r_keep = min(r_next, s_len)
                self.active_rank[bi, hi] = r_keep
                self.peak_active_rank = max(self.peak_active_rank, r_keep)

                u_new = torch.matmul(q_k, u_c[:, :r_keep])
                v_new = torch.matmul(q_v, vh_c[:r_keep, :].transpose(0, 1))
                self.u_base[bi, hi].zero_()
                self.v_base[bi, hi].zero_()
                self.sigma_base[bi, hi].zero_()
                self.u_base[bi, hi, :, :r_keep] = u_new
                self.v_base[bi, hi, :, :r_keep] = v_new
                self.sigma_base[bi, hi, :r_keep] = s_all[:r_keep]

                if rc > 0:
                    rc_end = min(s_len, r_keep + rc)
                    u_r = torch.matmul(q_k, u_c[:, r_keep:rc_end]).unsqueeze(0)
                    v_r = torch.matmul(q_v, vh_c[r_keep:rc_end, :].transpose(0, 1)).unsqueeze(0)
                    s_r = s_all[r_keep:rc_end].unsqueeze(0)
                    flat_idx = torch.tensor([bi * h + hi], dtype=torch.int64, device=self.device)
                    self._set_residual_from_svd(flat_idx, u_r, v_r, s_r)

                qr_macs = (2 * (r_cur + rc) * c * dk + dk * c * c) + (2 * (r_cur + rc) * c * dv + dv * c * c)
                core_macs = p_dim * p_dim * p_dim
                svd_macs = 2 * p_dim * p_dim * p_dim
                back_macs = (dk + dv) * p_dim * (r_keep + rc)
                self.factored_boundary_macs += qr_macs + core_macs + svd_macs + back_macs

        self._cached_active_rank_sum = int(self.active_rank.sum().item())
        self.tau_history.append(round(max_tau_step, 8))
        self.max_tau_observed = max(self.max_tau_observed, max_tau_step)
        self.base_decay.fill_(1.0)
        self.buf_k.zero_()
        self.buf_v.zero_()
        self.buf_scale.zero_()
        self.buf_len = 0

    def _retruncate_boundary_batched(self) -> None:
        """Batched GPU-friendly re-truncation when all heads share uniform ``r_base`` (``not self.adaptive``)."""
        m_buf = int(self.buf_len)
        if m_buf <= 0:
            return
        if self.adaptive:
            self._retruncate_boundary_adaptive_batched()
            return

        c = m_buf
        b, h, dk, dv = self.batch_size, self.n_heads, self.d_k, self.d_v
        bh = b * h
        r_cur = self.r_base
        rc = self.residual_comp_rank
        p_dim = r_cur + rc + c
        self.boundary_count += 1
        self.blocks_at_r_base += bh

        u_flat = self.u_base[:, :, :, :r_cur].reshape(bh, dk, r_cur)
        v_flat = self.v_base[:, :, :, :r_cur].reshape(bh, dv, r_cur)
        bk_flat = self.buf_k[:, :, :c, :].reshape(bh, c, dk).transpose(-1, -2)
        bv_flat = self.buf_v[:, :, :c, :].reshape(bh, c, dv).transpose(-1, -2)
        sig_scaled = (self.base_decay.unsqueeze(-1) * self.sigma_base[:, :, :r_cur]).reshape(bh, r_cur)
        bscale = self.buf_scale[:, :, :c].reshape(bh, c)

        if rc > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            u_rf = (self.u_res_q.float() * self.u_res_scale.float().unsqueeze(-2)).reshape(bh, dk, rc)
            v_rf = (self.v_res_q.float() * self.v_res_scale.float().unsqueeze(-2)).reshape(bh, dv, rc)
            w_rf = (self.base_decay.unsqueeze(-1) * self.sigma_res).reshape(bh, rc)
            x_k = torch.cat((u_flat, u_rf, bk_flat), dim=-1)
            x_v = torch.cat((v_flat, v_rf, bv_flat), dim=-1)
            w_diag = torch.cat((sig_scaled, w_rf, bscale), dim=-1)
        else:
            x_k = torch.cat((u_flat, bk_flat), dim=-1)  # [B*H, d_k, r_cur + c]
            x_v = torch.cat((v_flat, bv_flat), dim=-1)  # [B*H, d_v, r_cur + c]
            w_diag = torch.cat((sig_scaled, bscale), dim=-1)  # [B*H, r_cur + c]

        q_k, r_k = torch.linalg.qr(x_k, mode="reduced")
        q_v, r_v = torch.linalg.qr(x_v, mode="reduced")
        m_core = torch.bmm(r_k * w_diag.unsqueeze(1), r_v.transpose(-1, -2))

        u_c, s_all, vh_c = torch.linalg.svd(m_core, full_matrices=False)
        s_len = int(s_all.shape[-1])
        r_keep = min(r_cur, s_len)

        if r_keep < s_len:
            e_all = s_all.pow(2)
            tot_e = e_all.sum(dim=-1)
            tail_e = e_all[:, r_keep:].sum(dim=-1)
            tau_vec = torch.where(tot_e > 1e-24, tail_e / tot_e.clamp_min(1e-24), torch.zeros_like(tot_e))
            max_tau_step = float(tau_vec.max().item()) if bh > 0 else 0.0
        else:
            max_tau_step = 0.0

        u_new = torch.bmm(q_k, u_c[:, :, :r_keep])
        v_new = torch.bmm(q_v, vh_c[:, :r_keep, :].transpose(-1, -2))

        if r_keep == self.r_max:
            self.u_base.copy_(u_new.reshape(b, h, dk, r_keep))
            self.v_base.copy_(v_new.reshape(b, h, dv, r_keep))
            self.sigma_base.copy_(s_all[:, :r_keep].reshape(b, h, r_keep))
        else:
            self.u_base.zero_()
            self.v_base.zero_()
            self.sigma_base.zero_()
            self.u_base[:, :, :, :r_keep].copy_(u_new.reshape(b, h, dk, r_keep))
            self.v_base[:, :, :, :r_keep].copy_(v_new.reshape(b, h, dv, r_keep))
            self.sigma_base[:, :, :r_keep].copy_(s_all[:, :r_keep].reshape(b, h, r_keep))

        if rc > 0:
            rc_end = min(s_len, r_keep + rc)
            u_r = torch.bmm(q_k, u_c[:, :, r_keep:rc_end])
            v_r = torch.bmm(q_v, vh_c[:, r_keep:rc_end, :].transpose(-1, -2))
            self._set_residual_from_svd(None, u_r, v_r, s_all[:, r_keep:rc_end])

        self.active_rank.fill_(r_keep)
        self._cached_active_rank_sum = int(bh * r_keep)
        self.peak_active_rank = max(self.peak_active_rank, r_keep)

        qr_macs = (2 * (r_cur + rc) * c * dk + dk * c * c) + (2 * (r_cur + rc) * c * dv + dv * c * c)
        core_macs = p_dim * p_dim * p_dim
        svd_macs = 2 * p_dim * p_dim * p_dim
        back_macs = (dk + dv) * p_dim * (r_keep + rc)
        self.factored_boundary_macs += bh * (qr_macs + core_macs + svd_macs + back_macs)

        self.tau_history.append(round(max_tau_step, 8))
        self.max_tau_observed = max(self.max_tau_observed, max_tau_step)
        self.base_decay.fill_(1.0)
        self.buf_k.zero_()
        self.buf_v.zero_()
        self.buf_scale.zero_()
        self.buf_len = 0

    def _retruncate_boundary_adaptive_batched(self) -> None:
        """Vectorized batched Weyl adaptive re-truncation with hysteresis rank decay (zero (b, h) Python loop)."""
        m_buf = int(self.buf_len)
        if m_buf <= 0:
            return
        if not self.adaptive:
            self._retruncate_boundary_batched()
            return

        c = m_buf
        b, h, dk, dv, rm = self.batch_size, self.n_heads, self.d_k, self.d_v, self.r_max
        bh = b * h
        rc = self.residual_comp_rank
        dev = self.device
        self.boundary_count += 1

        r_cur_flat = self.active_rank.reshape(bh)
        is_base_cur = r_cur_flat <= self.r_base
        n_base_cur = int(is_base_cur.sum().item())
        self.blocks_at_r_base += n_base_cur
        self.blocks_at_r_boost += bh - n_base_cur

        u_flat = self.u_base.reshape(bh, dk, rm)
        v_flat = self.v_base.reshape(bh, dv, rm)
        sig_flat = (self.base_decay.unsqueeze(-1) * self.sigma_base).reshape(bh, rm)
        bk_flat = self.buf_k[:, :, :c, :].reshape(bh, c, dk).transpose(-1, -2)
        bv_flat = self.buf_v[:, :, :c, :].reshape(bh, c, dv).transpose(-1, -2)
        bscale_flat = self.buf_scale[:, :, :c].reshape(bh, c)
        streak_flat = self.low_tau_streak.reshape(bh)

        if rc > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            u_rf_all = (self.u_res_q.float() * self.u_res_scale.float().unsqueeze(-2)).reshape(bh, dk, rc)
            v_rf_all = (self.v_res_q.float() * self.v_res_scale.float().unsqueeze(-2)).reshape(bh, dv, rc)
            w_rf_all = (self.base_decay.unsqueeze(-1) * self.sigma_res).reshape(bh, rc)
        else:
            u_rf_all = v_rf_all = w_rf_all = None

        u_next_flat = torch.zeros((bh, dk, rm), dtype=torch.float32, device=dev)
        v_next_flat = torch.zeros((bh, dv, rm), dtype=torch.float32, device=dev)
        sig_next_flat = torch.zeros((bh, rm), dtype=torch.float32, device=dev)
        r_next_flat = r_cur_flat.clone()
        streak_next_flat = streak_flat.clone()
        max_tau_step = 0.0

        unique_ranks = torch.unique(r_cur_flat)
        for r_val_t in unique_ranks:
            r_val = int(r_val_t.item())
            if int(unique_ranks.numel()) == 1:
                idx_g = None
                ng = bh
                u_g = u_flat[:, :, :r_val]
                v_g = v_flat[:, :, :r_val]
                sig_g = sig_flat[:, :r_val]
                bk_g, bv_g, bs_g = bk_flat, bv_flat, bscale_flat
                st_g = streak_flat
            else:
                idx_g = torch.nonzero(r_cur_flat == r_val, as_tuple=False).squeeze(-1)
                ng = int(idx_g.numel())
                u_g = u_flat[idx_g, :, :r_val]
                v_g = v_flat[idx_g, :, :r_val]
                sig_g = sig_flat[idx_g, :r_val]
                bk_g = bk_flat[idx_g]
                bv_g = bv_flat[idx_g]
                bs_g = bscale_flat[idx_g]
                st_g = streak_flat[idx_g]

            if rc > 0:
                assert u_rf_all is not None and v_rf_all is not None and w_rf_all is not None
                u_rf_g = u_rf_all if idx_g is None else u_rf_all[idx_g]
                v_rf_g = v_rf_all if idx_g is None else v_rf_all[idx_g]
                w_rf_g = w_rf_all if idx_g is None else w_rf_all[idx_g]
                x_k = torch.cat((u_g, u_rf_g, bk_g), dim=-1)
                x_v = torch.cat((v_g, v_rf_g, bv_g), dim=-1)
                w_diag = torch.cat((sig_g, w_rf_g, bs_g), dim=-1)
                p_dim = r_val + rc + c
            else:
                x_k = torch.cat((u_g, bk_g), dim=-1)
                x_v = torch.cat((v_g, bv_g), dim=-1)
                w_diag = torch.cat((sig_g, bs_g), dim=-1)
                p_dim = r_val + c

            q_k, r_k = torch.linalg.qr(x_k, mode="reduced")
            q_v, r_v = torch.linalg.qr(x_v, mode="reduced")
            m_core = torch.bmm(r_k * w_diag.unsqueeze(1), r_v.transpose(-1, -2))

            u_c, s_all, vh_c = torch.linalg.svd(m_core, full_matrices=False)
            s_len = int(s_all.shape[-1])
            e_all = s_all.pow(2)
            tot_e = e_all.sum(dim=-1)
            rb_eff = min(self.r_base, s_len)
            rbo_eff = min(self.r_boost, s_len)
            rc_eff = min(r_val, s_len)

            if rb_eff < s_len:
                tail_base = e_all[:, rb_eff:].sum(dim=-1)
                tau_base_vec = torch.where(
                    tot_e > 1e-24, tail_base / tot_e.clamp_min(1e-24), torch.zeros_like(tot_e)
                )
            else:
                tau_base_vec = torch.zeros_like(tot_e)

            if rc_eff < s_len:
                tail_act = e_all[:, rc_eff:].sum(dim=-1)
                tau_act_vec = torch.where(
                    tot_e > 1e-24, tail_act / tot_e.clamp_min(1e-24), torch.zeros_like(tot_e)
                )
                if ng > 0:
                    max_tau_step = max(max_tau_step, float(tau_act_vec.max().item()))
            else:
                max_tau_step = max(max_tau_step, 0.0)

            if r_val == self.r_base:
                boost_mask = (tau_base_vec > self.tau_boost_threshold) & (rbo_eff > self.r_base)
                n_boost_g = int(boost_mask.sum().item())
                self.boost_events += n_boost_g
                r_next_g = torch.where(
                    boost_mask,
                    torch.full((ng,), min(rbo_eff, s_len), dtype=torch.int64, device=dev),
                    torch.full((ng,), min(r_val, s_len), dtype=torch.int64, device=dev),
                )
                st_next_g = torch.where(boost_mask, torch.zeros_like(st_g), st_g)
            else:
                high_mask = tau_base_vec > self.tau_boost_threshold
                low_mask = (~high_mask) & (tau_base_vec < self.tau_decay_threshold)
                st_cand = st_g + 1
                decay_mask = low_mask & (st_cand >= self.hysteresis_blocks)
                self.decay_events += int(decay_mask.sum().item())
                st_next_g = torch.where(low_mask & (~decay_mask), st_cand, torch.zeros_like(st_g))
                r_next_g = torch.where(
                    decay_mask,
                    torch.full((ng,), min(rb_eff, s_len), dtype=torch.int64, device=dev),
                    torch.full((ng,), min(r_val, s_len), dtype=torch.int64, device=dev),
                )

            r_keep_max = min(int(r_next_g.max().item()), s_len) if ng > 0 else 0
            if r_keep_max > 0:
                keep_col = (
                    torch.arange(r_keep_max, device=dev, dtype=torch.int64).unsqueeze(0) < r_next_g.unsqueeze(1)
                )
                u_new_g = torch.bmm(q_k, u_c[:, :, :r_keep_max]) * keep_col.unsqueeze(1).to(dtype=torch.float32)
                v_new_g = (
                    torch.bmm(q_v, vh_c[:, :r_keep_max, :].transpose(-1, -2))
                    * keep_col.unsqueeze(1).to(dtype=torch.float32)
                )
                s_new_g = s_all[:, :r_keep_max] * keep_col.to(dtype=torch.float32)
                if idx_g is None:
                    u_next_flat[:, :, :r_keep_max] = u_new_g
                    v_next_flat[:, :, :r_keep_max] = v_new_g
                    sig_next_flat[:, :r_keep_max] = s_new_g
                else:
                    u_next_flat[idx_g, :, :r_keep_max] = u_new_g
                    v_next_flat[idx_g, :, :r_keep_max] = v_new_g
                    sig_next_flat[idx_g, :r_keep_max] = s_new_g

            if rc > 0 and ng > 0:
                for rn_t in torch.unique(r_next_g):
                    rn = int(rn_t.item())
                    sub_pos = torch.nonzero(r_next_g == rn, as_tuple=False).squeeze(-1)
                    rc_end = min(s_len, rn + rc)
                    u_r = torch.bmm(q_k[sub_pos], u_c[sub_pos, :, rn:rc_end])
                    v_r = torch.bmm(q_v[sub_pos], vh_c[sub_pos, rn:rc_end, :].transpose(-1, -2))
                    tgt_idx = sub_pos if idx_g is None else idx_g[sub_pos]
                    self._set_residual_from_svd(tgt_idx, u_r, v_r, s_all[sub_pos, rn:rc_end])

            if idx_g is None:
                r_next_flat.copy_(r_next_g)
                streak_next_flat.copy_(st_next_g)
            else:
                r_next_flat[idx_g] = r_next_g
                streak_next_flat[idx_g] = st_next_g

            r_keep_sum = int(r_next_g.sum().item())
            qr_macs = (2 * (r_val + rc) * c * dk + dk * c * c) + (2 * (r_val + rc) * c * dv + dv * c * c)
            core_macs = p_dim * p_dim * p_dim
            svd_macs = 2 * p_dim * p_dim * p_dim
            self.factored_boundary_macs += (
                ng * (qr_macs + core_macs + svd_macs) + (dk + dv) * p_dim * (r_keep_sum + ng * rc)
            )

        self.u_base.copy_(u_next_flat.reshape(b, h, dk, rm))
        self.v_base.copy_(v_next_flat.reshape(b, h, dv, rm))
        self.sigma_base.copy_(sig_next_flat.reshape(b, h, rm))
        self.active_rank.copy_(r_next_flat.reshape(b, h))
        self.low_tau_streak.copy_(streak_next_flat.reshape(b, h))

        self._cached_active_rank_sum = int(r_next_flat.sum().item())
        if bh > 0:
            self.peak_active_rank = max(self.peak_active_rank, int(r_next_flat.max().item()))
        self.tau_history.append(round(max_tau_step, 8))
        self.max_tau_observed = max(self.max_tau_observed, max_tau_step)
        self.base_decay.fill_(1.0)
        self.buf_k.zero_()
        self.buf_v.zero_()
        self.buf_scale.zero_()
        self.buf_len = 0

    def reconstruct_dense(self) -> torch.Tensor:
        """Materialize ``S_t in R^{B, H, d_k, d_v}`` for evaluation / error checks only."""
        u_scaled = self.u_base * (self.base_decay.unsqueeze(-1) * self.sigma_base).unsqueeze(-2)
        s_mat = torch.einsum("bhkr,bhvr->bhkv", u_scaled, self.v_base)
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            u_res_f = self.u_res_q.float() * self.u_res_scale.float().unsqueeze(-2)
            v_res_f = self.v_res_q.float() * self.v_res_scale.float().unsqueeze(-2)
            sig_res_scaled = (self.base_decay.unsqueeze(-1) * self.sigma_res).unsqueeze(-2)
            s_mat = s_mat + torch.einsum("bhkr,bhvr->bhkv", u_res_f * sig_res_scaled, v_res_f)
        if self.buf_len > 0:
            m = self.buf_len
            v_weighted = self.buf_v[:, :, :m, :] * self.buf_scale[:, :, :m].unsqueeze(-1)
            s_mat = s_mat + torch.einsum("bhmk,bhmv->bhkv", self.buf_k[:, :, :m, :], v_weighted)
        return s_mat

    def to_dense(self) -> torch.Tensor:
        """Alias for ``reconstruct_dense()`` for isolated evaluation/testing."""
        return self.reconstruct_dense()

    def live_resident_bytes(self) -> int:
        """Exact live GPU/device physical buffer-slot byte footprint of resident tensors."""
        tensors: List[torch.Tensor] = [
            self.u_base,
            self.v_base,
            self.sigma_base,
            self.buf_k,
            self.buf_v,
            self.buf_scale,
            self.active_rank,
            self.base_decay,
        ]
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            tensors.extend([self.u_res_q, self.v_res_q, self.u_res_scale, self.v_res_scale, self.sigma_res])
        return int(sum(int(t.numel() * t.element_size()) for t in tensors))

    def effective_live_active_bytes(self) -> int:
        """Effective active-rank-weighted byte footprint (distinct from physical slot capacity)."""
        b, h = self.batch_size, self.n_heads
        r_tot = (b * h * self.r_base) if (not self.adaptive) else int(self.active_rank.sum().item())
        factor_bytes = r_tot * (self.d_k + self.d_v + 1) * 4
        buf_bytes = b * h * self.block_size * (self.d_k + self.d_v + 1) * 4
        meta_bytes = int(self.active_rank.numel() * self.active_rank.element_size()) + int(
            self.base_decay.numel() * self.base_decay.element_size()
        )
        res_bytes = 0
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            res_bytes = int(
                self.u_res_q.numel() * self.u_res_q.element_size()
                + self.v_res_q.numel() * self.v_res_q.element_size()
                + self.u_res_scale.numel() * self.u_res_scale.element_size()
                + self.v_res_scale.numel() * self.v_res_scale.element_size()
                + self.sigma_res.numel() * self.sigma_res.element_size()
            )
        return int(factor_bytes + buf_bytes + meta_bytes + res_bytes)

    def snapshot_factored(self, *, device: Optional[torch.device] = None) -> Dict[str, Any]:
        """Capture an isolated snapshot of all live factored tensors and counters."""
        tgt = torch.device(device) if device is not None else self.device
        snap: Dict[str, Any] = {
            "u_base": self.u_base.detach().to(device=tgt).clone(),
            "v_base": self.v_base.detach().to(device=tgt).clone(),
            "sigma_base": self.sigma_base.detach().to(device=tgt).clone(),
            "active_rank": self.active_rank.detach().to(device=tgt).clone(),
            "base_decay": self.base_decay.detach().to(device=tgt).clone(),
            "buf_k": self.buf_k.detach().to(device=tgt).clone(),
            "buf_v": self.buf_v.detach().to(device=tgt).clone(),
            "buf_scale": self.buf_scale.detach().to(device=tgt).clone(),
            "low_tau_streak": self.low_tau_streak.detach().to(device=tgt).clone(),
            "residual_comp_rank": int(self.residual_comp_rank),
            "buf_len": int(self.buf_len),
            "total_steps": int(self.total_steps),
            "total_readouts": int(self.total_readouts),
            "boundary_count": int(self.boundary_count),
            "boost_events": int(self.boost_events),
            "decay_events": int(self.decay_events),
            "tau_history": list(self.tau_history),
            "max_tau_observed": float(self.max_tau_observed),
            "peak_active_rank": int(self.peak_active_rank),
            "blocks_at_r_base": int(self.blocks_at_r_base),
            "blocks_at_r_boost": int(self.blocks_at_r_boost),
            "factored_step_macs": int(self.factored_step_macs),
            "factored_readout_macs": int(self.factored_readout_macs),
            "factored_boundary_macs": int(self.factored_boundary_macs),
            "dense_step_macs": int(self.dense_step_macs),
            "dense_readout_macs": int(self.dense_readout_macs),
        }
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            snap["u_res_q"] = self.u_res_q.detach().to(device=tgt).clone()
            snap["v_res_q"] = self.v_res_q.detach().to(device=tgt).clone()
            snap["u_res_scale"] = self.u_res_scale.detach().to(device=tgt).clone()
            snap["v_res_scale"] = self.v_res_scale.detach().to(device=tgt).clone()
            snap["sigma_res"] = self.sigma_res.detach().to(device=tgt).clone()
        return snap

    def restore_factored(self, snap: Mapping[str, Any]) -> "LiveFactoredStateTier":
        """Restore live factored tensors and counters in-place from ``snapshot_factored()``."""
        snap_rc = int(snap.get("residual_comp_rank", 0))
        if snap_rc != self.residual_comp_rank:
            raise ValueError(
                f"Snapshot residual_comp_rank={snap_rc} != self.residual_comp_rank={self.residual_comp_rank}"
            )
        dev = self.device
        self.u_base.copy_(snap["u_base"].to(device=dev))
        self.v_base.copy_(snap["v_base"].to(device=dev))
        self.sigma_base.copy_(snap["sigma_base"].to(device=dev))
        self.active_rank.copy_(snap["active_rank"].to(device=dev))
        self.base_decay.copy_(snap["base_decay"].to(device=dev))
        self.buf_k.copy_(snap["buf_k"].to(device=dev))
        self.buf_v.copy_(snap["buf_v"].to(device=dev))
        self.buf_scale.copy_(snap["buf_scale"].to(device=dev))
        self.low_tau_streak.copy_(snap["low_tau_streak"].to(device=dev))
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            self.u_res_q.copy_(snap["u_res_q"].to(device=dev))
            self.v_res_q.copy_(snap["v_res_q"].to(device=dev))
            self.u_res_scale.copy_(snap["u_res_scale"].to(device=dev))
            self.v_res_scale.copy_(snap["v_res_scale"].to(device=dev))
            self.sigma_res.copy_(snap["sigma_res"].to(device=dev))

        self.buf_len = int(snap["buf_len"])
        self.total_steps = int(snap["total_steps"])
        self.total_readouts = int(snap["total_readouts"])
        self.boundary_count = int(snap["boundary_count"])
        self.boost_events = int(snap["boost_events"])
        self.decay_events = int(snap["decay_events"])
        self.tau_history = list(snap["tau_history"])
        self.max_tau_observed = float(snap["max_tau_observed"])
        self.peak_active_rank = int(snap["peak_active_rank"])
        self.blocks_at_r_base = int(snap["blocks_at_r_base"])
        self.blocks_at_r_boost = int(snap["blocks_at_r_boost"])
        self.factored_step_macs = int(snap["factored_step_macs"])
        self.factored_readout_macs = int(snap["factored_readout_macs"])
        self.factored_boundary_macs = int(snap["factored_boundary_macs"])
        self.dense_step_macs = int(snap["dense_step_macs"])
        self.dense_readout_macs = int(snap["dense_readout_macs"])
        self._cached_active_rank_sum = int(self.active_rank.sum().item())
        return self

    def restore(self, snap: Mapping[str, Any]) -> "LiveFactoredStateTier":
        """Alias for ``restore_factored``."""
        return self.restore_factored(snap)

    def clone_to(self, device: Optional[torch.device] = None) -> "LiveFactoredStateTier":
        """Create an isolated deep copy on ``device`` (defaults to ``self.device``)."""
        tgt = torch.device(device) if device is not None else self.device
        snap = self.snapshot_factored(device=tgt)
        out = LiveFactoredStateTier(
            self.batch_size,
            self.n_heads,
            self.d_k,
            self.d_v,
            r_base=self.r_base,
            r_boost=self.r_boost,
            block_size=self.block_size,
            tau_boost_threshold=self.tau_boost_threshold,
            tau_decay_threshold=self.tau_decay_threshold,
            hysteresis_blocks=self.hysteresis_blocks,
            adaptive=self.adaptive,
            residual_comp_rank=self.residual_comp_rank,
            dtype=self.dtype,
            device=tgt,
        )
        return out.restore_factored(snap)

    def copy_(self, src: Any) -> "LiveFactoredStateTier":
        """In-place copy compatibility for cache layers calling ``recurrent_states.copy_(...)``."""
        if src is self:
            return self
        if not isinstance(src, LiveFactoredStateTier):
            raise TypeError(f"Cannot copy {type(src).__name__} into LiveFactoredStateTier")
        if (
            self.batch_size != src.batch_size
            or self.n_heads != src.n_heads
            or self.d_k != src.d_k
            or self.d_v != src.d_v
            or self.r_max != src.r_max
            or self.block_size != src.block_size
            or self.residual_comp_rank != src.residual_comp_rank
        ):
            raise ValueError("Incompatible LiveFactoredStateTier dimensions for copy_")
        dev = self.device
        self.u_base.copy_(src.u_base.to(device=dev))
        self.v_base.copy_(src.v_base.to(device=dev))
        self.sigma_base.copy_(src.sigma_base.to(device=dev))
        self.active_rank.copy_(src.active_rank.to(device=dev))
        self.base_decay.copy_(src.base_decay.to(device=dev))
        self.buf_k.copy_(src.buf_k.to(device=dev))
        self.buf_v.copy_(src.buf_v.to(device=dev))
        self.buf_scale.copy_(src.buf_scale.to(device=dev))
        self.low_tau_streak.copy_(src.low_tau_streak.to(device=dev))
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            assert src.u_res_q is not None and src.v_res_q is not None
            assert src.u_res_scale is not None and src.v_res_scale is not None and src.sigma_res is not None
            self.u_res_q.copy_(src.u_res_q.to(device=dev))
            self.v_res_q.copy_(src.v_res_q.to(device=dev))
            self.u_res_scale.copy_(src.u_res_scale.to(device=dev))
            self.v_res_scale.copy_(src.v_res_scale.to(device=dev))
            self.sigma_res.copy_(src.sigma_res.to(device=dev))
        self.buf_len = int(src.buf_len)
        self.total_steps = int(src.total_steps)
        self.total_readouts = int(src.total_readouts)
        self.boundary_count = int(src.boundary_count)
        self.boost_events = int(src.boost_events)
        self.decay_events = int(src.decay_events)
        self.tau_history = list(src.tau_history)
        self.max_tau_observed = float(src.max_tau_observed)
        self.peak_active_rank = int(src.peak_active_rank)
        self.blocks_at_r_base = int(src.blocks_at_r_base)
        self.blocks_at_r_boost = int(src.blocks_at_r_boost)
        self.factored_step_macs = int(src.factored_step_macs)
        self.factored_readout_macs = int(src.factored_readout_macs)
        self.factored_boundary_macs = int(src.factored_boundary_macs)
        self.dense_step_macs = int(src.dense_step_macs)
        self.dense_readout_macs = int(src.dense_readout_macs)
        self._cached_active_rank_sum = int(self.active_rank.sum().item())
        return self

    def state_bytes(self) -> int:
        """Live active factored memory footprint (`U + V + sigma + C=16 buffer + residual`) in bytes."""
        b, h = self.batch_size, self.n_heads
        r_tot = (b * h * self.r_base) if (not self.adaptive) else int(self.active_rank.sum().item())
        factor_bytes = r_tot * (self.d_k + self.d_v + 1) * 4
        buf_bytes = b * h * self.block_size * (self.d_k + self.d_v + 1) * 4
        res_bytes = 0
        if self.residual_comp_rank > 0:
            assert self.u_res_q is not None and self.v_res_q is not None
            assert self.u_res_scale is not None and self.v_res_scale is not None and self.sigma_res is not None
            res_bytes = int(
                self.u_res_q.numel() * self.u_res_q.element_size()
                + self.v_res_q.numel() * self.v_res_q.element_size()
                + self.u_res_scale.numel() * self.u_res_scale.element_size()
                + self.v_res_scale.numel() * self.v_res_scale.element_size()
                + self.sigma_res.numel() * self.sigma_res.element_size()
            )
        return int(factor_bytes + buf_bytes + res_bytes)

    def dense_state_bytes(self) -> int:
        return int(self.batch_size) * int(self.n_heads) * int(self.d_k) * int(self.d_v) * 4

    def mac_summary(self) -> Dict[str, Any]:
        steps = max(1, self.total_steps)
        factored_tot = self.factored_step_macs + self.factored_readout_macs + self.factored_boundary_macs
        dense_tot = self.dense_step_macs + self.dense_readout_macs
        ratio = float(dense_tot) / float(max(1, factored_tot))
        return {
            "total_steps": int(self.total_steps),
            "total_readouts": int(self.total_readouts),
            "boundary_count": int(self.boundary_count),
            "dense_total_macs": int(dense_tot),
            "factored_total_macs": int(factored_tot),
            "factored_step_macs": int(self.factored_step_macs),
            "factored_readout_macs": int(self.factored_readout_macs),
            "factored_boundary_macs": int(self.factored_boundary_macs),
            "dense_macs_per_tok": float(dense_tot) / float(steps),
            "factored_amortized_macs_per_tok": float(factored_tot) / float(steps),
            "mac_reduction_ratio": ratio,
        }


def run_dense_gdn_sequence(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    alpha_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    q_seq: Optional[torch.Tensor] = None,
    *,
    init_state: Optional[torch.Tensor] = None,
    checkpoint_every: int = BLOCK_SIZE_C,
) -> Dict[str, Any]:
    """Run exact dense FP32 GDN recurrence across `[T, B, H, d]` sequence."""
    validate_live_recurrent_dtype(k_seq.dtype, context="live_step")
    validate_live_recurrent_dtype(v_seq.dtype, context="live_step")
    if q_seq is not None:
        validate_live_recurrent_dtype(q_seq.dtype, context="live_step")

    t_len, bsz, n_heads, dk = [int(x) for x in k_seq.shape]
    dv = int(v_seq.shape[-1])
    if init_state is not None:
        validate_live_recurrent_dtype(init_state.dtype, context="live_step")
        state = init_state.detach().clone().float()
    else:
        state = torch.zeros((bsz, n_heads, dk, dv), dtype=torch.float32, device=k_seq.device)

    checkpoints: Dict[int, torch.Tensor] = {}
    outputs: List[torch.Tensor] = []
    for t in range(t_len):
        qt = q_seq[t] if q_seq is not None else None
        state, ot = dense_gdn_step(state, k_seq[t], v_seq[t], alpha_seq[t], beta_seq[t], q_t=qt)
        if ot is not None:
            outputs.append(ot)
        if checkpoint_every > 0 and ((t + 1) % checkpoint_every) == 0:
            checkpoints[t + 1] = state.clone()

    return {
        "final_state": state,
        "checkpoints": checkpoints,
        "outputs": torch.stack(outputs, dim=0) if outputs else None,
    }


def run_frozen_static_statetier_sequence(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    alpha_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    q_seq: Optional[torch.Tensor] = None,
    *,
    prefill_len: int = 64,
    rank: int = 8,
    checkpoint_every: int = BLOCK_SIZE_C,
) -> Dict[str, Any]:
    """Baseline: fit rank-`r` SVD basis ONCE at prefill handoff and hold it frozen during decode."""
    validate_live_recurrent_dtype(k_seq.dtype, context="live_step")
    validate_live_recurrent_dtype(v_seq.dtype, context="live_step")
    t_len, bsz, n_heads, dk = [int(x) for x in k_seq.shape]
    dv = int(v_seq.shape[-1])
    p_len = min(max(1, int(prefill_len)), t_len)

    # Exact prefill up to p_len
    state = torch.zeros((bsz, n_heads, dk, dv), dtype=torch.float32, device=k_seq.device)
    checkpoints: Dict[int, torch.Tensor] = {}
    outputs: List[torch.Tensor] = []
    for t in range(p_len):
        qt = q_seq[t] if q_seq is not None else None
        state, ot = dense_gdn_step(state, k_seq[t], v_seq[t], alpha_seq[t], beta_seq[t], q_t=qt)
        if ot is not None:
            outputs.append(ot)
        if checkpoint_every > 0 and ((t + 1) % checkpoint_every) == 0:
            checkpoints[t + 1] = state.clone()

    # Freeze SVD basis (U_0, V_0) at handoff (rank-r static StateTier)
    flat = state.reshape(bsz * n_heads, dk, dv)
    u_m, s_v, vh_m = torch.linalg.svd(flat, full_matrices=False)
    r_eff = min(int(rank), int(s_v.shape[-1]))
    u_frozen = u_m[:, :, :r_eff].reshape(bsz, n_heads, dk, r_eff)
    v_frozen = vh_m[:, :r_eff, :].transpose(-1, -2).reshape(bsz, n_heads, dv, r_eff)
    core = torch.diag_embed(s_v[:, :r_eff]).reshape(bsz, n_heads, r_eff, r_eff)

    # Evolve strictly inside frozen basis subspace (no C=16 basis re-fitting)
    for t in range(p_len, t_len):
        k_proj = torch.einsum("bhkr,bhk->bhr", u_frozen, k_seq[t])
        pred_proj = torch.einsum("bhpq,bhp->bhq", core, k_proj)
        pred = torch.einsum("bhvr,bhr->bhv", v_frozen, pred_proj)
        delta_proj = torch.einsum("bhvr,bhv->bhr", v_frozen, v_seq[t] - pred)
        a = alpha_seq[t].to(torch.float32).unsqueeze(-1).unsqueeze(-1)
        b = beta_seq[t].to(torch.float32).unsqueeze(-1).unsqueeze(-1)
        core = a * core + b * torch.einsum("bhp,bhq->bhpq", k_proj, delta_proj)

        state_approx = torch.einsum("bhkr,bhpq,bhvr->bhkv", u_frozen, core, v_frozen) if (
            t == t_len - 1 or (checkpoint_every > 0 and ((t + 1) % checkpoint_every) == 0)
        ) else None
        if q_seq is not None:
            q_proj = torch.einsum("bhkr,bhk->bhr", u_frozen, q_seq[t])
            o_proj = torch.einsum("bhpq,bhp->bhq", core, q_proj)
            outputs.append(torch.einsum("bhvr,bhr->bhv", v_frozen, o_proj))
        if state_approx is not None and checkpoint_every > 0 and ((t + 1) % checkpoint_every) == 0:
            checkpoints[t + 1] = state_approx.clone()

    final_state = torch.einsum("bhkr,bhpq,bhvr->bhkv", u_frozen, core, v_frozen)
    return {
        "final_state": final_state,
        "checkpoints": checkpoints,
        "outputs": torch.stack(outputs, dim=0) if outputs else None,
        "prefill_len": p_len,
        "frozen_rank": r_eff,
    }
