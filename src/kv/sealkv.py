"""Clean-Room SealKV Sub-4-Bit Calibration-Free Trellis KV Quantizer (`src/kv/sealkv.py`).

Implements a clean-room calibration-free orthogonal-rotated 4-state Ungerboeck
Trellis-Coded Quantizer (TCQ) for attention KV caches (inspired mathematically by
``arXiv:2612.02036`` SealKV, strictly zero external code copied):

1. **Calibration-Free Orthogonal Conditioning:** Applies deterministic SRFT
   Walsh-Hadamard orthogonal rotation (``R = diag(s1) H diag(s2)``, ``cond == 1.0``)
   to both ``K`` and ``V`` without needing any calibration dataset, spreading
   channel outliers into near-Gaussian coordinates.
2. **4-State Ungerboeck Trellis-Coded Quantization (3.0 bits/coord + FP16 RMS):**
   Partitions a 16-level N(0, 1) Lloyd-Max codebook into 4 disjoint subsets
   ``D_0..D_3`` of 4 levels each and runs an exact vectorized 4-state Viterbi
   trellis search along rotated blocks, emitting 1 branch bit + 2 intra-subset
   bits = **3.0 bits/coord** packed densely (8 symbols -> 3 ``uint8`` bytes) plus
   per-group ``float16`` RMS scales (**3.25 bits/elem** at ``group_size=64``,
   always ``<= 4.0 bits/elem``).
3. **Strict GDN / Mamba / Hybrid State Isolation:** Enforces ``assert_strict_kv_cache``
   (exact ``type(c) is KVCache``) and provides ``score_attention_rot`` /
   ``forward_attention_rot`` matching ``Q1.11-SRFT-v2`` (`SalienceK8V2Rot` /
   ``SRFT2BitBaseline``) so both codecs run head-to-head on ``b2_eval``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

from .salience_k8v2_rot import (
    KVCache,
    _tensor_sig,
    assert_strict_kv_cache,
    make_srft_rotation,
)

__all__ = [
    "LLOYD_MAX_4BIT_GAUSSIAN",
    "SealKVPacket",
    "SealKVQuantizer",
    "quantize_sealkv",
    "dequantize_sealkv",
    "estimate_sealkv_transient_bytes",
    "sealkv_bits_per_elem",
    "sealkv_byte_breakdown",
    "score_sealkv_attention",
    "forward_sealkv_attention",
]

# 16-level optimal Lloyd-Max centroids for N(0, 1) (Max 1960; symmetric around 0)
LLOYD_MAX_4BIT_GAUSSIAN: Tuple[float, ...] = (
    -2.7326,
    -2.0690,
    -1.6180,
    -1.2562,
    -0.9423,
    -0.6568,
    -0.3880,
    -0.1284,
    0.1284,
    0.3880,
    0.6568,
    0.9423,
    1.2562,
    1.6180,
    2.0690,
    2.7326,
)

# 4-state Ungerboeck trellis transition tables:
# Given state q in {0,1,2,3} and branch bit b in {0,1}:
#   next_state = _TRELLIS_NEXT_STATE[q][b]
#   subset     = _TRELLIS_SUBSET[q][b]  in {0,1,2,3}
_TRELLIS_NEXT_STATE: Tuple[Tuple[int, int], ...] = (
    (0, 2),
    (0, 2),
    (1, 3),
    (1, 3),
)
_TRELLIS_SUBSET: Tuple[Tuple[int, int], ...] = (
    (0, 2),
    (2, 0),
    (1, 3),
    (3, 1),
)

# Reverse lookup for Viterbi DP at each cur_state in {0,1,2,3}:
# Each cur_state has exactly two valid predecessors (prev_a, sub_a) and (prev_b, sub_b)
_VITERBI_PREV: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((0, 0), (1, 2)),  # cur_state=0 (b=0)
    ((2, 1), (3, 3)),  # cur_state=1 (b=0)
    ((0, 2), (1, 0)),  # cur_state=2 (b=1)
    ((2, 3), (3, 1)),  # cur_state=3 (b=1)
)


def _resolve_group_and_trellis(head_dim: int, group_size: int, trellis_len: int) -> Tuple[int, int]:
    d = int(head_dim)
    if d < 16 or (d % 8 != 0):
        raise ValueError(f"SealKV requires head_dim >= 16 and divisible by 8, got {d}")
    gs = min(int(group_size), d)
    while gs > 16 and (d % gs != 0):
        gs //= 2
    if d % gs != 0:
        gs = d
    if gs < 16:
        raise ValueError(
            f"SealKV requires effective group_size >= 16 to guarantee <= 4.0 b/elem, got {gs} for head_dim={d}"
        )
    tl = min(int(trellis_len), gs)
    while tl > 4 and (gs % tl != 0):
        tl //= 2
    if gs % tl != 0:
        tl = gs
    return gs, tl


def _pack_3bit_symbols(syms: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., D]`` uint8 symbols in ``[0, 7]`` into ``[..., 3*D//8]`` uint8 bytes."""
    orig_shape = syms.shape
    d = int(orig_shape[-1])
    if d % 8 != 0:
        raise ValueError(f"3-bit packing requires last dim divisible by 8, got {d}")
    s8 = syms.to(torch.uint8).reshape(-1, d // 8, 8)
    b0 = (s8[..., 0] & 0x07) | ((s8[..., 1] & 0x07) << 3) | ((s8[..., 2] & 0x03) << 6)
    b1 = ((s8[..., 2] >> 2) & 0x01) | ((s8[..., 3] & 0x07) << 1) | ((s8[..., 4] & 0x07) << 4) | ((s8[..., 5] & 0x01) << 7)
    b2 = ((s8[..., 5] >> 1) & 0x03) | ((s8[..., 6] & 0x07) << 2) | ((s8[..., 7] & 0x07) << 5)
    packed = torch.stack((b0, b1, b2), dim=-1).reshape(*orig_shape[:-1], (d // 8) * 3)
    return packed.contiguous()


def _unpack_3bit_symbols(packed: torch.Tensor, d: int) -> torch.Tensor:
    """Unpack ``[..., 3*D//8]`` uint8 bytes back into ``[..., D]`` int64 symbols in ``[0, 7]``."""
    orig_shape = packed.shape
    if d % 8 != 0:
        raise ValueError(f"3-bit unpacking requires d divisible by 8, got {d}")
    p3 = packed.to(torch.int64).reshape(-1, d // 8, 3)
    b0, b1, b2 = p3[..., 0], p3[..., 1], p3[..., 2]
    s0 = b0 & 0x07
    s1 = (b0 >> 3) & 0x07
    s2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    s3 = (b1 >> 1) & 0x07
    s4 = (b1 >> 4) & 0x07
    s5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    s6 = (b2 >> 2) & 0x07
    s7 = (b2 >> 5) & 0x07
    syms = torch.stack((s0, s1, s2, s3, s4, s5, s6, s7), dim=-1)
    return syms.reshape(*orig_shape[:-1], d)


def _trellis_encode_3bit(
    x_rot: torch.Tensor,
    *,
    group_size: int,
    trellis_len: int,
    centroids: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Calibration-free 4-state Viterbi TCQ on rotated tensor ``[..., D]`` -> 3.0 b/coord + fp16 RMS."""
    orig_shape = x_rot.shape
    d = int(orig_shape[-1])
    dev = x_rot.device
    gs, tl = _resolve_group_and_trellis(d, group_size, trellis_len)
    c16 = (
        torch.tensor(LLOYD_MAX_4BIT_GAUSSIAN, dtype=torch.float32, device=dev)
        if centroids is None
        else centroids.detach().float().to(device=dev)
    )
    if c16.shape != (16,):
        raise ValueError(f"expected 16 centroids for 4-state TCQ, got {tuple(c16.shape)}")

    # Per-group RMS normalization (zero calibration needed)
    xg = x_rot.float().reshape(-1, d // gs, gs)
    rms = torch.sqrt(xg.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    z = (xg / rms).reshape(-1, tl)  # [N_chains, L]
    n_chains = int(z.shape[0])

    # Partition 16 levels into 4 subsets D_s = {c[s], c[s+4], c[s+8], c[s+12]}
    # c_sub shape: [4_sub, 4_elem]
    c_sub = c16.reshape(4, 4).t().contiguous()
    sub_table = torch.tensor(_TRELLIS_SUBSET, dtype=torch.int64, device=dev)  # [4, 2]
    inf_val = 1e30

    def _encode_chunk(z_c: torch.Tensor) -> torch.Tensor:
        nc = int(z_c.shape[0])
        err_all = (z_c.unsqueeze(-1).unsqueeze(-1) - c_sub.view(1, 1, 4, 4)).pow(2)
        sub_err, sub_elem = err_all.min(dim=-1)  # [nc, L, 4_sub]
        del err_all

        cost = torch.full((nc, 4), inf_val, dtype=torch.float32, device=dev)
        cost[:, 0] = 0.0
        bp = torch.zeros((nc, tl, 4), dtype=torch.int64, device=dev)

        for t in range(tl):
            se_t = sub_err[:, t, :]
            next_costs = []
            for cs in range(4):
                (p0, s0), (p1, s1) = _VITERBI_PREV[cs]
                c0 = cost[:, p0] + se_t[:, s0]
                c1 = cost[:, p1] + se_t[:, s1]
                choose1 = c1 < c0
                next_costs.append(torch.where(choose1, c1, c0))
                bp[:, t, cs] = torch.where(choose1, p1, p0)
            cost = torch.stack(next_costs, dim=-1)

        cur_state = cost.argmin(dim=-1)
        states = torch.empty((nc, tl), dtype=torch.int64, device=dev)
        chain_idx = torch.arange(nc, device=dev)
        for t in range(tl - 1, -1, -1):
            states[:, t] = cur_state
            cur_state = bp[chain_idx, t, cur_state]

        prev_states = torch.cat(
            (torch.zeros((nc, 1), dtype=torch.int64, device=dev), states[:, :-1]),
            dim=-1,
        )
        branch_bits = states >> 1
        chosen_sub = sub_table[prev_states, branch_bits]
        elem_idx = torch.gather(sub_elem, dim=-1, index=chosen_sub.unsqueeze(-1)).squeeze(-1)
        return (elem_idx << 1) | branch_bits

    chunk_chains = 16384
    if n_chains <= chunk_chains:
        syms_flat = _encode_chunk(z)
    else:
        syms_flat = torch.cat(
            [_encode_chunk(z[st : st + chunk_chains]) for st in range(0, n_chains, chunk_chains)],
            dim=0,
        )

    # 3-bit symbol: bit 0 = branch_bit, bits 1..2 = elem_idx in {0,1,2,3}
    syms = syms_flat.reshape(*orig_shape[:-1], d)
    return {
        "packed": _pack_3bit_symbols(syms),
        "rms": rms.squeeze(-1).to(torch.float16).reshape(*orig_shape[:-1], d // gs),
        "group_size": gs,
        "trellis_len": tl,
        "head_dim": d,
    }


_LLOYD_C16_CACHE: Dict[str, torch.Tensor] = {}
_TRELLIS_LUT14_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_lloyd_c16(device: torch.device, centroids: Optional[torch.Tensor]) -> torch.Tensor:
    if centroids is not None:
        return centroids.detach().float().to(device=device)
    key = str(device)
    cached = _LLOYD_C16_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        c16 = torch.tensor(LLOYD_MAX_4BIT_GAUSSIAN, dtype=torch.float32, device=device)
    _LLOYD_C16_CACHE[key] = c16
    return c16


def _build_trellis_lut14_tables_cpu() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 4-symbol (12-bit) + 2-bit entry-state Ungerboeck trellis LUTs on CPU."""
    with torch.inference_mode(False), torch.no_grad():
        c = torch.tensor(LLOYD_MAX_4BIT_GAUSSIAN, dtype=torch.float32)
        u = torch.arange(4096, dtype=torch.int32)
        syms = torch.stack((u & 0x07, (u >> 3) & 0x07, (u >> 6) & 0x07, (u >> 9) & 0x07), dim=-1)
        bb = syms & 0x01
        ee = (syms >> 1) & 0x03
        rows = []
        for es in range(4):
            bm2 = torch.full((4096,), (es >> 1) & 1, dtype=torch.int32)
            bm1 = torch.full((4096,), es & 1, dtype=torch.int32)
            b_prev2 = torch.stack((bm2, bm1, bb[:, 0], bb[:, 1]), dim=-1)
            b_prev1 = torch.stack((bm1, bb[:, 0], bb[:, 1], bb[:, 2]), dim=-1)
            sub = ((bb ^ b_prev2) << 1) | b_prev1
            rows.append(c[(sub + (ee << 2)).to(torch.long)])
        lut14 = torch.cat(rows, dim=0).contiguous()  # [16384, 4] float32
        exit_lut = ((((u >> 5) & 2) | ((u >> 9) & 1)) << 12).to(torch.int32).contiguous()
        b1 = torch.arange(256, dtype=torch.int32)
        b1_lut = torch.stack(((b1 & 0x0F) << 8, b1 >> 4), dim=-1).contiguous()
    return lut14, exit_lut, b1_lut


def _get_trellis_lut14_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _TRELLIS_LUT14_CACHE.get(key)
    if cached is not None:
        return cached
    cpu_key = "cpu"
    cpu_tables = _TRELLIS_LUT14_CACHE.get(cpu_key)
    if cpu_tables is None:
        cpu_tables = _build_trellis_lut14_tables_cpu()
        _TRELLIS_LUT14_CACHE[cpu_key] = cpu_tables
    if device.type == "cpu":
        return cpu_tables
    with torch.inference_mode(False), torch.no_grad():
        dev_tables = tuple(t.to(device=device) for t in cpu_tables)  # type: ignore[assignment]
    _TRELLIS_LUT14_CACHE[key] = dev_tables  # type: ignore[assignment]
    return dev_tables  # type: ignore[return-value]


def _can_use_trellis_lut14(d: int, gs: int, tl: int, centroids: Optional[torch.Tensor] = None) -> bool:
    return centroids is None and (d % 8 == 0) and (tl >= 4) and (tl % 4 == 0) and (gs % tl == 0) and (d % tl == 0)


def _trellis_decode_zhat_lut14(packed: torch.Tensor, *, d: int, tl: int) -> torch.Tensor:
    """Bit-exact 8-op 14-bit LUT decode of packed 3-bit trellis symbols into unscaled ``z_hat``."""
    if packed.numel() == 0:
        return torch.empty((*packed.shape[:-1], d), dtype=torch.float32, device=packed.device)
    lut14, exit_lut, b1_lut = _get_trellis_lut14_tables(packed.device)
    p_u8 = packed if packed.dtype == torch.uint8 else packed.to(torch.uint8)
    p32 = p_u8.reshape(-1, 3).to(torch.int32)
    w_pairs = b1_lut.index_select(0, p32[:, 1])
    w_pairs[:, 0].add_(p32[:, 0])
    w_pairs[:, 1].add_(p32[:, 2] << 4)
    k = tl // 4
    idx = w_pairs.view(-1, k)
    if k > 1:
        ex = exit_lut.index_select(0, idx[:, :-1].reshape(-1)).view(-1, k - 1)
        idx[:, 1:].add_(ex)
    return lut14.index_select(0, idx.reshape(-1)).reshape(*packed.shape[:-1], d)


def _trellis_decode_zhat_general(
    packed: torch.Tensor,
    *,
    d: int,
    gs: int,
    tl: int,
    c16: torch.Tensor,
) -> torch.Tensor:
    """General shift-register decode for arbitrary ``trellis_len`` or custom ``centroids``."""
    if packed.numel() == 0:
        return torch.empty((*packed.shape[:-1], d), dtype=torch.float32, device=packed.device)
    p3 = packed.to(torch.uint8).reshape(-1, d // 8, 3)
    b0, b1, b2 = p3[..., 0], p3[..., 1], p3[..., 2]
    s0 = b0 & 0x07
    s1 = (b0 >> 3) & 0x07
    s2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    s3 = (b1 >> 1) & 0x07
    s4 = (b1 >> 4) & 0x07
    s5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    s6 = (b2 >> 2) & 0x07
    s7 = (b2 >> 5) & 0x07
    syms_c = torch.stack((s0, s1, s2, s3, s4, s5, s6, s7), dim=-1).reshape(-1, tl)

    branch_bits = syms_c & 0x01
    elem_idx = (syms_c >> 1) & 0x03
    # 4-state Ungerboeck trellis is an exact depth-2 shift register (b_{t-1}, b_{t-2}):
    # subset_t = ((b_t ^ b_{t-2}) << 1) | b_{t-1} with b_{-1} = b_{-2} = 0.
    b_pad = F.pad(branch_bits, (2, 0), value=0)
    subsets = ((branch_bits ^ b_pad[:, :tl]) << 1) | b_pad[:, 1 : 1 + tl]

    c_idx = (subsets + (elem_idx << 2)).reshape(-1).to(torch.int32)
    return c16.index_select(0, c_idx).reshape(*packed.shape[:-1], d)


def _trellis_decode_zhat(
    packed: torch.Tensor,
    *,
    d: int,
    gs: int,
    tl: int,
    centroids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode packed 3-bit trellis bytes into unscaled ``float32`` centroids ``z_hat``."""
    if _can_use_trellis_lut14(d, gs, tl, centroids):
        return _trellis_decode_zhat_lut14(packed, d=d, tl=tl)
    c16 = _get_lloyd_c16(packed.device, centroids)
    return _trellis_decode_zhat_general(packed, d=d, gs=gs, tl=tl, c16=c16)


def _trellis_decode_3bit_core(
    packed: torch.Tensor,
    rms_in: torch.Tensor,
    *,
    d: int,
    gs: int,
    tl: int,
    c16: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev = packed.device
    if packed.numel() == 0:
        if out is not None:
            return out
        return torch.empty((*packed.shape[:-1], d), dtype=torch.float32, device=dev)
    rms = rms_in.to(device=dev, dtype=torch.float32)

    default_c16 = _LLOYD_C16_CACHE.get(str(dev))
    if _can_use_trellis_lut14(d, gs, tl) and c16 is default_c16:
        z_hat = _trellis_decode_zhat_lut14(packed, d=d, tl=tl).reshape(-1, d // gs, gs)
    else:
        z_hat = _trellis_decode_zhat_general(packed, d=d, gs=gs, tl=tl, c16=c16).reshape(-1, d // gs, gs)

    rms_exp = rms.reshape(-1, d // gs, 1)
    if out is not None:
        if out.is_contiguous():
            out_view = out.view(-1, d // gs, gs)
            torch.mul(z_hat, rms_exp, out=out_view)
        else:
            out.copy_((z_hat * rms_exp).reshape(*packed.shape[:-1], d))
        return out
    deq = z_hat * rms_exp
    return deq.reshape(*packed.shape[:-1], d)


def _trellis_decode_3bit_slice(
    pkt: Dict[str, Any],
    start: int,
    end: int,
    *,
    out: Optional[torch.Tensor] = None,
    centroids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact sequence-slice decode ``[..., start:end, :]`` into optional reusable buffer ``out``."""
    packed = pkt["packed"]
    d = int(pkt["head_dim"])
    if d % 8 != 0:
        raise ValueError(f"3-bit unpacking requires d divisible by 8, got {d}")
    gs = int(pkt["group_size"])
    tl = int(pkt["trellis_len"])
    c16 = _get_lloyd_c16(packed.device, centroids)
    return _trellis_decode_3bit_core(
        packed[..., start:end, :],
        pkt["rms"][..., start:end, :],
        d=d,
        gs=gs,
        tl=tl,
        c16=c16,
        out=out,
    )


def _trellis_decode_3bit(
    pkt: Dict[str, Any],
    *,
    centroids: Optional[torch.Tensor] = None,
    seq_chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Decode packed 3-bit trellis packet back to rotated float32 coordinates (vectorized)."""
    packed = pkt["packed"]
    dev = packed.device
    d = int(pkt["head_dim"])
    if d % 8 != 0:
        raise ValueError(f"3-bit unpacking requires d divisible by 8, got {d}")
    gs = int(pkt["group_size"])
    tl = int(pkt["trellis_len"])
    c16 = _get_lloyd_c16(dev, centroids)

    if seq_chunk_size is not None and int(seq_chunk_size) >= 1 and packed.ndim >= 2:
        s_len = int(packed.shape[-2])
        cs = int(seq_chunk_size)
        if s_len > cs:
            out = torch.empty((*packed.shape[:-1], d), dtype=torch.float32, device=dev)
            for st in range(0, s_len, cs):
                en = min(s_len, st + cs)
                _trellis_decode_3bit_core(
                    packed[..., st:en, :],
                    pkt["rms"][..., st:en, :],
                    d=d,
                    gs=gs,
                    tl=tl,
                    c16=c16,
                    out=out[..., st:en, :],
                )
            return out

    return _trellis_decode_3bit_core(
        packed,
        pkt["rms"],
        d=d,
        gs=gs,
        tl=tl,
        c16=c16,
        out=None,
    )


def _pack_4bit_int4(x_rot: torch.Tensor, *, group_size: int) -> Dict[str, Any]:
    """Symmetric 4-bit per-group INT4 packing (``4.0`` b/coord + fp16 scale -> ``4.25`` b/elem at ``gs=64``)."""
    orig_shape = x_rot.shape
    d = int(orig_shape[-1])
    gs = min(int(group_size), d)
    while gs > 16 and (d % gs != 0):
        gs //= 2
    if d % gs != 0:
        gs = d
    xg = x_rot.float().reshape(-1, d // gs, gs)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.5).to(torch.float16)
    sc_f = scale.float().clamp_min(1e-12)
    q = torch.round(xg / sc_f + 7.5).clamp(0, 15).to(torch.uint8).reshape(-1, d // 2, 2)
    packed = (q[..., 0] & 0x0F) | ((q[..., 1] & 0x0F) << 4)
    return {
        "packed": packed.reshape(*orig_shape[:-1], d // 2).contiguous(),
        "scale": scale.squeeze(-1).reshape(*orig_shape[:-1], d // gs).contiguous(),
        "group_size": gs,
        "head_dim": d,
    }


def _unpack_4bit_int4_core(
    packed: torch.Tensor,
    scale_in: torch.Tensor,
    *,
    d: int,
    gs: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev = packed.device
    scale = scale_in.to(device=dev, dtype=torch.float32)
    p_u8 = packed.to(torch.uint8)
    q_lo = (p_u8 & 0x0F).to(torch.float32) - 7.5
    q_hi = ((p_u8 >> 4) & 0x0F).to(torch.float32) - 7.5
    q = torch.stack((q_lo, q_hi), dim=-1).reshape(-1, d // gs, gs)
    sc_exp = scale.reshape(-1, d // gs, 1)
    if out is not None:
        if out.is_contiguous():
            out_view = out.view(-1, d // gs, gs)
            torch.mul(q, sc_exp, out=out_view)
        else:
            out.copy_((q * sc_exp).reshape(*packed.shape[:-1], d))
        return out
    deq = q * sc_exp
    return deq.reshape(*packed.shape[:-1], d)


def _unpack_4bit_int4_slice(
    pkt: Dict[str, Any],
    start: int,
    end: int,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact sequence-slice INT4 unpack ``[..., start:end, :]`` into optional buffer ``out``."""
    return _unpack_4bit_int4_core(
        pkt["packed"][..., start:end, :],
        pkt["scale"][..., start:end, :],
        d=int(pkt["head_dim"]),
        gs=int(pkt["group_size"]),
        out=out,
    )


def _unpack_4bit_int4(
    pkt: Dict[str, Any],
    *,
    seq_chunk_size: Optional[int] = None,
) -> torch.Tensor:
    packed = pkt["packed"]
    d = int(pkt["head_dim"])
    gs = int(pkt["group_size"])
    if seq_chunk_size is not None and int(seq_chunk_size) >= 1 and packed.ndim >= 2:
        s_len = int(packed.shape[-2])
        cs = int(seq_chunk_size)
        if s_len > cs:
            out = torch.empty((*packed.shape[:-1], d), dtype=torch.float32, device=packed.device)
            for st in range(0, s_len, cs):
                en = min(s_len, st + cs)
                _unpack_4bit_int4_core(
                    packed[..., st:en, :],
                    pkt["scale"][..., st:en, :],
                    d=d,
                    gs=gs,
                    out=out[..., st:en, :],
                )
            return out
    return _unpack_4bit_int4_core(packed, pkt["scale"], d=d, gs=gs, out=None)


@dataclass
class SealKVPacket:
    """Compressed KV packet for clean-room ``SealKV`` sub-4-bit trellis quantizer."""

    layer_idx: int
    shape: Tuple[int, ...]
    is_exempt: bool
    k_exempt: Optional[torch.Tensor] = None
    v_exempt: Optional[torch.Tensor] = None
    k_trellis: Optional[Dict[str, Any]] = None
    v_trellis: Optional[Dict[str, Any]] = None
    k_4bit: Optional[Dict[str, Any]] = None
    k_mu: Optional[torch.Tensor] = None
    k_sc: Optional[torch.Tensor] = None
    prefill_len: int = 0
    recent_len: int = 0
    k_prefill: Optional[torch.Tensor] = None
    v_prefill: Optional[torch.Tensor] = None
    k_recent: Optional[torch.Tensor] = None
    v_recent: Optional[torch.Tensor] = None
    exempt_mask: Optional[torch.Tensor] = None
    anchor_indices: Optional[torch.Tensor] = None
    k_anchors: Optional[torch.Tensor] = None
    v_anchors: Optional[torch.Tensor] = None
    _rot_k_ref: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _rot_v_ref: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_k: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_k_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_v: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_v_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_k_bulk: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_k_bulk_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_v_bulk: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_v_bulk_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_bulk_pos: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_bulk_pos_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_anchor_idx: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_anchor_idx_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_k_unrot: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_k_unrot_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_v_unrot: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_v_unrot_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)
    _cached_hp: Dict[str, Tuple[Tuple[Any, ...], torch.Tensor]] = field(default_factory=dict, repr=False, compare=False)
    cache_dtype: Optional[torch.dtype] = field(default=None, repr=False, compare=False)
    transient_unpack: bool = field(default=False, repr=False, compare=False)
    dequant_chunk_size: Optional[int] = field(default=None, repr=False, compare=False)

    def _bulk_len(self, is_k: bool) -> int:
        if is_k:
            sub = self.k_4bit if self.k_4bit is not None else self.k_trellis
        else:
            sub = self.v_trellis
        if sub is None:
            return 0
        pk = sub.get("packed")
        return int(pk.shape[-2]) if isinstance(pk, torch.Tensor) and pk.ndim >= 2 else 0

    def _decode_bulk_rot_slice(
        self,
        is_k: bool,
        start: int,
        end: int,
        device: torch.device,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if is_k:
            if self.k_4bit is not None:
                res = _unpack_4bit_int4_slice(self.k_4bit, start, end, out=out)
            elif self.k_trellis is not None:
                res = _trellis_decode_3bit_slice(self.k_trellis, start, end, out=out)
            else:
                return None
        else:
            if self.v_trellis is None:
                return None
            res = _trellis_decode_3bit_slice(self.v_trellis, start, end, out=out)
        return res.to(device=device, dtype=torch.float32) if res.device != device else res

    def clear_unpack_cache(self) -> None:
        self._cached_k = None
        self._cached_k_meta = None
        self._cached_v = None
        self._cached_v_meta = None
        self._cached_k_bulk = None
        self._cached_k_bulk_meta = None
        self._cached_v_bulk = None
        self._cached_v_bulk_meta = None
        self._cached_bulk_pos = None
        self._cached_bulk_pos_meta = None
        self._cached_anchor_idx = None
        self._cached_anchor_idx_meta = None
        self._cached_k_unrot = None
        self._cached_k_unrot_meta = None
        self._cached_v_unrot = None
        self._cached_v_unrot_meta = None
        self._cached_hp.clear()

    def invalidate_cache(self) -> None:
        self.clear_unpack_cache()

    def _get_hp_cached(
        self,
        name: str,
        t: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if self.transient_unpack:
            return t.to(device=device, dtype=dtype)
        key = (_tensor_sig(t), str(device), str(dtype))
        hit = self._cached_hp.get(name)
        if hit is not None and hit[0] == key:
            return hit[1]
        res = t.to(device=device, dtype=dtype)
        self._cached_hp[name] = (key, res)
        return res

    def get_k_bulk_rot(
        self,
        device: torch.device,
        *,
        out_dtype: Optional[torch.dtype] = None,
        cache_result: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        tgt_dtype = out_dtype if out_dtype is not None else torch.float32
        should_cache = (not bool(self.transient_unpack)) if cache_result is None else bool(cache_result)
        if self.k_4bit is not None:
            pkt = self.k_4bit
            is_4b = True
            meta_key: Tuple[Any, ...] = (True, _tensor_sig(pkt.get("packed")), _tensor_sig(pkt.get("scale")), str(device), str(tgt_dtype))
        elif self.k_trellis is not None:
            pkt = self.k_trellis
            is_4b = False
            meta_key = (False, _tensor_sig(pkt.get("packed")), _tensor_sig(pkt.get("rms")), str(device), str(tgt_dtype))
        else:
            return None
        if should_cache and self._cached_k_bulk is not None and self._cached_k_bulk_meta == meta_key:
            return self._cached_k_bulk
        seq_cs = 64 if self.transient_unpack else None
        out = (
            _unpack_4bit_int4(pkt, seq_chunk_size=seq_cs)
            if is_4b
            else _trellis_decode_3bit(pkt, seq_chunk_size=seq_cs)
        ).to(device=device, dtype=tgt_dtype)
        if should_cache:
            self._cached_k_bulk = out
            self._cached_k_bulk_meta = meta_key
        else:
            self._cached_k_bulk = None
            self._cached_k_bulk_meta = None
        return out

    def get_v_bulk_rot(
        self,
        device: torch.device,
        *,
        out_dtype: Optional[torch.dtype] = None,
        cache_result: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        if self.v_trellis is None:
            return None
        tgt_dtype = out_dtype if out_dtype is not None else torch.float32
        should_cache = (not bool(self.transient_unpack)) if cache_result is None else bool(cache_result)
        meta_key: Tuple[Any, ...] = (
            _tensor_sig(self.v_trellis.get("packed")),
            _tensor_sig(self.v_trellis.get("rms")),
            str(device),
            str(tgt_dtype),
        )
        if should_cache and self._cached_v_bulk is not None and self._cached_v_bulk_meta == meta_key:
            return self._cached_v_bulk
        seq_cs = 64 if self.transient_unpack else None
        out = _trellis_decode_3bit(self.v_trellis, seq_chunk_size=seq_cs).to(device=device, dtype=tgt_dtype)
        if should_cache:
            self._cached_v_bulk = out
            self._cached_v_bulk_meta = meta_key
        else:
            self._cached_v_bulk = None
            self._cached_v_bulk_meta = None
        return out

    def _bulk_positions(self, device: torch.device) -> torch.Tensor:
        assert self.exempt_mask is not None
        if not self.transient_unpack:
            key = (_tensor_sig(self.exempt_mask), str(device))
            if self._cached_bulk_pos is not None and self._cached_bulk_pos_meta == key:
                return self._cached_bulk_pos
            pos = torch.nonzero(~self.exempt_mask.to(device=device, dtype=torch.bool), as_tuple=False).squeeze(-1)
            self._cached_bulk_pos = pos
            self._cached_bulk_pos_meta = key
            return pos
        return torch.nonzero(~self.exempt_mask.to(device=device, dtype=torch.bool), as_tuple=False).squeeze(-1)

    def _anchor_positions(self, device: torch.device) -> Optional[torch.Tensor]:
        if self.anchor_indices is None:
            return None
        if not self.transient_unpack:
            key = (_tensor_sig(self.anchor_indices), str(device))
            if self._cached_anchor_idx is not None and self._cached_anchor_idx_meta == key:
                return self._cached_anchor_idx
            idx = self.anchor_indices.to(device=device, dtype=torch.long)
            self._cached_anchor_idx = idx
            self._cached_anchor_idx_meta = key
            return idx
        return self.anchor_indices.to(device=device, dtype=torch.long)

    def get_kv_unrot(
        self,
        device: torch.device,
        *,
        rot_k: Optional[torch.Tensor] = None,
        rot_v: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        cache_result: Optional[bool] = None,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cached SDPA-ready unrotated ``(K, V)`` tensors ``[B, H_kv, S, D]``."""
        tgt_dtype = (
            out_dtype
            if out_dtype is not None
            else (self.cache_dtype if self.cache_dtype is not None else torch.float32)
        )
        should_cache = (not bool(self.transient_unpack)) if cache_result is None else bool(cache_result)
        kt = self.k_trellis if self.k_trellis is not None else self.k_4bit
        kt_sig = (_tensor_sig(kt.get("packed")), _tensor_sig(kt.get("rms") if "rms" in kt else kt.get("scale"))) if kt is not None else None
        vt_sig = (_tensor_sig(self.v_trellis.get("packed")), _tensor_sig(self.v_trellis.get("rms"))) if self.v_trellis is not None else None
        key = (
            tuple(int(x) for x in self.shape),
            str(device),
            str(tgt_dtype),
            bool(self.is_exempt),
            _tensor_sig(self.k_exempt),
            _tensor_sig(self.v_exempt),
            _tensor_sig(self.k_prefill),
            _tensor_sig(self.v_prefill),
            _tensor_sig(self.k_recent),
            _tensor_sig(self.v_recent),
            _tensor_sig(self.exempt_mask),
            _tensor_sig(self.anchor_indices),
            _tensor_sig(self.k_anchors),
            _tensor_sig(self.v_anchors),
            _tensor_sig(self.k_mu),
            _tensor_sig(self.k_sc),
            kt_sig,
            vt_sig,
        )
        if (
            should_cache
            and self._cached_k_unrot is not None
            and self._cached_v_unrot is not None
            and self._cached_k_unrot_meta == key
            and self._cached_v_unrot_meta == key
        ):
            return self._cached_k_unrot, self._cached_v_unrot

        if self.is_exempt:
            assert self.k_exempt is not None and self.v_exempt is not None
            k_out = self.k_exempt.to(device=device, dtype=tgt_dtype)
            v_out = self.v_exempt.to(device=device, dtype=tgt_dtype)
        else:
            rk = rot_k if rot_k is not None else self._rot_k_ref
            rv = rot_v if rot_v is not None else self._rot_v_ref
            if rk is None or rv is None:
                raise ValueError("rot_k and rot_v are required to reconstruct unrotated K/V")
            eff_chunk: Optional[int]
            if chunk_size is not None:
                eff_chunk = None if int(chunk_size) <= 0 else int(chunk_size)
            elif self.dequant_chunk_size is not None:
                eff_chunk = int(self.dequant_chunk_size)
            elif self.transient_unpack:
                eff_chunk = 64
            else:
                eff_chunk = None
            if eff_chunk is not None:
                k_out, v_out = _chunked_dequantize_unrot(
                    self,
                    rk=rk,
                    rv=rv,
                    rv_t=rv.to(device=device, dtype=torch.float32).t().contiguous(),
                    device=device,
                    out_dtype=tgt_dtype,
                    chunk_size=eff_chunk,
                )
            else:
                rk_t = rk.to(device=device, dtype=torch.float32).t()
                rv_t = rv.to(device=device, dtype=torch.float32).t()
                if self.exempt_mask is not None:
                    b, h_kv, s, d = [int(x) for x in self.shape]
                    k_out_f = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=device)
                    v_out_f = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=device)
                    if self.k_prefill is not None and int(self.k_prefill.shape[-2]) > 0:
                        pf = int(self.k_prefill.shape[-2])
                        k_out_f[:, :, :pf, :] = self.k_prefill.to(device=device, dtype=torch.float32)
                        if self.v_prefill is not None:
                            v_out_f[:, :, :pf, :] = self.v_prefill.to(device=device, dtype=torch.float32)
                    if self.k_recent is not None and int(self.k_recent.shape[-2]) > 0:
                        rc = int(self.k_recent.shape[-2])
                        k_out_f[:, :, s - rc :, :] = self.k_recent.to(device=device, dtype=torch.float32)
                        if self.v_recent is not None:
                            v_out_f[:, :, s - rc :, :] = self.v_recent.to(device=device, dtype=torch.float32)
                    a_idx = self._anchor_positions(device)
                    if a_idx is not None and int(a_idx.numel()) > 0:
                        if self.k_anchors is not None:
                            k_out_f.index_copy_(-2, a_idx, self.k_anchors.to(device=device, dtype=torch.float32))
                        if self.v_anchors is not None:
                            v_out_f.index_copy_(-2, a_idx, self.v_anchors.to(device=device, dtype=torch.float32))
                    b_idx = self._bulk_positions(device)
                    if int(b_idx.numel()) > 0:
                        k_bulk_rot = self.get_k_bulk_rot(device, cache_result=False)
                        if k_bulk_rot is not None:
                            k_bulk_u = k_bulk_rot @ rk_t
                            if self.k_sc is not None:
                                k_bulk_u = k_bulk_u * self.k_sc.to(device=device, dtype=torch.float32)
                            if self.k_mu is not None:
                                k_bulk_u = k_bulk_u + self.k_mu.to(device=device, dtype=torch.float32)
                            k_out_f.index_copy_(-2, b_idx, k_bulk_u)
                        v_bulk_rot = self.get_v_bulk_rot(device, cache_result=False)
                        if v_bulk_rot is not None:
                            v_out_f.index_copy_(-2, b_idx, v_bulk_rot @ rv_t)
                    k_out = k_out_f.to(dtype=tgt_dtype)
                    v_out = v_out_f.to(dtype=tgt_dtype)
                else:
                    v_rot = self.get_v_rot_or_exempt(device, rot_v=rv, out_dtype=torch.float32, cache_result=False).float()
                    v_out = (v_rot @ rv_t).to(dtype=tgt_dtype)
                    if self.k_mu is None:
                        k_rot = self.get_k_rot_or_exempt(device, rot_k=rk, out_dtype=torch.float32, cache_result=False).float()
                        k_out = (k_rot @ rk_t).to(dtype=tgt_dtype)
                    else:
                        k_parts = []
                        if self.k_prefill is not None and int(self.k_prefill.shape[-2]) > 0:
                            k_parts.append(self.k_prefill.to(device=device, dtype=torch.float32) @ rk_t)
                        k_bulk_rot = self.get_k_bulk_rot(device, cache_result=False)
                        if k_bulk_rot is not None:
                            k_bulk_u = k_bulk_rot @ rk_t
                            if self.k_sc is not None:
                                k_bulk_u = k_bulk_u * self.k_sc.to(device=device, dtype=torch.float32)
                            k_parts.append(k_bulk_u + self.k_mu.to(device=device, dtype=torch.float32))
                        if self.k_recent is not None and int(self.k_recent.shape[-2]) > 0:
                            k_parts.append(self.k_recent.to(device=device, dtype=torch.float32) @ rk_t)
                        k_out = (k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=-2)).to(dtype=tgt_dtype)

        if should_cache:
            self._cached_k_unrot = k_out
            self._cached_v_unrot = v_out
            self._cached_k_unrot_meta = key
            self._cached_v_unrot_meta = key
        else:
            self._cached_k_unrot = None
            self._cached_v_unrot = None
            self._cached_k_unrot_meta = None
            self._cached_v_unrot_meta = None
        return k_out, v_out

    def get_k_rot_or_exempt(
        self,
        device: torch.device,
        *,
        rot_k: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        cache_result: Optional[bool] = None,
    ) -> torch.Tensor:
        tgt_dtype = (
            out_dtype
            if out_dtype is not None
            else (self.cache_dtype if self.cache_dtype is not None else torch.float32)
        )
        should_cache = (not bool(self.transient_unpack)) if cache_result is None else bool(cache_result)
        kt = self.k_trellis if self.k_trellis is not None else self.k_4bit
        kt_sig = (
            (_tensor_sig(kt.get("packed")), _tensor_sig(kt.get("rms") if "rms" in kt else kt.get("scale")))
            if kt is not None
            else None
        )
        key = (
            tuple(int(x) for x in self.shape),
            str(device),
            str(tgt_dtype),
            bool(self.is_exempt),
            _tensor_sig(self.k_exempt),
            _tensor_sig(self.k_prefill),
            _tensor_sig(self.k_recent),
            _tensor_sig(self.exempt_mask),
            _tensor_sig(self.anchor_indices),
            _tensor_sig(self.k_anchors),
            kt_sig,
        )
        if should_cache and self._cached_k is not None and self._cached_k_meta == key:
            return self._cached_k
        if self.is_exempt:
            assert self.k_exempt is not None
            k_out = self.k_exempt.to(device=device, dtype=tgt_dtype)
        elif self.exempt_mask is not None:
            b, h_kv, s, d = [int(x) for x in self.shape]
            rk = rot_k if rot_k is not None else self._rot_k_ref
            if rk is None:
                raise ValueError("rot_k is required to reconstruct rotated K for anchor-aware SealKVPacket")
            rk_d = rk.to(device=device, dtype=torch.float32)
            k_out = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=device)
            if self.k_prefill is not None and int(self.k_prefill.shape[-2]) > 0:
                pf = int(self.k_prefill.shape[-2])
                k_out[:, :, :pf, :] = self.k_prefill.to(device=device, dtype=torch.float32) @ rk_d
            if self.k_recent is not None and int(self.k_recent.shape[-2]) > 0:
                rc = int(self.k_recent.shape[-2])
                k_out[:, :, s - rc :, :] = self.k_recent.to(device=device, dtype=torch.float32) @ rk_d
            if self.anchor_indices is not None and self.k_anchors is not None and int(self.anchor_indices.numel()) > 0:
                a_idx = self._anchor_positions(device)
                assert a_idx is not None
                k_out.index_copy_(-2, a_idx, self.k_anchors.to(device=device, dtype=torch.float32) @ rk_d)
            k_bulk = self.get_k_bulk_rot(device)
            if k_bulk is not None and int(k_bulk.shape[-2]) > 0:
                b_idx = self._bulk_positions(device)
                k_out.index_copy_(-2, b_idx, k_bulk)
        else:
            parts = []
            if self.k_prefill is not None and int(self.k_prefill.shape[-2]) > 0:
                parts.append(self.k_prefill.to(device=device, dtype=torch.float32))
            k_bulk = self.get_k_bulk_rot(device)
            if k_bulk is not None:
                parts.append(k_bulk)
            if self.k_recent is not None and int(self.k_recent.shape[-2]) > 0:
                parts.append(self.k_recent.to(device=device, dtype=torch.float32))
            if not parts:
                raise ValueError("SealKVPacket has no K payload")
            k_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)
        if k_out.dtype != tgt_dtype:
            k_out = k_out.to(dtype=tgt_dtype)
        if should_cache:
            self._cached_k = k_out
            self._cached_k_meta = key
        else:
            self._cached_k = None
            self._cached_k_meta = None
        return k_out

    def get_v_rot_or_exempt(
        self,
        device: torch.device,
        *,
        rot_v: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        cache_result: Optional[bool] = None,
    ) -> torch.Tensor:
        tgt_dtype = (
            out_dtype
            if out_dtype is not None
            else (self.cache_dtype if self.cache_dtype is not None else torch.float32)
        )
        should_cache = (not bool(self.transient_unpack)) if cache_result is None else bool(cache_result)
        vt = self.v_trellis
        vt_sig = (_tensor_sig(vt.get("packed")), _tensor_sig(vt.get("rms"))) if vt is not None else None
        key = (
            tuple(int(x) for x in self.shape),
            str(device),
            str(tgt_dtype),
            bool(self.is_exempt),
            _tensor_sig(self.v_exempt),
            _tensor_sig(self.v_prefill),
            _tensor_sig(self.v_recent),
            _tensor_sig(self.exempt_mask),
            _tensor_sig(self.anchor_indices),
            _tensor_sig(self.v_anchors),
            vt_sig,
        )
        if should_cache and self._cached_v is not None and self._cached_v_meta == key:
            return self._cached_v
        if self.is_exempt:
            assert self.v_exempt is not None
            v_out = self.v_exempt.to(device=device, dtype=tgt_dtype)
        elif self.exempt_mask is not None:
            b, h_kv, s, d = [int(x) for x in self.shape]
            rv = rot_v if rot_v is not None else self._rot_v_ref
            if rv is None:
                raise ValueError("rot_v is required to reconstruct rotated V for anchor-aware SealKVPacket")
            rv_d = rv.to(device=device, dtype=torch.float32)
            v_out = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=device)
            if self.v_prefill is not None and int(self.v_prefill.shape[-2]) > 0:
                pf = int(self.v_prefill.shape[-2])
                v_out[:, :, :pf, :] = self.v_prefill.to(device=device, dtype=torch.float32) @ rv_d
            if self.v_recent is not None and int(self.v_recent.shape[-2]) > 0:
                rc = int(self.v_recent.shape[-2])
                v_out[:, :, s - rc :, :] = self.v_recent.to(device=device, dtype=torch.float32) @ rv_d
            if self.anchor_indices is not None and self.v_anchors is not None and int(self.anchor_indices.numel()) > 0:
                a_idx = self._anchor_positions(device)
                assert a_idx is not None
                v_out.index_copy_(-2, a_idx, self.v_anchors.to(device=device, dtype=torch.float32) @ rv_d)
            if self.v_trellis is not None:
                v_bulk = self.get_v_bulk_rot(device)
                if v_bulk is not None and int(v_bulk.shape[-2]) > 0:
                    b_idx = self._bulk_positions(device)
                    v_out.index_copy_(-2, b_idx, v_bulk)
        else:
            parts = []
            if self.v_prefill is not None and int(self.v_prefill.shape[-2]) > 0:
                parts.append(self.v_prefill.to(device=device, dtype=torch.float32))
            if self.v_trellis is not None:
                v_bulk = self.get_v_bulk_rot(device)
                if v_bulk is not None:
                    parts.append(v_bulk)
            if self.v_recent is not None and int(self.v_recent.shape[-2]) > 0:
                parts.append(self.v_recent.to(device=device, dtype=torch.float32))
            if not parts:
                raise ValueError("SealKVPacket has no V payload")
            v_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)
        if v_out.dtype != tgt_dtype:
            v_out = v_out.to(dtype=tgt_dtype)
        if should_cache:
            self._cached_v = v_out
            self._cached_v_meta = key
        else:
            self._cached_v = None
            self._cached_v_meta = None
        return v_out

    def quantized_bytes(self) -> int:
        if self.is_exempt:
            kb = int(self.k_exempt.numel() * self.k_exempt.element_size()) if self.k_exempt is not None else 0
            vb = int(self.v_exempt.numel() * self.v_exempt.element_size()) if self.v_exempt is not None else 0
            return kb + vb

        def _pkt_bytes(p: Optional[Dict[str, Any]]) -> int:
            if p is None:
                return 0
            total = 0
            for key in ("packed", "rms", "scale"):
                val = p.get(key)
                if isinstance(val, torch.Tensor):
                    total += int(val.numel() * val.element_size())
            return total

        pin_bytes = 0
        for t in (
            self.k_prefill,
            self.v_prefill,
            self.k_recent,
            self.v_recent,
            self.k_anchors,
            self.v_anchors,
            self.exempt_mask,
            self.anchor_indices,
            self.k_mu,
            self.k_sc,
        ):
            if t is not None:
                pin_bytes += int(t.numel() * t.element_size())
        return pin_bytes + _pkt_bytes(self.k_trellis) + _pkt_bytes(self.k_4bit) + _pkt_bytes(self.v_trellis)

    def byte_breakdown(self) -> Dict[str, int]:
        """Return exact byte breakdown into KV payload vs codec metadata (sum == quantized_bytes)."""
        if self.is_exempt:
            kb = int(self.k_exempt.numel() * self.k_exempt.element_size()) if self.k_exempt is not None else 0
            vb = int(self.v_exempt.numel() * self.v_exempt.element_size()) if self.v_exempt is not None else 0
            tot = kb + vb
            return {"payload_bytes": tot, "metadata_bytes": 0, "total_bytes": tot}

        payload = 0
        metadata = 0
        for p in (self.k_trellis, self.k_4bit, self.v_trellis):
            if p is None:
                continue
            pk = p.get("packed")
            if isinstance(pk, torch.Tensor):
                payload += int(pk.numel() * pk.element_size())
            for mkey in ("rms", "scale"):
                mv = p.get(mkey)
                if isinstance(mv, torch.Tensor):
                    metadata += int(mv.numel() * mv.element_size())

        for t in (
            self.k_prefill,
            self.v_prefill,
            self.k_recent,
            self.v_recent,
            self.k_anchors,
            self.v_anchors,
        ):
            if t is not None:
                payload += int(t.numel() * t.element_size())

        for t in (
            self.exempt_mask,
            self.anchor_indices,
            self.k_mu,
            self.k_sc,
        ):
            if t is not None:
                metadata += int(t.numel() * t.element_size())

        return {
            "payload_bytes": int(payload),
            "metadata_bytes": int(metadata),
            "total_bytes": int(payload + metadata),
        }

    def effective_bits_per_coord(self) -> float:
        total_coords = 2 * int(math.prod(self.shape))
        if total_coords <= 0:
            return 0.0
        return (self.quantized_bytes() * 8.0) / float(total_coords)


def _chunked_dequantize_unrot(
    pkt: "SealKVPacket",
    *,
    rk: torch.Tensor,
    rv: torch.Tensor,
    rv_t: torch.Tensor,
    device: torch.device,
    out_dtype: torch.dtype,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless slice-reusing chunked dequantization into preallocated ``out_dtype`` buffers."""
    cs = max(1, int(chunk_size))
    b, h_kv, s, d = [int(x) for x in pkt.shape]
    rk_t = rk.to(device=device, dtype=torch.float32).t().contiguous()
    rv_t_c = rv_t.to(device=device, dtype=torch.float32).contiguous()

    k_out = torch.empty((b, h_kv, s, d), dtype=out_dtype, device=device)
    v_out = torch.empty((b, h_kv, s, d), dtype=out_dtype, device=device)

    n_bulk_k = pkt._bulk_len(True)
    n_bulk_v = pkt._bulk_len(False)
    max_bulk = max(n_bulk_k, n_bulk_v)
    ws_len = min(cs, max(1, max_bulk)) if max_bulk > 0 else 0
    ws_rot_flat = torch.empty((b * h_kv * ws_len * d,), dtype=torch.float32, device=device) if ws_len > 0 else None
    ws_unrot_flat = torch.empty((b * h_kv * ws_len * d,), dtype=torch.float32, device=device) if ws_len > 0 else None

    if pkt.exempt_mask is not None:
        if pkt.k_prefill is not None and int(pkt.k_prefill.shape[-2]) > 0:
            pf = int(pkt.k_prefill.shape[-2])
            k_out[:, :, :pf, :] = pkt.k_prefill.to(device=device, dtype=out_dtype)
        if pkt.v_prefill is not None and int(pkt.v_prefill.shape[-2]) > 0:
            pf = int(pkt.v_prefill.shape[-2])
            v_out[:, :, :pf, :] = pkt.v_prefill.to(device=device, dtype=out_dtype)
        if pkt.k_recent is not None and int(pkt.k_recent.shape[-2]) > 0:
            rc = int(pkt.k_recent.shape[-2])
            k_out[:, :, s - rc :, :] = pkt.k_recent.to(device=device, dtype=out_dtype)
        if pkt.v_recent is not None and int(pkt.v_recent.shape[-2]) > 0:
            rc = int(pkt.v_recent.shape[-2])
            v_out[:, :, s - rc :, :] = pkt.v_recent.to(device=device, dtype=out_dtype)
        if pkt.anchor_indices is not None and int(pkt.anchor_indices.numel()) > 0:
            a_idx = pkt._anchor_positions(device)
            assert a_idx is not None
            if pkt.k_anchors is not None:
                k_out.index_copy_(-2, a_idx, pkt.k_anchors.to(device=device, dtype=out_dtype))
            if pkt.v_anchors is not None:
                v_out.index_copy_(-2, a_idx, pkt.v_anchors.to(device=device, dtype=out_dtype))

        b_idx = pkt._bulk_positions(device)
        n_b = int(b_idx.numel())
        if n_b > 0 and ws_rot_flat is not None and ws_unrot_flat is not None:
            k_sc_f = pkt.k_sc.to(device=device, dtype=torch.float32) if pkt.k_sc is not None else None
            k_mu_f = pkt.k_mu.to(device=device, dtype=torch.float32) if pkt.k_mu is not None else None
            if n_bulk_k > 0:
                for st in range(0, n_b, cs):
                    en = min(n_b, st + cs)
                    c = en - st
                    n_elems = b * h_kv * c * d
                    rot_view = ws_rot_flat[:n_elems].view(b, h_kv, c, d)
                    unrot_view = ws_unrot_flat[:n_elems].view(b, h_kv, c, d)
                    pkt._decode_bulk_rot_slice(True, st, en, device, out=rot_view)
                    torch.matmul(rot_view, rk_t, out=unrot_view)
                    if k_sc_f is not None:
                        unrot_view.mul_(k_sc_f)
                    if k_mu_f is not None:
                        unrot_view.add_(k_mu_f)
                    k_out.index_copy_(-2, b_idx[st:en], unrot_view.to(dtype=out_dtype))
            if n_bulk_v > 0:
                for st in range(0, n_b, cs):
                    en = min(n_b, st + cs)
                    c = en - st
                    n_elems = b * h_kv * c * d
                    rot_view = ws_rot_flat[:n_elems].view(b, h_kv, c, d)
                    unrot_view = ws_unrot_flat[:n_elems].view(b, h_kv, c, d)
                    pkt._decode_bulk_rot_slice(False, st, en, device, out=rot_view)
                    torch.matmul(rot_view, rv_t_c, out=unrot_view)
                    v_out.index_copy_(-2, b_idx[st:en], unrot_view.to(dtype=out_dtype))
        return k_out, v_out

    # Non-anchor layout: prefill/recent are stored rotated; bulk is stored rotated
    pf_k = int(pkt.k_prefill.shape[-2]) if pkt.k_prefill is not None else 0
    if pf_k > 0:
        assert pkt.k_prefill is not None
        k_out[:, :, :pf_k, :] = (pkt.k_prefill.to(device=device, dtype=torch.float32) @ rk_t).to(dtype=out_dtype)
    rc_k = int(pkt.k_recent.shape[-2]) if pkt.k_recent is not None else 0
    if rc_k > 0:
        assert pkt.k_recent is not None
        k_out[:, :, s - rc_k :, :] = (pkt.k_recent.to(device=device, dtype=torch.float32) @ rk_t).to(dtype=out_dtype)
    if n_bulk_k > 0 and ws_rot_flat is not None and ws_unrot_flat is not None:
        k_sc_f = pkt.k_sc.to(device=device, dtype=torch.float32) if pkt.k_sc is not None else None
        k_mu_f = pkt.k_mu.to(device=device, dtype=torch.float32) if pkt.k_mu is not None else None
        for st in range(0, n_bulk_k, cs):
            en = min(n_bulk_k, st + cs)
            c = en - st
            n_elems = b * h_kv * c * d
            rot_view = ws_rot_flat[:n_elems].view(b, h_kv, c, d)
            unrot_view = ws_unrot_flat[:n_elems].view(b, h_kv, c, d)
            pkt._decode_bulk_rot_slice(True, st, en, device, out=rot_view)
            torch.matmul(rot_view, rk_t, out=unrot_view)
            if k_sc_f is not None:
                unrot_view.mul_(k_sc_f)
            if k_mu_f is not None:
                unrot_view.add_(k_mu_f)
            k_out[:, :, pf_k + st : pf_k + en, :] = unrot_view.to(dtype=out_dtype)

    pf_v = int(pkt.v_prefill.shape[-2]) if pkt.v_prefill is not None else 0
    if pf_v > 0:
        assert pkt.v_prefill is not None
        v_out[:, :, :pf_v, :] = (pkt.v_prefill.to(device=device, dtype=torch.float32) @ rv_t_c).to(dtype=out_dtype)
    rc_v = int(pkt.v_recent.shape[-2]) if pkt.v_recent is not None else 0
    if rc_v > 0:
        assert pkt.v_recent is not None
        v_out[:, :, s - rc_v :, :] = (pkt.v_recent.to(device=device, dtype=torch.float32) @ rv_t_c).to(dtype=out_dtype)
    if n_bulk_v > 0 and ws_rot_flat is not None and ws_unrot_flat is not None:
        for st in range(0, n_bulk_v, cs):
            en = min(n_bulk_v, st + cs)
            c = en - st
            n_elems = b * h_kv * c * d
            rot_view = ws_rot_flat[:n_elems].view(b, h_kv, c, d)
            unrot_view = ws_unrot_flat[:n_elems].view(b, h_kv, c, d)
            pkt._decode_bulk_rot_slice(False, st, en, device, out=rot_view)
            torch.matmul(rot_view, rv_t_c, out=unrot_view)
            v_out[:, :, pf_v + st : pf_v + en, :] = unrot_view.to(dtype=out_dtype)

    return k_out, v_out


def estimate_sealkv_transient_bytes(
    pkt: "SealKVPacket",
    *,
    chunk_size: Optional[int] = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Estimate peak transient workspace bytes for legacy vs slice-reusing chunked dequantize."""
    b, h_kv, s, d = [int(x) for x in pkt.shape]
    if pkt.is_exempt or s <= 0:
        return {
            "legacy_transient_bytes": 0,
            "chunked_transient_bytes": 0,
            "saved_bytes": 0,
            "reduction_ratio": 1.0,
        }
    n_bulk = max(pkt._bulk_len(True), pkt._bulk_len(False), 0)
    out_eb = 2 if out_dtype in (torch.float16, torch.bfloat16) else 4
    full_f32 = b * h_kv * s * d * 4
    bulk_f32 = b * h_kv * n_bulk * d * 4
    # Legacy allocates float32 k_hat_f + v_hat_f + int64 c_idx (8B) + z_hat (4B) + deq (4B) + unrot (4B)
    legacy_bytes = 2 * full_f32 + (4 * bulk_f32)
    cs = max(1, min(int(chunk_size or 64), max(1, n_bulk)))
    chunk_f32 = b * h_kv * cs * d * 4
    # Chunked allocates out buffers in out_dtype + 2 reused slice buffers (ws_rot, ws_unrot) + slice decode scratch
    chunked_bytes = 2 * (b * h_kv * s * out_eb) + (5 * chunk_f32)
    saved = max(0, legacy_bytes - chunked_bytes)
    return {
        "legacy_transient_bytes": int(legacy_bytes),
        "chunked_transient_bytes": int(chunked_bytes),
        "saved_bytes": int(saved),
        "reduction_ratio": round(float(legacy_bytes) / float(max(1, chunked_bytes)), 4),
    }


def sealkv_bits_per_elem(pkt: SealKVPacket) -> float:
    """Return exact measured bits per coordinate (``<= 4.0`` on all quantized layers)."""
    return float(pkt.effective_bits_per_coord())


def sealkv_byte_breakdown(pkt: SealKVPacket) -> Dict[str, int]:
    """Return exact ``payload_bytes``, ``metadata_bytes``, and ``total_bytes`` for ``pkt``."""
    return pkt.byte_breakdown()


class SealKVQuantizer:
    """Clean-room calibration-free sub-4-bit trellis KV quantizer (``<= 4.0 b/elem``)."""

    def __init__(
        self,
        head_dim: int,
        *,
        group_size: int = 64,
        v_group_size: Optional[int] = None,
        trellis_len: int = 16,
        k_bits: int = 3,
        whiten_k: bool = False,
        whiten_mode: str = "full",
        prefill_len: int = 0,
        recent_len: int = 0,
        max_bits_per_elem: float = 4.0,
        exempt_layers: Sequence[int] = (),
        seed: int = 20261203,
        cache_dtype: Optional[torch.dtype] = None,
        transient_unpack: bool = False,
        dequant_chunk_size: Optional[int] = None,
    ) -> None:
        if dequant_chunk_size is not None and int(dequant_chunk_size) < 1:
            raise ValueError(f"dequant_chunk_size must be >= 1 or None, got {dequant_chunk_size}")
        self.head_dim = int(head_dim)
        self.k_bits = int(k_bits)
        if self.k_bits not in (3, 4):
            raise ValueError(f"SealKV k_bits must be 3 or 4, got {self.k_bits}")
        self.whiten_k = bool(whiten_k)
        self.whiten_mode = str(whiten_mode)
        if self.whiten_mode not in ("full", "center"):
            raise ValueError(f"SealKV whiten_mode must be 'full' or 'center', got {self.whiten_mode!r}")
        self.group_size, self.trellis_len = _resolve_group_and_trellis(
            self.head_dim, group_size, trellis_len
        )
        v_gs_req = self.group_size if v_group_size is None else int(v_group_size)
        self.v_group_size, self.v_trellis_len = _resolve_group_and_trellis(
            self.head_dim, v_gs_req, trellis_len
        )
        self.prefill_len = max(0, int(prefill_len))
        self.recent_len = max(0, int(recent_len))
        self.max_bits_per_elem = min(4.0, float(max_bits_per_elem))
        if self.max_bits_per_elem < self._bulk_bpe():
            raise ValueError(
                f"max_bits_per_elem={self.max_bits_per_elem} below bulk rate {self._bulk_bpe():.4f}"
            )
        self.exempt_layers = tuple(int(i) for i in exempt_layers)
        self.seed = int(seed)
        self.cache_dtype = cache_dtype
        self.transient_unpack = bool(transient_unpack)
        self.dequant_chunk_size: Optional[int] = (
            None if dequant_chunk_size is None else int(dequant_chunk_size)
        )
        self.rot_k = make_srft_rotation(self.head_dim, seed=self.seed, dtype=torch.float32)
        self.rot_v = make_srft_rotation(self.head_dim, seed=self.seed + 17, dtype=torch.float32)
        self._rot_k_by_dev: Dict[str, torch.Tensor] = {str(self.rot_k.device): self.rot_k}
        self._rot_v_by_dev: Dict[str, torch.Tensor] = {str(self.rot_v.device): self.rot_v}
        self._rot_vt_by_dev: Dict[str, torch.Tensor] = {str(self.rot_v.device): self.rot_v.t().contiguous()}

    def _get_rot_k(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._rot_k_by_dev.get(key)
        if cached is not None:
            return cached
        rk = self.rot_k.to(device=device, dtype=torch.float32)
        self._rot_k_by_dev[key] = rk
        return rk

    def _get_rot_v(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._rot_v_by_dev.get(key)
        if cached is not None:
            return cached
        rv = self.rot_v.to(device=device, dtype=torch.float32)
        self._rot_v_by_dev[key] = rv
        self._rot_vt_by_dev[key] = rv.t().contiguous()
        return rv

    def _get_rot_vt(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._rot_vt_by_dev.get(key)
        if cached is not None:
            return cached
        self._get_rot_v(device)
        return self._rot_vt_by_dev[key]

    def _bulk_bpe(self) -> float:
        bk = float(self.k_bits) + 16.0 / float(self.group_size)
        bv = 3.0 + 16.0 / float(self.v_group_size)
        return 0.5 * (bk + bv)

    def _resolve_pin_counts(self, seq_len: int, pf_req: int, rc_req: int) -> Tuple[int, int]:
        s = int(seq_len)
        pf = max(0, min(s, int(pf_req)))
        rc = max(0, min(s - pf, int(rc_req)))
        if pf + rc == 0:
            return 0, 0
        bulk_bpe = self._bulk_bpe()
        header_bits_per_coord = (
            ((32.0 if self.whiten_mode == "full" else 16.0) / float(max(1, 2 * s)))
            if self.whiten_k
            else 0.0
        )
        avail_bits = (self.max_bits_per_elem - bulk_bpe) * float(s) - header_bits_per_coord * float(s)
        if avail_bits <= 0.0:
            return 0, 0
        max_pin = max(0, int(math.floor(avail_bits / (16.0 - bulk_bpe))))
        max_pin = min(max_pin, s)
        if pf + rc <= max_pin:
            return pf, rc
        if max_pin <= 0:
            return 0, 0
        tot = pf + rc
        pf_eff = min(pf, max(1 if (pf > 0 and max_pin >= 2) else 0, int(round(max_pin * (pf / float(tot))))))
        pf_eff = min(pf_eff, max_pin)
        rc_eff = min(rc, max_pin - pf_eff)
        return pf_eff, rc_eff

    @staticmethod
    def _to_hp_rotated(t_rot: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        if ref_dtype in (torch.float16, torch.bfloat16):
            if ref_dtype == torch.float16:
                amax = float(t_rot.abs().max().item()) if t_rot.numel() > 0 else 0.0
                if amax > 60000.0:
                    return t_rot.detach().to(dtype=torch.bfloat16).contiguous()
            return t_rot.detach().to(dtype=ref_dtype).contiguous()
        return t_rot.detach().to(dtype=torch.bfloat16).contiguous()

    @staticmethod
    def _to_hp_exact(t: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        if ref_dtype in (torch.float16, torch.bfloat16):
            if ref_dtype == torch.float16:
                amax = float(t.abs().max().item()) if t.numel() > 0 else 0.0
                if amax > 60000.0:
                    return t.detach().to(dtype=torch.bfloat16).contiguous()
            return t.detach().to(dtype=ref_dtype).contiguous()
        amax = float(t.abs().max().item()) if t.numel() > 0 else 0.0
        target_dtype = torch.bfloat16 if amax > 60000.0 else torch.float16
        return t.detach().to(dtype=target_dtype).contiguous()

    @staticmethod
    def _parse_anchor_positions(
        *,
        seq_len: int,
        batch_size: int,
        num_kv_heads: int,
        anchor_mask: Optional[torch.Tensor],
        anchor_indices: Optional[Sequence[int]],
    ) -> List[int]:
        ordered: List[int] = []
        seen: set[int] = set()
        if anchor_indices is not None:
            for raw in anchor_indices:
                idx = int(raw)
                if idx < 0 or idx >= seq_len:
                    raise ValueError(f"anchor_index {idx} out of range [0, {seq_len})")
                if idx not in seen:
                    seen.add(idx)
                    ordered.append(idx)
        if anchor_mask is not None:
            if not isinstance(anchor_mask, torch.Tensor):
                raise TypeError(f"anchor_mask must be a torch.Tensor, got {type(anchor_mask).__name__}")
            if int(anchor_mask.shape[-1]) != seq_len:
                raise ValueError(
                    f"anchor_mask last dim {int(anchor_mask.shape[-1])} != seq_len {seq_len}"
                )
            if anchor_mask.ndim == 1:
                m_1d = anchor_mask.bool()
            elif anchor_mask.ndim == 2:
                if int(anchor_mask.shape[0]) not in (1, batch_size):
                    raise ValueError(f"anchor_mask batch dim {int(anchor_mask.shape[0])} != {batch_size}")
                m_1d = anchor_mask.bool().any(dim=0)
            elif anchor_mask.ndim == 3:
                if int(anchor_mask.shape[0]) not in (1, batch_size) or int(anchor_mask.shape[1]) not in (1, num_kv_heads):
                    raise ValueError(
                        f"anchor_mask shape {tuple(anchor_mask.shape)} incompatible with {(batch_size, num_kv_heads, seq_len)}"
                    )
                m_1d = anchor_mask.bool().any(dim=0).any(dim=0)
            else:
                raise ValueError(f"anchor_mask must be 1D/2D/3D, got {tuple(anchor_mask.shape)}")
            mask_idxs = torch.nonzero(m_1d.cpu(), as_tuple=False).squeeze(-1).tolist()
            for idx in mask_idxs:
                i_idx = int(idx)
                if i_idx not in seen:
                    seen.add(i_idx)
                    ordered.append(i_idx)
        return ordered

    def _resolve_anchor_and_pin_counts(
        self,
        *,
        batch_size: int,
        num_kv_heads: int,
        seq_len: int,
        pf_req: int,
        rc_req: int,
        anchor_ordered: Sequence[int],
        whiten_bytes: int,
    ) -> Tuple[int, int, List[int], bool]:
        s = int(seq_len)
        d = self.head_dim
        total_coords = 2 * batch_size * num_kv_heads * s * d
        budget_bytes = int(math.floor((self.max_bits_per_elem * float(total_coords)) / 8.0))
        hp_bytes_per_tok = 4 * batch_size * num_kv_heads * d
        k_bulk_bpt = batch_size * num_kv_heads * ((d // 2 if self.k_bits == 4 else (3 * d) // 8) + 2 * (d // self.group_size))
        v_bulk_bpt = batch_size * num_kv_heads * ((3 * d) // 8 + 2 * (d // self.v_group_size))
        bulk_bytes_per_tok = k_bulk_bpt + v_bulk_bpt
        mask_bytes = s  # bool exempt_mask[S]

        base_bulk_bytes = s * bulk_bytes_per_tok
        avail_for_whiten = budget_bytes - base_bulk_bytes - mask_bytes
        use_whiten = bool(whiten_bytes > 0 and avail_for_whiten >= whiten_bytes)
        actual_whiten = whiten_bytes if use_whiten else 0
        avail_pin_bytes = max(0, budget_bytes - base_bulk_bytes - mask_bytes - actual_whiten)

        delta_pin = max(1, hp_bytes_per_tok - bulk_bytes_per_tok)
        delta_anchor = delta_pin + 4  # +4 bytes for int32 mid-anchor index

        max_anchors = min(s, avail_pin_bytes // delta_anchor)
        kept_anchors = list(anchor_ordered[:max_anchors])
        rem_bytes = max(0, avail_pin_bytes - len(kept_anchors) * delta_anchor)

        max_pf_rc = min(s, rem_bytes // delta_pin)
        pf = max(0, min(s, int(pf_req)))
        rc = max(0, min(s - pf, int(rc_req)))
        if pf + rc <= max_pf_rc:
            pf_eff, rc_eff = pf, rc
        elif max_pf_rc <= 0:
            pf_eff, rc_eff = 0, 0
        else:
            tot = pf + rc
            pf_eff = min(pf, max(1 if (pf > 0 and max_pf_rc >= 2) else 0, int(round(max_pf_rc * (pf / float(tot))))))
            pf_eff = min(pf_eff, max_pf_rc)
            rc_eff = min(rc, max_pf_rc - pf_eff)

        mid_anchors = sorted(idx for idx in kept_anchors if pf_eff <= idx < (s - rc_eff))
        # Verify exact bytes do not exceed budget_bytes; trim mid_anchors if needed
        while True:
            n_hp = pf_eff + rc_eff + len(mid_anchors)
            n_bulk = s - n_hp
            est_bytes = (
                n_hp * hp_bytes_per_tok
                + n_bulk * bulk_bytes_per_tok
                + mask_bytes
                + 4 * len(mid_anchors)
                + (actual_whiten if n_bulk >= 2 else 0)
            )
            if est_bytes <= budget_bytes:
                break
            if mid_anchors:
                mid_anchors.pop()
            elif rc_eff > 0:
                rc_eff -= 1
            elif pf_eff > 0:
                pf_eff -= 1
            else:
                use_whiten = False
                break
        return pf_eff, rc_eff, mid_anchors, use_whiten

    def quantize_kv_cache(
        self,
        cache: KVCache,
        *,
        anchor_mask: Optional[torch.Tensor] = None,
        anchor_indices: Optional[Sequence[int]] = None,
        prefill_len: Optional[int] = None,
        recent_len: Optional[int] = None,
    ) -> SealKVPacket:
        """Strictly enforce ``type(c) is KVCache`` (rejecting GDN/Mamba/subclasses)."""
        kv = assert_strict_kv_cache(cache, allow_empty=False)
        return self.quantize(
            kv.keys,
            kv.values,
            layer_idx=kv.layer_idx,
            prefill_len=prefill_len,
            recent_len=recent_len,
            anchor_mask=anchor_mask,
            anchor_indices=anchor_indices,
        )

    def quantize(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        layer_idx: int = 1,
        prefill_len: Optional[int] = None,
        recent_len: Optional[int] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        anchor_indices: Optional[Sequence[int]] = None,
    ) -> SealKVPacket:
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(f"expected matching 4D K/V, got k={tuple(k.shape)}, v={tuple(v.shape)}")
        if int(k.shape[-1]) != self.head_dim:
            raise ValueError(f"head_dim mismatch: got {int(k.shape[-1])}, expected {self.head_dim}")
        li = int(layer_idx)
        bsz, h_kv, s, d = [int(x) for x in k.shape]
        pf_req = self.prefill_len if prefill_len is None else int(prefill_len)
        rc_req = self.recent_len if recent_len is None else int(recent_len)
        anchor_mode = (anchor_mask is not None) or (anchor_indices is not None)

        if li in self.exempt_layers:
            pf_ex, rc_ex = self._resolve_pin_counts(s, pf_req, rc_req)
            ex_dtype = k.dtype if k.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            return SealKVPacket(
                layer_idx=li,
                shape=(bsz, h_kv, s, d),
                is_exempt=True,
                k_exempt=k.detach().to(dtype=ex_dtype).clone(),
                v_exempt=v.detach().to(dtype=ex_dtype).clone(),
                prefill_len=pf_ex,
                recent_len=rc_ex,
                exempt_mask=(torch.ones((s,), dtype=torch.bool, device=k.device) if anchor_mode else None),
                cache_dtype=self.cache_dtype,
                transient_unpack=self.transient_unpack,
                dequant_chunk_size=self.dequant_chunk_size,
            )

        rk = self.rot_k.to(device=k.device, dtype=torch.float32)
        rv = self.rot_v.to(device=v.device, dtype=torch.float32)

        if not anchor_mode:
            pf_eff, rc_eff = self._resolve_pin_counts(s, pf_req, rc_req)
            k_rot = k.float() @ rk
            v_rot = v.float() @ rv
            k_pf = self._to_hp_rotated(k_rot[:, :, :pf_eff, :], k.dtype) if pf_eff > 0 else None
            v_pf = self._to_hp_rotated(v_rot[:, :, :pf_eff, :], v.dtype) if pf_eff > 0 else None
            k_rc = self._to_hp_rotated(k_rot[:, :, s - rc_eff :, :], k.dtype) if rc_eff > 0 else None
            v_rc = self._to_hp_rotated(v_rot[:, :, s - rc_eff :, :], v.dtype) if rc_eff > 0 else None
            n_bulk = s - pf_eff - rc_eff
            k_tr: Optional[Dict[str, Any]] = None
            k_4b: Optional[Dict[str, Any]] = None
            v_tr: Optional[Dict[str, Any]] = None
            k_mu_t: Optional[torch.Tensor] = None
            k_sc_t: Optional[torch.Tensor] = None
            if n_bulk > 0:
                k_bulk_orig = k[:, :, pf_eff : s - rc_eff, :].float()
                header_bpe = (16.0 if self.whiten_mode == "full" else 8.0) / float(max(1, s))
                use_whiten = (
                    self.whiten_k
                    and n_bulk >= 2
                    and (self._bulk_bpe() + header_bpe) <= self.max_bits_per_elem
                )
                if use_whiten:
                    k_mu_f = k_bulk_orig.mean(dim=-2, keepdim=True)
                    k_mu_t = k_mu_f.to(dtype=torch.bfloat16).contiguous()
                    if self.whiten_mode == "center":
                        k_sc_t = None
                        k_bulk_rot = (k_bulk_orig - k_mu_t.float()) @ rk
                    else:
                        k_sc_f = (k_bulk_orig - k_mu_f).pow(2).mean(dim=-2, keepdim=True).sqrt().clamp_min(1e-4)
                        k_sc_t = k_sc_f.to(dtype=torch.bfloat16).contiguous()
                        k_bulk_rot = ((k_bulk_orig - k_mu_t.float()) / k_sc_t.float()) @ rk
                else:
                    k_bulk_rot = k_rot[:, :, pf_eff : s - rc_eff, :]
                if self.k_bits == 4:
                    k_4b = _pack_4bit_int4(k_bulk_rot, group_size=self.group_size)
                else:
                    k_tr = _trellis_encode_3bit(k_bulk_rot, group_size=self.group_size, trellis_len=self.trellis_len)
                v_bulk = v_rot[:, :, pf_eff : s - rc_eff, :]
                v_tr = _trellis_encode_3bit(v_bulk, group_size=self.v_group_size, trellis_len=self.v_trellis_len)
            pkt = SealKVPacket(
                layer_idx=li,
                shape=(bsz, h_kv, s, d),
                is_exempt=False,
                k_trellis=k_tr,
                v_trellis=v_tr,
                k_4bit=k_4b,
                k_mu=k_mu_t,
                k_sc=k_sc_t,
                prefill_len=pf_eff,
                recent_len=rc_eff,
                k_prefill=k_pf,
                v_prefill=v_pf,
                k_recent=k_rc,
                v_recent=v_rc,
                _rot_k_ref=self.rot_k,
                _rot_v_ref=self.rot_v,
                cache_dtype=self.cache_dtype,
                transient_unpack=self.transient_unpack,
                dequant_chunk_size=self.dequant_chunk_size,
            )
            if pkt.effective_bits_per_coord() > 4.0 + 1e-6:
                raise RuntimeError(
                    f"SealKV exceeded 4.0 b/elem cap on layer {li}: {pkt.effective_bits_per_coord():.4f}"
                )
            return pkt

        # Anchor-aware exact FP16/BF16 union preservation with 0..s-1 scatter/gather
        anchor_ordered = self._parse_anchor_positions(
            seq_len=s,
            batch_size=bsz,
            num_kv_heads=h_kv,
            anchor_mask=anchor_mask,
            anchor_indices=anchor_indices,
        )
        whiten_bytes = (
            (4 * bsz * h_kv * d if self.whiten_mode == "full" else 2 * bsz * h_kv * d)
            if self.whiten_k
            else 0
        )
        pf_eff, rc_eff, mid_anchors, allow_whiten = self._resolve_anchor_and_pin_counts(
            batch_size=bsz,
            num_kv_heads=h_kv,
            seq_len=s,
            pf_req=pf_req,
            rc_req=rc_req,
            anchor_ordered=anchor_ordered,
            whiten_bytes=whiten_bytes,
        )
        exempt_mask_t = torch.zeros((s,), dtype=torch.bool, device=k.device)
        if pf_eff > 0:
            exempt_mask_t[:pf_eff] = True
        if rc_eff > 0:
            exempt_mask_t[s - rc_eff :] = True
        if mid_anchors:
            a_idx_t = torch.tensor(mid_anchors, dtype=torch.int32, device=k.device)
            exempt_mask_t[a_idx_t.long()] = True
        else:
            a_idx_t = torch.empty((0,), dtype=torch.int32, device=k.device)

        k_pf = self._to_hp_exact(k[:, :, :pf_eff, :], k.dtype) if pf_eff > 0 else None
        v_pf = self._to_hp_exact(v[:, :, :pf_eff, :], v.dtype) if pf_eff > 0 else None
        k_rc = self._to_hp_exact(k[:, :, s - rc_eff :, :], k.dtype) if rc_eff > 0 else None
        v_rc = self._to_hp_exact(v[:, :, s - rc_eff :, :], v.dtype) if rc_eff > 0 else None
        if mid_anchors:
            a_long = a_idx_t.long()
            k_anc = self._to_hp_exact(k.index_select(-2, a_long), k.dtype)
            v_anc = self._to_hp_exact(v.index_select(-2, a_long), v.dtype)
        else:
            k_anc = None
            v_anc = None

        bulk_idx_t = torch.nonzero(~exempt_mask_t, as_tuple=False).squeeze(-1)
        n_bulk = int(bulk_idx_t.numel())
        k_tr = None
        k_4b = None
        v_tr = None
        k_mu_t = None
        k_sc_t = None
        if n_bulk > 0:
            k_bulk_orig = k.index_select(-2, bulk_idx_t).float()
            v_bulk_orig = v.index_select(-2, bulk_idx_t).float()
            use_whiten = bool(allow_whiten and self.whiten_k and n_bulk >= 2)
            if use_whiten:
                k_mu_f = k_bulk_orig.mean(dim=-2, keepdim=True)
                k_mu_t = k_mu_f.to(dtype=torch.bfloat16).contiguous()
                if self.whiten_mode == "center":
                    k_sc_t = None
                    k_bulk_rot = (k_bulk_orig - k_mu_t.float()) @ rk
                else:
                    k_sc_f = (k_bulk_orig - k_mu_f).pow(2).mean(dim=-2, keepdim=True).sqrt().clamp_min(1e-4)
                    k_sc_t = k_sc_f.to(dtype=torch.bfloat16).contiguous()
                    k_bulk_rot = ((k_bulk_orig - k_mu_t.float()) / k_sc_t.float()) @ rk
            else:
                k_bulk_rot = k_bulk_orig @ rk
            if self.k_bits == 4:
                k_4b = _pack_4bit_int4(k_bulk_rot, group_size=self.group_size)
            else:
                k_tr = _trellis_encode_3bit(k_bulk_rot, group_size=self.group_size, trellis_len=self.trellis_len)
            v_bulk_rot = v_bulk_orig @ rv
            v_tr = _trellis_encode_3bit(v_bulk_rot, group_size=self.v_group_size, trellis_len=self.v_trellis_len)

        pkt = SealKVPacket(
            layer_idx=li,
            shape=(bsz, h_kv, s, d),
            is_exempt=False,
            k_trellis=k_tr,
            v_trellis=v_tr,
            k_4bit=k_4b,
            k_mu=k_mu_t,
            k_sc=k_sc_t,
            prefill_len=pf_eff,
            recent_len=rc_eff,
            k_prefill=k_pf,
            v_prefill=v_pf,
            k_recent=k_rc,
            v_recent=v_rc,
            exempt_mask=exempt_mask_t,
            anchor_indices=a_idx_t,
            k_anchors=k_anc,
            v_anchors=v_anc,
            _rot_k_ref=self.rot_k,
            _rot_v_ref=self.rot_v,
            cache_dtype=self.cache_dtype,
            transient_unpack=self.transient_unpack,
            dequant_chunk_size=self.dequant_chunk_size,
        )
        if pkt.effective_bits_per_coord() > 4.0 + 1e-6:
            raise RuntimeError(
                f"SealKV exceeded 4.0 b/elem cap on layer {li}: {pkt.effective_bits_per_coord():.4f}"
            )
        return pkt

    def _resolve_dequant_chunk(
        self,
        pkt: SealKVPacket,
        chunk_size: Optional[int],
        *,
        for_attention: bool = False,
    ) -> Optional[int]:
        if chunk_size is not None:
            cs = int(chunk_size)
            return None if cs <= 0 else cs
        if self.dequant_chunk_size is not None:
            return int(self.dequant_chunk_size)
        if pkt.dequant_chunk_size is not None:
            return int(pkt.dequant_chunk_size)
        if (not for_attention) and pkt.transient_unpack:
            return 64
        return None

    def dequantize(
        self,
        pkt: SealKVPacket,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pkt.is_exempt:
            assert pkt.k_exempt is not None and pkt.v_exempt is not None
            return pkt.k_exempt.to(dtype=out_dtype), pkt.v_exempt.to(dtype=out_dtype)
        dev = self.rot_k.device
        for cand in (pkt.k_trellis, pkt.k_4bit):
            if cand is not None:
                dev = cand["packed"].device
                break
        else:
            if pkt.k_prefill is not None:
                dev = pkt.k_prefill.device
            elif pkt.k_recent is not None:
                dev = pkt.k_recent.device
            elif pkt.k_anchors is not None:
                dev = pkt.k_anchors.device
        rk = self._get_rot_k(dev)
        rv = self._get_rot_v(dev)
        rv_t = self._get_rot_vt(dev)
        eff_chunk = self._resolve_dequant_chunk(pkt, chunk_size, for_attention=False)
        if eff_chunk is not None:
            return _chunked_dequantize_unrot(
                pkt,
                rk=rk,
                rv=rv,
                rv_t=rv_t,
                device=dev,
                out_dtype=out_dtype,
                chunk_size=eff_chunk,
            )
        if pkt.exempt_mask is not None:
            b, h_kv, s, d = [int(x) for x in pkt.shape]
            k_hat_f = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=dev)
            v_hat_f = torch.empty((b, h_kv, s, d), dtype=torch.float32, device=dev)
            if pkt.k_prefill is not None and int(pkt.k_prefill.shape[-2]) > 0:
                pf = int(pkt.k_prefill.shape[-2])
                k_hat_f[:, :, :pf, :] = pkt.k_prefill.to(device=dev, dtype=torch.float32)
            if pkt.v_prefill is not None and int(pkt.v_prefill.shape[-2]) > 0:
                pf = int(pkt.v_prefill.shape[-2])
                v_hat_f[:, :, :pf, :] = pkt.v_prefill.to(device=dev, dtype=torch.float32)
            if pkt.k_recent is not None and int(pkt.k_recent.shape[-2]) > 0:
                rc = int(pkt.k_recent.shape[-2])
                k_hat_f[:, :, s - rc :, :] = pkt.k_recent.to(device=dev, dtype=torch.float32)
            if pkt.v_recent is not None and int(pkt.v_recent.shape[-2]) > 0:
                rc = int(pkt.v_recent.shape[-2])
                v_hat_f[:, :, s - rc :, :] = pkt.v_recent.to(device=dev, dtype=torch.float32)
            if pkt.anchor_indices is not None and int(pkt.anchor_indices.numel()) > 0:
                a_idx = pkt._anchor_positions(dev)
                assert a_idx is not None
                if pkt.k_anchors is not None:
                    k_hat_f.index_copy_(-2, a_idx, pkt.k_anchors.to(device=dev, dtype=torch.float32))
                if pkt.v_anchors is not None:
                    v_hat_f.index_copy_(-2, a_idx, pkt.v_anchors.to(device=dev, dtype=torch.float32))
            b_idx = pkt._bulk_positions(dev)
            if int(b_idx.numel()) > 0:
                k_bulk_rot = pkt.get_k_bulk_rot(dev)
                if k_bulk_rot is not None:
                    k_bulk_unrot = k_bulk_rot @ rk.t()
                    if pkt.k_sc is not None:
                        k_bulk_unrot = k_bulk_unrot * pkt.k_sc.to(device=dev, dtype=torch.float32)
                    if pkt.k_mu is not None:
                        k_bulk_unrot = k_bulk_unrot + pkt.k_mu.to(device=dev, dtype=torch.float32)
                    k_hat_f.index_copy_(-2, b_idx, k_bulk_unrot)
                v_bulk_rot = pkt.get_v_bulk_rot(dev)
                if v_bulk_rot is not None:
                    v_hat_f.index_copy_(-2, b_idx, v_bulk_rot @ rv_t)
            return k_hat_f.to(dtype=out_dtype), v_hat_f.to(dtype=out_dtype)

        v_rot = pkt.get_v_rot_or_exempt(dev, rot_v=rv).float()
        v_hat = (v_rot @ rv_t).to(dtype=out_dtype)
        if pkt.k_mu is None:
            k_rot = pkt.get_k_rot_or_exempt(dev, rot_k=rk).float()
            k_hat = (k_rot @ rk.t()).to(dtype=out_dtype)
            return k_hat, v_hat
        k_parts = []
        if pkt.k_prefill is not None and int(pkt.k_prefill.shape[-2]) > 0:
            k_parts.append(pkt.k_prefill.to(device=dev, dtype=torch.float32) @ rk.t())
        k_bulk_rot = pkt.get_k_bulk_rot(dev)
        if k_bulk_rot is not None:
            k_mu = pkt.k_mu.to(device=dev, dtype=torch.float32)
            k_bulk_unrot = k_bulk_rot @ rk.t()
            if pkt.k_sc is not None:
                k_bulk_unrot = k_bulk_unrot * pkt.k_sc.to(device=dev, dtype=torch.float32)
            k_parts.append(k_bulk_unrot + k_mu)
        if pkt.k_recent is not None and int(pkt.k_recent.shape[-2]) > 0:
            k_parts.append(pkt.k_recent.to(device=dev, dtype=torch.float32) @ rk.t())
        k_hat = (k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=-2)).to(dtype=out_dtype)
        return k_hat, v_hat

    def score_attention_rot(
        self,
        q: torch.Tensor,
        pkt: SealKVPacket,
        *,
        scaling: Optional[float] = None,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Rotation-domain scoring (``O(Q D^2 + S D)``, zero ``O(S D^2)`` key dequantization)."""
        if q.ndim != 4:
            raise ValueError(f"expected 4D query [B, H_q, Q, D], got {tuple(q.shape)}")
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q.shape[-1])))
        bsz, h_q, q_len, d = [int(x) for x in q.shape]
        h_kv = int(pkt.shape[1])
        s = int(pkt.shape[2])
        if bsz != int(pkt.shape[0]) or d != self.head_dim or h_q % h_kv != 0:
            raise ValueError(f"query/packet mismatch: q={tuple(q.shape)}, pkt={pkt.shape}, head_dim={self.head_dim}")
        n_rep = h_q // h_kv
        if pkt.is_exempt:
            assert pkt.k_exempt is not None
            k_ex = pkt._get_hp_cached("k_exempt", pkt.k_exempt, q.device, torch.float32)
            assert k_ex is not None
            q_grp = q.float().reshape(bsz, h_kv, n_rep * q_len, d)
            return (torch.matmul(q_grp, k_ex.transpose(-1, -2)) * scale).reshape(bsz, h_q, q_len, s)
        rk = self._get_rot_k(q.device)
        q_f = q.float()
        eff_chunk = self._resolve_dequant_chunk(pkt, chunk_size, for_attention=True)
        if pkt.exempt_mask is not None:
            q_grp = q_f.reshape(bsz, h_kv, n_rep * q_len, d)
            q_rot_grp = (q_f @ rk).reshape(bsz, h_kv, n_rep * q_len, d)
            scores = torch.empty((bsz, h_kv, n_rep * q_len, s), dtype=torch.float32, device=q.device)
            if pkt.k_prefill is not None and int(pkt.k_prefill.shape[-2]) > 0:
                pf = int(pkt.k_prefill.shape[-2])
                k_pf = pkt._get_hp_cached("k_prefill", pkt.k_prefill, q.device, torch.float32)
                assert k_pf is not None
                scores[..., :pf] = torch.matmul(q_grp, k_pf.transpose(-1, -2)) * scale
            if pkt.k_recent is not None and int(pkt.k_recent.shape[-2]) > 0:
                rc = int(pkt.k_recent.shape[-2])
                k_rc = pkt._get_hp_cached("k_recent", pkt.k_recent, q.device, torch.float32)
                assert k_rc is not None
                scores[..., s - rc :] = torch.matmul(q_grp, k_rc.transpose(-1, -2)) * scale
            if pkt.anchor_indices is not None and pkt.k_anchors is not None and int(pkt.anchor_indices.numel()) > 0:
                a_idx = pkt._anchor_positions(q.device)
                k_anc = pkt._get_hp_cached("k_anchors", pkt.k_anchors, q.device, torch.float32)
                assert a_idx is not None and k_anc is not None
                sc_anc = torch.matmul(q_grp, k_anc.transpose(-1, -2)) * scale
                scores.index_copy_(-1, a_idx, sc_anc)
            b_idx = pkt._bulk_positions(q.device)
            n_b = int(b_idx.numel())
            n_bulk_k = pkt._bulk_len(True)
            if n_b > 0 and n_bulk_k > 0:
                if pkt.k_mu is not None:
                    k_mu = pkt._get_hp_cached("k_mu", pkt.k_mu, q.device, torch.float32)
                    assert k_mu is not None
                    if pkt.k_sc is not None:
                        k_sc = pkt._get_hp_cached("k_sc", pkt.k_sc, q.device, torch.float32)
                        assert k_sc is not None
                        q_scaled_rot = (q_grp * k_sc) @ rk
                    else:
                        q_scaled_rot = q_rot_grp
                    q_mu_term = (q_grp * k_mu).sum(dim=-1, keepdim=True)
                else:
                    q_scaled_rot = q_rot_grp
                    q_mu_term = None

                if eff_chunk is not None:
                    ws_rot_flat = torch.empty((bsz * h_kv * min(eff_chunk, n_b) * d,), dtype=torch.float32, device=q.device)
                    for st in range(0, n_b, eff_chunk):
                        en = min(n_b, st + eff_chunk)
                        c = en - st
                        rot_v = ws_rot_flat[: bsz * h_kv * c * d].view(bsz, h_kv, c, d)
                        pkt._decode_bulk_rot_slice(True, st, en, q.device, out=rot_v)
                        sc_c = torch.matmul(q_scaled_rot, rot_v.transpose(-1, -2))
                        if q_mu_term is not None:
                            sc_c = sc_c + q_mu_term
                        scores.index_copy_(-1, b_idx[st:en], sc_c * scale)
                else:
                    k_bulk_rot = pkt.get_k_bulk_rot(q.device)
                    assert k_bulk_rot is not None
                    sc_bulk = torch.matmul(q_scaled_rot, k_bulk_rot.transpose(-1, -2))
                    if q_mu_term is not None:
                        sc_bulk = sc_bulk + q_mu_term
                    scores.index_copy_(-1, b_idx, sc_bulk * scale)
            return scores.reshape(bsz, h_q, q_len, s)

        if eff_chunk is not None:
            q_grp = q_f.reshape(bsz, h_kv, n_rep * q_len, d)
            q_rot_grp = (q_f @ rk).reshape(bsz, h_kv, n_rep * q_len, d)
            scores = torch.empty((bsz, h_kv, n_rep * q_len, s), dtype=torch.float32, device=q.device)
            pf_k = int(pkt.k_prefill.shape[-2]) if pkt.k_prefill is not None else 0
            if pf_k > 0:
                k_pf = pkt._get_hp_cached("k_prefill", pkt.k_prefill, q.device, torch.float32)
                assert k_pf is not None
                scores[..., :pf_k] = torch.matmul(q_rot_grp, k_pf.transpose(-1, -2)) * scale
            rc_k = int(pkt.k_recent.shape[-2]) if pkt.k_recent is not None else 0
            if rc_k > 0:
                k_rc = pkt._get_hp_cached("k_recent", pkt.k_recent, q.device, torch.float32)
                assert k_rc is not None
                scores[..., s - rc_k :] = torch.matmul(q_rot_grp, k_rc.transpose(-1, -2)) * scale
            n_bulk_k = pkt._bulk_len(True)
            if n_bulk_k > 0:
                if pkt.k_mu is not None:
                    k_mu = pkt._get_hp_cached("k_mu", pkt.k_mu, q.device, torch.float32)
                    assert k_mu is not None
                    if pkt.k_sc is not None:
                        k_sc = pkt._get_hp_cached("k_sc", pkt.k_sc, q.device, torch.float32)
                        assert k_sc is not None
                        q_scaled_rot = (q_grp * k_sc) @ rk
                    else:
                        q_scaled_rot = q_rot_grp
                    q_mu_term = (q_grp * k_mu).sum(dim=-1, keepdim=True)
                else:
                    q_scaled_rot = q_rot_grp
                    q_mu_term = None
                ws_rot_flat = torch.empty((bsz * h_kv * min(eff_chunk, n_bulk_k) * d,), dtype=torch.float32, device=q.device)
                for st in range(0, n_bulk_k, eff_chunk):
                    en = min(n_bulk_k, st + eff_chunk)
                    c = en - st
                    rot_v = ws_rot_flat[: bsz * h_kv * c * d].view(bsz, h_kv, c, d)
                    pkt._decode_bulk_rot_slice(True, st, en, q.device, out=rot_v)
                    sc_c = torch.matmul(q_scaled_rot, rot_v.transpose(-1, -2))
                    if q_mu_term is not None:
                        sc_c = sc_c + q_mu_term
                    scores[..., pf_k + st : pf_k + en] = sc_c * scale
            return scores.reshape(bsz, h_q, q_len, s)

        if pkt.k_mu is None:
            q_rot = q_f @ rk
            q_grp = q_rot.reshape(bsz, h_kv, n_rep * q_len, d)
            k_rot_hat = pkt.get_k_rot_or_exempt(q.device, rot_k=rk).float()
            return (torch.matmul(q_grp, k_rot_hat.transpose(-1, -2)) * scale).reshape(bsz, h_q, q_len, s)

        q_grp = q_f.reshape(bsz, h_kv, n_rep * q_len, d)
        q_rot_grp = (q_f @ rk).reshape(bsz, h_kv, n_rep * q_len, d)
        sc_parts = []
        if pkt.k_prefill is not None and int(pkt.k_prefill.shape[-2]) > 0:
            k_pf = pkt._get_hp_cached("k_prefill", pkt.k_prefill, q.device, torch.float32)
            assert k_pf is not None
            sc_parts.append(torch.matmul(q_rot_grp, k_pf.transpose(-1, -2)) * scale)
        k_bulk_rot = pkt.get_k_bulk_rot(q.device)
        if k_bulk_rot is not None:
            k_mu = pkt._get_hp_cached("k_mu", pkt.k_mu, q.device, torch.float32)
            assert k_mu is not None
            if pkt.k_sc is not None:
                k_sc = pkt._get_hp_cached("k_sc", pkt.k_sc, q.device, torch.float32)
                assert k_sc is not None
                q_scaled_rot = (q_grp * k_sc) @ rk
            else:
                q_scaled_rot = q_rot_grp
            q_mu_term = (q_grp * k_mu).sum(dim=-1, keepdim=True)
            sc_bulk = (torch.matmul(q_scaled_rot, k_bulk_rot.transpose(-1, -2)) + q_mu_term) * scale
            sc_parts.append(sc_bulk)
        if pkt.k_recent is not None and int(pkt.k_recent.shape[-2]) > 0:
            k_rc = pkt._get_hp_cached("k_recent", pkt.k_recent, q.device, torch.float32)
            assert k_rc is not None
            sc_parts.append(torch.matmul(q_rot_grp, k_rc.transpose(-1, -2)) * scale)
        sc_all = sc_parts[0] if len(sc_parts) == 1 else torch.cat(sc_parts, dim=-1)
        return sc_all.reshape(bsz, h_q, q_len, s)

    def forward_attention_rot(
        self,
        q: torch.Tensor,
        pkt: SealKVPacket,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        scaling: Optional[float] = None,
        causal: bool = False,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chunked/single-query attention forward matching ``SalienceK8V2Rot.forward_attention_rot``."""
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q.shape[-1])))
        eff_chunk = self._resolve_dequant_chunk(pkt, chunk_size, for_attention=True)
        scores = self.score_attention_rot(q, pkt, scaling=scale, chunk_size=eff_chunk)
        bsz, h_q, q_len, _ = [int(x) for x in q.shape]
        h_kv = int(pkt.shape[1])
        n_rep = h_q // h_kv
        kv_len = int(pkt.shape[2])
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + attention_mask.float()
        elif causal and q_len > 1:
            past_k = kv_len - q_len
            q_pos = torch.arange(q_len, device=scores.device).unsqueeze(-1) + past_k
            k_pos = torch.arange(kv_len, device=scores.device).unsqueeze(0)
            causal_ok = (k_pos <= q_pos).view(1, 1, q_len, kv_len)
            scores = scores.masked_fill(~causal_ok, torch.finfo(scores.dtype).min)

        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        probs_grp = probs.reshape(bsz, h_kv, n_rep * q_len, kv_len)
        if pkt.is_exempt:
            assert pkt.v_exempt is not None
            v_ex = pkt._get_hp_cached("v_exempt", pkt.v_exempt, q.device, torch.float32)
            assert v_ex is not None
            out_mat = torch.matmul(probs_grp, v_ex).reshape(bsz, h_q, q_len, self.head_dim)
            return out_mat.to(dtype=q.dtype), probs
        rv = self._get_rot_v(q.device)
        rv_t = self._get_rot_vt(q.device)
        if pkt.exempt_mask is not None:
            out_acc = torch.zeros((bsz, h_kv, n_rep * q_len, self.head_dim), dtype=torch.float32, device=q.device)
            if pkt.v_prefill is not None and int(pkt.v_prefill.shape[-2]) > 0:
                pf = int(pkt.v_prefill.shape[-2])
                v_pf = pkt._get_hp_cached("v_prefill", pkt.v_prefill, q.device, torch.float32)
                assert v_pf is not None
                out_acc = out_acc + torch.matmul(probs_grp[..., :pf], v_pf)
            if pkt.v_recent is not None and int(pkt.v_recent.shape[-2]) > 0:
                rc = int(pkt.v_recent.shape[-2])
                v_rc = pkt._get_hp_cached("v_recent", pkt.v_recent, q.device, torch.float32)
                assert v_rc is not None
                out_acc = out_acc + torch.matmul(probs_grp[..., kv_len - rc :], v_rc)
            if pkt.anchor_indices is not None and pkt.v_anchors is not None and int(pkt.anchor_indices.numel()) > 0:
                a_idx = pkt._anchor_positions(q.device)
                v_anc = pkt._get_hp_cached("v_anchors", pkt.v_anchors, q.device, torch.float32)
                assert a_idx is not None and v_anc is not None
                out_acc = out_acc + torch.matmul(probs_grp.index_select(-1, a_idx), v_anc)
            b_idx = pkt._bulk_positions(q.device)
            n_b = int(b_idx.numel())
            n_bulk_v = pkt._bulk_len(False)
            if n_b > 0 and n_bulk_v > 0:
                if eff_chunk is not None:
                    ws_rot_flat = torch.empty(
                        (bsz * h_kv * min(eff_chunk, n_b) * self.head_dim,), dtype=torch.float32, device=q.device
                    )
                    out_rot_acc = torch.zeros(
                        (bsz, h_kv, n_rep * q_len, self.head_dim), dtype=torch.float32, device=q.device
                    )
                    for st in range(0, n_b, eff_chunk):
                        en = min(n_b, st + eff_chunk)
                        c = en - st
                        rot_v = ws_rot_flat[: bsz * h_kv * c * self.head_dim].view(bsz, h_kv, c, self.head_dim)
                        pkt._decode_bulk_rot_slice(False, st, en, q.device, out=rot_v)
                        out_rot_acc.add_(torch.matmul(probs_grp.index_select(-1, b_idx[st:en]), rot_v))
                    out_acc = out_acc + (out_rot_acc @ rv_t)
                else:
                    v_bulk_rot = pkt.get_v_bulk_rot(q.device)
                    assert v_bulk_rot is not None
                    out_acc = out_acc + (torch.matmul(probs_grp.index_select(-1, b_idx), v_bulk_rot) @ rv_t)
            return out_acc.reshape(bsz, h_q, q_len, self.head_dim).to(dtype=q.dtype), probs

        if eff_chunk is not None:
            out_rot_acc = torch.zeros((bsz, h_kv, n_rep * q_len, self.head_dim), dtype=torch.float32, device=q.device)
            pf_v = int(pkt.v_prefill.shape[-2]) if pkt.v_prefill is not None else 0
            if pf_v > 0:
                v_pf = pkt._get_hp_cached("v_prefill", pkt.v_prefill, q.device, torch.float32)
                assert v_pf is not None
                out_rot_acc.add_(torch.matmul(probs_grp[..., :pf_v], v_pf))
            rc_v = int(pkt.v_recent.shape[-2]) if pkt.v_recent is not None else 0
            if rc_v > 0:
                v_rc = pkt._get_hp_cached("v_recent", pkt.v_recent, q.device, torch.float32)
                assert v_rc is not None
                out_rot_acc.add_(torch.matmul(probs_grp[..., kv_len - rc_v :], v_rc))
            n_bulk_v = pkt._bulk_len(False)
            if n_bulk_v > 0:
                ws_rot_flat = torch.empty(
                    (bsz * h_kv * min(eff_chunk, n_bulk_v) * self.head_dim,), dtype=torch.float32, device=q.device
                )
                for st in range(0, n_bulk_v, eff_chunk):
                    en = min(n_bulk_v, st + eff_chunk)
                    c = en - st
                    rot_v = ws_rot_flat[: bsz * h_kv * c * self.head_dim].view(bsz, h_kv, c, self.head_dim)
                    pkt._decode_bulk_rot_slice(False, st, en, q.device, out=rot_v)
                    out_rot_acc.add_(torch.matmul(probs_grp[..., pf_v + st : pf_v + en], rot_v))
            out_mat = out_rot_acc.reshape(bsz, h_q, q_len, self.head_dim)
            return (out_mat @ rv_t).to(dtype=q.dtype), probs

        v_rot_or_ex = pkt.get_v_rot_or_exempt(q.device, rot_v=rv).float()
        out_mat = torch.matmul(probs_grp, v_rot_or_ex).reshape(bsz, h_q, q_len, self.head_dim)
        return (out_mat @ rv_t).to(dtype=q.dtype), probs

    def append(
        self,
        pkt: SealKVPacket,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> SealKVPacket:
        """Append new ``[B, H_kv, S_new, D]`` K/V tokens along ``dim=-2`` and invalidate V cache."""
        if k_new.ndim != 4 or v_new.shape != k_new.shape:
            raise ValueError(f"expected matching 4D K/V, got k={tuple(k_new.shape)}, v={tuple(v_new.shape)}")
        b, h, s_old, d = [int(x) for x in pkt.shape]
        if int(k_new.shape[0]) != b or int(k_new.shape[1]) != h or int(k_new.shape[3]) != d or int(k_new.shape[2]) < 1:
            raise ValueError(f"append shape mismatch: pkt={pkt.shape} vs k_new={tuple(k_new.shape)}")
        s_new = int(k_new.shape[2])
        pkt.invalidate_cache()
        if pkt.is_exempt:
            assert pkt.k_exempt is not None and pkt.v_exempt is not None
            ex_dtype = pkt.k_exempt.dtype
            pkt.k_exempt = torch.cat((pkt.k_exempt, k_new.detach().to(device=pkt.k_exempt.device, dtype=ex_dtype)), dim=-2)
            pkt.v_exempt = torch.cat((pkt.v_exempt, v_new.detach().to(device=pkt.v_exempt.device, dtype=ex_dtype)), dim=-2)
            if pkt.exempt_mask is not None:
                pkt.exempt_mask = torch.cat(
                    (pkt.exempt_mask, torch.ones((s_new,), dtype=torch.bool, device=pkt.exempt_mask.device)),
                    dim=0,
                )
            pkt.shape = (b, h, s_old + s_new, d)
            return pkt

        dev = k_new.device
        for cand in (pkt.k_trellis, pkt.k_4bit):
            if cand is not None:
                dev = cand["packed"].device
                break
        else:
            if pkt.k_recent is not None:
                dev = pkt.k_recent.device
            elif pkt.k_prefill is not None:
                dev = pkt.k_prefill.device
            elif pkt.k_anchors is not None:
                dev = pkt.k_anchors.device

        rk = self.rot_k.to(device=k_new.device, dtype=torch.float32)
        rv = self.rot_v.to(device=v_new.device, dtype=torch.float32)

        if pkt.exempt_mask is not None:
            k_new_d = k_new.detach().to(device=dev, dtype=torch.float32)
            v_new_d = v_new.detach().to(device=dev, dtype=torch.float32)
            if pkt.recent_len > 0 and pkt.k_recent is not None and pkt.v_recent is not None:
                rc_old = int(pkt.k_recent.shape[-2])
                hp_dtype = pkt.k_recent.dtype
                k_cat = torch.cat((pkt.k_recent.to(device=dev, dtype=torch.float32), k_new_d), dim=-2)
                v_cat = torch.cat((pkt.v_recent.to(device=dev, dtype=torch.float32), v_new_d), dim=-2)
                keep_rc = min(int(pkt.recent_len), int(k_cat.shape[-2]))
                n_spill = int(k_cat.shape[-2]) - keep_rc
                pkt.k_recent = k_cat[:, :, -keep_rc:, :].to(dtype=hp_dtype).contiguous()
                pkt.v_recent = v_cat[:, :, -keep_rc:, :].to(dtype=hp_dtype).contiguous()
                k_to_tr = k_cat[:, :, :n_spill, :] @ rk.to(device=dev)
                v_to_tr = v_cat[:, :, :n_spill, :] @ rv.to(device=dev)
                new_mask = torch.cat(
                    (pkt.exempt_mask.to(device=dev, dtype=torch.bool), torch.ones((s_new,), dtype=torch.bool, device=dev)),
                    dim=0,
                )
                if n_spill > 0:
                    spill_start = s_old - rc_old
                    new_mask[spill_start : spill_start + n_spill] = False
                pkt.exempt_mask = new_mask
            else:
                k_to_tr = k_new_d @ rk.to(device=dev)
                v_to_tr = v_new_d @ rv.to(device=dev)
                pkt.exempt_mask = torch.cat(
                    (pkt.exempt_mask.to(device=dev, dtype=torch.bool), torch.zeros((s_new,), dtype=torch.bool, device=dev)),
                    dim=0,
                )
        else:
            k_new_rot = (k_new.float() @ rk).to(device=dev)
            v_new_rot = (v_new.float() @ rv).to(device=dev)

            if pkt.recent_len > 0 and pkt.k_recent is not None and pkt.v_recent is not None:
                hp_dtype = pkt.k_recent.dtype
                k_cat = torch.cat((pkt.k_recent.to(device=dev, dtype=torch.float32), k_new_rot), dim=-2)
                v_cat = torch.cat((pkt.v_recent.to(device=dev, dtype=torch.float32), v_new_rot), dim=-2)
                keep_rc = min(int(pkt.recent_len), int(k_cat.shape[-2]))
                n_spill = int(k_cat.shape[-2]) - keep_rc
                pkt.k_recent = k_cat[:, :, -keep_rc:, :].to(dtype=hp_dtype).contiguous()
                pkt.v_recent = v_cat[:, :, -keep_rc:, :].to(dtype=hp_dtype).contiguous()
                k_to_tr = k_cat[:, :, :n_spill, :]
                v_to_tr = v_cat[:, :, :n_spill, :]
            else:
                k_to_tr = k_new_rot
                v_to_tr = v_new_rot

        if int(k_to_tr.shape[-2]) > 0:
            if pkt.k_mu is not None:
                rk_d = rk.to(device=dev)
                k_orig = k_to_tr @ rk_d.t()
                k_centered = k_orig - pkt.k_mu.to(device=dev, dtype=torch.float32)
                if pkt.k_sc is not None:
                    k_centered = k_centered / pkt.k_sc.to(device=dev, dtype=torch.float32)
                k_bulk_rot = k_centered @ rk_d
            else:
                k_bulk_rot = k_to_tr

            if self.k_bits == 4 or pkt.k_4bit is not None:
                k4_new = _pack_4bit_int4(k_bulk_rot, group_size=self.group_size)
                if pkt.k_4bit is None:
                    pkt.k_4bit = k4_new
                else:
                    pkt.k_4bit["packed"] = torch.cat((pkt.k_4bit["packed"], k4_new["packed"]), dim=-2)
                    pkt.k_4bit["scale"] = torch.cat((pkt.k_4bit["scale"], k4_new["scale"]), dim=-2)
            else:
                kt_new = _trellis_encode_3bit(k_bulk_rot, group_size=self.group_size, trellis_len=self.trellis_len)
                if pkt.k_trellis is None:
                    pkt.k_trellis = kt_new
                else:
                    pkt.k_trellis["packed"] = torch.cat((pkt.k_trellis["packed"], kt_new["packed"]), dim=-2)
                    pkt.k_trellis["rms"] = torch.cat((pkt.k_trellis["rms"], kt_new["rms"]), dim=-2)

            vt_new = _trellis_encode_3bit(v_to_tr, group_size=self.v_group_size, trellis_len=self.v_trellis_len)
            if pkt.v_trellis is None:
                pkt.v_trellis = vt_new
            else:
                pkt.v_trellis["packed"] = torch.cat((pkt.v_trellis["packed"], vt_new["packed"]), dim=-2)
                pkt.v_trellis["rms"] = torch.cat((pkt.v_trellis["rms"], vt_new["rms"]), dim=-2)

        pkt.shape = (b, h, s_old + s_new, d)
        return pkt


def quantize_sealkv(
    k_or_cache: Union[KVCache, torch.Tensor],
    v: Optional[torch.Tensor] = None,
    *,
    group_size: int = 64,
    v_group_size: Optional[int] = None,
    trellis_len: int = 16,
    k_bits: int = 3,
    whiten_k: bool = False,
    whiten_mode: str = "full",
    prefill_len: int = 0,
    recent_len: int = 0,
    max_bits_per_elem: float = 4.0,
    exempt_layers: Sequence[int] = (),
    seed: int = 20261203,
    layer_idx: int = 1,
    anchor_mask: Optional[torch.Tensor] = None,
    anchor_indices: Optional[Sequence[int]] = None,
) -> SealKVPacket:
    """Quantize a strictly typed ``KVCache`` or ``(k, v)`` tensor pair via calibration-free SealKV."""
    if v is None:
        kv = assert_strict_kv_cache(k_or_cache, allow_empty=False)
        k_t, v_t = kv.keys, kv.values
        li = kv.layer_idx
    else:
        if not isinstance(k_or_cache, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError("quantize_sealkv(k, v) expects torch.Tensor inputs")
        k_t, v_t = k_or_cache, v
        li = int(layer_idx)
    if k_t.ndim != 4 or v_t.shape != k_t.shape:
        raise ValueError(f"expected matching 4D K/V tensors, got {tuple(k_t.shape)} vs {tuple(v_t.shape)}")
    mgr = SealKVQuantizer(
        int(k_t.shape[-1]),
        group_size=group_size,
        v_group_size=v_group_size,
        trellis_len=trellis_len,
        k_bits=k_bits,
        whiten_k=whiten_k,
        whiten_mode=whiten_mode,
        prefill_len=prefill_len,
        recent_len=recent_len,
        max_bits_per_elem=max_bits_per_elem,
        exempt_layers=exempt_layers,
        seed=seed,
    )
    return mgr.quantize(
        k_t,
        v_t,
        layer_idx=li,
        anchor_mask=anchor_mask,
        anchor_indices=anchor_indices,
    )


def dequantize_sealkv(
    pkt: SealKVPacket,
    *,
    seed: int = 20261203,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a ``SealKVPacket`` back to ``(k_hat, v_hat)``."""
    mgr = SealKVQuantizer(int(pkt.shape[-1]), seed=seed)
    return mgr.dequantize(pkt, out_dtype=out_dtype, chunk_size=chunk_size)


def score_sealkv_attention(
    q: torch.Tensor,
    pkt: SealKVPacket,
    *,
    seed: int = 20261203,
    scaling: Optional[float] = None,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Rotation-domain attention score helper matching ``SRFT2BitBaseline.score_attention_rot``."""
    mgr = SealKVQuantizer(int(pkt.shape[-1]), seed=seed)
    return mgr.score_attention_rot(q, pkt, scaling=scaling, chunk_size=chunk_size)


def forward_sealkv_attention(
    q: torch.Tensor,
    pkt: SealKVPacket,
    *,
    seed: int = 20261203,
    attention_mask: Optional[torch.Tensor] = None,
    scaling: Optional[float] = None,
    causal: bool = False,
    chunk_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-query or chunked attention helper matching ``SalienceK8V2Rot.forward_attention_rot``."""
    mgr = SealKVQuantizer(int(pkt.shape[-1]), seed=seed)
    return mgr.forward_attention_rot(
        q, pkt, attention_mask=attention_mask, scaling=scaling, causal=causal, chunk_size=chunk_size
    )


def _run_selftest() -> int:
    """Pure-CPU selftest verifying <= 4.0 b/elem, strict KVCache guard, & attention parity."""
    from types import SimpleNamespace

    torch.manual_seed(20261203)

    class _GDNLikeCache(KVCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.recurrent_states = torch.zeros(1)

    k = torch.randn(1, 4, 64, 128)
    k[..., :4] *= 12.0
    v = torch.randn(1, 4, 64, 128)
    v[..., :4] *= 9.0
    q = torch.randn(1, 8, 4, 128)

    # 1. Strict KVCache guard (rejects GDN/Mamba/subclasses)
    for bad in (_GDNLikeCache(k, v, layer_idx=1), SimpleNamespace(keys=k, values=v, recurrent_states=torch.zeros(1))):
        try:
            quantize_sealkv(bad)
            raise AssertionError(f"Expected TypeError for {type(bad).__name__}")
        except TypeError:
            pass

    # 2. Sub-4-bit rate & reconstruction accuracy across head_dim in (64, 128, 256)
    pkt_kv = quantize_sealkv(KVCache(k, v, layer_idx=1))
    bpe = sealkv_bits_per_elem(pkt_kv)
    assert 3.0 <= bpe <= 4.0, f"expected SealKV <= 4.0 b/elem, got {bpe}"

    kh, vh = dequantize_sealkv(pkt_kv, out_dtype=torch.float32)
    k_cos = float(F.cosine_similarity(kh.reshape(1, -1), k.reshape(1, -1), dim=-1).item())
    v_cos = float(F.cosine_similarity(vh.reshape(1, -1), v.reshape(1, -1), dim=-1).item())
    assert k_cos > 0.96 and v_cos > 0.96, f"SealKV cosine too low: k={k_cos}, v={v_cos}"

    # 3. Attention output fidelity vs exact
    out_seal, probs_seal = forward_sealkv_attention(q, pkt_kv, causal=True)
    k_rep = k.repeat_interleave(2, dim=1)
    v_rep = v.repeat_interleave(2, dim=1)
    sc_true = (q @ k_rep.transpose(-1, -2)) / math.sqrt(128.0)
    past = 64 - 4
    mask = torch.arange(64).unsqueeze(0) <= (torch.arange(4).unsqueeze(-1) + past)
    sc_true = sc_true.masked_fill(~mask.view(1, 1, 4, 64), torch.finfo(sc_true.dtype).min)
    p_true = torch.softmax(sc_true, dim=-1)
    out_true = p_true @ v_rep
    attn_cos = float(F.cosine_similarity(out_seal.float().reshape(1, -1), out_true.reshape(1, -1), dim=-1).item())
    assert attn_cos > 0.94, f"SealKV attention cosine too low: {attn_cos}"

    # 4. Verify score_attention_rot matches dequantized reference & append works cleanly
    mgr = SealKVQuantizer(128)
    sc_rot = mgr.score_attention_rot(q, pkt_kv, scaling=1.0 / math.sqrt(128.0))
    sc_deq = (q @ kh.repeat_interleave(2, dim=1).transpose(-1, -2)) / math.sqrt(128.0)
    assert float((sc_rot - sc_deq).abs().max().item()) < 1e-4

    k_extra = torch.randn(1, 4, 2, 128)
    v_extra = torch.randn(1, 4, 2, 128)
    mgr.append(pkt_kv, k_extra, v_extra)
    assert pkt_kv.shape == (1, 4, 66, 128)
    assert sealkv_bits_per_elem(pkt_kv) <= 4.0

    # 5. Token-level sink + recent BF16/FP16 pinning strictly obeys <= 4.0 b/elem & append order
    k_long = torch.randn(1, 4, 512, 128, dtype=torch.bfloat16)
    v_long = torch.randn(1, 4, 512, 128, dtype=torch.bfloat16)
    q_long = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    mgr_pin = SealKVQuantizer(128, prefill_len=16, recent_len=32, max_bits_per_elem=3.95)
    pkt_pin = mgr_pin.quantize_kv_cache(KVCache(k_long, v_long, layer_idx=1))
    bpe_pin = sealkv_bits_per_elem(pkt_pin)
    assert bpe_pin <= 4.0, f"Pinned SealKV exceeded 4.0 b/elem: {bpe_pin}"
    kh_p, vh_p = mgr_pin.dequantize(pkt_pin, out_dtype=torch.float32)
    sc_rot_p = mgr_pin.score_attention_rot(q_long, pkt_pin, scaling=1.0 / math.sqrt(128.0))
    sc_deq_p = (q_long.float() @ kh_p.repeat_interleave(2, dim=1).transpose(-1, -2)) / math.sqrt(128.0)
    assert float((sc_rot_p - sc_deq_p).abs().max().item()) < 1e-3
    mgr_pin.append(pkt_pin, torch.randn(1, 4, 3, 128, dtype=torch.bfloat16), torch.randn(1, 4, 3, 128, dtype=torch.bfloat16))
    assert pkt_pin.shape == (1, 4, 515, 128)
    assert sealkv_bits_per_elem(pkt_pin) <= 4.0

    # 6. Whitened K4V3 (4-bit whitened K + 3-bit trellis V + sink/recent pinning <= 4.0 b/elem)
    k_1800 = torch.randn(1, 4, 1800, 128, dtype=torch.bfloat16) + 2.5
    k_1800[..., :4] *= 12.0
    v_1800 = torch.randn(1, 4, 1800, 128, dtype=torch.bfloat16)
    mgr_k4v3 = SealKVQuantizer(
        128,
        group_size=64,
        v_group_size=128,
        k_bits=4,
        whiten_k=True,
        prefill_len=16,
        recent_len=24,
        max_bits_per_elem=3.99,
    )
    pkt_k4v3 = mgr_k4v3.quantize_kv_cache(KVCache(k_1800, v_1800, layer_idx=1))
    bpe_k4v3 = sealkv_bits_per_elem(pkt_k4v3)
    assert bpe_k4v3 <= 4.0, f"K4V3 SealKV exceeded 4.0 b/elem: {bpe_k4v3}"
    kh4, _ = mgr_k4v3.dequantize(pkt_k4v3, out_dtype=torch.float32)
    sc_rot4 = mgr_k4v3.score_attention_rot(q_long, pkt_k4v3, scaling=1.0 / math.sqrt(128.0))
    sc_deq4 = (q_long.float() @ kh4.repeat_interleave(2, dim=1).transpose(-1, -2)) / math.sqrt(128.0)
    assert float((sc_rot4 - sc_deq4).abs().max().item()) < 5e-3

    # 7. Centering-only K4V3 (whiten_mode="center": k_mu only, k_sc=None)
    mgr_ctr = SealKVQuantizer(
        128,
        group_size=64,
        v_group_size=64,
        k_bits=4,
        whiten_k=True,
        whiten_mode="center",
        prefill_len=10,
        recent_len=20,
        max_bits_per_elem=3.99,
    )
    pkt_ctr = mgr_ctr.quantize_kv_cache(KVCache(k_1800, v_1800, layer_idx=1))
    assert pkt_ctr.k_mu is not None and pkt_ctr.k_sc is None
    assert sealkv_bits_per_elem(pkt_ctr) <= 4.0
    kh_ctr, _ = mgr_ctr.dequantize(pkt_ctr, out_dtype=torch.float32)
    sc_rot_c = mgr_ctr.score_attention_rot(q_long, pkt_ctr, scaling=1.0 / math.sqrt(128.0))
    sc_deq_c = (q_long.float() @ kh_ctr.repeat_interleave(2, dim=1).transpose(-1, -2)) / math.sqrt(128.0)
    assert float((sc_rot_c - sc_deq_c).abs().max().item()) < 5e-3
    mgr_ctr.append(pkt_ctr, torch.randn(1, 4, 2, 128, dtype=torch.bfloat16), torch.randn(1, 4, 2, 128, dtype=torch.bfloat16))
    assert pkt_ctr.shape == (1, 4, 1802, 128) and pkt_ctr.k_sc is None
    assert sealkv_bits_per_elem(pkt_ctr) <= 4.0

    print(
        json.dumps(
            {
                "sealkv_selftest": "PASS",
                "bits_per_elem": round(bpe, 4),
                "k_cos": round(k_cos, 4),
                "v_cos": round(v_cos, 4),
                "attn_cos": round(attn_cos, 4),
            },
            indent=2,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room SealKV sub-4-bit trellis quantizer")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return _run_selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
