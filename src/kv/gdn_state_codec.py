"""Clean-Room Stratified GDN / Mamba-2 State Codec (`src/kv/gdn_state_codec.py`).

Implements a stratified ``WeaveAnchorResidualCodec`` for hybrid linear-attention
(Gated DeltaNet / Mamba-2) recurrent states without touching Attention KV caches:

1. **Head-Rate Stratification (`alpha_max > 0.95`):**
   - **Slow-decay heads (`alpha_max > 0.95`):** Exact FP16/BF16 passthrough
     (zero quantization noise on long-horizon memory heads).
   - **Fast-decay heads (`alpha_max <= 0.95`):**
     - Groupwise symmetric **INT4** quantization (packed 2 nibbles per ``uint8``
       byte + per-group ``float16`` scale) of ``recurrent_states``;
     - Low-rank **FP16 outlier residual** (``0 <= rank <= 8``, ``U @ V`` via thin
       SVD on the INT4 residual) capturing top singular outlier spikes;
2. **Conv States (`conv_states`):**
   - Signed **INT8 per-channel** symmetric quantization along the conv kernel
     axis with ``float16`` per-channel scale (with optional slow-channel mask).
3. **Compression-Ratio Meter & WEAVE Contraction Helper:**
   - Exact byte accounting across raw vs compressed ``conv_states`` and
     ``recurrent_states``, reporting ``compression_ratio``, ``slow_decay_frac``,
     ``amdahl_kill_gate_triggered = (slow_decay_frac > 0.30)``, and projected
     hybrid (FullAttn + Recurrent) total compression.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

__all__ = [
    "MAX_OUTLIER_RANK",
    "MAX_SLOW_RANK",
    "VALID_SLOW_HEAD_MODES",
    "RETIRED_SLOW_HEAD_MODES",
    "VALID_SLOW_QUANT_BITS",
    "VALID_SCALING_MODES",
    "SM120_MAX_SHARED_MEM_BYTES",
    "DEFAULT_SLOW_DECAY_THRESHOLD",
    "DEFAULT_AMDAHL_KILL_THRESHOLD",
    "QuantizedConvState",
    "QuantizedRecurrentFastHeads",
    "QuantizedRecurrentSlowHeads",
    "QuantizedRecurrentLiveInt8",
    "QuantizedRecurrentWindowCompensator",
    "StratifiedStatePacket",
    "CompressionRatioReport",
    "WeaveAnchorResidualCodec",
    "validate_live_recurrent_dtype",
    "allocate_isolated_state_buffer",
    "quantize_conv_state_int8",
    "dequantize_conv_state_int8",
    "quantize_recurrent_int4_svd",
    "dequantize_recurrent_int4_svd",
    "quantize_recurrent_slow_svd",
    "dequantize_recurrent_slow_svd",
    "quantize_recurrent_live_int8",
    "dequantize_recurrent_live_int8",
    "diagnose_and_resolve_weave",
    "quantize_recurrent_window_compensator",
    "dequantize_recurrent_window_compensator",
    "main",
]

MAX_OUTLIER_RANK: int = 8
MAX_SLOW_RANK: int = 64
VALID_SLOW_HEAD_MODES: Tuple[str, ...] = ("passthrough", "sinkstate_svd", "sinkstate_weave")
RETIRED_SLOW_HEAD_MODES: Tuple[str, ...] = ("sinkstate_weave",)
VALID_SLOW_QUANT_BITS: Tuple[int, ...] = (8, 16)
VALID_SCALING_MODES: Tuple[str, ...] = ("per_v_channel", "per_k_channel")
SM120_MAX_SHARED_MEM_BYTES: int = 101376
DEFAULT_SLOW_DECAY_THRESHOLD: float = 0.95
DEFAULT_AMDAHL_KILL_THRESHOLD: float = 0.30
_FP16_ALLOWED_CONTEXT_TOKENS: Tuple[str, ...] = (
    "static",
    "storage",
    "rest",
    "comparison",
    "compare",
    "fp16",
    "passthrough",
    "checkpoint",
    "quantize",
)


def validate_live_recurrent_dtype(
    dtype: torch.dtype,
    *,
    context: str = "live_step",
    allow_fp16: Optional[bool] = None,
) -> None:
    """Enforce ``sglang#51531`` recurrent accumulator dtype safety.

    - ``torch.bfloat16`` is unconditionally banned (8-bit mantissa causes ~8 pt
      compounding drift in long recurrent trajectories).
    - Active/running recurrent stepping requires ``torch.float32``.
    - ``torch.float16`` (11-bit mantissa) is permitted only for explicit
      controlled comparison or static/resting storage contexts.
    """
    if dtype == torch.bfloat16:
        raise ValueError(
            f"[{context}] torch.bfloat16 recurrent accumulator/state is banned (sglang#51531); "
            "use torch.float32 for active running steps or torch.float16 for controlled/static storage."
        )
    ctx_l = str(context).lower()
    fp16_ok = (
        bool(allow_fp16)
        if allow_fp16 is not None
        else any(tok in ctx_l for tok in _FP16_ALLOWED_CONTEXT_TOKENS)
    )
    if dtype == torch.float32:
        return
    if dtype == torch.float16:
        if fp16_ok:
            return
        raise ValueError(
            f"[{context}] active/running recurrent stepping requires torch.float32 "
            "(got torch.float16 without explicit comparison/static storage context)."
        )
    allowed_desc = "torch.float32 or torch.float16" if fp16_ok else "torch.float32"
    raise ValueError(f"[{context}] unsupported recurrent state dtype {dtype}; expected {allowed_desc}.")


def allocate_isolated_state_buffer(
    src: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    buffer_mode: str = "isolated_clone",
    existing_target: Optional[torch.Tensor] = None,
    strict_v73: bool = True,
) -> torch.Tensor:
    """Clone recurrent state into a verified non-aliasing buffer (banning ``sglang#20791`` ``no_buffer``)."""
    mode = str(buffer_mode).strip().lower()
    if mode in ("no_buffer", "alias", "in_place_reuse", "inplace") or mode != "isolated_clone":
        raise ValueError(
            f"buffer_mode={buffer_mode!r} is banned (sglang#20791): cross-request in-place "
            "no_buffer aliasing corrupts GDN recurrent states; use 'isolated_clone'."
        )
    out_dtype = src.dtype if dtype is None else dtype
    if strict_v73:
        validate_live_recurrent_dtype(out_dtype, context="isolated_state_buffer", allow_fp16=True)

    if existing_target is not None and src.numel() > 0:
        same_ptr = int(existing_target.data_ptr()) == int(src.data_ptr())
        same_storage = int(existing_target.untyped_storage().data_ptr()) == int(src.untyped_storage().data_ptr())
        if same_ptr or same_storage:
            raise ValueError(
                "Aliased recurrent state buffer detected (data_ptr/storage collision); "
                "sglang#20791 forbids shared no_buffer aliasing."
            )

    out = src.detach().to(dtype=out_dtype).clone(memory_format=torch.contiguous_format)
    if src.numel() > 0:
        if int(out.data_ptr()) == int(src.data_ptr()) or int(out.untyped_storage().data_ptr()) == int(
            src.untyped_storage().data_ptr()
        ):
            raise RuntimeError("Isolated buffer allocation unexpectedly aliased source storage")
    return out


@dataclass
class QuantizedConvState:
    """INT8 per-channel quantized conv_states (with optional FP16/BF16 passthrough)."""

    shape: Tuple[int, ...]
    orig_dtype_name: str
    q_int8: torch.Tensor
    scale: torch.Tensor
    passthrough: Optional[torch.Tensor] = None
    passthrough_mask: Optional[torch.Tensor] = None

    def raw_bytes(self) -> int:
        elem_b = 4 if "float32" in self.orig_dtype_name else 2
        return int(math.prod(self.shape)) * elem_b

    def compressed_bytes(self) -> int:
        tot = int(self.q_int8.numel() * self.q_int8.element_size())
        tot += int(self.scale.numel() * self.scale.element_size())
        if self.passthrough is not None:
            tot += int(self.passthrough.numel() * self.passthrough.element_size())
        if self.passthrough_mask is not None:
            tot += int(self.passthrough_mask.numel() * self.passthrough_mask.element_size())
        return tot


@dataclass
class QuantizedRecurrentFastHeads:
    """Groupwise INT4 packed + rank <= 8 FP16 outlier residual for fast-decay heads."""

    shape: Tuple[int, ...]
    group_size: int
    outlier_rank: int
    packed_int4: torch.Tensor
    scale: torch.Tensor
    svd_u: Optional[torch.Tensor] = None
    svd_v: Optional[torch.Tensor] = None

    def compressed_bytes(self) -> int:
        tot = int(self.packed_int4.numel() * self.packed_int4.element_size())
        tot += int(self.scale.numel() * self.scale.element_size())
        if self.svd_u is not None:
            tot += int(self.svd_u.numel() * self.svd_u.element_size())
        if self.svd_v is not None:
            tot += int(self.svd_v.numel() * self.svd_v.element_size())
        return tot


@dataclass
class QuantizedRecurrentSlowHeads:
    """Low-rank SinkState SVD / WEAVE residual factors for slow-decay recurrent heads."""

    shape: Tuple[int, ...]
    rank: int
    quant_bits: int
    u_q: torch.Tensor
    v_q: torch.Tensor
    u_scale: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None
    has_external_anchor: bool = False
    adaptive_energy_tol: float = 0.0
    captured_energy: float = 1.0

    def compressed_bytes(self) -> int:
        tot = int(self.u_q.numel() * self.u_q.element_size())
        tot += int(self.v_q.numel() * self.v_q.element_size())
        if self.u_scale is not None:
            tot += int(self.u_scale.numel() * self.u_scale.element_size())
        if self.v_scale is not None:
            tot += int(self.v_scale.numel() * self.v_scale.element_size())
        return tot


@dataclass
class StratifiedStatePacket:
    """Stratified compressed GDN / Mamba-2 state packet."""

    layer_idx: int
    rec_shape: Tuple[int, ...]
    rec_orig_dtype_name: str
    passthrough_dtype_name: str
    slow_head_mask: torch.Tensor  # [H] bool
    fast_head_indices: torch.Tensor  # [n_fast] long
    slow_head_indices: torch.Tensor  # [n_slow] long
    alpha_max: torch.Tensor  # [H] float32
    slow_threshold: float
    conv_pkt: Optional[QuantizedConvState] = None
    rec_fast_pkt: Optional[QuantizedRecurrentFastHeads] = None
    rec_slow_passthrough: Optional[torch.Tensor] = None
    rec_slow_pkt: Optional[QuantizedRecurrentSlowHeads] = None
    slow_head_mode: str = "passthrough"
    has_external_anchor: bool = False

    @property
    def n_heads(self) -> int:
        return int(self.slow_head_mask.numel())

    @property
    def n_slow_heads(self) -> int:
        return int(self.slow_head_indices.numel())

    @property
    def n_fast_heads(self) -> int:
        return int(self.fast_head_indices.numel())

    @property
    def slow_decay_frac(self) -> float:
        return float(self.n_slow_heads) / float(max(1, self.n_heads))

    def raw_bytes(self) -> int:
        elem_b = 4 if "float32" in self.rec_orig_dtype_name else 2
        rec_b = int(math.prod(self.rec_shape)) * elem_b
        conv_b = self.conv_pkt.raw_bytes() if self.conv_pkt is not None else 0
        return rec_b + conv_b

    def compressed_bytes(self) -> int:
        tot = 0
        if self.conv_pkt is not None:
            tot += self.conv_pkt.compressed_bytes()
        if self.rec_fast_pkt is not None:
            tot += self.rec_fast_pkt.compressed_bytes()
        if self.rec_slow_passthrough is not None:
            tot += int(self.rec_slow_passthrough.numel() * self.rec_slow_passthrough.element_size())
        if self.rec_slow_pkt is not None:
            tot += self.rec_slow_pkt.compressed_bytes()
        # Head stratification index metadata (mask + alpha_max fp16)
        tot += int(self.slow_head_mask.numel() * self.slow_head_mask.element_size())
        tot += int(self.alpha_max.numel() * 2)
        return tot

    def byte_breakdown(self) -> Dict[str, Any]:
        rec_elem_b = 4 if "float32" in self.rec_orig_dtype_name else 2
        rec_raw = int(math.prod(self.rec_shape)) * rec_elem_b
        rec_fast_b = self.rec_fast_pkt.compressed_bytes() if self.rec_fast_pkt is not None else 0
        rec_slow_pass_b = (
            int(self.rec_slow_passthrough.numel() * self.rec_slow_passthrough.element_size())
            if self.rec_slow_passthrough is not None
            else 0
        )
        rec_slow_lr_b = self.rec_slow_pkt.compressed_bytes() if self.rec_slow_pkt is not None else 0
        rec_slow_b = rec_slow_pass_b + rec_slow_lr_b
        head_axis = 0 if len(self.rec_shape) == 3 else 1
        if self.n_slow_heads > 0:
            slow_shape = list(self.rec_shape)
            slow_shape[head_axis] = self.n_slow_heads
            rec_slow_raw = int(math.prod(slow_shape)) * rec_elem_b
        else:
            rec_slow_raw = 0
        meta_b = int(self.slow_head_mask.numel() * self.slow_head_mask.element_size()) + int(self.alpha_max.numel() * 2)
        conv_raw = self.conv_pkt.raw_bytes() if self.conv_pkt is not None else 0
        conv_comp = self.conv_pkt.compressed_bytes() if self.conv_pkt is not None else 0
        tot_raw = rec_raw + conv_raw
        tot_comp = rec_fast_b + rec_slow_b + meta_b + conv_comp
        return {
            "layer_idx": self.layer_idx,
            "conv_raw_bytes": conv_raw,
            "conv_compressed_bytes": conv_comp,
            "recurrent_raw_bytes": rec_raw,
            "recurrent_compressed_bytes": rec_fast_b + rec_slow_b,
            "rec_slow_raw_bytes": rec_slow_raw,
            "rec_slow_lowrank_bytes": rec_slow_lr_b,
            "rec_slow_compressed_bytes": rec_slow_b,
            "slow_head_mode": self.slow_head_mode,
            "metadata_bytes": meta_b,
            "total_raw_bytes": tot_raw,
            "total_compressed_bytes": tot_comp,
            "compression_ratio": float(tot_raw) / float(max(1, tot_comp)),
            "n_heads": self.n_heads,
            "n_slow_heads": self.n_slow_heads,
            "n_fast_heads": self.n_fast_heads,
            "slow_decay_frac": self.slow_decay_frac,
        }


@dataclass(frozen=True)
class CompressionRatioReport:
    """Aggregate compression-ratio meter across one or more stratified packets."""

    n_layers: int
    total_heads: int
    slow_heads: int
    fast_heads: int
    slow_decay_frac: float
    conv_raw_bytes: int
    conv_compressed_bytes: int
    recurrent_raw_bytes: int
    recurrent_compressed_bytes: int
    metadata_bytes: int
    total_raw_bytes: int
    total_compressed_bytes: int
    conv_compression_ratio: float
    recurrent_compression_ratio: float
    state_compression_ratio: float
    amdahl_kill_gate_triggered: bool
    slow_head_mode: str = "passthrough"
    rec_slow_raw_bytes: int = 0
    rec_slow_lowrank_bytes: int = 0
    rec_slow_compressed_bytes: int = 0
    slow_compression_ratio: float = 1.0
    attn_kv_raw_bytes: int = 0
    attn_kv_compressed_bytes: int = 0
    hybrid_total_raw_bytes: Optional[int] = None
    hybrid_total_compressed_bytes: Optional[int] = None
    hybrid_state_compression_ratio: Optional[float] = None
    fixed_recurrent_state_bytes: int = 0
    evicted_full_attn_kv_bytes: int = 0

    def hybrid_compression_ratio(self, attn_kv_raw_bytes: int, attn_kv_comp_bytes: int) -> float:
        """Compute exact hybrid compression ratio across FullAttn KV + GDN/Mamba-2 states."""
        if int(attn_kv_raw_bytes) < 0 or int(attn_kv_comp_bytes) < 0:
            raise ValueError("attn_kv_raw_bytes and attn_kv_comp_bytes must be non-negative")
        raw_tot = int(self.total_raw_bytes) + int(attn_kv_raw_bytes)
        comp_tot = int(self.total_compressed_bytes) + int(attn_kv_comp_bytes)
        if raw_tot <= 0:
            return 1.0
        return float(raw_tot) / float(max(1, comp_tot))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_group_size(dim_v: int, group_size: int) -> int:
    gs = min(int(group_size), int(dim_v))
    if gs < 1:
        gs = int(dim_v)
    while gs > 1 and (dim_v % gs != 0):
        gs //= 2
    if dim_v % gs != 0:
        gs = int(dim_v)
    return gs


def quantize_conv_state_int8(
    conv_states: torch.Tensor,
    *,
    passthrough_mask: Optional[torch.Tensor] = None,
    passthrough_dtype: torch.dtype = torch.float16,
) -> QuantizedConvState:
    """Quantize ``conv_states`` (`[..., C, K]`) via symmetric INT8 per-channel scales."""
    if conv_states.ndim < 2:
        raise ValueError(f"Expected >=2D conv_states [..., C, K], got {tuple(conv_states.shape)}")
    cf = conv_states.detach().float()
    if passthrough_mask is not None:
        pm = passthrough_mask.to(device=cf.device, dtype=torch.bool).reshape(-1)
        if int(pm.numel()) != int(cf.shape[-2]):
            raise ValueError(f"passthrough_mask len {int(pm.numel())} != conv channels {int(cf.shape[-2])}")
        fast_c = cf[..., ~pm, :]
        slow_c = conv_states.detach()[..., pm, :].to(dtype=passthrough_dtype).contiguous()
        q_target = fast_c
    else:
        pm = None
        slow_c = None
        q_target = cf

    if q_target.numel() > 0:
        amax = q_target.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (amax / 127.0).to(torch.float32)
        sc_f = scale.clamp_min(1e-12)
        q_int8 = torch.round(q_target / sc_f).clamp(-127, 127).to(torch.int8).contiguous()
        scale_out = scale.squeeze(-1).contiguous()
    else:
        q_int8 = torch.empty(q_target.shape, dtype=torch.int8, device=cf.device)
        scale_out = torch.empty(q_target.shape[:-1], dtype=torch.float32, device=cf.device)

    return QuantizedConvState(
        shape=tuple(int(x) for x in conv_states.shape),
        orig_dtype_name=str(conv_states.dtype),
        q_int8=q_int8,
        scale=scale_out,
        passthrough=slow_c,
        passthrough_mask=pm,
    )


def dequantize_conv_state_int8(
    pkt: QuantizedConvState,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Reconstruct ``conv_states`` from ``QuantizedConvState``."""
    target_dt = out_dtype if out_dtype is not None else (
        torch.float32 if "float32" in pkt.orig_dtype_name else (
            torch.bfloat16 if "bfloat16" in pkt.orig_dtype_name else torch.float16
        )
    )
    dev = pkt.q_int8.device
    if pkt.passthrough_mask is None:
        rec = pkt.q_int8.float() * pkt.scale.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        return rec.to(dtype=target_dt)

    pm = pkt.passthrough_mask.to(device=dev, dtype=torch.bool)
    out = torch.empty(pkt.shape, dtype=torch.float32, device=dev)
    if pkt.q_int8.numel() > 0:
        fast_rec = pkt.q_int8.float() * pkt.scale.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        out[..., ~pm, :] = fast_rec
    if pkt.passthrough is not None and pkt.passthrough.numel() > 0:
        out[..., pm, :] = pkt.passthrough.to(device=dev, dtype=torch.float32)
    return out.to(dtype=target_dt)


def quantize_recurrent_int4_svd(
    rec_fast: torch.Tensor,
    *,
    group_size: int = 64,
    outlier_rank: int = 4,
) -> QuantizedRecurrentFastHeads:
    """Groupwise symmetric INT4 quantization + rank ``r <= 8`` FP16 outlier residual."""
    r = int(outlier_rank)
    if r < 0 or r > MAX_OUTLIER_RANK:
        raise ValueError(f"outlier_rank must lie in [0, {MAX_OUTLIER_RANK}], got {outlier_rank}")
    if rec_fast.ndim < 2:
        raise ValueError(f"Expected >=2D recurrent tensor [..., D_k, D_v], got {tuple(rec_fast.shape)}")

    orig_shape = tuple(int(x) for x in rec_fast.shape)
    d_k, d_v = orig_shape[-2], orig_shape[-1]
    if d_v % 2 != 0:
        raise ValueError(f"INT4 nibble packing requires even D_v, got {d_v}")
    gs = _resolve_group_size(d_v, group_size)
    n_groups = d_v // gs

    xf = rec_fast.detach().float()
    if xf.numel() == 0:
        return QuantizedRecurrentFastHeads(
            shape=orig_shape,
            group_size=gs,
            outlier_rank=r,
            packed_int4=torch.empty((*orig_shape[:-1], d_v // 2), dtype=torch.uint8, device=xf.device),
            scale=torch.empty((*orig_shape[:-1], n_groups), dtype=torch.float32, device=xf.device),
            svd_u=None,
            svd_v=None,
        )

    xg = xf.reshape(-1, n_groups, gs)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.5).to(torch.float32)
    sc_f = scale.clamp_min(1e-12)
    q = torch.round(xg / sc_f + 7.5).clamp(0, 15).to(torch.uint8)
    q_hat = (q.float() - 7.5) * sc_f
    rec_int4 = q_hat.reshape(*orig_shape)

    q_pairs = q.reshape(-1, d_v // 2, 2)
    packed = (q_pairs[..., 0] & 0x0F) | ((q_pairs[..., 1] & 0x0F) << 4)
    packed = packed.reshape(*orig_shape[:-1], d_v // 2).contiguous()
    scale_out = scale.squeeze(-1).reshape(*orig_shape[:-1], n_groups).contiguous()

    svd_u: Optional[torch.Tensor] = None
    svd_v: Optional[torch.Tensor] = None
    r_eff = min(r, d_k, d_v)
    if r_eff > 0:
        res = (xf - rec_int4).reshape(-1, d_k, d_v)
        u_mat, s_vals, vh_mat = torch.linalg.svd(res, full_matrices=False)
        s_sqrt = torch.sqrt(s_vals[:, :r_eff].clamp_min(0.0))
        u_scaled = u_mat[:, :, :r_eff] * s_sqrt.unsqueeze(1)
        v_scaled = s_sqrt.unsqueeze(-1) * vh_mat[:, :r_eff, :]
        max_fac = max(
            float(u_scaled.abs().max().item()) if u_scaled.numel() > 0 else 0.0,
            float(v_scaled.abs().max().item()) if v_scaled.numel() > 0 else 0.0,
        )
        fac_dtype = torch.float16 if max_fac <= 65000.0 else (torch.bfloat16 if max_fac <= 3.0e38 else torch.float32)
        svd_u = u_scaled.to(fac_dtype).reshape(*orig_shape[:-2], d_k, r_eff).contiguous()
        svd_v = v_scaled.to(fac_dtype).reshape(*orig_shape[:-2], r_eff, d_v).contiguous()

    return QuantizedRecurrentFastHeads(
        shape=orig_shape,
        group_size=gs,
        outlier_rank=r_eff,
        packed_int4=packed,
        scale=scale_out,
        svd_u=svd_u,
        svd_v=svd_v,
    )


def dequantize_recurrent_int4_svd(
    pkt: QuantizedRecurrentFastHeads,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct fast-decay head recurrent states from INT4 + rank-r FP16 SVD residual."""
    if int(math.prod(pkt.shape)) == 0:
        return torch.empty(pkt.shape, dtype=out_dtype, device=pkt.packed_int4.device)
    dev = pkt.packed_int4.device
    d_v = pkt.shape[-1]
    gs = pkt.group_size
    n_groups = d_v // gs

    p_u8 = pkt.packed_int4.to(device=dev, dtype=torch.uint8)
    q_lo = (p_u8 & 0x0F).float() - 7.5
    q_hi = ((p_u8 >> 4) & 0x0F).float() - 7.5
    q = torch.stack((q_lo, q_hi), dim=-1).reshape(-1, n_groups, gs)
    sc = pkt.scale.to(device=dev, dtype=torch.float32).reshape(-1, n_groups, 1)
    rec = (q * sc).reshape(*pkt.shape)

    if pkt.svd_u is not None and pkt.svd_v is not None and pkt.outlier_rank > 0:
        u_f = pkt.svd_u.to(device=dev, dtype=torch.float32)
        v_f = pkt.svd_v.to(device=dev, dtype=torch.float32)
        rec = rec + torch.matmul(u_f, v_f)

    return rec.to(dtype=out_dtype)


def quantize_recurrent_slow_svd(
    rec_slow: torch.Tensor,
    *,
    rank: int = 8,
    quant_bits: int = 8,
    anchor_slow: Optional[torch.Tensor] = None,
    adaptive_energy_tol: float = 0.0,
) -> QuantizedRecurrentSlowHeads:
    """Low-rank SinkState SVD / WEAVE residual quantization for slow-decay recurrent heads."""
    r = int(rank)
    if r < 1 or r > MAX_SLOW_RANK:
        raise ValueError(f"slow_rank must lie in [1, {MAX_SLOW_RANK}], got {rank}")
    qbits = int(quant_bits)
    if qbits not in VALID_SLOW_QUANT_BITS:
        raise ValueError(f"slow_quant_bits must be in {VALID_SLOW_QUANT_BITS}, got {quant_bits}")
    tol = float(adaptive_energy_tol)
    if not (0.0 <= tol < 1.0):
        raise ValueError(f"adaptive_energy_tol must lie in [0, 1), got {adaptive_energy_tol}")
    if rec_slow.ndim < 2:
        raise ValueError(f"Expected >=2D slow recurrent tensor [..., D_k, D_v], got {tuple(rec_slow.shape)}")

    orig_shape = tuple(int(x) for x in rec_slow.shape)
    d_k, d_v = orig_shape[-2], orig_shape[-1]
    r_cap = min(r, d_k, d_v)

    xf = rec_slow.detach().float()
    has_ext = anchor_slow is not None
    if anchor_slow is not None:
        if tuple(int(x) for x in anchor_slow.shape) != orig_shape:
            raise ValueError(
                f"anchor_slow shape {tuple(int(x) for x in anchor_slow.shape)} != rec_slow shape {orig_shape}"
            )
        xf = xf - anchor_slow.detach().to(device=xf.device, dtype=torch.float32)

    if xf.numel() == 0:
        empty_dtype = torch.int8 if qbits == 8 else torch.float16
        return QuantizedRecurrentSlowHeads(
            shape=orig_shape,
            rank=0,
            quant_bits=qbits,
            u_q=torch.empty((*orig_shape[:-2], d_k, 0), dtype=empty_dtype, device=xf.device),
            v_q=torch.empty((*orig_shape[:-2], 0, d_v), dtype=empty_dtype, device=xf.device),
            u_scale=(
                torch.empty((*orig_shape[:-2], 1, 0), dtype=torch.float32, device=xf.device)
                if qbits == 8
                else None
            ),
            v_scale=(
                torch.empty((*orig_shape[:-2], 0, 1), dtype=torch.float32, device=xf.device)
                if qbits == 8
                else None
            ),
            has_external_anchor=has_ext,
            adaptive_energy_tol=tol,
            captured_energy=1.0,
        )

    flat = xf.reshape(-1, d_k, d_v)
    u_mat, s_vals, vh_mat = torch.linalg.svd(flat, full_matrices=False)
    tot_energy = s_vals.pow(2).sum(dim=-1, keepdim=True)
    if tol > 0.0:
        cum_energy = s_vals[:, :r_cap].pow(2).cumsum(dim=-1) / tot_energy.clamp_min(1e-12)
        # Pick smallest rank in [1, r_cap] whose cumulative energy meets tol across all matrices
        reached = cum_energy >= tol
        # All-zero head has zero Frobenius norm -> rank 1 captures 100% energy; non-zero misses fallback to r_cap
        first_hits = []
        for row_idx in range(int(reached.shape[0])):
            if float(tot_energy[row_idx, 0].item()) <= 1e-12:
                first_hits.append(1)
                continue
            nz = torch.nonzero(reached[row_idx], as_tuple=False)
            if int(nz.numel()) > 0:
                first_hits.append(int(nz[0, 0].item()) + 1)
            else:
                first_hits.append(r_cap)
        r_eff = max(1, min(r_cap, max(first_hits)))
    else:
        r_eff = r_cap

    cap_num = float(s_vals[:, :r_eff].pow(2).sum().item())
    cap_den = float(tot_energy.sum().item())
    captured_energy = 1.0 if cap_den <= 1e-12 else min(1.0, max(0.0, cap_num / cap_den))

    s_sqrt = torch.sqrt(s_vals[:, :r_eff].clamp_min(0.0))
    u_scaled = u_mat[:, :, :r_eff] * s_sqrt.unsqueeze(1)  # [N, D_k, r_eff]
    v_scaled = s_sqrt.unsqueeze(-1) * vh_mat[:, :r_eff, :]  # [N, r_eff, D_v]

    if qbits == 16:
        max_fac = max(
            float(u_scaled.abs().max().item()) if u_scaled.numel() > 0 else 0.0,
            float(v_scaled.abs().max().item()) if v_scaled.numel() > 0 else 0.0,
        )
        fac_dtype = torch.float16 if max_fac <= 65000.0 else (torch.bfloat16 if max_fac <= 3.0e38 else torch.float32)
        u_q = u_scaled.to(fac_dtype).reshape(*orig_shape[:-2], d_k, r_eff).contiguous()
        v_q = v_scaled.to(fac_dtype).reshape(*orig_shape[:-2], r_eff, d_v).contiguous()
        u_scale_out = None
        v_scale_out = None
    else:
        u_amax = u_scaled.abs().amax(dim=-2, keepdim=True).clamp_min(1e-8)
        u_sc = (u_amax / 127.0).to(torch.float32)
        u_q = (
            torch.round(u_scaled / u_sc.clamp_min(1e-12))
            .clamp(-127, 127)
            .to(torch.int8)
            .reshape(*orig_shape[:-2], d_k, r_eff)
            .contiguous()
        )
        u_scale_out = u_sc.reshape(*orig_shape[:-2], 1, r_eff).contiguous()

        v_amax = v_scaled.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        v_sc = (v_amax / 127.0).to(torch.float32)
        v_q = (
            torch.round(v_scaled / v_sc.clamp_min(1e-12))
            .clamp(-127, 127)
            .to(torch.int8)
            .reshape(*orig_shape[:-2], r_eff, d_v)
            .contiguous()
        )
        v_scale_out = v_sc.reshape(*orig_shape[:-2], r_eff, 1).contiguous()

    return QuantizedRecurrentSlowHeads(
        shape=orig_shape,
        rank=r_eff,
        quant_bits=qbits,
        u_q=u_q,
        v_q=v_q,
        u_scale=u_scale_out,
        v_scale=v_scale_out,
        has_external_anchor=has_ext,
        adaptive_energy_tol=tol,
        captured_energy=captured_energy,
    )


def dequantize_recurrent_slow_svd(
    pkt: QuantizedRecurrentSlowHeads,
    *,
    anchor_slow: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct slow-decay head recurrent states from SinkState SVD / WEAVE residual factors."""
    dev = pkt.u_q.device
    if pkt.has_external_anchor and anchor_slow is None:
        raise ValueError("Packet encoded with external anchor_states requires anchor_states on decode()")
    if int(math.prod(pkt.shape)) == 0:
        return torch.empty(pkt.shape, dtype=out_dtype, device=dev)

    if pkt.quant_bits == 16:
        u_f = pkt.u_q.to(device=dev, dtype=torch.float32)
        v_f = pkt.v_q.to(device=dev, dtype=torch.float32)
    else:
        assert pkt.u_scale is not None and pkt.v_scale is not None
        u_f = pkt.u_q.to(device=dev, dtype=torch.float32) * pkt.u_scale.to(device=dev, dtype=torch.float32)
        v_f = pkt.v_q.to(device=dev, dtype=torch.float32) * pkt.v_scale.to(device=dev, dtype=torch.float32)

    rec = torch.matmul(u_f, v_f)
    if anchor_slow is not None:
        if tuple(int(x) for x in anchor_slow.shape) != pkt.shape:
            raise ValueError(
                f"anchor_slow shape {tuple(int(x) for x in anchor_slow.shape)} != expected {pkt.shape}"
            )
        rec = rec + anchor_slow.detach().to(device=dev, dtype=torch.float32)
    return rec.to(dtype=out_dtype)


@dataclass
class QuantizedRecurrentLiveInt8:
    """Resting/checkpoint INT8 GDN recurrent state with explicit channel scaling axis."""

    shape: Tuple[int, ...]
    scaling_mode: str
    orig_dtype_name: str
    q_int8: torch.Tensor
    scale: torch.Tensor

    def raw_bytes(self) -> int:
        elem_b = 4 if "float32" in self.orig_dtype_name else 2
        return int(math.prod(self.shape)) * elem_b

    def compressed_bytes(self) -> int:
        return int(self.q_int8.numel() * self.q_int8.element_size()) + int(
            self.scale.numel() * self.scale.element_size()
        )

    def compression_ratio(self) -> float:
        return float(self.raw_bytes()) / float(max(1, self.compressed_bytes()))


def quantize_recurrent_live_int8(
    rec_state: torch.Tensor,
    *,
    scaling_mode: str = "per_v_channel",
    scale_dtype: torch.dtype = torch.float32,
) -> QuantizedRecurrentLiveInt8:
    """Quantize a recurrent state ``[..., D_k, D_v]`` to symmetric INT8 along V or K channel axis.

    Per ``H-SGLANG-01`` / ``StateTier`` (``arXiv:2612.07603`` & ``SGLang #57272`` / PR ``#51280``):
    - ``per_v_channel`` reduces ``amax`` over ``D_k`` (``dim=-2``) -> scale ``[..., 1, D_v]`` (GDN).
    - ``per_k_channel`` reduces ``amax`` over ``D_v`` (``dim=-1``) -> scale ``[..., D_k, 1]`` (KDA negative control).
    """
    mode = str(scaling_mode)
    if mode not in VALID_SCALING_MODES:
        raise ValueError(f"scaling_mode must be one of {VALID_SCALING_MODES}, got {scaling_mode!r}")
    if rec_state.ndim < 2:
        raise ValueError(f"Expected >=2D recurrent tensor [..., D_k, D_v], got {tuple(rec_state.shape)}")
    validate_live_recurrent_dtype(rec_state.dtype, context="quantize_recurrent_live_int8", allow_fp16=True)
    validate_live_recurrent_dtype(scale_dtype, context="quantize_recurrent_live_int8.scale", allow_fp16=True)

    orig_shape = tuple(int(x) for x in rec_state.shape)
    reduce_dim = -2 if mode == "per_v_channel" else -1
    if rec_state.numel() == 0:
        sc_shape = list(orig_shape)
        sc_shape[reduce_dim] = 1
        return QuantizedRecurrentLiveInt8(
            shape=orig_shape,
            scaling_mode=mode,
            orig_dtype_name=str(rec_state.dtype),
            q_int8=torch.empty(orig_shape, dtype=torch.int8, device=rec_state.device),
            scale=torch.empty(tuple(sc_shape), dtype=scale_dtype, device=rec_state.device),
        )

    xf = rec_state.detach().float()
    amax = xf.abs().amax(dim=reduce_dim, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0).to(dtype=scale_dtype).contiguous()
    sc_f = scale.float().clamp_min(1e-12)
    q_int8 = torch.round(xf / sc_f).clamp(-127, 127).to(torch.int8).contiguous()
    return QuantizedRecurrentLiveInt8(
        shape=orig_shape,
        scaling_mode=mode,
        orig_dtype_name=str(rec_state.dtype),
        q_int8=q_int8,
        scale=scale,
    )


def dequantize_recurrent_live_int8(
    pkt: QuantizedRecurrentLiveInt8,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct recurrent state from ``QuantizedRecurrentLiveInt8`` (banning ``bfloat16``)."""
    validate_live_recurrent_dtype(out_dtype, context="dequantize_recurrent_live_int8", allow_fp16=True)
    dev = pkt.q_int8.device
    if int(math.prod(pkt.shape)) == 0:
        return torch.empty(pkt.shape, dtype=out_dtype, device=dev)
    rec = pkt.q_int8.float() * pkt.scale.to(device=dev, dtype=torch.float32)
    return rec.to(dtype=out_dtype).contiguous()


def diagnose_and_resolve_weave(
    rec_slow: torch.Tensor,
    anchor_slow: Optional[torch.Tensor],
    *,
    rank: int = 8,
    max_norm_inflation_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Diagnose ``sinkstate_weave`` residual norm/rank inflation and resolve to ``sinkstate_svd`` + ``StateTier``.

    When ``anchor_states`` is computed over a short prefix (e.g. ~50 system tokens) while
    ``rec_slow`` is evolved over 4096 tokens, subtracting the misaligned anchor inflates
    ``||rec_slow - anchor_slow||_F / ||rec_slow||_F > 1.0`` and worsens rank-``r`` SVD truncation
    error relative to compressing ``rec_slow`` directly via ``sinkstate_svd``.
    """
    if rec_slow.ndim < 2:
        raise ValueError(f"Expected >=2D rec_slow [..., D_k, D_v], got {tuple(rec_slow.shape)}")
    rec_f = rec_slow.detach().float()
    rec_norm = float(rec_f.norm().item())
    if anchor_slow is None:
        return {
            "rec_frobenius_norm": round(rec_norm, 6),
            "anchor_frobenius_norm": 0.0,
            "residual_frobenius_norm": round(rec_norm, 6),
            "norm_inflation_ratio": 1.0,
            "svd_trunc_rel_err": 0.0,
            "weave_trunc_rel_err": 0.0,
            "weave_residual_inflated": False,
            "weave_worse_than_svd": False,
            "accepted": False,
            "root_cause": "no_external_anchor_retired_in_v73",
            "resolution": "retire_sinkstate_weave_use_sinkstate_svd_statetier",
            "retired_modes": list(RETIRED_SLOW_HEAD_MODES),
            "recommended_mode": "sinkstate_svd",
            "recommended_state_tier": "run_fp32_rest_per_v_int8",
        }

    if tuple(int(x) for x in anchor_slow.shape) != tuple(int(x) for x in rec_slow.shape):
        raise ValueError(
            f"anchor_slow shape {tuple(int(x) for x in anchor_slow.shape)} != rec_slow shape {tuple(int(x) for x in rec_slow.shape)}"
        )

    anc_f = anchor_slow.detach().float().to(device=rec_f.device)
    res_f = rec_f - anc_f
    anc_norm = float(anc_f.norm().item())
    res_norm = float(res_f.norm().item())
    norm_ratio = float(res_norm) / max(1e-12, float(rec_norm))

    d_k, d_v = int(rec_f.shape[-2]), int(rec_f.shape[-1])
    r_eff = max(1, min(int(rank), d_k, d_v))

    def _svd_trunc_err(mat: torch.Tensor) -> float:
        if mat.numel() == 0:
            return 0.0
        flat = mat.reshape(-1, d_k, d_v)
        u_m, s_v, vh_m = torch.linalg.svd(flat, full_matrices=False)
        approx = torch.matmul(u_m[:, :, :r_eff] * s_v[:, :r_eff].unsqueeze(1), vh_m[:, :r_eff, :])
        return float((flat - approx).norm().item()) / max(1e-12, rec_norm)

    svd_rel_err = _svd_trunc_err(rec_f)
    weave_rel_err = _svd_trunc_err(res_f)
    inflated = bool(norm_ratio > float(max_norm_inflation_ratio))
    worse = bool(weave_rel_err > svd_rel_err + 1e-6)
    misaligned = bool(inflated or worse)

    return {
        "rec_frobenius_norm": round(rec_norm, 6),
        "anchor_frobenius_norm": round(anc_norm, 6),
        "residual_frobenius_norm": round(res_norm, 6),
        "norm_inflation_ratio": round(norm_ratio, 6),
        "svd_trunc_rel_err": round(svd_rel_err, 6),
        "weave_trunc_rel_err": round(weave_rel_err, 6),
        "weave_residual_inflated": inflated,
        "weave_worse_than_svd": worse,
        "accepted": (not misaligned),
        "root_cause": (
            "misaligned_prefix_anchor_inflates_residual_norm_and_rank"
            if misaligned
            else "aligned_anchor_residual_within_norm_bound"
        ),
        "resolution": "retire_sinkstate_weave_use_sinkstate_svd_statetier",
        "retired_modes": list(RETIRED_SLOW_HEAD_MODES),
        "recommended_mode": "sinkstate_svd",
        "recommended_state_tier": "run_fp32_rest_per_v_int8",
    }


@dataclass
class QuantizedRecurrentWindowCompensator:
    """Clean-room LeapQuant-style (arXiv:2609.38166) per-window INT8 + low-rank FP16 compensator."""

    input_shape: Tuple[int, ...]
    window_state_shape: Tuple[int, ...]
    window_size: int
    compensator_rank: int
    quant_bits: int
    n_windows: int
    has_time_axis: bool
    orig_dtype_name: str
    q_states: torch.Tensor
    scales: torch.Tensor
    comp_u: Optional[torch.Tensor] = None
    comp_v: Optional[torch.Tensor] = None

    def raw_bytes(self) -> int:
        elem_b = 4 if "float32" in self.orig_dtype_name else 2
        return int(self.n_windows) * int(math.prod(self.window_state_shape)) * elem_b

    def compressed_bytes(self) -> int:
        tot = int(self.q_states.numel() * self.q_states.element_size())
        tot += int(self.scales.numel() * self.scales.element_size())
        if self.comp_u is not None:
            tot += int(self.comp_u.numel() * self.comp_u.element_size())
        if self.comp_v is not None:
            tot += int(self.comp_v.numel() * self.comp_v.element_size())
        return tot

    def compression_ratio(self) -> float:
        return float(self.raw_bytes()) / float(max(1, self.compressed_bytes()))


def quantize_recurrent_window_compensator(
    rec_seq_or_delta: torch.Tensor,
    *,
    window_size: int = 16,
    compensator_rank: int = 4,
    quant_bits: int = 8,
    has_time_axis: Optional[bool] = None,
    window_reduce: str = "last",
) -> QuantizedRecurrentWindowCompensator:
    """Clean-room LeapQuant-style window + compensator quantization (arXiv:2609.38166 equations only).

    Zero Copyleft source code is imported. Accumulates/groups states within windows of
    ``window_size`` tokens in FP32, quantizes each window boundary state along ``per_v_channel``
    (``dim=-2``), and retains a rank-``compensator_rank`` FP16 SVD compensator on the quantization
    residual ``S_w - Q(S_w)`` to prevent multi-step rounding drift.

    Note on ``has_time_axis=None``:
        5D tensors ``[B, T, H, D_k, D_v]`` are treated as sequences (``is_seq=True``).
        4D tensors are structurally ambiguous between unbatched trajectories ``[T, H, D_k, D_v]``
        and batched snapshots ``[B, H, D_k, D_v]``; for backward compatibility, ``has_time_axis=None``
        treats ``shape[0] > 4`` as a trajectory ``[T, H, D_k, D_v]``. Callers passing batched 4D
        snapshots ``[B, H, D_k, D_v]`` with ``B > 4`` MUST explicitly set ``has_time_axis=False``.
    """
    w = int(window_size)
    if w < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    r = int(compensator_rank)
    if r < 0:
        raise ValueError(f"compensator_rank must be >= 0, got {compensator_rank}")
    qbits = int(quant_bits)
    if qbits not in (4, 8):
        raise ValueError(f"quant_bits must be 4 or 8, got {quant_bits}")
    if window_reduce not in ("last", "sum"):
        raise ValueError(f"window_reduce must be 'last' or 'sum', got {window_reduce!r}")
    if rec_seq_or_delta.ndim < 2:
        raise ValueError(f"Expected >=2D recurrent tensor [..., D_k, D_v], got {tuple(rec_seq_or_delta.shape)}")
    validate_live_recurrent_dtype(
        rec_seq_or_delta.dtype,
        context="quantize_recurrent_window_compensator",
        allow_fp16=True,
    )

    orig_shape = tuple(int(x) for x in rec_seq_or_delta.shape)
    xf = rec_seq_or_delta.detach().float()

    if has_time_axis is None:
        is_seq = (xf.ndim == 5) or (xf.ndim == 4 and int(xf.shape[0]) > 4)
    else:
        is_seq = bool(has_time_axis)

    if is_seq:
        if xf.ndim == 5:
            bsz, t_len = int(xf.shape[0]), int(xf.shape[1])
            rest_shape = orig_shape[2:]
            xf_seq = xf
        elif xf.ndim == 4:
            bsz, t_len = 1, int(xf.shape[0])
            rest_shape = orig_shape[1:]
            xf_seq = xf.unsqueeze(0)
        else:
            raise ValueError(f"has_time_axis=True requires 4D [T,H,Dk,Dv] or 5D [B,T,H,Dk,Dv], got {orig_shape}")

        win_states: List[torch.Tensor] = []
        for s0 in range(0, max(1, t_len), w):
            chunk = xf_seq[:, s0 : s0 + w]
            if chunk.shape[1] == 0:
                w_st = torch.zeros((bsz, *rest_shape), dtype=torch.float32, device=xf.device)
            elif window_reduce == "sum":
                w_st = chunk.sum(dim=1)
            else:
                w_st = chunk[:, -1]
            win_states.append(w_st)
        stacked = torch.stack(win_states, dim=1)  # [B, n_windows, ...]
        if xf.ndim == 4:
            stacked = stacked.squeeze(0)  # [n_windows, ...]
        n_windows = len(win_states)
        win_state_shape = tuple(int(x) for x in stacked.shape[1:]) if xf.ndim == 4 else (bsz, *rest_shape)
    else:
        stacked = xf.unsqueeze(0)  # [1, ...]
        n_windows = 1
        win_state_shape = orig_shape

    qmax = 127.0 if qbits == 8 else 7.0
    d_k, d_v = int(stacked.shape[-2]), int(stacked.shape[-1])
    amax = stacked.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12)
    scales = (amax / qmax).to(torch.float32).contiguous()
    q_states = torch.round(stacked / scales).clamp(-qmax, qmax).to(torch.int8).contiguous()
    q_hat = q_states.float() * scales

    r_eff = min(r, d_k, d_v)
    comp_u: Optional[torch.Tensor] = None
    comp_v: Optional[torch.Tensor] = None
    if r_eff > 0 and stacked.numel() > 0:
        res = (stacked - q_hat).reshape(-1, d_k, d_v)
        u_m, s_v, vh_m = torch.linalg.svd(res, full_matrices=False)
        s_sqrt = torch.sqrt(s_v[:, :r_eff].clamp_min(0.0))
        u_sc = (u_m[:, :, :r_eff] * s_sqrt.unsqueeze(1)).to(torch.float16)
        v_sc = (s_sqrt.unsqueeze(-1) * vh_m[:, :r_eff, :]).to(torch.float16)
        lead = tuple(int(x) for x in stacked.shape[:-2])
        comp_u = u_sc.reshape(*lead, d_k, r_eff).contiguous()
        comp_v = v_sc.reshape(*lead, r_eff, d_v).contiguous()

    return QuantizedRecurrentWindowCompensator(
        input_shape=orig_shape,
        window_state_shape=win_state_shape,
        window_size=w,
        compensator_rank=r_eff,
        quant_bits=qbits,
        n_windows=n_windows,
        has_time_axis=is_seq,
        orig_dtype_name=str(rec_seq_or_delta.dtype),
        q_states=q_states,
        scales=scales,
        comp_u=comp_u,
        comp_v=comp_v,
    )


def dequantize_recurrent_window_compensator(
    pkt: QuantizedRecurrentWindowCompensator,
    *,
    out_dtype: torch.dtype = torch.float32,
    final_only: bool = False,
) -> torch.Tensor:
    """Reconstruct window-boundary states from ``QuantizedRecurrentWindowCompensator``."""
    validate_live_recurrent_dtype(out_dtype, context="dequantize_recurrent_window_compensator", allow_fp16=True)
    dev = pkt.q_states.device
    rec = pkt.q_states.float() * pkt.scales.to(device=dev, dtype=torch.float32)
    if pkt.comp_u is not None and pkt.comp_v is not None and pkt.compensator_rank > 0:
        rec = rec + torch.matmul(
            pkt.comp_u.to(device=dev, dtype=torch.float32),
            pkt.comp_v.to(device=dev, dtype=torch.float32),
        )
    if not pkt.has_time_axis:
        rec = rec.squeeze(0)
    elif final_only:
        if len(pkt.input_shape) == 5:
            rec = rec[:, -1]
        else:
            rec = rec[-1]
    return rec.to(dtype=out_dtype).contiguous()


class WeaveAnchorResidualCodec:
    """Stratified GDN / Mamba-2 state codec: INT8 conv + INT4/SVD fast heads + passthrough/SinkState/WEAVE slow heads."""

    def __init__(
        self,
        *,
        slow_decay_threshold: float = DEFAULT_SLOW_DECAY_THRESHOLD,
        group_size: int = 64,
        outlier_rank: int = 4,
        passthrough_dtype: Optional[torch.dtype] = None,
        amdahl_kill_threshold: float = DEFAULT_AMDAHL_KILL_THRESHOLD,
        slow_head_mode: str = "passthrough",
        slow_rank: int = 8,
        slow_quant_bits: int = 8,
        adaptive_energy_tol: float = 0.0,
        strict_v73: bool = False,
    ) -> None:
        thr = float(slow_decay_threshold)
        if not (0.0 <= thr <= 1.0):
            raise ValueError(f"slow_decay_threshold must lie in [0, 1], got {slow_decay_threshold}")
        r = int(outlier_rank)
        if r < 0 or r > MAX_OUTLIER_RANK:
            raise ValueError(f"outlier_rank must lie in [0, {MAX_OUTLIER_RANK}], got {outlier_rank}")
        strict_mode = bool(strict_v73)
        eff_passthrough = (
            (torch.float16 if strict_mode else torch.bfloat16)
            if passthrough_dtype is None
            else passthrough_dtype
        )
        if strict_mode:
            validate_live_recurrent_dtype(
                eff_passthrough,
                context="WeaveAnchorResidualCodec.passthrough_dtype",
                allow_fp16=True,
            )
        elif eff_passthrough not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"passthrough_dtype must be float16, bfloat16, or float32, got {eff_passthrough}")
        mode = str(slow_head_mode)
        if mode not in VALID_SLOW_HEAD_MODES:
            raise ValueError(f"slow_head_mode must be one of {VALID_SLOW_HEAD_MODES}, got {slow_head_mode!r}")
        if strict_mode and mode in RETIRED_SLOW_HEAD_MODES:
            raise ValueError(
                f"slow_head_mode={mode!r} is retired under strict_v73=True "
                "(misaligned prefix anchor inflates residual norm/rank); use 'sinkstate_svd' or 'passthrough'."
            )
        sr = int(slow_rank)
        if sr < 1 or sr > MAX_SLOW_RANK:
            raise ValueError(f"slow_rank must lie in [1, {MAX_SLOW_RANK}], got {slow_rank}")
        sq = int(slow_quant_bits)
        if sq not in VALID_SLOW_QUANT_BITS:
            raise ValueError(f"slow_quant_bits must be one of {VALID_SLOW_QUANT_BITS}, got {slow_quant_bits}")
        etol = float(adaptive_energy_tol)
        if not (0.0 <= etol < 1.0):
            raise ValueError(f"adaptive_energy_tol must lie in [0, 1), got {adaptive_energy_tol}")

        self.slow_decay_threshold = thr
        self.group_size = max(2, int(group_size))
        self.outlier_rank = r
        self.passthrough_dtype = eff_passthrough
        self.amdahl_kill_threshold = float(amdahl_kill_threshold)
        self.slow_head_mode = mode
        self.slow_rank = sr
        self.slow_quant_bits = sq
        self.adaptive_energy_tol = etol
        self.strict_v73 = strict_mode

    @staticmethod
    def _coerce_alpha_max(alpha_max: Union[torch.Tensor, Sequence[float]], n_heads: int, device: torch.device) -> torch.Tensor:
        if isinstance(alpha_max, torch.Tensor):
            am = alpha_max.detach().to(device=device, dtype=torch.float32).reshape(-1)
        else:
            am = torch.tensor([float(x) for x in alpha_max], dtype=torch.float32, device=device).reshape(-1)
        if int(am.numel()) != int(n_heads):
            raise ValueError(f"alpha_max length {int(am.numel())} != n_heads={n_heads}")
        if not bool(torch.isfinite(am).all().item()):
            raise ValueError("alpha_max contains non-finite entries")
        return am

    def encode(
        self,
        recurrent_states: torch.Tensor,
        *,
        conv_states: Optional[torch.Tensor] = None,
        alpha_max: Optional[Union[torch.Tensor, Sequence[float]]] = None,
        conv_passthrough_mask: Optional[torch.Tensor] = None,
        layer_idx: int = 0,
        anchor_states: Optional[torch.Tensor] = None,
        check_weave_residual_scaling: bool = False,
    ) -> StratifiedStatePacket:
        """Encode ``recurrent_states`` (``[B, H, D_k, D_v]`` or ``[H, D_k, D_v]``) + optional ``conv_states``."""
        if recurrent_states.ndim not in (3, 4):
            raise ValueError(
                f"Expected 3D [H, D_k, D_v] or 4D [B, H, D_k, D_v] recurrent_states, got {tuple(recurrent_states.shape)}"
            )
        if self.strict_v73:
            validate_live_recurrent_dtype(
                recurrent_states.dtype,
                context="WeaveAnchorResidualCodec.encode.recurrent_states",
                allow_fp16=True,
            )
            if self.slow_head_mode in RETIRED_SLOW_HEAD_MODES:
                raise ValueError(
                    f"slow_head_mode={self.slow_head_mode!r} is retired under strict_v73=True."
                )
        head_axis = 0 if recurrent_states.ndim == 3 else 1
        n_heads = int(recurrent_states.shape[head_axis])
        dev = recurrent_states.device
        am = (
            torch.zeros((n_heads,), dtype=torch.float32, device=dev)
            if alpha_max is None
            else self._coerce_alpha_max(alpha_max, n_heads, dev)
        )
        slow_mask = am > self.slow_decay_threshold
        slow_idx = torch.nonzero(slow_mask, as_tuple=False).squeeze(-1).to(torch.long)
        fast_idx = torch.nonzero(~slow_mask, as_tuple=False).squeeze(-1).to(torch.long)

        conv_pkt = (
            quantize_conv_state_int8(
                conv_states,
                passthrough_mask=conv_passthrough_mask,
                passthrough_dtype=self.passthrough_dtype,
            )
            if conv_states is not None
            else None
        )

        rec_fast_pkt: Optional[QuantizedRecurrentFastHeads] = None
        if int(fast_idx.numel()) > 0:
            rec_fast = recurrent_states.index_select(head_axis, fast_idx)
            rec_fast_pkt = quantize_recurrent_int4_svd(
                rec_fast,
                group_size=self.group_size,
                outlier_rank=self.outlier_rank,
            )

        rec_slow_pass: Optional[torch.Tensor] = None
        rec_slow_pkt: Optional[QuantizedRecurrentSlowHeads] = None
        has_ext_anchor = False
        if int(slow_idx.numel()) > 0:
            if self.slow_head_mode == "passthrough":
                rec_slow_pass = (
                    recurrent_states.detach()
                    .index_select(head_axis, slow_idx)
                    .to(dtype=self.passthrough_dtype)
                    .contiguous()
                )
            else:
                rec_slow = recurrent_states.detach().index_select(head_axis, slow_idx)
                anchor_slow: Optional[torch.Tensor] = None
                if self.slow_head_mode == "sinkstate_weave" and anchor_states is not None:
                    if tuple(int(x) for x in anchor_states.shape) != tuple(int(x) for x in recurrent_states.shape):
                        raise ValueError(
                            f"anchor_states shape {tuple(int(x) for x in anchor_states.shape)} != "
                            f"recurrent_states shape {tuple(int(x) for x in recurrent_states.shape)}"
                        )
                    anchor_slow = anchor_states.detach().to(device=dev).index_select(head_axis, slow_idx)
                    has_ext_anchor = True
                    if check_weave_residual_scaling:
                        diag = diagnose_and_resolve_weave(rec_slow, anchor_slow, rank=self.slow_rank)
                        if bool(diag["weave_residual_inflated"]):
                            raise ValueError(
                                f"sinkstate_weave residual norm inflated (ratio={diag['norm_inflation_ratio']} > 1.0): "
                                f"{diag['root_cause']}"
                            )
                rec_slow_pkt = quantize_recurrent_slow_svd(
                    rec_slow,
                    rank=self.slow_rank,
                    quant_bits=self.slow_quant_bits,
                    anchor_slow=anchor_slow,
                    adaptive_energy_tol=self.adaptive_energy_tol,
                )

        return StratifiedStatePacket(
            layer_idx=int(layer_idx),
            rec_shape=tuple(int(x) for x in recurrent_states.shape),
            rec_orig_dtype_name=str(recurrent_states.dtype),
            passthrough_dtype_name=str(self.passthrough_dtype),
            slow_head_mask=slow_mask,
            fast_head_indices=fast_idx,
            slow_head_indices=slow_idx,
            alpha_max=am,
            slow_threshold=self.slow_decay_threshold,
            conv_pkt=conv_pkt,
            rec_fast_pkt=rec_fast_pkt,
            rec_slow_passthrough=rec_slow_pass,
            rec_slow_pkt=rec_slow_pkt,
            slow_head_mode=self.slow_head_mode,
            has_external_anchor=has_ext_anchor,
        )

    def decode(
        self,
        pkt: StratifiedStatePacket,
        *,
        out_dtype: Optional[torch.dtype] = None,
        anchor_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Reconstruct ``(recurrent_states_hat, conv_states_hat)``."""
        target_dt = out_dtype if out_dtype is not None else (
            torch.float32 if "float32" in pkt.rec_orig_dtype_name else (
                torch.bfloat16 if "bfloat16" in pkt.rec_orig_dtype_name else torch.float16
            )
        )
        if self.strict_v73:
            validate_live_recurrent_dtype(
                target_dt,
                context="WeaveAnchorResidualCodec.decode.out_dtype",
                allow_fp16=True,
            )
        head_axis = 0 if len(pkt.rec_shape) == 3 else 1
        dev = pkt.slow_head_mask.device
        rec_out = torch.empty(pkt.rec_shape, dtype=target_dt, device=dev)

        if pkt.rec_fast_pkt is not None and int(pkt.fast_head_indices.numel()) > 0:
            fast_hat = dequantize_recurrent_int4_svd(pkt.rec_fast_pkt, out_dtype=target_dt)
            rec_out.index_copy_(head_axis, pkt.fast_head_indices.to(device=dev), fast_hat)

        if int(pkt.slow_head_indices.numel()) > 0:
            if pkt.rec_slow_pkt is not None:
                anchor_slow: Optional[torch.Tensor] = None
                if pkt.rec_slow_pkt.has_external_anchor:
                    if anchor_states is None:
                        raise ValueError("Packet encoded with sinkstate_weave anchor_states requires anchor_states on decode()")
                    if tuple(int(x) for x in anchor_states.shape) != pkt.rec_shape:
                        raise ValueError(
                            f"anchor_states shape {tuple(int(x) for x in anchor_states.shape)} != expected {pkt.rec_shape}"
                        )
                    anchor_slow = anchor_states.detach().to(device=dev).index_select(
                        head_axis, pkt.slow_head_indices.to(device=dev)
                    )
                slow_hat = dequantize_recurrent_slow_svd(
                    pkt.rec_slow_pkt,
                    anchor_slow=anchor_slow,
                    out_dtype=target_dt,
                )
                rec_out.index_copy_(head_axis, pkt.slow_head_indices.to(device=dev), slow_hat)
            elif pkt.rec_slow_passthrough is not None:
                slow_hat = pkt.rec_slow_passthrough.to(device=dev, dtype=target_dt)
                rec_out.index_copy_(head_axis, pkt.slow_head_indices.to(device=dev), slow_hat)

        conv_out = (
            dequantize_conv_state_int8(pkt.conv_pkt, out_dtype=out_dtype)
            if pkt.conv_pkt is not None
            else None
        )
        return rec_out, conv_out

    def meter_compression_ratio(
        self,
        packets: Union[StratifiedStatePacket, Sequence[StratifiedStatePacket]],
        *,
        attn_kv_raw_bytes: Optional[int] = None,
        attn_kv_comp_bytes: Optional[int] = None,
        evicted_full_attn_kv_bytes: Optional[int] = None,
    ) -> CompressionRatioReport:
        """Compute exact byte-level compression ratio & Amdahl kill-gate status across packets."""
        pkts = [packets] if isinstance(packets, StratifiedStatePacket) else list(packets)
        if not pkts:
            raise ValueError("packets must be non-empty")
        total_heads = 0
        slow_heads = 0
        fast_heads = 0
        conv_raw = 0
        conv_comp = 0
        rec_raw = 0
        rec_comp = 0
        rec_slow_raw = 0
        rec_slow_lr = 0
        rec_slow_comp = 0
        meta_b = 0
        tot_raw = 0
        tot_comp = 0
        modes_seen = set()
        for p in pkts:
            bd = p.byte_breakdown()
            total_heads += bd["n_heads"]
            slow_heads += bd["n_slow_heads"]
            fast_heads += bd["n_fast_heads"]
            conv_raw += bd["conv_raw_bytes"]
            conv_comp += bd["conv_compressed_bytes"]
            rec_raw += bd["recurrent_raw_bytes"]
            rec_comp += bd["recurrent_compressed_bytes"]
            rec_slow_raw += bd["rec_slow_raw_bytes"]
            rec_slow_lr += bd["rec_slow_lowrank_bytes"]
            rec_slow_comp += bd["rec_slow_compressed_bytes"]
            meta_b += bd["metadata_bytes"]
            tot_raw += bd["total_raw_bytes"]
            tot_comp += bd["total_compressed_bytes"]
            modes_seen.add(str(bd.get("slow_head_mode", p.slow_head_mode)))

        slow_frac = float(slow_heads) / float(max(1, total_heads))
        slow_ratio = float(rec_slow_raw) / float(max(1, rec_slow_comp)) if rec_slow_raw > 0 else 1.0
        eff_mode = next(iter(modes_seen)) if len(modes_seen) == 1 else "mixed"

        if attn_kv_raw_bytes is not None and attn_kv_comp_bytes is not None:
            if int(attn_kv_raw_bytes) < 0 or int(attn_kv_comp_bytes) < 0:
                raise ValueError("attn_kv_raw_bytes and attn_kv_comp_bytes must be non-negative")
            a_raw = int(attn_kv_raw_bytes)
            a_comp = int(attn_kv_comp_bytes)
            hyb_raw: Optional[int] = tot_raw + a_raw
            hyb_comp: Optional[int] = tot_comp + a_comp
            hyb_ratio: Optional[float] = (
                float(hyb_raw) / float(max(1, hyb_comp)) if hyb_raw > 0 else 1.0
            )
        else:
            a_raw = 0
            a_comp = 0
            hyb_raw = None
            hyb_comp = None
            hyb_ratio = None

        if evicted_full_attn_kv_bytes is not None:
            if int(evicted_full_attn_kv_bytes) < 0:
                raise ValueError("evicted_full_attn_kv_bytes must be non-negative")
            evicted_kv_b = int(evicted_full_attn_kv_bytes)
        elif attn_kv_raw_bytes is not None and attn_kv_comp_bytes is not None:
            evicted_kv_b = max(0, a_raw - a_comp)
        else:
            evicted_kv_b = 0

        return CompressionRatioReport(
            n_layers=len(pkts),
            total_heads=total_heads,
            slow_heads=slow_heads,
            fast_heads=fast_heads,
            slow_decay_frac=slow_frac,
            conv_raw_bytes=conv_raw,
            conv_compressed_bytes=conv_comp,
            recurrent_raw_bytes=rec_raw,
            recurrent_compressed_bytes=rec_comp,
            metadata_bytes=meta_b,
            total_raw_bytes=tot_raw,
            total_compressed_bytes=tot_comp,
            conv_compression_ratio=float(conv_raw) / float(max(1, conv_comp)) if conv_raw > 0 else 1.0,
            recurrent_compression_ratio=float(rec_raw) / float(max(1, rec_comp)) if rec_raw > 0 else 1.0,
            state_compression_ratio=float(tot_raw) / float(max(1, tot_comp)),
            amdahl_kill_gate_triggered=bool(slow_frac > self.amdahl_kill_threshold),
            slow_head_mode=eff_mode,
            rec_slow_raw_bytes=rec_slow_raw,
            rec_slow_lowrank_bytes=rec_slow_lr,
            rec_slow_compressed_bytes=rec_slow_comp,
            slow_compression_ratio=slow_ratio,
            attn_kv_raw_bytes=a_raw,
            attn_kv_compressed_bytes=a_comp,
            hybrid_total_raw_bytes=hyb_raw,
            hybrid_total_compressed_bytes=hyb_comp,
            hybrid_state_compression_ratio=hyb_ratio,
            fixed_recurrent_state_bytes=tot_comp,
            evicted_full_attn_kv_bytes=evicted_kv_b,
        )

    def hybrid_compression_ratio(
        self,
        packets: Union[StratifiedStatePacket, Sequence[StratifiedStatePacket]],
        attn_kv_raw_bytes: int,
        attn_kv_comp_bytes: int,
    ) -> float:
        """Compute exact total hybrid compression ratio across FullAttn KV + GDN/Mamba-2 packets."""
        rep = self.meter_compression_ratio(packets)
        return rep.hybrid_compression_ratio(attn_kv_raw_bytes, attn_kv_comp_bytes)


def _run_selftest() -> int:
    torch.manual_seed(20261209)
    rec = torch.randn(1, 32, 128, 128, dtype=torch.bfloat16)
    conv = torch.randn(1, 8192, 4, dtype=torch.bfloat16)
    alpha_max = torch.tensor([0.98 if i < 27 else 0.72 for i in range(32)], dtype=torch.float32)

    codec = WeaveAnchorResidualCodec(group_size=64, outlier_rank=4, passthrough_dtype=torch.bfloat16)
    pkt = codec.encode(rec, conv_states=conv, alpha_max=alpha_max, layer_idx=0)
    rec_hat, conv_hat = codec.decode(pkt)
    assert conv_hat is not None
    slow_diff = float((rec[:, :27] - rec_hat[:, :27]).abs().max().item())
    assert slow_diff == 0.0, f"Slow-decay passthrough mismatch: {slow_diff}"
    fast_rel = float((rec[:, 27:].float() - rec_hat[:, 27:].float()).norm() / rec[:, 27:].float().norm())
    meter = codec.meter_compression_ratio(pkt)

    # Verify SinkState SVD + WEAVE achieve >= 10.0x hybrid ratio on Qwen3.5-4B 4096/B=512 geometry
    u_s = torch.randn(1, 32, 128, 4, dtype=torch.float32)
    v_s = torch.randn(1, 32, 4, 128, dtype=torch.float32)
    rec_lr = torch.matmul(u_s, v_s).to(torch.bfloat16)
    codec_svd = WeaveAnchorResidualCodec(
        group_size=64,
        outlier_rank=4,
        slow_head_mode="sinkstate_svd",
        slow_rank=8,
        slow_quant_bits=8,
    )
    pkts_svd = [codec_svd.encode(rec_lr, conv_states=conv, alpha_max=alpha_max, layer_idx=li) for li in range(24)]
    attn_raw = 8 * 2 * 4 * 4096 * 256 * 2
    attn_comp = int(math.ceil(8 * 2 * 4 * 512 * 256 * (3.99 / 8.0)))
    rep_svd = codec_svd.meter_compression_ratio(pkts_svd, attn_kv_raw_bytes=attn_raw, attn_kv_comp_bytes=attn_comp)
    hyb_ratio = rep_svd.hybrid_compression_ratio(attn_raw, attn_comp)
    assert hyb_ratio >= 10.0, f"Expected >= 10.0x hybrid ratio, got {hyb_ratio:.3f}x"
    assert rep_svd.fixed_recurrent_state_bytes == rep_svd.total_compressed_bytes
    assert rep_svd.evicted_full_attn_kv_bytes == max(0, attn_raw - attn_comp)

    # Verify v7.3 StateTier primitives: live FP32 / rest per-v-channel INT8, bf16 ban, isolation, LeapQuant
    rec_fp32 = torch.matmul(u_s, v_s)
    pkt_pv = quantize_recurrent_live_int8(rec_fp32, scaling_mode="per_v_channel")
    rec_pv = dequantize_recurrent_live_int8(pkt_pv, out_dtype=torch.float32)
    assert float((rec_fp32 - rec_pv).abs().max().item()) <= float(pkt_pv.scale.max().item()) * 0.5 + 1e-5
    pkt_pk = quantize_recurrent_live_int8(rec_fp32, scaling_mode="per_k_channel")
    rec_pk = dequantize_recurrent_live_int8(pkt_pk, out_dtype=torch.float32)
    assert float((rec_fp32 - rec_pk).abs().max().item()) <= float(pkt_pk.scale.max().item()) * 0.5 + 1e-5
    iso = allocate_isolated_state_buffer(rec_fp32, dtype=torch.float32)
    assert iso.data_ptr() != rec_fp32.data_ptr()
    lq_pkt = quantize_recurrent_window_compensator(rec_fp32, window_size=16, compensator_rank=4)
    lq_hat = dequantize_recurrent_window_compensator(lq_pkt, out_dtype=torch.float32)
    assert tuple(lq_hat.shape) == tuple(rec_fp32.shape)
    weave_diag = diagnose_and_resolve_weave(rec_fp32, rec_fp32 * 3.0, rank=8)
    assert weave_diag["weave_residual_inflated"] is True
    assert weave_diag["recommended_mode"] == "sinkstate_svd"

    print(
        json.dumps(
            {
                "gdn_state_codec_selftest": "PASS",
                "slow_diff": slow_diff,
                "fast_rel_l2_err": round(fast_rel, 4),
                "sinkstate_svd_hybrid_ratio_4096_b512": round(hyb_ratio, 4),
                "v73_statetier_primitives_ok": True,
                **meter.to_dict(),
            },
            allow_nan=False,
            indent=2,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stratified WeaveAnchorResidualCodec CPU selftest")
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return _run_selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
