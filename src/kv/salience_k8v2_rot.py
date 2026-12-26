"""SalienceK8V2Rot: Rotation-Domain Single-Query KV Compression, Layer-0 Exemption, GDN/Mamba Cache Guard & 2-Bit SRFT Baseline.

Root-Cause Diagnosis of Q1.11 ``SalienceK8V2`` Collapse on ``Hermes-3-Llama-3.2-3B`` (``mean_ppl=36,449.2``, ``0.0`` B2 accuracy):
=============================================================================================================================
Inspecting ``src/kv/salience_k8v2.py`` and ``scripts/benchmark_q1_11_salience_vs_random.py`` together with
layer-by-layer CPU telemetry on ``models/Hermes-3-Llama-3.2-3B`` identifies four compounding failures:

1. **Ill-conditioned Non-Orthogonal ``NOVA-KV`` ``Sigma_Q^{+-1/2}`` Amplification (``salience_k8v2.py:77-111``):**
   ``compute_nova_kv_transform`` computed ``W_fwd = U diag(sqrt(lambda)) H`` and
   ``W_inv = H^T diag(1/sqrt(lambda)) U^T`` from ``Sigma_Q = Q^T Q / N + 1e-4 * I`` pooled across
   all 24 heads. On ``Hermes-3B``, ``cond(Sigma_Q) ~ 1.4e+03`` in Layer 0-1 (and ``1.3e+02..2.4e+02``
   in deeper layers, worsening out-of-distribution when fitted on 4 ``b2_train`` tool prompts and
   evaluated on ``PPL_TEXT`` LaTeX prose). Mixing asymmetrically scaled directions through Walsh-Hadamard
   ``H`` prior to 2-bit quantization and then multiplying by ``1/sqrt(lambda_min)`` amplified quantization
   noise by ``sqrt(cond) ~ 12x-37x``.
2. **High-Variance Low-Rank 1-bit QJL + Dual-Query Norm Blowup (``salience_k8v2.py:169-185``, ``benchmark_q1_11:851``):**
   ``qjl_dim = 64 < D = 128`` with i.i.d. Gaussian projection ``S`` has estimator variance
   ``(pi / 2m) ||q_dual||^2 ||r||^2``. Transforming ``q_dual = q @ W_inv^T`` inflated ``||q_dual||^2``
   by up to ``10^2-10^3x``, injecting ``+-10..38`` random logit noise per bulk key (even on same-text
   ``P=256`` forwards, Layer-by-layer CPU reproduction gave ``PPL 47.06 -> 3,194.18``, escalating to
   ``36,449.2`` at ``P=1800`` with cross-domain ``b2_train`` ``Sigma_Q``).
3. **Missing Layer-0 FP16/BF16 Exemption, Unrotated 2-bit ``V``, & Unpinned Recency ``V``:**
   Layer 0 operates directly on token embeddings (``cond(Sigma_Q) = 1.4e+03``) and feeds every
   subsequent residual stream; quantizing Layer 0 propagated catastrophic error through all 28 layers.
   Meanwhile, ``pack_2bit_groups(v)`` quantized ALL ``V`` rows—including prefix sinks and recent
   tokens—to unrotated 2-bit without outlier decorrelation.
4. **``O(S D^2)`` Dequantize Bottleneck (``salience_k8v2.py:471``):**
   ``score_attention_with_qjl`` called ``dequantize(pkt)`` over all ``S`` cached rows on every query
   instead of rotating only the incoming query once (``O(Q D^2 + S D)``).

Clean-Room Remedies in ``SalienceK8V2Rot``:
--------------------------------------------
* **Strict Orthogonal Rotation (``kappa = 1.0``):** SRFT randomized Walsh-Hadamard
  ``R = diag(s1) H diag(s2)`` (or pure orthogonal PCA+Hadamard ``U H``) rotates BOTH ``K`` and ``V``
  with zero singular-value amplification.
* **Rotation-Domain Single-Query Scoring:** Rotates ONLY incoming ``q`` once (``q_rot = q @ R_K``,
  ``O(Q D^2)``), scores rotated INT8 salient + 2-bit Lloyd-Max bulk + unbiased ORF-QJL directly in
  the rotated domain, and rotates the softmax-weighted output back once (``out = out_rot @ R_V^T``),
  eliminating ``O(S D^2)`` ``dequantize`` during attention.
* **Layer-0 FP16/BF16 Exemption & Strict ``type(c) is not KVCache`` Guard:** Keeps Layer 0 intact in
  FP16/BF16 and rejects GDN/Mamba caches (including subclasses of ``KVCache``) via exact identity
  ``type(c) is not KVCache``.
* **2-Bit Calibrated SRFT Baseline Helper (``arXiv:2611.29092`` clean-room):** Optimal 4-level
  Gaussian Lloyd-Max quantizer + optional sample calibration in SRFT space.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

if __name__ == "__main__" and not __package__:
    _REPO_BOOT = Path(__file__).resolve().parents[2]
    if str(_REPO_BOOT) not in sys.path:
        sys.path.insert(0, str(_REPO_BOOT))
    __package__ = "src.kv"

from .salience_k8v2 import (
    _select_indices_with_prefill,
    attention_kl_divergence,
    estimate_qjl_inner_product,
    pack_1bit_qjl_residual,
    walsh_hadamard_matrix,
)

__all__ = [
    "LLOYD_MAX_2BIT_GAUSSIAN",
    "KVCache",
    "assert_strict_kv_cache",
    "filter_hybrid_kv_layers",
    "fwht_last_dim",
    "make_srft_rotation",
    "compute_orthogonal_kv_rotation",
    "make_orf_qjl_projection",
    "calibrate_srft_2bit_codebook",
    "pack_2bit_lloyd_max",
    "unpack_2bit_lloyd_max",
    "estimate_qjl_inner_product_fast",
    "SRFT2BitPacket",
    "SRFT2BitBaseline",
    "SalienceK8V2RotPacket",
    "SalienceK8V2Rot",
]

# Analytical 4-level optimal Lloyd-Max centroids for N(0, 1) (Max 1960; MSE = 0.11748)
LLOYD_MAX_2BIT_GAUSSIAN: Tuple[float, float, float, float] = (
    -1.5104176,
    -0.4527800,
    0.4527800,
    1.5104176,
)


class KVCache:
    """Clean-room canonical KV cache container strictly distinct from GDN/Mamba/Hybrid caches."""

    def __init__(
        self,
        keys: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
        *,
        layer_idx: int = 0,
    ) -> None:
        self.keys = keys
        self.values = values
        self.layer_idx = int(layer_idx)

    @property
    def seq_len(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.shape[-2])


_FORBIDDEN_RECURRENT_ATTRS: Tuple[str, ...] = (
    "recurrent_states",
    "conv_states",
    "ssm_state",
    "has_previous_state",
    "mamba_states",
)


def assert_strict_kv_cache(c: Any, *, allow_empty: bool = True) -> KVCache:
    """Enforce strict ``type(c) is not KVCache`` guard rejecting GDN/Mamba caches & subclasses."""
    if type(c) is not KVCache:
        raise TypeError(
            f"Strict KV cache guard rejected object of exact type {type(c).__name__!r}; "
            "expected exact KVCache (GDN/Mamba/subclasses are forbidden)."
        )
    for attr in _FORBIDDEN_RECURRENT_ATTRS:
        if hasattr(c, attr):
            raise TypeError(f"KVCache unexpectedly carries recurrent attribute {attr!r}")
    if not allow_empty and (c.keys is None or c.values is None):
        raise ValueError("KVCache keys/values are uninitialized")
    if c.keys is not None and c.values is not None and c.keys.shape != c.values.shape:
        raise ValueError(f"KVCache shape mismatch: keys={tuple(c.keys.shape)} vs values={tuple(c.values.shape)}")
    return c


def filter_hybrid_kv_layers(
    cache: Any,
    *,
    exempt_layers: Sequence[int] = (0,),
    allowed_layer_class_names: Tuple[str, ...] = ("DynamicLayer", "EvictingLayer", "KVCache"),
) -> Tuple[List[int], List[int]]:
    """Partition a transformers ``DynamicCache`` or layer list into quantizable KV indices vs guarded/exempt.

    Never touches ``LinearAttentionLayer``, ``LinearAttentionAndFullAttentionLayer``, Mamba/GDN
    state layers, or ``exempt_layers`` (Layer 0 FP16/BF16 exemption).
    Returns ``(quantizable_layer_indices, skipped_layer_indices)``.
    """
    exempt_set = {int(i) for i in exempt_layers}
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise TypeError(f"expected cache with .layers sequence, got {type(cache).__name__}")

    quantizable: List[int] = []
    skipped: List[int] = []
    for idx, ly in enumerate(layers):
        cls_name = type(ly).__name__
        has_rec = any(hasattr(ly, attr) for attr in _FORBIDDEN_RECURRENT_ATTRS)
        is_kv_cls = cls_name in allowed_layer_class_names
        if (idx in exempt_set) or has_rec or (not is_kv_cls):
            skipped.append(idx)
        else:
            quantizable.append(idx)
    return quantizable, skipped


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (O(D log D))."""
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_last_dim requires positive power-of-2 last dim, got {d}")
    out = x.float().reshape(-1, d)
    h = 1
    while h < d:
        out = out.view(-1, d // (2 * h), 2, h)
        a = out[:, :, 0, :]
        b = out[:, :, 1, :]
        out = torch.cat((a + b, a - b), dim=-1).reshape(-1, d)
        h *= 2
    return (out / math.sqrt(float(d))).reshape(x.shape)


def make_srft_rotation(
    d: int,
    *,
    seed: int = 20261125,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create strictly orthogonal SRFT / Randomized Walsh-Hadamard matrix ``R`` (``R @ R^T = I``)."""
    d_i = int(d)
    if d_i <= 0:
        raise ValueError(f"d must be > 0, got {d}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if (d_i & (d_i - 1)) == 0:
        s1 = (torch.randint(0, 2, (d_i,), generator=gen, dtype=torch.int64) * 2 - 1).float()
        s2 = (torch.randint(0, 2, (d_i,), generator=gen, dtype=torch.int64) * 2 - 1).float()
        h = walsh_hadamard_matrix(d_i, device=torch.device("cpu"), dtype=torch.float32)
        rot = (s1.unsqueeze(1) * h) * s2.unsqueeze(0)
    else:
        a = torch.randn((d_i, d_i), generator=gen, dtype=torch.float32)
        q_mat, r_mat = torch.linalg.qr(a)
        diag_s = torch.sign(torch.diag(r_mat))
        diag_s = torch.where(diag_s == 0, torch.ones_like(diag_s), diag_s)
        rot = q_mat * diag_s.unsqueeze(0)
    if device is not None:
        rot = rot.to(device=device)
    return rot.to(dtype=dtype)


def compute_orthogonal_kv_rotation(
    k_samples: torch.Tensor,
    *,
    seed: int = 20261125,
    use_srft: bool = True,
) -> torch.Tensor:
    """Fit purely orthogonal KLT/PCA + SRFT rotation (``cond == 1.0``, ZERO singular amplification)."""
    kf = k_samples.detach().float().reshape(-1, k_samples.shape[-1])
    d = int(kf.shape[-1])
    if kf.shape[0] < 2:
        q = torch.eye(d, dtype=torch.float32, device=k_samples.device)
    else:
        kc = kf - kf.mean(dim=0, keepdim=True)
        cov = (kc.t() @ kc) / float(max(1, kc.shape[0] - 1))
        _evals, q = torch.linalg.eigh(cov)
    if use_srft:
        q = q @ make_srft_rotation(d, seed=seed, device=q.device, dtype=torch.float32)
    return q.to(dtype=torch.float32)


def make_orf_qjl_projection(
    d: int,
    qjl_dim: int,
    *,
    seed: int = 20261125,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Orthogonal Random Features QJL matrix ``S = Q_Haar @ diag(chi_d)`` (``E[ip_hat] = <q, r>``).

    Every column of ``S`` has exact ``N(0, I_d)`` marginal distribution so the QJL sign
    inner-product estimator remains strictly unbiased, while blockwise orthogonalization cuts
    estimator variance relative to i.i.d. Gaussian projections.
    """
    d_i, m_i = int(d), int(qjl_dim)
    if d_i <= 0 or m_i <= 0 or (m_i % 8 != 0):
        raise ValueError(f"make_orf_qjl_projection requires d>0 and qjl_dim % 8 == 0, got d={d}, m={qjl_dim}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    blocks: List[torch.Tensor] = []
    n_blk = (m_i + d_i - 1) // d_i
    for _ in range(n_blk):
        a = torch.randn((d_i, d_i), generator=gen, dtype=torch.float32)
        q_mat, r_mat = torch.linalg.qr(a)
        diag_s = torch.sign(torch.diag(r_mat))
        diag_s = torch.where(diag_s == 0, torch.ones_like(diag_s), diag_s)
        q_mat = q_mat * diag_s.unsqueeze(0)
        chi_norms = torch.randn((d_i, d_i), generator=gen, dtype=torch.float32).norm(dim=0)
        blocks.append(q_mat * chi_norms.unsqueeze(0))
    proj = torch.cat(blocks, dim=1)[:, :m_i].contiguous()
    if device is not None:
        proj = proj.to(device=device)
    return proj


def calibrate_srft_2bit_codebook(
    x_samples: Optional[torch.Tensor] = None,
    *,
    d: int,
    seed: int = 20261125,
    group_size: int = 128,
    n_iters: int = 15,
    device: Optional[torch.device] = None,
    rotation: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calibrate orthogonal SRFT rotation (or supplied ``rotation``) + 4-level Lloyd-Max centroids."""
    d_i = int(d)
    gs = int(group_size)
    if d_i % gs != 0:
        raise ValueError(f"d={d_i} must be divisible by group_size={gs}")
    if rotation is not None:
        rot = rotation.detach().float()
        if device is not None:
            rot = rot.to(device=device)
        if rot.shape != (d_i, d_i):
            raise ValueError(f"rotation must have shape ({d_i}, {d_i}), got {tuple(rot.shape)}")
    else:
        rot = make_srft_rotation(d_i, seed=seed, device=device, dtype=torch.float32)
    centroids = torch.tensor(LLOYD_MAX_2BIT_GAUSSIAN, dtype=torch.float32, device=rot.device)

    if x_samples is None or x_samples.numel() == 0:
        return rot, centroids

    xf = x_samples.detach().float().to(device=rot.device).reshape(-1, d_i)
    x_rot = xf @ rot
    xg = x_rot.reshape(-1, gs)
    rms = torch.sqrt(xg.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    z = (xg / rms).reshape(-1)
    if z.numel() >= 16:
        for _ in range(max(1, int(n_iters))):
            dist = (z.unsqueeze(-1) - centroids.unsqueeze(0)).abs()
            assign = dist.argmin(dim=-1)
            new_c = centroids.clone()
            for idx in range(4):
                mask = assign == idx
                if bool(mask.any()):
                    new_c[idx] = z[mask].mean()
            # Enforce strict monotonic ordering & zero-mean symmetry stability
            centroids = torch.sort(new_c).values
    return rot, centroids


def pack_2bit_lloyd_max(
    x_rot: torch.Tensor,
    centroids: Optional[torch.Tensor] = None,
    *,
    group_size: int = 128,
) -> Dict[str, Any]:
    """Pack rotated tensor into 2-bit Lloyd-Max code indices + per-group bfloat16 RMS scales."""
    orig_shape = x_rot.shape
    d = int(orig_shape[-1])
    gs = int(group_size)
    if d % 4 != 0 or d % gs != 0:
        raise ValueError(f"head_dim={d} must be divisible by 4 and group_size={gs}")
    c = (
        torch.tensor(LLOYD_MAX_2BIT_GAUSSIAN, dtype=torch.float32, device=x_rot.device)
        if centroids is None
        else centroids.detach().float().to(device=x_rot.device)
    )
    if c.shape != (4,):
        raise ValueError(f"expected 4 centroids for 2-bit Lloyd-Max, got {tuple(c.shape)}")

    xf = x_rot.float().reshape(-1, d // gs, gs)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    rel_rms = torch.sqrt((xf / amax.clamp_min(1e-30)).pow(2).mean(dim=-1, keepdim=True))
    rms = torch.where(amax > 0.0, amax * rel_rms, torch.full_like(amax, 1e-6)).clamp_min(1e-30)
    z = xf / rms
    q_idx = (z.unsqueeze(-1) - c.view(1, 1, 1, 4)).abs().argmin(dim=-1).to(torch.uint8)
    q4 = q_idx.reshape(-1, d // 4, 4)
    packed = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    return {
        "packed": packed.reshape(*orig_shape[:-1], d // 4),
        "rms": rms.squeeze(-1).to(torch.bfloat16).reshape(*orig_shape[:-1], d // gs),
        "centroids": c.to(torch.float16),
        "group_size": gs,
    }


_BYTE_Q2_LUT_BASE: Optional[torch.Tensor] = None
_BYTE_Q2_LUT_CACHE: Dict[str, torch.Tensor] = {}
_BYTE_QJL_LUT_BASE: Optional[torch.Tensor] = None
_BYTE_QJL_LUT_CACHE: Dict[str, torch.Tensor] = {}


def _get_byte_q2_table(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _BYTE_Q2_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    global _BYTE_Q2_LUT_BASE
    if _BYTE_Q2_LUT_BASE is None:
        b = torch.arange(256, dtype=torch.long)
        _BYTE_Q2_LUT_BASE = torch.stack((b & 0x03, (b >> 2) & 0x03, (b >> 4) & 0x03, (b >> 6) & 0x03), dim=-1)
    tbl = _BYTE_Q2_LUT_BASE.to(device=device)
    _BYTE_Q2_LUT_CACHE[key] = tbl
    return tbl


def _get_byte_qjl_table(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _BYTE_QJL_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    global _BYTE_QJL_LUT_BASE
    if _BYTE_QJL_LUT_BASE is None:
        b = torch.arange(256, dtype=torch.int64).unsqueeze(-1)
        shifts = torch.arange(8, dtype=torch.int64).unsqueeze(0)
        _BYTE_QJL_LUT_BASE = (((b >> shifts) & 0x01).float() * 2.0 - 1.0).contiguous()
    tbl = _BYTE_QJL_LUT_BASE.to(device=device)
    _BYTE_QJL_LUT_CACHE[key] = tbl
    return tbl


def _tensor_sig(t: Optional[torch.Tensor]) -> Optional[Tuple[int, int, Tuple[int, ...], int]]:
    if t is None:
        return None
    return (id(t), int(t.data_ptr()), tuple(int(x) for x in t.shape), int(t._version))


def estimate_qjl_inner_product_fast(
    q: torch.Tensor,
    qjl_pkt: Dict[str, Any],
    proj_mat: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 1-bit TurboQuant QJL residual inner-product correction via 256-entry LUT."""
    dev = q.device
    packed = qjl_pkt["packed"].to(device=dev)
    qjl_dim = int(qjl_pkt["qjl_dim"])
    signs = _get_byte_qjl_table(dev)[packed.to(torch.long)].reshape(*packed.shape[:-1], qjl_dim)
    norms = qjl_pkt["norms"].to(device=dev, dtype=torch.float32)
    q_proj = q.float() @ proj_mat.to(device=dev, dtype=torch.float32)
    raw = q_proj @ signs.transpose(-1, -2)
    scale = math.sqrt(math.pi / 2.0) / float(qjl_dim)
    return raw * norms.unsqueeze(-2) * scale


def unpack_2bit_lloyd_max(pkt: Dict[str, Any]) -> torch.Tensor:
    """Unpack 2-bit Lloyd-Max packet back to rotated float32 coordinates via 256-entry byte LUT."""
    packed = pkt["packed"]
    dev = packed.device
    rms = pkt["rms"].to(device=dev, dtype=torch.float32)
    c = pkt["centroids"].to(device=dev, dtype=torch.float32)
    gs = int(pkt["group_size"])
    d = int(packed.shape[-1]) * 4
    lut = c[_get_byte_q2_table(dev)]  # [256, 4]
    deq = lut[packed.to(torch.long)].reshape(-1, d // gs, gs) * rms.reshape(-1, d // gs, 1)
    return deq.reshape(*packed.shape[:-1], d)


@dataclass
class SRFT2BitPacket:
    """Compressed KV packet for the clean-room ``arXiv:2611.29092`` 2-bit calibrated SRFT baseline."""

    layer_idx: int
    shape: Tuple[int, ...]
    is_exempt: bool
    k_exempt: Optional[torch.Tensor] = None
    v_exempt: Optional[torch.Tensor] = None
    k_2bit: Optional[dict] = None
    v_2bit: Optional[dict] = None
    _cached_v: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_v_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)

    def invalidate_cache(self) -> None:
        self._cached_v = None
        self._cached_v_meta = None

    def get_v_rot_or_exempt(self, device: torch.device) -> torch.Tensor:
        vb = self.v_2bit
        vb_sig = (_tensor_sig(vb.get("packed")), _tensor_sig(vb.get("rms")), _tensor_sig(vb.get("centroids"))) if vb is not None else None
        key = (tuple(int(x) for x in self.shape), str(device), bool(self.is_exempt), _tensor_sig(self.v_exempt), vb_sig)
        if self._cached_v is not None and self._cached_v_meta == key:
            return self._cached_v
        if self.is_exempt:
            assert self.v_exempt is not None
            v_out = self.v_exempt.to(device=device, dtype=torch.float32)
        else:
            assert self.v_2bit is not None
            v_out = unpack_2bit_lloyd_max(self.v_2bit).to(device=device, dtype=torch.float32)
        self._cached_v = v_out
        self._cached_v_meta = key
        return v_out

    def quantized_bytes(self) -> int:
        if self.is_exempt:
            kb = int(self.k_exempt.numel() * self.k_exempt.element_size()) if self.k_exempt is not None else 0
            vb = int(self.v_exempt.numel() * self.v_exempt.element_size()) if self.v_exempt is not None else 0
            return kb + vb

        def _pkt_bytes(p: Optional[dict]) -> int:
            if p is None:
                return 0
            total = 0
            for key in ("packed", "rms", "centroids"):
                val = p.get(key)
                if isinstance(val, torch.Tensor):
                    total += int(val.numel() * val.element_size())
            return total

        return _pkt_bytes(self.k_2bit) + _pkt_bytes(self.v_2bit)

    def effective_bits_per_coord(self) -> float:
        total_coords = 2 * int(math.prod(self.shape))
        if total_coords <= 0:
            return 0.0
        return (self.quantized_bytes() * 8.0) / float(total_coords)


class SRFT2BitBaseline:
    """Clean-room 2-bit calibrated SRFT baseline (``arXiv:2611.29092``) with rotation-domain scoring."""

    def __init__(
        self,
        head_dim: int,
        *,
        group_size: int = 128,
        exempt_layers: Sequence[int] = (0,),
        seed: int = 20261125,
        k_samples: Optional[torch.Tensor] = None,
        v_samples: Optional[torch.Tensor] = None,
    ) -> None:
        self.head_dim = int(head_dim)
        self.group_size = int(group_size)
        self.exempt_layers = tuple(int(i) for i in exempt_layers)
        self.rot_k, self.centroids_k = calibrate_srft_2bit_codebook(
            k_samples, d=self.head_dim, seed=int(seed), group_size=self.group_size
        )
        self.rot_v, self.centroids_v = calibrate_srft_2bit_codebook(
            v_samples, d=self.head_dim, seed=int(seed) + 17, group_size=self.group_size
        )

    def quantize_kv_cache(self, cache: KVCache) -> SRFT2BitPacket:
        """Strictly validate ``type(c) is KVCache`` before quantizing."""
        kv = assert_strict_kv_cache(cache, allow_empty=False)
        return self.quantize(kv.keys, kv.values, layer_idx=kv.layer_idx)

    def quantize(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        layer_idx: int = 1,
    ) -> SRFT2BitPacket:
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(f"expected matching 4D K/V, got k={tuple(k.shape)}, v={tuple(v.shape)}")
        li = int(layer_idx)
        if li in self.exempt_layers:
            ex_dtype = k.dtype if k.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            return SRFT2BitPacket(
                layer_idx=li,
                shape=tuple(int(x) for x in k.shape),
                is_exempt=True,
                k_exempt=k.detach().to(dtype=ex_dtype).clone(),
                v_exempt=v.detach().to(dtype=ex_dtype).clone(),
            )
        rk = self.rot_k.to(device=k.device, dtype=torch.float32)
        rv = self.rot_v.to(device=v.device, dtype=torch.float32)
        k_rot = k.float() @ rk
        v_rot = v.float() @ rv
        return SRFT2BitPacket(
            layer_idx=li,
            shape=tuple(int(x) for x in k.shape),
            is_exempt=False,
            k_2bit=pack_2bit_lloyd_max(k_rot, self.centroids_k, group_size=self.group_size),
            v_2bit=pack_2bit_lloyd_max(v_rot, self.centroids_v, group_size=self.group_size),
        )

    def dequantize(
        self,
        pkt: SRFT2BitPacket,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pkt.is_exempt:
            assert pkt.k_exempt is not None and pkt.v_exempt is not None
            return pkt.k_exempt.to(dtype=out_dtype), pkt.v_exempt.to(dtype=out_dtype)
        assert pkt.k_2bit is not None and pkt.v_2bit is not None
        k_rot = unpack_2bit_lloyd_max(pkt.k_2bit)
        v_rot = unpack_2bit_lloyd_max(pkt.v_2bit)
        rk = self.rot_k.to(device=k_rot.device, dtype=torch.float32)
        rv = self.rot_v.to(device=v_rot.device, dtype=torch.float32)
        return (k_rot @ rk.t()).to(dtype=out_dtype), (v_rot @ rv.t()).to(dtype=out_dtype)

    def score_attention_rot(
        self,
        q: torch.Tensor,
        pkt: SRFT2BitPacket,
        *,
        scaling: Optional[float] = None,
    ) -> torch.Tensor:
        """Rotation-domain scoring (``O(Q D^2 + S D)``, zero ``O(S D^2)`` key dequantization)."""
        if q.ndim != 4:
            raise ValueError(f"expected 4D query [B, H_q, Q, D], got {tuple(q.shape)}")
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q.shape[-1])))
        bsz, h_q, q_len, d = [int(x) for x in q.shape]
        h_kv = int(pkt.shape[1])
        s = int(pkt.shape[2])
        if bsz != int(pkt.shape[0]) or d != self.head_dim or h_q % h_kv != 0:
            raise ValueError(
                f"query/packet mismatch: q={tuple(q.shape)}, pkt={pkt.shape}, head_dim={self.head_dim}"
            )
        n_rep = h_q // h_kv
        if pkt.is_exempt:
            assert pkt.k_exempt is not None
            k_ex = pkt.k_exempt.to(device=q.device, dtype=torch.float32)
            q_grp = q.float().reshape(bsz, h_kv, n_rep * q_len, d)
            return (torch.matmul(q_grp, k_ex.transpose(-1, -2)) * scale).reshape(bsz, h_q, q_len, s)
        assert pkt.k_2bit is not None
        rk = self.rot_k.to(device=q.device, dtype=torch.float32)
        q_rot = q.float() @ rk
        q_grp = q_rot.reshape(bsz, h_kv, n_rep * q_len, d)
        k_rot_hat = unpack_2bit_lloyd_max(pkt.k_2bit).to(device=q.device, dtype=torch.float32)
        return (torch.matmul(q_grp, k_rot_hat.transpose(-1, -2)) * scale).reshape(bsz, h_q, q_len, s)


def _repeat_kv_heads(x: torch.Tensor, h_q: int) -> torch.Tensor:
    h_kv = int(x.shape[1])
    if h_q == h_kv:
        return x
    if h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} not divisible by h_kv={h_kv}")
    return x.repeat_interleave(h_q // h_kv, dim=1)


@dataclass
class SalienceK8V2RotPacket:
    """Compressed KV packet for ``SalienceK8V2Rot`` with optional Layer-0 FP16/BF16 exemption."""

    layer_idx: int
    shape: Tuple[int, ...]
    is_exempt: bool
    k_exempt: Optional[torch.Tensor] = None
    v_exempt: Optional[torch.Tensor] = None
    salient_indices: Optional[torch.Tensor] = None
    bulk_indices: Optional[torch.Tensor] = None
    k_salient_q8: Optional[torch.Tensor] = None
    k_salient_scale: Optional[torch.Tensor] = None
    v_salient_q8: Optional[torch.Tensor] = None
    v_salient_scale: Optional[torch.Tensor] = None
    k_bulk_2bit: Optional[dict] = None
    v_bulk_2bit: Optional[dict] = None
    k_bulk_qjl: Optional[dict] = None
    per_head: bool = True
    prefill_len: int = 0
    recent_len: int = 0
    _cached_v: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _cached_v_meta: Optional[Tuple[Any, ...]] = field(default=None, repr=False, compare=False)

    def invalidate_cache(self) -> None:
        self._cached_v = None
        self._cached_v_meta = None

    def quantized_bytes(self) -> int:
        if self.is_exempt:
            kb = int(self.k_exempt.numel() * self.k_exempt.element_size()) if self.k_exempt is not None else 0
            vb = int(self.v_exempt.numel() * self.v_exempt.element_size()) if self.v_exempt is not None else 0
            return kb + vb

        def _pkt_bytes(pkt: Optional[dict]) -> int:
            if pkt is None:
                return 0
            total = 0
            for key in ("packed", "rms", "centroids", "norms"):
                val = pkt.get(key)
                if isinstance(val, torch.Tensor):
                    total += int(val.numel() * val.element_size())
            return total

        total = (
            _pkt_bytes(self.k_bulk_2bit)
            + _pkt_bytes(self.v_bulk_2bit)
            + _pkt_bytes(self.k_bulk_qjl)
        )
        for t in (
            self.salient_indices,
            self.bulk_indices,
            self.k_salient_q8,
            self.k_salient_scale,
            self.v_salient_q8,
            self.v_salient_scale,
        ):
            if isinstance(t, torch.Tensor):
                total += int(t.numel() * t.element_size())
        return total


def _select_salience_with_sink_and_recent(
    scores: torch.Tensor,
    n_sal: int,
    prefill_len: int,
    recent_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pin prefix sinks ``[0..prefill_len)`` AND recency tail ``[S-recent_len..S)`` plus top middle salience."""
    s = int(scores.shape[-1])
    pf = max(0, min(s, int(prefill_len)))
    rc = max(0, min(s - pf, int(recent_len)))
    n_target = max(pf + rc, min(s, int(n_sal)))
    if rc == 0:
        return _select_indices_with_prefill(scores, n_target, pf)

    # Boost recent positions above any finite middle score while leaving prefill pinned in _select_indices_with_prefill
    boosted = scores.detach().float().clone()
    tail_floor = float(boosted.max().item()) + 100.0 if boosted.numel() > 0 else 100.0
    boosted[..., s - rc :] = tail_floor
    return _select_indices_with_prefill(boosted, n_target, pf)


class SalienceK8V2Rot:
    """Rotation-Domain Salience-K8V2 (orthogonal SRFT K+V, ORF-QJL, Layer-0 exemption & KVCache guard)."""

    def __init__(
        self,
        head_dim: int,
        *,
        salience_frac: float = 0.20,
        group_size: int = 64,
        prefill_len: int = 16,
        recent_len: int = 32,
        per_head: bool = True,
        exempt_layers: Sequence[int] = (0,),
        use_qjl: bool = True,
        qjl_dim: Optional[int] = None,
        rotation_k: Optional[torch.Tensor] = None,
        rotation_v: Optional[torch.Tensor] = None,
        k_samples: Optional[torch.Tensor] = None,
        v_samples: Optional[torch.Tensor] = None,
        seed: int = 20261125,
    ) -> None:
        sf = float(salience_frac)
        if not (0.0 <= sf <= 1.0):
            raise ValueError(f"salience_frac must be in [0.0, 1.0], got {salience_frac}")
        self.head_dim = int(head_dim)
        self.salience_frac = sf
        self.group_size = int(group_size)
        self.prefill_len = max(0, int(prefill_len))
        self.recent_len = max(0, int(recent_len))
        self.per_head = bool(per_head)
        self.exempt_layers = tuple(int(i) for i in exempt_layers)
        self.seed = int(seed)

        if rotation_k is not None:
            self._check_orthogonal(rotation_k, "rotation_k")
        self.rotation_k, self.centroids_k = calibrate_srft_2bit_codebook(
            k_samples,
            d=self.head_dim,
            seed=self.seed,
            group_size=self.group_size,
            rotation=rotation_k,
        )

        if rotation_v is not None:
            self._check_orthogonal(rotation_v, "rotation_v")
        self.rotation_v, self.centroids_v = calibrate_srft_2bit_codebook(
            v_samples,
            d=self.head_dim,
            seed=self.seed + 101,
            group_size=self.group_size,
            rotation=rotation_v,
        )

        if use_qjl:
            eff_m = int(qjl_dim) if qjl_dim is not None else max(64, ((self.head_dim + 7) // 8) * 8)
            self.qjl_proj: Optional[torch.Tensor] = make_orf_qjl_projection(
                self.head_dim, eff_m, seed=self.seed + 303
            )
        else:
            self.qjl_proj = None

    @staticmethod
    def _check_orthogonal(mat: torch.Tensor, name: str) -> None:
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"{name} must be square 2D orthogonal matrix, got {tuple(mat.shape)}")
        mf = mat.detach().float()
        err = float((mf @ mf.t() - torch.eye(mf.shape[0], device=mf.device)).abs().max().item())
        if err > 1e-3:
            raise ValueError(
                f"{name} must be strictly orthogonal (R @ R^T = I, max_err={err:.3e}); "
                "non-orthogonal whitening amplifies quantization noise."
            )

    def quantize_kv_cache(self, cache: KVCache) -> SalienceK8V2RotPacket:
        """Quantize a strictly typed ``KVCache`` (rejecting GDN/Mamba caches via ``type(c) is not KVCache``)."""
        kv = assert_strict_kv_cache(cache, allow_empty=False)
        return self.quantize(kv.keys, kv.values, layer_idx=kv.layer_idx)

    def quantize(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        salience_scores: Optional[torch.Tensor] = None,
        *,
        layer_idx: int = 1,
        prefill_len: Optional[int] = None,
        recent_len: Optional[int] = None,
    ) -> SalienceK8V2RotPacket:
        """Compress ``[B, H, S, D]`` K/V into orthogonal-rotated INT8 salient + 2-bit SRFT bulk + ORF-QJL."""
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(f"expected matching 4D K/V shapes, got k={tuple(k.shape)}, v={tuple(v.shape)}")
        b, h, s, d = k.shape
        if d != self.head_dim:
            raise ValueError(f"head_dim mismatch: got {d}, expected {self.head_dim}")
        if s < 1:
            raise ValueError(f"sequence length must be >= 1, got {s}")

        li = int(layer_idx)
        pf = self.prefill_len if prefill_len is None else max(0, min(s, int(prefill_len)))
        rc = self.recent_len if recent_len is None else max(0, min(s - pf, int(recent_len)))

        if li in self.exempt_layers:
            ex_dtype = k.dtype if k.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            return SalienceK8V2RotPacket(
                layer_idx=li,
                shape=(int(b), int(h), int(s), int(d)),
                is_exempt=True,
                k_exempt=k.detach().to(dtype=ex_dtype).clone(),
                v_exempt=v.detach().to(dtype=ex_dtype).clone(),
                per_head=self.per_head,
                prefill_len=pf,
                recent_len=rc,
            )

        rk = self.rotation_k.to(device=k.device, dtype=torch.float32)
        rv = self.rotation_v.to(device=v.device, dtype=torch.float32)
        k_rot = k.float() @ rk
        v_rot = v.float() @ rv

        n_sal = max(1, min(s, int(round(self.salience_frac * s)))) if self.salience_frac > 0.0 else 0
        n_sal = max(n_sal, pf + rc)

        if self.per_head:
            if salience_scores is None:
                scores = k.float().norm(dim=-1)
            elif salience_scores.shape == (b, h, s):
                scores = salience_scores.float().to(device=k.device)
            elif salience_scores.shape == (1, h, s):
                scores = salience_scores.float().to(device=k.device).expand(b, h, s)
            elif salience_scores.ndim == 2 and salience_scores.shape == (b, s):
                scores = salience_scores.float().to(device=k.device).unsqueeze(1).expand(b, h, s)
            elif salience_scores.ndim == 2 and salience_scores.shape == (h, s):
                scores = salience_scores.float().to(device=k.device).unsqueeze(0).expand(b, h, s)
            elif salience_scores.ndim == 1 and salience_scores.shape == (s,):
                scores = salience_scores.float().to(device=k.device).view(1, 1, s).expand(b, h, s)
            else:
                raise ValueError(
                    f"Unsupported per_head salience_scores shape {tuple(salience_scores.shape)} for {(b, h, s)}"
                )
            sal_idx, bulk_idx = _select_salience_with_sink_and_recent(scores, n_sal, pf, rc)
            n_sal_eff = int(sal_idx.shape[-1])
            n_bulk_eff = int(bulk_idx.shape[-1])
            if n_sal_eff > 0:
                s_exp = sal_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                k_sal = torch.gather(k_rot, -2, s_exp)
                v_sal = torch.gather(v_rot, -2, s_exp)
                k_sal_scale = k_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                v_sal_scale = v_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                k_sal_q8 = torch.round(k_sal / k_sal_scale).clamp(-127, 127).to(torch.int8)
                v_sal_q8 = torch.round(v_sal / v_sal_scale).clamp(-127, 127).to(torch.int8)
            else:
                k_sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                v_sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                k_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
                v_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
            if n_bulk_eff > 0:
                b_exp = bulk_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                k_bulk = torch.gather(k_rot, -2, b_exp)
                v_bulk = torch.gather(v_rot, -2, b_exp)
                k_bulk_2bit: Optional[dict] = pack_2bit_lloyd_max(k_bulk, self.centroids_k, group_size=self.group_size)
                v_bulk_2bit: Optional[dict] = pack_2bit_lloyd_max(v_bulk, self.centroids_v, group_size=self.group_size)
            else:
                k_bulk = torch.empty((b, h, 0, d), dtype=torch.float32, device=k.device)
                k_bulk_2bit, v_bulk_2bit = None, None
        else:
            if salience_scores is None:
                scores_1d = k.float().norm(dim=-1).mean(dim=(0, 1))
            else:
                scores_1d = salience_scores.float().reshape(-1, s).mean(dim=0).to(device=k.device)
            sal_idx, bulk_idx = _select_salience_with_sink_and_recent(scores_1d, n_sal, pf, rc)
            if sal_idx.numel() > 0:
                k_sal = k_rot.index_select(-2, sal_idx)
                v_sal = v_rot.index_select(-2, sal_idx)
                k_sal_scale = k_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                v_sal_scale = v_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                k_sal_q8 = torch.round(k_sal / k_sal_scale).clamp(-127, 127).to(torch.int8)
                v_sal_q8 = torch.round(v_sal / v_sal_scale).clamp(-127, 127).to(torch.int8)
            else:
                k_sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                v_sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                k_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
                v_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
            if bulk_idx.numel() > 0:
                k_bulk = k_rot.index_select(-2, bulk_idx)
                v_bulk = v_rot.index_select(-2, bulk_idx)
                k_bulk_2bit = pack_2bit_lloyd_max(k_bulk, self.centroids_k, group_size=self.group_size)
                v_bulk_2bit = pack_2bit_lloyd_max(v_bulk, self.centroids_v, group_size=self.group_size)
            else:
                k_bulk = torch.empty((b, h, 0, d), dtype=torch.float32, device=k.device)
                k_bulk_2bit, v_bulk_2bit = None, None

        k_bulk_qjl: Optional[dict] = None
        if self.qjl_proj is not None and k_bulk_2bit is not None and k_bulk.shape[-2] > 0:
            residual = k_bulk - unpack_2bit_lloyd_max(k_bulk_2bit).float()
            k_bulk_qjl = pack_1bit_qjl_residual(residual, self.qjl_proj.to(device=k.device))

        return SalienceK8V2RotPacket(
            layer_idx=li,
            shape=(int(b), int(h), int(s), int(d)),
            is_exempt=False,
            salient_indices=sal_idx.to(torch.int32),
            bulk_indices=bulk_idx.to(torch.int32),
            k_salient_q8=k_sal_q8,
            k_salient_scale=k_sal_scale.to(torch.bfloat16),
            v_salient_q8=v_sal_q8,
            v_salient_scale=v_sal_scale.to(torch.bfloat16),
            k_bulk_2bit=k_bulk_2bit,
            v_bulk_2bit=v_bulk_2bit,
            k_bulk_qjl=k_bulk_qjl,
            per_head=self.per_head,
            prefill_len=pf,
            recent_len=rc,
        )

    def _assemble_rotated_k(self, pkt: SalienceK8V2RotPacket, *, device: torch.device) -> torch.Tensor:
        d = int(pkt.shape[-1])
        k_rot = torch.zeros(pkt.shape, dtype=torch.float32, device=device)
        assert pkt.bulk_indices is not None and pkt.salient_indices is not None
        assert pkt.k_salient_q8 is not None and pkt.k_salient_scale is not None
        if pkt.per_head:
            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.shape[-1] > 0:
                k_b = unpack_2bit_lloyd_max(pkt.k_bulk_2bit).float().to(device=device)
                b_idx = pkt.bulk_indices.to(dtype=torch.long, device=device).unsqueeze(-1).expand(-1, -1, -1, d)
                k_rot.scatter_(-2, b_idx, k_b)
            if pkt.salient_indices.shape[-1] > 0:
                k_s = pkt.k_salient_q8.float().to(device=device) * pkt.k_salient_scale.float().to(device=device)
                s_idx = pkt.salient_indices.to(dtype=torch.long, device=device).unsqueeze(-1).expand(-1, -1, -1, d)
                k_rot.scatter_(-2, s_idx, k_s)
        else:
            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.numel() > 0:
                k_b = unpack_2bit_lloyd_max(pkt.k_bulk_2bit).float().to(device=device)
                k_rot.index_copy_(-2, pkt.bulk_indices.to(dtype=torch.long, device=device), k_b)
            if pkt.salient_indices.numel() > 0:
                k_s = pkt.k_salient_q8.float().to(device=device) * pkt.k_salient_scale.float().to(device=device)
                k_rot.index_copy_(-2, pkt.salient_indices.to(dtype=torch.long, device=device), k_s)
        return k_rot

    def _assemble_rotated_v(self, pkt: SalienceK8V2RotPacket, *, device: torch.device) -> torch.Tensor:
        vb = pkt.v_bulk_2bit
        vb_sig = (_tensor_sig(vb.get("packed")), _tensor_sig(vb.get("rms")), _tensor_sig(vb.get("centroids"))) if vb is not None else None
        cache_key = (
            tuple(int(x) for x in pkt.shape),
            str(device),
            bool(pkt.is_exempt),
            bool(pkt.per_head),
            _tensor_sig(pkt.v_exempt),
            _tensor_sig(pkt.v_salient_q8),
            _tensor_sig(pkt.v_salient_scale),
            _tensor_sig(pkt.salient_indices),
            _tensor_sig(pkt.bulk_indices),
            vb_sig,
        )
        if pkt._cached_v is not None and pkt._cached_v_meta == cache_key:
            return pkt._cached_v

        if pkt.is_exempt:
            assert pkt.v_exempt is not None
            v_rot = pkt.v_exempt.to(device=device, dtype=torch.float32)
            pkt._cached_v = v_rot
            pkt._cached_v_meta = cache_key
            return v_rot

        d = int(pkt.shape[-1])
        v_rot = torch.zeros(pkt.shape, dtype=torch.float32, device=device)
        assert pkt.bulk_indices is not None and pkt.salient_indices is not None
        assert pkt.v_salient_q8 is not None and pkt.v_salient_scale is not None
        if pkt.per_head:
            if pkt.v_bulk_2bit is not None and pkt.bulk_indices.shape[-1] > 0:
                v_b = unpack_2bit_lloyd_max(pkt.v_bulk_2bit).float().to(device=device)
                b_idx = pkt.bulk_indices.to(dtype=torch.long, device=device).unsqueeze(-1).expand(-1, -1, -1, d)
                v_rot.scatter_(-2, b_idx, v_b)
            if pkt.salient_indices.shape[-1] > 0:
                v_s = pkt.v_salient_q8.float().to(device=device) * pkt.v_salient_scale.float().to(device=device)
                s_idx = pkt.salient_indices.to(dtype=torch.long, device=device).unsqueeze(-1).expand(-1, -1, -1, d)
                v_rot.scatter_(-2, s_idx, v_s)
        else:
            if pkt.v_bulk_2bit is not None and pkt.bulk_indices.numel() > 0:
                v_b = unpack_2bit_lloyd_max(pkt.v_bulk_2bit).float().to(device=device)
                v_rot.index_copy_(-2, pkt.bulk_indices.to(dtype=torch.long, device=device), v_b)
            if pkt.salient_indices.numel() > 0:
                v_s = pkt.v_salient_q8.float().to(device=device) * pkt.v_salient_scale.float().to(device=device)
                v_rot.index_copy_(-2, pkt.salient_indices.to(dtype=torch.long, device=device), v_s)
        pkt._cached_v = v_rot
        pkt._cached_v_meta = cache_key
        return v_rot

    def append(
        self,
        pkt: SalienceK8V2RotPacket,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> SalienceK8V2RotPacket:
        """Append new ``[B, H_kv, S_new, D]`` K/V tokens as INT8 rotated salient (or BF16 exempt) and invalidate V cache."""
        if k_new.ndim != 4 or v_new.shape != k_new.shape:
            raise ValueError(f"expected matching 4D K/V shapes, got k={tuple(k_new.shape)}, v={tuple(v_new.shape)}")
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
            pkt.shape = (b, h, s_old + s_new, d)
            return pkt

        assert pkt.salient_indices is not None
        assert pkt.k_salient_q8 is not None and pkt.k_salient_scale is not None
        assert pkt.v_salient_q8 is not None and pkt.v_salient_scale is not None
        dev = pkt.salient_indices.device
        rk = self.rotation_k.to(device=k_new.device, dtype=torch.float32)
        rv = self.rotation_v.to(device=v_new.device, dtype=torch.float32)
        k_rot = (k_new.float() @ rk).to(device=dev)
        v_rot = (v_new.float() @ rv).to(device=dev)
        k_sc = (k_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0)
        v_sc = (v_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0)
        k_q8 = torch.round(k_rot / k_sc).clamp(-127, 127).to(torch.int8)
        v_q8 = torch.round(v_rot / v_sc).clamp(-127, 127).to(torch.int8)
        new_pos = torch.arange(s_old, s_old + s_new, dtype=torch.int32, device=dev)
        if pkt.per_head:
            new_pos = new_pos.view(1, 1, s_new).expand(b, h, s_new)
        pkt.salient_indices = torch.cat((pkt.salient_indices, new_pos), dim=-1)
        pkt.k_salient_q8 = torch.cat((pkt.k_salient_q8, k_q8), dim=-2)
        pkt.k_salient_scale = torch.cat((pkt.k_salient_scale, k_sc.to(pkt.k_salient_scale.dtype)), dim=-2)
        pkt.v_salient_q8 = torch.cat((pkt.v_salient_q8, v_q8), dim=-2)
        pkt.v_salient_scale = torch.cat((pkt.v_salient_scale, v_sc.to(pkt.v_salient_scale.dtype)), dim=-2)
        pkt.shape = (b, h, s_old + s_new, d)
        return pkt

    def dequantize(
        self,
        pkt: SalienceK8V2RotPacket,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Explicit full ``O(S D^2)`` reconstruction for offline telemetry only (never used in attention)."""
        if pkt.is_exempt:
            assert pkt.k_exempt is not None and pkt.v_exempt is not None
            return pkt.k_exempt.to(dtype=out_dtype), pkt.v_exempt.to(dtype=out_dtype)
        dev = pkt.salient_indices.device if pkt.salient_indices is not None else self.rotation_k.device
        k_rot = self._assemble_rotated_k(pkt, device=dev)
        v_rot = self._assemble_rotated_v(pkt, device=dev)
        rk = self.rotation_k.to(device=dev, dtype=torch.float32)
        rv = self.rotation_v.to(device=dev, dtype=torch.float32)
        return (k_rot @ rk.t()).to(dtype=out_dtype), (v_rot @ rv.t()).to(dtype=out_dtype)

    def score_attention_rot(
        self,
        q: torch.Tensor,
        pkt: SalienceK8V2RotPacket,
        *,
        scaling: Optional[float] = None,
    ) -> torch.Tensor:
        """Rotation-domain single-Query scoring (``O(Q D^2 + S D)``, zero ``O(S D^2)`` ``dequantize``).

        Because ``R_K`` is strictly orthogonal, ``<q, k> = <q R_K, k R_K>``. Only ``q``
        (``Q_len=1`` in decode) is multiplied by ``R_K``; cached ``K`` and QJL residuals are
        scored directly inside the rotated domain without inverse-rotating ``S`` keys.
        """
        if q.ndim != 4:
            raise ValueError(f"expected 4D query [B, H_q, Q, D], got {tuple(q.shape)}")
        dev = q.device
        bsz = int(q.shape[0])
        h_q = int(q.shape[1])
        h_kv = int(pkt.shape[1])
        s = int(pkt.shape[2])
        q_len = int(q.shape[-2])
        if bsz != int(pkt.shape[0]) or int(q.shape[-1]) != self.head_dim or h_q % h_kv != 0:
            raise ValueError(
                f"query/packet mismatch: q={tuple(q.shape)}, pkt={pkt.shape}, head_dim={self.head_dim}"
            )
        n_rep = h_q // h_kv
        scale = float(scaling) if scaling is not None else 1.0

        if pkt.is_exempt:
            assert pkt.k_exempt is not None
            k_ex = pkt.k_exempt.to(device=dev, dtype=torch.float32)
            q_grp = q.float().reshape(bsz, h_kv, n_rep * q_len, self.head_dim)
            return (torch.matmul(q_grp, k_ex.transpose(-1, -2)) * scale).reshape(bsz, h_q, q_len, s)

        rk = self.rotation_k.to(device=dev, dtype=torch.float32)
        q_rot = q.float() @ rk  # O(Q D^2), NOT O(S D^2)!
        q_grp = q_rot.reshape(bsz, h_kv, n_rep * q_len, self.head_dim)
        scores = torch.zeros((bsz, h_kv, n_rep * q_len, s), dtype=torch.float32, device=dev)

        assert pkt.salient_indices is not None and pkt.bulk_indices is not None
        assert pkt.k_salient_q8 is not None and pkt.k_salient_scale is not None

        if pkt.per_head:
            # Batched [B, h_kv, ...] scoring across all KV heads (zero Python per-head loop)
            if pkt.salient_indices.shape[-1] > 0:
                k_sal = (
                    pkt.k_salient_q8.float().to(device=dev)
                    * pkt.k_salient_scale.float().to(device=dev)
                )  # [B, h_kv, N_sal, D]
                sc_sal = torch.matmul(q_grp, k_sal.transpose(-1, -2))  # [B, h_kv, n_rep*Q, N_sal]
                s_idx = pkt.salient_indices.to(dtype=torch.long, device=dev).unsqueeze(-2).expand(
                    bsz, h_kv, n_rep * q_len, -1
                )
                scores.scatter_add_(-1, s_idx, sc_sal)

            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.shape[-1] > 0:
                k_b = unpack_2bit_lloyd_max(pkt.k_bulk_2bit).to(device=dev, dtype=torch.float32)  # [B, h_kv, N_bulk, D]
                sc_bulk = torch.matmul(q_grp, k_b.transpose(-1, -2))
                if pkt.k_bulk_qjl is not None and self.qjl_proj is not None:
                    sc_bulk = sc_bulk + estimate_qjl_inner_product_fast(
                        q_grp, pkt.k_bulk_qjl, self.qjl_proj
                    )
                b_idx = pkt.bulk_indices.to(dtype=torch.long, device=dev).unsqueeze(-2).expand(
                    bsz, h_kv, n_rep * q_len, -1
                )
                scores.scatter_add_(-1, b_idx, sc_bulk)
        else:
            if pkt.salient_indices.numel() > 0:
                k_sal = (
                    pkt.k_salient_q8.float().to(device=dev) * pkt.k_salient_scale.float().to(device=dev)
                )  # [B, h_kv, N_sal, D]
                sc_sal = torch.matmul(q_grp, k_sal.transpose(-1, -2))
                s_idx = pkt.salient_indices.to(dtype=torch.long, device=dev)
                scores.index_add_(-1, s_idx, sc_sal)
            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.numel() > 0:
                k_b = unpack_2bit_lloyd_max(pkt.k_bulk_2bit).to(device=dev, dtype=torch.float32)
                sc_bulk = torch.matmul(q_grp, k_b.transpose(-1, -2))
                if pkt.k_bulk_qjl is not None and self.qjl_proj is not None:
                    sc_bulk = sc_bulk + estimate_qjl_inner_product_fast(q_grp, pkt.k_bulk_qjl, self.qjl_proj)
                b_idx = pkt.bulk_indices.to(dtype=torch.long, device=dev)
                scores.index_add_(-1, b_idx, sc_bulk)

        return (scores * scale).reshape(bsz, h_q, q_len, s)

    def forward_attention_rot(
        self,
        q: torch.Tensor,
        pkt: SalienceK8V2RotPacket,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        scaling: Optional[float] = None,
        causal: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """End-to-end attention output in rotated space: ``O(Q D^2 + S D)`` (cached V, single output inverse rotation)."""
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q.shape[-1])))
        scores = self.score_attention_rot(q, pkt, scaling=scale)
        bsz = int(q.shape[0])
        h_q = int(q.shape[1])
        h_kv = int(pkt.shape[1])
        n_rep = h_q // h_kv
        q_len = int(q.shape[-2])
        kv_len = int(pkt.shape[-2])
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
        v_cached = self._assemble_rotated_v(pkt, device=q.device)  # [B, h_kv, S, D], cached across decode steps
        out_mat = torch.matmul(probs_grp, v_cached).reshape(bsz, h_q, q_len, self.head_dim)
        if pkt.is_exempt:
            return out_mat.to(dtype=q.dtype), probs

        rv = self.rotation_v.to(device=q.device, dtype=torch.float32)
        out = out_mat @ rv.t()  # O(Q D^2), NOT O(S D^2)!
        return out.to(dtype=q.dtype), probs


def _run_selftest() -> int:
    """Pure-CPU verification of unbiasedness, MSE bounds, PPL preservation, O(Q D^2) scoring & cache guards."""
    from types import SimpleNamespace
    from transformers import AutoConfig, DynamicCache, LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

    torch.manual_seed(20261125)

    # 1. Strict `type(c) is not KVCache` guard assertions (rejecting GDN/Mamba subclasses & layers)
    class GDNCache(KVCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.recurrent_states = torch.zeros(1)

    class MambaCache(KVCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.conv_states = torch.zeros(1)

    class SubclassOnlyKVCache(KVCache):
        pass

    k_t = torch.randn(1, 4, 64, 64)
    v_t = torch.randn(1, 4, 64, 64)
    good_kv = KVCache(k_t, v_t, layer_idx=1)
    assert assert_strict_kv_cache(good_kv, allow_empty=False) is good_kv

    for bad in (
        GDNCache(k_t, v_t, layer_idx=1),
        MambaCache(k_t, v_t, layer_idx=1),
        SubclassOnlyKVCache(k_t, v_t, layer_idx=1),
        SimpleNamespace(keys=k_t, values=v_t, recurrent_states=torch.zeros(1)),
    ):
        assert isinstance(bad, KVCache) or hasattr(bad, "recurrent_states")
        try:
            assert_strict_kv_cache(bad)
            raise AssertionError(f"Expected TypeError for {type(bad).__name__}")
        except TypeError:
            pass

    rot_mod = SalienceK8V2Rot(64, salience_frac=0.2, group_size=32, prefill_len=8, recent_len=8)
    pkt_kv = rot_mod.quantize_kv_cache(good_kv)
    assert not pkt_kv.is_exempt
    for bad in (GDNCache(k_t, v_t, layer_idx=1), MambaCache(k_t, v_t, layer_idx=1)):
        try:
            rot_mod.quantize_kv_cache(bad)
            raise AssertionError(f"Expected TypeError from quantize_kv_cache on {type(bad).__name__}")
        except TypeError:
            pass

    # Verify hybrid DynamicCache filtering on local Qwen3.5-4B & Granite-4.0-H-Micro configs
    repo = Path(__file__).resolve().parents[2]
    for cname, exp_skip_min in (("Qwen3.5-4B", 24), ("granite-4.0-h-micro", 36)):
        mdir = repo / "models" / cname
        if mdir.is_dir():
            hcfg = AutoConfig.from_pretrained(str(mdir), local_files_only=True)
            tcfg = getattr(hcfg, "text_config", hcfg)
            hdc = DynamicCache(config=tcfg)
            q_layers, skip_layers = filter_hybrid_kv_layers(hdc, exempt_layers=(0,))
            assert len(skip_layers) >= exp_skip_min
            assert all(type(hdc.layers[i]).__name__ == "DynamicLayer" for i in q_layers)
            assert all(not hasattr(hdc.layers[i], "recurrent_states") for i in q_layers)

    # 2. Layer-0 FP16/BF16 exemption check
    pkt_l0 = rot_mod.quantize(k_t.to(torch.bfloat16), v_t.to(torch.bfloat16), layer_idx=0)
    assert pkt_l0.is_exempt is True
    k0_hat, v0_hat = rot_mod.dequantize(pkt_l0, out_dtype=torch.bfloat16)
    assert torch.equal(k0_hat, k_t.to(torch.bfloat16)) and torch.equal(v0_hat, v_t.to(torch.bfloat16))

    # 3. Inner-product unbiasedness & MSE bounds (ORF-QJL + SalienceK8V2Rot vs true <q, k>)
    d = 128
    q_mc = torch.randn(4, 16, d)
    r_mc = torch.randn(4, 64, d) * 0.35
    orf_s = make_orf_qjl_projection(d, 256, seed=99)
    # Monte Carlo expectation over 20 independent ORF seeds for unbiasedness check
    mc_sum = torch.zeros(4, 16, 64)
    for m_seed in range(20):
        s_m = make_orf_qjl_projection(d, 256, seed=1000 + m_seed)
        pkt_m = pack_1bit_qjl_residual(r_mc, s_m)
        mc_sum += estimate_qjl_inner_product(q_mc, pkt_m, s_m)
    mc_mean = mc_sum / 20.0
    true_ip = q_mc @ r_mc.transpose(-1, -2)
    mc_bias = float((mc_mean - true_ip).mean().abs().item())
    mc_cos = float(F.cosine_similarity(mc_mean.reshape(1, -1), true_ip.reshape(1, -1), dim=-1).item())
    assert mc_bias < 0.05 and mc_cos > 0.98, f"QJL unbiasedness check failed: bias={mc_bias}, cos={mc_cos}"

    # Anisotropic / heavy-outlier KV MSE & attention KL test + zero O(S D^2) dequantize check
    torch.manual_seed(20261125)
    from . import salience_k8v2 as broken_skv

    b, h_kv, h_q, s_len = 1, 2, 6, 128
    k_aniso = torch.randn(b, h_kv, s_len, d)
    k_aniso[..., :4] *= 15.0  # strong channel outliers
    v_aniso = torch.randn(b, h_kv, s_len, d)
    v_aniso[..., :4] *= 10.0
    q_aniso = torch.randn(b, h_q, 4, d)
    q_aniso[..., :4] *= 4.0

    rot_128 = SalienceK8V2Rot(d, salience_frac=0.20, group_size=64, prefill_len=8, recent_len=16, per_head=True)
    pkt_an = rot_128.quantize(k_aniso, v_aniso, layer_idx=2)

    # Verify rotation-domain scoring matches dequantize reference (when QJL disabled) within float rounding
    rot_noqjl = SalienceK8V2Rot(d, salience_frac=0.20, group_size=64, prefill_len=8, recent_len=16, per_head=True, use_qjl=False)
    pkt_nq = rot_noqjl.quantize(k_aniso, v_aniso, layer_idx=2)
    kh_nq, _vh_nq = rot_noqjl.dequantize(pkt_nq, out_dtype=torch.float32)
    sc_nq_deq = (q_aniso.float() @ _repeat_kv_heads(kh_nq, h_q).transpose(-1, -2)) / math.sqrt(d)
    sc_nq_rot = rot_noqjl.score_attention_rot(q_aniso, pkt_nq, scaling=1.0 / math.sqrt(d))
    assert float((sc_nq_deq - sc_nq_rot).abs().max().item()) < 1e-4

    # Prove rotation-domain scoring NEVER calls dequantize()
    orig_deq = rot_128.dequantize
    def _forbid_dequant(*_a, **_kw):
        raise AssertionError("score_attention_rot / forward_attention_rot must NOT call O(S D^2) dequantize!")
    rot_128.dequantize = _forbid_dequant  # type: ignore[method-assign]
    try:
        sc_rot = rot_128.score_attention_rot(q_aniso, pkt_an, scaling=1.0 / math.sqrt(d))
        out_rot, probs_rot = rot_128.forward_attention_rot(q_aniso, pkt_an, scaling=1.0 / math.sqrt(d))
    finally:
        rot_128.dequantize = orig_deq  # type: ignore[method-assign]

    sc_true = (q_aniso.float() @ _repeat_kv_heads(k_aniso.float(), h_q).transpose(-1, -2)) / math.sqrt(d)
    p_true = F.softmax(sc_true, dim=-1)
    attn_kl = float((p_true * (p_true.clamp_min(1e-12).log() - probs_rot.clamp_min(1e-12).log())).sum(-1).mean())
    dot_mse = float((sc_rot - sc_true).pow(2).mean().item())
    out_true = p_true @ _repeat_kv_heads(v_aniso.float(), h_q)
    out_cos = float(F.cosine_similarity(out_rot.reshape(1, -1), out_true.reshape(1, -1), dim=-1).item())

    # Compare against broken NOVA+QJL on identical outlier KV inputs
    wf_b, wi_b = broken_skv.compute_nova_kv_transform(k_aniso, q_aniso, ridge=1e-4, use_hadamard=True)
    bc_an = broken_skv.SalienceK8V2Cache(
        salience_frac=0.15, group_size=32, rotation_q=wf_b, inv_rotation_q=wi_b,
        prefill_len=8, per_head=True, qjl_proj=broken_skv.make_qjl_projection(d, 64, seed=20261125),
    )
    bp_an = bc_an.quantize(k_aniso, v_aniso)
    bsc_an = bc_an.score_attention_with_qjl(q_aniso.reshape(1, h_kv, -1, d), bp_an).reshape(1, h_q, 4, s_len) / math.sqrt(d)
    broken_dot_mse = float((bsc_an - sc_true).pow(2).mean().item())
    assert attn_kl < 0.08 and out_cos > 0.94 and dot_mse < broken_dot_mse * 0.20, (
        f"KL/MSE/out_cos failed: kl={attn_kl}, out_cos={out_cos}, dot_mse={dot_mse}, broken_mse={broken_dot_mse}"
    )

    # 4. 2-bit calibrated SRFT baseline helper check (arXiv:2611.29092)
    srft_base = SRFT2BitBaseline(d, group_size=128, exempt_layers=(0,), k_samples=k_aniso, v_samples=v_aniso)
    rot_orth_err = float((srft_base.rot_k @ srft_base.rot_k.t() - torch.eye(d)).abs().max().item())
    assert rot_orth_err < 1e-5
    pkt_srft = srft_base.quantize(k_aniso, v_aniso, layer_idx=1)
    assert 2.0 <= pkt_srft.effective_bits_per_coord() <= 2.20
    sc_srft = srft_base.score_attention_rot(q_aniso, pkt_srft, scaling=1.0 / math.sqrt(d))
    srft_dot_cos = float(F.cosine_similarity(sc_srft.reshape(1, -1), sc_true.reshape(1, -1), dim=-1).item())
    assert srft_dot_cos > 0.90, f"SRFT baseline dot cos too low: {srft_dot_cos}"
    assert srft_base.quantize_kv_cache(KVCache(k_aniso, v_aniso, layer_idx=0)).is_exempt is True

    # 5. Multi-layer RoPE associative-recall PPL preservation test (SalienceK8V2Rot vs broken NOVA+QJL vs exact)
    # Construct a 3-layer Llama block whose continuation next-token predictions depend critically on
    # attending back to quantized prefix K/V rows under realistic ill-conditioned Sigma_Q (cond ~ 1000).
    lcfg = LlamaConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
    )
    lmod = LlamaForCausalLM(lcfg).eval()
    prefix_n = 128
    total_n = 144
    # Deterministic prefix tokens and continuation tokens recalling earlier prefix positions
    torch.manual_seed(20261125)
    tok_ids = torch.randint(0, 128, (1, total_n))
    # Build sharp retrieval keys/values across layers 1 & 2 where q_cont attends to target prefix key idx_t
    targets_pos = torch.tensor([(i * 5 + 8) % (prefix_n - 16) + 8 for i in range(total_n - prefix_n)], dtype=torch.long)
    # Continuation targets: predict tok_ids[0, targets_pos]
    for ci, p_ref in enumerate(targets_pos.tolist()):
        if prefix_n + ci + 1 < total_n:
            tok_ids[0, prefix_n + ci + 1] = tok_ids[0, p_ref]

    def _run_synthetic_ppl(mode: str) -> float:
        torch.manual_seed(777)
        x = torch.randn(1, total_n, 256) * 0.25
        # Calibration queries matching Hermes-3B anisotropy: cond(Sigma_Q) ~ 1400 (sqrt(cond) ~ 36)
        q_cal = torch.randn(1, 4, 32, 64) * 0.08
        q_cal[..., :4] *= 36.0
        scale_e = 1.0 / math.sqrt(64.0)
        rot_mgr = SalienceK8V2Rot(64, salience_frac=0.12, group_size=32, prefill_len=4, recent_len=8, exempt_layers=(0,))
        srft_mgr = SRFT2BitBaseline(64, group_size=64, exempt_layers=(0,))
        qjl_bad = broken_skv.make_qjl_projection(64, 32, seed=7)

        # Layer-0 -> Layer-2 pass: Layer 2 performs exact/quantized associative retrieval from prefix [0..128)
        for li in range(3):
            ly = lmod.model.layers[li]
            if li < 2:
                # Standard residual mixing with Layer-0 exempt in rot/srft
                q = torch.randn(1, 4, total_n, 64) * 0.2
                q[..., :4] *= 3.5
                k = torch.randn(1, 2, total_n, 64) * 0.2
                k[..., :4] *= 3.5
                v = torch.randn(1, 2, total_n, 64) * 0.2
                pos = torch.arange(total_n).unsqueeze(0)
                cos_e, sin_e = lmod.model.rotary_emb(x, pos)
                q, k = apply_rotary_pos_emb(q, k, cos_e, sin_e)
            else:
                # Retrieval layer: apply RoPE first to keys, then set continuation queries in post-RoPE space
                # to recall target prefix keys (matching real retrieval heads where Q_rope aligns with K_rope)
                pos = torch.arange(total_n).unsqueeze(0)
                cos_e, sin_e = lmod.model.rotary_emb(x, pos)
                k_base = torch.randn(1, 2, total_n, 64) * 0.35
                k_base[..., :4] *= 6.0
                for j in range(prefix_n):
                    k_base[:, :, j, 8 + (j % 48)] += 4.5
                q_base = torch.randn(1, 4, total_n, 64) * 0.15
                q_base[..., :4] *= 4.0
                q, k = apply_rotary_pos_emb(q_base, k_base, cos_e, sin_e)
                for ci, p_ref in enumerate(targets_pos.tolist()):
                    q[:, :, prefix_n + ci, :] = k[:, 0:1, p_ref, :].expand(1, 4, 64) * 1.4
                # Value encodes target token one-hot into first 64 dims -> directly read by lm_head
                v = torch.zeros(1, 2, total_n, 64)
                for j in range(total_n):
                    v[:, :, j, int(tok_ids[0, j]) % 64] = 8.0
                    v[:, :, j, (int(tok_ids[0, j]) // 64) * 2 + 60] += 4.0

            causal = torch.triu(torch.full((total_n, total_n), -1e9), diagonal=1)
            if mode == "exact":
                prb = F.softmax((q @ _repeat_kv_heads(k, 4).transpose(-1, -2)) * scale_e + causal, dim=-1)
                out = (prb @ _repeat_kv_heads(v, 4)).transpose(1, 2).reshape(1, total_n, 256)
            elif mode == "rot":
                pkt_l = rot_mgr.quantize(k[:, :, :prefix_n], v[:, :, :prefix_n], layer_idx=li)
                sc_pre = rot_mgr.score_attention_rot(q, pkt_l, scaling=scale_e)
                sc_cont = (q @ _repeat_kv_heads(k[:, :, prefix_n:], 4).transpose(-1, -2)) * scale_e
                prb = F.softmax(torch.cat((sc_pre, sc_cont), dim=-1) + causal, dim=-1)
                if pkt_l.is_exempt:
                    v_all = _repeat_kv_heads(torch.cat((pkt_l.v_exempt.float(), v[:, :, prefix_n:]), dim=-2), 4)
                    out = (prb @ v_all).transpose(1, 2).reshape(1, total_n, 256)
                else:
                    v_pre_rot = _repeat_kv_heads(rot_mgr._assemble_rotated_v(pkt_l, device=q.device), 4)
                    v_cont_rot = _repeat_kv_heads(v[:, :, prefix_n:] @ rot_mgr.rotation_v.to(q.device), 4)
                    out_rot = prb @ torch.cat((v_pre_rot, v_cont_rot), dim=-2)
                    out = (out_rot @ rot_mgr.rotation_v.t().to(q.device)).transpose(1, 2).reshape(1, total_n, 256)
            elif mode == "srft":
                pkt_s = srft_mgr.quantize(k[:, :, :prefix_n], v[:, :, :prefix_n], layer_idx=li)
                sc_pre = srft_mgr.score_attention_rot(q, pkt_s, scaling=scale_e)
                sc_cont = (q @ _repeat_kv_heads(k[:, :, prefix_n:], 4).transpose(-1, -2)) * scale_e
                prb = F.softmax(torch.cat((sc_pre, sc_cont), dim=-1) + causal, dim=-1)
                _ks, vs = srft_mgr.dequantize(pkt_s, out_dtype=torch.float32)
                out = (prb @ _repeat_kv_heads(torch.cat((vs, v[:, :, prefix_n:]), dim=-2), 4)).transpose(1, 2).reshape(1, total_n, 256)
            else:  # broken NOVA + QJL (calibrates Sigma_Q on prefix-only q_cal, triggering cond explosion)
                wf, wi = broken_skv.compute_nova_kv_transform(k[:, :, :32], q_cal, ridge=1e-4, use_hadamard=True)
                bc = broken_skv.SalienceK8V2Cache(
                    salience_frac=0.12, group_size=32, rotation_q=wf, inv_rotation_q=wi,
                    prefill_len=4, per_head=True, qjl_proj=qjl_bad,
                )
                bpkt = bc.quantize(k[:, :, :prefix_n], v[:, :, :prefix_n])
                _kh, vh = bc.dequantize(bpkt, out_dtype=torch.float32)
                sc_pre = bc.score_attention_with_qjl(
                    q.reshape(1, 2, 2 * total_n, 64), bpkt
                ).reshape(1, 4, total_n, prefix_n) * scale_e
                sc_cont = (q @ _repeat_kv_heads(k[:, :, prefix_n:], 4).transpose(-1, -2)) * scale_e
                prb = F.softmax(torch.cat((sc_pre, sc_cont), dim=-1) + causal, dim=-1)
                out = (prb @ _repeat_kv_heads(torch.cat((vh, v[:, :, prefix_n:]), dim=-2), 4)).transpose(1, 2).reshape(1, total_n, 256)
            if li < 2:
                x = x + 0.1 * out
            else:
                x = out

        # Project retrieved 64-dim value slot directly to 128-token vocabulary logits
        vocab_proj = torch.zeros(256, 128)
        for vid in range(128):
            vocab_proj[vid % 64, vid] = 1.5
            vocab_proj[(vid // 64) * 2 + 60, vid] += 1.0
        logits = x[:, prefix_n:, :] @ vocab_proj
        loss = float(F.cross_entropy(logits[0, :-1], tok_ids[0, prefix_n + 1 :]).item())
        return math.exp(min(loss, 50.0))

    with torch.no_grad():
        ppl_exact = _run_synthetic_ppl("exact")
        ppl_rot = _run_synthetic_ppl("rot")
        ppl_srft = _run_synthetic_ppl("srft")
        ppl_broken = _run_synthetic_ppl("broken")
    assert ppl_exact < 2.0, f"expected sharp exact retrieval PPL < 2.0, got {ppl_exact}"
    assert ppl_rot < ppl_broken * 0.25, f"expected SalienceK8V2Rot ({ppl_rot}) << broken ({ppl_broken})"
    assert ppl_rot <= ppl_exact * 1.25, f"SalienceK8V2Rot PPL drifted too much: {ppl_rot} vs {ppl_exact}"
    assert ppl_srft < ppl_broken, f"expected SRFT baseline ({ppl_srft}) < broken ({ppl_broken})"

    print(
        json.dumps(
            {
                "salience_k8v2_rot_selftest": "PASS",
                "qjl_mc_bias": round(mc_bias, 5),
                "qjl_mc_cos": round(mc_cos, 4),
                "attn_kl": round(attn_kl, 5),
                "dot_mse": round(dot_mse, 4),
                "broken_dot_mse": round(broken_dot_mse, 4),
                "out_cos": round(out_cos, 5),
                "srft_eff_bits": round(pkt_srft.effective_bits_per_coord(), 4),
                "srft_dot_cos": round(srft_dot_cos, 4),
                "synthetic_ppl_exact": round(ppl_exact, 4),
                "synthetic_ppl_rot": round(ppl_rot, 4),
                "synthetic_ppl_srft": round(ppl_srft, 4),
                "synthetic_ppl_broken_nova": round(ppl_broken, 4),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SalienceK8V2Rot clean-room KV compression & CPU selftest")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU selftest")
    ns = ap.parse_args(argv)
    if ns.selftest:
        return _run_selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
