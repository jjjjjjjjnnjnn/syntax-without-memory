"""Salience-K8V2 Mixed-Precision KV Cache, NOVA-KV Sigma_Q, TurboQuant QJL & Random Attention Null.

Pure PyTorch quantization primitive (Stage 3 Track A additive module; unpinned):
* Packs ONLY non-salient bulk K rows and ALL V rows into **true 2-bit packed uint8**
  (4 elements per byte along the last head_dim axis, group_size=32, bfloat16 scale/zero).
* Retains the top ``salience_frac`` (default 15%) salient Key rows + mandatory intact
  ``prefill_len`` prefix rows in signed **INT8** with per-row bfloat16 scale without
  double-storing them in bulk 2-bit; supports both shared and ``per_head=True`` Top-k.
* Implements query-covariance ``NOVA-KV`` (arXiv:2608.04074) forward/inverse attention-product
  transform (``compute_nova_kv_transform``) alongside ``compute_nova_kv_rotation``.
* Implements 1-bit ``TurboQuant`` QJL residual sketches (arXiv:2504.19874) yielding an
  unbiased inner-product estimator on 2-bit bulk Keys.
* Provides ``RandomAttentionNullCache`` (arXiv:2609.03430): mandatory intact-prefill +
  uniform per-head generated-token eviction null baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "walsh_hadamard_matrix",
    "compute_nova_kv_rotation",
    "compute_nova_kv_transform",
    "make_qjl_projection",
    "pack_1bit_qjl_residual",
    "estimate_qjl_inner_product",
    "pack_2bit_groups",
    "unpack_2bit_groups",
    "SalienceK8V2Packet",
    "SalienceK8V2Cache",
    "RandomAttentionNullCache",
    "attention_kl_divergence",
    "roundtrip_telemetry",
]


def walsh_hadamard_matrix(
    d: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized orthonormal Walsh-Hadamard matrix H (H @ H^T = I) for power-of-2 d."""
    d_i = int(d)
    if d_i <= 0 or (d_i & (d_i - 1)) != 0:
        raise ValueError(f"walsh_hadamard_matrix requires positive power of 2, got {d}")
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < d_i:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(float(d_i))).to(dtype=dtype)


def compute_nova_kv_rotation(
    k_samples: torch.Tensor,
    *,
    use_hadamard: bool = True,
) -> torch.Tensor:
    """Fit offline orthogonal PCA/decorrelation rotation matrix Q in O(D) for Keys."""
    kf = k_samples.float().reshape(-1, k_samples.shape[-1])
    d = int(kf.shape[-1])
    if kf.shape[0] < 2:
        q = torch.eye(d, dtype=torch.float32, device=k_samples.device)
    else:
        kc = kf - kf.mean(dim=0, keepdim=True)
        cov = (kc.t() @ kc) / float(max(1, kc.shape[0] - 1))
        _evals, q = torch.linalg.eigh(cov)
    if use_hadamard and (d & (d - 1)) == 0:
        q = q @ walsh_hadamard_matrix(d, device=q.device, dtype=torch.float32)
    return q.to(dtype=torch.float32)


def compute_nova_kv_transform(
    k_samples: torch.Tensor,
    q_samples: Optional[torch.Tensor] = None,
    *,
    ridge: float = 1e-4,
    use_hadamard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit NOVA-KV attention-product distortion transform ``(W_fwd, W_inv)`` using ``Sigma_Q``.

    When ``q_samples`` is provided (arXiv:2608.04074), whitens Keys against query second moment
    ``Sigma_Q = Q^T Q / N + ridge * I`` so MSE in transformed space matches expected inner-product
    distortion ``E[(q^T (K - K_hat))^2]``. Falls back to orthogonal K-PCA when ``q_samples`` is None.
    """
    if q_samples is None:
        q = compute_nova_kv_rotation(k_samples, use_hadamard=use_hadamard)
        return q, q.t()
    d = int(k_samples.shape[-1])
    qf = q_samples.float().reshape(-1, d)
    if qf.shape[0] < 1:
        q = compute_nova_kv_rotation(k_samples, use_hadamard=use_hadamard)
        return q, q.t()
    reg = max(1e-6, float(ridge))
    sigma_q = (qf.t() @ qf) / float(qf.shape[0])
    sigma_q = sigma_q + reg * torch.eye(d, dtype=torch.float32, device=qf.device)
    evals, u = torch.linalg.eigh(sigma_q)
    evals = evals.clamp_min(reg)
    sqrt_e = evals.sqrt()
    inv_sqrt_e = 1.0 / sqrt_e
    w_fwd = u * sqrt_e.unsqueeze(0)
    w_inv = inv_sqrt_e.unsqueeze(1) * u.t()
    if use_hadamard and (d & (d - 1)) == 0:
        h = walsh_hadamard_matrix(d, device=qf.device, dtype=torch.float32)
        w_fwd = w_fwd @ h
        w_inv = h.t() @ w_inv
    return w_fwd.to(dtype=torch.float32), w_inv.to(dtype=torch.float32)


def make_qjl_projection(
    d: int,
    qjl_dim: int,
    *,
    seed: int = 20261123,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create Gaussian Johnson-Lindenstrauss projection ``S in R^{d x qjl_dim}``."""
    d_i, m_i = int(d), int(qjl_dim)
    if d_i <= 0 or m_i <= 0 or (m_i % 8 != 0):
        raise ValueError(f"make_qjl_projection requires d>0 and qjl_dim divisible by 8, got d={d}, qjl_dim={qjl_dim}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    proj = torch.randn((d_i, m_i), generator=gen, dtype=torch.float32)
    if device is not None:
        proj = proj.to(device=device)
    return proj


def pack_1bit_qjl_residual(residual: torch.Tensor, proj_mat: torch.Tensor) -> Dict[str, Any]:
    """Pack 1-bit TurboQuant QJL sign sketch ``sign(r S)`` + residual l2 norms."""
    orig_shape = residual.shape
    d = int(orig_shape[-1])
    qjl_dim = int(proj_mat.shape[-1])
    if int(proj_mat.shape[0]) != d or qjl_dim <= 0 or (qjl_dim % 8 != 0):
        raise ValueError(f"Incompatible QJL proj_mat shape {proj_mat.shape} for d={d}")
    rf = residual.float().reshape(-1, d)
    norms = rf.norm(dim=-1)
    bits = ((rf @ proj_mat.to(device=rf.device, dtype=torch.float32)) >= 0.0).to(torch.uint8)
    b = bits.reshape(-1, qjl_dim // 8, 8)
    packed = (
        b[..., 0]
        | (b[..., 1] << 1)
        | (b[..., 2] << 2)
        | (b[..., 3] << 3)
        | (b[..., 4] << 4)
        | (b[..., 5] << 5)
        | (b[..., 6] << 6)
        | (b[..., 7] << 7)
    )
    return {
        "packed": packed.reshape(*orig_shape[:-1], qjl_dim // 8),
        "norms": norms.to(torch.bfloat16).reshape(orig_shape[:-1]),
        "qjl_dim": int(qjl_dim),
    }


def _unpack_1bit_qjl_signs(qjl_pkt: Dict[str, Any]) -> torch.Tensor:
    packed = qjl_pkt["packed"]
    qjl_dim = int(qjl_pkt["qjl_dim"])
    p = packed.reshape(-1, qjl_dim // 8)
    cols = [(p >> bit) & 0x01 for bit in range(8)]
    signs = torch.stack(cols, dim=-1).reshape(*packed.shape[:-1], qjl_dim).float()
    return signs * 2.0 - 1.0


def estimate_qjl_inner_product(
    q: torch.Tensor,
    qjl_pkt: Dict[str, Any],
    proj_mat: torch.Tensor,
) -> torch.Tensor:
    """Unbiased 1-bit TurboQuant QJL inner-product residual correction: ``E[ip_hat] = <q, r>``.

    For queries ``q`` of shape ``[..., Q, D]`` and packed residual ``[..., M, qjl_dim//8]``,
    returns pairwise correction tensor of shape ``[..., Q, M]``.
    """
    signs = _unpack_1bit_qjl_signs(qjl_pkt).to(device=q.device, dtype=torch.float32)
    norms = qjl_pkt["norms"].to(device=q.device, dtype=torch.float32)
    qjl_dim = int(qjl_pkt["qjl_dim"])
    q_proj = q.float() @ proj_mat.to(device=q.device, dtype=torch.float32)
    raw = q_proj @ signs.transpose(-1, -2)
    scale = math.sqrt(math.pi / 2.0) / float(qjl_dim)
    return raw * norms.unsqueeze(-2) * scale


def pack_2bit_groups(x: torch.Tensor, group_size: int = 32) -> Dict[str, Any]:
    """Quantize and bit-pack tensor into uint8 (4 x 2-bit values per byte) along last axis."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    if d % 4 != 0 or d % group_size != 0:
        raise ValueError(f"head_dim={d} must be divisible by 4 and group_size={group_size}")
    xf = x.float().reshape(-1, d // group_size, group_size)
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp_min(1e-6) / 3.0
    q = torch.round((xf - xmin) / scale).clamp(0, 3).to(torch.uint8).reshape(-1, d // 4, 4)
    packed = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
    return {
        "packed": packed.reshape(*orig_shape[:-1], d // 4),
        "scale": scale.squeeze(-1).to(torch.bfloat16).reshape(*orig_shape[:-1], d // group_size),
        "zero": xmin.squeeze(-1).to(torch.bfloat16).reshape(*orig_shape[:-1], d // group_size),
        "group_size": int(group_size),
    }


def unpack_2bit_groups(pkt: Dict[str, Any]) -> torch.Tensor:
    packed = pkt["packed"]
    scale = pkt["scale"].float()
    zero = pkt["zero"].float()
    gs = int(pkt["group_size"])
    assert isinstance(packed, torch.Tensor)
    d = int(packed.shape[-1]) * 4
    p = packed.reshape(-1, d // 4)
    q0 = p & 0x03
    q1 = (p >> 2) & 0x03
    q2 = (p >> 4) & 0x03
    q3 = (p >> 6) & 0x03
    q = torch.stack((q0, q1, q2, q3), dim=-1).float().reshape(-1, d // gs, gs)
    deq = q * scale.reshape(-1, d // gs, 1) + zero.reshape(-1, d // gs, 1)
    return deq.reshape(*packed.shape[:-1], d)


@dataclass
class SalienceK8V2Packet:
    v_2bit: dict
    k_bulk_2bit: Optional[dict]
    salient_indices: torch.Tensor
    bulk_indices: torch.Tensor
    k_salient_q8: torch.Tensor
    k_salient_scale: torch.Tensor
    shape: Tuple[int, ...]
    per_head: bool = False
    k_bulk_qjl: Optional[dict] = None
    prefill_len: int = 0

    def quantized_bytes(self) -> int:
        def _pkt_bytes(pkt: Optional[dict]) -> int:
            if pkt is None:
                return 0
            total = 0
            for key in ("packed", "scale", "zero", "norms"):
                val = pkt.get(key)
                if isinstance(val, torch.Tensor):
                    total += int(val.numel() * val.element_size())
            return total

        return (
            _pkt_bytes(self.v_2bit)
            + _pkt_bytes(self.k_bulk_2bit)
            + _pkt_bytes(self.k_bulk_qjl)
            + int(self.salient_indices.numel() * self.salient_indices.element_size())
            + int(self.bulk_indices.numel() * self.bulk_indices.element_size())
            + int(self.k_salient_q8.numel() * self.k_salient_q8.element_size())
            + int(self.k_salient_scale.numel() * self.k_salient_scale.element_size())
        )


def _select_indices_with_prefill(
    scores: torch.Tensor,
    n_sal: int,
    prefill_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select sorted ``sal_idx`` & ``bulk_idx`` along the last axis, pinning ``[0, prefill_len)``."""
    s = int(scores.shape[-1])
    pf = max(0, min(s, int(prefill_len)))
    n_target = max(pf, min(s, int(n_sal)))
    dev = scores.device

    if n_target == 0:
        empty_sal = torch.empty((*scores.shape[:-1], 0), dtype=torch.long, device=dev)
        all_bulk = torch.arange(s, dtype=torch.long, device=dev)
        if scores.ndim > 1:
            all_bulk = all_bulk.view(*([1] * (scores.ndim - 1)), s).expand(*scores.shape[:-1], s).contiguous()
        return empty_sal, all_bulk

    sal_parts = []
    if pf > 0:
        prefix = torch.arange(pf, dtype=torch.long, device=dev)
        if scores.ndim > 1:
            prefix = prefix.view(*([1] * (scores.ndim - 1)), pf).expand(*scores.shape[:-1], pf)
        sal_parts.append(prefix)

    n_extra = n_target - pf
    if n_extra > 0 and pf < s:
        tail_scores = scores[..., pf:]
        extra = torch.topk(tail_scores, k=n_extra, dim=-1).indices + pf
        sal_parts.append(extra)

    sal_idx = torch.cat(sal_parts, dim=-1) if len(sal_parts) > 1 else sal_parts[0]
    sal_idx = sal_idx.sort(dim=-1).values

    sal_mask = torch.zeros(scores.shape, dtype=torch.bool, device=dev)
    sal_mask.scatter_(-1, sal_idx, True)
    bulk_mask = ~sal_mask
    if scores.ndim == 1:
        bulk_idx = torch.nonzero(bulk_mask, as_tuple=False).squeeze(-1)
    else:
        n_bulk = s - int(sal_idx.shape[-1])
        if n_bulk == 0:
            bulk_idx = torch.empty((*scores.shape[:-1], 0), dtype=torch.long, device=dev)
        else:
            all_pos = torch.arange(s, dtype=torch.long, device=dev).view(*([1] * (scores.ndim - 1)), s)
            bulk_idx = all_pos.expand_as(sal_mask)[bulk_mask].reshape(*scores.shape[:-1], n_bulk)
    return sal_idx, bulk_idx


class SalienceK8V2Cache:
    """2-bit bulk V + non-overlapping 2-bit bulk K + INT8 salient K with NOVA/TurboQuant support."""

    def __init__(
        self,
        *,
        salience_frac: float = 0.15,
        group_size: int = 32,
        rotation_q: Optional[torch.Tensor] = None,
        inv_rotation_q: Optional[torch.Tensor] = None,
        prefill_len: Optional[int] = None,
        per_head: bool = False,
        qjl_proj: Optional[torch.Tensor] = None,
    ) -> None:
        sf = float(salience_frac)
        if not (0.0 <= sf <= 1.0):
            raise ValueError(f"salience_frac must be in [0.0, 1.0], got {salience_frac}")
        self.salience_frac = sf
        self.group_size = int(group_size)
        self.rotation_q = rotation_q
        self.inv_rotation_q = inv_rotation_q
        self.prefill_len = int(prefill_len) if prefill_len is not None else 0
        if self.prefill_len < 0:
            raise ValueError(f"prefill_len must be >= 0, got {prefill_len}")
        self.per_head = bool(per_head)
        self.qjl_proj = qjl_proj

    def quantize(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        salience_scores: Optional[torch.Tensor] = None,
        *,
        prefill_len: Optional[int] = None,
    ) -> SalienceK8V2Packet:
        """Compress ``[B, H, S, D]`` K/V tensors into non-overlapping INT8 salient + 2-bit bulk packet."""
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(f"expected matching 4D K/V shapes, got k={k.shape}, v={v.shape}")
        b, h, s, d = k.shape
        if s < 1:
            raise ValueError(f"sequence length must be >= 1, got s={s}")
        kf = k.float()
        if self.rotation_q is not None:
            kf = kf @ self.rotation_q.to(device=k.device, dtype=torch.float32)

        pf = self.prefill_len if prefill_len is None else int(prefill_len)
        pf = max(0, min(s, pf))
        n_sal = max(1, min(s, int(round(self.salience_frac * s)))) if self.salience_frac > 0.0 else 0
        n_sal = max(n_sal, pf)

        if self.per_head:
            if salience_scores is None:
                scores = kf.norm(dim=-1)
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
                    f"Unsupported per_head salience_scores shape {tuple(salience_scores.shape)} for (B={b}, H={h}, S={s})"
                )
            sal_idx, bulk_idx = _select_indices_with_prefill(scores, n_sal, pf)
            n_sal_eff = int(sal_idx.shape[-1])
            n_bulk_eff = int(bulk_idx.shape[-1])
            if n_sal_eff > 0:
                k_sal = torch.gather(kf, -2, sal_idx.unsqueeze(-1).expand(-1, -1, -1, d))
                sal_scale = k_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                k_sal_q8 = torch.round(k_sal / sal_scale).clamp(-127, 127).to(torch.int8)
            else:
                sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                k_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
            if n_bulk_eff > 0:
                k_bulk = torch.gather(kf, -2, bulk_idx.unsqueeze(-1).expand(-1, -1, -1, d))
                k_bulk_2bit: Optional[dict] = pack_2bit_groups(k_bulk, group_size=self.group_size)
            else:
                k_bulk = torch.empty((b, h, 0, d), dtype=torch.float32, device=k.device)
                k_bulk_2bit = None
        else:
            if salience_scores is None:
                scores_1d = kf.norm(dim=-1).mean(dim=(0, 1))
            else:
                scores_1d = salience_scores.float().reshape(-1, s).mean(dim=0).to(device=k.device)
            sal_idx, bulk_idx = _select_indices_with_prefill(scores_1d, n_sal, pf)
            if sal_idx.numel() > 0:
                k_sal = kf.index_select(-2, sal_idx)
                sal_scale = k_sal.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
                k_sal_q8 = torch.round(k_sal / sal_scale).clamp(-127, 127).to(torch.int8)
            else:
                sal_scale = torch.empty((b, h, 0, 1), dtype=torch.float32, device=k.device)
                k_sal_q8 = torch.empty((b, h, 0, d), dtype=torch.int8, device=k.device)
            if bulk_idx.numel() > 0:
                k_bulk = kf.index_select(-2, bulk_idx)
                k_bulk_2bit = pack_2bit_groups(k_bulk, group_size=self.group_size)
            else:
                k_bulk = torch.empty((b, h, 0, d), dtype=torch.float32, device=k.device)
                k_bulk_2bit = None

        k_bulk_qjl: Optional[dict] = None
        if self.qjl_proj is not None and k_bulk_2bit is not None and k_bulk.shape[-2] > 0:
            residual = k_bulk - unpack_2bit_groups(k_bulk_2bit).float()
            k_bulk_qjl = pack_1bit_qjl_residual(residual, self.qjl_proj)

        return SalienceK8V2Packet(
            v_2bit=pack_2bit_groups(v, group_size=self.group_size),
            k_bulk_2bit=k_bulk_2bit,
            salient_indices=sal_idx.to(torch.int32),
            bulk_indices=bulk_idx.to(torch.int32),
            k_salient_q8=k_sal_q8,
            k_salient_scale=sal_scale.to(torch.bfloat16),
            shape=(int(b), int(h), int(s), int(d)),
            per_head=self.per_head,
            k_bulk_qjl=k_bulk_qjl,
            prefill_len=pf,
        )

    def dequantize(
        self,
        pkt: SalienceK8V2Packet,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_hat = unpack_2bit_groups(pkt.v_2bit)
        dev = pkt.salient_indices.device
        d = int(pkt.shape[-1])
        k_hat = torch.zeros(pkt.shape, dtype=torch.float32, device=dev)

        if pkt.per_head:
            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.shape[-1] > 0:
                k_bulk_rec = unpack_2bit_groups(pkt.k_bulk_2bit).float()
                b_idx = pkt.bulk_indices.to(dtype=torch.long, device=dev).unsqueeze(-1).expand(-1, -1, -1, d)
                k_hat.scatter_(-2, b_idx, k_bulk_rec)
            if pkt.salient_indices.shape[-1] > 0:
                k_sal_rec = pkt.k_salient_q8.float() * pkt.k_salient_scale.float()
                s_idx = pkt.salient_indices.to(dtype=torch.long, device=dev).unsqueeze(-1).expand(-1, -1, -1, d)
                k_hat.scatter_(-2, s_idx, k_sal_rec)
        else:
            if pkt.k_bulk_2bit is not None and pkt.bulk_indices.numel() > 0:
                k_bulk_rec = unpack_2bit_groups(pkt.k_bulk_2bit).float()
                k_hat.index_copy_(-2, pkt.bulk_indices.to(dtype=torch.long, device=dev), k_bulk_rec)
            if pkt.salient_indices.numel() > 0:
                k_sal_rec = pkt.k_salient_q8.float() * pkt.k_salient_scale.float()
                k_hat.index_copy_(-2, pkt.salient_indices.to(dtype=torch.long, device=dev), k_sal_rec)

        inv_mat = self.inv_rotation_q
        if inv_mat is None and self.rotation_q is not None:
            inv_mat = self.rotation_q.t()
        if inv_mat is not None:
            k_hat = k_hat @ inv_mat.to(device=dev, dtype=torch.float32)
        return k_hat.to(dtype=out_dtype), v_hat.to(dtype=out_dtype)

    def score_attention_with_qjl(
        self,
        q: torch.Tensor,
        pkt: SalienceK8V2Packet,
    ) -> torch.Tensor:
        """Compute attention dot-products ``q @ K_hat^T`` with unbiased 1-bit QJL bulk residual correction."""
        k_hat, _ = self.dequantize(pkt, out_dtype=torch.float32)
        dev = q.device
        qf = q.float()
        scores = qf @ k_hat.to(device=dev).transpose(-1, -2)
        if pkt.k_bulk_qjl is None or self.qjl_proj is None or pkt.bulk_indices.numel() == 0:
            return scores
        # Transform queries into the exact dual space of rotation_q: <q @ W_inv^T, k @ W_fwd> = <q, k>
        inv_mat = self.inv_rotation_q
        if inv_mat is None and self.rotation_q is not None:
            inv_mat = self.rotation_q.t()
        q_dual = qf @ inv_mat.to(device=dev, dtype=torch.float32).t() if inv_mat is not None else qf
        corr = estimate_qjl_inner_product(q_dual, pkt.k_bulk_qjl, self.qjl_proj)
        if pkt.per_head:
            b_idx = pkt.bulk_indices.to(dtype=torch.long, device=dev).unsqueeze(-2).expand(*scores.shape[:-1], -1)
            scores = scores.scatter_add(-1, b_idx, corr)
        else:
            b_idx = pkt.bulk_indices.to(dtype=torch.long, device=dev)
            scores = scores.clone()
            scores.index_add_(-1, b_idx, corr)
        return scores


class RandomAttentionNullCache:
    """Intact-prefill + uniform per-head CoT eviction null baseline (arXiv:2609.03430)."""

    def __init__(
        self,
        *,
        prefill_len: int,
        target_budget: int,
        recent_window: int = 16,
        seed: int = 20261123,
    ) -> None:
        self.prefill_len = max(0, int(prefill_len))
        self.target_budget = max(1, int(target_budget))
        self.recent_window = max(0, int(recent_window))
        self.seed = int(seed)

    def prune(self, k: torch.Tensor, v: torch.Tensor) -> Dict[str, Any]:
        """Retain prefill + recent window intact (clamped to target_budget) and randomly subsample middle tokens."""
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(f"expected matching 4D K/V shapes, got k={k.shape}, v={v.shape}")
        b, h, s, d = k.shape
        pf = min(s, self.prefill_len, self.target_budget)
        eff_recent = min(self.recent_window, max(0, self.target_budget - pf))
        tail_start = max(pf, s - eff_recent)
        if s <= self.target_budget:
            kept = torch.arange(s, dtype=torch.long, device=k.device).view(1, 1, s).expand(b, h, s)
            return {"k_pruned": k, "v_pruned": v, "kept_indices": kept, "prefill_len": pf, "kept_len": s}

        prefix = torch.arange(pf, dtype=torch.long, device=k.device)
        suffix = torch.arange(tail_start, s, dtype=torch.long, device=k.device)
        fixed = torch.cat((prefix, suffix), dim=0)
        n_fixed = int(fixed.numel())
        n_mid_budget = max(0, self.target_budget - n_fixed)
        mid_pool_len = max(0, tail_start - pf)
        n_mid_pick = min(mid_pool_len, n_mid_budget)

        fixed_exp = fixed.view(1, 1, n_fixed).expand(b, h, n_fixed)
        if n_mid_pick > 0:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            rand_scores = torch.rand((b, h, mid_pool_len), generator=gen, dtype=torch.float32).to(k.device)
            mid_rel = torch.topk(rand_scores, k=n_mid_pick, dim=-1).indices + pf
            kept = torch.cat((fixed_exp, mid_rel), dim=-1).sort(dim=-1).values
        else:
            kept = fixed_exp

        idx_exp = kept.unsqueeze(-1).expand(-1, -1, -1, d)
        return {
            "k_pruned": torch.gather(k, -2, idx_exp),
            "v_pruned": torch.gather(v, -2, idx_exp),
            "kept_indices": kept,
            "prefill_len": pf,
            "kept_len": int(kept.shape[-1]),
        }


def attention_kl_divergence(
    q: torch.Tensor,
    k: torch.Tensor,
    k_hat: torch.Tensor,
    *,
    eps: float = 1e-9,
) -> float:
    """Mean ``D_KL(softmax(qK^T / sqrt(d)) || softmax(qK_hat^T / sqrt(d)))``."""
    del eps
    scale = 1.0 / math.sqrt(float(k.shape[-1]))
    logits_true = (q.float() @ k.float().transpose(-1, -2)) * scale
    logits_hat = (q.float() @ k_hat.float().transpose(-1, -2)) * scale
    log_true = F.log_softmax(logits_true, dim=-1)
    p_true = log_true.exp()
    log_hat = F.log_softmax(logits_hat, dim=-1)
    kl = (p_true * (log_true - log_hat)).sum(dim=-1).clamp_min(0.0).mean()
    return float(kl.item())


def roundtrip_telemetry(
    k: torch.Tensor,
    v: torch.Tensor,
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    salient_indices: torch.Tensor,
    pkt: SalienceK8V2Packet,
    *,
    q: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    bf16_bytes = int((k.numel() + v.numel()) * 2)
    q_bytes = pkt.quantized_bytes()
    d = int(k.shape[-1])
    idx = salient_indices.to(dtype=torch.long, device=k.device)
    if idx.numel() > 0:
        if idx.ndim == 1:
            k_ref_sal = k.float().index_select(-2, idx)
            k_hat_sal = k_hat.float().index_select(-2, idx)
        else:
            g_idx = idx.unsqueeze(-1).expand(-1, -1, -1, d)
            k_ref_sal = torch.gather(k.float(), -2, g_idx)
            k_hat_sal = torch.gather(k_hat.float(), -2, g_idx)
        k_sal_mse = float((k_ref_sal - k_hat_sal).pow(2).mean().item())
    else:
        k_sal_mse = 0.0
    k_all_mse = float((k.float() - k_hat.float()).pow(2).mean().item())
    v_mse = float((v.float() - v_hat.float()).pow(2).mean().item())
    k_cos = float(
        F.cosine_similarity(
            k.float().reshape(-1, d),
            k_hat.float().reshape(-1, d),
            dim=-1,
        ).mean().item()
    )
    out: Dict[str, float] = {
        "bf16_bytes": float(bf16_bytes),
        "quantized_bytes": float(q_bytes),
        "compression_ratio": round(bf16_bytes / max(1, q_bytes), 3),
        "k_salient_mse": k_sal_mse,
        "k_all_mse": k_all_mse,
        "v_mse": v_mse,
        "k_mean_cosine": k_cos,
    }
    if q is not None:
        out["attn_kl"] = attention_kl_divergence(q, k, k_hat)
    return out
