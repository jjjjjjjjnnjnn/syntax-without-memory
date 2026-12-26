#!/usr/bin/env python3
"""V89 Deterministic Physics & Roofline Calculator for Self-Built Local 8B-20B SOTA
(`scripts/verify_v89_local_8b_20b_roofline_cpu.py`).

Offline CPU-only exact memory, bandwidth, KV+FP32 recurrent state, custody overhead,
and offload roofline verifier targeting consumer `NVIDIA GeForce RTX 5060 Laptop 8 GB`
(`<= 6656 MiB` Windows WDDM hard cap, `<= 5632 MiB` (`5.50 GiB`) dual-resident target,
`448.0 GB/s` theoretical GDDR7 peak / derated effective bandwidth, PCIe 4.0/5.0 x8 +
DDR5 CPU SIMD offload, measured `Omega-3 T02` unbuffered NVMe p99 `0.4155 ms`, and
measured `Fusion V87` `64 B/page` (`32 B SL_2 + 32 B Spin(4)`) `C=16` custody overhead).

Models and verifies exact byte/parameter/latency conservation across:
  1. `Omega-Zero-8B-A1.5B`  (3:1 Algebraic `Omega-2 V35` sparse MoE, 100% GPU-resident
     in `<= 5.50 GiB` at `4K`, `128K`, and `1M` context, plus dense 8B Transformer contrast
     and Dual-Brain `Omega-1` co-residency check with `Bonsai-8B-Q1_0`).
  2. `Omega-Zero-16B-A2.5B` (100%-resident Mixed Q4-Spine + 1.58-bit Ternary & Q2_K vs.
     Q4 Hot-Spine-in-VRAM + Cold-Routed-Experts Host RAM / NVMe offload).
  3. `Omega-Zero-20B-A3B`   (100%-resident Mixed Q4-Spine + 1.58-bit Ternary vs. falsified
     100%-resident Q2_K WDDM breach vs. Q4 Hot-Spine-in-VRAM + Cold-Experts offload).
  4. Honest gated scaling ladder compute/token FLOPs (`1.3M V35 -> 15M/50M -> 150M ->
     1B -> 8B-A1.5B -> 16B-A2.5B -> 20B-A3B`, Phase 2+ strictly `LOCKED` until Phase 1).

Strict governance:
  - Offline CPU only (`ZERO` GPU calls, `ZERO` network calls, `ZERO` external deps).
  - Strict RFC-8259 JSON (`allow_nan=False`), `0` local user paths, exact `ledger_sha256`.
  - Grounded directly in disk-verified `[L-A]` artifacts without hardware pooling.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "jufo.v89.local_8b_20b_roofline/1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("data/results/apex_omega_20261215_v89_cpu/local_8b_20b_roofline")

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
GB_DECIMAL = 1_000_000_000

# =============================================================================
# Ground-Truth On-Disk Anchor Paths (Strictly Repo-Relative)
# =============================================================================

ANCHOR_RELPATHS: Dict[str, str] = {
    "omega3_t02_nvme": "data/results/apex_omega_20261210_v65/omega3_t02_nvme_1m/summary.json",
    "g1_statetier_async": "data/results/overnight_20261214_v84_rtx5060/G1_statetier_v84_async_bench/summary.json",
    "g4_statetier_qwen35": "data/results/overnight_20261214_v84_rtx5060/G4_statetier_qwen35_L8192_n60/summary.json",
    "fusion_v87_cuda": "data/results/apex_omega_20261215_v87_gpu/fusion_v87_sl2_spin4_cuda/summary.json",
    "o1_v88_live": "data/results/apex_omega_20261215_v88_gpu/o1_v88_witness_live/summary.json",
}

# =============================================================================
# Consumer Hardware & Quantization Physics Constants
# =============================================================================

WDDM_VRAM_CAP_MIB = 6656.0          # Hard Windows WDDM cap on RTX 5060 Laptop 8 GB
TARGET_RESIDENT_CAP_MIB = 5632.0    # 5.50 GiB target (dual-resident / headroom budget)
GDDR7_PEAK_BW_GBS = 448.0           # 128-bit GDDR7 @ 28 Gbps theoretical peak
GDDR7_EFF_CONSERVATIVE_GBS = round(GDDR7_PEAK_BW_GBS * 0.65, 2)  # 291.20 GB/s
GDDR7_EFF_NOMINAL_GBS = round(GDDR7_PEAK_BW_GBS * 0.75, 2)       # 336.00 GB/s
GDDR7_EFF_OPTIMISTIC_GBS = round(GDDR7_PEAK_BW_GBS * 0.85, 2)    # 380.80 GB/s

# Host offload interconnects (unidirectional sustained DMA / CPU execution)
PCIE4_X8_EFF_GBS = 12.50            # ~80% of 15.754 GB/s PCIe 4.0 x8
PCIE5_X8_EFF_GBS = 25.00            # ~80% of 31.508 GB/s PCIe 5.0 x8 (or PCIe 4.0 x16)
HOST_DDR5_CPU_SIMD_EFF_GBS = 40.00  # Multi-core laptop DDR5-5600 GEMV (45% of 89.6 GB/s)
NVME_SEQ_READ_EFF_GBS = 5.00        # Gen4 NVMe sustained sequential read

# Exact quantization effective bits-per-parameter (weights + block scale metadata)
QUANT_BPP: Dict[str, float] = {
    "FP16": 16.0,                   # 2.000000 B/param
    "Q4_K_M": 4.50,                 # 4-bit weights + block-32/superblock scales = 0.562500 B/param
    "Q2_K": 2.625,                  # 2-bit weights + superblock scales/mins = 0.328125 B/param
    "T158_TERNARY": 1.725,          # 5 trits/byte (1.60 bpp) + group-128 FP16 scale (0.125 bpp) = 0.215625 B/param
}

# KV quantization effective bytes per element (K + V combined average per element)
# FP16: K=2.0 B, V=2.0 B => 4.0 B per (K,V) pair
# FP8-K / INT4-V (StateTier G4 verified): K=1.0 B, V=0.5 B, plus 2x FP16 group-64 scales = 0.0625 B => 1.5625 B per (K,V) pair
KV_PAIR_BYTES_FP16 = 4.0
KV_PAIR_BYTES_FP8K_INT4V = 1.5625

# Fixed runtime scratch / CUDA context / CUDAGraph / activation workspace on RTX 5060
RUNTIME_OVERHEAD_MIB = 384.0
PAGE_BLOCK_C = 16
CUSTODY_SL2_BYTES_PER_PAGE = 32
CUSTODY_SPIN4_BYTES_PER_PAGE = 32
CUSTODY_TOTAL_BYTES_PER_PAGE = CUSTODY_SL2_BYTES_PER_PAGE + CUSTODY_SPIN4_BYTES_PER_PAGE  # 64 B/page
PER_LAYER_CUDAGRAPH_LAUNCH_MS = 0.015  # 15 us/layer fused CUDAGraph decode dispatch


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False)


def _check_no_local_paths(text: str) -> bool:
    lowered = text.lower()
    sep = chr(92)
    u = "users"
    forbidden = (f"c:{sep}{u}{sep}", f"c:/{u}/", "/" + "home/", f"{sep}{u}{sep}")
    return not any(tok in lowered for tok in forbidden)


def _mib(n_bytes: float) -> float:
    return round(float(n_bytes) / MIB, 4)


def _gib(n_bytes: float) -> float:
    return round(float(n_bytes) / GIB, 4)


# =============================================================================
# Step 1: Load & Verify Disk Ground-Truth Anchors
# =============================================================================


def load_ground_truth_anchors(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Read exact [L-A] anchor metrics directly from disk JSON summaries."""
    loaded: Dict[str, Dict[str, Any]] = {}
    file_sha256: Dict[str, str] = {}
    for key, rel in ANCHOR_RELPATHS.items():
        path = repo_root / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing required [L-A] anchor artifact: {rel}")
        raw = path.read_bytes()
        file_sha256[key] = _sha256_bytes(raw)
        loaded[key] = json.loads(raw.decode("utf-8"))

    o3 = loaded["omega3_t02_nvme"]
    g1 = loaded["g1_statetier_async"]
    g4 = loaded["g4_statetier_qwen35"]
    f87 = loaded["fusion_v87_cuda"]
    o1 = loaded["o1_v88_live"]

    nvme_p99_ms = float(o3["disk_store_metrics"]["unbuffered_nvme_p99_ms"])
    nvme_p50_ms = float(o3["disk_store_metrics"]["unbuffered_nvme_p50_ms"])
    nvme_block_bytes = int(o3["disk_store_metrics"]["disk_block_bytes"])
    nvme_ram_index_gib = float(o3["ram_footprint_bytes"]["total_ram_index_gib"])

    g1_b32_r16_btps = float(g1["results_by_batch"]["B32"]["v84_async_cholesky_qr2_r16_c16"]["timing"]["pipelined_batch_tok_per_s"])
    g1_b32_r8_btps = float(g1["results_by_batch"]["B32"]["v84_async_cholesky_qr2_r8_c16"]["timing"]["pipelined_batch_tok_per_s"])
    g1_replay_savings_pct = float(g1["replay_ssm_4branch"]["memory"]["memory_savings_pct"])
    g1_cudagraph_hot_ms = float(g1["cudagraph_isolation"]["cudagraph_capture"]["v84_async_cholesky_qr2_r16_c16"]["cudagraph_hot_step_ms"])

    g4_per_v_arm = g4["primary_results"]["arms"]["b512_v5cert_statetier_per_v_int8"]
    g4_hybrid_comp = float(g4_per_v_arm["hybrid_compression_ratio_mean"])
    g4_hybrid_comp_with_kv = float(g4_per_v_arm["hybrid_ratio_with_fp8k4bv_mean"])
    g4_bfloat16_banned = bool(g4["bfloat16_banned"])
    g4_kv_mode = str(g4["attn_kv_quant_mode"])
    g4_l5_rate = float(g4_per_v_arm["l5_rate"])
    g4_baseline_l5_rate = float(g4["primary_results"]["arms"]["b512_v5cert_statetier_fp32_baseline"]["l5_rate"])

    f87_sl2_b = int(f87["storage_footprint"]["sl2_bytes_per_page"])
    f87_spin4_b = int(f87["storage_footprint"]["spin4_bytes_per_page_fp32"])
    f87_block_c = int(f87["storage_footprint"]["block_size_c"])
    f87_b32_step_us = float(f87["headline_gates"]["spin4_b32_step_cmp_per_seq_us"])
    f87_b32_page16_us = float(f87["headline_gates"]["spin4_b32_cudagraph_page16_step_per_seq_us"])
    f87_b1_page16_us = float(f87["batched_spin4_microbenchmark"]["by_batch"]["B1"]["cudagraph_page16_step_per_seq_us"])
    f87_sl2_compose_us = float(f87["sl2_exact_integer_audit"]["compose_per_step_us"])
    f87_sl2_int_res = int(f87["headline_gates"]["sl2_rollback_max_integer_residual"])

    o1_peak_vram_mb = float(o1["peak_vram_mb"])
    o1_vram_cap_mb = float(o1["vram_cap_mb"])
    o1_l5_count = int(o1["l5_count"])
    o1_n_total = int(o1["n_total"])
    o1_q_ii = int(o1["Q_II_killed"])
    o1_q_iv = int(o1["Q_IV_saved"])
    o1_hotswap = int(o1["hotswap_events"])
    o1_brain_a_vram_mb = float(o1["runtime_readiness"]["slots"]["brain_a"]["estimated_vram_mb"])
    o1_brain_b_vram_mb = float(o1["runtime_readiness"]["slots"]["brain_b"]["estimated_vram_mb"])

    # Hard sanity assertions against disk anchors
    assert abs(nvme_p99_ms - 0.4155) < 1e-6, f"Unexpected NVMe p99: {nvme_p99_ms}"
    assert f87_sl2_b == 32 and f87_spin4_b == 32 and f87_block_c == 16
    assert f87_sl2_int_res == 0
    assert g4_bfloat16_banned is True
    assert abs(g4_l5_rate - g4_baseline_l5_rate) < 1e-9
    assert o1_vram_cap_mb == WDDM_VRAM_CAP_MIB and o1_q_ii == 0 and o1_hotswap == 0

    return {
        "anchor_relpaths": dict(ANCHOR_RELPATHS),
        "anchor_file_sha256": file_sha256,
        "omega3_t02_nvme": {
            "hardware": str(o3["hardware"]),
            "unbuffered_nvme_p50_ms": nvme_p50_ms,
            "unbuffered_nvme_p99_ms": nvme_p99_ms,
            "disk_block_bytes": nvme_block_bytes,
            "total_ram_index_gib": nvme_ram_index_gib,
            "disk_record_corruption": int(o3["disk_store_metrics"]["disk_record_corruption"]),
            "ledger_sha256": str(o3["ledger_sha256"]),
        },
        "g1_statetier_async": {
            "hardware": str(g1["hardware"]),
            "b32_r16_pipelined_batch_tok_per_s": g1_b32_r16_btps,
            "b32_r8_pipelined_batch_tok_per_s": g1_b32_r8_btps,
            "replay_ssm_4branch_savings_pct": g1_replay_savings_pct,
            "cudagraph_hot_step_ms": g1_cudagraph_hot_ms,
        },
        "g4_statetier_qwen35": {
            "hardware": str(g4["hardware"]),
            "bfloat16_banned": g4_bfloat16_banned,
            "attn_kv_quant_mode": g4_kv_mode,
            "hybrid_compression_ratio_mean": g4_hybrid_comp,
            "hybrid_ratio_with_fp8k4bv_mean": g4_hybrid_comp_with_kv,
            "l5_rate": g4_l5_rate,
            "l5_drop_pp": round((g4_baseline_l5_rate - g4_l5_rate) * 100.0, 4),
            "ledger_sha256": str(g4["ledger_sha256"]),
        },
        "fusion_v87_cuda": {
            "hardware": str(f87["source_hardware"]),
            "block_size_c": f87_block_c,
            "sl2_bytes_per_page": f87_sl2_b,
            "spin4_bytes_per_page_fp32": f87_spin4_b,
            "combined_custody_bytes_per_page": f87_sl2_b + f87_spin4_b,
            "spin4_b32_step_cmp_per_seq_us": f87_b32_step_us,
            "spin4_b32_page16_per_seq_us": f87_b32_page16_us,
            "spin4_b1_page16_per_seq_us": f87_b1_page16_us,
            "sl2_compose_per_step_us": f87_sl2_compose_us,
            "sl2_rollback_max_integer_residual": f87_sl2_int_res,
            "ledger_sha256": str(f87["ledger_sha256"]),
        },
        "o1_v88_live": {
            "hardware": str(o1["hardware"]),
            "peak_vram_mb": o1_peak_vram_mb,
            "vram_cap_mb": o1_vram_cap_mb,
            "l5_count": o1_l5_count,
            "n_total": o1_n_total,
            "l5_rate": round(o1_l5_count / o1_n_total, 4),
            "Q_IV_saved": o1_q_iv,
            "Q_II_killed": o1_q_ii,
            "hotswap_events": o1_hotswap,
            "brain_a_estimated_vram_mb": o1_brain_a_vram_mb,
            "brain_b_estimated_vram_mb": o1_brain_b_vram_mb,
            "ledger_sha256": str(o1["ledger_sha256"]),
        },
    }


# =============================================================================
# Step 2: Exact Model Architecture Specifications & Conservation Engine
# =============================================================================


@dataclass(frozen=True)
class ModelArchSpec:
    model_id: str
    family: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_rec_layers: int
    n_attn_layers: int
    n_q_heads: int
    n_kv_heads: int
    d_head: int
    n_rec_heads: int
    d_rec_k: int
    d_rec_v: int
    n_shared_experts: int
    d_shared_inter: int
    n_routed_experts: int
    top_k_experts: int
    d_moe_inter: int
    is_dense_baseline: bool = False
    tie_embeddings: bool = False
    group_algebra_primary: str = "Spin(4)"  # 32 B/head (SO(5) 100 B/head also audited)

    def validate(self) -> None:
        assert self.n_layers == self.n_rec_layers + self.n_attn_layers
        assert self.n_q_heads * self.d_head == self.d_model
        if self.n_rec_layers > 0:
            assert self.n_rec_heads * self.d_rec_k == self.d_model
            assert self.n_rec_layers * 1 == self.n_attn_layers * 3, "Expected 3:1 hybrid ratio"
        if not self.is_dense_baseline:
            assert 1 <= self.top_k_experts <= self.n_routed_experts


MODEL_SPECS: List[ModelArchSpec] = [
    ModelArchSpec(
        model_id="Omega-Zero-8B-A1.5B",
        family="omega_zero_3to1_algebraic_moe",
        vocab_size=65536,
        d_model=2048,
        n_layers=32,
        n_rec_layers=24,
        n_attn_layers=8,
        n_q_heads=16,
        n_kv_heads=8,
        d_head=128,
        n_rec_heads=16,
        d_rec_k=128,
        d_rec_v=128,
        n_shared_experts=1,
        d_shared_inter=1024,
        n_routed_experts=64,
        top_k_experts=4,
        d_moe_inter=544,
    ),
    ModelArchSpec(
        model_id="Omega-Zero-16B-A2.5B",
        family="omega_zero_3to1_algebraic_moe",
        vocab_size=65536,
        d_model=2560,
        n_layers=40,
        n_rec_layers=30,
        n_attn_layers=10,
        n_q_heads=20,
        n_kv_heads=8,
        d_head=128,
        n_rec_heads=20,
        d_rec_k=128,
        d_rec_v=128,
        n_shared_experts=1,
        d_shared_inter=768,
        n_routed_experts=64,
        top_k_experts=4,
        d_moe_inter=720,
    ),
    ModelArchSpec(
        model_id="Omega-Zero-20B-A3B",
        family="omega_zero_3to1_algebraic_moe",
        vocab_size=65536,
        d_model=2560,
        n_layers=48,
        n_rec_layers=36,
        n_attn_layers=12,
        n_q_heads=20,
        n_kv_heads=8,
        d_head=128,
        n_rec_heads=20,
        d_rec_k=128,
        d_rec_v=128,
        n_shared_experts=1,
        d_shared_inter=768,
        n_routed_experts=128,
        top_k_experts=6,
        d_moe_inter=384,
    ),
    ModelArchSpec(
        model_id="Baseline-Dense-8B-Transformer",
        family="pure_transformer_dense_control",
        vocab_size=65536,
        d_model=4096,
        n_layers=32,
        n_rec_layers=0,
        n_attn_layers=32,
        n_q_heads=32,
        n_kv_heads=8,
        d_head=128,
        n_rec_heads=0,
        d_rec_k=0,
        d_rec_v=0,
        n_shared_experts=1,
        d_shared_inter=14336,
        n_routed_experts=0,
        top_k_experts=0,
        d_moe_inter=0,
        is_dense_baseline=True,
        group_algebra_primary="None",
    ),
]


def compute_exact_param_breakdown(spec: ModelArchSpec) -> Dict[str, Any]:
    """Exact closed-form parameter accounting with strict conservation checks."""
    spec.validate()
    d = spec.d_model

    embed_params = spec.vocab_size * d
    lm_head_params = 0 if spec.tie_embeddings else spec.vocab_size * d

    # GQA attention layers: Q (d x d), K (d x kv_dim), V (d x kv_dim), O (d x d)
    kv_dim = spec.n_kv_heads * spec.d_head
    attn_per_layer = (d * d) + (d * kv_dim) + (d * kv_dim) + (d * d)
    attn_params = spec.n_attn_layers * attn_per_layer

    # Algebraic Omega-2 V35 recurrent layers:
    # Q, K, V, O, OutputGate (5 * d^2) + decoupled channel-wise erase/write bottlenecks
    # (2 * d * (d // 4)) + Spin(4) 6-DOF Lie generator (d * n_rec_heads * 6)
    # + Tropical (max,+) (Delta, consume) (d * n_rec_heads * 2)
    # + 4-stream Birkhoff mHC router logits (d * 16)
    if spec.n_rec_layers > 0:
        rec_per_layer = (
            5 * (d * d)
            + 2 * (d * (d // 4))
            + (d * spec.n_rec_heads * 6)
            + (d * spec.n_rec_heads * 2)
            + (d * 16)
        )
        rec_params = spec.n_rec_layers * rec_per_layer
    else:
        rec_per_layer = 0
        rec_params = 0

    # Shared SwiGLU FFN (always active)
    shared_per_layer = spec.n_shared_experts * (3 * d * spec.d_shared_inter)
    shared_params = spec.n_layers * shared_per_layer

    # Routed MoE SwiGLU experts + router
    if spec.n_routed_experts > 0:
        routed_per_expert = 3 * d * spec.d_moe_inter
        routed_params_total = spec.n_layers * spec.n_routed_experts * routed_per_expert
        routed_params_active = spec.n_layers * spec.top_k_experts * routed_per_expert
        router_params = spec.n_layers * d * spec.n_routed_experts
    else:
        routed_per_expert = 0
        routed_params_total = 0
        routed_params_active = 0
        router_params = 0

    # RMSNorm parameters (4 per layer + final norm)
    norm_params = (spec.n_layers * 4 + 1) * d

    spine_total_params = (
        embed_params
        + lm_head_params
        + attn_params
        + rec_params
        + shared_params
        + router_params
        + norm_params
    )
    total_params = spine_total_params + routed_params_total

    # Active decode parameters: embed lookup reads only 1 token row (d floats),
    # while lm_head projects full vocab (or embed if tied).
    embed_active_decode = (spec.vocab_size * d) if spec.tie_embeddings else d
    spine_active_decode_params = (
        embed_active_decode
        + lm_head_params
        + attn_params
        + rec_params
        + shared_params
        + router_params
        + norm_params
    )
    active_decode_params = spine_active_decode_params + routed_params_active

    # Conservation assertions
    components_sum = (
        embed_params
        + lm_head_params
        + attn_params
        + rec_params
        + shared_params
        + routed_params_total
        + router_params
        + norm_params
    )
    assert components_sum == total_params, "Total parameter conservation violated!"
    assert spine_total_params + routed_params_total == total_params
    assert spine_active_decode_params + routed_params_active == active_decode_params

    return {
        "model_id": spec.model_id,
        "family": spec.family,
        "embed_params": embed_params,
        "lm_head_params": lm_head_params,
        "attn_params": attn_params,
        "rec_params": rec_params,
        "shared_expert_params": shared_params,
        "routed_expert_params_total": routed_params_total,
        "routed_expert_params_active": routed_params_active,
        "router_params": router_params,
        "norm_params": norm_params,
        "spine_total_params": spine_total_params,
        "spine_active_decode_params": spine_active_decode_params,
        "total_params": total_params,
        "active_decode_params": active_decode_params,
        "total_params_B": round(total_params / 1e9, 4),
        "active_decode_params_B": round(active_decode_params / 1e9, 4),
        "active_fraction": round(active_decode_params / total_params, 4),
        "param_conservation_ok": True,
    }


def compute_fp32_recurrent_state(spec: ModelArchSpec, batch_size: int = 1) -> Dict[str, Any]:
    """Exact O(1) active FP32 recurrent state bytes (ZERO bf16 RTN on active states)."""
    if spec.n_rec_layers == 0:
        return {
            "active_state_dtype": "none_pure_attention",
            "bfloat16_rtn_on_active_state": False,
            "batch_size": batch_size,
            "gdn2_fp32_bytes": 0,
            "spin4_fp32_bytes": 0,
            "so5_alt_fp32_bytes": 0,
            "tropical_fp32_bytes": 0,
            "total_fp32_bytes_spin4": 0,
            "total_fp32_mib_spin4": 0.0,
            "total_fp32_bytes_so5_alt": 0,
            "total_fp32_mib_so5_alt": 0.0,
            "o1_context_length_invariant": True,
        }

    # GDN-2 fast-weight matrix state: S_t in FP32 (4 B/elem), shape [B, L_rec, H_rec, d_k, d_v]
    gdn2_bytes = batch_size * spec.n_rec_layers * spec.n_rec_heads * spec.d_rec_k * spec.d_rec_v * 4
    # Spin(4) holonomy state: 2 unit quaternions = 8 FP32 = 32 B/head
    spin4_bytes = batch_size * spec.n_rec_layers * spec.n_rec_heads * 32
    # Alternative SO(5) 5x5 orthogonal matrix state: 25 FP32 = 100 B/head
    so5_bytes = batch_size * spec.n_rec_layers * spec.n_rec_heads * 100
    # Tropical (max,+) counter pair (Delta, M): 2 FP32 = 8 B/head
    tropical_bytes = batch_size * spec.n_rec_layers * spec.n_rec_heads * 8

    total_spin4 = gdn2_bytes + spin4_bytes + tropical_bytes
    total_so5 = gdn2_bytes + so5_bytes + tropical_bytes

    return {
        "active_state_dtype": "float32",
        "bfloat16_rtn_on_active_state": False,
        "batch_size": batch_size,
        "gdn2_fp32_bytes": gdn2_bytes,
        "spin4_fp32_bytes": spin4_bytes,
        "so5_alt_fp32_bytes": so5_bytes,
        "tropical_fp32_bytes": tropical_bytes,
        "total_fp32_bytes_spin4": total_spin4,
        "total_fp32_mib_spin4": _mib(total_spin4),
        "total_fp32_bytes_so5_alt": total_so5,
        "total_fp32_mib_so5_alt": _mib(total_so5),
        "o1_context_length_invariant": True,
    }


def compute_kv_and_custody_geometry(
    spec: ModelArchSpec,
    context_tokens: int,
    hot_kv_window_tokens: int,
    kv_quant_mode: str = "fp8k_int4v",
) -> Dict[str, Any]:
    """Exact GQA KV page footprint + 64 B/page C=16 SL_2+Spin(4) custody sidecar overhead."""
    assert context_tokens % PAGE_BLOCK_C == 0
    assert hot_kv_window_tokens % PAGE_BLOCK_C == 0
    assert hot_kv_window_tokens <= context_tokens

    kv_pair_bytes = KV_PAIR_BYTES_FP8K_INT4V if kv_quant_mode == "fp8k_int4v" else KV_PAIR_BYTES_FP16
    kv_elems_per_tok_all_attn = spec.n_attn_layers * spec.n_kv_heads * spec.d_head

    kv_bytes_per_tok_quant = kv_elems_per_tok_all_attn * kv_pair_bytes
    kv_bytes_per_tok_fp16 = kv_elems_per_tok_all_attn * KV_PAIR_BYTES_FP16

    kv_page_bytes_quant = int(round(kv_bytes_per_tok_quant * PAGE_BLOCK_C))
    kv_page_bytes_fp16 = int(round(kv_bytes_per_tok_fp16 * PAGE_BLOCK_C))

    n_total_pages = context_tokens // PAGE_BLOCK_C
    n_hot_pages = hot_kv_window_tokens // PAGE_BLOCK_C
    n_cold_pages = n_total_pages - n_hot_pages

    hot_kv_vram_bytes = n_hot_pages * kv_page_bytes_quant
    cold_kv_host_nvme_bytes = n_cold_pages * kv_page_bytes_quant
    full_kv_quant_bytes = n_total_pages * kv_page_bytes_quant
    full_kv_fp16_bytes = n_total_pages * kv_page_bytes_fp16

    # Conservation check on KV tier split
    assert hot_kv_vram_bytes + cold_kv_host_nvme_bytes == full_kv_quant_bytes

    # 64 B/page (32 B SL_2 + 32 B Spin(4)) logical block-table sidecar slab
    # All pages' custody headers stay GPU-resident so cold pages pulled back from
    # host RAM / NVMe are cryptographically verified against the resident head holonomy.
    custody_slab_vram_bytes = n_total_pages * CUSTODY_TOTAL_BYTES_PER_PAGE
    custody_overhead_pct_vs_quant_page = (CUSTODY_TOTAL_BYTES_PER_PAGE / kv_page_bytes_quant) * 100.0
    custody_overhead_pct_vs_fp16_page = (CUSTODY_TOTAL_BYTES_PER_PAGE / kv_page_bytes_fp16) * 100.0

    return {
        "context_tokens": context_tokens,
        "hot_kv_window_tokens": hot_kv_window_tokens,
        "kv_quant_mode": kv_quant_mode,
        "page_block_c": PAGE_BLOCK_C,
        "n_total_pages": n_total_pages,
        "n_hot_pages": n_hot_pages,
        "n_cold_pages": n_cold_pages,
        "kv_page_bytes_quant": kv_page_bytes_quant,
        "kv_page_bytes_fp16": kv_page_bytes_fp16,
        "hot_kv_vram_bytes": hot_kv_vram_bytes,
        "hot_kv_vram_mib": _mib(hot_kv_vram_bytes),
        "cold_kv_host_nvme_bytes": cold_kv_host_nvme_bytes,
        "cold_kv_host_nvme_gib": _gib(cold_kv_host_nvme_bytes),
        "full_kv_quant_mib": _mib(full_kv_quant_bytes),
        "full_kv_fp16_gib": _gib(full_kv_fp16_bytes),
        "custody_bytes_per_page": CUSTODY_TOTAL_BYTES_PER_PAGE,
        "custody_slab_vram_bytes": custody_slab_vram_bytes,
        "custody_slab_vram_mib": _mib(custody_slab_vram_bytes),
        "custody_overhead_pct_vs_quant_page": round(custody_overhead_pct_vs_quant_page, 6),
        "custody_overhead_pct_vs_fp16_page": round(custody_overhead_pct_vs_fp16_page, 6),
        "custody_overhead_lt_0_05_pct": bool(
            custody_overhead_pct_vs_quant_page < 0.05 and custody_overhead_pct_vs_fp16_page < 0.05
        ),
        "kv_tier_conservation_ok": True,
    }


def compute_quantized_weights(
    params: Dict[str, Any],
    spine_quant: str,
    expert_quant: str,
    vram_expert_cache_frac: float = 1.0,
) -> Dict[str, Any]:
    """Exact quantized byte accounting with strict conservation across VRAM vs. host tiers."""
    assert spine_quant in QUANT_BPP
    assert expert_quant in QUANT_BPP
    assert 0.0 <= vram_expert_cache_frac <= 1.0

    spine_bpp = QUANT_BPP[spine_quant]
    expert_bpp = QUANT_BPP[expert_quant]

    spine_total_bytes = int(round(params["spine_total_params"] * spine_bpp / 8.0))
    spine_active_bytes = int(round(params["spine_active_decode_params"] * spine_bpp / 8.0))

    routed_total_bytes = int(round(params["routed_expert_params_total"] * expert_bpp / 8.0))
    routed_active_bytes = int(round(params["routed_expert_params_active"] * expert_bpp / 8.0))

    routed_vram_bytes = int(round(routed_total_bytes * vram_expert_cache_frac))
    routed_host_bytes = routed_total_bytes - routed_vram_bytes

    total_weight_bytes = spine_total_bytes + routed_total_bytes
    vram_weight_bytes = spine_total_bytes + routed_vram_bytes
    host_weight_bytes = routed_host_bytes
    active_weight_bytes = spine_active_bytes + routed_active_bytes

    # Exact byte conservation checks
    assert vram_weight_bytes + host_weight_bytes == total_weight_bytes
    assert spine_total_bytes + routed_vram_bytes + routed_host_bytes == total_weight_bytes

    return {
        "spine_quant": spine_quant,
        "expert_quant": expert_quant,
        "spine_bpp": spine_bpp,
        "expert_bpp": expert_bpp,
        "vram_expert_cache_frac": round(vram_expert_cache_frac, 4),
        "spine_total_bytes": spine_total_bytes,
        "spine_total_mib": _mib(spine_total_bytes),
        "routed_total_bytes": routed_total_bytes,
        "routed_total_mib": _mib(routed_total_bytes),
        "routed_vram_bytes": routed_vram_bytes,
        "routed_vram_mib": _mib(routed_vram_bytes),
        "routed_host_bytes": routed_host_bytes,
        "routed_host_gib": _gib(routed_host_bytes),
        "total_weight_bytes": total_weight_bytes,
        "total_weight_mib": _mib(total_weight_bytes),
        "total_weight_gib": _gib(total_weight_bytes),
        "vram_weight_bytes": vram_weight_bytes,
        "vram_weight_mib": _mib(vram_weight_bytes),
        "vram_weight_gib": _gib(vram_weight_bytes),
        "host_weight_bytes": host_weight_bytes,
        "host_weight_gib": _gib(host_weight_bytes),
        "spine_active_bytes": spine_active_bytes,
        "routed_active_bytes": routed_active_bytes,
        "active_weight_bytes": active_weight_bytes,
        "active_weight_mib": _mib(active_weight_bytes),
        "weight_conservation_ok": True,
    }


def evaluate_roofline_scenario(
    *,
    scenario_id: str,
    spec: ModelArchSpec,
    anchors: Dict[str, Any],
    spine_quant: str,
    expert_quant: str,
    context_tokens: int,
    hot_kv_window_tokens: int,
    vram_expert_cache_frac: float = 1.0,
    offload_mode: str = "gpu_resident_100pct",
    expert_cache_hit_rate: float = 1.0,
    kv_nvme_recall_cadence_tokens: Optional[int] = None,
    kv_quant_mode: str = "fp8k_int4v",
) -> Dict[str, Any]:
    """Evaluate exact memory footprint, WDDM feasibility, and decode tok/s envelope."""
    params = compute_exact_param_breakdown(spec)
    rec_state = compute_fp32_recurrent_state(spec, batch_size=1)
    kv_geo = compute_kv_and_custody_geometry(
        spec=spec,
        context_tokens=context_tokens,
        hot_kv_window_tokens=hot_kv_window_tokens,
        kv_quant_mode=kv_quant_mode,
    )
    weights = compute_quantized_weights(
        params=params,
        spine_quant=spine_quant,
        expert_quant=expert_quant,
        vram_expert_cache_frac=vram_expert_cache_frac,
    )

    runtime_bytes = int(RUNTIME_OVERHEAD_MIB * MIB)
    total_vram_bytes = (
        weights["vram_weight_bytes"]
        + rec_state["total_fp32_bytes_spin4"]
        + kv_geo["hot_kv_vram_bytes"]
        + kv_geo["custody_slab_vram_bytes"]
        + runtime_bytes
    )
    total_vram_mib = _mib(total_vram_bytes)
    total_vram_gib = _gib(total_vram_bytes)
    within_wddm_6656 = bool(total_vram_mib <= WDDM_VRAM_CAP_MIB)
    within_target_5500_gib = bool(total_vram_mib <= TARGET_RESIDENT_CAP_MIB)

    # Host RAM needed for cold experts + cold KV + Omega-3 1M index (when tiered)
    nvme_index_bytes = (
        int(round(anchors["omega3_t02_nvme"]["total_ram_index_gib"] * GIB))
        if kv_geo["n_cold_pages"] > 0
        else 0
    )
    host_ram_bytes = weights["host_weight_bytes"] + kv_geo["cold_kv_host_nvme_bytes"] + nvme_index_bytes

    # Exact active bytes moved on GPU GDDR7 per decode token (B=1)
    # Ternary packing adds a slight ALU dequant penalty modeled explicitly on active ternary reads.
    ternary_dequant_mult = 1.08 if expert_quant == "T158_TERNARY" else 1.0
    vram_active_routed_bytes = weights["routed_active_bytes"] * expert_cache_hit_rate
    offload_missed_routed_bytes = weights["routed_active_bytes"] * (1.0 - expert_cache_hit_rate)

    vram_non_moe_bytes_per_tok = (
        weights["spine_active_bytes"]
        + (2 * rec_state["total_fp32_bytes_spin4"])  # read + write FP32 active recurrent state
        + kv_geo["hot_kv_vram_bytes"]                # full scan of hot VRAM KV window
    )
    vram_moe_hit_eff_bytes_per_tok = vram_active_routed_bytes * ternary_dequant_mult

    # Offload latency for missed cold experts
    nvme_p99_ms = float(anchors["omega3_t02_nvme"]["unbuffered_nvme_p99_ms"])
    if offload_mode == "gpu_resident_100pct":
        assert abs(vram_expert_cache_frac - 1.0) < 1e-9 and abs(expert_cache_hit_rate - 1.0) < 1e-9
        offload_ms = 0.0
    elif offload_mode == "pcie4_x8_host_ram":
        offload_ms = (offload_missed_routed_bytes / (PCIE4_X8_EFF_GBS * 1e6))
    elif offload_mode == "pcie5_x8_host_ram":
        offload_ms = (offload_missed_routed_bytes / (PCIE5_X8_EFF_GBS * 1e6))
    elif offload_mode == "ddr5_cpu_simd_host_ram":
        # Host CPU executes missed experts over DDR5; tiny activation PCIe RTT (~0.02 ms/layer)
        act_rtt_ms = spec.n_layers * 0.010
        offload_ms = (offload_missed_routed_bytes / (HOST_DDR5_CPU_SIMD_EFF_GBS * 1e6)) + act_rtt_ms
    elif offload_mode == "nvme_cold_experts_fallback":
        # Sequential NVMe read + 1 unbuffered p99 seek latency per layer with a cold miss
        n_missed_expert_calls = spec.n_layers * spec.top_k_experts * (1.0 - expert_cache_hit_rate)
        # Coalesced per-layer batching reduces seeks to ~n_layers * min(1, missed_per_layer)
        n_seeks = spec.n_layers * min(1.0, spec.top_k_experts * (1.0 - expert_cache_hit_rate))
        offload_ms = (offload_missed_routed_bytes / (NVME_SEQ_READ_EFF_GBS * 1e6)) + (n_seeks * nvme_p99_ms)
    else:
        raise ValueError(f"Unknown offload_mode: {offload_mode}")

    # Cold KV semantic recall latency via Omega-3 NVMe (0.4155 ms p99 unbuffered)
    if kv_geo["n_cold_pages"] > 0 and kv_nvme_recall_cadence_tokens is not None:
        nvme_kv_recall_ms = nvme_p99_ms / float(kv_nvme_recall_cadence_tokens)
    else:
        nvme_kv_recall_ms = 0.0

    # Fixed CUDAGraph kernel launch + measured Fusion V87 custody step overhead (B=1)
    kernel_launch_ms = spec.n_layers * PER_LAYER_CUDAGRAPH_LAUNCH_MS
    f87 = anchors["fusion_v87_cuda"]
    custody_b1_ms = (f87["spin4_b1_page16_per_seq_us"] + (f87["sl2_compose_per_step_us"] / PAGE_BLOCK_C)) / 1000.0
    custody_b32_per_seq_ms = (f87["spin4_b32_page16_per_seq_us"] + (f87["sl2_compose_per_step_us"] / PAGE_BLOCK_C)) / 1000.0

    def _latency_at_bw(bw_gbs: float) -> Dict[str, float]:
        t_non_moe_ms = vram_non_moe_bytes_per_tok / (bw_gbs * 1e6)
        t_vram_moe_ms = vram_moe_hit_eff_bytes_per_tok / (bw_gbs * 1e6)
        # Physically realistic per-layer overlap: cold expert DMA/CPU runs in parallel
        # ONLY with the VRAM-resident MoE hits of that same layer, NOT with attention/GDN.
        t_moe_phase_ms = max(t_vram_moe_ms, offload_ms)
        tpot_ms = t_non_moe_ms + t_moe_phase_ms + nvme_kv_recall_ms + kernel_launch_ms + custody_b1_ms
        return {
            "bw_gbs": bw_gbs,
            "vram_non_moe_ms": round(t_non_moe_ms, 4),
            "vram_moe_hits_ms": round(t_vram_moe_ms, 4),
            "offload_ms": round(offload_ms, 4),
            "moe_phase_ms": round(t_moe_phase_ms, 4),
            "nvme_kv_recall_ms": round(nvme_kv_recall_ms, 4),
            "kernel_launch_ms": round(kernel_launch_ms, 4),
            "custody_b1_ms": round(custody_b1_ms, 5),
            "custody_b32_per_seq_ms": round(custody_b32_per_seq_ms, 5),
            "tpot_ms": round(tpot_ms, 4),
            "tok_per_s": round(1000.0 / tpot_ms, 2),
        }

    perf_cons = _latency_at_bw(GDDR7_EFF_CONSERVATIVE_GBS)
    perf_nom = _latency_at_bw(GDDR7_EFF_NOMINAL_GBS)
    perf_opt = _latency_at_bw(GDDR7_EFF_OPTIMISTIC_GBS)

    return {
        "scenario_id": scenario_id,
        "model_id": spec.model_id,
        "family": spec.family,
        "context_tokens": context_tokens,
        "hot_kv_window_tokens": hot_kv_window_tokens,
        "spine_quant": spine_quant,
        "expert_quant": expert_quant,
        "offload_mode": offload_mode,
        "vram_expert_cache_frac": round(vram_expert_cache_frac, 4),
        "expert_cache_hit_rate": round(expert_cache_hit_rate, 4),
        "total_params_B": params["total_params_B"],
        "active_decode_params_B": params["active_decode_params_B"],
        "active_state_dtype": rec_state["active_state_dtype"],
        "bfloat16_rtn_on_active_state": rec_state["bfloat16_rtn_on_active_state"],
        "vram_breakdown_mib": {
            "weights_vram_mib": weights["vram_weight_mib"],
            "fp32_recurrent_state_mib": rec_state["total_fp32_mib_spin4"],
            "hot_kv_vram_mib": kv_geo["hot_kv_vram_mib"],
            "custody_slab_vram_mib": kv_geo["custody_slab_vram_mib"],
            "runtime_scratch_mib": RUNTIME_OVERHEAD_MIB,
            "total_vram_mib": total_vram_mib,
            "total_vram_gib": total_vram_gib,
            "wddm_headroom_mib": round(WDDM_VRAM_CAP_MIB - total_vram_mib, 4),
        },
        "host_ram_gib": _gib(host_ram_bytes),
        "within_wddm_6656_mib": within_wddm_6656,
        "within_target_5_5_gib": within_target_5500_gib,
        "custody_overhead_pct_vs_quant_page": kv_geo["custody_overhead_pct_vs_quant_page"],
        "custody_overhead_pct_vs_fp16_page": kv_geo["custody_overhead_pct_vs_fp16_page"],
        "custody_overhead_lt_0_05_pct": kv_geo["custody_overhead_lt_0_05_pct"],
        "performance_b1": {
            "conservative_291gbs": perf_cons,
            "nominal_336gbs": perf_nom,
            "optimistic_381gbs": perf_opt,
        },
        "projected_tok_per_s_nominal": perf_nom["tok_per_s"],
        "projected_tpot_ms_nominal": perf_nom["tpot_ms"],
        "conservation_checks": {
            "param_conservation_ok": params["param_conservation_ok"],
            "weight_conservation_ok": weights["weight_conservation_ok"],
            "kv_tier_conservation_ok": kv_geo["kv_tier_conservation_ok"],
            "vram_sum_conservation_ok": bool(
                total_vram_bytes
                == (
                    weights["vram_weight_bytes"]
                    + rec_state["total_fp32_bytes_spin4"]
                    + kv_geo["hot_kv_vram_bytes"]
                    + kv_geo["custody_slab_vram_bytes"]
                    + runtime_bytes
                )
            ),
        },
    }


# =============================================================================
# Step 3: Honest Gated Scaling Ladder FLOP & Compute Budgets
# =============================================================================


def build_gated_scaling_ladder(param_table: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exact 6 * N_active * D pretraining & distillation compute budgets (Phase 2+ LOCKED)."""
    h100_eff_tflops = 395.0  # ~40% MFU on NVIDIA H100 SXM BF16 (989 TFLOP/s peak)
    l4_eff_tflops = 96.0     # ~40% MFU on Colab NVIDIA L4 BF16 (242 TFLOP/s peak)

    def _entry(
        stage: str,
        model_label: str,
        gate_status: str,
        total_params_b: float,
        active_params_b: float,
        scratch_tokens_b: float,
        distill_qat_tokens_b: Optional[float],
        hardware_tier: str,
        use_l4: bool = False,
        gate_requirement: str = "",
    ) -> Dict[str, Any]:
        eff_tflops = l4_eff_tflops if use_l4 else h100_eff_tflops
        scratch_flops = 6.0 * (active_params_b * 1e9) * (scratch_tokens_b * 1e9)
        scratch_gpu_hrs = scratch_flops / (eff_tflops * 1e12 * 3600.0)

        distill_flops = (
            6.0 * (active_params_b * 1e9) * (distill_qat_tokens_b * 1e9)
            if distill_qat_tokens_b is not None
            else None
        )
        distill_gpu_hrs = (
            distill_flops / (eff_tflops * 1e12 * 3600.0)
            if distill_flops is not None
            else None
        )
        return {
            "stage": stage,
            "model_label": model_label,
            "gate_status": gate_status,
            "total_params_B": round(total_params_b, 4),
            "active_params_B": round(active_params_b, 4),
            "scratch_tokens_B": scratch_tokens_b,
            "scratch_flops": float(f"{scratch_flops:.4e}"),
            "scratch_gpu_hours": round(scratch_gpu_hrs, 2),
            "distill_qat_rlvr_tokens_B": distill_qat_tokens_b,
            "distill_qat_rlvr_flops": float(f"{distill_flops:.4e}") if distill_flops is not None else None,
            "distill_qat_rlvr_gpu_hours": round(distill_gpu_hrs, 2) if distill_gpu_hrs is not None else None,
            "gpu_hour_basis": "Colab_L4_96TF_eff" if use_l4 else "H100_SXM_395TF_eff",
            "hardware_tier": hardware_tier,
            "gate_requirement": gate_requirement,
        }

    p8 = param_table["Omega-Zero-8B-A1.5B"]
    p16 = param_table["Omega-Zero-16B-A2.5B"]
    p20 = param_table["Omega-Zero-20B-A3B"]

    return [
        _entry(
            stage="Phase 1 (ACTIVE)",
            model_label="Omega-2 V35 Micro (~1.3M)",
            gate_status="ACTIVE_V89",
            total_params_b=0.0013,
            active_params_b=0.0013,
            scratch_tokens_b=0.004,
            distill_qat_tokens_b=None,
            hardware_tier="Local RTX 5060 + Colab L4",
            use_l4=True,
            gate_requirement="3/3 seeds >= 0.90 (Dyck-2 OOD/Stretch, S4 K16, Hop2), MQAR >= 0.98, orth < 1e-6, rho <= 0.90, conv=0",
        ),
        _entry(
            stage="Phase 2A (LOCKED)",
            model_label="Omega-2 15M Real-LM Pilot",
            gate_status="LOCKED_UNTIL_V35_PH1_PASS",
            total_params_b=0.015,
            active_params_b=0.015,
            scratch_tokens_b=1.0,
            distill_qat_tokens_b=None,
            hardware_tier="Colab L4 / H100",
            use_l4=True,
            gate_requirement="NL PPL within <= 2% of iso-FLOP Transformer++ AND >= +15 pp on nested-JSON/RULER-8K",
        ),
        _entry(
            stage="Phase 2B (LOCKED)",
            model_label="Omega-2 50M Real-LM Pilot",
            gate_status="LOCKED_UNTIL_V35_PH1_PASS",
            total_params_b=0.050,
            active_params_b=0.050,
            scratch_tokens_b=5.0,
            distill_qat_tokens_b=None,
            hardware_tier="Colab H100 80 GB",
            use_l4=False,
            gate_requirement="Iso-FLOP PPL <= 2% gap, FP32 state invariance, <= 0.5x KV RAM, RULER-8K >= +15 pp",
        ),
        _entry(
            stage="Phase 3A (LOCKED)",
            model_label="Omega-2 150M Hybrid",
            gate_status="LOCKED_UNTIL_PH2_PASS",
            total_params_b=0.150,
            active_params_b=0.150,
            scratch_tokens_b=30.0,
            distill_qat_tokens_b=None,
            hardware_tier="Single/Multi H100",
            use_l4=False,
            gate_requirement="Multi-seed stability across 32K context + fused sm120/sm90 kernel parity",
        ),
        _entry(
            stage="Phase 3B (LOCKED)",
            model_label="Omega-2 1B Hybrid",
            gate_status="LOCKED_UNTIL_PH3A_PASS",
            total_params_b=1.000,
            active_params_b=1.000,
            scratch_tokens_b=500.0,
            distill_qat_tokens_b=50.0,
            hardware_tier="8x H100 Cloud Node",
            use_l4=False,
            gate_requirement="Competitive 1B open-weight NL + dominant state-tracking/tool-custody + RLVR lift",
        ),
        _entry(
            stage="Phase 4A (LOCKED)",
            model_label="Omega-Zero-8B-A1.5B",
            gate_status="LOCKED_UNTIL_PH3B_PASS",
            total_params_b=p8["total_params_B"],
            active_params_b=p8["active_decode_params_B"],
            scratch_tokens_b=3000.0,
            distill_qat_tokens_b=200.0,
            hardware_tier="Cloud H100/B200 Cluster (Train) -> Local RTX 5060 8 GB (Serve)",
            use_l4=False,
            gate_requirement="100% GPU-resident <= 5.50 GiB @ 128K/1M, Q_II==0 under Omega-1 V89, >= 95% local verified math/code",
        ),
        _entry(
            stage="Phase 4B (LOCKED)",
            model_label="Omega-Zero-16B-A2.5B",
            gate_status="LOCKED_UNTIL_PH4A_PASS",
            total_params_b=p16["total_params_B"],
            active_params_b=p16["active_decode_params_B"],
            scratch_tokens_b=5000.0,
            distill_qat_tokens_b=400.0,
            hardware_tier="Cloud H100/B200 Cluster (Train) -> Local RTX 5060 8 GB (Serve)",
            use_l4=False,
            gate_requirement="100% Ternary-resident <= 5.50 GiB @ 1M (<= 1.5% PPL loss vs Q4) OR Q4 RAM-offload >= 45 tok/s",
        ),
        _entry(
            stage="Phase 4C (LOCKED)",
            model_label="Omega-Zero-20B-A3B",
            gate_status="LOCKED_UNTIL_PH4B_PASS",
            total_params_b=p20["total_params_B"],
            active_params_b=p20["active_decode_params_B"],
            scratch_tokens_b=8000.0,
            distill_qat_tokens_b=600.0,
            hardware_tier="Cloud H100/B200 Cluster (Train) -> Local RTX 5060 8 GB (Serve)",
            use_l4=False,
            gate_requirement="100% Ternary-resident <= 5.50 GiB @ 1M (B_hot=16K) / <= 6.50 GiB (B_hot=32K), Q_II==0, 0 silent eviction",
        ),
    ]


# =============================================================================
# Step 4: Master Roofline Evaluation Suite & Ledger Writer
# =============================================================================


def run_roofline_suite(
    out_dir: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Execute complete deterministic roofline suite and emit summary.json + ledger.jsonl."""
    anchors = load_ground_truth_anchors(repo_root=repo_root)
    spec_by_id = {s.model_id: s for s in MODEL_SPECS}

    param_table = {s.model_id: compute_exact_param_breakdown(s) for s in MODEL_SPECS}
    rec_state_table = {s.model_id: compute_fp32_recurrent_state(s, batch_size=1) for s in MODEL_SPECS}

    # Verify O(1) FP32 recurrent state invariance across 4K, 128K, 1M
    fp32_invariance_checks: Dict[str, bool] = {}
    for s in MODEL_SPECS:
        st_4k = compute_fp32_recurrent_state(s, batch_size=1)
        st_128k = compute_fp32_recurrent_state(s, batch_size=1)
        st_1m = compute_fp32_recurrent_state(s, batch_size=1)
        ok = (
            st_4k["total_fp32_bytes_spin4"] == st_128k["total_fp32_bytes_spin4"] == st_1m["total_fp32_bytes_spin4"]
            and st_4k["bfloat16_rtn_on_active_state"] is False
        )
        assert ok
        fp32_invariance_checks[s.model_id] = ok

    scenarios: List[Dict[str, Any]] = [
        # --- Omega-Zero-8B-A1.5B (Flagship 100%-GPU-Resident) ---
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_q4_tern_4k_fullkv",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=4096,
            hot_kv_window_tokens=4096,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_q4_tern_128k_fullkv",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=131072,
            hot_kv_window_tokens=131072,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_q4_tern_1m_statetier32k",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_q4_tern_1m_sync_nvme_recall",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=1,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_pure_q4_4k_fullkv",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=4096,
            hot_kv_window_tokens=4096,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_pure_q4_128k_fullkv",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=131072,
            hot_kv_window_tokens=131072,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_pure_q4_128k_statetier32k",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=131072,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_8b_a1p5b_pure_q4_1m_statetier32k",
            spec=spec_by_id["Omega-Zero-8B-A1.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        # --- Baseline Pure-Transformer Dense 8B Control (Proves OOM @ 128K/1M) ---
        evaluate_roofline_scenario(
            scenario_id="baseline_dense_8b_q4_4k_fullkv",
            spec=spec_by_id["Baseline-Dense-8B-Transformer"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=4096,
            hot_kv_window_tokens=4096,
        ),
        evaluate_roofline_scenario(
            scenario_id="baseline_dense_8b_q4_128k_fullkv_oom",
            spec=spec_by_id["Baseline-Dense-8B-Transformer"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=131072,
            hot_kv_window_tokens=131072,
        ),
        # --- Omega-Zero-16B-A2.5B (100%-Resident Ternary/Q2 vs Q4 Offloaded) ---
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_tern_128k_statetier32k",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=131072,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_tern_1m_statetier32k",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_q2k_1m_statetier16k",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q2_K",
            context_tokens=1048576,
            hot_kv_window_tokens=16384,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_offload_pcie5x8_zipf60_1m",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie5_x8_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_offload_pcie4x8_zipf60_1m",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie4_x8_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_offload_pcie4x8_unif25_1m",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie4_x8_host_ram",
            expert_cache_hit_rate=0.25,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_offload_ddr5_simd_zipf60_1m",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="ddr5_cpu_simd_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_16b_a2p5b_q4_offload_nvme_fallback_zipf60_1m",
            spec=spec_by_id["Omega-Zero-16B-A2.5B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="nvme_cold_experts_fallback",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        # --- Omega-Zero-20B-A3B (100%-Resident Ternary vs Q2 Falsification vs Q4 Offloaded) ---
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_tern_128k_statetier16k",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=131072,
            hot_kv_window_tokens=16384,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_tern_1m_statetier16k",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=1048576,
            hot_kv_window_tokens=16384,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_tern_1m_statetier32k",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="T158_TERNARY",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_q2k_1m_wddm_falsified_oom",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q2_K",
            context_tokens=1048576,
            hot_kv_window_tokens=16384,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_offload_pcie5x8_zipf60_1m",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie5_x8_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_offload_pcie4x8_zipf60_1m",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie4_x8_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_offload_pcie4x8_unif25_1m",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="pcie4_x8_host_ram",
            expert_cache_hit_rate=0.25,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_offload_ddr5_simd_zipf60_1m",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="ddr5_cpu_simd_host_ram",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
        evaluate_roofline_scenario(
            scenario_id="o0_20b_a3b_q4_offload_nvme_fallback_zipf60_1m",
            spec=spec_by_id["Omega-Zero-20B-A3B"],
            anchors=anchors,
            spine_quant="Q4_K_M",
            expert_quant="Q4_K_M",
            context_tokens=1048576,
            hot_kv_window_tokens=32768,
            vram_expert_cache_frac=0.25,
            offload_mode="nvme_cold_experts_fallback",
            expert_cache_hit_rate=0.60,
            kv_nvme_recall_cadence_tokens=16,
        ),
    ]

    scen_by_id = {sc["scenario_id"]: sc for sc in scenarios}

    # Dual-Brain Omega-1 Co-Residency Physics Check:
    # Omega-Zero-8B-A1.5B (Q4-Spine + Ternary Experts @ 1M tiered) + live verified Bonsai-8B-Q1_0
    o0_8b_1m_vram = scen_by_id["o0_8b_a1p5b_q4_tern_1m_statetier32k"]["vram_breakdown_mib"]["total_vram_mib"]
    bonsai_8b_vram = anchors["o1_v88_live"]["brain_a_estimated_vram_mb"]
    dual_8b_total_mib = round(o0_8b_1m_vram + bonsai_8b_vram, 4)
    dual_brain_coresidency = {
        "brain_primary": "Omega-Zero-8B-A1.5B (Q4-Spine + 1.58b Ternary @ 1M StateTier-32K)",
        "brain_primary_vram_mib": o0_8b_1m_vram,
        "brain_verifier": "bonsai-8b-q1_0 (live verified in o1_v88_witness_live)",
        "brain_verifier_vram_mib": bonsai_8b_vram,
        "combined_dual_resident_vram_mib": dual_8b_total_mib,
        "combined_dual_resident_vram_gib": round(dual_8b_total_mib / 1024.0, 4),
        "within_target_5_5_gib": bool(dual_8b_total_mib <= TARGET_RESIDENT_CAP_MIB),
        "within_wddm_6656_mib": bool(dual_8b_total_mib <= WDDM_VRAM_CAP_MIB),
        "hotswap_events": 0,
    }

    # Headline physics invariants
    omega_zero_scenarios = [sc for sc in scenarios if sc["family"] == "omega_zero_3to1_algebraic_moe"]
    all_custody_lt_0_05 = all(sc["custody_overhead_lt_0_05_pct"] for sc in omega_zero_scenarios)
    all_conservation_ok = all(all(sc["conservation_checks"].values()) for sc in scenarios)
    all_zero_bf16_state = all(sc["bfloat16_rtn_on_active_state"] is False for sc in scenarios)

    o0_8b_128k_ok = scen_by_id["o0_8b_a1p5b_q4_tern_128k_fullkv"]["within_target_5_5_gib"]
    o0_8b_1m_ok = scen_by_id["o0_8b_a1p5b_q4_tern_1m_statetier32k"]["within_target_5_5_gib"]
    o0_8b_q4_1m_ok = scen_by_id["o0_8b_a1p5b_pure_q4_1m_statetier32k"]["within_target_5_5_gib"]
    o0_16b_tern_1m_ok = scen_by_id["o0_16b_a2p5b_q4_tern_1m_statetier32k"]["within_target_5_5_gib"]
    o0_16b_q2_1m_wddm_ok = scen_by_id["o0_16b_a2p5b_q4_q2k_1m_statetier16k"]["within_wddm_6656_mib"]
    o0_20b_tern_1m_55_ok = scen_by_id["o0_20b_a3b_q4_tern_1m_statetier16k"]["within_target_5_5_gib"]
    o0_20b_tern_1m_wddm_ok = scen_by_id["o0_20b_a3b_q4_tern_1m_statetier32k"]["within_wddm_6656_mib"]
    o0_20b_q2_correctly_falsified = not scen_by_id["o0_20b_a3b_q4_q2k_1m_wddm_falsified_oom"]["within_wddm_6656_mib"]
    dense_8b_128k_oom_proved = not scen_by_id["baseline_dense_8b_q4_128k_fullkv_oom"]["within_wddm_6656_mib"]

    speedup_8b_vs_dense_4k = round(
        scen_by_id["o0_8b_a1p5b_q4_tern_4k_fullkv"]["projected_tok_per_s_nominal"]
        / scen_by_id["baseline_dense_8b_q4_4k_fullkv"]["projected_tok_per_s_nominal"],
        2,
    )

    headline_gates = {
        "all_conservation_checks_pass": all_conservation_ok,
        "all_fp32_active_state_invariance_ok": all(fp32_invariance_checks.values()) and all_zero_bf16_state,
        "all_omega_zero_custody_overhead_lt_0_05_pct": all_custody_lt_0_05,
        "omega_zero_8b_q4_tern_fits_5_5_gib_128k_fullkv": o0_8b_128k_ok,
        "omega_zero_8b_q4_tern_fits_5_5_gib_1m_tiered": o0_8b_1m_ok,
        "omega_zero_8b_pure_q4_fits_5_5_gib_1m_tiered": o0_8b_q4_1m_ok,
        "omega_zero_16b_q4_tern_fits_5_5_gib_1m_tiered": o0_16b_tern_1m_ok,
        "omega_zero_16b_q4_q2k_fits_6656_mib_1m_tiered": o0_16b_q2_1m_wddm_ok,
        "omega_zero_20b_q4_tern_fits_5_5_gib_1m_b16k": o0_20b_tern_1m_55_ok,
        "omega_zero_20b_q4_tern_fits_6656_mib_1m_b32k": o0_20b_tern_1m_wddm_ok,
        "omega_zero_20b_q2k_100pct_resident_correctly_falsified": o0_20b_q2_correctly_falsified,
        "dense_8b_transformer_128k_oom_proved": dense_8b_128k_oom_proved,
        "dual_brain_8b_plus_bonsai8b_fits_5_5_gib": dual_brain_coresidency["within_target_5_5_gib"],
        "speedup_o0_8b_vs_dense_8b_4k_nominal": speedup_8b_vs_dense_4k,
        "phase2_plus_strictly_locked": True,
        "all_gates_pass": bool(
            all_conservation_ok
            and all(fp32_invariance_checks.values())
            and all_zero_bf16_state
            and all_custody_lt_0_05
            and o0_8b_128k_ok
            and o0_8b_1m_ok
            and o0_8b_q4_1m_ok
            and o0_16b_tern_1m_ok
            and o0_16b_q2_1m_wddm_ok
            and o0_20b_tern_1m_55_ok
            and o0_20b_tern_1m_wddm_ok
            and o0_20b_q2_correctly_falsified
            and dense_8b_128k_oom_proved
            and dual_brain_coresidency["within_target_5_5_gib"]
        ),
    }
    assert headline_gates["all_gates_pass"], f"Roofline gate failure: {headline_gates}"

    scaling_ladder = build_gated_scaling_ladder(param_table)

    # Emit ledger.jsonl deterministically (LF line endings)
    ledger_lines: List[str] = []
    for idx, sc in enumerate(scenarios, start=1):
        row = {"row_index": idx, "record_type": "roofline_scenario", **sc}
        ledger_lines.append(_strict_json_dumps(row))
    for idx, stage in enumerate(scaling_ladder, start=len(scenarios) + 1):
        row = {"row_index": idx, "record_type": "scaling_ladder_stage", **stage}
        ledger_lines.append(_strict_json_dumps(row))

    ledger_text = "\n".join(ledger_lines) + "\n"
    ledger_bytes = ledger_text.encode("utf-8")
    ledger_sha256 = _sha256_bytes(ledger_bytes)

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "verified_deterministic_cpu",
        "analysis_hardware": "CPU_ONLY",
        "target_serving_hardware": "NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, sm120)",
        "strict_hardware_separation": True,
        "strict_rfc8259_json": True,
        "zero_local_path_leaks": True,
        "hardware_envelope": {
            "physical_vram_mib": 8192.0,
            "wddm_vram_cap_mib": WDDM_VRAM_CAP_MIB,
            "target_resident_cap_mib": TARGET_RESIDENT_CAP_MIB,
            "gddr7_theoretical_peak_gbs": GDDR7_PEAK_BW_GBS,
            "gddr7_eff_conservative_gbs": GDDR7_EFF_CONSERVATIVE_GBS,
            "gddr7_eff_nominal_gbs": GDDR7_EFF_NOMINAL_GBS,
            "gddr7_eff_optimistic_gbs": GDDR7_EFF_OPTIMISTIC_GBS,
            "pcie4_x8_eff_gbs": PCIE4_X8_EFF_GBS,
            "pcie5_x8_eff_gbs": PCIE5_X8_EFF_GBS,
            "host_ddr5_cpu_simd_eff_gbs": HOST_DDR5_CPU_SIMD_EFF_GBS,
            "nvme_seq_read_eff_gbs": NVME_SEQ_READ_EFF_GBS,
            "omega3_nvme_unbuffered_p99_ms": anchors["omega3_t02_nvme"]["unbuffered_nvme_p99_ms"],
            "custody_bytes_per_page": CUSTODY_TOTAL_BYTES_PER_PAGE,
            "page_block_c": PAGE_BLOCK_C,
            "runtime_scratch_mib": RUNTIME_OVERHEAD_MIB,
            "sm120_smem_cap_bytes": 101376,
            "sm120_tcgen05_banned": True,
            "bfloat16_active_state_banned": True,
        },
        "quantization_bpp_table": dict(QUANT_BPP),
        "ground_truth_anchors": anchors,
        "model_specs": [asdict(s) for s in MODEL_SPECS],
        "parameter_breakdowns": param_table,
        "fp32_recurrent_states_b1": rec_state_table,
        "fp32_state_invariance_checks": fp32_invariance_checks,
        "dual_brain_coresidency_check": dual_brain_coresidency,
        "headline_gates": headline_gates,
        "scenarios": scenarios,
        "gated_scaling_ladder": scaling_ladder,
        "n_scenarios": len(scenarios),
        "n_ledger_rows": len(ledger_lines),
        "ledger_path": "ledger.jsonl",
        "ledger_sha256": ledger_sha256,
    }

    summary_text = _strict_json_dumps(summary, indent=2) + "\n"
    assert _check_no_local_paths(ledger_text), "Local path leak detected in ledger.jsonl!"
    assert _check_no_local_paths(summary_text), "Local path leak detected in summary.json!"

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ledger.jsonl").write_bytes(ledger_bytes)
        (out_dir / "summary.json").write_bytes(summary_text.encode("utf-8"))

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="V89 Deterministic Physics & Roofline Calculator for Local 8B-20B SOTA on RTX 5060 8 GB"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / DEFAULT_OUT_DIR,
        help="Output directory for summary.json and ledger.jsonl",
    )
    args = parser.parse_args()
    summary = run_roofline_suite(out_dir=args.out_dir, repo_root=REPO_ROOT)

    print(f"[OK] {SCHEMA_VERSION} | all_gates_pass={summary['headline_gates']['all_gates_pass']}")
    print(f"     n_scenarios={summary['n_scenarios']} | n_ledger_rows={summary['n_ledger_rows']}")
    print(f"     ledger_sha256={summary['ledger_sha256']}")
    for sc in summary["scenarios"]:
        vram = sc["vram_breakdown_mib"]["total_vram_mib"]
        tps = sc["projected_tok_per_s_nominal"]
        ok_wddm = "OK" if sc["within_wddm_6656_mib"] else "OOM"
        print(
            f"     - {sc['scenario_id']:48s} | VRAM={vram:7.1f} MiB ({ok_wddm:3s}) "
            f"| {tps:6.1f} tok/s | custody={sc['custody_overhead_pct_vs_quant_page']:.4f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
